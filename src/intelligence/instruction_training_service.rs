//! Background response-only SFT jobs. Source pretraining artifacts are immutable.
use super::{training_control::{TrainingControl,TrainingControlState},evaluate_instruction_corpus,load_checkpoint,load_checkpoint_with_origin,load_supervised_split,run_instruction_training,save_checkpoint,tokenizer_fingerprint,AdamW,CheckpointMetadata,InstructionDatasetManifest,InstructionRunConfig,InstructionTrainingMetrics,NativeLanguageModel,Tokenizer,TrainingConfig,TrainingProgress};
use serde::{Deserialize,Serialize};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},sync::{mpsc::{self,Receiver,Sender},Arc},thread,time::{Duration,SystemTime,UNIX_EPOCH}};
const VERSION:u32=1;const LIMIT:u64=4*1024*1024;const SEQ:usize=128;
#[derive(Clone,Debug)]pub struct InstructionTrainingJobConfig{pub dataset_dir:PathBuf,pub source_run_dir:PathBuf,pub runs_dir:PathBuf,pub max_steps:u64,pub seed:u64,pub resume_run:Option<PathBuf>}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]struct Manifest{version:u32,status:String,max_steps:u64,seed:u64,source:PathBuf,source_sha256:String,instruction_sha256:String,train_sha256:String,validation_sha256:String,test_sha256:String,created:u64,validation_loss:Option<f32>,test_loss:Option<f32>}
#[derive(Debug)]pub enum InstructionTrainingEvent{Preparing(String),Progress(InstructionTrainingMetrics),Paused,Resumed,CandidateReady{run_dir:PathBuf,steps:u64,validation_loss:f32,test_loss:f32},Stopped{run_dir:PathBuf,steps:u64},Failed(String)}
pub struct InstructionTrainingJob{rx:Receiver<InstructionTrainingEvent>,control:Arc<TrainingControl>}
impl InstructionTrainingJob{
 pub fn start(cfg:InstructionTrainingJobConfig)->Self{let(tx,rx)=mpsc::channel();let control=Arc::new(TrainingControl::running());let c=control.clone();let out=tx.clone();let spawn=thread::Builder::new().name("dragon-sft".into()).spawn(move||if let Err(e)=execute(cfg,c,out.clone()){let _=out.send(InstructionTrainingEvent::Failed(e));});if let Err(e)=spawn{let _=tx.send(InstructionTrainingEvent::Failed(format!("could not start SFT worker: {e}")));}Self{rx,control}}
 pub fn pause(&self){self.control.pause()}pub fn resume(&self){self.control.resume()}pub fn stop(&self){self.control.stop()}pub fn try_recv(&self)->Result<InstructionTrainingEvent,mpsc::TryRecvError>{self.rx.try_recv()}
}
fn execute(cfg:InstructionTrainingJobConfig,control:Arc<TrainingControl>,events:Sender<InstructionTrainingEvent>)->Result<(),String>{
 if cfg.resume_run.is_none()&&!(1..=100_000).contains(&cfg.max_steps){return Err("SFT steps must be between 1 and 100,000".into())}
 let _=events.send(InstructionTrainingEvent::Preparing("Verifying source model and preparing isolated SFT run…".into()));
 let dir=match cfg.resume_run{Some(p)=>p,None=>prepare(&cfg)?};set_status(&dir,"running")?;
 if let Err(e)=train(&dir,&control,&events){let _=set_status(&dir,"recoverable_error");return Err(e)}Ok(())
}
fn prepare(cfg:&InstructionTrainingJobConfig)->Result<PathBuf,String>{
 let src=&cfg.source_run_dir;let sr:serde_json::Value=serde_json::from_slice(&read(&src.join("run.json"),65536)?).map_err(|e|e.to_string())?;
 if sr["status"]!="evaluated"{return Err("SFT source must be an evaluated pretraining candidate".into())}
 let tb=read(&src.join("tokenizer.json"),LIMIT)?;let tok:Tokenizer=serde_json::from_slice(&tb).map_err(|e|e.to_string())?;tok.validate().map_err(|e|e.to_string())?;let th=tokenizer_fingerprint(&tok)?;
 let sb=read(&src.join("dataset-manifest.json"),LIMIT)?;let sh=hex::encode(Sha256::digest(&sb));
 let (state,source_checkpoint_path)=load_checkpoint_with_origin(src.join("model.ckpt"),&th,&sh).map_err(|e|format!("source checkpoint verification failed: {e}"))?;
 let source_ckpt=read(&source_checkpoint_path,512*1024*1024)?;let source_sha=hex::encode(Sha256::digest(&source_ckpt));
 if state.model.config().vocab_size!=tok.vocabulary_size()||state.model.config().context_length<SEQ{return Err("source model vocabulary/context is incompatible with SFT".into())}
 let ib=read(&cfg.dataset_dir.join("instruction-manifest.json"),LIMIT)?;let im:InstructionDatasetManifest=serde_json::from_slice(&ib).map_err(|e|e.to_string())?;if im.format_version!=1{return Err("unsupported instruction manifest version".into())}
 let tr=load_supervised_split(cfg.dataset_dir.join("train.jsonl"),&im.train_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;
 let va=load_supervised_split(cfg.dataset_dir.join("validation.jsonl"),&im.validation_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;
 let te=load_supervised_split(cfg.dataset_dir.join("test.jsonl"),&im.test_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;
 fs::create_dir_all(&cfg.runs_dir).map_err(|e|e.to_string())?;let now=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();let dir=cfg.runs_dir.join(format!("sft-{now}-{}",uuid::Uuid::new_v4()));fs::create_dir(&dir).map_err(|e|e.to_string())?;
 write(&dir.join("tokenizer.json"),&tb)?;write(&dir.join("instruction-manifest.json"),&ib)?;for n in ["train.jsonl","validation.jsonl","test.jsonl"]{write(&dir.join(n),&read(&cfg.dataset_dir.join(n),32*1024*1024)?)?}
 let ih=hex::encode(Sha256::digest(&ib));let m=Manifest{version:VERSION,status:"prepared".into(),max_steps:cfg.max_steps,seed:cfg.seed,source:src.clone(),source_sha256:source_sha,instruction_sha256:ih.clone(),train_sha256:tr.split_sha256,validation_sha256:va.split_sha256,test_sha256:te.split_sha256,created:now,validation_loss:None,test_loss:None};write_manifest(&dir,&m)?;
 let opt=AdamW::new(opt_config(cfg.max_steps),state.model.parameter_count() as usize).map_err(|e|e.to_string())?;let progress=TrainingProgress{optimizer_step:0,tokens_processed:0,next_batch_index:0,seed:cfg.seed,run_config_json:String::new()};
 let meta=CheckpointMetadata{tokenizer_sha256:th,dataset_manifest_sha256:ih,code_revision:env!("CARGO_PKG_VERSION").into(),created_unix_seconds:now};save_checkpoint(dir.join("model.ckpt"),&state.model,&opt,progress,meta)?;Ok(dir)
}
fn opt_config(n:u64)->TrainingConfig{TrainingConfig{learning_rate:1e-4,warmup_steps:n.min(25),total_steps:n,..TrainingConfig::default()}}
fn train(dir:&Path,control:&Arc<TrainingControl>,events:&Sender<InstructionTrainingEvent>)->Result<(),String>{
 let m=manifest(dir)?;if m.version!=VERSION||!(1..=100_000).contains(&m.max_steps){return Err("invalid SFT run manifest".into())}
 let tok:Tokenizer=serde_json::from_slice(&read(&dir.join("tokenizer.json"),LIMIT)?).map_err(|e|e.to_string())?;tok.validate().map_err(|e|e.to_string())?;let th=tokenizer_fingerprint(&tok)?;
 let ib=read(&dir.join("instruction-manifest.json"),LIMIT)?;if hex::encode(Sha256::digest(&ib))!=m.instruction_sha256{return Err("instruction manifest hash mismatch".into())}let im:InstructionDatasetManifest=serde_json::from_slice(&ib).map_err(|e|e.to_string())?;
 let tr=load_supervised_split(dir.join("train.jsonl"),&m.train_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;let va=load_supervised_split(dir.join("validation.jsonl"),&m.validation_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;let te=load_supervised_split(dir.join("test.jsonl"),&m.test_sha256,&tok,SEQ,&im).map_err(|e|e.to_string())?;
 let source_manifest=read(&m.source.join("dataset-manifest.json"),LIMIT)?;let source_hash=hex::encode(Sha256::digest(&source_manifest));
 let (source,source_checkpoint_path)=load_checkpoint_with_origin(m.source.join("model.ckpt"),&th,&source_hash).map_err(|e|format!("source checkpoint no longer verifies: {e}"))?;
 let source_bytes=read(&source_checkpoint_path,512*1024*1024)?;if hex::encode(Sha256::digest(&source_bytes))!=m.source_sha256{return Err("source checkpoint changed after SFT run creation".into())}
 let ckpt=load_checkpoint(dir.join("model.ckpt"),&th,&m.instruction_sha256).map_err(|e|format!("SFT checkpoint verification failed: {e}"))?;if ckpt.model.config()!=source.model.config()||ckpt.progress.seed!=m.seed||ckpt.optimizer.config()!=&opt_config(m.max_steps)||ckpt.progress.optimizer_step>m.max_steps{return Err("SFT checkpoint/source configuration mismatch".into())}
 let hardware=crate::hardware::HardwareSnapshot::detect();
 let available_bytes=hardware.available_memory_mb.saturating_mul(1024*1024);
 let estimate=ckpt.model.config().estimate_memory(1,SEQ,0).map_err(|e|e.to_string())?;
 let required_bytes=estimate.training_bytes().ok_or_else(||"SFT memory estimate overflowed".to_owned())?;
 super::check_training_memory(required_bytes,available_bytes)?;
 let(mut model,mut optimizer,mut progress)=(ckpt.model,ckpt.optimizer,ckpt.progress);let meta=CheckpointMetadata{tokenizer_sha256:th,dataset_manifest_sha256:m.instruction_sha256.clone(),code_revision:env!("CARGO_PKG_VERSION").into(),created_unix_seconds:m.created};let remain=m.max_steps.saturating_sub(progress.optimizer_step);
 if remain>0{let cfg=InstructionRunConfig{max_steps:remain,checkpoint_interval:10,validation_interval:10};let ctl=control.clone();let ev=events.clone();let path=dir.join("model.ckpt");
 let summary=run_instruction_training(&mut model,&mut optimizer,&tr,Some(&va),&mut progress,&cfg,move||{let mut announced=false;loop{match ctl.state(){TrainingControlState::Stop=>return true,TrainingControlState::Paused=>{if !announced{let _=ev.send(InstructionTrainingEvent::Paused);announced=true}thread::sleep(Duration::from_millis(100))},_=>{if announced{let _=ev.send(InstructionTrainingEvent::Resumed);}return false}}}},
 |model,opt,p|save_checkpoint(&path,model,opt,p.clone(),meta.clone()),|metrics|{let _=events.send(InstructionTrainingEvent::Progress(metrics.clone()));})?;
 if summary.stopped_early{set_status(dir,"interrupted")?;let _=events.send(InstructionTrainingEvent::Stopped{run_dir:dir.to_path_buf(),steps:progress.optimizer_step});return Ok(())}}
 let _=events.send(InstructionTrainingEvent::Preparing("Evaluating response-only validation and held-out test splits…".into()));let vl=evaluate_instruction_corpus(&model,&va)?;let tl=evaluate_instruction_corpus(&model,&te)?;if !vl.is_finite()||!tl.is_finite(){return Err("SFT evaluation produced non-finite loss".into())}
 let mut done=manifest(dir)?;done.validation_loss=Some(vl);done.test_loss=Some(tl);done.status="evaluated".into();write_manifest(dir,&done)?;let _=events.send(InstructionTrainingEvent::CandidateReady{run_dir:dir.to_path_buf(),steps:progress.optimizer_step,validation_loss:vl,test_loss:tl});Ok(())
}
fn manifest(p:&Path)->Result<Manifest,String>{
 let primary=p.join("run.json");
 match read(&primary,65536).and_then(|bytes|serde_json::from_slice(&bytes).map_err(|e|format!("invalid SFT run manifest: {e}"))){
  Ok(m)=>Ok(m),
  Err(primary_error)=>{
   let backup=p.join("run.json.bak");
   read(&backup,65536).and_then(|bytes|serde_json::from_slice(&bytes).map_err(|e|format!("invalid SFT backup manifest: {e}")))
    .map_err(|backup_error|format!("SFT run manifest failed ({primary_error}); backup failed ({backup_error})"))
  }
 }
}
fn write_manifest(p:&Path,m:&Manifest)->Result<(),String>{write(&p.join("run.json"),&serde_json::to_vec_pretty(m).map_err(|e|e.to_string())?)}
fn set_status(p:&Path,s:&str)->Result<(),String>{let mut m=manifest(p)?;m.status=s.into();write_manifest(p,&m)}
fn read(p:&Path,max:u64)->Result<Vec<u8>,String>{let m=fs::metadata(p).map_err(|e|format!("{}: {e}",p.display()))?;if !m.is_file()||m.len()==0||m.len()>max{return Err(format!("{} must be a non-empty file <= {max} bytes",p.display()))}fs::read(p).map_err(|e|e.to_string())}
fn write(p:&Path,b:&[u8])->Result<(),String>{
 use std::io::Write;
 let nonce=uuid::Uuid::new_v4();
 let t=p.with_extension(format!("tmp-{nonce}"));
 // A stable backup name lets startup recovery find the prior manifest if the
 // process exits after moving the old file but before installing the new one.
 let backup=p.with_extension("bak");
 let result=(||->Result<(),String>{
  let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&t).map_err(|e|e.to_string())?;
  f.write_all(b).map_err(|e|e.to_string())?;
  f.sync_all().map_err(|e|e.to_string())?;
  drop(f);
  let had_old=p.exists();
  if had_old{
   if backup.exists(){
    // Preserve the already-recoverable backup; it may be the only valid copy
    // when the primary was truncated by an interrupted earlier write.
    fs::remove_file(p).map_err(|e|format!("could not clear damaged/current artifact: {e}"))?;
   }else{
    fs::rename(p,&backup).map_err(|e|format!("could not preserve previous artifact: {e}"))?;
   }
  }
  if let Err(e)=fs::rename(&t,p){
   if backup.exists(){if let Err(restore)=fs::rename(&backup,p){return Err(format!("could not install artifact ({e}) or restore previous artifact ({}): {restore}",p.display()));}}
   return Err(format!("could not install artifact: {e}"));
  }
  if backup.exists(){let _=fs::remove_file(&backup);}
  Ok(())
 })();
 if result.is_err(){let _=fs::remove_file(&t);}
 result
}
pub fn promote_instruction_candidate(dir:impl AsRef<Path>,active:impl AsRef<Path>)->Result<Option<PathBuf>,String>{
 let dir=dir.as_ref();let active=active.as_ref();let m=manifest(dir)?;if m.status!="evaluated"||!m.validation_loss.is_some_and(f32::is_finite)||!m.test_loss.is_some_and(f32::is_finite){return Err("only fully evaluated SFT candidates can be promoted".into())}
 let tb=read(&dir.join("tokenizer.json"),LIMIT)?;let tok:Tokenizer=serde_json::from_slice(&tb).map_err(|e|e.to_string())?;let th=tokenizer_fingerprint(&tok)?;let ib=read(&dir.join("instruction-manifest.json"),LIMIT)?;if hex::encode(Sha256::digest(&ib))!=m.instruction_sha256{return Err("SFT manifest integrity check failed".into())}
 let state=load_checkpoint(dir.join("model.ckpt"),&th,&m.instruction_sha256)?;
 let dataset:InstructionDatasetManifest=serde_json::from_slice(&ib).map_err(|e|e.to_string())?;
 // Re-validate the complete immutable dataset and source checkpoint at promotion
 // time. An evaluated run can sit on disk for a while; never trust mutable files
 // merely because the run manifest still says "evaluated".
 let _train=load_supervised_split(dir.join("train.jsonl"),&m.train_sha256,&tok,SEQ,&dataset).map_err(|e|e.to_string())?;
 let validation=load_supervised_split(dir.join("validation.jsonl"),&m.validation_sha256,&tok,SEQ,&dataset).map_err(|e|e.to_string())?;
 let test=load_supervised_split(dir.join("test.jsonl"),&m.test_sha256,&tok,SEQ,&dataset).map_err(|e|e.to_string())?;
 let source_run:serde_json::Value=serde_json::from_slice(&read(&m.source.join("run.json"),65536)?).map_err(|e|format!("source run manifest is invalid: {e}"))?;
 if source_run["status"]!="evaluated"{return Err("SFT source is no longer an evaluated pretraining candidate".into())}
 let source_manifest=read(&m.source.join("dataset-manifest.json"),LIMIT)?;
 let source_hash=hex::encode(Sha256::digest(&source_manifest));
 let (source_state,source_checkpoint_path)=load_checkpoint_with_origin(m.source.join("model.ckpt"),&th,&source_hash).map_err(|e|format!("SFT source checkpoint verification failed: {e}"))?;
 let source_checkpoint=read(&source_checkpoint_path,512*1024*1024)?;
 if hex::encode(Sha256::digest(&source_checkpoint))!=m.source_sha256{return Err("SFT source checkpoint changed after candidate evaluation".into())}
 if source_state.model.config()!=state.model.config(){return Err("SFT candidate architecture no longer matches its source model".into())}
 let verified_validation=evaluate_instruction_corpus(&state.model,&validation)?;
 let verified_test=evaluate_instruction_corpus(&state.model,&test)?;
 let recorded_validation=m.validation_loss.ok_or("candidate has no recorded validation loss")?;
 let recorded_test=m.test_loss.ok_or("candidate has no recorded test loss")?;
 if !verified_validation.is_finite()||!verified_test.is_finite()|| (verified_validation-recorded_validation).abs()>1e-3 || (verified_test-recorded_test).abs()>1e-3 {
  return Err("SFT candidate evaluation no longer matches its recorded metrics; refusing promotion".into())
 }
 // If an active model exists, compare both checkpoints on the exact same held-out
 // response-only test split before replacing it. A candidate that regresses by more
 // than a small numerical tolerance is rejected; the active model remains untouched.
 if active.exists(){
  let active_tok_bytes=read(&active.join("tokenizer.json"),LIMIT)?;
  let active_tok:Tokenizer=serde_json::from_slice(&active_tok_bytes).map_err(|e|format!("active tokenizer is invalid: {e}"))?;
  if tokenizer_fingerprint(&active_tok)?!=th{return Err("active model tokenizer differs from the SFT candidate; refusing an unevaluated replacement".into())}
  let active_manifest=read(&active.join("dataset-manifest.json"),LIMIT)?;
  let active_hash=hex::encode(Sha256::digest(&active_manifest));
  let baseline=load_checkpoint(active.join("model.ckpt"),&th,&active_hash).map_err(|e|format!("active model could not be verified for regression testing: {e}"))?;
  if baseline.model.config()!=state.model.config(){return Err("active model architecture differs from the SFT candidate; refusing an unevaluated replacement".into())}
  let baseline_loss=evaluate_instruction_corpus(&baseline.model,&test)?;
  let candidate_loss=evaluate_instruction_corpus(&state.model,&test)?;
  if candidate_loss>baseline_loss+0.05{return Err(format!("SFT candidate rejected: held-out loss regressed from {baseline_loss:.4} to {candidate_loss:.4} (allowed tolerance 0.05)"))}
 }
 let parent=active.parent().ok_or("active model directory has no parent")?;fs::create_dir_all(parent).map_err(|e|e.to_string())?;let stamp=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();let staging=parent.join(format!("active.sft-staging-{stamp}"));fs::create_dir(&staging).map_err(|e|e.to_string())?;
 let staged=(||->Result<(),String>{write(&staging.join("tokenizer.json"),&tb)?;write(&staging.join("dataset-manifest.json"),&ib)?;save_checkpoint(staging.join("model.ckpt"),&state.model,&state.optimizer,state.progress.clone(),state.metadata.clone())?;NativeLanguageModel::load(&staging).map_err(|e|format!("staged model verification failed: {e:#}"))?;Ok(())})();if let Err(e)=staged{let _=fs::remove_dir_all(&staging);return Err(e)}
 let backup=if active.exists(){let b=parent.join(format!("active.backup-sft-{stamp}"));fs::rename(active,&b).map_err(|e|{let _=fs::remove_dir_all(&staging);e.to_string()})?;Some(b)}else{None};if let Err(e)=fs::rename(&staging,active){if let Some(b)=&backup{let _=fs::rename(b,active);}let _=fs::remove_dir_all(&staging);return Err(format!("could not activate SFT candidate: {e}"))}Ok(backup)
}
#[cfg(test)]mod tests{
 use super::*;
 use super::super::{DecoderModel,ModelConfig,InstructionExample,InstructionDatasetRequest,prepare_instruction_dataset};
  #[test]fn sft_schedule_is_finite(){let c=opt_config(20);assert_eq!(c.total_steps,20);assert!(c.learning_rate_at(0).is_finite()&&c.learning_rate_at(0)>0.0)}
 #[test]fn atomic_artifact_write_replaces_existing_file(){
  let root=std::env::temp_dir().join(format!("dragon-sft-write-{}",uuid::Uuid::new_v4()));fs::create_dir_all(&root).unwrap();
  let target=root.join("run.json");fs::write(&target,b"prepared").unwrap();
  write(&target,b"running").unwrap();assert_eq!(fs::read(&target).unwrap(),b"running");
  let _=fs::remove_dir_all(root);
 }
 #[test]fn sft_manifest_recovers_from_interrupted_replacement(){
  let root=std::env::temp_dir().join(format!("dragon-sft-manifest-recovery-{}",uuid::Uuid::new_v4()));fs::create_dir_all(&root).unwrap();
  let backup=Manifest{version:VERSION,status:"interrupted".into(),max_steps:10,seed:7,source:PathBuf::from("source"),source_sha256:"a".into(),instruction_sha256:"b".into(),train_sha256:"c".into(),validation_sha256:"d".into(),test_sha256:"e".into(),created:1,validation_loss:None,test_loss:None};
  fs::write(root.join("run.json.bak"),serde_json::to_vec(&backup).unwrap()).unwrap();
  fs::write(root.join("run.json"),b"{truncated").unwrap();
  assert_eq!(manifest(&root).unwrap().status,"interrupted");
  let next=Manifest{status:"running".into(),..backup};
  write(&root.join("run.json"),&serde_json::to_vec(&next).unwrap()).unwrap();
  assert_eq!(manifest(&root).unwrap().status,"running");
  assert!(!root.join("run.json.bak").exists());
  let _=fs::remove_dir_all(root);
 }
 #[test]fn full_sft_run_evaluates_candidate_and_promotes_with_rollback_contract(){
  let root=std::env::temp_dir().join(format!("dragon-sft-integration-{}",uuid::Uuid::new_v4()));let _=fs::create_dir_all(&root);
  let input=root.join("examples.jsonl");let dataset=root.join("instruction-data");let source=root.join("source-run");let runs=root.join("sft-runs");let active=root.join("models").join("active");
  fs::create_dir_all(&source).unwrap();
  let mut lines=String::new();let mut texts=Vec::new();
  for i in 0..500{let example=InstructionExample{instruction:format!("Explain checksum concept {i}"),response:format!("A checksum summarizes data item {i}."),source_id:format!("source-{i}"),source:"integration fixture".into(),license:"CC0".into(),contains_private_data:false};texts.push(format!("{} {}",example.instruction,example.response));lines.push_str(&serde_json::to_string(&example).unwrap());lines.push('\n');}
  fs::write(&input,&lines).unwrap();
  prepare_instruction_dataset(&InstructionDatasetRequest{input_jsonl:input,output_dir:dataset.clone(),dataset_name:"SFT integration".into(),language:"en".into(),private_data_authorized:false}).unwrap();
  let tokenizer=Tokenizer::train(texts.iter().map(String::as_str),256,2).unwrap();let tokenizer_bytes=serde_json::to_vec_pretty(&tokenizer).unwrap();fs::write(source.join("tokenizer.json"),&tokenizer_bytes).unwrap();
  let source_manifest=b"{\"source\":\"pretraining fixture\"}";fs::write(source.join("dataset-manifest.json"),source_manifest).unwrap();fs::write(source.join("run.json"),br#"{"status":"evaluated"}"#).unwrap();
  let model=DecoderModel::new(ModelConfig{vocab_size:tokenizer.vocabulary_size(),context_length:128,hidden_size:8,num_layers:1,num_attention_heads:2,intermediate_size:16},11).unwrap();
  let optimizer=AdamW::new(TrainingConfig{learning_rate:3e-4,warmup_steps:1,total_steps:1,..TrainingConfig::default()},model.parameter_count() as usize).unwrap();
  let progress=TrainingProgress{optimizer_step:0,tokens_processed:0,next_batch_index:0,seed:11,run_config_json:String::new()};
  let metadata=CheckpointMetadata{tokenizer_sha256:tokenizer_fingerprint(&tokenizer).unwrap(),dataset_manifest_sha256:hex::encode(Sha256::digest(source_manifest)),code_revision:"test".into(),created_unix_seconds:1};
  let source_checkpoint=source.join("model.ckpt");
  save_checkpoint(&source_checkpoint,&model,&optimizer,progress.clone(),metadata.clone()).unwrap();
  save_checkpoint(&source_checkpoint,&model,&optimizer,progress,metadata).unwrap();
  let source_backup=source.join("model.ckpt.bak");
  let actual_source_hash=hex::encode(Sha256::digest(fs::read(&source_backup).unwrap()));
  fs::write(&source_checkpoint,b"corrupt primary; valid source is the backup").unwrap();
  let config=InstructionTrainingJobConfig{dataset_dir:dataset,source_run_dir:source.clone(),runs_dir:runs.clone(),max_steps:1,seed:73,resume_run:None};
  // Stop before the first optimizer update to exercise a clean restart point.
  let stopped_control=Arc::new(TrainingControl::stopped());let(tx,rx)=mpsc::channel();execute(config,stopped_control,tx).unwrap();
  let stopped_run=rx.try_iter().find_map(|event|match event{InstructionTrainingEvent::Stopped{run_dir,steps}=>{assert_eq!(steps,0);Some(run_dir)},_=>None}).expect("stop event with saved checkpoint");
  assert_eq!(manifest(&stopped_run).unwrap().status,"interrupted");
  let resume=InstructionTrainingJobConfig{dataset_dir:PathBuf::new(),source_run_dir:source.clone(),runs_dir:runs.clone(),max_steps:1,seed:73,resume_run:Some(stopped_run)};
  let control=Arc::new(TrainingControl::running());let(tx,rx)=mpsc::channel();execute(resume,control,tx).unwrap();
  let candidate=rx.try_iter().find_map(|event|match event{InstructionTrainingEvent::CandidateReady{run_dir,steps,validation_loss,test_loss}=>{assert_eq!(steps,1);assert!(validation_loss.is_finite()&&test_loss.is_finite());Some(run_dir)},_=>None}).expect("resumed SFT candidate must be evaluated");
  let candidate_manifest=manifest(&candidate).unwrap();
  assert_eq!(candidate_manifest.status,"evaluated");
  assert_eq!(candidate_manifest.source_sha256,actual_source_hash,
   "SFT provenance must fingerprint the backup actually loaded, not the corrupt primary");
  let source_backup_bytes=fs::read(&source_backup).unwrap();
  fs::write(&source_backup,b"tampered source backup").unwrap();
  assert!(promote_instruction_candidate(&candidate,&active).is_err(),
   "promotion must reject a changed recovered source checkpoint");
  fs::write(&source_backup,&source_backup_bytes).unwrap();
  let backup=promote_instruction_candidate(&candidate,&active).unwrap();assert!(backup.is_none());assert!(NativeLanguageModel::load(&active).is_ok());
  let _=fs::remove_dir_all(root);
 }
}
