//! Restartable, background training jobs for Dragon's native model.
//!
//! Each run is self-contained under the local data directory: tokenizer,
//! dataset manifest, disk-backed token corpora, run configuration, and a
//! checksummed model/optimizer checkpoint. Nothing is committed to Git.
use super::{
    training_control::{TrainingControl, TrainingControlState},
    evaluate_corpus, load_checkpoint, run_training_from_token_corpus,
    tokenizer_fingerprint, write_token_corpus, AdamW, CheckpointMetadata,
    DecoderModel, ModelConfig, TokenCorpus, Tokenizer, TrainingConfig,
    TrainingProgress, TrainingRunConfig,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MAX_TRAIN_BYTES: u64 = 16 * 1024 * 1024;
const MAX_EVAL_BYTES: u64 = 4 * 1024 * 1024;
const MAX_EVAL_TOKENS: u64 = 4_000_000;
const TOKENIZER_VOCABULARY: usize = 1024;
const TRAINING_SEQUENCE_LENGTH: usize = 64;
const CHECKPOINT_INTERVAL: u64 = 10;
const RUN_FORMAT_VERSION: u32 = 1;

#[derive(Serialize)]
struct TrainingRunIdentity {
    batch_size: usize,
    sequence_length: usize,
    validation_interval: u64,
    max_validation_batches: usize,
}

fn expected_training_run_identity() -> Result<String, String> {
    serde_json::to_string(&TrainingRunIdentity {
        batch_size: 1,
        sequence_length: TRAINING_SEQUENCE_LENGTH,
        validation_interval: 0,
        max_validation_batches: 0,
    }).map_err(|error| error.to_string())
}

#[derive(Clone, Debug)]
pub struct TrainingJobConfig {
    pub dataset_dir: PathBuf,
    pub runs_dir: PathBuf,
    pub max_steps: u64,
    pub seed: u64,
    /// Existing run directory to restore. When set, dataset_dir/max_steps/seed
    /// are taken from its verified run manifest rather than caller input.
    pub resume_run: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TrainingRunManifest {
    format_version: u32,
    status: String,
    max_steps: u64,
    seed: u64,
    dataset_manifest_sha256: String,
    train_corpus_sha256: String,
    validation_corpus_sha256: String,
    test_corpus_sha256: String,
    created_unix_seconds: u64,
    #[serde(default)]
    validation_loss: Option<f32>,
    #[serde(default)]
    test_loss: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingRunInfo {
    pub run_dir: PathBuf,
    pub status: String,
    pub completed_steps: u64,
    pub max_steps: u64,
    pub validation_loss: Option<f32>,
    pub test_loss: Option<f32>,
}

#[derive(Debug)]
pub enum TrainingEvent {
    Preparing(String),
    Progress(super::TrainingMetrics),
    Paused,
    Resumed,
    CandidateReady {
        run_dir: PathBuf,
        steps: u64,
        validation_loss: f32,
        test_loss: f32,
        tokens_per_second: f64,
    },
    Stopped { checkpoint: Option<PathBuf>, steps: u64 },
    Failed(String),
}

pub struct TrainingJob {
    receiver: Receiver<TrainingEvent>,
    control: Arc<TrainingControl>,
}

impl TrainingJob {
    pub fn start(config: TrainingJobConfig) -> Self {
        let (sender, receiver) = mpsc::channel();
        let control = Arc::new(TrainingControl::running());
        let worker_control = Arc::clone(&control);
        let worker_sender = sender.clone();
        let spawned = thread::Builder::new()
            .name("dragon-model-training".into())
            .spawn(move || {
                if let Err(error) = run_job(config, worker_control, worker_sender.clone()) {
                    let _ = worker_sender.send(TrainingEvent::Failed(error));
                }
            });
        if let Err(error) = spawned {
            let _ = sender.send(TrainingEvent::Failed(format!(
                "could not start the training worker thread: {error}"
            )));
        }
        Self { receiver, control }
    }

    pub fn pause(&self) { self.control.pause(); }
    pub fn resume(&self) { self.control.resume(); }
    pub fn stop(&self) { self.control.stop(); }

    pub fn try_recv(&self) -> Result<TrainingEvent, mpsc::TryRecvError> {
        self.receiver.try_recv()
    }
}

fn run_job(
    config: TrainingJobConfig,
    control: Arc<TrainingControl>,
    events: Sender<TrainingEvent>,
) -> Result<(), String> {
    if config.resume_run.is_none() && (config.max_steps == 0 || config.max_steps > 100_000) {
        return Err("training steps must be between 1 and 100,000".into());
    }
    let _ = events.send(TrainingEvent::Preparing(if config.resume_run.is_some() {
        "Verifying saved run and restoring model/optimizer checkpoint…".into()
    } else {
        "Preparing a new local training run…".into()
    }));

    let run_dir = match &config.resume_run {
        Some(path) => path.clone(),
        None => prepare_new_run(&config)?,
    };
    update_run_status(&run_dir, "running")?;

    let result = train_and_evaluate(&run_dir, &control, &events);
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            // Keep the run discoverable when a valid checkpoint exists. A
            // failed process is never silently marked as an evaluated candidate.
            let _ = update_run_status(&run_dir, "recoverable_error");
            Err(error)
        }
    }
}

fn prepare_new_run(config: &TrainingJobConfig) -> Result<PathBuf, String> {
    let manifest_path = config.dataset_dir.join("dataset-manifest.json");
    let train_path = config.dataset_dir.join("train.txt");
    let validation_path = config.dataset_dir.join("validation.txt");
    let test_path = config.dataset_dir.join("test.txt");
    let manifest_bytes = read_limited(&manifest_path, 4 * 1024 * 1024)?;
    let train_text = read_text_limited(&train_path, MAX_TRAIN_BYTES)?;
    let validation_text = read_text_limited(&validation_path, MAX_EVAL_BYTES)?;
    let test_text = read_text_limited(&test_path, MAX_EVAL_BYTES)?;
    if train_text.lines().count() < 10
        || validation_text.lines().count() < 2
        || test_text.lines().count() < 2
    {
        return Err("training needs at least 10 train records and 2 records in each evaluation split".into());
    }
    let tokenizer = Tokenizer::train(train_text.lines(), TOKENIZER_VOCABULARY, 2)
        .map_err(|error| format!("tokenizer training failed: {error}"))?;
    tokenizer.validate().map_err(|error| error.to_string())?;

    let train_tokens = encode_text(&tokenizer, &train_text)?;
    let validation_tokens = encode_text(&tokenizer, &validation_text)?;
    let test_tokens = encode_text(&tokenizer, &test_text)?;
    if train_tokens.len() <= TRAINING_SEQUENCE_LENGTH
        || validation_tokens.len() <= TRAINING_SEQUENCE_LENGTH
        || test_tokens.len() <= TRAINING_SEQUENCE_LENGTH
    {
        return Err("each prepared split must produce more than 64 tokens for training/evaluation".into());
    }

    fs::create_dir_all(&config.runs_dir).map_err(|error| error.to_string())?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)
        .unwrap_or_default().as_secs();
    let run_dir = config.runs_dir.join(format!("run-{stamp}-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&run_dir).map_err(|error| error.to_string())?;
    let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer).map_err(|error| error.to_string())?;
    write_atomic(&run_dir.join("tokenizer.json"), &tokenizer_bytes)?;
    write_atomic(&run_dir.join("dataset-manifest.json"), &manifest_bytes)?;
    write_token_corpus(run_dir.join("train.tokens"), train_tokens)
        .map_err(|error| error.to_string())?;
    write_token_corpus(run_dir.join("validation.tokens"), validation_tokens)
        .map_err(|error| error.to_string())?;
    write_token_corpus(run_dir.join("test.tokens"), test_tokens)
        .map_err(|error| error.to_string())?;

    let train = TokenCorpus::open(run_dir.join("train.tokens")).map_err(|e| e.to_string())?;
    let validation = TokenCorpus::open(run_dir.join("validation.tokens")).map_err(|e| e.to_string())?;
    let test = TokenCorpus::open(run_dir.join("test.tokens")).map_err(|e| e.to_string())?;    let run_manifest = TrainingRunManifest {
        format_version: RUN_FORMAT_VERSION,
        status: "prepared".into(),
        max_steps: config.max_steps,
        seed: config.seed,
        dataset_manifest_sha256: hex::encode(Sha256::digest(&manifest_bytes)),
        train_corpus_sha256: train.sha256().map_err(|e| e.to_string())?,
        validation_corpus_sha256: validation.sha256().map_err(|e| e.to_string())?,
        test_corpus_sha256: test.sha256().map_err(|e| e.to_string())?,
        created_unix_seconds: stamp,
        validation_loss: None,
        test_loss: None,
    };
    write_run_manifest(&run_dir, &run_manifest)?;
    Ok(run_dir)
}

fn train_and_evaluate(
    run_dir: &Path,
    control: &Arc<TrainingControl>,
    events: &Sender<TrainingEvent>,
) -> Result<(), String> {
    let run_manifest = read_run_manifest(run_dir)?;
    if run_manifest.format_version != RUN_FORMAT_VERSION
        || run_manifest.max_steps == 0 || run_manifest.max_steps > 100_000
    {
        return Err("saved run manifest has an unsupported version or invalid step limit".into());
    }
    let tokenizer_bytes = read_limited(&run_dir.join("tokenizer.json"), 4 * 1024 * 1024)?;
    let tokenizer: Tokenizer = serde_json::from_slice(&tokenizer_bytes)
        .map_err(|error| format!("saved tokenizer is invalid: {error}"))?;
    tokenizer.validate().map_err(|error| error.to_string())?;
    let tokenizer_hash = tokenizer_fingerprint(&tokenizer)?;
    let manifest_bytes = read_limited(&run_dir.join("dataset-manifest.json"), 4 * 1024 * 1024)?;
    let dataset_hash = hex::encode(Sha256::digest(&manifest_bytes));
    if dataset_hash != run_manifest.dataset_manifest_sha256 {
        return Err("saved dataset manifest fingerprint does not match the run manifest".into());
    }

    let training_corpus = TokenCorpus::open(run_dir.join("train.tokens"))
        .map_err(|error| format!("saved training corpus is invalid: {error}"))?;
    let validation_corpus = TokenCorpus::open(run_dir.join("validation.tokens"))
        .map_err(|error| format!("saved validation corpus is invalid: {error}"))?;
    let test_corpus = TokenCorpus::open(run_dir.join("test.tokens"))
        .map_err(|error| format!("saved test corpus is invalid: {error}"))?;
    if training_corpus.sha256().map_err(|e| e.to_string())? != run_manifest.train_corpus_sha256
        || validation_corpus.sha256().map_err(|e| e.to_string())? != run_manifest.validation_corpus_sha256
        || test_corpus.sha256().map_err(|e| e.to_string())? != run_manifest.test_corpus_sha256
    {
        return Err("one or more saved token corpora failed their SHA-256 integrity check".into());
    }
    if training_corpus.token_count() <= TRAINING_SEQUENCE_LENGTH as u64
        || validation_corpus.token_count() <= TRAINING_SEQUENCE_LENGTH as u64
        || test_corpus.token_count() <= TRAINING_SEQUENCE_LENGTH as u64
    {
        return Err("saved token corpora are too short for the training profile".into());
    }

    let checkpoint_path = run_dir.join("model.ckpt");
    let metadata = CheckpointMetadata {
        tokenizer_sha256: tokenizer_hash.clone(),
        dataset_manifest_sha256: dataset_hash.clone(),
        code_revision: env!("CARGO_PKG_VERSION").to_owned(),
        created_unix_seconds: run_manifest.created_unix_seconds,
    };
    let (mut model, mut optimizer, mut progress) = if checkpoint_path.exists()
        || checkpoint_path.with_file_name("model.ckpt.bak").exists()
    {
        let restored = load_checkpoint(&checkpoint_path, &tokenizer_hash, &dataset_hash)
            .map_err(|error| format!("could not restore verified checkpoint: {error}"))?;
        if restored.progress.seed != run_manifest.seed
            || restored.optimizer.config().total_steps != run_manifest.max_steps
            || restored.progress.optimizer_step > run_manifest.max_steps
        {
            return Err("checkpoint training configuration does not match the saved run manifest".into());
        }
        let expected_run_identity = expected_training_run_identity()?;
        if (!restored.progress.run_config_json.is_empty()
            && restored.progress.run_config_json != expected_run_identity)
            || (restored.progress.optimizer_step > 0 && restored.progress.run_config_json.is_empty())
        {
            return Err("checkpoint batch configuration does not match this training profile".into());
        }
        (restored.model, restored.optimizer, restored.progress)
    } else {
        let model_config = ModelConfig {
            vocab_size: tokenizer.vocabulary_size(),
            context_length: 128,
            hidden_size: 96,
            num_layers: 3,
            num_attention_heads: 4,
            intermediate_size: 192,
        };
        model_config.validate().map_err(|error| error.to_string())?;
        let model = DecoderModel::new(model_config, run_manifest.seed)
            .map_err(|error| error.to_string())?;
        let training_config = TrainingConfig {
            learning_rate: 3e-4,
            warmup_steps: run_manifest.max_steps.min(25),
            total_steps: run_manifest.max_steps,
            ..TrainingConfig::default()
        };
        let optimizer = AdamW::new(training_config, model.parameter_count() as usize)
            .map_err(|error| error.to_string())?;
        let progress = TrainingProgress {
            optimizer_step: 0,
            tokens_processed: 0,
            next_batch_index: 0,
            seed: run_manifest.seed,
            run_config_json: String::new(),
        };
        (model, optimizer, progress)
    };

    // Re-check on every run, including resumed checkpoints, because free RAM
    // can change substantially between the original run and a later restart.
    let hardware = crate::hardware::HardwareSnapshot::detect();
    let available_bytes = hardware.available_memory_mb.saturating_mul(1024 * 1024);
    let estimate = model.config().estimate_memory(1, TRAINING_SEQUENCE_LENGTH, 0)
        .map_err(|error| error.to_string())?;
    let required_bytes = estimate.training_bytes()
        .ok_or_else(|| "training memory estimate overflowed".to_owned())?;
    super::check_training_memory(required_bytes, available_bytes)?;

    let model_config = model.config();
    let common_architecture = model_config.vocab_size == tokenizer.vocabulary_size()
        && model_config.context_length == 128
        && model_config.num_attention_heads == 4;
    let current_architecture = common_architecture
        && model_config.hidden_size == 96
        && model_config.num_layers == 3
        && model_config.intermediate_size == 192;
    // Preserve resumability for runs created before the capacity increase.
    let legacy_architecture = common_architecture
        && model_config.hidden_size == 64
        && model_config.num_layers == 2
        && model_config.intermediate_size == 128;
    if !current_architecture && !legacy_architecture {
        return Err("checkpoint architecture does not match a supported Dragon CPU training profile".into());
    }
    let expected_optimizer_config = TrainingConfig {
        learning_rate: 3e-4,
        warmup_steps: run_manifest.max_steps.min(25),
        total_steps: run_manifest.max_steps,
        ..TrainingConfig::default()
    };
    if optimizer.config() != &expected_optimizer_config {
        return Err("checkpoint optimizer configuration does not match the saved run profile".into());
    }

    if !checkpoint_path.exists() && !checkpoint_path.with_file_name("model.ckpt.bak").exists() {
        super::save_checkpoint(&checkpoint_path, &model, &optimizer, progress.clone(), metadata.clone())
            .map_err(|error| format!("could not write initial recovery checkpoint: {error}"))?;
    }
    let remaining_steps = run_manifest.max_steps.saturating_sub(progress.optimizer_step);
    let mut tokens_per_second = 0.0;
    if remaining_steps > 0 {
        let run_config = TrainingRunConfig {
            batch_size: 1,
            sequence_length: TRAINING_SEQUENCE_LENGTH,
            max_steps: remaining_steps,
            validation_interval: 0,
            max_validation_batches: 0,
        };
        let pause_state = Arc::clone(control);
        let pause_events = events.clone();
        let summary = run_training_from_token_corpus(
            &mut model, &mut optimizer, &training_corpus, &run_config, &mut progress,
            CHECKPOINT_INTERVAL,
            move || {
                let mut announced_pause = false;
                loop {
                    match pause_state.state() {
                        TrainingControlState::Stop => return true,
                        TrainingControlState::Paused => {
                            if !announced_pause {
                                let _ = pause_events.send(TrainingEvent::Paused);
                                announced_pause = true;
                            }
                            thread::sleep(Duration::from_millis(100));
                        }
                        _ => {
                            if announced_pause {
                                let _ = pause_events.send(TrainingEvent::Resumed);
                            }
                            return false;
                        }
                    }
                }
            },
            |model, optimizer, progress| {
                super::save_checkpoint(&checkpoint_path, model, optimizer, progress.clone(), metadata.clone())
            },
            |metrics| { let _ = events.send(TrainingEvent::Progress(metrics.clone())); },
        ).map_err(|error| error.to_string())?;
        tokens_per_second = summary.tokens_per_second;

        if summary.stopped_early {
            update_run_status(run_dir, "interrupted")?;
            let _ = events.send(TrainingEvent::Stopped {
                checkpoint: Some(run_dir.to_path_buf()),
                steps: progress.optimizer_step,
            });
            return Ok(());
        }
    } else if !checkpoint_path.exists() {
        // A run already at its configured step limit must still have a valid
        // checkpoint before it can be evaluated or promoted.
        super::save_checkpoint(&checkpoint_path, &model, &optimizer, progress.clone(), metadata)
            .map_err(|error| error.to_string())?;
    }

    let _ = events.send(TrainingEvent::Preparing("Evaluating held-out validation and test splits…".into()));
    let validation_tokens = validation_corpus.read_all(MAX_EVAL_TOKENS)
        .map_err(|error| format!("could not read validation corpus: {error}"))?;    let test_tokens = test_corpus.read_all(MAX_EVAL_TOKENS)
        .map_err(|error| format!("could not read test corpus: {error}"))?;
    let validation_loss = evaluate_corpus(
        &model, &validation_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("validation evaluation failed: {error}"))?;
    let test_loss = evaluate_corpus(
        &model, &test_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("test evaluation failed: {error}"))?;
    if !validation_loss.is_finite() || !test_loss.is_finite() {
        return Err("evaluation produced a non-finite loss; candidate cannot be promoted".into());
    }
    update_run_evaluation(run_dir, validation_loss, test_loss)?;
    let _ = events.send(TrainingEvent::CandidateReady {
        run_dir: run_dir.to_path_buf(),
        steps: progress.optimizer_step,
        validation_loss,
        test_loss,
        tokens_per_second,
    });
    Ok(())
}

/// Accept the current trainer architecture and the previous released architecture.
/// Keeping both here allows interrupted runs created before the capacity increase
/// to remain recoverable without hiding checkpoints produced by the current trainer.
fn is_supported_run_architecture(config: &super::ModelConfig, vocabulary_size: usize) -> bool {
    let common = config.vocab_size == vocabulary_size
        && config.context_length == 128
        && config.num_attention_heads == 4;
    common && (
        (config.hidden_size == 96 && config.num_layers == 3 && config.intermediate_size == 192)
        || (config.hidden_size == 64 && config.num_layers == 2 && config.intermediate_size == 128)
    )
}

/// Return recoverable runs and evaluated candidates with intact local artifacts.
/// Checkpoint integrity and compatibility are verified before a run is resumed or promoted.
pub fn find_resumable_runs(runs_dir: impl AsRef<Path>) -> Result<Vec<TrainingRunInfo>, String> {
    let runs_dir = runs_dir.as_ref();
    if !runs_dir.exists() { return Ok(Vec::new()); }
    let mut runs = Vec::new();
    for entry in fs::read_dir(runs_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        if !entry.file_type().map_err(|e| e.to_string())?.is_dir() { continue; }
        let run_dir = entry.path();
        let Ok(manifest) = read_run_manifest(&run_dir) else { continue };
        if manifest.format_version != RUN_FORMAT_VERSION { continue; }
        let checkpoint = run_dir.join("model.ckpt");
        if manifest.status != "evaluated" && !checkpoint.is_file() && !checkpoint.with_file_name("model.ckpt.bak").is_file() { continue; }
        let Ok(train) = TokenCorpus::open(run_dir.join("train.tokens")) else { continue };
        let Ok(validation) = TokenCorpus::open(run_dir.join("validation.tokens")) else { continue };
        let Ok(test) = TokenCorpus::open(run_dir.join("test.tokens")) else { continue };
        if train.sha256().ok().as_deref() != Some(&manifest.train_corpus_sha256)
            || validation.sha256().ok().as_deref() != Some(&manifest.validation_corpus_sha256)
            || test.sha256().ok().as_deref() != Some(&manifest.test_corpus_sha256)
        { continue; }
        let tokenizer_bytes = match read_limited(&run_dir.join("tokenizer.json"), 4 * 1024 * 1024) {
            Ok(bytes) => bytes, Err(_) => continue,
        };
        let tokenizer: Tokenizer = match serde_json::from_slice(&tokenizer_bytes) {
            Ok(tokenizer) => tokenizer, Err(_) => continue,
        };
        let tokenizer_hash = match tokenizer_fingerprint(&tokenizer) {
            Ok(hash) => hash, Err(_) => continue,
        };
        let dataset_bytes = match read_limited(&run_dir.join("dataset-manifest.json"), 4 * 1024 * 1024) {
            Ok(bytes) => bytes, Err(_) => continue,
        };
        if hex::encode(Sha256::digest(&dataset_bytes)) != manifest.dataset_manifest_sha256 { continue; }
        let checkpoint_path = run_dir.join("model.ckpt");
        let restored = match load_checkpoint(&checkpoint_path, &tokenizer_hash, &manifest.dataset_manifest_sha256) {
            Ok(state) => state, Err(_) => continue,
        };
        let expected_optimizer_config = TrainingConfig {
            learning_rate: 3e-4,
            warmup_steps: manifest.max_steps.min(25),
            total_steps: manifest.max_steps,
            ..TrainingConfig::default()
        };
        let model_config = restored.model.config();
        let expected_identity = expected_training_run_identity().ok();
        if restored.progress.seed != manifest.seed
            || restored.optimizer.config() != &expected_optimizer_config
            || restored.progress.optimizer_step > manifest.max_steps
            || !is_supported_run_architecture(model_config, tokenizer.vocabulary_size())
            || (!restored.progress.run_config_json.is_empty()
                && Some(&restored.progress.run_config_json) != expected_identity.as_ref())
            || (restored.progress.optimizer_step > 0 && restored.progress.run_config_json.is_empty())
        { continue; }
        runs.push(TrainingRunInfo {
            run_dir,
            status: manifest.status,
            completed_steps: restored.progress.optimizer_step,
            max_steps: manifest.max_steps,
            validation_loss: manifest.validation_loss,
            test_loss: manifest.test_loss,
        });
    }
    runs.sort_by(|a,b| b.run_dir.cmp(&a.run_dir));
    Ok(runs)
}

fn read_run_manifest(run_dir: &Path) -> Result<TrainingRunManifest, String> {
    let primary = run_dir.join("run.json");
    match read_limited(&primary, 64 * 1024)
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| format!("invalid run manifest: {e}")))
    {
        Ok(manifest) => Ok(manifest),
        Err(primary_error) => {
            let backup = run_dir.join("run.json.bak");
            read_limited(&backup, 64 * 1024)
                .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|e| format!("invalid backup run manifest: {e}")))
                .map_err(|backup_error| format!("primary run manifest failed ({primary_error}); backup failed ({backup_error})"))
        }
    }
}

fn write_run_manifest(run_dir: &Path, manifest: &TrainingRunManifest) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(manifest).map_err(|e| e.to_string())?;
    write_atomic(&run_dir.join("run.json"), &bytes)
}

fn update_run_status(run_dir: &Path, status: &str) -> Result<(), String> {
    let mut manifest = read_run_manifest(run_dir)?;
    manifest.status = status.to_owned();
    write_run_manifest(run_dir, &manifest)
}

fn update_run_evaluation(run_dir: &Path, validation_loss: f32, test_loss: f32) -> Result<(), String> {
    if !validation_loss.is_finite() || !test_loss.is_finite() {
        return Err("evaluation metrics must be finite before a candidate is marked complete".into());
    }
    let mut manifest = read_run_manifest(run_dir)?;
    manifest.validation_loss = Some(validation_loss);
    manifest.test_loss = Some(test_loss);
    manifest.status = "evaluated".into();
    write_run_manifest(run_dir, &manifest)
}

fn read_limited(path: &Path, maximum: u64) -> Result<Vec<u8>, String> {
    let metadata = fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > maximum {
        return Err(format!("{} must be a non-empty regular file no larger than {maximum} bytes", path.display()));
    }
    fs::read(path).map_err(|error| error.to_string())
}

fn read_text_limited(path: &Path, maximum: u64) -> Result<String, String> {
    String::from_utf8(read_limited(path, maximum)?)
        .map_err(|error| format!("{} is not valid UTF-8: {error}", path.display()))
}

fn encode_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::new();
    for record in text.lines() {
        tokens.extend(tokenizer.encode(record).map_err(|error| error.to_string())?);
        tokens.extend(tokenizer.encode("\n").map_err(|error| error.to_string())?);
    }
    Ok(tokens)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)
        .unwrap_or_default().as_nanos();
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{nonce}", std::process::id()));
    let temp = path.with_file_name(name);
    let result = (|| -> Result<(), String> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)
            .map_err(|e| e.to_string())?;
        use std::io::Write;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        let backup = path.with_extension("json.bak");
        let had_old = path.exists();
        if had_old {
            if backup.exists() { fs::remove_file(&backup).map_err(|e| e.to_string())?; }
            fs::rename(path, &backup).map_err(|e| e.to_string())?;
        }
        if let Err(error) = fs::rename(&temp, path) {
            if had_old { let _ = fs::rename(&backup, path); }
            return Err(error.to_string());
        }
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&temp); }
    result
}

pub fn promote_candidate(run_dir: impl AsRef<Path>, active_dir: impl AsRef<Path>) -> Result<Option<PathBuf>, String> {
    let run_dir = run_dir.as_ref();
    let active_dir = active_dir.as_ref();
    let run_manifest = read_run_manifest(run_dir)?;
    if run_manifest.status != "evaluated"
        || !run_manifest.validation_loss.is_some_and(f32::is_finite)
        || !run_manifest.test_loss.is_some_and(f32::is_finite)
    {
        return Err("only a fully evaluated training run with persisted finite validation/test metrics can be promoted".into());
    }
    let tokenizer_bytes = read_limited(&run_dir.join("tokenizer.json"), 4 * 1024 * 1024)?;
    let tokenizer: Tokenizer = serde_json::from_slice(&tokenizer_bytes)
        .map_err(|error| format!("candidate tokenizer is invalid: {error}"))?;
    let tokenizer_hash = tokenizer_fingerprint(&tokenizer)?;
    let dataset_bytes = read_limited(&run_dir.join("dataset-manifest.json"), 4 * 1024 * 1024)?;
    let dataset_hash = hex::encode(Sha256::digest(&dataset_bytes));
    if dataset_hash != run_manifest.dataset_manifest_sha256 {
        return Err("candidate dataset manifest fingerprint does not match its run manifest".into());
    }
    tokenizer.validate().map_err(|error| format!("candidate tokenizer is invalid: {error}"))?;
    let train = TokenCorpus::open(run_dir.join("train.tokens"))
        .map_err(|error| format!("candidate training corpus is invalid: {error}"))?;
    let validation = TokenCorpus::open(run_dir.join("validation.tokens"))
        .map_err(|error| format!("candidate validation corpus is invalid: {error}"))?;
    let test = TokenCorpus::open(run_dir.join("test.tokens"))
        .map_err(|error| format!("candidate test corpus is invalid: {error}"))?;
    if train.sha256().map_err(|e| e.to_string())? != run_manifest.train_corpus_sha256
        || validation.sha256().map_err(|e| e.to_string())? != run_manifest.validation_corpus_sha256
        || test.sha256().map_err(|e| e.to_string())? != run_manifest.test_corpus_sha256
    {
        return Err("candidate token corpus integrity check failed; refusing promotion".into());
    }
    let verified_checkpoint = load_checkpoint(
        run_dir.join("model.ckpt"), &tokenizer_hash, &dataset_hash,
    ).map_err(|error| format!("candidate verification failed: {error}"))?;
    let validation_tokens = validation.read_all(MAX_EVAL_TOKENS)
        .map_err(|error| format!("candidate validation corpus could not be read: {error}"))?;
    let test_tokens = test.read_all(MAX_EVAL_TOKENS)
        .map_err(|error| format!("candidate test corpus could not be read: {error}"))?;
    let verified_validation = evaluate_corpus(
        &verified_checkpoint.model, &validation_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("candidate validation re-evaluation failed: {error}"))?;
    let verified_test = evaluate_corpus(
        &verified_checkpoint.model, &test_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("candidate test re-evaluation failed: {error}"))?;
    let recorded_validation = run_manifest.validation_loss.unwrap();
    let recorded_test = run_manifest.test_loss.unwrap();
    if !verified_validation.is_finite() || !verified_test.is_finite()
        || (verified_validation - recorded_validation).abs() > 1e-3
        || (verified_test - recorded_test).abs() > 1e-3
    {
        return Err("candidate evaluation no longer matches its recorded metrics; refusing promotion".into());
    }
    for file in ["tokenizer.json", "dataset-manifest.json"] {
        if !run_dir.join(file).is_file() { return Err(format!("candidate is missing {file}")); }
    }
    if !run_dir.join("model.ckpt").is_file()
        && !run_dir.join("model.ckpt.bak").is_file()
    {
        return Err("candidate is missing both primary and backup checkpoints".into());
    }
    let parent = active_dir.parent().ok_or("active model directory has no parent")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let staging = parent.join(format!("active.staging-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging).map_err(|e| e.to_string())?;
    for file in ["tokenizer.json", "dataset-manifest.json"] {
        let copied = fs::copy(run_dir.join(file), staging.join(file)).and_then(|_| {
            fs::OpenOptions::new()
                .write(true)
                .open(staging.join(file))
                .and_then(|file| file.sync_all())
        });
        if let Err(error) = copied {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("could not stage {file}: {error}"));
        }
    }
    if let Err(error) = super::save_checkpoint(
        staging.join("model.ckpt"),
        &verified_checkpoint.model,
        &verified_checkpoint.optimizer,
        verified_checkpoint.progress.clone(),
        verified_checkpoint.metadata.clone(),
    ) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("could not stage verified candidate checkpoint: {error}"));
    }
    if let Err(error) = super::NativeLanguageModel::load(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("staged candidate verification failed: {error:#}"));
    }
    let backup = if active_dir.exists() {
        let backup = parent.join(format!("active.backup-{nonce}"));
        if backup.exists() { let _ = fs::remove_dir_all(&staging); return Err("rollback path already exists".into()); }
        if let Err(error) = fs::rename(active_dir, &backup) {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("could not preserve previous active model: {error}"));
        }
        Some(backup)
    } else { None };
    if let Err(error) = fs::rename(&staging, active_dir) {
        if let Some(previous) = &backup { let _ = fs::rename(previous, active_dir); }
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("could not activate candidate: {error}"));
    }
    Ok(backup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("dragon-training-service-{}-{}",
            std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()))
    }

    #[test]
    fn run_manifest_round_trips_and_status_updates_atomically() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let manifest = TrainingRunManifest {
            format_version: RUN_FORMAT_VERSION, status: "prepared".into(),
            max_steps: 50, seed: 42, dataset_manifest_sha256: "a".repeat(64),
            train_corpus_sha256: "b".repeat(64), validation_corpus_sha256: "c".repeat(64),
            test_corpus_sha256: "d".repeat(64), created_unix_seconds: 1,
            validation_loss: None, test_loss: None,
        };
        write_run_manifest(&root, &manifest).unwrap();
        update_run_status(&root, "interrupted").unwrap();
        assert_eq!(read_run_manifest(&root).unwrap().status, "interrupted");
        update_run_evaluation(&root, 1.25, 1.5).unwrap();
        let evaluated = read_run_manifest(&root).unwrap();
        assert_eq!(evaluated.status, "evaluated");
        assert_eq!(evaluated.validation_loss, Some(1.25));
        assert_eq!(evaluated.test_loss, Some(1.5));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resumable_run_architecture_accepts_current_and_legacy_models_only() {
        let current = super::super::ModelConfig {
            vocab_size: 256, context_length: 128, hidden_size: 96,
            num_layers: 3, num_attention_heads: 4, intermediate_size: 192,
        };
        let legacy = super::super::ModelConfig {
            vocab_size: 256, context_length: 128, hidden_size: 64,
            num_layers: 2, num_attention_heads: 4, intermediate_size: 128,
        };
        let unsupported = super::super::ModelConfig {
            hidden_size: 80, ..current.clone()
        };
        assert!(is_supported_run_architecture(&current, 256));
        assert!(is_supported_run_architecture(&legacy, 256));
        assert!(!is_supported_run_architecture(&unsupported, 256));
        assert!(!is_supported_run_architecture(&current, 512));
    }

    #[test]
    fn discovers_only_runs_with_verified_checkpoint_and_corpus_artifacts() {
        let root = temp_dir();
        let run_dir = root.join("run-fixture");
        fs::create_dir_all(&run_dir).unwrap();
        let tokenizer = Tokenizer::train(["dragon recovery fixture"], 256, 2).unwrap();
        let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer).unwrap();
        fs::write(run_dir.join("tokenizer.json"), &tokenizer_bytes).unwrap();
        let dataset_bytes = br#"{"dataset":"fixture","version":1}"#;
        fs::write(run_dir.join("dataset-manifest.json"), dataset_bytes).unwrap();
        write_token_corpus(run_dir.join("train.tokens"), 0_u32..256).unwrap();
        write_token_corpus(run_dir.join("validation.tokens"), 0_u32..128).unwrap();
        write_token_corpus(run_dir.join("test.tokens"), 0_u32..128).unwrap();
        let train = TokenCorpus::open(run_dir.join("train.tokens")).unwrap();
        let validation = TokenCorpus::open(run_dir.join("validation.tokens")).unwrap();
        let test = TokenCorpus::open(run_dir.join("test.tokens")).unwrap();
        let dataset_hash = hex::encode(Sha256::digest(dataset_bytes));
        let mut model = DecoderModel::new(ModelConfig {
            vocab_size: tokenizer.vocabulary_size(), context_length: 128,
            hidden_size: 96, num_layers: 3, num_attention_heads: 4,
            intermediate_size: 192,
        }, 42).unwrap();
        let mut optimizer = AdamW::new(TrainingConfig {
            warmup_steps: 20, total_steps: 20, ..TrainingConfig::default()
        }, model.parameter_count() as usize).unwrap();
        let mut progress = TrainingProgress {
            optimizer_step: 0, tokens_processed: 0, next_batch_index: 0,
            seed: 42, run_config_json: String::new(),
        };
        let run_config = TrainingRunConfig {
            batch_size: 1, sequence_length: TRAINING_SEQUENCE_LENGTH,
            max_steps: 1, validation_interval: 0, max_validation_batches: 0,
        };
        super::super::run_training_resumable(
            &mut model, &mut optimizer, &(0_u32..256).collect::<Vec<_>>(),
            None, &run_config, &mut progress, 0, || false,
            |_, _, _| Ok(()), |_| {},
        ).unwrap();
        assert_eq!(progress.optimizer_step, 1);
        assert_eq!(progress.run_config_json, expected_training_run_identity().unwrap());
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_fingerprint(&tokenizer).unwrap(),
            dataset_manifest_sha256: dataset_hash.clone(),
            code_revision: "test".into(), created_unix_seconds: 1,
        };
        super::super::save_checkpoint(
            run_dir.join("model.ckpt"), &model, &optimizer, progress, metadata,
        ).unwrap();
        let manifest = TrainingRunManifest {
            format_version: RUN_FORMAT_VERSION, status: "interrupted".into(),
            max_steps: 20, seed: 42, dataset_manifest_sha256: dataset_hash,
            train_corpus_sha256: train.sha256().unwrap(),
            validation_corpus_sha256: validation.sha256().unwrap(),
            test_corpus_sha256: test.sha256().unwrap(),
            created_unix_seconds: 1, validation_loss: None, test_loss: None,
        };
        write_run_manifest(&run_dir, &manifest).unwrap();
        let runs = find_resumable_runs(&root).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].completed_steps, 1);
        assert_eq!(runs[0].max_steps, 20);
        assert_eq!(runs[0].validation_loss, None);
        update_run_evaluation(&run_dir, 2.0, 2.1).unwrap();
        let candidates = find_resumable_runs(&root).unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].status, "evaluated");
        assert_eq!(candidates[0].validation_loss, Some(2.0));
        assert_eq!(candidates[0].test_loss, Some(2.1));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn promotion_rejects_a_run_that_has_not_completed_evaluation() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let manifest = TrainingRunManifest {
            format_version: RUN_FORMAT_VERSION, status: "interrupted".into(),
            max_steps: 10, seed: 42, dataset_manifest_sha256: "a".repeat(64),
            train_corpus_sha256: "b".repeat(64), validation_corpus_sha256: "c".repeat(64),
            test_corpus_sha256: "d".repeat(64), created_unix_seconds: 1,
            validation_loss: None, test_loss: None,
        };
        write_run_manifest(&root, &manifest).unwrap();
        assert!(promote_candidate(&root, root.join("active")).unwrap_err().contains("fully evaluated"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn promotion_uses_verified_backup_when_primary_checkpoint_is_corrupt() {
        let root = temp_dir();
        let run_dir = root.join("candidate");
        let active_dir = root.join("active");
        fs::create_dir_all(&run_dir).unwrap();

        let tokenizer = Tokenizer::train(["dragon promotion fallback fixture"], 256, 2).unwrap();
        let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer).unwrap();
        fs::write(run_dir.join("tokenizer.json"), &tokenizer_bytes).unwrap();
        let dataset_bytes = br#"{"dataset":"promotion-fixture","version":1}"#;
        fs::write(run_dir.join("dataset-manifest.json"), dataset_bytes).unwrap();

        let model = DecoderModel::new(ModelConfig {
            vocab_size: tokenizer.vocabulary_size(),
            context_length: 128,
            hidden_size: 64,
            num_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 128,
        }, 7).unwrap();
        let optimizer = AdamW::new(TrainingConfig {
            warmup_steps: 1,
            total_steps: 1,
            ..TrainingConfig::default()
        }, model.parameter_count() as usize).unwrap();
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_fingerprint(&tokenizer).unwrap(),
            dataset_manifest_sha256: hex::encode(Sha256::digest(dataset_bytes)),
            code_revision: "promotion-fallback-test".into(),
            created_unix_seconds: 1,
        };
        let checkpoint = run_dir.join("model.ckpt");
        super::super::save_checkpoint(
            &checkpoint,
            &model,
            &optimizer,
            TrainingProgress {
                // This fixture checkpoints a freshly initialized optimizer; its
                // persisted progress must therefore remain at step zero.
                optimizer_step: 0,
                tokens_processed: 0,
                next_batch_index: 0,
                seed: 7,
                run_config_json: expected_training_run_identity().unwrap(),
            },
            metadata,
        ).unwrap();

        let tokens = vec![1_u32; 128];
        for name in ["train.tokens", "validation.tokens", "test.tokens"] {
            write_token_corpus(run_dir.join(name), tokens.clone()).unwrap();
        }
        let train = TokenCorpus::open(run_dir.join("train.tokens")).unwrap();
        let validation = TokenCorpus::open(run_dir.join("validation.tokens")).unwrap();
        let test = TokenCorpus::open(run_dir.join("test.tokens")).unwrap();
        let validation_tokens = validation.read_all(MAX_EVAL_TOKENS).unwrap();
        let test_tokens = test.read_all(MAX_EVAL_TOKENS).unwrap();
        let validation_loss = evaluate_corpus(&model, &validation_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32).unwrap();
        let test_loss = evaluate_corpus(&model, &test_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32).unwrap();
        fs::copy(&checkpoint, run_dir.join("model.ckpt.bak")).unwrap();
        fs::write(&checkpoint, b"corrupt-primary-checkpoint").unwrap();
        write_run_manifest(&run_dir, &TrainingRunManifest {
            format_version: RUN_FORMAT_VERSION,
            status: "evaluated".into(),
            max_steps: 1,
            seed: 7,
            dataset_manifest_sha256: hex::encode(Sha256::digest(dataset_bytes)),
            train_corpus_sha256: train.sha256().unwrap(),
            validation_corpus_sha256: validation.sha256().unwrap(),
            test_corpus_sha256: test.sha256().unwrap(),
            created_unix_seconds: 1,
            validation_loss: Some(validation_loss),
            test_loss: Some(test_loss),
        }).unwrap();

        promote_candidate(&run_dir, &active_dir).unwrap();
        assert!(super::super::NativeLanguageModel::load(&active_dir).is_ok());
        assert!(active_dir.join("model.ckpt").is_file());

        // A candidate that was evaluated previously must not be promotable
        // after one of its immutable evaluation artifacts has changed.
        let validation_path = run_dir.join("validation.tokens");
        let mut changed = fs::read(&validation_path).unwrap();
        let last = changed.len() - 1;
        changed[last] ^= 0x01;
        fs::write(&validation_path, changed).unwrap();
        let untouched_active = root.join("active-after-tamper");
        assert!(promote_candidate(&run_dir, &untouched_active)
            .unwrap_err().contains("candidate validation corpus is invalid"));
        assert!(!untouched_active.exists());
        assert!(super::super::NativeLanguageModel::load(&active_dir).is_ok());
        fs::remove_dir_all(root).unwrap();
    }

}
