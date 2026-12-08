//! Background end-to-end training jobs for Dragon's native model.
//!
//! Dataset files, token corpora, tokenizer artifacts, and checkpoints stay in
//! the user's data directory. The worker is cancellable/pausable and emits
//! progress without blocking the desktop UI.
use super::{
    evaluate_corpus, run_training_from_token_corpus, write_token_corpus, AdamW,
    CheckpointMetadata, DecoderModel, ModelConfig, TokenCorpus, Tokenizer,
    TrainingConfig, TrainingProgress, TrainingRunConfig,
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU8, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const CONTROL_RUNNING: u8 = 0;
const CONTROL_PAUSED: u8 = 1;
const CONTROL_STOP: u8 = 2;
const MAX_TRAIN_BYTES: u64 = 2 * 1024 * 1024;
const MAX_EVAL_BYTES: u64 = 512 * 1024;
const TOKENIZER_VOCABULARY: usize = 512;
const TRAINING_SEQUENCE_LENGTH: usize = 64;

#[derive(Clone, Debug)]
pub struct TrainingJobConfig {
    pub dataset_dir: PathBuf,
    pub runs_dir: PathBuf,
    pub max_steps: u64,
    pub seed: u64,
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
    control: Arc<AtomicU8>,
}

impl TrainingJob {
    pub fn start(config: TrainingJobConfig) -> Self {
        let (sender, receiver) = mpsc::channel();
        let control = Arc::new(AtomicU8::new(CONTROL_RUNNING));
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

    pub fn pause(&self) {
        self.control.store(CONTROL_PAUSED, Ordering::Release);
    }

    pub fn resume(&self) {
        self.control.store(CONTROL_RUNNING, Ordering::Release);
    }

    pub fn stop(&self) {
        self.control.store(CONTROL_STOP, Ordering::Release);
    }

    pub fn try_recv(&self) -> Result<TrainingEvent, mpsc::TryRecvError> {
        self.receiver.try_recv()
    }

    pub fn is_stopped(&self) -> bool {
        self.control.load(Ordering::Acquire) == CONTROL_STOP
    }
}

fn run_job(
    config: TrainingJobConfig,
    control: Arc<AtomicU8>,
    events: Sender<TrainingEvent>,
) -> Result<(), String> {
    if config.max_steps == 0 || config.max_steps > 100_000 {
        return Err("training steps must be between 1 and 100,000".into());
    }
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
    let _ = events.send(TrainingEvent::Preparing("Learning a byte-BPE tokenizer…".into()));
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
    fs::write(run_dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    fs::write(run_dir.join("dataset-manifest.json"), &manifest_bytes)
        .map_err(|error| error.to_string())?;
    let train_corpus_path = run_dir.join("train.tokens");
    write_token_corpus(&train_corpus_path, train_tokens.iter().copied())
        .map_err(|error| error.to_string())?;
    drop(train_tokens);
    let training_corpus = TokenCorpus::open(&train_corpus_path)
        .map_err(|error| error.to_string())?;

    let model_config = ModelConfig {
        vocab_size: tokenizer.vocabulary_size(),
        context_length: 128,
        hidden_size: 64,
        num_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
    };
    model_config.validate().map_err(|error| error.to_string())?;
    let mut model = DecoderModel::new(model_config, config.seed)
        .map_err(|error| error.to_string())?;
    let training_config = TrainingConfig {
        learning_rate: 3e-4,
        warmup_steps: config.max_steps.min(25),
        total_steps: config.max_steps,
        ..TrainingConfig::default()
    };
    let mut optimizer = AdamW::new(training_config, model.parameter_count() as usize)
        .map_err(|error| error.to_string())?;
    let tokenizer_hash = super::tokenizer_fingerprint(&tokenizer)?;
    let dataset_hash = hex::encode(Sha256::digest(&manifest_bytes));
    let metadata = CheckpointMetadata {
        tokenizer_sha256: tokenizer_hash,
        dataset_manifest_sha256: dataset_hash,
        code_revision: env!("CARGO_PKG_VERSION").to_owned(),
        created_unix_seconds: stamp,
    };
    let checkpoint_path = run_dir.join("model.ckpt");
    let mut progress = TrainingProgress {
        optimizer_step: 0,
        tokens_processed: 0,
        next_batch_index: 0,
        seed: config.seed,
        run_config_json: String::new(),
    };
    let run_config = TrainingRunConfig {
        batch_size: 1,
        sequence_length: TRAINING_SEQUENCE_LENGTH,
        max_steps: config.max_steps,
        validation_interval: 0,
        max_validation_batches: 0,
    };
    let pause_state = Arc::clone(&control);
    let pause_events = events.clone();
    let training_summary = run_training_from_token_corpus(
        &mut model,
        &mut optimizer,
        &training_corpus,
        &run_config,
        &mut progress,
        100,
        move || {
            let mut announced_pause = false;
            loop {
                match pause_state.load(Ordering::Acquire) {
                    CONTROL_STOP => return true,
                    CONTROL_PAUSED => {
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
            super::save_checkpoint(
                &checkpoint_path, model, optimizer, progress.clone(), metadata.clone(),
            )
        },
        |metrics| { let _ = events.send(TrainingEvent::Progress(metrics.clone())); },
    ).map_err(|error| error.to_string())?;

    if training_summary.steps_completed == 0 {
        let _ = events.send(TrainingEvent::Stopped {
            checkpoint: Some(run_dir.clone()),
            steps: 0,
        });
        return Ok(());
    }
    if training_summary.stopped_early {
        let _ = events.send(TrainingEvent::Stopped {
            checkpoint: Some(run_dir),
            steps: training_summary.steps_completed,
        });
        return Ok(());
    }

    let _ = events.send(TrainingEvent::Preparing("Evaluating held-out validation and test splits…".into()));
    let validation_loss = evaluate_corpus(
        &model, &validation_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("validation evaluation failed: {error}"))?;
    let test_loss = evaluate_corpus(
        &model, &test_tokens, 1, TRAINING_SEQUENCE_LENGTH, 32,
    ).map_err(|error| format!("test evaluation failed: {error}"))?;
    if !validation_loss.is_finite() || !test_loss.is_finite() {
        return Err("evaluation produced a non-finite loss; candidate cannot be promoted".into());
    }
    let _ = events.send(TrainingEvent::CandidateReady {
        run_dir,
        steps: training_summary.steps_completed,
        validation_loss,
        test_loss,
        tokens_per_second: training_summary.tokens_per_second,
    });
    Ok(())
}

fn read_limited(path: &Path, maximum: u64) -> Result<Vec<u8>, String> {
    let metadata = fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > maximum {
        return Err(format!("{} must be a non-empty regular file no larger than {maximum} bytes", path.display()));
    }
    fs::read(path).map_err(|error| error.to_string())
}

fn read_text_limited(path: &Path, maximum: u64) -> Result<String, String> {
    let bytes = read_limited(path, maximum)?;
    String::from_utf8(bytes).map_err(|error| format!("{} is not valid UTF-8: {error}", path.display()))
}

fn encode_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::new();
    for record in text.lines() {
        tokens.extend(tokenizer.encode(record).map_err(|error| error.to_string())?);
        tokens.extend(tokenizer.encode("\n").map_err(|error| error.to_string())?);
    }
    Ok(tokens)
}

/// Promote a fully evaluated candidate as an atomic artifact set. The prior
/// active directory is retained as a timestamped rollback directory.
pub fn promote_candidate(run_dir: impl AsRef<Path>, active_dir: impl AsRef<Path>) -> Result<Option<PathBuf>, String> {
    let run_dir = run_dir.as_ref();
    let active_dir = active_dir.as_ref();
    super::NativeLanguageModel::load(run_dir)
        .map_err(|error| format!("candidate verification failed: {error:#}"))?;
    for file in ["tokenizer.json", "dataset-manifest.json", "model.ckpt"] {
        let path = run_dir.join(file);
        if !path.is_file() {
            return Err(format!("candidate is missing {}", path.display()));
        }
    }
    let parent = active_dir.parent().ok_or("active model directory has no parent")?;
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)
        .unwrap_or_default().as_nanos();
    let staging = parent.join(format!("active.staging-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging).map_err(|error| error.to_string())?;
    for file in ["tokenizer.json", "dataset-manifest.json", "model.ckpt"] {
        let copied = fs::copy(run_dir.join(file), staging.join(file)).and_then(|_| {
            // Windows requires a writable handle for FlushFileBuffers/sync_all.
            // Opening the copied file read-only succeeds, but sync_all then fails
            // with ERROR_ACCESS_DENIED on Windows CI and some Windows filesystems.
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
    // Verify the bytes that will actually become active, not just the source.
    if let Err(error) = super::NativeLanguageModel::load(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("staged copy failed verification: {error:#}"));
    }
    let backup = if active_dir.exists() {
        let backup = parent.join(format!("active.backup-{nonce}"));
        if backup.exists() {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("rollback path already exists: {}", backup.display()));
        }
        if let Err(error) = fs::rename(active_dir, &backup) {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("could not preserve previous active model: {error}"));
        }
        Some(backup)
    } else {
        None
    };
    if let Err(error) = fs::rename(&staging, active_dir) {
        if let Some(previous) = &backup {
            let _ = fs::rename(previous, active_dir);
        }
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
        std::env::temp_dir().join(format!(
            "dragon-training-service-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ))
    }

    #[test]
    fn promotion_verifies_candidate_and_preserves_previous_active_artifact_set() {
        use super::super::{save_checkpoint, tokenizer_fingerprint, CheckpointMetadata, ModelConfig};
        use sha2::{Digest, Sha256};
        let root = temp_dir();
        let run = root.join("run");
        let active = root.join("models").join("active");
        fs::create_dir_all(&run).unwrap();
        let tokenizer = Tokenizer::train(["Dragon local model"], 256, 2).unwrap();
        fs::write(run.join("tokenizer.json"), serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let manifest = br#"{"dataset":"fixture","version":1}"#;
        fs::write(run.join("dataset-manifest.json"), manifest).unwrap();
        let model = DecoderModel::new(ModelConfig {
            vocab_size: tokenizer.vocabulary_size(), context_length: 8,
            hidden_size: 8, num_layers: 1, num_attention_heads: 2,
            intermediate_size: 16,
        }, 9).unwrap();
        let optimizer = AdamW::new(TrainingConfig {
            warmup_steps: 0, total_steps: 2, ..TrainingConfig::default()
        }, model.parameter_count() as usize).unwrap();
        let progress = TrainingProgress {
            optimizer_step: 0, tokens_processed: 0, next_batch_index: 0,
            seed: 9, run_config_json: "{}".into(),
        };
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_fingerprint(&tokenizer).unwrap(),
            dataset_manifest_sha256: hex::encode(Sha256::digest(manifest)),
            code_revision: "test".into(), created_unix_seconds: 1,
        };
        save_checkpoint(run.join("model.ckpt"), &model, &optimizer, progress, metadata).unwrap();
        fs::create_dir_all(&active).unwrap();
        fs::write(active.join("old-model"), b"keep").unwrap();
        let backup = promote_candidate(&run, &active).unwrap().unwrap();
        assert!(backup.join("old-model").is_file());
        assert!(active.join("model.ckpt").is_file());
        assert!(super::super::NativeLanguageModel::load(&active).is_ok());
        assert!(!active.join("old-model").exists());
        fs::remove_dir_all(root).unwrap();
    }}
