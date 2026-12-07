//! Versioned, integrity-checked local checkpoints for resumable training.
//! Keep checkpoint files in Dragon's ignored local data directory, never Git.
use super::{AdamW, AdamWState, DecoderModel, ModelConfig, Tokenizer, TrainingConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}, time::{SystemTime, UNIX_EPOCH}};

const VERSION: u32 = 1;
const MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingProgress {
    pub optimizer_step: u64,
    pub tokens_processed: u64,
    pub next_batch_index: u64,
    pub seed: u64,
    pub run_config_json: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub tokenizer_sha256: String,
    pub dataset_manifest_sha256: String,
    pub code_revision: String,
    pub created_unix_seconds: u64,
}

#[derive(Serialize, Deserialize)]
struct Payload {
    version: u32,
    model_config: ModelConfig,
    parameters: Vec<f32>,
    optimizer_config: TrainingConfig,
    optimizer_state: AdamWState,
    progress: TrainingProgress,
    metadata: CheckpointMetadata,
}
#[derive(Serialize, Deserialize)]
struct Envelope {
    version: u32,
    sha256: String,
    payload: String,
}

pub struct RestoredTrainingState {
    pub model: DecoderModel,
    pub optimizer: AdamW,
    pub progress: TrainingProgress,
    pub metadata: CheckpointMetadata,
}

/// Fingerprint the serialized tokenizer artifact using SHA-256.
pub fn tokenizer_fingerprint(tokenizer: &Tokenizer) -> Result<String, String> {
    let bytes = serde_json::to_vec(tokenizer).map_err(|e| e.to_string())?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

/// Write a complete checkpoint through a synced temporary sibling file.
/// Existing checkpoints are retained as a .bak while replacement is committed.
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model: &DecoderModel,
    optimizer: &AdamW,
    progress: TrainingProgress,
    metadata: CheckpointMetadata,
) -> Result<(), String> {
    if progress.optimizer_step != optimizer.state().step {
        return Err("checkpoint progress step does not match optimizer state".into());
    }
    for hash in [&metadata.tokenizer_sha256, &metadata.dataset_manifest_sha256] {
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("checkpoint fingerprints must be 64-character SHA-256 hex".into());
        }
    }
    let payload = Payload {
        version: VERSION,
        model_config: model.config().clone(),
        parameters: model.checkpoint_parameters(),
        optimizer_config: optimizer.config().clone(),
        optimizer_state: optimizer.state().clone(),
        progress,
        metadata,
    };
    if !payload.parameters.iter().all(|v| v.is_finite()) {
        return Err("cannot checkpoint non-finite model parameters".into());
    }
    let payload = serde_json::to_string(&payload).map_err(|e| e.to_string())?;
    let envelope = Envelope {
        version: VERSION,
        sha256: hex::encode(Sha256::digest(payload.as_bytes())),
        payload,
    };
    let bytes = serde_json::to_vec(&envelope).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_BYTES { return Err("checkpoint exceeds size limit".into()); }

    let path = path.as_ref();
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let temp = sibling(path, &format!(".tmp-{}-{nonce}", std::process::id()));
    let backup = sibling(path, ".bak");
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        let had_old = path.exists();
        if had_old {
            if backup.exists() { fs::remove_file(&backup).map_err(|e| e.to_string())?; }
            fs::rename(path, &backup).map_err(|e| e.to_string())?;
        }
        if let Err(error) = fs::rename(&temp, path) {
            if had_old { let _ = fs::rename(&backup, path); }
            return Err(error.to_string());
        }
        if let Ok(dir) = fs::File::open(parent) { let _ = dir.sync_all(); }
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&temp); }
    result
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

/// Restore only when the tokenizer and dataset manifest match the saved run.
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    tokenizer_hash: &str,
    dataset_hash: &str,
) -> Result<RestoredTrainingState, String> {
    let path = path.as_ref();
    let size = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size == 0 || size > MAX_BYTES { return Err("checkpoint size is invalid".into()); }
    let mut bytes = Vec::with_capacity(size as usize);
    fs::File::open(path).map_err(|e| e.to_string())?
        .take(MAX_BYTES + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_BYTES { return Err("checkpoint exceeds size limit".into()); }
    let envelope: Envelope = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if envelope.version != VERSION { return Err(format!("unsupported checkpoint version {}", envelope.version)); }
    if hex::encode(Sha256::digest(envelope.payload.as_bytes())) != envelope.sha256 {
        return Err("checkpoint integrity check failed".into());
    }
    let saved: Payload = serde_json::from_str(&envelope.payload).map_err(|e| e.to_string())?;
    if saved.version != VERSION { return Err(format!("unsupported payload version {}", saved.version)); }
    if saved.metadata.tokenizer_sha256 != tokenizer_hash { return Err("tokenizer fingerprint mismatch".into()); }
    if saved.metadata.dataset_manifest_sha256 != dataset_hash { return Err("dataset manifest fingerprint mismatch".into()); }
    if saved.progress.optimizer_step != saved.optimizer_state.step {
        return Err("checkpoint progress and optimizer step disagree".into());
    }
    if !saved.parameters.iter().all(|v| v.is_finite()) {
        return Err("checkpoint contains non-finite weights".into());
    }
    let mut model = DecoderModel::new(saved.model_config, saved.progress.seed)
        .map_err(|e| e.to_string())?;
    model.restore_checkpoint_parameters(&saved.parameters).map_err(|e| e.to_string())?;
    let optimizer = AdamW::from_state(saved.optimizer_config, saved.optimizer_state,
        model.parameter_count() as usize).map_err(|e| e.to_string())?;
    Ok(RestoredTrainingState { model, optimizer, progress: saved.progress, metadata: saved.metadata })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::ModelConfig;

    fn fixture() -> (DecoderModel, AdamW, String, String, TrainingProgress, CheckpointMetadata) {
        let config = ModelConfig { vocab_size: 256, context_length: 8, hidden_size: 8,
            num_layers: 1, num_attention_heads: 2, intermediate_size: 16 };
        let model = DecoderModel::new(config, 19).unwrap();
        let optimizer = AdamW::new(TrainingConfig { warmup_steps: 0, total_steps: 8,
            ..TrainingConfig::default() }, model.parameter_count() as usize).unwrap();
        let tokenizer = Tokenizer::train(["dragon checkpoint"], 256, 2).unwrap();
        let token_hash = tokenizer_fingerprint(&tokenizer).unwrap();
        let dataset_hash = "a".repeat(64);
        let progress = TrainingProgress { optimizer_step: 0, tokens_processed: 0,
            next_batch_index: 0, seed: 19, run_config_json: "{}".into() };
        let metadata = CheckpointMetadata { tokenizer_sha256: token_hash.clone(),
            dataset_manifest_sha256: dataset_hash.clone(), code_revision: "test".into(),
            created_unix_seconds: 1 };
        (model, optimizer, token_hash, dataset_hash, progress, metadata)
    }

    #[test]
    fn checkpoint_round_trip_restores_parameters_and_optimizer() {
        let (model, optimizer, th, dh, progress, metadata) = fixture();
        let path = std::env::temp_dir().join(format!("dragon-ckpt-{}.json", std::process::id()));
        save_checkpoint(&path, &model, &optimizer, progress, metadata).unwrap();
        let restored = load_checkpoint(&path, &th, &dh).unwrap();
        assert_eq!(restored.model.checkpoint_parameters(), model.checkpoint_parameters());
        assert_eq!(restored.optimizer.state(), optimizer.state());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(sibling(&path, ".bak"));
    }

    #[test]
    fn rejects_wrong_dataset_and_truncated_checkpoint() {
        let (model, optimizer, th, dh, progress, metadata) = fixture();
        let path = std::env::temp_dir().join(format!("dragon-ckpt-bad-{}.json", std::process::id()));
        save_checkpoint(&path, &model, &optimizer, progress, metadata).unwrap();
        assert!(load_checkpoint(&path, &th, &"b".repeat(64)).is_err());
        fs::write(&path, b"{").unwrap();
        assert!(load_checkpoint(&path, &th, &dh).is_err());
        let _ = fs::remove_file(&path);
    }
}
