//! Compact, versioned checkpoints for local Dragon training.
//!
//! Checkpoints use a small JSON metadata header followed by little-endian f32
//! arrays. This avoids the multi-gigabyte expansion and duplicate allocations
//! of JSON-encoded model weights. Files are local artifacts and never belong in Git.
use super::{
    AdamW, AdamWState, DecoderModel, ModelConfig, Tokenizer, TrainingConfig,
    MAX_REFERENCE_MODEL_PARAMETERS,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const VERSION: u32 = 1;
const MAGIC: &[u8; 8] = b"DRGNCKP1";
const HEADER_BYTES: u64 = 24;
const CHECKSUM_BYTES: u64 = 32;
const MAX_METADATA_BYTES: u64 = 1024 * 1024;
// A 64M-parameter model needs about 768 MiB for weights and two AdamW moments.
// This cap leaves room for the model and working buffers on a 4 GiB machine.
const MAX_CHECKPOINT_PARAMETERS: u64 = 64_000_000;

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
struct PayloadMetadata {
    version: u32,
    model_config: ModelConfig,
    optimizer_config: TrainingConfig,
    progress: TrainingProgress,
    metadata: CheckpointMetadata,
}

pub struct RestoredTrainingState {
    pub model: DecoderModel,
    pub optimizer: AdamW,
    pub progress: TrainingProgress,
    pub metadata: CheckpointMetadata,
}

/// Fingerprint the serialized tokenizer artifact using SHA-256.
pub fn tokenizer_fingerprint(tokenizer: &Tokenizer) -> Result<String, String> {
    let bytes = serde_json::to_vec(tokenizer).map_err(|error| error.to_string())?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

/// Persist a checkpoint using a compact binary weight/moment payload and a
/// streaming SHA-256 checksum. A previous checkpoint is retained as a .bak.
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
    validate_fingerprint(&metadata.tokenizer_sha256)?;
    validate_fingerprint(&metadata.dataset_manifest_sha256)?;

    let parameter_count = model.parameter_count();
    if parameter_count > MAX_CHECKPOINT_PARAMETERS
        || parameter_count > MAX_REFERENCE_MODEL_PARAMETERS
    {
        return Err("model exceeds the checkpoint parameter limit".into());
    }
    let parameter_count_usize = usize::try_from(parameter_count)
        .map_err(|_| "checkpoint parameter count does not fit this platform".to_string())?;
    optimizer.state().validate(parameter_count_usize)
        .map_err(|error| error.to_string())?;

    let payload_metadata = PayloadMetadata {
        version: VERSION,
        model_config: model.config().clone(),
        optimizer_config: optimizer.config().clone(),
        progress,
        metadata,
    };
    let metadata_bytes = serde_json::to_vec(&payload_metadata)
        .map_err(|error| error.to_string())?;
    if metadata_bytes.len() as u64 > MAX_METADATA_BYTES {
        return Err("checkpoint metadata exceeds size limit".into());
    }

    let arrays_bytes = parameter_count.checked_mul(12)
        .ok_or_else(|| "checkpoint array size overflow".to_string())?;
    let total_bytes = HEADER_BYTES
        .checked_add(metadata_bytes.len() as u64)
        .and_then(|value| value.checked_add(arrays_bytes))
        .and_then(|value| value.checked_add(CHECKSUM_BYTES))
        .ok_or_else(|| "checkpoint size overflow".to_string())?;
    if total_bytes > HEADER_BYTES + MAX_METADATA_BYTES
        + MAX_CHECKPOINT_PARAMETERS * 12 + CHECKSUM_BYTES
    {
        return Err("checkpoint exceeds size limit".into());
    }

    let parameters = model.checkpoint_parameters();
    if parameters.len() != parameter_count_usize
        || !parameters.iter().all(|value| value.is_finite())
    {
        return Err("model checkpoint parameters are invalid".into());
    }

    let path = path.as_ref();
    let parent = path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)
        .unwrap_or_default().as_nanos();
    let temp = sibling(path, &format!(".tmp-{}-{nonce}", std::process::id()));
    let backup = sibling(path, ".bak");

    let result = (|| -> Result<(), String> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|error| error.to_string())?;
        let mut hasher = Sha256::new();
        let mut header = Vec::with_capacity(HEADER_BYTES as usize);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&(metadata_bytes.len() as u64).to_le_bytes());
        header.extend_from_slice(&parameter_count.to_le_bytes());
        write_hashed(&mut file, &mut hasher, &header)?;
        write_hashed(&mut file, &mut hasher, &metadata_bytes)?;
        write_f32_values(&mut file, &mut hasher, &parameters)?;
        write_f32_values(&mut file, &mut hasher, &optimizer.state().first_moment)?;
        write_f32_values(&mut file, &mut hasher, &optimizer.state().second_moment)?;
        let checksum = hasher.finalize();
        file.write_all(&checksum).map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())?;
        drop(file);

        // Never discard an existing recovery checkpoint before the new
        // primary is installed. It may be the only intact copy when the
        // primary was damaged by an interrupted write.
        let had_old = path.exists();
        let had_backup = backup.exists();
        if had_old && !had_backup {
            fs::rename(path, &backup).map_err(|error| error.to_string())?;
        } else if had_old {
            fs::remove_file(path).map_err(|error| error.to_string())?;
        }
        if let Err(error) = fs::rename(&temp, path) {
            if !path.exists() && backup.exists() {
                let _ = fs::rename(&backup, path);
            }
            return Err(error.to_string());
        }
        if let Ok(directory) = fs::File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn checked_parameter_count(config: &ModelConfig) -> Result<u64, String> {
    config.validate().map_err(|error| error.to_string())?;
    let vocab = u64::try_from(config.vocab_size)
        .map_err(|_| "vocabulary size overflow".to_string())?;
    let hidden = u64::try_from(config.hidden_size)
        .map_err(|_| "hidden size overflow".to_string())?;
    let intermediate = u64::try_from(config.intermediate_size)
        .map_err(|_| "intermediate size overflow".to_string())?;
    let layers = u64::try_from(config.num_layers)
        .map_err(|_| "layer count overflow".to_string())?;
    let embeddings = vocab.checked_mul(hidden)
        .ok_or_else(|| "embedding parameter count overflow".to_string())?;
    let attention = hidden.checked_mul(hidden)
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| "attention parameter count overflow".to_string())?;
    let feed_forward = hidden.checked_mul(intermediate)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| "feed-forward parameter count overflow".to_string())?;
    let norms = hidden.checked_mul(2)
        .ok_or_else(|| "normalization parameter count overflow".to_string())?;
    let per_layer = attention.checked_add(feed_forward)
        .and_then(|value| value.checked_add(norms))
        .ok_or_else(|| "layer parameter count overflow".to_string())?;
    embeddings.checked_add(layers.checked_mul(per_layer)
        .ok_or_else(|| "model parameter count overflow".to_string())?)
        .and_then(|value| value.checked_add(hidden))
        .ok_or_else(|| "model parameter count overflow".to_string())
}

fn validate_fingerprint(value: &str) -> Result<(), String> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("checkpoint fingerprints must be 64-character SHA-256 hex".into());
    }
    Ok(())
}

fn write_hashed(
    file: &mut fs::File,
    hasher: &mut Sha256,
    bytes: &[u8],
) -> Result<(), String> {
    hasher.update(bytes);
    file.write_all(bytes).map_err(|error| error.to_string())
}

fn write_f32_values(
    file: &mut fs::File,
    hasher: &mut Sha256,
    values: &[f32],
) -> Result<(), String> {
    const FLOATS_PER_CHUNK: usize = 8_192;
    let mut bytes = Vec::with_capacity(FLOATS_PER_CHUNK * 4);
    for chunk in values.chunks(FLOATS_PER_CHUNK) {
        bytes.clear();
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        write_hashed(file, hasher, &bytes)?;
    }
    Ok(())
}

fn read_f32_values(
    file: &mut fs::File,
    hasher: &mut Sha256,
    count: usize,
) -> Result<Vec<f32>, String> {
    const FLOATS_PER_CHUNK: usize = 8_192;
    let mut values = Vec::with_capacity(count);
    let mut bytes = vec![0_u8; FLOATS_PER_CHUNK * 4];
    let mut remaining = count;
    while remaining > 0 {
        let floats = remaining.min(FLOATS_PER_CHUNK);
        let byte_count = floats * 4;
        file.read_exact(&mut bytes[..byte_count])
            .map_err(|error| error.to_string())?;
        hasher.update(&bytes[..byte_count]);
        for encoded in bytes[..byte_count].chunks_exact(4) {
            values.push(f32::from_le_bytes([
                encoded[0], encoded[1], encoded[2], encoded[3],
            ]));
        }
        remaining -= floats;
    }
    Ok(values)
}

/// Restore the primary checkpoint, falling back to its previous backup if needed.
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    tokenizer_hash: &str,
    dataset_hash: &str,
) -> Result<RestoredTrainingState, String> {
    load_checkpoint_with_origin(path, tokenizer_hash, dataset_hash).map(|(restored, _)| restored)
}

/// Restore a checkpoint and report which on-disk artifact actually supplied it.
/// Callers that persist provenance must fingerprint this path, not assume the
/// primary file was used when recovery transparently selected the .bak.
pub fn load_checkpoint_with_origin(
    path: impl AsRef<Path>,
    tokenizer_hash: &str,
    dataset_hash: &str,
) -> Result<(RestoredTrainingState, PathBuf), String> {
    let path = path.as_ref();
    match load_checkpoint_file(path, tokenizer_hash, dataset_hash) {
        Ok(restored) => Ok((restored, path.to_path_buf())),
        Err(primary_error) => {
            let backup = sibling(path, ".bak");
            if !backup.exists() {
                return Err(primary_error);
            }
            load_checkpoint_file(&backup, tokenizer_hash, dataset_hash)
                .map(|restored| (restored, backup.clone()))
                .map_err(|backup_error| {
                    format!(
                        "primary checkpoint failed ({primary_error}); backup also failed ({backup_error})"
                    )
                })
        }
    }
}

/// Restore a specific checkpoint file after verifying its integrity and compatibility.
fn load_checkpoint_file(
    path: &Path,
    tokenizer_hash: &str,
    dataset_hash: &str,
) -> Result<RestoredTrainingState, String> {
    validate_fingerprint(tokenizer_hash)?;
    validate_fingerprint(dataset_hash)?;
    let file_size = fs::metadata(path).map_err(|error| error.to_string())?.len();
    if file_size < HEADER_BYTES + CHECKSUM_BYTES {
        return Err("checkpoint is truncated".into());
    }
    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    let mut hasher = Sha256::new();

    let mut header = [0_u8; HEADER_BYTES as usize];
    file.read_exact(&mut header).map_err(|error| error.to_string())?;
    hasher.update(header);
    if &header[..8] != MAGIC {
        return Err("checkpoint magic/version marker is invalid".into());
    }
    let metadata_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let parameter_count = u64::from_le_bytes(header[16..24].try_into().unwrap());
    if metadata_len == 0 || metadata_len > MAX_METADATA_BYTES
        || parameter_count == 0 || parameter_count > MAX_CHECKPOINT_PARAMETERS
    {
        return Err("checkpoint header contains invalid sizes".into());
    }
    let expected_size = HEADER_BYTES
        .checked_add(metadata_len)
        .and_then(|value| value.checked_add(parameter_count.checked_mul(12)?))
        .and_then(|value| value.checked_add(CHECKSUM_BYTES))
        .ok_or_else(|| "checkpoint size overflow".to_string())?;
    if file_size != expected_size {
        return Err("checkpoint length does not match its header".into());
    }

    let metadata_size = usize::try_from(metadata_len)
        .map_err(|_| "checkpoint metadata is too large for this platform".to_string())?;
    let mut metadata_bytes = vec![0_u8; metadata_size];
    file.read_exact(&mut metadata_bytes).map_err(|error| error.to_string())?;
    hasher.update(&metadata_bytes);
    let saved: PayloadMetadata = serde_json::from_slice(&metadata_bytes)
        .map_err(|error| error.to_string())?;
    if saved.version != VERSION {
        return Err(format!("unsupported checkpoint version {}", saved.version));
    }
    if saved.metadata.tokenizer_sha256 != tokenizer_hash {
        return Err("tokenizer fingerprint mismatch".into());
    }
    if saved.metadata.dataset_manifest_sha256 != dataset_hash {
        return Err("dataset manifest fingerprint mismatch".into());
    }

    let expected_parameters = checked_parameter_count(&saved.model_config)?;
    if expected_parameters != parameter_count {
        return Err("checkpoint parameter count does not match model configuration".into());
    }
    let count = usize::try_from(parameter_count)
        .map_err(|_| "checkpoint parameter count does not fit this platform".to_string())?;

    let parameters = read_f32_values(&mut file, &mut hasher, count)?;
    let first_moment = read_f32_values(&mut file, &mut hasher, count)?;
    let second_moment = read_f32_values(&mut file, &mut hasher, count)?;
    let mut expected_checksum = [0_u8; CHECKSUM_BYTES as usize];
    file.read_exact(&mut expected_checksum).map_err(|error| error.to_string())?;
    let actual_checksum = hasher.finalize();
    if actual_checksum[..] != expected_checksum[..] {
        return Err("checkpoint integrity check failed".into());
    }

    if !parameters.iter().all(|value| value.is_finite()) {
        return Err("checkpoint contains non-finite model weights".into());
    }
    let optimizer_state = AdamWState {
        step: saved.progress.optimizer_step,
        first_moment,
        second_moment,
    };
    optimizer_state.validate(count).map_err(|error| error.to_string())?;

    let mut model = DecoderModel::new(saved.model_config, saved.progress.seed)
        .map_err(|error| error.to_string())?;
    model.restore_checkpoint_parameters(&parameters)
        .map_err(|error| error.to_string())?;
    let optimizer = AdamW::from_state(
        saved.optimizer_config,
        optimizer_state,
        count,
    ).map_err(|error| error.to_string())?;

    Ok(RestoredTrainingState {
        model,
        optimizer,
        progress: saved.progress,
        metadata: saved.metadata,
    })
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::ModelConfig;

    fn fixture() -> (DecoderModel, AdamW, String, String, TrainingProgress, CheckpointMetadata) {
        let config = ModelConfig {
            vocab_size: 256,
            context_length: 8,
            hidden_size: 8,
            num_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
        };
        let model = DecoderModel::new(config, 19).unwrap();
        let optimizer = AdamW::new(
            TrainingConfig { warmup_steps: 0, total_steps: 8, ..TrainingConfig::default() },
            model.parameter_count() as usize,
        ).unwrap();
        let tokenizer = Tokenizer::train(["dragon checkpoint"], 256, 2).unwrap();
        let token_hash = tokenizer_fingerprint(&tokenizer).unwrap();
        let dataset_hash = "a".repeat(64);
        let progress = TrainingProgress {
            optimizer_step: 0,
            tokens_processed: 0,
            next_batch_index: 0,
            seed: 19,
            run_config_json: "{}".into(),
        };
        let metadata = CheckpointMetadata {
            tokenizer_sha256: token_hash.clone(),
            dataset_manifest_sha256: dataset_hash.clone(),
            code_revision: "test".into(),
            created_unix_seconds: 1,
        };
        (model, optimizer, token_hash, dataset_hash, progress, metadata)
    }

    fn temp_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dragon-{label}-{}-{}.ckpt",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos(),
        ))
    }

    #[test]
    fn checkpoint_round_trip_restores_parameters_and_optimizer() {
        let (model, optimizer, tokenizer_hash, dataset_hash, progress, metadata) = fixture();
        let path = temp_path("roundtrip");
        save_checkpoint(&path, &model, &optimizer, progress, metadata).unwrap();
        let restored = load_checkpoint(&path, &tokenizer_hash, &dataset_hash).unwrap();
        assert_eq!(restored.model.checkpoint_parameters(), model.checkpoint_parameters());
        assert_eq!(restored.optimizer.state(), optimizer.state());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(sibling(&path, ".bak"));
    }

    #[test]
    fn rejects_wrong_dataset_truncated_and_corrupted_checkpoints() {
        let (model, optimizer, tokenizer_hash, dataset_hash, progress, metadata) = fixture();
        let path = temp_path("corrupt");
        save_checkpoint(&path, &model, &optimizer, progress, metadata).unwrap();
        assert!(load_checkpoint(&path, &tokenizer_hash, &"b".repeat(64)).is_err());

        let original = fs::read(&path).unwrap();
        let mut corrupted = original.clone();
        let last_payload_byte = corrupted.len() - CHECKSUM_BYTES as usize - 1;
        corrupted[last_payload_byte] ^= 0x01;
        fs::write(&path, corrupted).unwrap();
        assert!(load_checkpoint(&path, &tokenizer_hash, &dataset_hash).is_err());

        fs::write(&path, b"DRGN").unwrap();
        assert!(load_checkpoint(&path, &tokenizer_hash, &dataset_hash).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn replacement_keeps_previous_checkpoint_backup() {
        let (model, optimizer, tokenizer_hash, dataset_hash, progress, metadata) = fixture();
        let path = temp_path("backup");
        save_checkpoint(&path, &model, &optimizer, progress.clone(), metadata.clone()).unwrap();
        save_checkpoint(&path, &model, &optimizer, progress.clone(), metadata.clone()).unwrap();
        let backup = sibling(&path, ".bak");
        assert!(backup.exists());
        let backup_bytes = fs::read(&backup).unwrap();
        fs::write(&path, b"damaged primary checkpoint").unwrap();
        let recovered = load_checkpoint(&path, &tokenizer_hash, &dataset_hash).unwrap();
        assert_eq!(recovered.model.checkpoint_parameters(), model.checkpoint_parameters());
        let (recovered, origin) =
            load_checkpoint_with_origin(&path, &tokenizer_hash, &dataset_hash).unwrap();
        assert_eq!(origin, backup);
        assert_eq!(recovered.model.checkpoint_parameters(), model.checkpoint_parameters());

        // Repairing the primary must not delete the only known-good backup
        // before the replacement is safely installed.
        save_checkpoint(&path, &model, &optimizer, progress, metadata).unwrap();
        assert!(load_checkpoint(&path, &tokenizer_hash, &dataset_hash).is_ok());
        assert_eq!(fs::read(&backup).unwrap(), backup_bytes);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(backup);
    }
}
