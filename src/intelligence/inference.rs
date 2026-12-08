//! Local inference adapter for Dragon's own checkpoint format.
//!
//! A model is activated only when its tokenizer, dataset manifest, and verified
//! training checkpoint are all present. No random initialization or remote model
//! is substituted when an artifact is missing.
use super::{load_checkpoint, tokenizer_fingerprint, DecoderModel, Tokenizer};
use crate::assistant::{ChatRole, GenerationRequest, LanguageModel};
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs, path::{Path, PathBuf}};

const MAX_TOKENIZER_BYTES: u64 = 32 * 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
/// A 32M-parameter f32 checkpoint stores weights and two optimizer moments in
/// roughly 384 MiB. This preflight bound protects 4 GiB-class systems.
const MAX_INFERENCE_CHECKPOINT_BYTES: u64 = 400 * 1024 * 1024;
const MAX_GENERATION_TOKENS: usize = 128;

pub struct NativeLanguageModel {
    model: DecoderModel,
    tokenizer: Tokenizer,
    name: String,
    artifact_dir: PathBuf,
}

impl NativeLanguageModel {
    /// Load an explicitly promoted model from the supplied artifact directory.
    /// Required files: tokenizer.json, dataset-manifest.json, and model.ckpt.
    pub fn load(artifact_dir: impl AsRef<Path>) -> Result<Self> {
        let artifact_dir = artifact_dir.as_ref();
        let tokenizer_path = artifact_dir.join("tokenizer.json");
        let manifest_path = artifact_dir.join("dataset-manifest.json");
        let checkpoint_path = artifact_dir.join("model.ckpt");

        let tokenizer_bytes = read_bounded(&tokenizer_path, MAX_TOKENIZER_BYTES)
            .with_context(|| format!("load tokenizer {}", tokenizer_path.display()))?;
        let tokenizer: Tokenizer = serde_json::from_slice(&tokenizer_bytes)
            .context("parse active Dragon tokenizer")?;
        tokenizer.validate().context("validate active Dragon tokenizer")?;

        let manifest_bytes = read_bounded(&manifest_path, MAX_MANIFEST_BYTES)
            .with_context(|| format!("load dataset manifest {}", manifest_path.display()))?;
        let dataset_hash = hex::encode(Sha256::digest(&manifest_bytes));
        let tokenizer_hash = tokenizer_fingerprint(&tokenizer)
            .map_err(anyhow::Error::msg)
            .context("fingerprint active Dragon tokenizer")?;

        let checkpoint_size = fs::metadata(&checkpoint_path)
            .with_context(|| format!("inspect checkpoint {}", checkpoint_path.display()))?
            .len();
        if checkpoint_size == 0 || checkpoint_size > MAX_INFERENCE_CHECKPOINT_BYTES {
            bail!(
                "active checkpoint is {checkpoint_size} bytes; the safe inference limit is {} bytes",
                MAX_INFERENCE_CHECKPOINT_BYTES
            );
        }

        let restored = load_checkpoint(&checkpoint_path, &tokenizer_hash, &dataset_hash)
            .map_err(anyhow::Error::msg)
            .context("verify and restore active Dragon checkpoint")?;
        let model = restored.model;
        if model.config().vocab_size != tokenizer.vocabulary_size() {
            bail!(
                "checkpoint vocabulary ({}) does not match tokenizer vocabulary ({})",
                model.config().vocab_size,
                tokenizer.vocabulary_size()
            );
        }
        let name = format!("Dragon Native • {} parameters", model.parameter_count());
        Ok(Self { model, tokenizer, name, artifact_dir: artifact_dir.to_path_buf() })
    }

    /// Return None when no active model directory exists. A partial or invalid
    /// model directory is an error, not a silent fallback.
    pub fn load_if_present(artifact_dir: impl AsRef<Path>) -> Result<Option<Self>> {
        let artifact_dir = artifact_dir.as_ref();
        if !artifact_dir.exists() {
            return Ok(None);
        }
        let required = [
            artifact_dir.join("tokenizer.json"),
            artifact_dir.join("dataset-manifest.json"),
            artifact_dir.join("model.ckpt"),
        ];
        if required.iter().all(|path| !path.exists()) {
            return Ok(None);
        }
        if let Some(missing) = required.iter().find(|path| !path.is_file()) {
            bail!("active model is incomplete; missing {}", missing.display());
        }
        Self::load(artifact_dir).map(Some)
    }

    pub fn artifact_dir(&self) -> &Path {
        &self.artifact_dir
    }

    fn next_token(&self, context: &[u32]) -> Result<u32> {
        let logits = self.model.forward_last(context, 0)
            .context("run Dragon Transformer inference pass")?;
        let mut best_token = 0_u32;
        let mut best_logit = f32::NEG_INFINITY;
        for (token, value) in logits.into_iter().enumerate() {
            if !value.is_finite() {
                bail!("model produced non-finite next-token logits");
            }
            if value > best_logit {
                best_logit = value;
                best_token = token as u32;
            }
        }
        Ok(best_token)
    }

    fn prompt_tokens(&self, request: &GenerationRequest) -> Result<Vec<u32>> {
        let mut prompt = String::from(
            "You are Dragon, a local assistant. Be clear, honest, and helpful. Do not claim actions or knowledge you do not have.\n",
        );
        for message in &request.messages {
            let role = match message.role {
                ChatRole::System => "System",
                ChatRole::User => "User",
                ChatRole::Assistant => "Assistant",
            };
            prompt.push_str(role);
            prompt.push_str(":\n");
            prompt.push_str(&message.content);
            prompt.push_str("\n");
        }
        prompt.push_str("Assistant:\n");
        let mut tokens = self.tokenizer.encode(&prompt)
            .context("tokenize assistant conversation")?;
        let context_limit = self.model.config().context_length;
        let generation_limit = request.max_tokens
            .min(MAX_GENERATION_TOKENS)
            .min(context_limit.saturating_sub(1));
        let prompt_limit = context_limit.saturating_sub(generation_limit).max(1);
        if tokens.len() > prompt_limit {
            tokens.drain(..tokens.len() - prompt_limit);
        }
        Ok(tokens)
    }
}

impl LanguageModel for NativeLanguageModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn generate(&self, request: &GenerationRequest) -> Result<String> {
        self.generate_stream(request, &mut |_| {})
    }

    fn generate_stream(
        &self,
        request: &GenerationRequest,
        on_update: &mut dyn FnMut(&str),
    ) -> Result<String> {
        if request.cancel.is_cancelled() {
            return Ok(String::new());
        }
        let mut tokens = self.prompt_tokens(request)?;
        let generation_limit = request.max_tokens
            .min(MAX_GENERATION_TOKENS)
            .min(self.model.config().context_length.saturating_sub(tokens.len()));
        let mut generated = Vec::with_capacity(generation_limit);
        let mut previous_snapshot = String::new();
        for _ in 0..generation_limit {
            if request.cancel.is_cancelled() {
                break;
            }
            let next = self.next_token(&tokens)?;
            tokens.push(next);
            generated.push(next);

            // Publish a full decoded snapshot rather than a byte delta. The
            // tokenizer is byte-level, so a token may end in the middle of a
            // UTF-8 code point; replacement snapshots keep the UI valid.
            let snapshot = self.tokenizer.decode_lossy(&generated)
                .context("decode partial Dragon response")?;
            if snapshot != previous_snapshot {
                on_update(&snapshot);
                previous_snapshot = snapshot;
            }
        }
        self.tokenizer.decode_lossy(&generated)
            .context("decode generated Dragon response")
    }
}

fn read_bounded(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > maximum {
        bail!(
            "{} must be a non-empty regular file no larger than {} bytes",
            path.display(),
            maximum
        );
    }
    Ok(fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assistant::{CancelToken, ChatMessage};
    use crate::intelligence::{
        save_checkpoint, AdamW, CheckpointMetadata, ModelConfig, TrainingConfig,
        TrainingProgress,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "dragon-native-inference-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ))
    }

    fn fixture() -> PathBuf {
        let dir = temp_dir();
        fs::create_dir_all(&dir).unwrap();
        let tokenizer = Tokenizer::train(["Dragon local assistant"], 256, 2).unwrap();
        let tokenizer_bytes = serde_json::to_vec(&tokenizer).unwrap();
        fs::write(dir.join("tokenizer.json"), &tokenizer_bytes).unwrap();
        let manifest = br#"{"dataset":"test","version":1}"#;
        fs::write(dir.join("dataset-manifest.json"), manifest).unwrap();

        let model = DecoderModel::new(ModelConfig {
            vocab_size: tokenizer.vocabulary_size(),
            context_length: 32,
            hidden_size: 8,
            num_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
        }, 7).unwrap();
        let optimizer = AdamW::new(
            TrainingConfig { warmup_steps: 0, total_steps: 2, ..TrainingConfig::default() },
            model.parameter_count() as usize,
        ).unwrap();
        let progress = TrainingProgress {
            optimizer_step: 0,
            tokens_processed: 0,
            next_batch_index: 0,
            seed: 7,
            run_config_json: "{}".into(),
        };
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_fingerprint(&tokenizer).unwrap(),
            dataset_manifest_sha256: hex::encode(Sha256::digest(manifest)),
            code_revision: "test".into(),
            created_unix_seconds: 1,
        };
        save_checkpoint(dir.join("model.ckpt"), &model, &optimizer, progress, metadata).unwrap();
        dir
    }

    #[test]
    fn loads_verified_native_artifacts_and_generates_within_context() {
        let dir = fixture();
        let model = NativeLanguageModel::load(&dir).unwrap();
        assert!(model.name().starts_with("Dragon Native"));
        let request = GenerationRequest {
            messages: vec![ChatMessage { role: ChatRole::User, content: "Hello".into() }],
            max_tokens: 4,
            cancel: CancelToken::default(),
        };
        let mut snapshots = Vec::new();
        let reply = model.generate_stream(&request, &mut |text| snapshots.push(text.to_string())).unwrap();
        assert!(reply.chars().count() <= 4);
        assert!(!snapshots.is_empty());
        assert_eq!(snapshots.last().map(String::as_str), Some(reply.as_str()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn absent_model_is_not_replaced_with_random_weights() {
        let dir = temp_dir();
        assert!(NativeLanguageModel::load_if_present(&dir).unwrap().is_none());
    }

    #[test]
    fn rejects_incomplete_active_model_directory() {
        let dir = temp_dir();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        assert!(NativeLanguageModel::load_if_present(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
