//! Local inference adapter for Dragon's own checkpoint format.
//!
//! A model is activated only when its tokenizer, dataset manifest, and verified
//! training checkpoint are all present. No random initialization or remote model
//! is substituted when an artifact is missing.
use super::{load_checkpoint, tokenizer_fingerprint, DecoderModel, Tokenizer};
use crate::assistant::{ChatRole, GenerationOptions, GenerationRequest, LanguageModel};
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
    generation: std::sync::RwLock<GenerationOptions>,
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
        Ok(Self { model, tokenizer, name, artifact_dir: artifact_dir.to_path_buf(),
            generation: std::sync::RwLock::new(GenerationOptions::default()) })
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

    fn next_token(&self, logits: &[f32], generated: &[u32],
        options: GenerationOptions, rng: &mut u64) -> Result<u32> {
        let mut adjusted = logits.to_vec();
        for token in generated.iter().rev().take(64) {
            if let Some(value) = adjusted.get_mut(*token as usize) {
                *value = if *value > 0.0 { *value / options.repetition_penalty }
                    else { *value * options.repetition_penalty };
            }
        }
        select_token(&adjusted, options.temperature, options.top_p, rng)
    }

    /// Pack the conversation against the model's real token context window.
    /// The core instruction and system messages take priority; oldest dialogue
    /// turns are removed first. An oversized newest turn keeps its trailing tokens.
    fn prompt_tokens(&self, request: &GenerationRequest) -> Result<Vec<u32>> {
        let context_limit = self.model.config().context_length;
        let generation_limit = request.max_tokens.min(MAX_GENERATION_TOKENS)
            .min(context_limit.saturating_sub(1));
        let prompt_limit = context_limit.saturating_sub(generation_limit).max(1);
        let mut base = self.tokenizer.encode(
            "You are Dragon, a local assistant. Be clear, honest, and helpful. Do not claim actions or knowledge you do not have.\n",
        ).context("tokenize Dragon system instruction")?;
        if base.len() >= prompt_limit {
            base.truncate(prompt_limit);
            return Ok(base);
        }

        let mut system = Vec::new();
        let mut turns = Vec::new();
        for message in &request.messages {
            let role = match message.role {
                ChatRole::System => "System",
                ChatRole::User => "User",
                ChatRole::Assistant => "Assistant",
            };
            let encoded = self.tokenizer.encode(&format!("{role}:\n{}\n", message.content))
                .context("tokenize assistant conversation message")?;
            if message.role == ChatRole::System { system.push(encoded); }
            else { turns.push(encoded); }
        }

        let mut system_tokens: Vec<u32> = system.into_iter().flatten().collect();
        let system_budget = prompt_limit.saturating_sub(base.len());
        if system_tokens.len() > system_budget {
            // Preserve core personality guidance before optional dialogue examples.
            system_tokens.truncate(system_budget);
        }
        base.extend(system_tokens);

        let mut selected = Vec::new();
        let mut remaining = prompt_limit.saturating_sub(base.len());
        for turn in turns.into_iter().rev() {
            if turn.len() <= remaining {
                remaining -= turn.len();
                selected.push(turn);
            } else if selected.is_empty() && remaining > 0 {
                selected.push(turn[turn.len().saturating_sub(remaining)..].to_vec());
                break;
            } else { break; }
        }
        for turn in selected.into_iter().rev() { base.extend(turn); }
        let suffix = self.tokenizer.encode("Assistant:\n")
            .context("tokenize assistant response prefix")?;
        if base.len() + suffix.len() <= prompt_limit { base.extend(suffix); }
        Ok(base)
    }
}

impl LanguageModel for NativeLanguageModel {
    fn name(&self) -> &str { &self.name }

    fn configure_generation(&self, options: GenerationOptions) -> Result<()> {
        *self.generation.write().map_err(|_| anyhow::anyhow!("generation settings lock was poisoned"))? = options.validate()?;
        Ok(())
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
        let options = *self.generation.read()
            .map_err(|_| anyhow::anyhow!("generation settings lock was poisoned"))?;
        let mut rng = options.seed.max(1);

        // Prime the cache once with the prompt. Each subsequent token adds
        // exactly one position instead of recomputing the entire prefix.
        let mut caches = self.model.new_kv_cache();
        let mut logits = Vec::new();
        for (position, token) in tokens.iter().copied().enumerate() {
            logits = self.model.forward_cached_token(token, position, &mut caches)
                .context("prime Dragon Transformer KV cache")?;
        }

        for _ in 0..generation_limit {
            if request.cancel.is_cancelled() {
                break;
            }
            let next = self.next_token(&logits, &generated, options, &mut rng)?;
            generated.push(next);
            tokens.push(next);

            let snapshot = self.tokenizer.decode_lossy(&generated)
                .context("decode partial Dragon response")?;
            if snapshot != previous_snapshot {
                on_update(&snapshot);
                previous_snapshot = snapshot;
            }

            if generated.len() < generation_limit {
                logits = self.model.forward_cached_token(
                    next, tokens.len() - 1, &mut caches,
                ).context("advance Dragon Transformer KV cache")?;
            }
        }
        self.tokenizer.decode_lossy(&generated)
            .context("decode generated Dragon response")
    }
}


/// Stable xorshift64* generator: no external RNG dependency and repeatable
/// output for a fixed prompt, model, and configured seed.
fn next_random(state: &mut u64) -> f64 {
    let mut x = (*state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let value = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    (value >> 11) as f64 / ((1_u64 << 53) as f64)
}

fn select_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> Result<u32> {
    if logits.is_empty() { bail!("model returned an empty vocabulary distribution"); }
    if logits.iter().any(|v| !v.is_finite()) { bail!("model produced non-finite next-token logits"); }
    let greedy = || logits.iter().enumerate().max_by(|a,b| a.1.total_cmp(b.1))
        .map(|(i,_)| i as u32).ok_or_else(|| anyhow::anyhow!("model returned no token candidates"));
    if temperature <= f32::EPSILON { return greedy(); }
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut candidates: Vec<(usize, f64)> = logits.iter().enumerate()
        .map(|(i, value)| (i, ((*value - max_logit) as f64 / temperature as f64).exp()))
        .collect();
    let total: f64 = candidates.iter().map(|(_,p)| p).sum();
    if !total.is_finite() || total <= 0.0 { return greedy(); }
    candidates.sort_by(|a,b| b.1.total_cmp(&a.1));
    let mut cumulative = 0.0;
    let mut keep = 0usize;
    for (_, probability) in &candidates {
        cumulative += *probability / total;
        keep += 1;
        if cumulative >= top_p as f64 { break; }
    }
    candidates.truncate(keep.max(1));
    let retained: f64 = candidates.iter().map(|(_,p)| p).sum();
    let target = next_random(rng) * retained;
    let mut cursor = 0.0;
    for (token, probability) in candidates {
        cursor += probability;
        if cursor >= target { return Ok(token as u32); }
    }
    greedy()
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
            context_length: 256,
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
    fn temperature_zero_selects_the_greedy_token() {
        let mut seed = 9;
        assert_eq!(select_token(&[0.1, 2.0, 1.0], 0.0, 0.9, &mut seed).unwrap(), 1);
    }

    #[test]
    fn sampling_is_reproducible_for_a_fixed_seed() {
        let logits = [0.0, 0.2, 0.4, 0.8, 1.0];
        let mut first_seed = 1234;
        let mut second_seed = 1234;
        let first = (0..20).map(|_| select_token(&logits, 0.8, 0.9, &mut first_seed).unwrap()).collect::<Vec<_>>();
        let second = (0..20).map(|_| select_token(&logits, 0.8, 0.9, &mut second_seed).unwrap()).collect::<Vec<_>>();
        assert_eq!(first, second);
        assert!(first.iter().all(|token| *token < logits.len() as u32));
    }

    #[test]
    fn nucleus_sampling_with_small_top_p_keeps_the_highest_logit() {
        let mut seed = 7;
        for _ in 0..32 {
            assert_eq!(select_token(&[0.0, 1.0, 8.0], 1.0, 0.05, &mut seed).unwrap(), 2);
        }
    }

    #[test]
    fn sampling_rejects_non_finite_logits() {
        let mut seed = 1;
        assert!(select_token(&[0.0, f32::NAN], 0.7, 0.9, &mut seed).is_err());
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
    fn prompt_budget_keeps_core_instruction_and_newest_turn() {
        let dir = fixture();
        let model = NativeLanguageModel::load(&dir).unwrap();
        let request = GenerationRequest {
            messages: vec![
                ChatMessage { role: ChatRole::User, content: "oldest-turn-should-drop".repeat(8) },
                ChatMessage { role: ChatRole::Assistant, content: "older-answer".repeat(8) },
                ChatMessage { role: ChatRole::System, content: "system-rule".into() },
                ChatMessage { role: ChatRole::User, content: "LATEST-QUESTION".into() },
            ],
            max_tokens: 4,
            cancel: CancelToken::default(),
        };
        let tokens = model.prompt_tokens(&request).unwrap();
        assert!(tokens.len() <= model.model.config().context_length - 4);
        let decoded = model.tokenizer.decode_lossy(&tokens).unwrap();
        assert!(decoded.contains("You are Dragon"));
        assert!(decoded.contains("LATEST-QUESTION"));
        assert!(decoded.contains("system-rule"));
        assert!(decoded.contains("User:\nLATEST-QUESTION\n"));
        assert!(!decoded.contains("\\\\n"));
        assert!(!decoded.contains("oldest-turn-should-drop"));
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
