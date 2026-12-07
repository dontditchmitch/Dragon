//! Deterministic preparation of approved conversation data into local token corpora.
//!
//! Source-level splitting happens before tokenizer training or encoding. The
//! tokenizer sees training text only; validation and test text never influence
//! its learned merge table. Prepared artifacts are local files, not Git assets.
use super::{
    dataset::{split_for_source, ConversationExample, DatasetManifest, DatasetSource, DatasetSplit},
    token_corpus::{write_token_corpus, TokenCorpusError},
    Tokenizer, TokenizerError,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, path::{Path, PathBuf}};

#[derive(Clone, Debug)]
pub struct DatasetPreparationConfig {
    pub output_dir: PathBuf,
    pub split_seed: u64,
    pub vocabulary_size: usize,
    pub minimum_pair_frequency: usize,
    pub language: String,
    pub license: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedDataset {
    pub manifest: DatasetManifest,
    pub tokenizer_path: PathBuf,
    pub training_corpus_path: PathBuf,
    pub validation_corpus_path: PathBuf,
    pub test_corpus_path: PathBuf,
    pub tokenizer_sha256: String,
}

#[derive(Debug)]
pub enum PreparationError {
    Io(std::io::Error),
    Tokenizer(TokenizerError),
    Corpus(TokenCorpusError),
    Invalid(&'static str),
    Json(serde_json::Error),
}
impl std::fmt::Display for PreparationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "dataset preparation I/O error: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer preparation failed: {e}"),
            Self::Corpus(e) => write!(f, "token corpus preparation failed: {e}"),
            Self::Invalid(e) => write!(f, "invalid dataset preparation: {e}"),
            Self::Json(e) => write!(f, "dataset manifest serialization failed: {e}"),
        }
    }
}
impl std::error::Error for PreparationError {}
impl From<std::io::Error> for PreparationError { fn from(e: std::io::Error) -> Self { Self::Io(e) } }
impl From<TokenizerError> for PreparationError { fn from(e: TokenizerError) -> Self { Self::Tokenizer(e) } }
impl From<TokenCorpusError> for PreparationError { fn from(e: TokenCorpusError) -> Self { Self::Corpus(e) } }
impl From<serde_json::Error> for PreparationError { fn from(e: serde_json::Error) -> Self { Self::Json(e) } }

fn render_example(example: &ConversationExample) -> String {
    let mut text = String::new();
    for turn in &example.turns {
        text.push_str("<|"); text.push_str(&turn.role); text.push_str("|>\n");
        text.push_str(&turn.content); text.push_str("\n");
    }
    text
}

fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Prepare a reproducible train/validation/test corpus from explicitly approved
/// examples. Duplicate rendered conversations are discarded within each split.
pub fn prepare_approved_conversations(
    examples: &[ConversationExample],
    config: &DatasetPreparationConfig,
) -> Result<PreparedDataset, PreparationError> {
    if config.output_dir.as_os_str().is_empty() { return Err(PreparationError::Invalid("output directory is required")); }
    if config.language.trim().is_empty() || config.license.trim().is_empty() {
        return Err(PreparationError::Invalid("language and license metadata are required"));
    }
    let mut partitions: [Vec<String>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut seen: [HashSet<String>; 3] = [HashSet::new(), HashSet::new(), HashSet::new()];
    for example in examples {
        if !example.approved_for_training { continue; }
        super::dataset::validate_example(example).map_err(|_| PreparationError::Invalid("conversation example failed validation"))?;
        let rendered = render_example(example);
        if rendered.trim().is_empty() { continue; }
        let index = match split_for_source(&example.source_id, config.split_seed) {
            DatasetSplit::Train => 0, DatasetSplit::Validation => 1, DatasetSplit::Test => 2,
        };
        let fingerprint = sha256_bytes(rendered.as_bytes());
        if seen[index].insert(fingerprint) { partitions[index].push(rendered); }
    }
    if partitions[0].is_empty() { return Err(PreparationError::Invalid("no approved training examples after filtering")); }
    let tokenizer = Tokenizer::train(partitions[0].iter().map(String::as_str), config.vocabulary_size, config.minimum_pair_frequency)?;
    tokenizer.validate()?;
    fs::create_dir_all(&config.output_dir)?;
    let tokenizer_path = config.output_dir.join("tokenizer.json");
    let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer)?;
    fs::write(&tokenizer_path, &tokenizer_bytes)?;
    let training_corpus_path = config.output_dir.join("train.tokens");
    let validation_corpus_path = config.output_dir.join("validation.tokens");
    let test_corpus_path = config.output_dir.join("test.tokens");
    let encode = |texts: &[String]| -> Result<Vec<u32>, PreparationError> {
        let mut tokens = Vec::new();
        for text in texts { tokens.extend(tokenizer.encode(text)?); }
        Ok(tokens)
    };
    let train_count = write_token_corpus(&training_corpus_path, encode(&partitions[0])?)?;
    let validation_count = write_token_corpus(&validation_corpus_path, encode(&partitions[1])?)?;
    let test_count = write_token_corpus(&test_corpus_path, encode(&partitions[2])?)?;
    let mut source_hashes = std::collections::BTreeMap::<String, (Sha256, u64)>::new();
    for example in examples.iter().filter(|example| example.approved_for_training) {
        let entry = source_hashes.entry(example.source_id.clone()).or_insert_with(|| (Sha256::new(), 0));
        entry.0.update(render_example(example).as_bytes());
        entry.1 += 1;
    }
    let sources = source_hashes.into_iter().map(|(id, (hash, records))| DatasetSource {
        id, path: "approved-conversations.jsonl".into(), license: config.license.clone(),
        language: config.language.clone(), sha256: hex::encode(hash.finalize()), records,
    }).collect();
    let manifest = DatasetManifest {
        format_version: 1, created_utc: chrono::Utc::now().to_rfc3339(),
        split_seed: config.split_seed, train_records: partitions[0].len() as u64,
        validation_records: partitions[1].len() as u64, test_records: partitions[2].len() as u64,
        sources,
    };
    let manifest_path = config.output_dir.join("dataset-manifest.json");
    fs::write(manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    let _token_counts = (train_count, validation_count, test_count);
    let tokenizer_sha256 = sha256_bytes(&tokenizer_bytes);
    Ok(PreparedDataset { manifest, tokenizer_path, training_corpus_path, validation_corpus_path, test_corpus_path, tokenizer_sha256 })
}
