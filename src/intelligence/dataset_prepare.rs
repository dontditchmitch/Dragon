//! Deterministic preparation of approved conversation data into local token corpora.
//!
//! Source-level splitting happens before tokenizer training or encoding. The
//! tokenizer sees training text only; validation and test text never influence
//! its learned merge table. Prepared artifacts are local files, not Git assets.
use super::{
    dataset::{split_for_source, ConversationExample, DatasetArtifact, DatasetManifest, DatasetSource, DatasetSplit},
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
    // Global deduplication prevents identical conversations crossing splits.
    let mut seen = HashSet::<String>::new();
    let mut approved_examples = Vec::<ConversationExample>::new();
    for example in examples {
        if !example.approved_for_training { continue; }
        super::dataset::validate_example(example).map_err(|_| PreparationError::Invalid("conversation example failed validation"))?;
        let rendered = render_example(example);
        if rendered.trim().is_empty() { continue; }
        let index = match split_for_source(&example.source_id, config.split_seed) {
            DatasetSplit::Train => 0, DatasetSplit::Validation => 1, DatasetSplit::Test => 2,
        };
        let fingerprint = sha256_bytes(rendered.as_bytes());
        if seen.insert(fingerprint) {
            partitions[index].push(rendered);
            approved_examples.push(example.clone());
        }
    }
    if partitions[0].is_empty() {
        return Err(PreparationError::Invalid("no approved training examples after filtering"));
    }
    let tokenizer = Tokenizer::train(partitions[0].iter().map(String::as_str), config.vocabulary_size, config.minimum_pair_frequency)?;
    tokenizer.validate()?;
    fs::create_dir_all(&config.output_dir)?;
    let tokenizer_path = config.output_dir.join("tokenizer.json");
    let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer)?;
    write_atomic(&tokenizer_path, &tokenizer_bytes)?;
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
    // Preserve the exact approved examples used to create this dataset.
    let approved_path = config.output_dir.join("approved-conversations.jsonl");
    let mut approved_bytes = Vec::new();
    for example in &approved_examples {
        serde_json::to_writer(&mut approved_bytes, example)?;
        approved_bytes.push(b'\n');
    }
    write_atomic(&approved_path, &approved_bytes)?;

    let artifact_paths = [
        tokenizer_path.clone(), training_corpus_path.clone(),
        validation_corpus_path.clone(), test_corpus_path.clone(), approved_path.clone(),
    ];
    let mut artifacts = Vec::with_capacity(artifact_paths.len());
    for path in artifact_paths {
        let bytes = fs::read(&path)?;
        artifacts.push(DatasetArtifact {
            path: path.file_name().and_then(|v| v.to_str()).unwrap_or("artifact").to_owned(),
            sha256: sha256_bytes(&bytes),
            bytes: bytes.len() as u64,
        });
    }
    let manifest = DatasetManifest {
        format_version: 2, created_utc: chrono::Utc::now().to_rfc3339(),
        split_seed: config.split_seed, train_records: partitions[0].len() as u64,
        validation_records: partitions[1].len() as u64, test_records: partitions[2].len() as u64,
        sources, artifacts,
    };
    let manifest_path = config.output_dir.join("dataset-manifest.json");
    // The manifest is published last; its presence means all artifacts exist.
    write_atomic(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
    let _token_counts = (train_count, validation_count, test_count);
    let tokenizer_sha256 = sha256_bytes(&tokenizer_bytes);
    Ok(PreparedDataset { manifest, tokenizer_path, training_corpus_path, validation_corpus_path, test_corpus_path, tokenizer_sha256 })
}

/// Verify every generated artifact against the hashes and sizes recorded in the manifest.
pub fn verify_prepared_conversations(output_dir: impl AsRef<Path>) -> Result<DatasetManifest, PreparationError> {
    let output_dir = output_dir.as_ref();
    let manifest_path = output_dir.join("dataset-manifest.json");
    let manifest_bytes = fs::read(&manifest_path)?;
    if manifest_bytes.len() > 4 * 1024 * 1024 {
        return Err(PreparationError::Invalid("dataset manifest exceeds the 4 MiB verification limit"));
    }
    let manifest: DatasetManifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.format_version != 2 {
        return Err(PreparationError::Invalid("unsupported dataset manifest version"));
    }
    if manifest.artifacts.is_empty() {
        return Err(PreparationError::Invalid("manifest does not contain artifact integrity records"));
    }
    for artifact in &manifest.artifacts {
        let relative = Path::new(&artifact.path);
        if relative.components().count() != 1 || relative.file_name().is_none() {
            return Err(PreparationError::Invalid("manifest contains an unsafe artifact path"));
        }
        let bytes = fs::read(output_dir.join(relative))?;
        if bytes.len() as u64 != artifact.bytes || sha256_bytes(&bytes) != artifact.sha256 {
            return Err(PreparationError::Invalid("prepared artifact size or SHA-256 does not match manifest"));
        }
    }
    Ok(manifest)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), PreparationError> {
    use std::io::Write;
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default().as_nanos();
    let temp = path.with_file_name(format!(".{}.{}.{}.tmp",
        path.file_name().and_then(|v| v.to_str()).unwrap_or("dataset"),
        std::process::id(), nonce));
    let result = (|| -> Result<(), PreparationError> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        if path.exists() { fs::remove_file(path)?; }
        fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&temp); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::{ConversationTurn, DatasetSplit};

    fn example(id: &str, source: &str, approved: bool) -> ConversationExample {
        ConversationExample {
            id: id.into(), source_id: source.into(), approved_for_training: approved,
            turns: vec![
                ConversationTurn { role: "user".into(), content: "Explain local AI".into() },
                ConversationTurn { role: "assistant".into(), content: "It runs on this device.".into() },
            ],
        }
    }

    #[test]
    fn preparation_ignores_unapproved_examples_and_records_provenance() {
        let examples = (0..500).map(|i| example(&format!("e{i}"), &format!("source{i}"), true)).collect::<Vec<_>>();
        let train_source = examples.iter().find(|e| split_for_source(&e.source_id, 19) == DatasetSplit::Train).unwrap().source_id.clone();
        let mut chosen = vec![example("approved", &train_source, true), example("private", "private-source", false)];
        let root = std::env::temp_dir().join(format!("dragon-prepare-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let prepared = prepare_approved_conversations(&chosen, &DatasetPreparationConfig {
            output_dir: root.clone(), split_seed: 19, vocabulary_size: 256,
            minimum_pair_frequency: 2, language: "en".into(), license: "user-approved".into(),
        }).unwrap();
        assert_eq!(prepared.manifest.train_records, 1);
        assert_eq!(prepared.manifest.sources.len(), 1);
        assert_eq!(prepared.manifest.sources[0].records, 1);
        assert!(root.join("approved-conversations.jsonl").is_file());
        assert_eq!(verify_prepared_conversations(&root).unwrap().artifacts.len(), 5);
        assert_eq!(prepared.manifest.artifacts.len(), 5);
        for artifact in &prepared.manifest.artifacts {
            let bytes = fs::read(root.join(&artifact.path)).unwrap();
            assert_eq!(artifact.bytes, bytes.len() as u64);
            assert_eq!(artifact.sha256, sha256_bytes(&bytes));
        }
        fs::write(root.join("train.tokens"), b"tampered").unwrap();
        assert!(verify_prepared_conversations(&root).is_err());
        assert!(TokenCorpusError::InvalidFormat("unused").to_string().contains("unused"));
        let corpus = super::super::token_corpus::TokenCorpus::open(&prepared.training_corpus_path).unwrap();
        assert!(corpus.token_count() > 0);
        let _ = fs::remove_dir_all(root);
        chosen.clear();
    }

    #[test]
    fn preparation_rejects_unapproved_only_data() {
        let root = std::env::temp_dir().join(format!("dragon-prepare-empty-{}", std::process::id()));
        let result = prepare_approved_conversations(&[example("private", "private", false)], &DatasetPreparationConfig {
            output_dir: root.clone(), split_seed: 1, vocabulary_size: 256,
            minimum_pair_frequency: 2, language: "en".into(), license: "private".into(),
        });
        assert!(matches!(result, Err(PreparationError::Invalid(_))));
        let _ = fs::remove_dir_all(root);
    }
}
