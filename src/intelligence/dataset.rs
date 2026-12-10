//! Local dataset manifests and privacy-gated conversation ingestion.
//!
//! Conversation examples are accepted only when explicitly approved. Splits
//! are assigned by source identifier so examples from one source cannot leak
//! across train/validation/test partitions.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::{BufRead, BufReader}, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConversationTurn { pub role: String, pub content: String }

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConversationExample {
    pub id: String,
    pub source_id: String,
    #[serde(default)] pub approved_for_training: bool,
    pub turns: Vec<ConversationTurn>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit { Train, Validation, Test }

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetSource {
    pub id: String,
    pub path: String,
    pub license: String,
    pub language: String,
    pub sha256: String,
    pub records: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetArtifact {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetManifest {
    pub format_version: u32,
    pub created_utc: String,
    pub split_seed: u64,
    pub train_records: u64,
    pub validation_records: u64,
    pub test_records: u64,
    pub sources: Vec<DatasetSource>,
    #[serde(default)]
    pub artifacts: Vec<DatasetArtifact>,
}

#[derive(Debug)]
pub enum DatasetError { Io(std::io::Error), Json(serde_json::Error), Invalid(&'static str) }
impl std::fmt::Display for DatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Io(e) => write!(f, "dataset I/O error: {e}"), Self::Json(e) => write!(f, "dataset JSON error: {e}"), Self::Invalid(m) => write!(f, "invalid dataset: {m}") }
    }
}
impl std::error::Error for DatasetError {}
impl From<std::io::Error> for DatasetError { fn from(e: std::io::Error) -> Self { Self::Io(e) } }
impl From<serde_json::Error> for DatasetError { fn from(e: serde_json::Error) -> Self { Self::Json(e) } }

/// Stable source-level split: 90% train, 5% validation, 5% test.
pub fn split_for_source(source_id: &str, seed: u64) -> DatasetSplit {
    let mut digest = Sha256::new(); digest.update(seed.to_le_bytes()); digest.update(source_id.as_bytes());
    let hash = digest.finalize();
    let bucket = u16::from_le_bytes([hash[0], hash[1]]) % 100;
    match bucket { 0..=89 => DatasetSplit::Train, 90..=94 => DatasetSplit::Validation, _ => DatasetSplit::Test }
}

pub(crate) fn validate_example(example: &ConversationExample) -> Result<(), DatasetError> {
    if example.id.trim().is_empty() || example.source_id.trim().is_empty() { return Err(DatasetError::Invalid("example and source IDs are required")); }
    if example.turns.len() < 2 { return Err(DatasetError::Invalid("conversation needs at least two turns")); }
    let mut saw_user = false; let mut saw_assistant = false;
    for turn in &example.turns {
        if !matches!(turn.role.as_str(), "system" | "user" | "assistant") { return Err(DatasetError::Invalid("unsupported conversation role")); }
        if turn.content.trim().is_empty() { return Err(DatasetError::Invalid("empty conversation turn")); }
        saw_user |= turn.role == "user"; saw_assistant |= turn.role == "assistant";
    }
    if !saw_user || !saw_assistant { return Err(DatasetError::Invalid("conversation must contain user and assistant turns")); }
    Ok(())
}

/// Read JSONL one line at a time; unapproved private examples are ignored.
pub fn read_approved_conversations(path: impl AsRef<Path>) -> Result<Vec<ConversationExample>, DatasetError> {
    let file = File::open(path)?; let reader = BufReader::new(file); let mut accepted = Vec::new();
    for line in reader.lines() {
        let line = line?; if line.trim().is_empty() { continue; }
        let example: ConversationExample = serde_json::from_str(&line)?;
        if !example.approved_for_training { continue; }
        validate_example(&example)?; accepted.push(example);
    }
    Ok(accepted)
}

/// Count records by deterministic source split without mixing sources.
pub fn count_splits(examples: &[ConversationExample], seed: u64) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::from([("train".to_owned(), 0), ("validation".to_owned(), 0), ("test".to_owned(), 0)]);
    for example in examples { let key = match split_for_source(&example.source_id, seed) { DatasetSplit::Train => "train", DatasetSplit::Validation => "validation", DatasetSplit::Test => "test" }; *counts.get_mut(key).expect("known split") += 1; }
    counts
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn source_split_is_deterministic() { assert_eq!(split_for_source("source-a", 7), split_for_source("source-a", 7)); }
    #[test] fn approval_defaults_to_false() { let value: ConversationExample = serde_json::from_str(r#"{"id":"x","source_id":"s","turns":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}"#).unwrap(); assert!(!value.approved_for_training); }
    #[test] fn split_counts_cover_all_records() { let examples = (0..20).map(|i| ConversationExample { id: i.to_string(), source_id: format!("source-{i}"), approved_for_training: true, turns: vec![ConversationTurn { role:"user".into(), content:"hi".into() }, ConversationTurn { role:"assistant".into(), content:"hello".into() }] }).collect::<Vec<_>>(); let counts=count_splits(&examples, 1); assert_eq!(counts.values().sum::<u64>(), 20); }
}
