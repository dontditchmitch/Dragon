//! Response-only supervised fine-tuning corpus encoding.
//!
//! Prepared instruction JSONL files are integrity-checked before they are
//! tokenized. Each example is shifted for causal next-token prediction and
//! carries a loss mask that excludes the instruction/prompt tokens. This
//! module deliberately does not start training or activate model weights.
use super::{artifact_io::sha256_bytes, instruction_dataset::{InstructionDatasetManifest, InstructionExample}, tokenizer::{Tokenizer, TokenizerError}};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const MAX_SPLIT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_EXAMPLES: usize = 100_000;
const MAX_RECORD_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SupervisedSequence {
    pub source_id: String,
    /// Tokens supplied to the causal decoder.
    pub input_ids: Vec<u32>,
    /// One-token-shifted next-token labels.
    pub target_ids: Vec<u32>,
    /// True only where the target belongs to the response, not the prompt.
    pub loss_mask: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisedCorpus {
    pub sequences: Vec<SupervisedSequence>,
    pub split_sha256: String,
    pub examples: usize,
    pub response_tokens: usize,
    pub supervised_tokens: usize,
}

#[derive(Debug)]
pub enum InstructionCorpusError {
    Io(String),
    InvalidUtf8,
    IntegrityMismatch,
    InvalidRecord { line: usize, reason: String },
    EmptyCorpus,
    SequenceTooLong { line: usize, tokens: usize, maximum: usize },
    Tokenizer(String),
}

impl std::fmt::Display for InstructionCorpusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "instruction corpus I/O error: {error}"),
            Self::InvalidUtf8 => write!(f, "instruction split is not valid UTF-8"),
            Self::IntegrityMismatch => write!(f, "instruction split SHA-256 does not match its manifest"),
            Self::InvalidRecord { line, reason } => write!(f, "invalid instruction record on line {line}: {reason}"),
            Self::EmptyCorpus => write!(f, "instruction split contains no usable examples"),
            Self::SequenceTooLong { line, tokens, maximum } => write!(f, "instruction record on line {line} has {tokens} tokens; configured maximum is {maximum}"),
            Self::Tokenizer(error) => write!(f, "instruction tokenization failed: {error}"),
        }
    }
}
impl std::error::Error for InstructionCorpusError {}
impl From<TokenizerError> for InstructionCorpusError {
    fn from(error: TokenizerError) -> Self { Self::Tokenizer(error.to_string()) }
}

/// Read and encode one already-prepared split. The manifest binds the split
/// hash and private-data authorization decision to the prepared dataset. The
/// caller must pass the parsed manifest created alongside the split files.
pub fn load_supervised_split(
    path: impl AsRef<Path>,
    expected_sha256: &str,
    tokenizer: &Tokenizer,
    max_sequence_tokens: usize,
    manifest: &InstructionDatasetManifest,
) -> Result<SupervisedCorpus, InstructionCorpusError> {
    if manifest.format_version != 1 {
        return Err(InstructionCorpusError::InvalidRecord {
            line: 0, reason: format!("unsupported instruction manifest version {}", manifest.format_version)
        });
    }
    if ![&manifest.train_sha256, &manifest.validation_sha256, &manifest.test_sha256]
        .iter().any(|hash| constant_time_hex_eq(hash, expected_sha256))
    {
        return Err(InstructionCorpusError::IntegrityMismatch);
    }
    if max_sequence_tokens < 2 {
        return Err(InstructionCorpusError::InvalidRecord {
            line: 0, reason: "maximum sequence length must be at least two tokens".into()
        });
    }
    tokenizer.validate().map_err(InstructionCorpusError::from)?;
    let metadata = fs::metadata(path.as_ref()).map_err(|e| InstructionCorpusError::Io(e.to_string()))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_SPLIT_BYTES {
        return Err(InstructionCorpusError::Io(format!(
            "split must be a non-empty regular file no larger than {MAX_SPLIT_BYTES} bytes"
        )));
    }
    let bytes = fs::read(path.as_ref()).map_err(|e| InstructionCorpusError::Io(e.to_string()))?;
    let actual_hash = sha256_bytes(&bytes);
    if !constant_time_hex_eq(&actual_hash, expected_sha256) {
        return Err(InstructionCorpusError::IntegrityMismatch);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| InstructionCorpusError::InvalidUtf8)?;
    let mut sequences = Vec::new();
    let mut response_tokens = 0usize;
    let mut supervised_tokens = 0usize;
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        if line.len() > MAX_RECORD_BYTES {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1, reason: format!("record exceeds {MAX_RECORD_BYTES} bytes")
            });
        }
        if sequences.len() >= MAX_EXAMPLES {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1, reason: format!("split exceeds {MAX_EXAMPLES} examples")
            });
        }
        let example: InstructionExample = serde_json::from_str(line).map_err(|e| {
            InstructionCorpusError::InvalidRecord { line: index + 1, reason: e.to_string() }
        })?;
        if example.instruction.trim().is_empty() || example.response.trim().is_empty()
            || example.source_id.trim().is_empty() || example.source.trim().is_empty()
            || example.license.trim().is_empty()
        {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1, reason: "instruction, response, source_id, source, and license are required".into()
            });
        }
        if example.contains_private_data && !manifest.private_data_authorized {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1,
                reason: "record contains private data but explicit authorization was not provided".into(),
            });
        }
        let prefix = format!("### Instruction:\n{}\n### Response:\n", example.instruction.trim());
        let prefix_ids = tokenizer.encode(&prefix)?;
        let response_ids = tokenizer.encode(example.response.trim())?;
        if response_ids.is_empty() {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1, reason: "response produced no tokens".into()
            });
        }
        let total = prefix_ids.len().checked_add(response_ids.len())
            .ok_or_else(|| InstructionCorpusError::InvalidRecord { line: index + 1, reason: "token count overflow".into() })?;
        if total > max_sequence_tokens {
            return Err(InstructionCorpusError::SequenceTooLong {
                line: index + 1, tokens: total, maximum: max_sequence_tokens
            });
        }
        let mut combined = prefix_ids;
        let response_start = combined.len();
        combined.extend_from_slice(&response_ids);
        let input_ids = combined[..combined.len() - 1].to_vec();
        let target_ids = combined[1..].to_vec();
        // Target position p predicts combined[p + 1]. The first response
        // token is therefore supervised at p == response_start - 1.
        let loss_mask = (0..target_ids.len())
            .map(|position| position + 1 >= response_start)
            .collect::<Vec<_>>();
        let count = loss_mask.iter().filter(|value| **value).count();
        if count != response_ids.len() {
            return Err(InstructionCorpusError::InvalidRecord {
                line: index + 1, reason: "internal response-mask alignment failure".into()
            });
        }
        response_tokens = response_tokens.saturating_add(response_ids.len());
        supervised_tokens = supervised_tokens.saturating_add(count);
        sequences.push(SupervisedSequence {
            source_id: example.source_id,
            input_ids, target_ids, loss_mask,
        });
    }
    if sequences.is_empty() { return Err(InstructionCorpusError::EmptyCorpus); }
    Ok(SupervisedCorpus {
        examples: sequences.len(),
        sequences,
        split_sha256: actual_hash,
        response_tokens,
        supervised_tokens,
    })
}

fn constant_time_hex_eq(left: &str, right: &str) -> bool {
    if left.len() != right.len() { return false; }
    left.bytes().zip(right.bytes()).fold(0u8, |diff, (a, b)| diff | (a ^ b)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, time::{SystemTime, UNIX_EPOCH}};

    fn temp_file(contents: &str) -> std::path::PathBuf {
        let path = env::temp_dir().join(format!("dragon-sft-{}-{}.jsonl",
            std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        fs::write(&path, contents).unwrap();
        path
    }

    fn fixture_manifest(hash: &str, private_data_authorized: bool) -> InstructionDatasetManifest {
        InstructionDatasetManifest {
            format_version: 1,
            dataset_name: "test".into(),
            language: "en".into(),
            created_unix_seconds: 1,
            input_sha256: hash.into(),
            train_sha256: hash.into(),
            validation_sha256: hash.into(),
            test_sha256: hash.into(),
            records_total: 1,
            records_train: 1,
            records_validation: 0,
            records_test: 0,
            distinct_sources: 1,
            private_data_authorized,
            split_policy: "test fixture".into(),
        }
    }

    fn example(instruction: &str, response: &str) -> String {
        serde_json::to_string(&InstructionExample {
            instruction: instruction.into(), response: response.into(),
            source_id: "source-1".into(), source: "curated fixture".into(),
            license: "CC0".into(), contains_private_data: false,
        }).unwrap()
    }

    #[test]
    fn response_mask_excludes_prompt_and_covers_every_response_token() {
        let bytes = format!("{}\n", example("Say hello", "Hello there."));
        let path = temp_file(&bytes);
        let tokenizer = Tokenizer::train([bytes.as_str()], 256, 2).unwrap();
        let hash = hex::encode(Sha256::digest(bytes.as_bytes()));
        let corpus = load_supervised_split(&path, &hash, &tokenizer, 512, &fixture_manifest(&hash, false)).unwrap();
        let sequence = &corpus.sequences[0];
        let first_supervised = sequence.loss_mask.iter().position(|v| *v).unwrap();
        assert!(sequence.loss_mask[..first_supervised].iter().all(|v| !v));
        assert!(sequence.loss_mask[first_supervised..].iter().all(|v| *v));
        assert_eq!(corpus.supervised_tokens, corpus.response_tokens);
        assert_eq!(sequence.input_ids.len(), sequence.target_ids.len());
        assert_eq!(sequence.target_ids.len(), sequence.loss_mask.len());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_modified_split_when_manifest_hash_does_not_match() {
        let bytes = format!("{}\n", example("Question", "Answer"));
        let path = temp_file(&bytes);
        let tokenizer = Tokenizer::train([bytes.as_str()], 256, 2).unwrap();
        let hash = hex::encode(Sha256::digest(bytes.as_bytes()));
        assert!(matches!(
            load_supervised_split(&path, &"0".repeat(64), &tokenizer, 512, &fixture_manifest(&hash, false)),
            Err(InstructionCorpusError::IntegrityMismatch)
        ));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn private_records_require_explicit_authorization_at_loader_boundary() {
        let mut private_example = serde_json::from_str::<InstructionExample>(
            &example("Private question", "Private answer")
        ).unwrap();
        private_example.contains_private_data = true;
        let bytes = format!("{}\n", serde_json::to_string(&private_example).unwrap());
        let path = temp_file(&bytes);
        let tokenizer = Tokenizer::train([bytes.as_str()], 256, 2).unwrap();
        let hash = hex::encode(Sha256::digest(bytes.as_bytes()));

        assert!(matches!(
            load_supervised_split(&path, &hash, &tokenizer, 512, &fixture_manifest(&hash, false)),
            Err(InstructionCorpusError::InvalidRecord { .. })
        ));
        assert!(load_supervised_split(&path, &hash, &tokenizer, 512, &fixture_manifest(&hash, true)).is_ok());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_long_examples_instead_of_truncating_answers() {
        let bytes = format!("{}\n", example("A long instruction", "A long response"));
        let path = temp_file(&bytes);
        let tokenizer = Tokenizer::train([bytes.as_str()], 256, 2).unwrap();
        let hash = hex::encode(Sha256::digest(bytes.as_bytes()));
        assert!(matches!(
            load_supervised_split(&path, &hash, &tokenizer, 8, &fixture_manifest(&hash, false)),
            Err(InstructionCorpusError::SequenceTooLong { .. })
        ));
        fs::remove_file(path).unwrap();
    }
}
