//! Explicit, provenance-tracked instruction/response dataset preparation.
//!
//! This pipeline is deliberately separate from raw-text pretraining. It accepts
//! curated supervised examples only, isolates source IDs across splits, and
//! writes local JSONL artifacts plus a content-addressed manifest.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, io::Write, path::{Path, PathBuf}, time::{SystemTime, UNIX_EPOCH}};

const MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_RECORD_BYTES: usize = 256 * 1024;
const MAX_RECORDS: usize = 100_000;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct InstructionExample {
    pub instruction: String,
    pub response: String,
    /// Stable origin identifier (for example, a document or conversation ID).
    /// All examples with the same value are assigned to the same split.
    pub source_id: String,
    pub source: String,
    pub license: String,
    #[serde(default)]
    pub contains_private_data: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct InstructionDatasetManifest {
    pub format_version: u32,
    pub dataset_name: String,
    pub language: String,
    pub created_unix_seconds: u64,
    pub input_sha256: String,
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
    pub records_total: usize,
    pub records_train: usize,
    pub records_validation: usize,
    pub records_test: usize,
    pub distinct_sources: usize,
    pub private_data_authorized: bool,
    pub split_policy: String,
}

#[derive(Clone, Debug)]
pub struct InstructionDatasetRequest {
    pub input_jsonl: PathBuf,
    pub output_dir: PathBuf,
    pub dataset_name: String,
    pub language: String,
    pub private_data_authorized: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionDatasetSummary {
    pub manifest_path: PathBuf,
    pub records_total: usize,
    pub records_train: usize,
    pub records_validation: usize,
    pub records_test: usize,
    pub distinct_sources: usize,
}

pub fn prepare_instruction_dataset(
    request: &InstructionDatasetRequest,
) -> Result<InstructionDatasetSummary, String> {
    if request.dataset_name.trim().is_empty() || request.language.trim().is_empty() {
        return Err("dataset name and language are required".into());
    }
    let metadata = fs::metadata(&request.input_jsonl).map_err(|e| format!("{}: {e}", request.input_jsonl.display()))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_INPUT_BYTES {
        return Err(format!("instruction JSONL must be a non-empty regular file no larger than {MAX_INPUT_BYTES} bytes"));
    }
    let input = fs::read(&request.input_jsonl).map_err(|e| e.to_string())?;
    let input_text = std::str::from_utf8(&input).map_err(|e| format!("instruction JSONL is not UTF-8: {e}"))?;
    let mut examples = Vec::new();
    let mut sources = HashSet::new();
    let mut unique_pairs = HashSet::new();
    for (index, line) in input_text.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        if line.len() > MAX_RECORD_BYTES {
            return Err(format!("instruction record {} exceeds the {MAX_RECORD_BYTES}-byte limit", index + 1));
        }
        if examples.len() >= MAX_RECORDS {
            return Err(format!("instruction dataset exceeds the {MAX_RECORDS}-record limit"));
        }
        let example: InstructionExample = serde_json::from_str(line)
            .map_err(|e| format!("invalid instruction record {}: {e}", index + 1))?;
        if example.instruction.trim().is_empty() || example.response.trim().is_empty()
            || example.source_id.trim().is_empty() || example.source.trim().is_empty()
            || example.license.trim().is_empty()
        {
            return Err(format!("instruction record {} is missing instruction, response, source_id, source, or license", index + 1));
        }
        if example.contains_private_data && !request.private_data_authorized {
            return Err(format!("record {} contains private data but explicit authorization was not provided", index + 1));
        }
        let pair = format!("{}\0{}", example.instruction.trim(), example.response.trim());
        let pair_hash = hex::encode(Sha256::digest(pair.as_bytes()));
        if !unique_pairs.insert(pair_hash) { continue; }
        sources.insert(example.source_id.clone());
        examples.push(example);
    }
    if examples.len() < 10 {
        return Err("instruction tuning requires at least 10 unique instruction/response examples".into());
    }
    if sources.len() < 3 {
        return Err("source-isolated train/validation/test splits require at least 3 distinct source_id values".into());
    }

    let mut train = Vec::new();
    let mut validation = Vec::new();
    let mut test = Vec::new();
    for example in examples.iter() {
        let bucket = source_bucket(&example.source_id);
        let destination = if bucket < 80 { &mut train } else if bucket < 90 { &mut validation } else { &mut test };
        destination.push(serde_json::to_string(example).map_err(|e| e.to_string())?);
    }
    if train.is_empty() || validation.is_empty() || test.is_empty() {
        return Err(format!(
            "deterministic source split produced train={}, validation={}, test={}; provide more diverse source_id values",
            train.len(), validation.len(), test.len()
        ));
    }
    let train_bytes = jsonl_bytes(&train);
    let validation_bytes = jsonl_bytes(&validation);
    let test_bytes = jsonl_bytes(&test);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let manifest = InstructionDatasetManifest {
        format_version: 1,
        dataset_name: request.dataset_name.trim().to_owned(),
        language: request.language.trim().to_owned(),
        created_unix_seconds: now,
        input_sha256: hex::encode(Sha256::digest(&input)),
        train_sha256: hex::encode(Sha256::digest(&train_bytes)),
        validation_sha256: hex::encode(Sha256::digest(&validation_bytes)),
        test_sha256: hex::encode(Sha256::digest(&test_bytes)),
        records_total: examples.len(),
        records_train: train.len(),
        records_validation: validation.len(),
        records_test: test.len(),
        distinct_sources: sources.len(),
        private_data_authorized: request.private_data_authorized,
        split_policy: "source_id SHA-256 bucket: 0-79 train, 80-89 validation, 90-99 test".into(),
    };
    fs::create_dir_all(&request.output_dir).map_err(|e| e.to_string())?;
    write_atomic(&request.output_dir.join("train.jsonl"), &train_bytes)?;
    write_atomic(&request.output_dir.join("validation.jsonl"), &validation_bytes)?;
    write_atomic(&request.output_dir.join("test.jsonl"), &test_bytes)?;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    write_atomic(&request.output_dir.join("instruction-manifest.json"), &manifest_bytes)?;
    Ok(InstructionDatasetSummary {
        manifest_path: request.output_dir.join("instruction-manifest.json"),
        records_total: examples.len(), records_train: train.len(),
        records_validation: validation.len(), records_test: test.len(),
        distinct_sources: sources.len(),
    })
}

fn source_bucket(source_id: &str) -> u8 {
    let digest = Sha256::digest(source_id.as_bytes());
    digest[0] % 100
}

fn jsonl_bytes(lines: &[String]) -> Vec<u8> {
    let mut output = Vec::new();
    for line in lines {
        output.extend_from_slice(line.as_bytes());
        output.push(b'\n');
    }
    output
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{nonce}", std::process::id()));
    let temp = path.with_file_name(name);
    let result = (|| -> Result<(), String> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)
            .map_err(|e| e.to_string())?;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        fs::rename(&temp, path).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&temp); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("dragon-instruction-data-{}-{}",
            std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()))
    }

    fn fixture_sources() -> Vec<String> {
        (0..1000).map(|index| format!("document-{index}"))
            .filter(|source| matches!(source_bucket(source), 0..=99))
            .collect()
    }

    #[test]
    fn creates_deterministic_source_isolated_splits_and_manifest_hashes() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("input.jsonl");
        let mut lines = Vec::new();
        for (index, source) in fixture_sources().into_iter().take(100).enumerate() {
            let example = InstructionExample {
                instruction: format!("Question {index}"),
                response: format!("Answer {index}"),
                source_id: source,
                source: "curated fixture".into(),
                license: "CC0".into(),
                contains_private_data: false,
            };
            lines.push(serde_json::to_string(&example).unwrap());
        }
        fs::write(&input, lines.join("\n")).unwrap();
        let output = root.join("prepared");
        let request = InstructionDatasetRequest {
            input_jsonl: input, output_dir: output.clone(),
            dataset_name: "fixture".into(), language: "en".into(),
            private_data_authorized: false,
        };
        let summary = prepare_instruction_dataset(&request).unwrap();
        assert_eq!(summary.records_total, 100);
        assert!(summary.records_train > 0 && summary.records_validation > 0 && summary.records_test > 0);
        let manifest: InstructionDatasetManifest = serde_json::from_slice(
            &fs::read(&summary.manifest_path).unwrap()).unwrap();
        assert_eq!(manifest.records_total, manifest.records_train + manifest.records_validation + manifest.records_test);
        let train: Vec<InstructionExample> = fs::read_to_string(output.join("train.jsonl")).unwrap()
            .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let validation: Vec<InstructionExample> = fs::read_to_string(output.join("validation.jsonl")).unwrap()
            .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let test: Vec<InstructionExample> = fs::read_to_string(output.join("test.jsonl")).unwrap()
            .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let train_ids: HashSet<_> = train.iter().map(|e| &e.source_id).collect();
        let validation_ids: HashSet<_> = validation.iter().map(|e| &e.source_id).collect();
        let test_ids: HashSet<_> = test.iter().map(|e| &e.source_id).collect();
        assert!(train_ids.is_disjoint(&validation_ids));
        assert!(train_ids.is_disjoint(&test_ids));
        assert!(validation_ids.is_disjoint(&test_ids));
        assert_eq!(manifest.train_sha256, hex::encode(Sha256::digest(fs::read(output.join("train.jsonl")).unwrap())));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_private_examples_without_explicit_authorization() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("private.jsonl");
        let example = InstructionExample {
            instruction: "Question".into(), response: "Answer".into(),
            source_id: "source".into(), source: "private".into(),
            license: "authorized".into(), contains_private_data: true,
        };
        fs::write(&input, serde_json::to_string(&example).unwrap()).unwrap();
        let request = InstructionDatasetRequest {
            input_jsonl: input, output_dir: root.join("out"),
            dataset_name: "private".into(), language: "en".into(),
            private_data_authorized: false,
        };
        assert!(prepare_instruction_dataset(&request).unwrap_err().contains("explicit authorization"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_splits_without_source_diversity() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("same-source.jsonl");
        let lines = (0..12).map(|index| serde_json::to_string(&InstructionExample {
            instruction: format!("Question {index}"), response: format!("Answer {index}"),
            source_id: "one-document".into(), source: "fixture".into(),
            license: "CC0".into(), contains_private_data: false,
        }).unwrap()).collect::<Vec<_>>();
        fs::write(&input, lines.join("\n")).unwrap();
        let request = InstructionDatasetRequest {
            input_jsonl: input, output_dir: root.join("out"),
            dataset_name: "same".into(), language: "en".into(),
            private_data_authorized: false,
        };
        assert!(prepare_instruction_dataset(&request).unwrap_err().contains("at least 3 distinct"));
        fs::remove_dir_all(root).unwrap();
    }
}
