//! Explicit, provenance-tracked instruction/response dataset preparation.
//!
//! This pipeline is deliberately separate from raw-text pretraining. It accepts
//! curated supervised examples only, isolates source IDs across splits, and
//! writes local JSONL artifacts plus a content-addressed manifest.
use super::artifact_io::sha256_bytes;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, io::{BufRead, BufReader, Write}, path::{Path, PathBuf}, time::{SystemTime, UNIX_EPOCH}};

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


#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionReadinessStatus { Ready, Warnings, Blocked }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionDatasetReadiness {
    pub status: InstructionReadinessStatus,
    pub records_total: usize,
    pub records_train: usize,
    pub records_validation: usize,
    pub records_test: usize,
    pub distinct_sources: usize,
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
    pub checks_passed: Vec<String>,
}

impl InstructionDatasetReadiness {
    pub fn is_trainable(&self) -> bool {
        self.status != InstructionReadinessStatus::Blocked
    }
}

/// Verify an instruction dataset before the UI offers explicit SFT approval.
/// This checks dataset integrity and split quality; the SFT worker separately
/// checks compatibility with the selected evaluated starting model/tokenizer.
pub fn assess_instruction_dataset(
    output_dir: impl AsRef<Path>,
) -> Result<InstructionDatasetReadiness, String> {
    const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
    const MAX_SPLIT_BYTES: u64 = 32 * 1024 * 1024;
    const MIN_TRAIN: usize = 10;
    const MIN_HELD_OUT: usize = 2;

    let root = output_dir.as_ref();
    let manifest_path = root.join("instruction-manifest.json");
    let manifest_meta = fs::metadata(&manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    if !manifest_meta.is_file() || manifest_meta.len() == 0 || manifest_meta.len() > MAX_MANIFEST_BYTES {
        return Err("instruction manifest must be a non-empty regular file no larger than 4 MiB".into());
    }
    let manifest_bytes = fs::read(&manifest_path).map_err(|e| e.to_string())?;
    let manifest: InstructionDatasetManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("instruction manifest JSON is invalid: {e}"))?;
    if manifest.format_version != 1 {
        return Err(format!("unsupported instruction manifest version {}", manifest.format_version));
    }

    let mut blockers = Vec::new();
    let mut warnings = Vec::new();
    let mut checks_passed = Vec::new();
    let mut observed_counts = [0_usize; 3];
    let mut source_splits = std::collections::HashMap::<String, usize>::new();
    let mut pair_hashes = HashSet::new();
    let split_specs = [
        ("train.jsonl", &manifest.train_sha256, manifest.records_train),
        ("validation.jsonl", &manifest.validation_sha256, manifest.records_validation),
        ("test.jsonl", &manifest.test_sha256, manifest.records_test),
    ];

    for (index, (name, expected_hash, expected_records)) in split_specs.iter().enumerate() {
        let path = root.join(*name);
        let metadata = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_SPLIT_BYTES {
            blockers.push(format!("{name} must be a non-empty regular file no larger than 32 MiB."));
            continue;
        }
        let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let actual_hash = hex::encode(Sha256::digest(&bytes));
        if actual_hash.as_str() != expected_hash.as_str() {
            blockers.push(format!("{name} SHA-256 does not match the instruction manifest."));
            continue;
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| format!("{name} is not valid UTF-8: {e}"))?;
        let mut split_count = 0_usize;
        for (line_index, line) in text.lines().enumerate() {
            if line.trim().is_empty() { continue; }
            if line.len() > MAX_RECORD_BYTES {
                blockers.push(format!("{name} record {} exceeds the 256 KiB safety limit.", line_index + 1));
                continue;
            }
            let example: InstructionExample = match serde_json::from_str(line) {
                Ok(value) => value,
                Err(error) => {
                    blockers.push(format!("{name} record {} is invalid JSON: {error}", line_index + 1));
                    continue;
                }
            };
            if example.instruction.trim().is_empty() || example.response.trim().is_empty()
                || example.source_id.trim().is_empty() || example.source.trim().is_empty()
                || example.license.trim().is_empty()
            {
                blockers.push(format!("{name} record {} is missing required instruction or provenance fields.", line_index + 1));
                continue;
            }
            let pair = format!("{}\0{}", example.instruction.trim(), example.response.trim());
            let pair_hash = hex::encode(Sha256::digest(pair.as_bytes()));
            if !pair_hashes.insert(pair_hash) {
                blockers.push(format!("Duplicate instruction/response pair detected in {name}; re-prepare to remove duplicates."));
            }
            match source_splits.get(&example.source_id) {
                Some(previous) if *previous != index => {
                    blockers.push(format!("Source ID '{}' appears in more than one split; source leakage detected.", example.source_id));
                }
                _ => { source_splits.insert(example.source_id.clone(), index); }
            }
            if example.contains_private_data && !manifest.private_data_authorized {
                blockers.push(format!("{name} contains private data but the manifest does not record authorization."));
            }
            split_count += 1;
        }
        observed_counts[index] = split_count;
        if split_count != *expected_records {
            blockers.push(format!("{name} contains {split_count} records, but the manifest declares {expected_records}."));
        }
    }

    if blockers.is_empty() {
        checks_passed.push("All three JSONL splits pass SHA-256, UTF-8, record schema, and provenance validation.".into());
    }
    if observed_counts[0] < MIN_TRAIN {
        blockers.push(format!("Training split has {} examples; at least {MIN_TRAIN} are required.", observed_counts[0]));
    }
    for (name, count) in [("validation", observed_counts[1]), ("test", observed_counts[2])] {
        if count < MIN_HELD_OUT {
            blockers.push(format!("{name} split has {count} examples; at least {MIN_HELD_OUT} are required."));
        }
    }
    if observed_counts.iter().all(|count| *count >= MIN_HELD_OUT)
        && observed_counts[0] >= MIN_TRAIN
    {
        checks_passed.push("Training, validation, and test splits meet the minimum example counts.".into());
    }
    let total = observed_counts.iter().sum::<usize>();
    let distinct_sources = source_splits.len();
    if total != manifest.records_total {
        blockers.push(format!("Split total {total} does not match manifest total {}.", manifest.records_total));
    }
    if distinct_sources != manifest.distinct_sources {
        blockers.push(format!("Observed source count {distinct_sources} does not match manifest count {}.", manifest.distinct_sources));
    }
    if manifest.records_train != observed_counts[0]
        || manifest.records_validation != observed_counts[1]
        || manifest.records_test != observed_counts[2]
    {
        blockers.push("Manifest split counts do not match the validated JSONL files.".into());
    } else if total == manifest.records_total && distinct_sources == manifest.distinct_sources {
        checks_passed.push("Manifest record totals and independent-source count match the actual files.".into());
    }
    if total < 100 {
        warnings.push("Small supervised dataset: fewer than 100 unique examples may lead to weak or unstable adaptation.".into());
    }
    if observed_counts[1] < 10 || observed_counts[2] < 10 {
        warnings.push("Held-out validation/test splits are small; evaluation metrics may be noisy.".into());
    }
    if distinct_sources < 10 {
        warnings.push("Fewer than 10 independent sources; performance may generalize poorly to new conversations or documents.".into());
    }
    let status = if !blockers.is_empty() { InstructionReadinessStatus::Blocked }
        else if !warnings.is_empty() { InstructionReadinessStatus::Warnings }
        else { InstructionReadinessStatus::Ready };
    Ok(InstructionDatasetReadiness {
        status, records_total: total, records_train: observed_counts[0],
        records_validation: observed_counts[1], records_test: observed_counts[2],
        distinct_sources, blockers, warnings, checks_passed,
    })
}

/// Read a single JSONL record with a hard allocation ceiling.
fn read_bounded_line<R: BufRead>(reader: &mut R, line: &mut Vec<u8>) -> Result<bool, String> {
    line.clear();
    loop {
        let available = reader.fill_buf().map_err(|error| error.to_string())?;
        if available.is_empty() { return Ok(!line.is_empty()); }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let count = newline.map_or(available.len(), |index| index + 1);
        if line.len().saturating_add(count) > MAX_RECORD_BYTES {
            return Err(format!("instruction record exceeds the {MAX_RECORD_BYTES}-byte limit"));
        }
        line.extend_from_slice(&available[..count]);
        reader.consume(count);
        if newline.is_some() { return Ok(true); }
    }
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
    let mut input_hasher = Sha256::new();
    let mut sources = HashSet::new();
    let mut unique_pairs = HashSet::new();
    let mut unique_count = 0usize;
    let mut line_number = 0usize;
    {
        let file = fs::File::open(&request.input_jsonl).map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(file);
        let mut line = Vec::new();
        while read_bounded_line(&mut reader, &mut line)? {
            line_number += 1;
            input_hasher.update(&line);
            let trimmed = line.strip_suffix(b"\\n").unwrap_or(&line);
            let trimmed = trimmed.strip_suffix(b"\\r").unwrap_or(trimmed);
            if trimmed.iter().all(u8::is_ascii_whitespace) { continue; }
            if unique_count >= MAX_RECORDS {
                return Err(format!("instruction dataset exceeds the {MAX_RECORDS}-record limit"));
            }
            let example: InstructionExample = serde_json::from_slice(trimmed)
                .map_err(|e| format!("invalid instruction record {line_number}: {e}"))?;
            validate_instruction_example(&example, line_number, request.private_data_authorized)?;
            let pair = format!("{}\\0{}", example.instruction.trim(), example.response.trim());
            if !unique_pairs.insert(sha256_bytes(pair.as_bytes())) { continue; }
            sources.insert(example.source_id.clone());
            unique_count += 1;
        }
    }
    if unique_count < 10 {
        return Err("instruction tuning requires at least 10 unique instruction/response examples".into());
    }
    if sources.len() < 3 {
        return Err("source-isolated train/validation/test splits require at least 3 distinct source_id values".into());
    }

    let input_hash = hex::encode(input_hasher.finalize());
    fs::create_dir_all(&request.output_dir).map_err(|e| e.to_string())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let stage = request.output_dir.join(format!(".instruction-stage-{}-{nonce}", std::process::id()));
    fs::create_dir(&stage).map_err(|e| format!("create staging directory: {e}"))?;
    let staged_result = (|| -> Result<InstructionDatasetManifest, String> {
        let mut writers = [
            SplitWriter::create(stage.join("train.jsonl"))?,
            SplitWriter::create(stage.join("validation.jsonl"))?,
            SplitWriter::create(stage.join("test.jsonl"))?,
        ];
        let file = fs::File::open(&request.input_jsonl).map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(file);
        let mut line = Vec::new();
        let mut second_pass_unique = HashSet::new();
        let mut second_input_hasher = Sha256::new();
        let mut second_line_number = 0usize;
        while read_bounded_line(&mut reader, &mut line)? {
            second_line_number += 1;
            second_input_hasher.update(&line);
            let trimmed = line.strip_suffix(b"\\n").unwrap_or(&line);
            let trimmed = trimmed.strip_suffix(b"\\r").unwrap_or(trimmed);
            if trimmed.iter().all(u8::is_ascii_whitespace) { continue; }
            let example: InstructionExample = serde_json::from_slice(trimmed)
                .map_err(|e| format!("invalid instruction record {second_line_number}: {e}"))?;
            validate_instruction_example(&example, second_line_number, request.private_data_authorized)?;
            let pair = format!("{}\\0{}", example.instruction.trim(), example.response.trim());
            if !second_pass_unique.insert(sha256_bytes(pair.as_bytes())) { continue; }
            let bucket = source_bucket(&example.source_id);
            let split = if bucket < 80 { 0 } else if bucket < 90 { 1 } else { 2 };
            let mut serialized = serde_json::to_vec(&example).map_err(|e| e.to_string())?;
            serialized.push(b'\\n');
            writers[split].write_record(&serialized)?;
        }
        if second_pass_unique.len() != unique_count || hex::encode(second_input_hasher.finalize()) != input_hash {
            return Err("input changed while instruction splits were being prepared; retry the import".into());
        }
        for (name, writer) in ["train.jsonl", "validation.jsonl", "test.jsonl"].iter().zip(writers.iter()) {
            if writer.count == 0 {
                return Err(format!("deterministic source split produced an empty {name}; provide more diverse source_id values"));
            }
        }
        let finalized = writers.into_iter().map(SplitWriter::finish).collect::<Result<Vec<_>, _>>()?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        Ok(InstructionDatasetManifest {
            format_version: 1,
            dataset_name: request.dataset_name.trim().to_owned(),
            language: request.language.trim().to_owned(),
            created_unix_seconds: now,
            input_sha256: input_hash.clone(),
            train_sha256: finalized[0].0.clone(),
            validation_sha256: finalized[1].0.clone(),
            test_sha256: finalized[2].0.clone(),
            records_total: unique_count,
            records_train: finalized[0].1,
            records_validation: finalized[1].1,
            records_test: finalized[2].1,
            distinct_sources: sources.len(),
            private_data_authorized: request.private_data_authorized,
            split_policy: "source_id SHA-256 bucket: 0-79 train, 80-89 validation, 90-99 test".into(),
        })
    })();
    let manifest = match staged_result {
        Ok(value) => value,
        Err(error) => { let _ = fs::remove_dir_all(&stage); return Err(error); }
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        let _ = fs::remove_dir_all(&stage); e.to_string()
    })?;
    let manifest_path = stage.join("instruction-manifest.json");
    let manifest_write = (|| -> Result<(), String> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&manifest_path)
            .map_err(|e| e.to_string())?;
        file.write_all(&manifest_bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())
    })();
    if let Err(error) = manifest_write {
        let _ = fs::remove_dir_all(&stage);
        return Err(format!("write staged manifest: {error}"));
    }
    commit_instruction_stage(&stage, &request.output_dir)?;
    Ok(InstructionDatasetSummary {
        manifest_path: request.output_dir.join("instruction-manifest.json"),
        records_total: unique_count,
        records_train: manifest.records_train,
        records_validation: manifest.records_validation,
        records_test: manifest.records_test,
        distinct_sources: sources.len(),
    })
}


fn validate_instruction_example(example: &InstructionExample, line: usize, private_authorized: bool) -> Result<(), String> {
    if example.instruction.trim().is_empty() || example.response.trim().is_empty()
        || example.source_id.trim().is_empty() || example.source.trim().is_empty()
        || example.license.trim().is_empty()
    {
        return Err(format!("instruction record {line} is missing instruction, response, source_id, source, or license"));
    }
    if example.contains_private_data && !private_authorized {
        return Err(format!("record {line} contains private data but explicit authorization was not provided"));
    }
    Ok(())
}

struct SplitWriter {
    path: PathBuf,
    writer: std::io::BufWriter<fs::File>,
    hasher: Sha256,
    count: usize,
}

impl SplitWriter {
    fn create(path: PathBuf) -> Result<Self, String> {
        let file = fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .map_err(|e| format!("create staged split {}: {e}", path.display()))?;
        Ok(Self { path, writer: std::io::BufWriter::new(file), hasher: Sha256::new(), count: 0 })
    }

    fn write_record(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.writer.write_all(bytes).map_err(|e| e.to_string())?;
        self.hasher.update(bytes);
        self.count += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<(String, usize), String> {
        self.writer.flush().map_err(|e| e.to_string())?;
        self.writer.get_ref().sync_all().map_err(|e| e.to_string())?;
        Ok((hex::encode(self.hasher.finalize()), self.count))
    }
}

/// Publish all split files and the manifest as one recoverable replacement.
/// The manifest is installed last so readers never treat a partial set as ready.
fn commit_instruction_stage(stage: &Path, output: &Path) -> Result<(), String> {
    let names = ["train.jsonl", "validation.jsonl", "test.jsonl", "instruction-manifest.json"];
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let backup = output.join(format!(".instruction-backup-{}-{nonce}", std::process::id()));
    fs::create_dir(&backup).map_err(|e| format!("create dataset backup staging: {e}"))?;
    let mut backed_up = Vec::new();
    let mut installed = Vec::new();
    let result = (|| -> Result<(), String> {
        for name in names {
            let current = output.join(name);
            if current.exists() {
                fs::rename(&current, backup.join(name)).map_err(|e| format!("stage previous {name}: {e}"))?;
                backed_up.push(name);
            }
        }
        for name in names {
            fs::rename(stage.join(name), output.join(name)).map_err(|e| format!("publish {name}: {e}"))?;
            installed.push(name);
        }
        Ok(())
    })();
    if let Err(error) = result {
        for name in installed.iter().rev() { let _ = fs::remove_file(output.join(name)); }
        for name in backed_up.iter().rev() { let _ = fs::rename(backup.join(name), output.join(name)); }
        let _ = fs::remove_dir_all(&backup);
        let _ = fs::remove_dir_all(stage);
        return Err(error);
    }
    let _ = fs::remove_dir_all(&backup);
    let _ = fs::remove_dir_all(stage);
    Ok(())
}

fn source_bucket(source_id: &str) -> u8 {
    let digest = Sha256::digest(source_id.as_bytes());
    digest[0] % 100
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
    fn rejects_instruction_jsonl_records_over_the_streaming_limit() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("oversized.jsonl");
        let mut file = fs::File::create(&input).unwrap();
        file.write_all(format!("{{\"instruction\":\"{}\"}}", "x".repeat(MAX_RECORD_BYTES)).as_bytes()).unwrap();
        let request = InstructionDatasetRequest {
            input_jsonl: input, output_dir: root.join("out"),
            dataset_name: "oversized".into(), language: "en".into(),
            private_data_authorized: false,
        };
        assert!(prepare_instruction_dataset(&request).unwrap_err().contains("record exceeds"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn readiness_accepts_valid_splits_and_detects_tampering() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("input.jsonl");
        let lines = fixture_sources().into_iter().take(100).enumerate().map(|(index, source)| {
            serde_json::to_string(&InstructionExample {
                instruction: format!("Question {index}"),
                response: format!("Answer {index}"),
                source_id: source, source: "fixture".into(), license: "CC0".into(),
                contains_private_data: false,
            }).unwrap()
        }).collect::<Vec<_>>();
        fs::write(&input, lines.join("\n")).unwrap();
        let output = root.join("prepared");
        prepare_instruction_dataset(&InstructionDatasetRequest {
            input_jsonl: input, output_dir: output.clone(), dataset_name: "readiness".into(),
            language: "en".into(), private_data_authorized: false,
        }).unwrap();
        let report = assess_instruction_dataset(&output).unwrap();
        assert!(report.is_trainable(), "{report:?}");
        assert!(report.blockers.is_empty());
        fs::write(output.join("train.jsonl"), "{}\n").unwrap();
        let report = assess_instruction_dataset(&output).unwrap();
        assert_eq!(report.status, InstructionReadinessStatus::Blocked);
        assert!(!report.is_trainable());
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
    #[test]
    fn failed_split_generation_preserves_previous_dataset_files() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let input = root.join("same-bucket.jsonl");
        let sources = (0..1000).map(|index| format!("source-{index}"))
            .filter(|source| source_bucket(source) < 80).take(12).collect::<Vec<_>>();
        let lines = sources.iter().enumerate().map(|(index, source)| {
            serde_json::to_string(&InstructionExample {
                instruction: format!("Question {index}"), response: format!("Answer {index}"),
                source_id: source.clone(), source: "fixture".into(), license: "CC0".into(),
                contains_private_data: false,
            }).unwrap()
        }).collect::<Vec<_>>();
        fs::write(&input, lines.join("\\n")).unwrap();
        let output = root.join("prepared");
        fs::create_dir_all(&output).unwrap();
        fs::write(output.join("train.jsonl"), "previous-train").unwrap();
        fs::write(output.join("validation.jsonl"), "previous-validation").unwrap();
        fs::write(output.join("test.jsonl"), "previous-test").unwrap();
        fs::write(output.join("instruction-manifest.json"), "previous-manifest").unwrap();
        let result = prepare_instruction_dataset(&InstructionDatasetRequest {
            input_jsonl: input, output_dir: output.clone(), dataset_name: "failure".into(),
            language: "en".into(), private_data_authorized: false,
        });
        assert!(result.unwrap_err().contains("empty validation.jsonl"));
        assert_eq!(fs::read_to_string(output.join("train.jsonl")).unwrap(), "previous-train");
        assert_eq!(fs::read_to_string(output.join("validation.jsonl")).unwrap(), "previous-validation");
        assert_eq!(fs::read_to_string(output.join("test.jsonl")).unwrap(), "previous-test");
        assert_eq!(fs::read_to_string(output.join("instruction-manifest.json")).unwrap(), "previous-manifest");
        fs::remove_dir_all(root).unwrap();
    }

}
