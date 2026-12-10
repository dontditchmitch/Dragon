//! Local, deterministic text-corpus preparation for Dragon training.
//!
//! Dataset files and prepared splits are caller-owned paths and must be kept
//! outside the source repository. This module never uploads data or reads chat
//! history. A caller must provide provenance and explicitly attest to private
//! data authorization when private material is included.

use super::artifact_io::{sha256_bytes as hash_bytes, sha256_reader as hash_reader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

const MAX_SOURCE_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_RECORD_BYTES: usize = 1024 * 1024;
const MANIFEST_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetSource {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetManifest {
    pub format_version: u32,
    pub name: String,
    pub source_description: String,
    pub license: String,
    pub language: String,
    pub collected_on: String,
    pub preprocessing: String,
    pub contains_private_data: bool,
    pub private_data_authorized: bool,
    pub sources: Vec<DatasetSource>,
    pub records_seen: u64,
    pub records_kept: u64,
    pub duplicates_removed: u64,
    pub train_records: u64,
    pub validation_records: u64,
    pub test_records: u64,
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
}

#[derive(Clone, Debug)]
pub struct DatasetPrepareRequest {
    pub name: String,
    pub source_description: String,
    pub license: String,
    pub language: String,
    /// ISO-8601 collection date supplied by the dataset owner.
    pub collected_on: String,
    pub contains_private_data: bool,
    pub private_data_authorized: bool,
    pub source_files: Vec<PathBuf>,
    pub output_dir: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetPrepareSummary {
    pub manifest_path: PathBuf,
    pub records_seen: u64,
    pub records_kept: u64,
    pub duplicates_removed: u64,
    pub train_records: u64,
    pub validation_records: u64,
    pub test_records: u64,
}

#[derive(Debug)]
pub enum DatasetError {
    InvalidMetadata(&'static str),
    PrivateDataNotAuthorized,
    NoSourceFiles,
    SourceTooLarge(PathBuf),
    RecordTooLarge(PathBuf),
    Io(std::io::Error),
    Serialization(serde_json::Error),
}

impl std::fmt::Display for DatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMetadata(field) => write!(f, "dataset metadata is missing or invalid: {field}"),
            Self::PrivateDataNotAuthorized => write!(f, "private data requires explicit authorization"),
            Self::NoSourceFiles => write!(f, "select at least one source text file"),
            Self::SourceTooLarge(path) => write!(f, "source file exceeds the 256 MiB safety limit: {}", path.display()),
            Self::RecordTooLarge(path) => write!(f, "record exceeds the 1 MiB safety limit: {}", path.display()),
            Self::Io(error) => write!(f, "dataset I/O failed: {error}"),
            Self::Serialization(error) => write!(f, "dataset manifest serialization failed: {error}"),
        }
    }
}
impl std::error::Error for DatasetError {}
impl From<std::io::Error> for DatasetError { fn from(value: std::io::Error) -> Self { Self::Io(value) } }
impl From<serde_json::Error> for DatasetError { fn from(value: serde_json::Error) -> Self { Self::Serialization(value) } }

/// Recursively collect supported local corpus files from dropped files/folders.
/// Symbolic links are ignored to avoid following paths outside the selected folder tree.
/// Supported generic-corpus formats are UTF-8 .txt, .md, .csv, and .tsv files.
pub fn collect_supported_text_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, DatasetError> {
    fn visit(path: &Path, found: &mut BTreeSet<PathBuf>) -> Result<(), DatasetError> {
        let metadata = fs::symlink_metadata(path)?;
        if metadata.file_type().is_symlink() { return Ok(()); }
        if metadata.is_dir() {
            let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
            entries.sort_by_key(|entry| entry.path());
            for entry in entries { visit(&entry.path(), found)?; }
        } else if metadata.is_file() {
            let supported = path.extension().and_then(|ext| ext.to_str())
                .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "txt" | "md" | "csv" | "tsv"));
            if supported { found.insert(path.to_path_buf()); }
        }
        Ok(())
    }
    let mut found = BTreeSet::new();
    for path in paths { visit(path, &mut found)?; }
    if found.is_empty() { return Err(DatasetError::NoSourceFiles); }
    Ok(found.into_iter().collect())
}

/// Prepare UTF-8 line-oriented text files into stable 80/10/10 splits.
///
/// Normalization trims lines and collapses internal whitespace. Identical
/// normalized records are removed before splitting. Split assignment is based
/// on the SHA-256 digest of each record, so duplicate content cannot leak
/// between train/validation/test and reruns produce identical output.
pub fn prepare_dataset(request: &DatasetPrepareRequest) -> Result<DatasetPrepareSummary, DatasetError> {
    validate_request(request)?;
    fs::create_dir_all(&request.output_dir)?;

    let mut sources = request.source_files.clone();
    sources.sort();
    let mut seen = HashSet::<String>::new();
    let mut train = Vec::new();
    let mut validation = Vec::new();
    let mut test = Vec::new();
    let mut source_metadata = Vec::with_capacity(sources.len());
    let mut records_seen = 0_u64;
    let mut duplicates_removed = 0_u64;

    for path in &sources {
        let metadata = fs::metadata(path)?;
        if !metadata.is_file() { return Err(DatasetError::InvalidMetadata("source_files must be regular files")); }
        if metadata.len() > MAX_SOURCE_FILE_BYTES { return Err(DatasetError::SourceTooLarge(path.clone())); }
        let mut source_file = File::open(path)?;
        let source_hash = hash_reader(&mut source_file)?;
        source_metadata.push(DatasetSource { path: path.clone(), sha256: source_hash, bytes: metadata.len() });

        let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("").to_ascii_lowercase();
        let mut add_record = |record: String| -> Result<(), DatasetError> {
            if record.len() > MAX_RECORD_BYTES { return Err(DatasetError::RecordTooLarge(path.clone())); }
            let normalized = record.split_whitespace().collect::<Vec<_>>().join(" ");
            if normalized.is_empty() { return Ok(()); }
            records_seen = records_seen.saturating_add(1);
            let digest = hex::encode(Sha256::digest(normalized.as_bytes()));
            if !seen.insert(digest.clone()) {
                duplicates_removed = duplicates_removed.saturating_add(1);
                return Ok(());
            }
            let bucket = u64::from_be_bytes(
                Sha256::digest(digest.as_bytes())[..8].try_into().expect("SHA-256 prefix has eight bytes"),
            ) % 100;
            match bucket {
                0..=79 => train.push(normalized),
                80..=89 => validation.push(normalized),
                _ => test.push(normalized),
            }
            Ok(())
        };
        if extension == "csv" || extension == "tsv" {
            let delimiter = if extension == "tsv" { b'\t' } else { b',' };
            let reader = BufReader::new(File::open(path)?);
            let mut header: Option<Vec<String>> = None;
            visit_delimited_rows(reader, delimiter, path, |row| {
                if header.is_none() {
                    header = Some(row);
                    return Ok(());
                }
                let columns = header.as_deref().unwrap_or_default();
                let record = if columns.len() == row.len() && !columns.is_empty() {
                    columns.iter().zip(row.iter()).map(|(key, value)| format!("{key}: {value}")).collect::<Vec<_>>().join(" | ")
                } else {
                    row.join(" | ")
                };
                add_record(record)
            })?;
        } else {
            let reader = BufReader::new(File::open(path)?);
            for line in reader.lines() {
                add_record(line?)?;
            }
        }
    }

    if train.is_empty() || validation.is_empty() || test.is_empty() {
        return Err(DatasetError::InvalidMetadata("dataset must produce non-empty train, validation, and test splits"));
    }

    // Invalidate an earlier manifest before replacing any split files.
    let manifest_path = request.output_dir.join("dataset-manifest.json");
    if manifest_path.exists() { fs::remove_file(&manifest_path)?; }

    let train_bytes = split_bytes(&train);
    let validation_bytes = split_bytes(&validation);
    let test_bytes = split_bytes(&test);
    let preprocessing = "UTF-8 line records; trim and collapse whitespace; discard blank records; SHA-256 deduplication; deterministic content-hash 80/10/10 split".to_owned();
    let manifest = DatasetManifest {
        format_version: MANIFEST_VERSION,
        name: request.name.trim().to_owned(),
        source_description: request.source_description.trim().to_owned(),
        license: request.license.trim().to_owned(),
        language: request.language.trim().to_owned(),
        collected_on: request.collected_on.trim().to_owned(),
        preprocessing,
        contains_private_data: request.contains_private_data,
        private_data_authorized: request.private_data_authorized,
        sources: source_metadata,
        records_seen,
        records_kept: seen.len() as u64,
        duplicates_removed,
        train_records: train.len() as u64,
        validation_records: validation.len() as u64,
        test_records: test.len() as u64,
        train_sha256: hash_bytes(&train_bytes),
        validation_sha256: hash_bytes(&validation_bytes),
        test_sha256: hash_bytes(&test_bytes),
    };

    write_atomic(&request.output_dir.join("train.txt"), &train_bytes)?;
    write_atomic(&request.output_dir.join("validation.txt"), &validation_bytes)?;
    write_atomic(&request.output_dir.join("test.txt"), &test_bytes)?;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic(&manifest_path, &manifest_bytes)?;

    Ok(DatasetPrepareSummary {
        manifest_path,
        records_seen,
        records_kept: seen.len() as u64,
        duplicates_removed,
        train_records: train.len() as u64,
        validation_records: validation.len() as u64,
        test_records: test.len() as u64,
    })
}


/// Results of the automatic post-preparation dataset integrity and quality review.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetEvaluation {
    pub records_seen: u64,
    pub records_kept: u64,
    pub duplicates_removed: u64,
    pub train_bytes: u64,
    pub validation_bytes: u64,
    pub test_bytes: u64,
    pub training_compatible: bool,
    pub warnings: Vec<String>,
}

/// Re-open and verify prepared splits before Dragon offers training.
/// This is an integrity/fitness review, not a semantic or factual-quality judge.
pub fn evaluate_prepared_dataset(output_dir: impl AsRef<Path>) -> Result<DatasetEvaluation, DatasetError> {
    let output_dir = output_dir.as_ref();
    let manifest_bytes = fs::read(output_dir.join("dataset-manifest.json"))?;
    if manifest_bytes.len() > 4 * 1024 * 1024 {
        return Err(DatasetError::InvalidMetadata("dataset manifest exceeds the 4 MiB evaluation limit"));
    }
    let manifest: DatasetManifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.format_version != MANIFEST_VERSION {
        return Err(DatasetError::InvalidMetadata("unsupported dataset manifest version"));
    }
    let mut split_stats = Vec::new();
    for (name, expected_hash, expected_records) in [
        ("train", &manifest.train_sha256, manifest.train_records),
        ("validation", &manifest.validation_sha256, manifest.validation_records),
        ("test", &manifest.test_sha256, manifest.test_records),
    ] {
        let path = output_dir.join(format!("{name}.txt"));
        let metadata = fs::metadata(&path)?;
        if !metadata.is_file() { return Err(DatasetError::InvalidMetadata("prepared split is not a regular file")); }
        let mut file = File::open(&path)?;
        if hash_reader(&mut file)? != expected_hash.as_str() {
            return Err(DatasetError::InvalidMetadata("prepared split hash does not match its manifest"));
        }
        let records = BufReader::new(File::open(&path)?).lines().try_fold(0_u64, |count, line| {
            let line = line?;
            Ok::<u64, std::io::Error>(count + u64::from(!line.trim().is_empty()))
        })?;
        if records != expected_records || records == 0 {
            return Err(DatasetError::InvalidMetadata("prepared split record count does not match its manifest"));
        }
        split_stats.push((metadata.len(), records));
    }
    let training_compatible = split_stats[0].0 <= 16 * 1024 * 1024
        && split_stats[1].0 <= 4 * 1024 * 1024
        && split_stats[2].0 <= 4 * 1024 * 1024;
    let mut warnings = Vec::new();
    if manifest.records_kept < 100 {
        warnings.push("Small corpus: fewer than 100 unique records may produce weak or unstable training.".to_owned());
    }
    if manifest.records_seen > 0 && manifest.duplicates_removed.saturating_mul(5) > manifest.records_seen {
        warnings.push("More than 20% of non-empty source records were duplicates.".to_owned());
    }
    if split_stats[0].0 > 16 * 1024 * 1024 {
        warnings.push("Training split exceeds the current 16 MiB trainer limit; Dragon will reject it until capacity is expanded or the dataset is reduced.".to_owned());
    }
    if split_stats[1].0 > 4 * 1024 * 1024 || split_stats[2].0 > 4 * 1024 * 1024 {
        warnings.push("Validation or test split exceeds the current 4 MiB evaluation limit; Dragon will reject it until the dataset is reduced.".to_owned());
    }
    Ok(DatasetEvaluation {
        records_seen: manifest.records_seen, records_kept: manifest.records_kept,
        duplicates_removed: manifest.duplicates_removed, train_bytes: split_stats[0].0,
        validation_bytes: split_stats[1].0, test_bytes: split_stats[2].0,
        training_compatible, warnings,
    })
}

/// Parse RFC-4180-style delimited rows without loading the whole source file.
/// Quoted fields may contain delimiters, escaped quotes, and line breaks.
fn visit_delimited_rows<R, F>(
    mut reader: R,
    delimiter: u8,
    path: &Path,
    mut on_row: F,
) -> Result<(), DatasetError>
where
    R: BufRead,
    F: FnMut(Vec<String>) -> Result<(), DatasetError>,
{
    let mut row = Vec::new();
    let mut field = Vec::new();
    let mut in_quotes = false;
    let mut quote_closed = false;
    let mut record_bytes = 0usize;
    let mut byte = [0u8; 1];
    loop {
        let count = reader.read(&mut byte)?;
        if count == 0 {
            if in_quotes {
                return Err(DatasetError::InvalidMetadata("delimited file ends inside a quoted field"));
            }
            if !field.is_empty() || !row.is_empty() || quote_closed {
                row.push(String::from_utf8(std::mem::take(&mut field))
                    .map_err(|_| DatasetError::InvalidMetadata("CSV/TSV must contain valid UTF-8"))?);
                on_row(std::mem::take(&mut row))?;
            }
            break;
        }
        let b = byte[0];
        record_bytes = record_bytes.saturating_add(1);
        if record_bytes > MAX_RECORD_BYTES {
            return Err(DatasetError::RecordTooLarge(path.to_path_buf()));
        }
        if in_quotes {
            if b == b'"' {
                if reader.fill_buf()?.first().copied() == Some(b'"') {
                    let mut escaped = [0u8; 1];
                    reader.read_exact(&mut escaped)?;
                    record_bytes = record_bytes.saturating_add(1);
                    if record_bytes > MAX_RECORD_BYTES {
                        return Err(DatasetError::RecordTooLarge(path.to_path_buf()));
                    }
                    field.push(b'"');
                } else {
                    in_quotes = false;
                    quote_closed = true;
                }
            } else {
                field.push(b);
            }
            continue;
        }
        if quote_closed {
            if b == delimiter {
                row.push(String::from_utf8(std::mem::take(&mut field))
                    .map_err(|_| DatasetError::InvalidMetadata("CSV/TSV must contain valid UTF-8"))?);
                quote_closed = false;
            } else if b == b'\n' || b == b'\r' {
                row.push(String::from_utf8(std::mem::take(&mut field))
                    .map_err(|_| DatasetError::InvalidMetadata("CSV/TSV must contain valid UTF-8"))?);
                on_row(std::mem::take(&mut row))?;
                quote_closed = false;
                record_bytes = 0;
                if b == b'\r' && reader.fill_buf()?.first().copied() == Some(b'\n') {
                    let mut lf = [0u8; 1];
                    reader.read_exact(&mut lf)?;
                }
            } else {
                return Err(DatasetError::InvalidMetadata("unexpected character after closing CSV/TSV quote"));
            }
        } else if b == b'"' && field.is_empty() {
            in_quotes = true;
        } else if b == delimiter {
            row.push(String::from_utf8(std::mem::take(&mut field))
                .map_err(|_| DatasetError::InvalidMetadata("CSV/TSV must contain valid UTF-8"))?);
        } else if b == b'\n' || b == b'\r' {
            row.push(String::from_utf8(std::mem::take(&mut field))
                .map_err(|_| DatasetError::InvalidMetadata("CSV/TSV must contain valid UTF-8"))?);
            on_row(std::mem::take(&mut row))?;
            record_bytes = 0;
            if b == b'\r' && reader.fill_buf()?.first().copied() == Some(b'\n') {
                let mut lf = [0u8; 1];
                reader.read_exact(&mut lf)?;
            }
        } else {
            field.push(b);
        }
    }
    Ok(())
}

fn validate_request(request: &DatasetPrepareRequest) -> Result<(), DatasetError> {
    if request.name.trim().is_empty() {
        return Err(DatasetError::InvalidMetadata("name"));
    }
    // Provenance fields are optional. Validate the collection date only when supplied.
    if !request.collected_on.trim().is_empty()
        && chrono::NaiveDate::parse_from_str(request.collected_on.trim(), "%Y-%m-%d").is_err()
    {
        return Err(DatasetError::InvalidMetadata("collected_on must be an ISO-8601 date (YYYY-MM-DD) when provided"));
    }
    if request.contains_private_data && !request.private_data_authorized { return Err(DatasetError::PrivateDataNotAuthorized); }
    if request.source_files.is_empty() { return Err(DatasetError::NoSourceFiles); }
    if request.source_files.iter().any(|path| path.starts_with(&request.output_dir)) {
        return Err(DatasetError::InvalidMetadata("output directory cannot contain source files"));
    }
    Ok(())
}

fn split_bytes(records: &[String]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for record in records { bytes.extend_from_slice(record.as_bytes()); bytes.push(b'\n'); }
    bytes
}
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), DatasetError> {
    let temp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = OpenOptions::new().write(true).create(true).truncate(true).open(&temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    // Windows does not replace an existing destination with rename(). The
    // manifest is written last, so readers never treat partial splits as ready.
    if path.exists() { fs::remove_file(path)?; }
    fs::rename(&temp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn temp_dir() -> PathBuf { std::env::temp_dir().join(format!("dragon-dataset-test-{}", Uuid::new_v4())) }
    fn request(root: &Path) -> DatasetPrepareRequest {
        let source = root.join("source.txt");
        let records = (0..500).map(|index| format!("unique training example number {index}")).collect::<Vec<_>>().join("\n");
        fs::write(&source, format!("{records}\nunique training example number 1\n\n")).unwrap();
        DatasetPrepareRequest {
            name: "test corpus".into(), source_description: "synthetic test records".into(),
            license: "CC0-1.0".into(), language: "en".into(), collected_on: "2026-12-07".into(),
            contains_private_data: false, private_data_authorized: false,
            source_files: vec![source], output_dir: root.join("prepared"),
        }
    }

    #[test]
    fn recursively_collects_supported_files_and_ignores_other_formats() {
        let root = temp_dir();
        fs::create_dir_all(root.join("nested")).unwrap();
        fs::write(root.join("a.txt"), "alpha").unwrap();
        fs::write(root.join("nested").join("b.md"), "beta").unwrap();
        fs::write(root.join("nested").join("ignored.pdf"), "not parsed").unwrap();
        let files = collect_supported_text_files(&[root.clone()]).unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.iter().any(|path| path.ends_with("a.txt")));
        assert!(files.iter().any(|path| path.ends_with("b.md")));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parses_csv_quotes_escaped_quotes_and_embedded_newlines() {
        let input = "name,description\r\nDragon,\"large, flying creature\"\r\nQuote,\"said \"\"hello\"\"\r\nnext line\"\r\n";
        let mut rows = Vec::new();
        visit_delimited_rows(BufReader::new(input.as_bytes()), b',', Path::new("test.csv"), |row| { rows.push(row); Ok(()) }).unwrap();
        assert_eq!(rows[0], vec!["name", "description"]);
        assert_eq!(rows[1], vec!["Dragon", "large, flying creature"]);
        assert_eq!(rows[2], vec!["Quote", "said \"hello\"\r\nnext line"]);
    }

    #[test]
    fn parses_tsv_using_tabs_as_delimiters() {
        let input = "role\tcontent\nuser\thello\nassistant\thi\n";
        let mut rows = Vec::new();
        visit_delimited_rows(BufReader::new(input.as_bytes()), b'\t', Path::new("test.tsv"), |row| { rows.push(row); Ok(()) }).unwrap();
        assert_eq!(rows, vec![vec!["role", "content"], vec!["user", "hello"], vec!["assistant", "hi"]]);
    }

    #[test]
    fn rejects_unterminated_delimited_quote() {
        let input = "name,content\nuser,\"unfinished";
        assert!(visit_delimited_rows(BufReader::new(input.as_bytes()), b',', Path::new("bad.csv"), |_| Ok(())).is_err());
    }

    #[test]
    fn rejects_drop_without_supported_corpus_files() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        fs::write(root.join("notes.pdf"), "not supported").unwrap();
        assert!(matches!(collect_supported_text_files(&[root.clone()]), Err(DatasetError::NoSourceFiles)));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn prepares_reproducible_splits_and_manifest() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        let req = request(&root);
        let first = prepare_dataset(&req).unwrap();
        assert_eq!(first.records_seen, 501);
        assert_eq!(first.duplicates_removed, 1);
        assert_eq!(first.records_kept, 500);
        assert_eq!(first.train_records + first.validation_records + first.test_records, 500);
        let before = fs::read(req.output_dir.join("train.txt")).unwrap();
        prepare_dataset(&req).unwrap();
        assert_eq!(before, fs::read(req.output_dir.join("train.txt")).unwrap());
        let manifest: DatasetManifest = serde_json::from_slice(&fs::read(first.manifest_path).unwrap()).unwrap();
        assert_eq!(manifest.format_version, MANIFEST_VERSION);
        assert_eq!(manifest.records_kept, 500);
        assert_eq!(manifest.train_sha256, hash_bytes(&before));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn evaluates_prepared_dataset_and_rejects_tampered_splits() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        let req = request(&root);
        let prepared = prepare_dataset(&req).unwrap();
        let evaluation = evaluate_prepared_dataset(&req.output_dir).unwrap();
        assert_eq!(evaluation.records_seen, prepared.records_seen);
        assert_eq!(evaluation.records_kept, prepared.records_kept);
        assert_eq!(evaluation.train_bytes, fs::metadata(req.output_dir.join("train.txt")).unwrap().len());
        fs::write(req.output_dir.join("train.txt"), "tampered\n").unwrap();
        assert!(evaluate_prepared_dataset(&req.output_dir).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn accepts_optional_provenance_fields_when_blank() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        let mut req = request(&root);
        req.source_description.clear();
        req.license.clear();
        req.language.clear();
        req.collected_on.clear();
        let result = prepare_dataset(&req);
        assert!(result.is_ok(), "optional provenance should not block preparation: {result:?}");
        let manifest: DatasetManifest = serde_json::from_slice(
            &fs::read(req.output_dir.join("dataset-manifest.json")).unwrap()
        ).unwrap();
        assert!(manifest.source_description.is_empty());
        assert!(manifest.license.is_empty());
        assert!(manifest.language.is_empty());
        assert!(manifest.collected_on.is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_private_data_without_explicit_authorization() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        let mut req = request(&root); req.contains_private_data = true;
        assert!(matches!(prepare_dataset(&req), Err(DatasetError::PrivateDataNotAuthorized)));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_tiny_splits() {
        let root = temp_dir(); fs::create_dir_all(&root).unwrap();
        let mut req = request(&root);
        let tiny_source = root.join("tiny.txt");
        fs::write(&tiny_source, "only one unique record\n").unwrap();
        req.source_files = vec![tiny_source];
        assert!(matches!(
            prepare_dataset(&req),
            Err(DatasetError::InvalidMetadata("dataset must produce non-empty train, validation, and test splits"))
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
