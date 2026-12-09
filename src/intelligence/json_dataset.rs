//! Bounded importer and previewer for ordinary JSON and JSONL training sources.
//!
//! This module only parses and previews records. It never starts training,
//! changes model weights, copies the source file, or writes dataset artifacts.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use super::personality_data::{import_dexie_export, to_training_examples, PersonalityProfile};
use std::{fs, path::{Path, PathBuf}};

pub const MAX_JSON_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_JSON_RECORDS: usize = 100_000;
pub const MAX_JSON_DEPTH: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsonDatasetKind { Instruction, Conversation, Knowledge }

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonFieldMapping {
    pub instruction: Option<String>,
    pub response: Option<String>,
    pub source_id: Option<String>,
    pub source: Option<String>,
    pub license: Option<String>,
    pub question: Option<String>,
    pub answer: Option<String>,
    pub messages: Option<String>,
    pub role: Option<String>,
    pub content: Option<String>,
    pub record_array: Option<String>,
}

impl JsonFieldMapping {
    pub fn defaults() -> Self {
        Self {
            instruction: Some("instruction".into()), response: Some("response".into()),
            source_id: Some("source_id".into()), source: Some("source".into()),
            license: Some("license".into()), question: Some("question".into()),
            answer: Some("answer".into()), messages: Some("messages".into()),
            role: Some("role".into()), content: Some("content".into()),
            record_array: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonTrainingRecord {
    pub instruction: String,
    pub response: String,
    pub source_id: String,
    pub source: String,
    pub license: String,
    pub kind: JsonDatasetKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonDatasetPreview {
    pub source_path: PathBuf,
    pub format: String,
    pub records: Vec<JsonTrainingRecord>,
    pub warnings: Vec<String>,
    /// Character profiles and source conversations found in a Dexie export.
    pub personality_profiles: Vec<PersonalityProfile>,
}

#[derive(Debug)]
pub enum JsonImportError { Io(std::io::Error), Json(String), Invalid(String), TooLarge }
impl std::fmt::Display for JsonImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "JSON dataset I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON dataset parse error: {e}"),
            Self::Invalid(e) => write!(f, "invalid JSON dataset: {e}"),
            Self::TooLarge => write!(f, "JSON dataset exceeds the 32 MiB safety limit"),
        }
    }
}
impl std::error::Error for JsonImportError {}
impl From<std::io::Error> for JsonImportError { fn from(e: std::io::Error) -> Self { Self::Io(e) } }

fn at_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = value;
    for part in path.split('.') { current = current.get(part)?; }
    Some(current)
}
fn string_at(value: &Value, path: &Option<String>) -> Option<String> {
    let v = at_path(value, path.as_deref()?).or_else(|| value.get(path.as_deref()?))?;
    match v { Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()), Value::Number(n) => Some(n.to_string()), _ => None }
}
fn check_depth(value: &Value, depth: usize) -> Result<(), JsonImportError> {
    if depth > MAX_JSON_DEPTH { return Err(JsonImportError::Invalid(format!("JSON nesting exceeds {MAX_JSON_DEPTH} levels"))); }
    match value { Value::Array(a) => for v in a { check_depth(v, depth + 1)?; }, Value::Object(o) => for v in o.values() { check_depth(v, depth + 1)?; }, _ => {} }
    Ok(())
}
fn collect_values<'a>(root: &'a Value, mapping: &JsonFieldMapping) -> Result<Vec<&'a Value>, JsonImportError> {
    if let Some(path) = &mapping.record_array {
        return at_path(root, path).and_then(Value::as_array).map(|a| a.iter().collect())
            .ok_or_else(|| JsonImportError::Invalid(format!("record array path '{path}' was not an array")));
    }
    if let Some(a) = root.as_array() { return Ok(a.iter().collect()); }
    for key in ["records", "data", "examples", "items"] {
        if let Some(a) = root.get(key).and_then(Value::as_array) { return Ok(a.iter().collect()); }
    }
    Ok(vec![root])
}
fn parse_record(value: &Value, mapping: &JsonFieldMapping, index: usize, default_source: &str, default_license: &str) -> Result<Vec<JsonTrainingRecord>, JsonImportError> {
    if let Some(messages_path) = &mapping.messages {
        if let Some(messages) = at_path(value, messages_path).and_then(Value::as_array) {
            let mut result = Vec::new();
            let source_id = string_at(value, &mapping.source_id).unwrap_or_else(|| format!("record-{index}"));
            let source = string_at(value, &mapping.source).unwrap_or_else(|| default_source.to_owned());
            let license = string_at(value, &mapping.license).unwrap_or_else(|| default_license.to_owned());
            let mut pending_user: Option<String> = None;
            for message in messages {
                let role = string_at(message, &mapping.role).unwrap_or_default().to_ascii_lowercase();
                let content = string_at(message, &mapping.content).unwrap_or_default();
                if role == "user" { pending_user = Some(content); }
                else if role == "assistant" {
                    if let Some(question) = pending_user.take() {
                        result.push(JsonTrainingRecord { instruction: question, response: content, source_id: source_id.clone(), source: source.clone(), license: license.clone(), kind: JsonDatasetKind::Conversation });
                    }
                }
            }
            if !result.is_empty() { return Ok(result); }
        }
    }
    let source_id = string_at(value, &mapping.source_id).unwrap_or_else(|| format!("record-{index}"));
    let source = string_at(value, &mapping.source).unwrap_or_else(|| default_source.to_owned());
    let license = string_at(value, &mapping.license).unwrap_or_else(|| default_license.to_owned());
    if let (Some(instruction), Some(response)) = (string_at(value, &mapping.instruction), string_at(value, &mapping.response)) {
        return Ok(vec![JsonTrainingRecord { instruction, response, source_id, source, license, kind: JsonDatasetKind::Instruction }]);
    }
    if let (Some(question), Some(answer)) = (string_at(value, &mapping.question), string_at(value, &mapping.answer)) {
        return Ok(vec![JsonTrainingRecord { instruction: question, response: answer, source_id, source, license, kind: JsonDatasetKind::Instruction }]);
    }
    let title = value.get("title").and_then(Value::as_str).unwrap_or("Reference material");
    let body = value.get("content").or_else(|| value.get("text")).or_else(|| value.get("body")).and_then(Value::as_str);
    if let Some(body) = body.filter(|s| !s.trim().is_empty()) {
        return Ok(vec![JsonTrainingRecord { instruction: format!("Summarize and answer questions using this reference: {title}"), response: body.trim().to_owned(), source_id, source, license, kind: JsonDatasetKind::Knowledge }]);
    }
    Err(JsonImportError::Invalid(format!("record {index} has no mapped instruction/response, question/answer, conversation messages, or knowledge content")))
}

/// Parse a JSON/JSONL file into a bounded preview. The source is read-only;
/// caller approval and a separate preparation action are required before training.
pub fn preview_json_dataset(path: impl AsRef<Path>, mapping: &JsonFieldMapping, default_source: &str, default_license: &str) -> Result<JsonDatasetPreview, JsonImportError> {
    let path = path.as_ref();
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() == 0 { return Err(JsonImportError::Invalid("source must be a non-empty regular file".into())); }
    if metadata.len() > MAX_JSON_BYTES { return Err(JsonImportError::TooLarge); }
    let bytes = fs::read(path)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| JsonImportError::Invalid(format!("source is not UTF-8: {e}")))?;
    let mut warnings = Vec::new();
    let force_jsonl = path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("jsonl"));
    let parsed_document = if force_jsonl { None } else { serde_json::from_str::<Value>(text).ok() };
    let mut personality_profiles = Vec::new();
    let (values, format): (Vec<Value>, String) = if let Some(root) = parsed_document {
        check_depth(&root, 0)?;
        if root.get("formatName").and_then(Value::as_str) == Some("dexie") {
            let imported = import_dexie_export(&root).map_err(JsonImportError::Invalid)?
                .ok_or_else(|| JsonImportError::Invalid("Dexie export could not be recognized".into()))?;
            let examples = to_training_examples(&imported);
            personality_profiles = imported.profiles;
            for warning in imported.warnings { warnings.push(warning); }
            let records = examples.into_iter().map(|example| JsonTrainingRecord {
                instruction: example.instruction, response: example.response, source_id: example.source_id,
                source: default_source.to_owned(), license: default_license.to_owned(), kind: JsonDatasetKind::Conversation,
            }).collect::<Vec<_>>();
            if records.is_empty() {
                return Err(JsonImportError::Invalid("Dexie export contains character profiles but no usable user/character exchanges".into()));
            }
            return Ok(JsonDatasetPreview { source_path: path.to_path_buf(), format: "Dexie conversation + personality".into(), records, warnings, personality_profiles });
        }
        (collect_values(&root, mapping)?.into_iter().cloned().collect(), "JSON".into())
    } else {
        let mut values = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() { continue; }
            let value: Value = serde_json::from_str(line).map_err(|e| JsonImportError::Json(format!("line {}: {e}", line_no + 1)))?;
            check_depth(&value, 0)?;
            values.push(value);
            if values.len() > MAX_JSON_RECORDS { return Err(JsonImportError::Invalid("record count exceeds 100,000".into())); }
        }
        if !force_jsonl { warnings.push("The file was not a single JSON document; detected newline-delimited JSON by content.".into()); }
        (values, "JSONL".into())
    };
    if values.len() > MAX_JSON_RECORDS { return Err(JsonImportError::Invalid("record count exceeds 100,000".into())); }
    let mut records = Vec::new();
    for (i, value) in values.iter().enumerate() {
        match parse_record(value, mapping, i + 1, default_source, default_license) {
            Ok(mut parsed) => records.append(&mut parsed),
            Err(error) => warnings.push(error.to_string()),
        }
        if records.len() > MAX_JSON_RECORDS { return Err(JsonImportError::Invalid("expanded record count exceeds 100,000".into())); }
    }
    if records.is_empty() { return Err(JsonImportError::Invalid("no usable training records were found".into())); }
    if !warnings.is_empty() { warnings.push("Unmapped records are excluded from this preview; review before approving preparation.".into()); }
    Ok(JsonDatasetPreview { source_path: path.to_path_buf(), format, records, warnings, personality_profiles })
}


/// Convert a reviewed JSON/JSONL preview into the existing provenance-aware
/// instruction dataset pipeline. The temporary normalized JSONL is deleted
/// whether preparation succeeds or fails; the original source is never changed.
pub fn prepare_json_instruction_dataset(
    input: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    dataset_name: &str,
    language: &str,
    source: &str,
    license: &str,
    contains_private_data: bool,
    private_data_authorized: bool,
    mapping: &JsonFieldMapping,
) -> Result<super::instruction_dataset::InstructionDatasetSummary, String> {
    use super::instruction_dataset::{prepare_instruction_dataset, InstructionDatasetRequest, InstructionExample};
    if source.trim().is_empty() || license.trim().is_empty() {
        return Err("JSON training requires an explicit source name and license/terms".into());
    }
    let preview = preview_json_dataset(input.as_ref(), mapping, source, license).map_err(|e| e.to_string())?;
    if preview.records.iter().any(|r| r.license.trim().is_empty() || r.source.trim().is_empty()) {
        return Err("every imported record must have source and license provenance".into());
    }
    let temp = std::env::temp_dir().join(format!("dragon-json-normalized-{}.jsonl", uuid::Uuid::new_v4()));
    let result = (|| -> Result<super::instruction_dataset::InstructionDatasetSummary, String> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| e.to_string())?;
        use std::io::Write;
        for record in &preview.records {
            let normalized = InstructionExample {
                instruction: record.instruction.clone(),
                response: record.response.clone(),
                source_id: record.source_id.clone(),
                source: record.source.clone(),
                license: record.license.clone(),
                contains_private_data,
            };
            serde_json::to_writer(&mut file, &normalized).map_err(|e| e.to_string())?;
            file.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        file.sync_all().map_err(|e| e.to_string())?;
        prepare_instruction_dataset(&InstructionDatasetRequest {
            input_jsonl: temp.clone(),
            output_dir: output_dir.as_ref().to_path_buf(),
            dataset_name: dataset_name.to_owned(),
            language: language.to_owned(),
            private_data_authorized,
        })
    })();
    let _ = fs::remove_file(&temp);
    result
}

#[cfg(test)] mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    fn fixture(name: &str, body: &str) -> PathBuf { let p = std::env::temp_dir().join(format!("dragon-{name}-{}-{}.json", std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos())); fs::write(&p, body).unwrap(); p }
    #[test] fn imports_dexie_personality_and_conversations_as_one_dataset() {
        let p = fixture("dexie-personality", r#"{"formatName":"dexie","formatVersion":1,"data":{"data":[
          {"tableName":"characters","rows":[{"id":4,"name":"Angela","roleInstruction":"Be precise.","generalWritingInstructions":"Stay in character."}]},
          {"tableName":"threads","rows":[{"id":9,"name":"Arrival","characterId":4}]},
          {"tableName":"messages","rows":[
            {"threadId":9,"characterId":-1,"order":1,"message":"Hello"},
            {"threadId":9,"characterId":4,"order":2,"message":"Good day."}
          ]}
        ]}}"#);
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert_eq!(preview.personality_profiles.len(), 1);
        assert_eq!(preview.personality_profiles[0].name, "Angela");
        assert_eq!(preview.records.len(), 1);
        assert!(preview.records[0].instruction.contains("Be precise."));
        let _ = fs::remove_file(p);
    }

    #[test] fn imports_dexie_personality_and_conversations_as_one_dataset() {
        let p = fixture("dexie-personality", r#"{"formatName":"dexie","formatVersion":1,"data":{"data":[
          {"tableName":"characters","rows":[{"id":4,"name":"Angela","roleInstruction":"Be precise.","generalWritingInstructions":"Stay in character."}]},
          {"tableName":"threads","rows":[{"id":9,"name":"Arrival","characterId":4}]},
          {"tableName":"messages","rows":[
            {"threadId":9,"characterId":-1,"order":1,"message":"Hello"},
            {"threadId":9,"characterId":4,"order":2,"message":"Good day."}
          ]}
        ]}}"#);
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert_eq!(preview.personality_profiles.len(), 1);
        assert_eq!(preview.personality_profiles[0].name, "Angela");
        assert_eq!(preview.records.len(), 1);
        assert!(preview.records[0].instruction.contains("Be precise."));
        let _ = fs::remove_file(p);
    }
    #[test] fn imports_array_and_nested_custom_field_mapping() {
        let p = fixture("json-array", r#"{"payload":{"items":[{"ask":{"q":"Why?"},"reply":{"a":"Because."}}]}}"#);
        let mut m = JsonFieldMapping::defaults(); m.record_array = Some("payload.items".into()); m.instruction = Some("ask.q".into()); m.response = Some("reply.a".into());
        let preview = preview_json_dataset(&p, &m, "fixture", "unknown").unwrap();
        assert_eq!(preview.records[0].instruction, "Why?"); assert_eq!(preview.records[0].response, "Because."); let _=fs::remove_file(p);
    }
    #[test] fn imports_conversation_message_pairs() {
        let p = fixture("json-chat", r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}"#);
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "unknown").unwrap();
        assert_eq!(preview.records.len(), 1); assert_eq!(preview.records[0].kind, JsonDatasetKind::Conversation); let _=fs::remove_file(p);
    }
    #[test] fn prepares_json_into_existing_provenance_aware_sft_splits() {
        let root = std::env::temp_dir().join(format!("dragon-json-sft-{}-{}", std::process::id(), SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("examples.json");
        let values: Vec<Value> = (0..120).map(|i| serde_json::json!({
            "instruction": format!("Question {i}"), "response": format!("Answer {i}"),
            "source_id": format!("document-{i}"), "source": "fixture"
        })).collect();
        fs::write(&input, serde_json::to_vec(&values).unwrap()).unwrap();
        let original = fs::read(&input).unwrap();
        let output = root.join("prepared");
        let summary = prepare_json_instruction_dataset(&input, &output, "fixture", "en", "fixture", "CC0", false, false, &JsonFieldMapping::defaults()).unwrap();
        assert_eq!(summary.records_total, 120);
        assert_eq!(fs::read(&input).unwrap(), original);
        assert!(output.join("train.jsonl").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test] fn detects_jsonl_content_even_when_extension_is_json() {
        let p = fixture("jsonl-content", "{\"instruction\":\"Q1\",\"response\":\"A1\"}\n{\"instruction\":\"Q2\",\"response\":\"A2\"}");
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "CC0").unwrap();
        assert_eq!(preview.format, "JSONL");
        assert_eq!(preview.records.len(), 2);
        assert!(preview.warnings.iter().any(|w| w.contains("detected newline-delimited")));
        let _ = fs::remove_file(p);
    }

    #[test] fn rejects_deeply_nested_json() {
        let p = fixture("json-depth", &format!("{}0{}", "[".repeat(MAX_JSON_DEPTH+2), "]".repeat(MAX_JSON_DEPTH+2)));
        assert!(preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "unknown").is_err()); let _=fs::remove_file(p);
    }
}
