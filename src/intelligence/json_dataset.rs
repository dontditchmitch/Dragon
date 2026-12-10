//! Bounded importer and previewer for ordinary JSON and JSONL training sources.
//!
//! This module only parses and previews records. It never starts training,
//! changes model weights, copies the source file, or writes dataset artifacts.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use super::personality_data::{import_dexie_export, to_training_examples, PersonalityProfile};
use std::{fs, io::{BufRead, BufReader}, path::{Path, PathBuf}};

pub const MAX_JSON_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_JSONL_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_JSONL_RECORD_BYTES: usize = 1024 * 1024;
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
            Self::TooLarge => write!(f, "source exceeds the safety limit for its detected format"),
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
fn slug_text(value: &str) -> String {
    let normalized = value.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>();
    let compact = normalized.split('-').filter(|part| !part.is_empty()).take(8).collect::<Vec<_>>().join("-");
    if compact.is_empty() { "imported-character".into() } else { compact }
}

fn preview_text_conversation(
    path: &Path, text: &str, default_source: &str, default_license: &str,
) -> Result<JsonDatasetPreview, JsonImportError> {
    let mut character_name = path.file_stem().and_then(|v| v.to_str()).unwrap_or("Imported character").to_owned();
    let mut core_traits = Vec::new();
    let mut writing_traits = Vec::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut current: Option<usize> = None;
    let mut warnings = Vec::new();
    let mut saw_explicit_character = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            if current.is_some() { turns[current.unwrap()].1.push('\n'); }
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let metadata = [
            ("character:", "name"), ("character name:", "name"), ("name:", "name"),
            ("personality:", "core"), ("traits:", "core"), ("character traits:", "core"),
            ("description:", "core"), ("background:", "core"), ("role:", "core"),
            ("speaking style:", "writing"), ("writing style:", "writing"),
            ("writing instructions:", "writing"), ("role instructions:", "core"),
            ("instructions:", "core"),
        ];
        if let Some((prefix, target)) = metadata.iter().find(|(prefix, _)| lower.starts_with(prefix)) {
            let value = line[prefix.len()..].trim();
            if !value.is_empty() {
                match *target {
                    "name" => { character_name = value.to_owned(); saw_explicit_character = true; }
                    "writing" => writing_traits.push(value.to_owned()),
                    _ => core_traits.push(value.to_owned()),
                }
                continue;
            }
        }

        let labelled = if line.starts_with('[') {
            line.find(']').map(|end| (line[1..end].trim().to_owned(), line[end + 1..].trim().to_owned()))
        } else {
            line.find(':').and_then(|colon| {
                let label = line[..colon].trim();
                let content = line[colon + 1..].trim();
                if !label.is_empty() && label.chars().count() <= 48 && !content.is_empty()
                    && !label.contains('/') && !label.contains('\\') {
                    Some((label.to_owned(), content.to_owned()))
                } else { None }
            })
        };
        if let Some((speaker, content)) = labelled {
            let role = speaker.to_ascii_lowercase();
            let normalized = if ["user", "human", "you", "human user", "{{user}}", "{{user_name}}"].contains(&role.as_str()) {
                "user".to_owned()
            } else if ["assistant", "ai", "bot", "character", "system assistant", "{{char}}", "{{character}}", "{{assistant}}"].contains(&role.as_str()) {
                "character".to_owned()
            } else {
                if !saw_explicit_character && character_name == path.file_stem().and_then(|v| v.to_str()).unwrap_or("Imported character") {
                    character_name = speaker.clone();
                }
                "character".to_owned()
            };
            turns.push((normalized, content));
            current = Some(turns.len() - 1);
        } else if let Some(index) = current {
            if !turns[index].1.is_empty() { turns[index].1.push('\n'); }
            turns[index].1.push_str(line);
        } else {
            // Keep leading narrative/context as a separate user-provided context block.
            turns.push(("context".into(), line.to_owned()));
            current = Some(turns.len() - 1);
        }
    }

    let usable_dialogue = turns.iter().any(|(role, _)| role == "user")
        && turns.iter().any(|(role, _)| role == "character");
    if !usable_dialogue {
        let body = text.trim();
        if body.is_empty() { return Err(JsonImportError::Invalid("text file is empty".into())); }
        let record = JsonTrainingRecord {
            instruction: format!("Use the following reference material when answering questions: {}", path.file_name().and_then(|v| v.to_str()).unwrap_or("imported text")),
            response: body.to_owned(),
            source_id: format!("text:{}", slug_text(&path.display().to_string())),
            source: default_source.to_owned(), license: default_license.to_owned(),
            kind: JsonDatasetKind::Knowledge,
        };
        warnings.push("No clear speaker-labelled dialogue was detected; imported as reference text rather than a character conversation.".into());
        return Ok(JsonDatasetPreview { source_path: path.to_path_buf(), format: "Plain text reference".into(), records: vec![record], warnings, personality_profiles: Vec::new() });
    }

    let mut records = Vec::new();
    let mut examples = Vec::new();
    let mut dialogue_turns = Vec::new();
    for (role, content) in turns {
        if role == "context" { continue; }
        dialogue_turns.push((role.clone(), content.clone()));
        if role == "character" && dialogue_turns.iter().rev().nth(1).is_some_and(|(r, _)| r == "user") {
            let start = dialogue_turns.len().saturating_sub(7);
            let history = dialogue_turns[start..dialogue_turns.len() - 1].iter().map(|(r, t)| format!("{r}: {t}")).collect::<Vec<_>>().join("\n");
            let instruction = format!("Respond as {}.\n{}{}\n\nConversation:\n{}",
                character_name,
                if core_traits.is_empty() { String::new() } else { format!("Personality and character traits: {}\n", core_traits.join("; ")) },
                if writing_traits.is_empty() { String::new() } else { format!("Writing style: {}\n", writing_traits.join("; ")) },
                history);
            let response = content.clone();
            records.push(JsonTrainingRecord {
                instruction, response: response.clone(),
                source_id: format!("text:{}", slug_text(&path.display().to_string())),
                source: default_source.to_owned(), license: default_license.to_owned(),
                kind: JsonDatasetKind::Conversation,
            });
            let example_turns = dialogue_turns[start..].iter().map(|(speaker, text)| super::personality_data::PersonalityTurn {
                speaker: speaker.clone(), text: text.clone(),
            }).collect();
            examples.push(super::personality_data::PersonalityExample {
                thread_id: slug_text(&path.display().to_string()),
                thread_name: path.file_stem().and_then(|v| v.to_str()).unwrap_or("Imported conversation").to_owned(),
                training_approved: false,
                turns: example_turns,
            });
        }
    }
    if records.is_empty() {
        return Err(JsonImportError::Invalid("speaker labels were detected, but no user-to-character response pairs could be formed".into()));
    }
    let profile = PersonalityProfile {
        profile_id: slug_text(&format!("{}-{}", character_name, path.file_stem().and_then(|v| v.to_str()).unwrap_or("conversation"))),
        name: character_name,
        core_instructions: core_traits.join("\n"),
        writing_instructions: writing_traits.join("\n"),
        learned_preferences: Vec::new(),
        conversation_threads: Vec::new(),
        lore_entries: Vec::new(),
        imported_thread_count: 1,
        imported_exchange_count: records.len(),
        conversation_examples: examples,
        source_format: "Plain-text labelled conversation".into(),
        contains_private_data: true,
    };
    if core_traits.is_empty() && writing_traits.is_empty() {
        warnings.push("No explicit personality metadata was found. Dragon imported dialogue examples but did not invent character traits.".into());
    }
    Ok(JsonDatasetPreview {
        source_path: path.to_path_buf(), format: "Plain text conversation".into(),
        records, warnings, personality_profiles: vec![profile],
    })
}

fn preview_character_card(
    path: &Path, root: &Value, default_source: &str, default_license: &str,
) -> Result<Option<JsonDatasetPreview>, JsonImportError> {
    let data = root.get("data").unwrap_or(root);
    let is_character_card = root.get("spec").and_then(Value::as_str).is_some_and(|v| v.starts_with("chara_card"))
        || (data.get("name").and_then(Value::as_str).is_some()
            && (data.get("personality").is_some() || data.get("description").is_some())
            && (data.get("mes_example").is_some() || root.get("spec").is_some()));
    if !is_character_card { return Ok(None); }
    let name = data.get("name").and_then(Value::as_str).unwrap_or("Imported character").trim();
    let description = data.get("description").and_then(Value::as_str).unwrap_or("");
    let personality = data.get("personality").and_then(Value::as_str).unwrap_or("");
    let scenario = data.get("scenario").and_then(Value::as_str).unwrap_or("");
    let system_prompt = data.get("system_prompt").and_then(Value::as_str).unwrap_or("");
    let writing = data.get("post_history_instructions").and_then(Value::as_str).unwrap_or("");
    let examples = data.get("mes_example").and_then(Value::as_str).unwrap_or("");
    let mut profile = PersonalityProfile {
        profile_id: slug_text(&format!("{}-{}", name, path.file_stem().and_then(|v| v.to_str()).unwrap_or("character-card"))),
        name: name.to_owned(),
        core_instructions: [description, personality, scenario, system_prompt].into_iter()
            .filter(|v| !v.trim().is_empty()).collect::<Vec<_>>().join("\n"),
        writing_instructions: writing.to_owned(),
        learned_preferences: Vec::new(), conversation_examples: Vec::new(),
        conversation_threads: Vec::new(), lore_entries: Vec::new(),
        imported_thread_count: 0, imported_exchange_count: 0,
        source_format: root.get("spec").and_then(Value::as_str).unwrap_or("JSON character card").to_owned(),
        contains_private_data: true,
    };
    let mut records = Vec::new();
    let mut warnings = Vec::new();
    if !examples.trim().is_empty() {
        let dialogue = format!("Character: {name}\nDescription: {description}\nPersonality: {personality}\nRole instructions: {system_prompt}\nWriting instructions: {writing}\n{}",
            examples.replace("{{user}}", "User").replace("{{char}}", name)
                .replace("{{assistant}}", name).replace("<START>", ""));
        let parsed = preview_text_conversation(path, &dialogue, default_source, default_license)?;
        records = parsed.records;
        warnings.extend(parsed.warnings);
        if let Some(extracted) = parsed.personality_profiles.into_iter().next() {
            profile.conversation_examples = extracted.conversation_examples;
            profile.imported_thread_count = extracted.imported_thread_count;
            profile.imported_exchange_count = extracted.imported_exchange_count;
        }
    }
    if records.is_empty() {
        warnings.push("Character card traits were extracted into Personality. No complete user/character example pairs were found for supervised training.".into());
    }
    Ok(Some(JsonDatasetPreview {
        source_path: path.to_path_buf(), format: "JSON character card".into(),
        records, warnings, personality_profiles: vec![profile],
    }))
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

/// Read one JSONL record without allowing an individual line to grow without
/// bound. The file-level limit is checked separately before this reader starts.
fn read_bounded_jsonl_line<R: BufRead>(reader: &mut R, line: &mut Vec<u8>) -> Result<bool, JsonImportError> {
    line.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(!line.is_empty());
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let count = newline.map_or(available.len(), |index| index + 1);
        if line.len().saturating_add(count) > MAX_JSONL_RECORD_BYTES {
            return Err(JsonImportError::Invalid(format!(
                "JSONL record exceeds the {} byte per-record limit",
                MAX_JSONL_RECORD_BYTES
            )));
        }
        line.extend_from_slice(&available[..count]);
        reader.consume(count);
        if newline.is_some() {
            return Ok(true);
        }
    }
}

/// Stream JSONL records through the shared field mapper. Only the preview's
/// normalized output records are retained; the source document and a second
/// Vec<Value> are never loaded into memory.
fn preview_jsonl_streaming(
    path: &Path,
    mapping: &JsonFieldMapping,
    default_source: &str,
    default_license: &str,
) -> Result<JsonDatasetPreview, JsonImportError> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(JsonImportError::Invalid("source must be a non-empty regular file".into()));
    }
    if metadata.len() > MAX_JSONL_BYTES {
        return Err(JsonImportError::TooLarge);
    }
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut line = Vec::new();
    let mut records = Vec::new();
    let mut warnings = Vec::new();
    let mut line_no = 0usize;
    let mut non_empty_records = 0usize;
    while read_bounded_jsonl_line(&mut reader, &mut line)? {
        line_no += 1;
        let trimmed = line.strip_suffix(b"\n").unwrap_or(&line);
        let trimmed = trimmed.strip_suffix(b"\r").unwrap_or(trimmed);
        if trimmed.iter().all(u8::is_ascii_whitespace) { continue; }
        non_empty_records += 1;
        if non_empty_records > MAX_JSON_RECORDS {
            return Err(JsonImportError::Invalid("JSONL record count exceeds 100,000".into()));
        }
        let value: Value = serde_json::from_slice(trimmed)
            .map_err(|error| JsonImportError::Json(format!("line {line_no}: {error}")))?;
        check_depth(&value, 0)?;
        match parse_record(&value, mapping, line_no, default_source, default_license) {
            Ok(mut parsed) => records.append(&mut parsed),
            Err(error) => warnings.push(format!("line {line_no}: {error}")),
        }
        if records.len() > MAX_JSON_RECORDS {
            return Err(JsonImportError::Invalid("JSONL record count exceeds 100,000".into()));
        }
    }
    if records.is_empty() {
        return Err(JsonImportError::Invalid("no usable training records were found in JSONL".into()));
    }
    if !warnings.is_empty() {
        warnings.push("Unmapped records are excluded from this preview; review before approving preparation.".into());
    }
    Ok(JsonDatasetPreview {
        source_path: path.to_path_buf(),
        format: "JSONL (streamed)".into(),
        records,
        warnings,
        personality_profiles: Vec::new(),
    })
}


pub fn preview_json_dataset(path: impl AsRef<Path>, mapping: &JsonFieldMapping, default_source: &str, default_license: &str) -> Result<JsonDatasetPreview, JsonImportError> {
    let path = path.as_ref();
    if path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("jsonl")) {
        return preview_jsonl_streaming(path, mapping, default_source, default_license);
    }
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() == 0 { return Err(JsonImportError::Invalid("source must be a non-empty regular file".into())); }
    if metadata.len() > MAX_JSON_BYTES { return Err(JsonImportError::TooLarge); }
    let bytes = fs::read(path)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| JsonImportError::Invalid(format!("source is not UTF-8: {e}")))?;
    let extension = path.extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase();
    if extension == "txt" || extension == "md" || extension == "markdown" {
        return preview_text_conversation(path, text, default_source, default_license);
    }
    let mut warnings = Vec::new();
    let force_jsonl = path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("jsonl"));
    let parsed_document = if force_jsonl { None } else { serde_json::from_str::<Value>(text).ok() };
    // Detect the actual content rather than trusting the filename. This also
    // lets users import plain-text conversations saved with a .json extension.
    if parsed_document.is_none() && !force_jsonl {
        let non_empty_lines = text.lines().filter(|line| !line.trim().is_empty()).collect::<Vec<_>>();
        let looks_like_jsonl = !non_empty_lines.is_empty()
            && non_empty_lines.iter().all(|line| serde_json::from_str::<Value>(line).is_ok());
        let starts_like_json_document = text.trim_start().starts_with('{') || text.trim_start().starts_with('[');
        if !looks_like_jsonl && !starts_like_json_document {
            return preview_text_conversation(path, text, default_source, default_license);
        }
    }
    let mut personality_profiles = Vec::new();
    let (values, format): (Vec<Value>, String) = if let Some(root) = parsed_document {
        check_depth(&root, 0)?;
        if let Some(card) = preview_character_card(path, &root, default_source, default_license)? { return Ok(card); }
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
                warnings.push("Character profiles were found, but no complete user/character exchanges were available for supervised training.".into());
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
    if preview.records.is_empty() {
        return Err("the file contains personality data but no supervised dialogue examples; import the personality profile without preparing an SFT dataset".into());
    }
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
        // Imported dialogue is intentionally not eligible for SFT until the user approves it.
        assert!(preview.records.is_empty());
        assert_eq!(preview.personality_profiles[0].conversation_examples.len(), 1);
        assert!(!preview.personality_profiles[0].conversation_examples[0].training_approved);
        assert!(preview.personality_profiles[0].conversation_examples[0].turns.last().unwrap().text.contains("Good day."));
        let _ = fs::remove_file(p);
    }

    #[test] fn imports_labelled_text_and_extracts_personality_traits() {
        let p = fixture("roleplay", "Character: Angela\nPersonality: Calm, observant, precise.\nSpeaking style: Polite and concise.\n\nUser: Hello.\nAngela: Good morning.\nUser: How are you?\nAngela: Quite well, thank you.");
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert_eq!(preview.format, "Plain text conversation");
        assert_eq!(preview.records.len(), 2);
        assert_eq!(preview.personality_profiles.len(), 1);
        assert_eq!(preview.personality_profiles[0].name, "Angela");
        assert!(preview.personality_profiles[0].core_instructions.contains("Calm"));
        assert!(preview.personality_profiles[0].writing_instructions.contains("Polite"));
        let _ = fs::remove_file(p);
    }

    #[test] fn imports_unlabelled_text_as_reference_without_fabricating_traits() {
        let p = fixture("plain-reference", "Dragon should learn from this reference document.");
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert_eq!(preview.records[0].kind, JsonDatasetKind::Knowledge);
        assert!(preview.personality_profiles.is_empty());
        let _ = fs::remove_file(p);
    }

    #[test] fn imports_sillytavern_character_card_traits_and_examples() {
        let p = fixture("character-card", r#"{"spec":"chara_card_v2","data":{"name":"Angela","description":"A meticulous archivist.","personality":"Calm and observant.","scenario":"A quiet library.","system_prompt":"Stay in character.","post_history_instructions":"Speak politely.","mes_example":"<START>\\n{{user}}: Hello.\\n{{char}}: Good morning."}}"#);
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert_eq!(preview.format, "JSON character card");
        assert_eq!(preview.personality_profiles[0].name, "Angela");
        assert!(preview.personality_profiles[0].core_instructions.contains("Calm"));
        assert_eq!(preview.records.len(), 1);
        let _ = fs::remove_file(p);
    }

    #[test] fn imports_character_card_traits_without_fabricating_training_pairs() {
        let p = fixture("character-card-only", r#"{"spec":"chara_card_v2","data":{"name":"Angela","description":"An archivist.","personality":"Careful and thoughtful."}}"#);
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "user-provided").unwrap();
        assert!(preview.records.is_empty());
        assert_eq!(preview.personality_profiles.len(), 1);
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


    #[test]
    fn streams_explicit_jsonl_without_whole_file_document_parsing() {
        let p = fixture("streamed-jsonl", concat!(r#"{"instruction":"Q1","response":"A1"}"#, "\n", r#"{"instruction":"Q2","response":"A2"}"#, "\n"));
        fs::rename(&p, p.with_extension("jsonl")).unwrap();
        let p = p.with_extension("jsonl");
        let preview = preview_json_dataset(&p, &JsonFieldMapping::defaults(), "fixture", "CC0").unwrap();
        assert_eq!(preview.format, "JSONL (streamed)");
        assert_eq!(preview.records.len(), 2);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn rejects_oversized_streamed_jsonl_record() {
        let p = std::env::temp_dir().join(format!("dragon-jsonl-limit-{}.jsonl", std::process::id()));
        fs::write(&p, format!(r#"{{"instruction":"{}","response":"A"}}"#, "x".repeat(MAX_JSONL_RECORD_BYTES))).unwrap();
        assert!(preview_jsonl_streaming(&p, &JsonFieldMapping::defaults(), "fixture", "CC0").is_err());
        let _ = fs::remove_file(p);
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
