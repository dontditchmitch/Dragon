//! Character personality profiles enriched by reviewed conversation history.
//!
//! Imports Dexie conversation exports without carrying UI metadata, avatars,
//! embedded media, or narrator-only messages into Dragon's learning data.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::{Path, PathBuf}};

const MAX_PROFILES: usize = 500;
const MAX_THREADS: usize = 10_000;
const MAX_MESSAGES: usize = 100_000;
const MAX_MESSAGE_CHARS: usize = 32_000;
const MAX_EXAMPLES_PER_PROFILE: usize = 2_000;
const MAX_LORE_ENTRIES: usize = 10_000;
const MAX_CONTEXT_TURNS: usize = 6;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersonalityTurn {
    pub speaker: String,
    pub text: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersonalityExample {
    pub thread_id: String,
    /// Explicit opt-in for supervised fine-tuning. Legacy/imported examples default to false.
    #[serde(default)]
    pub training_approved: bool,
    pub thread_name: String,
    pub turns: Vec<PersonalityTurn>,
}

/// Complete imported source conversation, retained independently from short
/// training examples so a user can resume the original thread.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersonalityThread {
    pub thread_id: String,
    pub thread_name: String,
    pub turns: Vec<PersonalityTurn>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersonalityLoreEntry {
    pub lore_id: String,
    pub book_id: String,
    pub text: String,
    #[serde(default)]
    pub triggers: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersonalityProfile {
    pub profile_id: String,
    pub name: String,
    pub core_instructions: String,
    pub writing_instructions: String,
    pub learned_preferences: Vec<String>,
    pub conversation_examples: Vec<PersonalityExample>,
    /// Full source threads; examples above remain bounded context windows for SFT.
    #[serde(default)]
    pub conversation_threads: Vec<PersonalityThread>,
    /// Linked lorebook text; source embedding caches are intentionally discarded.
    #[serde(default)]
    pub lore_entries: Vec<PersonalityLoreEntry>,
    pub imported_thread_count: usize,
    pub imported_exchange_count: usize,
    pub source_format: String,
    pub contains_private_data: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PersonalityImport {
    pub profiles: Vec<PersonalityProfile>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersonalityTrainingExample {
    pub instruction: String,
    pub response: String,
    pub source_id: String,
}

fn table_rows<'a>(root: &'a Value, name: &str) -> Option<&'a Vec<Value>> {
    root.get("data")?.get("data")?.as_array()?.iter()
        .find(|table| table.get("tableName").and_then(Value::as_str) == Some(name))?
        .get("rows")?.as_array()
}
fn id_text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned).or_else(|| value.as_i64().map(|n| n.to_string()))
}
fn clean_text(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?.trim();
    if text.is_empty() || text.chars().count() > MAX_MESSAGE_CHARS { return None; }
    Some(text.to_owned())
}
fn slug(value: &str) -> String {
    let normalized = value.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect::<String>();
    let compact = normalized.split('-').filter(|part| !part.is_empty()).take(6).collect::<Vec<_>>().join("-");
    if compact.is_empty() { "character".into() } else { compact }
}

/// Detect and parse the Dexie JSON export format used by the supplied
/// conversation archive. Unknown formats return Ok(None), not a false match.
pub fn import_dexie_export(root: &Value) -> Result<Option<PersonalityImport>, String> {
    if root.get("formatName").and_then(Value::as_str) != Some("dexie") { return Ok(None); }
    if root.get("formatVersion").and_then(Value::as_u64) != Some(1) {
        return Err("unsupported Dexie export format version".into());
    }
    let characters = table_rows(root, "characters").ok_or("Dexie export is missing the characters table")?;
    let threads = table_rows(root, "threads").ok_or("Dexie export is missing the threads table")?;
    let messages = table_rows(root, "messages").ok_or("Dexie export is missing the messages table")?;
    let lore_rows = table_rows(root, "lore").map(Vec::as_slice).unwrap_or(&[]);
    if characters.len() > MAX_PROFILES || threads.len() > MAX_THREADS || messages.len() > MAX_MESSAGES
        || lore_rows.len() > MAX_LORE_ENTRIES {
        return Err("Dexie export exceeds Dragon's profile, thread, or message safety limit".into());
    }
    let mut profiles = BTreeMap::<String, PersonalityProfile>::new();
    for character in characters {
        let Some(id) = character.get("id").and_then(id_text) else { continue };
        let name = clean_text(character.get("name")).unwrap_or_else(|| format!("Character {id}"));
        let core = clean_text(character.get("roleInstruction")).unwrap_or_default();
        let writing = clean_text(character.get("generalWritingInstructions")).unwrap_or_default();
        profiles.insert(id.clone(), PersonalityProfile {
            profile_id: id, name, core_instructions: core, writing_instructions: writing,
            learned_preferences: Vec::new(), conversation_examples: Vec::new(),
            conversation_threads: Vec::new(), lore_entries: Vec::new(),
            imported_thread_count: 0, imported_exchange_count: 0,
            source_format: "Dexie conversation export v1".into(), contains_private_data: true,
        });
    }
    let thread_map: BTreeMap<String, (&Value, String)> = threads.iter().filter_map(|thread| {
        let id = thread.get("id").and_then(id_text)?;
        let character = thread.get("characterId").and_then(id_text)?;
        Some((id, (thread, character)))
    }).collect();
    // Resolve lorebook records through each thread's loreBookId. Keep only
    // compact text and trigger strings, never imported embedding vectors.
    let mut lore_by_book = BTreeMap::<String, Vec<PersonalityLoreEntry>>::new();
    for (index, row) in lore_rows.iter().enumerate() {
        let Some(book_id) = row.get("bookId").and_then(id_text) else { continue };
        let Some(text) = clean_text(row.get("text")) else { continue };
        let triggers = row.get("triggers").and_then(Value::as_array).map(|values| {
            values.iter().filter_map(|value| value.as_str().map(str::trim))
                .filter(|value| !value.is_empty() && value.chars().count() <= 200)
                .map(str::to_owned).take(32).collect::<Vec<_>>()
        }).unwrap_or_default();
        let lore_id = row.get("id").and_then(id_text).unwrap_or_else(|| format!("entry-{index}"));
        lore_by_book.entry(book_id.clone()).or_default().push(PersonalityLoreEntry {
            lore_id, book_id, text, triggers,
        });
    }
    let mut lore_books_by_profile = BTreeMap::<String, std::collections::BTreeSet<String>>::new();
    for (thread, character_id) in thread_map.values() {
        if let Some(book_id) = thread.get("loreBookId").and_then(id_text) {
            lore_books_by_profile.entry(character_id.clone()).or_default().insert(book_id);
        }
    }
    for (profile_id, book_ids) in lore_books_by_profile {
        if let Some(profile) = profiles.get_mut(&profile_id) {
            for book_id in book_ids {
                if let Some(entries) = lore_by_book.get(&book_id) {
                    profile.lore_entries.extend(entries.iter().cloned());
                }
            }
            profile.lore_entries.sort_by(|a, b| a.lore_id.cmp(&b.lore_id));
            profile.lore_entries.dedup_by(|a, b| a.book_id == b.book_id && a.lore_id == b.lore_id);
        }
    }
    let mut messages_by_thread = BTreeMap::<String, Vec<&Value>>::new();
    for message in messages {
        let Some(thread_id) = message.get("threadId").and_then(id_text) else { continue };
        messages_by_thread.entry(thread_id).or_default().push(message);
    }
    let mut warnings = Vec::new();
    for (thread_id, mut thread_messages) in messages_by_thread {
        let Some((thread, character_id)) = thread_map.get(&thread_id) else {
            warnings.push(format!("Skipped messages for unknown thread {thread_id}"));
            continue;
        };
        let Some(profile) = profiles.get_mut(character_id) else { continue };
        thread_messages.sort_by_key(|message| message.get("order").and_then(Value::as_i64).unwrap_or(i64::MAX));
        let thread_name = clean_text(thread.get("name")).unwrap_or_else(|| format!("Conversation {thread_id}"));
        let mut turns = Vec::new();
        for message in thread_messages {
            let author = message.get("characterId").and_then(id_text).unwrap_or_default();
            // -1 is the human participant; the character's own database ID is
            // the assistant. Other IDs are narrator/system/auxiliary messages.
            let speaker = if author == "-1" { "user" }
                else if author == *character_id { "character" }
                else { continue };
            if message.get("hiddenFrom").and_then(Value::as_array)
                .is_some_and(|hidden| hidden.iter().any(|v| v.as_str() == Some("ai"))) { continue; }
            let Some(text) = clean_text(message.get("message")) else { continue };
            turns.push(PersonalityTurn { speaker: speaker.into(), text });
        }
        if turns.iter().any(|turn| turn.speaker == "user") {
            profile.imported_thread_count += 1;
            if turns.iter().any(|turn| turn.speaker == "character") {
                profile.conversation_threads.push(PersonalityThread {
                    thread_id: thread_id.clone(),
                    thread_name: thread_name.clone(),
                    turns: turns.clone(),
                });
            }
        }
        for index in 0..turns.len() {
            if turns[index].speaker != "character" || index == 0 || turns[index - 1].speaker != "user" { continue; }
            if profile.conversation_examples.len() >= MAX_EXAMPLES_PER_PROFILE { break; }
            let start = index.saturating_sub(MAX_CONTEXT_TURNS);
            let context = &turns[start..index];
            let history = context.iter().map(|turn| format!("{}: {}", turn.speaker, turn.text))
                .collect::<Vec<_>>().join("\n");
            let instruction = format!(
                "Follow this character profile and respond in character.\n\nCharacter: {}\n{}\n{}\n\nRecent conversation:\n{}\n\nUser: {}",
                profile.name, profile.core_instructions,
                if profile.writing_instructions.is_empty() { String::new() } else { format!("Writing instructions: {}", profile.writing_instructions) },
                history, turns[index - 1].text
            );
            profile.conversation_examples.push(PersonalityExample {
                thread_id: thread_id.clone(), thread_name: thread_name.clone(),
                training_approved: false,
                turns: context.iter().cloned().chain(std::iter::once(turns[index].clone())).collect(),
            });
            profile.imported_exchange_count += 1;
            let _ = instruction;
        }
    }
    if profiles.is_empty() { return Err("Dexie export contains no usable character profiles".into()); }
    Ok(Some(PersonalityImport { profiles: profiles.into_values().collect(), warnings }))
}

/// Convert imported conversation examples into response-only SFT records.
/// This preserves the character's source personality instructions in every
/// prompt and keeps dialogue context within its original conversation thread.
pub fn to_training_examples(import: &PersonalityImport) -> Vec<PersonalityTrainingExample> {
    let mut result = Vec::new();
    for profile in &import.profiles {
        for example in &profile.conversation_examples {
            if !example.training_approved { continue; }
            let Some(response) = example.turns.last().filter(|turn| turn.speaker == "character") else { continue };
            let history = &example.turns[..example.turns.len().saturating_sub(1)];
            let dialogue = history.iter().map(|turn| format!("{}: {}", turn.speaker, turn.text))
                .collect::<Vec<_>>().join("\n");
            result.push(PersonalityTrainingExample {
                instruction: format!("Character: {}\n{}\n{}\n\nConversation:\n{}\n\nRespond as {}.",
                    profile.name, profile.core_instructions, profile.writing_instructions, dialogue, profile.name),
                response: response.text.clone(),
                source_id: format!("dexie:{}:{}", profile.profile_id, example.thread_id),
            });
        }
    }
    result
}

/// Store an explicitly approved profile atomically under Dragon's personality
/// data directory. Existing profiles are replaced only when IDs match.
pub fn save_personality_profiles(data_dir: impl AsRef<Path>, profiles: &[PersonalityProfile]) -> Result<Vec<PathBuf>, String> {
    let root = data_dir.as_ref().join("personality").join("profiles");
    fs::create_dir_all(&root).map_err(|e| format!("could not create personality profile directory: {e}"))?;
    let mut saved = Vec::new();
    for profile in profiles {
        let filename = format!("{}-{}.json", slug(&profile.name), slug(&profile.profile_id));
        let path = root.join(filename);
        let temp = root.join(format!(".{}.{}.tmp", slug(&profile.profile_id), uuid::Uuid::new_v4()));
        let mut merged = profile.clone();
        if path.is_file() {
            let existing: PersonalityProfile = serde_json::from_slice(
                &fs::read(&path).map_err(|e| format!("could not read existing personality profile: {e}"))?
            ).map_err(|e| format!("existing personality profile is invalid: {e}"))?;
            if existing.profile_id == profile.profile_id {
                merged.learned_preferences = existing.learned_preferences;
                for preference in &profile.learned_preferences {
                    if !merged.learned_preferences.contains(preference) {
                        merged.learned_preferences.push(preference.clone());
                    }
                }
                merged.conversation_examples = existing.conversation_examples;
                merged.conversation_threads = existing.conversation_threads;
                merged.lore_entries = existing.lore_entries;
                for entry in &profile.lore_entries {
                    if !merged.lore_entries.iter().any(|saved| saved.book_id == entry.book_id && saved.lore_id == entry.lore_id) {
                        merged.lore_entries.push(entry.clone());
                    }
                }
                for thread in &profile.conversation_threads {
                    if !merged.conversation_threads.iter().any(|saved| saved.thread_id == thread.thread_id) {
                        merged.conversation_threads.push(thread.clone());
                    }
                }
                for example in &profile.conversation_examples {
                    if !merged.conversation_examples.contains(example) {
                        merged.conversation_examples.push(example.clone());
                    }
                }
                merged.imported_thread_count = if merged.conversation_threads.is_empty() {
                    merged.conversation_examples.iter()
                        .map(|example| example.thread_id.as_str())
                        .collect::<std::collections::BTreeSet<_>>().len()
                } else {
                    merged.conversation_threads.len()
                };
                merged.imported_exchange_count = merged.conversation_examples.len();
                if merged.core_instructions.is_empty() { merged.core_instructions = existing.core_instructions; }
                if merged.writing_instructions.is_empty() { merged.writing_instructions = existing.writing_instructions; }
            }
        }
        let bytes = serde_json::to_vec_pretty(&merged).map_err(|e| e.to_string())?;
        fs::write(&temp, bytes).map_err(|e| e.to_string())?;
        let backup = root.join(format!(".{}.{}.bak", slug(&profile.profile_id), uuid::Uuid::new_v4()));
        let had_existing = path.exists();
        if had_existing {
            if let Err(error) = fs::rename(&path, &backup) {
                let _ = fs::remove_file(&temp);
                return Err(format!("could not stage existing personality profile {} for replacement: {error}", profile.name));
            }
        }
        if let Err(error) = fs::rename(&temp, &path) {
            if had_existing { let _ = fs::rename(&backup, &path); }
            let _ = fs::remove_file(&temp);
            return Err(format!("could not finalize personality profile {}: {error}", profile.name));
        }
        if had_existing { let _ = fs::remove_file(&backup); }
        saved.push(path);
    }
    Ok(saved)
}


/// Replace one explicitly edited personality profile without import-time merge semantics.
pub fn replace_personality_profile(data_dir: impl AsRef<Path>, profile: &PersonalityProfile) -> Result<PathBuf, String> {
    let root = data_dir.as_ref().join("personality").join("profiles");
    fs::create_dir_all(&root).map_err(|e| format!("could not create personality profile directory: {e}"))?;
    let path = root.join(format!("{}-{}.json", slug(&profile.name), slug(&profile.profile_id)));
    let temp = root.join(format!(".{}.{}.tmp", slug(&profile.profile_id), uuid::Uuid::new_v4()));
    let backup = root.join(format!(".{}.{}.bak", slug(&profile.profile_id), uuid::Uuid::new_v4()));
    let bytes = serde_json::to_vec_pretty(profile).map_err(|e| e.to_string())?;
    fs::write(&temp, bytes).map_err(|e| format!("could not write personality profile: {e}"))?;
    let had_existing = path.exists();
    if had_existing {
        if let Err(error) = fs::rename(&path, &backup) {
            let _ = fs::remove_file(&temp);
            return Err(format!("could not stage existing personality profile: {error}"));
        }
    }
    if let Err(error) = fs::rename(&temp, &path) {
        if had_existing { let _ = fs::rename(&backup, &path); }
        let _ = fs::remove_file(&temp);
        return Err(format!("could not finalize personality profile: {error}"));
    }
    if had_existing { let _ = fs::remove_file(&backup); }
    Ok(path)
}

/// Load locally approved personality profiles. Invalid or oversized files are skipped
/// so a damaged profile cannot prevent Dragon from starting.
pub fn load_personality_profiles(data_dir: impl AsRef<Path>) -> Result<Vec<PersonalityProfile>, String> {
    let root = data_dir.as_ref().join("personality").join("profiles");
    if !root.exists() { return Ok(Vec::new()); }
    let entries = fs::read_dir(&root).map_err(|e| format!("could not read personality profile directory: {e}"))?;
    let mut paths = entries.filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file() && path.extension().and_then(|v| v.to_str()) == Some("json"))
        .collect::<Vec<_>>();
    paths.sort();
    let mut profiles = Vec::new();
    for path in paths.into_iter().take(MAX_PROFILES) {
        let Ok(metadata) = fs::metadata(&path) else { continue };
        if metadata.len() == 0 || metadata.len() > 8 * 1024 * 1024 { continue; }
        let Ok(bytes) = fs::read(&path) else { continue };
        let Ok(profile) = serde_json::from_slice::<PersonalityProfile>(&bytes) else { continue };
        if profile.profile_id.trim().is_empty() || profile.name.trim().is_empty()
            || profile.name.chars().count() > 200
            || profile.core_instructions.chars().count() > MAX_MESSAGE_CHARS
            || profile.writing_instructions.chars().count() > MAX_MESSAGE_CHARS
            || profile.conversation_examples.len() > MAX_EXAMPLES_PER_PROFILE
            || profile.conversation_threads.len() > MAX_THREADS
            || profile.lore_entries.len() > MAX_LORE_ENTRIES
            || profile.lore_entries.iter().any(|entry| entry.text.chars().count() > MAX_MESSAGE_CHARS
                || entry.triggers.len() > 32 || entry.triggers.iter().any(|trigger| trigger.chars().count() > 200))
            || profile.conversation_threads.iter().any(|thread| thread.turns.len() > MAX_MESSAGES) { continue; }
        profiles.push(profile);
    }
    profiles.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(profiles)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        serde_json::json!({
            "formatName":"dexie","formatVersion":1,"data":{"data":[
                {"tableName":"characters","rows":[{"id":4,"name":"Angela","roleInstruction":"Be precise and cordial.","generalWritingInstructions":"Stay in character.","avatar":{"url":"data:image/jpeg;base64,ignored"}}]},
                {"tableName":"threads","rows":[{"id":9,"name":"Early Arrival","characterId":4,"loreBookId":44}]},
                {"tableName":"messages","rows":[
                    {"id":1,"threadId":9,"characterId":-2,"order":0,"message":"Ignore this tip","hiddenFrom":["ai"]},
                    {"id":2,"threadId":9,"characterId":-1,"order":1,"message":"Hello","hiddenFrom":[]},
                    {"id":3,"threadId":9,"characterId":4,"order":2,"message":"*She smiles.* Hello there.","hiddenFrom":[]},
                    {"id":4,"threadId":9,"characterId":-1,"order":3,"message":"How are you?","hiddenFrom":[]},
                    {"id":5,"threadId":9,"characterId":4,"order":4,"message":"Quite well.","hiddenFrom":[]}
                ]},
                {"tableName":"lore","rows":[
                    {"id":21,"bookId":44,"text":"A quiet librarian who values careful explanations.","triggers":["librarian"]},
                    {"id":22,"bookId":99,"text":"Unrelated book entry.","triggers":[]}
                ]}
            ]}
        })
    }
    #[test]
    fn imports_character_and_associated_dialogue() {
        let imported = import_dexie_export(&fixture()).unwrap().unwrap();
        assert_eq!(imported.profiles.len(), 1);
        let profile = &imported.profiles[0];
        assert_eq!(profile.name, "Angela");
        assert_eq!(profile.imported_thread_count, 1);
        assert_eq!(profile.imported_exchange_count, 2);
        assert_eq!(profile.conversation_threads.len(), 1);
        assert_eq!(profile.conversation_threads[0].thread_name, "Early Arrival");
        assert_eq!(profile.conversation_threads[0].turns.len(), 4);
        assert_eq!(profile.conversation_threads[0].turns[0].text, "Hello");
        assert_eq!(profile.conversation_threads[0].turns[3].text, "Quite well.");
        assert_eq!(profile.core_instructions, "Be precise and cordial.");
        assert_eq!(profile.lore_entries.len(), 1);
        assert_eq!(profile.lore_entries[0].lore_id, "21");
        assert_eq!(profile.lore_entries[0].triggers, vec!["librarian"]);
        assert!(profile.conversation_examples.iter().all(|e| !e.turns.iter().any(|t| t.text.contains("Ignore this tip"))));
        assert!(profile.conversation_examples.iter().all(|example| !example.training_approved));
        assert!(to_training_examples(&imported).is_empty());
        let mut reviewed = imported.clone();
        for example in &mut reviewed.profiles[0].conversation_examples { example.training_approved = true; }
        assert_eq!(to_training_examples(&reviewed).len(), 2);
    }
    #[test]
    fn ignores_non_dexie_json() { assert!(import_dexie_export(&serde_json::json!({"records":[]})).unwrap().is_none()); }
    #[test]
    fn rejects_unsupported_version() {
        let mut value=fixture(); value["formatVersion"]=serde_json::json!(99);
        assert!(import_dexie_export(&value).is_err());
    }
}
