use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use uuid::Uuid;

/// A submanager proposal to shift the model. It is only a request: it never
/// changes model files by itself.
#[derive(Clone, Debug, PartialEq)]
pub struct ProposalRow {
    pub id: String,
    pub state: String,
    pub share: f32,
    pub sample_count: usize,
    pub rationale: String,
    pub status: String,
}

/// One stored personality trait or quirk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersonalityRow {
    pub id: String,
    pub kind: String,
    pub text: String,
    pub source: String,
    pub source_ref: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsensusHardState { pub term: u64, pub voted_for: Option<Uuid>, pub commit_index: u64 }

pub struct Database { connection: Connection }

impl Database {
    pub fn open(path: &Path) -> Result<Self> {
        let connection = Connection::open(path)?;
        connection.pragma_update(None, "journal_mode", "WAL")?;
        connection.pragma_update(None, "foreign_keys", "ON")?;
        Ok(Self { connection })
    }

    pub fn initialize(&self) -> Result<()> {
        self.connection.execute_batch(
            "CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS consensus_hard_state (
                dragon_id TEXT PRIMARY KEY,
                term INTEGER NOT NULL CHECK(term >= 0),
                voted_for TEXT,
                commit_index INTEGER NOT NULL CHECK(commit_index >= 0)
             );
             CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                origin_instance TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('system','user','assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);
             CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL CHECK(scope IN ('local','shared')),
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1
             );
             CREATE INDEX IF NOT EXISTS idx_memories_scope_category ON memories(scope, category);
             CREATE TABLE IF NOT EXISTS weight_proposals (
                id TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                share REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                rationale TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','approved','rejected')),
                created_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS personality_traits (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK(kind IN ('trait','quirk')),
                text TEXT NOT NULL CHECK(length(text) BETWEEN 1 AND 200),
                source TEXT NOT NULL CHECK(source IN ('submitted','memory','training')),
                source_ref TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)),
                created_at TEXT NOT NULL,
                UNIQUE(kind, text)
             );
             CREATE TABLE IF NOT EXISTS diagnostics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                occurred_at TEXT NOT NULL,
                severity TEXT NOT NULL,
                component TEXT NOT NULL,
                message TEXT NOT NULL,
                details TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_diagnostics_time ON diagnostics(occurred_at);
             CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                state TEXT NOT NULL,
                checkpoint TEXT,
                updated_at TEXT NOT NULL
             );"
        )?;
        Ok(())
    }


    /// Load durable consensus term, vote, and commit index for this Dragon identity.
    pub fn load_consensus_state(&self, dragon_id: Uuid) -> Result<ConsensusHardState> {
        match self.connection.query_row(
            "SELECT term, voted_for, commit_index FROM consensus_hard_state WHERE dragon_id=?1",
            [dragon_id.to_string()],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, i64>(2)?)),
        ) {
            Ok((term, voted_for, commit_index)) => Ok(ConsensusHardState {
                term: u64::try_from(term)?,
                voted_for: voted_for.map(|value| Uuid::parse_str(&value)).transpose()?,
                commit_index: u64::try_from(commit_index)?,
            }),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(ConsensusHardState { term: 0, voted_for: None, commit_index: 0 }),
            Err(error) => Err(error.into()),
        }
    }

    /// Atomically persist consensus hard state with monotonicity and vote invariants.
    pub fn save_consensus_state(&self, dragon_id: Uuid, next: &ConsensusHardState) -> Result<()> {
        let term = i64::try_from(next.term)?;
        let commit_index = i64::try_from(next.commit_index)?;
        let tx = self.connection.unchecked_transaction()?;
        match tx.query_row(
            "SELECT term, voted_for, commit_index FROM consensus_hard_state WHERE dragon_id=?1",
            [dragon_id.to_string()],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, i64>(2)?)),
        ) {
            Ok((old_term, old_vote, old_commit)) => {
                anyhow::ensure!(term >= old_term, "consensus term cannot move backwards");
                anyhow::ensure!(commit_index >= old_commit, "commit index cannot move backwards");
                if term == old_term {
                    let new_vote = next.voted_for.map(|id| id.to_string());
                    anyhow::ensure!(old_vote.is_none() || old_vote == new_vote,
                        "a node cannot vote for two candidates in one term");
                }
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => {},
            Err(error) => return Err(error.into()),
        }
        tx.execute(
            "INSERT INTO consensus_hard_state(dragon_id,term,voted_for,commit_index) VALUES(?1,?2,?3,?4)
             ON CONFLICT(dragon_id) DO UPDATE SET term=excluded.term,voted_for=excluded.voted_for,commit_index=excluded.commit_index",
            params![dragon_id.to_string(), term, next.voted_for.map(|id| id.to_string()), commit_index],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn create_conversation(&self, title: &str) -> Result<Uuid> {
        let id = Uuid::new_v4();
        let now = chrono::Utc::now().to_rfc3339();
        self.connection.execute(
            "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?1,?2,?3,?3)",
            params![id.to_string(), title, now],
        )?;
        Ok(id)
    }

    pub fn add_message(&self, conversation: Uuid, origin_instance: Uuid, role: &str, content: &str) -> Result<Uuid> {
        let id = Uuid::new_v4();
        let now = chrono::Utc::now().to_rfc3339();
        let transaction = self.connection.unchecked_transaction()?;
        transaction.execute(
            "INSERT INTO messages(id,conversation_id,origin_instance,role,content,created_at) VALUES(?1,?2,?3,?4,?5,?6)",
            params![id.to_string(), conversation.to_string(), origin_instance.to_string(), role, content, now],
        )?;
        transaction.execute("UPDATE conversations SET updated_at=?1 WHERE id=?2",
            params![now, conversation.to_string()])?;
        transaction.commit()?;
        Ok(id)
    }

    pub fn delete_message(&self, id: Uuid) -> Result<()> {
        self.connection.execute("DELETE FROM messages WHERE id=?1", [id.to_string()])?;
        Ok(())
    }

    pub fn load_messages(&self, conversation: Uuid, limit: usize) -> Result<Vec<(String, String)>> {
        let mut statement = self.connection.prepare(
            "SELECT role, content FROM (
                SELECT role, content, created_at, rowid AS seq FROM messages
                WHERE conversation_id=?1 ORDER BY created_at DESC, rowid DESC LIMIT ?2
             ) ORDER BY created_at, seq"
        )?;
        let rows = statement.query_map(params![conversation.to_string(), limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut messages = Vec::new();
        for row in rows { messages.push(row?); }
        Ok(messages)
    }

    pub fn latest_conversation(&self) -> Result<Option<Uuid>> {
        let id: Option<String> = self.connection.query_row(
            "SELECT id FROM conversations ORDER BY updated_at DESC, rowid DESC LIMIT 1",
            [], |row| row.get(0)
        ).optional()?;
        id.map(|value| Uuid::parse_str(&value).map_err(anyhow::Error::from)).transpose()
    }

    #[allow(dead_code)]
    pub fn add_memory(&self, scope: &str, category: &str, content: &str) -> Result<Uuid> {
        let id = Uuid::new_v4();
        let now = chrono::Utc::now().to_rfc3339();
        self.connection.execute(
            "INSERT INTO memories(id,scope,category,content,created_at,updated_at) VALUES(?1,?2,?3,?4,?5,?5)",
            params![id.to_string(), scope, category, content, now],
        )?;
        Ok(id)
    }

    /// Insert a personality trait or quirk. Returns false if it already exists.
    pub fn add_personality_trait(&self, kind: &str, text: &str, source: &str, source_ref: &str) -> Result<bool> {
        let now = chrono::Utc::now().to_rfc3339();
        let changed = self.connection.execute(
            "INSERT OR IGNORE INTO personality_traits(id,kind,text,source,source_ref,enabled,created_at) VALUES(?1,?2,?3,?4,?5,1,?6)",
            params![Uuid::new_v4().to_string(), kind, text, source, source_ref, now],
        )?;
        Ok(changed > 0)
    }

    /// All traits: submitted first, then memory-, then training-derived.
    pub fn list_personality_traits(&self) -> Result<Vec<PersonalityRow>> {
        let mut statement = self.connection.prepare(
            "SELECT id,kind,text,source,source_ref,enabled FROM personality_traits
             ORDER BY CASE source WHEN 'submitted' THEN 0 WHEN 'memory' THEN 1 ELSE 2 END, created_at, rowid"
        )?;
        let rows = statement.query_map([], |row| Ok(PersonalityRow {
            id: row.get(0)?, kind: row.get(1)?, text: row.get(2)?,
            source: row.get(3)?, source_ref: row.get(4)?, enabled: row.get::<_, i64>(5)? != 0,
        }))?;
        let mut traits = Vec::new();
        for row in rows { traits.push(row?); }
        Ok(traits)
    }

    pub fn set_personality_trait_enabled(&self, id: &str, enabled: bool) -> Result<()> {
        self.connection.execute("UPDATE personality_traits SET enabled=?1 WHERE id=?2", params![enabled as i64, id])?;
        Ok(())
    }

    pub fn delete_personality_trait(&self, id: &str) -> Result<()> {
        self.connection.execute("DELETE FROM personality_traits WHERE id=?1", [id])?;
        Ok(())
    }

    /// Make the traits derived from `source` equal `wanted`. Existing rows keep
    /// their enabled flag, so a trait the user switched off stays off.
    pub fn sync_derived_personality(&self, source: &str, wanted: &[(String, String)]) -> Result<()> {
        let transaction = self.connection.unchecked_transaction()?;
        {
            let mut existing = transaction.prepare("SELECT id,kind,text FROM personality_traits WHERE source=?1")?;
            let rows = existing.query_map([source], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?)))?;
            let mut stale = Vec::new();
            for row in rows {
                let (id, kind, text) = row?;
                if !wanted.iter().any(|(k, t)| *k == kind && *t == text) { stale.push(id); }
            }
            drop(existing);
            for id in stale { transaction.execute("DELETE FROM personality_traits WHERE id=?1", [id])?; }
        }
        let now = chrono::Utc::now().to_rfc3339();
        for (kind, text) in wanted {
            transaction.execute(
                "INSERT OR IGNORE INTO personality_traits(id,kind,text,source,source_ref,enabled,created_at) VALUES(?1,?2,?3,?4,'',1,?5)",
                params![Uuid::new_v4().to_string(), kind, text, source, now],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    /// Record a proposal to shift the model. Returns false (and stores nothing)
    /// when the same state already has a pending proposal or one created within
    /// the cooldown, so a persistent mood cannot flood the queue.
    pub fn add_weight_proposal(&self, state: &str, share: f32, sample_count: usize, rationale: &str, cooldown_days: i64) -> Result<bool> {
        let cutoff = (chrono::Utc::now() - chrono::Duration::days(cooldown_days)).to_rfc3339();
        let recent: i64 = self.connection.query_row(
            "SELECT COUNT(*) FROM weight_proposals WHERE state=?1 AND (status='pending' OR created_at>?2)",
            params![state, cutoff], |row| row.get(0))?;
        if recent > 0 { return Ok(false); }
        self.connection.execute(
            "INSERT INTO weight_proposals(id,state,share,sample_count,rationale,status,created_at) VALUES(?1,?2,?3,?4,?5,'pending',?6)",
            params![Uuid::new_v4().to_string(), state, share as f64, sample_count as i64, rationale, chrono::Utc::now().to_rfc3339()],
        )?;
        Ok(true)
    }

    pub fn list_weight_proposals(&self) -> Result<Vec<ProposalRow>> {
        let mut statement = self.connection.prepare(
            "SELECT id,state,share,sample_count,rationale,status FROM weight_proposals ORDER BY created_at DESC, rowid DESC LIMIT 50")?;
        let rows = statement.query_map([], |row| Ok(ProposalRow {
            id: row.get(0)?, state: row.get(1)?, share: row.get::<_, f64>(2)? as f32,
            sample_count: row.get::<_, i64>(3)? as usize, rationale: row.get(4)?, status: row.get(5)?,
        }))?;
        let mut out = Vec::new();
        for row in rows { out.push(row?); }
        Ok(out)
    }

    /// Only a pending proposal can be decided; returns whether one was changed.
    pub fn decide_weight_proposal(&self, id: &str, approved: bool) -> Result<bool> {
        let status = if approved { "approved" } else { "rejected" };
        let changed = self.connection.execute(
            "UPDATE weight_proposals SET status=?1 WHERE id=?2 AND status='pending'", params![status, id])?;
        Ok(changed > 0)
    }

    /// The user's own most recent chat messages, newest first.
    pub fn recent_user_messages(&self, limit: usize) -> Result<Vec<String>> {
        let mut statement = self.connection.prepare(
            "SELECT content FROM messages WHERE role='user' ORDER BY created_at DESC, rowid DESC LIMIT ?1")?;
        let rows = statement.query_map([limit as i64], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows { out.push(row?); }
        Ok(out)
    }

    /// Text of the most recently updated stored memories.
    pub fn recent_memory_texts(&self, limit: usize) -> Result<Vec<String>> {
        let mut statement = self.connection.prepare(
            "SELECT content FROM memories ORDER BY updated_at DESC, rowid DESC LIMIT ?1")?;
        let rows = statement.query_map([limit as i64], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows { out.push(row?); }
        Ok(out)
    }

    pub fn record_diagnostic(&self, severity: &str, component: &str, message: &str, details: Option<&str>) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        self.connection.execute(
            "INSERT INTO diagnostics(occurred_at,severity,component,message,details) VALUES(?1,?2,?3,?4,?5)",
            params![now, severity, component, message, details],
        )?;
        Ok(())
    }

    pub fn diagnostic_count(&self) -> Result<u64> {
        Ok(self.connection.query_row("SELECT COUNT(*) FROM diagnostics", [], |r| r.get(0))?)
    }
    /// Produce a transactionally consistent SQLite snapshot, including committed WAL data.
    /// VACUUM INTO reads from one SQLite snapshot and creates a standalone database file.
    pub fn snapshot_to(&self, destination: &Path) -> Result<()> {
        anyhow::ensure!(!destination.exists(), "snapshot destination already exists");
        let destination = destination.to_string_lossy().into_owned();
        self.connection.execute("VACUUM INTO ?1", [&destination])?;
        Ok(())
    }

    pub fn checkpoint(&self) -> Result<()> {
        let (busy, _log_frames, _checkpointed): (i64, i64, i64) =
            self.connection.query_row("PRAGMA wal_checkpoint(FULL)", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        anyhow::ensure!(busy == 0, "SQLite WAL checkpoint is busy; refusing an inconsistent backup");
        Ok(())
    }
    pub fn memory_count(&self) -> Result<u64> {
        Ok(self.connection.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))?)
    }
}

#[cfg(test)]
mod consensus_store_tests {
    use super::*;
    #[test]
    fn snapshot_to_includes_database_schema_and_committed_rows() {
        let root = std::env::temp_dir().join(format!("dragon-snapshot-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let live_path = root.join("live.db");
        let snapshot_path = root.join("snapshot.db");
        let db = Database::open(&live_path).unwrap();
        db.initialize().unwrap();
        let conversation = db.create_conversation("snapshot test").unwrap();
        db.add_message(conversation, Uuid::new_v4(), "user", "committed before snapshot").unwrap();
        db.snapshot_to(&snapshot_path).unwrap();
        let snapshot = Connection::open(&snapshot_path).unwrap();
        let count: i64 = snapshot.query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0)).unwrap();
        assert_eq!(count, 1);
        let integrity: String = snapshot.query_row("PRAGMA integrity_check", [], |row| row.get(0)).unwrap();
        assert_eq!(integrity, "ok");
        drop(snapshot);
        drop(db);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn consensus_hard_state_survives_reload_and_rejects_regression_or_double_vote() {
        let db = Database { connection: Connection::open_in_memory().unwrap() };
        db.initialize().unwrap();
        let dragon = Uuid::new_v4();
        let candidate = Uuid::new_v4();
        assert_eq!(db.load_consensus_state(dragon).unwrap(),
            ConsensusHardState { term: 0, voted_for: None, commit_index: 0 });
        let state = ConsensusHardState { term: 4, voted_for: Some(candidate), commit_index: 12 };
        db.save_consensus_state(dragon, &state).unwrap();
        assert_eq!(db.load_consensus_state(dragon).unwrap(), state);
        let other = ConsensusHardState { term: 4, voted_for: Some(Uuid::new_v4()), commit_index: 12 };
        assert!(db.save_consensus_state(dragon, &other).is_err());
        let lower = ConsensusHardState { term: 3, voted_for: None, commit_index: 12 };
        assert!(db.save_consensus_state(dragon, &lower).is_err());
        let lower_commit = ConsensusHardState { term: 5, voted_for: None, commit_index: 11 };
        assert!(db.save_consensus_state(dragon, &lower_commit).is_err());
        let next_term = ConsensusHardState { term: 5, voted_for: None, commit_index: 12 };
        db.save_consensus_state(dragon, &next_term).unwrap();
        assert_eq!(db.load_consensus_state(dragon).unwrap(), next_term);
    }
}

/// Create an isolated in-memory database for unit tests.
#[cfg(test)]
pub fn open_temp_database() -> Database {
    let database = Database {
        connection: Connection::open_in_memory().expect("open in-memory test database"),
    };
    database.initialize().expect("initialize in-memory test database");
    database
}

#[cfg(test)]
mod conversation_store_tests {
    use super::*;
    use std::{thread, time::Duration};

    #[test]
    fn messages_round_trip_oldest_first_and_limit_keeps_the_newest() {
        let database = open_temp_database();
        let origin = Uuid::new_v4();
        let conversation = database.create_conversation("test").unwrap();
        database.add_message(conversation, origin, "user", "first").unwrap();
        database.add_message(conversation, origin, "assistant", "second").unwrap();
        database.add_message(conversation, origin, "user", "third").unwrap();
        let all = database.load_messages(conversation, 10).unwrap();
        let contents: Vec<&str> = all.iter().map(|(_, content)| content.as_str()).collect();
        assert_eq!(contents, ["first", "second", "third"]);
        assert_eq!(all[1].0, "assistant");
        let recent = database.load_messages(conversation, 2).unwrap();
        let contents: Vec<&str> = recent.iter().map(|(_, content)| content.as_str()).collect();
        assert_eq!(contents, ["second", "third"]);
    }

    #[test]
    fn latest_conversation_follows_activity() {
        let database = open_temp_database();
        assert!(database.latest_conversation().unwrap().is_none());
        let older = database.create_conversation("older").unwrap();
        thread::sleep(Duration::from_millis(5));
        let newer = database.create_conversation("newer").unwrap();
        assert_eq!(database.latest_conversation().unwrap(), Some(newer));
        thread::sleep(Duration::from_millis(5));
        database.add_message(older, Uuid::new_v4(), "user", "bump").unwrap();
        assert_eq!(database.latest_conversation().unwrap(), Some(older));
    }

    #[test]
    fn rejects_unknown_roles_and_missing_conversations() {
        let database = open_temp_database();
        let conversation = database.create_conversation("test").unwrap();
        assert!(database.add_message(conversation, Uuid::new_v4(), "tool", "x").is_err());
        assert!(database.add_message(Uuid::new_v4(), Uuid::new_v4(), "user", "x").is_err());
        assert!(database.load_messages(conversation, 10).unwrap().is_empty());
    }

    #[test]
    fn delete_message_removes_only_that_message() {
        let database = open_temp_database();
        let origin = Uuid::new_v4();
        let conversation = database.create_conversation("test").unwrap();
        database.add_message(conversation, origin, "user", "keep").unwrap();
        let dropped = database.add_message(conversation, origin, "user", "drop").unwrap();
        database.delete_message(dropped).unwrap();
        let remaining = database.load_messages(conversation, 10).unwrap();
        assert_eq!(remaining, vec![("user".to_string(), "keep".to_string())]);
    }
}
