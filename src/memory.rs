use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use uuid::Uuid;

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
             CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);"
        )?;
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

    /// Append a message. Messages are insert-only and keyed by a random UUID, and
    /// each records the installation that wrote it, so histories from several
    /// installations can later be merged as a simple union.
    pub fn add_message(&self, conversation: Uuid, origin_instance: Uuid, role: &str, content: &str) -> Result<Uuid> {
        let id = Uuid::new_v4();
        let now = chrono::Utc::now().to_rfc3339();
        let transaction = self.connection.unchecked_transaction()?;
        transaction.execute(
            "INSERT INTO messages(id,conversation_id,origin_instance,role,content,created_at) VALUES(?1,?2,?3,?4,?5,?6)",
            params![id.to_string(), conversation.to_string(), origin_instance.to_string(), role, content, now],
        )?;
        transaction.execute(
            "UPDATE conversations SET updated_at=?1 WHERE id=?2",
            params![now, conversation.to_string()],
        )?;
        transaction.commit()?;
        Ok(id)
    }

    /// The most recent `limit` messages of a conversation, oldest first, as
    /// (role, content) pairs.
    pub fn load_messages(&self, conversation: Uuid, limit: usize) -> Result<Vec<(String, String)>> {
        let mut statement = self.connection.prepare(
            "SELECT role, content FROM (
                SELECT role, content, created_at, rowid AS seq FROM messages
                WHERE conversation_id = ?1
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?2
             ) ORDER BY created_at, seq",
        )?;
        let rows = statement.query_map(params![conversation.to_string(), limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages)
    }

    pub fn latest_conversation(&self) -> Result<Option<Uuid>> {
        let id: Option<String> = self
            .connection
            .query_row(
                "SELECT id FROM conversations ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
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

/// Open a fresh, initialized database in the OS temp directory for tests.
#[cfg(test)]
pub(crate) fn open_temp_database() -> Database {
    let path = std::env::temp_dir().join(format!("dragon-test-{}.db", Uuid::new_v4()));
    let database = Database::open(&path).unwrap();
    database.initialize().unwrap();
    database
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_messages_round_trip_in_order() {
        let database = open_temp_database();
        let origin = Uuid::new_v4();
        let conversation = database.create_conversation("test").unwrap();
        database.add_message(conversation, origin, "user", "first").unwrap();
        database.add_message(conversation, origin, "assistant", "second").unwrap();
        database.add_message(conversation, origin, "user", "third").unwrap();
        let all = database.load_messages(conversation, 10).unwrap();
        assert_eq!(
            all,
            vec![
                ("user".to_string(), "first".to_string()),
                ("assistant".to_string(), "second".to_string()),
                ("user".to_string(), "third".to_string()),
            ]
        );
        // A limit returns the most recent messages, still oldest first.
        let recent = database.load_messages(conversation, 2).unwrap();
        assert_eq!(recent[0].1, "second");
        assert_eq!(recent[1].1, "third");
    }

    #[test]
    fn latest_conversation_follows_activity() {
        let database = open_temp_database();
        assert!(database.latest_conversation().unwrap().is_none());
        let older = database.create_conversation("older").unwrap();
        let newer = database.create_conversation("newer").unwrap();
        assert_eq!(database.latest_conversation().unwrap(), Some(newer));
        database.add_message(older, Uuid::new_v4(), "user", "bump").unwrap();
        assert_eq!(database.latest_conversation().unwrap(), Some(older));
    }

    #[test]
    fn rejects_unknown_role_and_missing_conversation() {
        let database = open_temp_database();
        let conversation = database.create_conversation("test").unwrap();
        assert!(database.add_message(conversation, Uuid::new_v4(), "tool", "x").is_err());
        assert!(database.add_message(Uuid::new_v4(), Uuid::new_v4(), "user", "x").is_err());
    }
}
