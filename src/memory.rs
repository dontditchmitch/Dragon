use anyhow::Result;
use rusqlite::{params, Connection};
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
             );"
        )?;
        Ok(())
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
