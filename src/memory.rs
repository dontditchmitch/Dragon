use anyhow::Result;
use rusqlite::{params, Connection};
use std::path::Path;
use uuid::Uuid;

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

#[cfg(test)]
mod consensus_store_tests {
    use super::*;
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
