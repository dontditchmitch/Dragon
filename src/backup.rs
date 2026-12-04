use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use rusqlite::Connection;
use serde::Serialize;
use std::{fs, path::{Path, PathBuf}};
use crate::{config::AppPaths, memory::Database};

#[derive(Serialize)]
struct Manifest {
    dragon_version: &'static str,
    created_at: String,
    files: Vec<String>,
    note: &'static str,
}

pub struct BackupManager { directory: PathBuf, retention: usize }

impl BackupManager {
    pub fn new(paths: &AppPaths) -> Self {
        Self { directory: paths.data.join("backups"), retention: 7 }
    }
    pub fn directory(&self) -> &Path { &self.directory }

    pub fn create(&self, paths: &AppPaths, database: &Database) -> Result<PathBuf> {
        fs::create_dir_all(&self.directory)?;
        database.checkpoint().context("checkpoint database before backup")?;
        let stamp = Utc::now().format("%Y%m%d-%H%M%S-%f").to_string();
        let destination = self.directory.join(format!("backup-{stamp}"));
        fs::create_dir_all(&destination)?;
        let result = (|| -> Result<()> {
            let db_target = destination.join("dragon.db");
            fs::copy(&paths.database, &db_target).context("copy database")?;
            let config_target = destination.join("config");
            fs::create_dir_all(&config_target)?;
            let mut copied = vec!["dragon.db".to_string()];
            for name in ["dragon.toml", "identity.toml"] {
                let source = paths.config.join(name);
                if source.is_file() {
                    fs::copy(&source, config_target.join(name)).with_context(|| format!("copy {}", name))?;
                    copied.push(format!("config/{name}"));
                }
            }
            let check = Connection::open(&db_target)?;
            let integrity: String = check.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
            anyhow::ensure!(integrity == "ok", "backup database integrity check failed: {integrity}");
            let manifest = Manifest { dragon_version: env!("CARGO_PKG_VERSION"),
                created_at: Utc::now().to_rfc3339(), files: copied,
                note: "Core data/config snapshot. Restore only while Dragon is stopped." };
            fs::write(destination.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
            Ok(())
        })();
        if let Err(error) = result {
            let _ = fs::remove_dir_all(&destination);
            return Err(error);
        }
        // The new backup is already complete and verified. A failure to delete an
        // old one must not make the caller report the whole backup as failed.
        if let Err(error) = self.prune() {
            tracing::warn!("could not prune old backups: {error:#}");
        }
        Ok(destination)
    }

    /// Create a client-side encrypted database snapshot at the selected destination.\n    pub fn create_encrypted(&self, paths: &AppPaths, database: &Database, destination: &Path, passphrase: &str) -> Result<PathBuf> {\n        crate::encrypted_backup::create_database_backup(paths, database, destination, passphrase)\n    }\n\n    pub fn latest_backup_age(&self) -> Option<Duration> {
        let newest = self.backup_directories().into_iter().next()?;
        let modified = fs::metadata(newest).ok()?.modified().ok()?;
        let time: DateTime<Utc> = modified.into();
        Some(Utc::now() - time)
    }

    fn backup_directories(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<_> = fs::read_dir(&self.directory).ok().into_iter().flatten()
            .filter_map(|entry| entry.ok()).map(|e| e.path())
            .filter(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str())
                .map(|n| n.starts_with("backup-")).unwrap_or(false)).collect();
        dirs.sort_by_key(|p| std::cmp::Reverse(fs::metadata(p).and_then(|m| m.modified()).ok()));
        dirs
    }
    fn prune(&self) -> Result<()> {
        for old in self.backup_directories().into_iter().skip(self.retention) { fs::remove_dir_all(old)?; }
        Ok(())
    }
    pub fn run_if_due(&self, paths: &AppPaths, database: &Database) -> Result<Option<PathBuf>> {
        let due = self.latest_backup_age().map(|age| age > Duration::hours(24)).unwrap_or(true);
        if due { Ok(Some(self.create(paths, database)?)) } else { Ok(None) }
    }
}
