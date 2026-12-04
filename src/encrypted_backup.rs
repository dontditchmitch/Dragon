//! Client-side encrypted backup container primitives.
//!
//! Versioned client-side encryption and database backup/restore primitives.
//! Passphrases are caller-supplied and never persisted. Restore must be run with
//! Dragon stopped so its SQLite connection is closed.

use anyhow::{bail, ensure, Context, Result};
use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::{
    aead::{Aead, KeyInit, Payload},
    XChaCha20Poly1305, XNonce,
};

const MAGIC: &[u8; 8] = b"DRGNBAK\0";
const FORMAT_VERSION: u8 = 1;
const SALT_LEN: usize = 16;
const NONCE_LEN: usize = 24;
const HEADER_LEN: usize = 8 + 1 + SALT_LEN + NONCE_LEN;
const TAG_LEN: usize = 16;
/// Hard cap to avoid unbounded memory use when opening an untrusted backup.
pub const MAX_BACKUP_BYTES: usize = 512 * 1024 * 1024;
const MIN_PASSPHRASE_BYTES: usize = 12;

/// Encrypts an already assembled backup payload using Argon2id and XChaCha20-Poly1305.
/// The returned bytes are safe to upload/store; no plaintext or key is persisted.
pub fn encrypt_payload(passphrase: &str, plaintext: &[u8]) -> Result<Vec<u8>> {
    validate_passphrase(passphrase)?;
    ensure!(plaintext.len() <= MAX_BACKUP_BYTES, "backup payload exceeds size limit");

    let mut salt = [0u8; SALT_LEN];
    let mut nonce = [0u8; NONCE_LEN];
    getrandom::getrandom(&mut salt).map_err(|error| anyhow::anyhow!("generate backup salt: {error:?}"))?;
    getrandom::getrandom(&mut nonce).map_err(|error| anyhow::anyhow!("generate backup nonce: {error:?}"))?;

    let params = Params::new(64 * 1024, 3, 1, Some(32)).map_err(|error| anyhow::anyhow!("configure Argon2id: {error:?}"))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut key = Zeroizing::new([0u8; 32]);
    argon2.hash_password_into(passphrase.as_bytes(), &salt, &mut key[..])
        .map_err(|error| anyhow::anyhow!("derive backup encryption key: {error:?}"))?;

    let cipher = XChaCha20Poly1305::new((&*key).into());
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(MAGIC);
    header.push(FORMAT_VERSION);
    header.extend_from_slice(&salt);
    header.extend_from_slice(&nonce);

    let ciphertext = cipher.encrypt(
        XNonce::from_slice(&nonce),
        Payload { msg: plaintext, aad: &header },
    ).map_err(|_| anyhow::anyhow!("backup encryption failed"))?;

    header.extend_from_slice(&ciphertext);
    Ok(header)
}

/// Decrypts and authenticates a backup container. Wrong passwords and modified
/// headers/ciphertext all produce the same authentication failure.
pub fn decrypt_payload(passphrase: &str, container: &[u8]) -> Result<Vec<u8>> {
    validate_passphrase(passphrase)?;
    ensure!(container.len() >= HEADER_LEN + TAG_LEN, "backup file is truncated");
    ensure!(container.len() <= MAX_BACKUP_BYTES + HEADER_LEN + TAG_LEN,
        "backup file exceeds size limit");
    ensure!(&container[..8] == MAGIC, "not a Dragon encrypted backup");
    ensure!(container[8] == FORMAT_VERSION, "unsupported Dragon backup format version");

    let salt = &container[9..9 + SALT_LEN];
    let nonce_start = 9 + SALT_LEN;
    let nonce_end = nonce_start + NONCE_LEN;
    let nonce = &container[nonce_start..nonce_end];
    let header = &container[..HEADER_LEN];
    let ciphertext = &container[HEADER_LEN..];

    let params = Params::new(64 * 1024, 3, 1, Some(32)).map_err(|error| anyhow::anyhow!("configure Argon2id: {error:?}"))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut key = Zeroizing::new([0u8; 32]);
    argon2.hash_password_into(passphrase.as_bytes(), salt, &mut key[..])
        .map_err(|error| anyhow::anyhow!("derive backup decryption key: {error:?}"))?;

    let cipher = XChaCha20Poly1305::new((&*key).into());
    let result = cipher.decrypt(
        XNonce::from_slice(nonce),
        Payload { msg: ciphertext, aad: header },
    );
    let plaintext = result.map_err(|_| anyhow::anyhow!("backup authentication failed (wrong passphrase or damaged file)"))?;
    ensure!(plaintext.len() <= MAX_BACKUP_BYTES, "decrypted backup exceeds size limit");
    Ok(plaintext)
}

fn validate_passphrase(passphrase: &str) -> Result<()> {
    if passphrase.as_bytes().len() < MIN_PASSPHRASE_BYTES {
        bail!("backup recovery passphrase must be at least {MIN_PASSPHRASE_BYTES} bytes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_backup_round_trip_and_randomized_salt() {
        let plaintext = b"Dragon backup payload with private conversation data";
        let first = encrypt_payload("correct horse battery staple", plaintext).unwrap();
        let second = encrypt_payload("correct horse battery staple", plaintext).unwrap();
        assert_ne!(first, second, "each backup must use fresh salt and nonce");
        assert_eq!(decrypt_payload("correct horse battery staple", &first).unwrap(), plaintext);
    }

    #[test]
    fn wrong_password_and_tampering_are_rejected() {
        let encrypted = encrypt_payload("correct horse battery staple", b"private").unwrap();
        assert!(decrypt_payload("wrong password here", &encrypted).is_err());
        let mut damaged = encrypted;
        let last = damaged.len() - 1;
        damaged[last] ^= 1;
        assert!(decrypt_payload("correct horse battery staple", &damaged).is_err());
    }

    #[test]
    fn malformed_and_short_passphrases_are_rejected() {
        assert!(encrypt_payload("short", b"x").is_err());
        assert!(decrypt_payload("correct horse battery staple", b"not a backup").is_err());
    }
}

use std::{fs, io::Write, path::{Path, PathBuf}};
use zeroize::Zeroizing;
use chrono::Utc;
use rusqlite::Connection;
use crate::{config::AppPaths, memory::Database};

const ARCHIVE_MAGIC: &[u8; 8] = b"DRGNARC\0";
const ARCHIVE_VERSION: u8 = 1;
const ARCHIVE_HEADER_LEN: usize = 8 + 1 + 8;

/// Create a portable encrypted snapshot containing the SQLite database only.
/// Device identity, configuration, logs, caches, and credentials are excluded.
pub fn create_database_backup(
    paths: &AppPaths,
    database: &Database,
    destination: &Path,
    passphrase: &str,
) -> Result<PathBuf> {
    let parent = destination.parent().context("backup destination must have a parent directory")?;
    fs::create_dir_all(parent)?;
    ensure!(!destination.exists(), "encrypted backup destination already exists");
    fs::create_dir_all(&paths.data)?;
    let snapshot = paths.data.join(format!(".dragon-snapshot-{}.db", uuid::Uuid::new_v4()));
    let snapshot_result = database.snapshot_to(&snapshot);
    if let Err(error) = snapshot_result {
        let _ = fs::remove_file(&snapshot);
        return Err(error).context("create consistent SQLite snapshot");
    }
    let db_result = (|| -> Result<Vec<u8>> {
        let snapshot_size = fs::metadata(&snapshot).context("inspect SQLite snapshot")?.len();
        ensure!(snapshot_size <= MAX_BACKUP_BYTES.saturating_sub(ARCHIVE_HEADER_LEN) as u64,
            "database exceeds encrypted backup size limit");
        fs::read(&snapshot).context("read SQLite database snapshot")
    })();
    let cleanup_result = fs::remove_file(&snapshot);
    let db = db_result?;
    cleanup_result.context("remove temporary plaintext database snapshot")?;
    ensure!(db.len() <= MAX_BACKUP_BYTES.saturating_sub(ARCHIVE_HEADER_LEN),
        "database exceeds encrypted backup size limit");

    let mut payload = Vec::with_capacity(ARCHIVE_HEADER_LEN + db.len());
    payload.extend_from_slice(ARCHIVE_MAGIC);
    payload.push(ARCHIVE_VERSION);
    payload.extend_from_slice(&(db.len() as u64).to_be_bytes());
    payload.extend_from_slice(&db);
    let encrypted = encrypt_payload(passphrase, &payload)?;

    let temp = parent.join(format!(".dragon-backup-{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
        file.write_all(&encrypted)?;
        file.sync_all().context("flush encrypted backup")?;
        // Hard-link publication is atomic and refuses to overwrite an existing file
        // on both Windows and Unix. The temporary file is in the same directory.
        fs::hard_link(&temp, destination)
            .context("publish encrypted backup (destination must not already exist)")?;
        fs::remove_file(&temp).context("remove encrypted backup temporary file")?;
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&temp); }
    result?;
    Ok(destination.to_path_buf())
}


fn validate_dragon_database(path: &Path) -> Result<()> {
    let check = Connection::open(path).context("open database for validation")?;
    let integrity: String = check.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
    ensure!(integrity == "ok", "database integrity check failed: {integrity}");
    let required: i64 = check.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('conversations','messages','memories')",
        [], |row| row.get(0)
    )?;
    ensure!(required == 3, "database is not a recognized Dragon data store");
    let foreign_key_errors: i64 = check.query_row(
        "SELECT COUNT(*) FROM pragma_foreign_key_check", [], |row| row.get(0)
    )?;
    ensure!(foreign_key_errors == 0, "database contains foreign-key violations");
    Ok(())
}

/// Decrypt and validate an encrypted backup into a new staging file.
/// This does not modify live data and is safe to call while Dragon is running.
pub fn stage_database_restore(
    encrypted_backup: &Path,
    staging_directory: &Path,
    passphrase: &str,
) -> Result<PathBuf> {
    let size = fs::metadata(encrypted_backup).context("inspect encrypted backup")?.len();
    ensure!(size <= (MAX_BACKUP_BYTES + HEADER_LEN + TAG_LEN) as u64,
        "backup file exceeds size limit");
    let container = fs::read(encrypted_backup).context("read encrypted backup")?;
    let payload = decrypt_payload(passphrase, &container)?;
    ensure!(payload.len() >= ARCHIVE_HEADER_LEN, "backup archive is truncated");
    ensure!(&payload[..8] == ARCHIVE_MAGIC, "invalid Dragon backup archive");
    ensure!(payload[8] == ARCHIVE_VERSION, "unsupported backup archive version");
    let declared = u64::from_be_bytes(payload[9..17].try_into().expect("fixed archive header"));
    let declared = usize::try_from(declared).context("backup database size is not supported")?;
    ensure!(declared <= MAX_BACKUP_BYTES, "backup database exceeds size limit");
    ensure!(payload.len() == ARCHIVE_HEADER_LEN + declared, "backup archive length mismatch");

    fs::create_dir_all(staging_directory)?;
    let staged = staging_directory.join(format!("restore-{}.db", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        fs::write(&staged, &payload[ARCHIVE_HEADER_LEN..]).context("write staged database")?;
        validate_dragon_database(&staged)?;
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&staged); }
    result?;
    Ok(staged)
}

/// Replace the live database with a previously validated staged database.
/// Dragon must be fully stopped and its SQLite connection closed. A recovery
/// copy is made first; if activation fails, the original database is restored.
pub fn activate_staged_restore(paths: &AppPaths, staged_database: &Path) -> Result<PathBuf> {
    ensure!(staged_database.is_file(), "staged restore database does not exist");
    ensure!(staged_database.parent() == Some(paths.data.as_path()),
        "staged database must be inside Dragon's data directory");
    validate_dragon_database(staged_database)?;

    let stamp = Utc::now().format("%Y%m%d-%H%M%S-%f");
    let recovery = paths.data.join(format!("dragon-pre-restore-{stamp}.db"));
    let live = Connection::open(&paths.database).context("open live database for recovery snapshot")?;
    let (busy, _log_frames, _checkpointed): (i64, i64, i64) =
        live.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
    ensure!(busy == 0, "live database WAL is busy; refusing to activate restore");
    let recovery_name = recovery.to_string_lossy().into_owned();
    live.execute("VACUUM INTO ?1", [&recovery_name])
        .context("create consistent pre-restore recovery snapshot")?;
    drop(live);

    // SQLite sidecars belong to the old database. Remove them only after the
    // checkpoint and recovery snapshot have completed, before the new DB is moved in.
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = paths.database.as_os_str().to_os_string();
        sidecar.push(suffix);
        match fs::remove_file(PathBuf::from(sidecar)) {
            Ok(()) => {},
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(error).context("remove old SQLite sidecar before restore"),
        }
    }
    let displaced = paths.data.join(format!(".dragon-displaced-{stamp}.db"));
    fs::rename(&paths.database, &displaced)
        .context("cannot replace live database; ensure Dragon is stopped")?;
    match fs::rename(staged_database, &paths.database) {
        Ok(()) => {
            let _ = fs::remove_file(displaced);
            Ok(recovery)
        }
        Err(error) => {
            let rollback = fs::rename(&displaced, &paths.database);
            if let Err(rollback_error) = rollback {
                bail!("restore activation failed ({error}); automatic rollback also failed ({rollback_error}); original data remains at {}", displaced.display());
            }
            bail!("restore activation failed; original database was restored: {error}");
        }
    }
}
