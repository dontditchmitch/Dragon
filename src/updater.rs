//! Signed update metadata and package verification.
//! Installation is intentionally separate: this module never replaces a running executable.
use anyhow::{bail, Context, Result};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Duration};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateManifest {
    /// JSON-encoded SignedRelease bytes, signed exactly as UTF-8.
    pub signed_payload: String,
    /// Hex-encoded 64-byte Ed25519 signature over signed_payload.
    pub signature_hex: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedRelease {
    pub product: String,
    pub version: String,
    pub channel: String,
    pub target: String,
    pub package_url: String,
    pub sha256: String,
    pub release_notes: String,
    pub minimum_supported_version: String,
}

pub fn verify_manifest(manifest: &UpdateManifest, public_key_hex: &str) -> Result<SignedRelease> {
    let key_bytes = hex::decode(public_key_hex).context("decode update public key")?;
    let key_array: [u8; 32] = key_bytes.try_into().map_err(|_| anyhow::anyhow!("Ed25519 public key must be 32 bytes"))?;
    let key = VerifyingKey::from_bytes(&key_array).context("invalid Ed25519 public key")?;
    let sig_bytes = hex::decode(&manifest.signature_hex).context("decode manifest signature")?;
    let signature = Signature::from_slice(&sig_bytes).context("invalid Ed25519 signature length")?;
    key.verify(manifest.signed_payload.as_bytes(), &signature).context("update manifest signature verification failed")?;
    let release: SignedRelease = serde_json::from_str(&manifest.signed_payload).context("parse signed release payload")?;
    anyhow::ensure!(release.product == "Dragon", "manifest is for a different product");
    anyhow::ensure!(!release.version.trim().is_empty(), "manifest version is empty");
    anyhow::ensure!(release.sha256.len() == 64 && release.sha256.chars().all(|c| c.is_ascii_hexdigit()), "invalid SHA-256 digest");
    anyhow::ensure!(release.package_url.starts_with("https://"), "update package URL must use HTTPS");
    anyhow::ensure!(["stable", "beta", "development"].contains(&release.channel.as_str()), "unsupported update channel");
    Ok(release)
}

pub fn fetch_manifest(url: &str) -> Result<UpdateManifest> {
    anyhow::ensure!(url.starts_with("https://"), "update manifest URL must use HTTPS");
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(20))
        .user_agent(concat!("Dragon/", env!("CARGO_PKG_VERSION"))).build()?;
    let response = client.get(url).send().context("request update manifest")?
        .error_for_status().context("update manifest HTTP error")?;
    response.json().context("decode update manifest JSON")
}

pub fn download_and_verify(release: &SignedRelease, destination: &Path) -> Result<()> {
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(300))
        .user_agent(concat!("Dragon/", env!("CARGO_PKG_VERSION"))).build()?;
    let mut response = client.get(&release.package_url).send().context("download update package")?.error_for_status()?;
    const MAX_PACKAGE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
    if response.content_length().map(|n| n > MAX_PACKAGE_BYTES).unwrap_or(false) { bail!("update package exceeds 2 GiB safety limit"); }
    let mut bytes = Vec::new();
    response.copy_to(&mut bytes).context("read update package")?;
    if bytes.len() as u64 > MAX_PACKAGE_BYTES { bail!("update package exceeds 2 GiB safety limit"); }
    let digest = hex::encode(Sha256::digest(&bytes));
    if !digest.eq_ignore_ascii_case(&release.sha256) { bail!("update package SHA-256 mismatch; refusing package"); }
    if let Some(parent) = destination.parent() { fs::create_dir_all(parent)?; }
    let temporary = destination.with_extension("download.tmp");
    fs::write(&temporary, bytes).context("write verified update package")?;
    fs::rename(&temporary, destination).context("finalize verified update package")?;
    Ok(())
}

pub fn validate_target(release: &SignedRelease) -> Result<()> {
    let target = current_target();
    anyhow::ensure!(release.target == target, "release target {} does not match this installation ({target})", release.target);
    Ok(())
}
pub fn current_target() -> String { format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH) }
