//! Signed update metadata and package verification.
//! Installation is intentionally separate: this module never replaces a running executable.
use anyhow::{bail, Context, Result};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Duration,
};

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

/// Streams the package to disk while hashing it, so package size does not dictate
/// peak RAM use. The final destination is only replaced after the digest matches.
pub fn download_and_verify(release: &SignedRelease, destination: &Path) -> Result<()> {
    anyhow::ensure!(release.package_url.starts_with("https://"), "update package URL must use HTTPS");
    const MAX_PACKAGE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(300))
        .user_agent(concat!("Dragon/", env!("CARGO_PKG_VERSION"))).build()?;
    let mut response = client.get(&release.package_url).send()
        .context("download update package")?.error_for_status()
        .context("update package HTTP error")?;
    if response.content_length().map(|n| n > MAX_PACKAGE_BYTES).unwrap_or(false) {
        bail!("update package exceeds 2 GiB safety limit");
    }

    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).context("create update package directory")?;
    }
    let temporary = destination.with_extension("download.tmp");
    let _ = fs::remove_file(&temporary);
    let mut output = OpenOptions::new().write(true).create_new(true).open(&temporary)
        .context("create temporary update package")?;
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buffer = [0u8; 64 * 1024];

    let result = (|| -> Result<()> {
        loop {
            let count = response.read(&mut buffer).context("read update package stream")?;
            if count == 0 { break; }
            total = total.checked_add(count as u64).context("update package size overflow")?;
            if total > MAX_PACKAGE_BYTES { bail!("update package exceeds 2 GiB safety limit"); }
            hasher.update(&buffer[..count]);
            output.write_all(&buffer[..count]).context("write update package stream")?;
        }
        output.sync_all().context("flush temporary update package")?;
        let digest = hex::encode(hasher.finalize());
        if !digest.eq_ignore_ascii_case(&release.sha256) {
            bail!("update package SHA-256 mismatch; refusing package");
        }
        Ok(())
    })();

    drop(output);
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }

    // Windows does not replace an existing file with rename; preserve it until
    // verification is complete, then use the platform's replacement semantics.
    if destination.exists() {
        let previous = destination.with_extension("previous");
        let _ = fs::remove_file(&previous);
        fs::rename(destination, &previous).context("preserve previous update package")?;
        if let Err(error) = fs::rename(&temporary, destination) {
            let _ = fs::rename(&previous, destination);
            let _ = fs::remove_file(&temporary);
            return Err(error).context("install verified update package");
        }
        let _ = fs::remove_file(previous);
    } else {
        fs::rename(&temporary, destination).context("finalize verified update package")?;
    }
    Ok(())
}

pub fn validate_target(release: &SignedRelease) -> Result<()> {
    let target = current_target();
    anyhow::ensure!(release.target == target, "release target {} does not match this installation ({target})", release.target);
    Ok(())
}
pub fn current_target() -> String { format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH) }

/// Compare numeric dot-separated release versions without lexical ordering.
pub fn is_newer_version(candidate: &str, current: &str) -> Result<bool> {
    fn parts(value: &str) -> Result<Vec<u64>> {
        let core = value.trim().trim_start_matches('v').split('-').next().unwrap_or("");
        anyhow::ensure!(!core.is_empty(), "version is empty");
        let mut values: Vec<u64> = core.split('.')
            .map(str::parse::<u64>)
            .collect::<std::result::Result<_, _>>()
            .context("update versions must use numeric dot-separated components")?;
        while values.len() < 4 { values.push(0); }
        Ok(values)
    }
    Ok(parts(candidate)? > parts(current)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(url: &str) -> SignedRelease {
        SignedRelease {
            product: "Dragon".into(), version: "0.2.7".into(), channel: "stable".into(),
            target: current_target(), package_url: url.into(), sha256: "0".repeat(64),
            release_notes: String::new(), minimum_supported_version: "0.2.6".into(),
        }
    }

    #[test]
    fn rejects_non_https_package_url() {
        let result = download_and_verify(&release("http://example.invalid/dragon.zip"), Path::new("unused.zip"));
        assert!(result.is_err());
    }

    #[test]
    fn compares_numeric_release_versions() {
        assert!(is_newer_version("0.2.10", "0.2.9").unwrap());
        assert!(!is_newer_version("0.2.8", "0.2.9").unwrap());
        assert!(!is_newer_version("v1.2.0", "1.2").unwrap());
    }

    #[test]
    fn validates_platform_target() {
        assert!(validate_target(&release("https://example.invalid/dragon.zip")).is_ok());
        let mut other = release("https://example.invalid/dragon.zip");
        other.target = "unsupported-target".into();
        assert!(validate_target(&other).is_err());
    }
}
