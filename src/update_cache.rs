//! Local cache for already verified update artifacts. Peer serving is deliberately
//! gated until Dragon has authenticated, encrypted peer sessions.
use anyhow::{Context, Result};
use std::{fs, path::{Path, PathBuf}};
use crate::updater::{SignedRelease, UpdateManifest, validate_target};

pub struct UpdateCache { root: PathBuf }

impl UpdateCache {
    pub fn new(data_dir: &Path) -> Self { Self { root: data_dir.join("update-cache") } }

    /// Store only an artifact whose manifest was verified and whose package hash
    /// was checked by updater::download_and_verify.
    pub fn retain_verified(&self, manifest: &UpdateManifest, release: &SignedRelease, verified_package: &Path) -> Result<PathBuf> {
        validate_target(release)?;
        anyhow::ensure!(verified_package.is_file(), "verified update package is missing");
        let safe_version: String = release.version.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-' || *c == '_').collect();
        anyhow::ensure!(!safe_version.is_empty(), "release version cannot form a safe cache path");
        let folder = self.root.join(&release.target).join(safe_version);
        fs::create_dir_all(&folder).context("create update cache folder")?;
        let package_name = format!("dragon-{}.package", release.target);
        fs::copy(verified_package, folder.join(package_name)).context("copy verified package into cache")?;
        fs::write(folder.join("manifest.json"), serde_json::to_vec_pretty(manifest)?).context("write signed manifest")?;
        fs::write(folder.join("release.json"), serde_json::to_vec_pretty(release)?).context("write release metadata")?;
        Ok(folder)
    }

    pub fn cached_release_count(&self) -> usize {
        fn count(path: &Path) -> usize {
            let Ok(entries) = fs::read_dir(path) else { return 0; };
            entries.flatten().map(|e| if e.path().is_dir() { count(&e.path()) } else if e.file_name() == "manifest.json" { 1 } else { 0 }).sum()
        }
        count(&self.root)
    }
}
