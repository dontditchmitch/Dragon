//! Opt-in signed self-update orchestration. Package verification stays in updater.rs;
//! executable replacement is delegated to the independent dragon-updater process.
use anyhow::{Context, Result};
use std::{path::{Path,PathBuf}, process::Command};
use crate::{backup::BackupManager,config::{AppPaths,Settings},memory::Database,updater};

pub fn stage_and_handoff(paths:&AppPaths,settings:&Settings,database:&Database,backups:&BackupManager)->Result<bool>{
    if !settings.auto_update_enabled { return Ok(false); }
    anyhow::ensure!(!settings.update_manifest_url.trim().is_empty(),"automatic updates enabled but update_manifest_url is empty");
    anyhow::ensure!(!settings.update_public_key_hex.trim().is_empty(),"automatic updates enabled but update_public_key_hex is empty");
    anyhow::ensure!(["stable","beta","development"].contains(&settings.update_channel.as_str()),"unsupported update channel");
    let manifest=updater::fetch_manifest(&settings.update_manifest_url)?;
    let release=updater::verify_manifest(&manifest,&settings.update_public_key_hex)?;
    anyhow::ensure!(release.channel==settings.update_channel,"release channel does not match configured channel");
    updater::validate_target(&release)?;
    let current=env!("CARGO_PKG_VERSION");
    anyhow::ensure!(version_tuple(&release.version)? > version_tuple(current)?,"release is not newer than this installation");
    anyhow::ensure!(version_tuple(current)? >= version_tuple(&release.minimum_supported_version)?,
        "installed version is below this release's minimum supported version");
    let installed=std::env::current_exe().context("locate installed Dragon executable")?;
    let parent=installed.parent().context("installed executable has no parent directory")?;
    let updater_exe=parent.join(if cfg!(windows){"dragon-updater.exe"}else{"dragon-updater"});
    anyhow::ensure!(updater_exe.is_file(),"independent updater is not installed beside Dragon");
    let ext=installed.extension().and_then(|e|e.to_str()).map(|e|format!(".{e}")).unwrap_or_default();
    let staged=parent.join(format!("dragon-update-staged{ext}"));
    let rollback=parent.join(format!("dragon-rollback{ext}"));
    let health=parent.join("dragon-update-health.marker");
    // Download directly to a sibling path so the independent updater can activate
    // it with a same-filesystem rename after Dragon exits.
    updater::download_and_verify(&release,&staged)?;
    // Create a fresh, integrity-checked recovery point immediately before handoff.
    let backup=backups.create(paths,database).context("create pre-update recovery backup")?;
    tracing::info!(version=%release.version,backup=%backup.display(),"verified update staged; handing off to independent updater");
    Command::new(updater_exe)
        .arg("--apply").arg(std::process::id().to_string()).arg(&installed).arg(&staged)
        .arg(&rollback).arg(&health).spawn().context("launch independent Dragon updater")?;
    Ok(true)
}

fn version_tuple(value:&str)->Result<Vec<u64>>{
    let core=value.trim().trim_start_matches('v').split('-').next().unwrap_or("");
    let parts:std::result::Result<Vec<u64>,_>=core.split('.').map(str::parse::<u64>).collect();
    let mut parts=parts.context("update versions must use numeric dot-separated components")?;
    anyhow::ensure!(!parts.is_empty()&&!core.is_empty(),"version is empty");
    while parts.len()<4 {parts.push(0);} Ok(parts)
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn compares_numeric_versions_not_lexically(){assert!(version_tuple("0.2.10").unwrap()>version_tuple("0.2.9").unwrap());}
 #[test]fn accepts_optional_v_prefix(){assert_eq!(version_tuple("v1.2.3").unwrap(),version_tuple("1.2.3").unwrap());}
}
