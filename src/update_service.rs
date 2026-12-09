//! Background, non-blocking update discovery for the desktop client.
//! Checks are read-only; installing is an explicit user action handled by update_flow.
use std::{
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError},
    thread,
    time::Duration,
};

use crate::{
    config::Settings,
    updater::{self, SignedRelease},
};

const CHECK_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);

#[derive(Clone, Debug)]
pub enum UpdateStatus {
    Disabled,
    NotConfigured,
    Checking,
    UpToDate { version: String },
    Available(SignedRelease),
    Failed(String),
}

pub struct UpdateService {
    commands: Sender<()>,
    statuses: Receiver<UpdateStatus>,
}

impl UpdateService {
    pub fn start(settings: Settings) -> Self {
        let (command_tx, command_rx) = mpsc::channel();
        let (status_tx, status_rx) = mpsc::channel();
        let failure_tx = status_tx.clone();

        let spawned = thread::Builder::new()
            .name("dragon-update-check".into())
            .spawn(move || {
                let automatic = settings.auto_update_enabled;
                let mut check_now = automatic;
                if !automatic && status_tx.send(UpdateStatus::Disabled).is_err() {
                    return;
                }
                loop {
                    if check_now {
                        check_now = false;
                        if status_tx.send(UpdateStatus::Checking).is_err() {
                            break;
                        }
                        let status = check_updates(&settings);
                        if status_tx.send(status).is_err() {
                            break;
                        }
                    }

                    let wait = if automatic {
                        CHECK_INTERVAL
                    } else {
                        Duration::from_secs(24 * 60 * 60)
                    };
                    match command_rx.recv_timeout(wait) {
                        Ok(()) => check_now = true,
                        Err(RecvTimeoutError::Timeout) => check_now = automatic,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
            });
        if let Err(error) = spawned {
            tracing::error!(error=%error,"could not start update-check worker");
            let _ = failure_tx.send(UpdateStatus::Failed(format!(
                "Update checks are unavailable: could not start the background worker ({error})"
            )));
        }

        Self {
            commands: command_tx,
            statuses: status_rx,
        }
    }

    pub fn request_check(&self) {
        let _ = self.commands.send(());
    }

    pub fn poll(&self, current: &mut UpdateStatus) {
        loop {
            match self.statuses.try_recv() {
                Ok(status) => *current = status,
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }
}

fn check_updates(settings: &Settings) -> UpdateStatus {
    if settings.update_manifest_url.trim().is_empty()
        || settings.update_public_key_hex.trim().is_empty()
    {
        return UpdateStatus::NotConfigured;
    }

    let result = (|| -> anyhow::Result<Option<SignedRelease>> {
        anyhow::ensure!(
            ["stable", "beta", "development"].contains(&settings.update_channel.as_str()),
            "unsupported update channel"
        );
        let manifest = updater::fetch_manifest(&settings.update_manifest_url)?;
        let release = updater::verify_manifest(&manifest, &settings.update_public_key_hex)?;
        anyhow::ensure!(
            release.channel == settings.update_channel,
            "release channel does not match configured channel"
        );
        updater::validate_target(&release)?;

        let current = env!("DRAGON_BUILD_VERSION");
        anyhow::ensure!(
            !updater::is_newer_version(&release.minimum_supported_version, current)?,
            "installed version is below this release's minimum supported version"
        );
        if updater::is_newer_version(&release.version, current)? {
            Ok(Some(release))
        } else {
            Ok(None)
        }
    })();

    match result {
        Ok(Some(release)) => UpdateStatus::Available(release),
        Ok(None) => UpdateStatus::UpToDate {
            version: env!("DRAGON_BUILD_VERSION").to_owned(),
        },
        Err(error) => UpdateStatus::Failed(format!("{error:#}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_endpoint_is_reported_without_network_access() {
        let settings = Settings::default();
        assert!(matches!(check_updates(&settings), UpdateStatus::NotConfigured));
    }

    #[test]
    fn update_worker_supports_manual_check_when_auto_updates_are_disabled() {
        let service = UpdateService::start(Settings::default());
        service.request_check();
        // The worker reports NotConfigured without needing an endpoint or network.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut status = UpdateStatus::Disabled;
        let mut received_result = false;
        while std::time::Instant::now() < deadline {
            service.poll(&mut status);
            if matches!(&status, UpdateStatus::NotConfigured) {
                received_result = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(received_result, "manual update check did not report the missing configuration");

        // The result must remain visible while the worker waits for another request;
        // it must not be overwritten by a stale Disabled status.
        thread::sleep(Duration::from_millis(50));
        service.poll(&mut status);
        assert!(matches!(status, UpdateStatus::NotConfigured));
    }
}
