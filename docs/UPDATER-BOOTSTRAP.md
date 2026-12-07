# Independent updater and automatic update flow

Dragon's automatic update path is opt-in and disabled by default. To enable it, set these keys in `config/dragon.toml`:

```toml
auto_update_enabled = true
update_manifest_url = "https://your-release-host.example/dragon/manifest.json"
update_public_key_hex = "<32-byte Ed25519 public key as 64 hex characters>"
update_channel = "stable"
```

The endpoint and public key must be provisioned by the release operator; Dragon does not ship a fabricated endpoint or trust key. The signed manifest format is `UpdateManifest` containing the exact UTF-8 `signed_payload` and hex Ed25519 `signature_hex`. The payload is a `SignedRelease` JSON object. The package URL must be HTTPS, its target must match the current OS/architecture, and the downloaded package must be the directly executable Dragon binary for that target (not an archive). Its SHA-256 must match the signed manifest.

At startup Dragon checks the configured channel, verifies the signed manifest, checks target and version constraints, downloads the verified executable to a sibling staging path, creates a fresh integrity-checked backup, then starts `dragon-updater` beside the installed executable and exits. Install `dragon-updater` beside Dragon as part of the installer/package. The independent updater preserves the prior executable, activates the staged one, launches it with `DRAGON_UPDATE_HEALTH_FILE`, and waits up to 60 seconds for an acknowledgement after Dragon constructs its core services and GUI app object. If startup fails or times out, it restores and relaunches the previous executable.

The health acknowledgement is an early startup signal, not proof of long-term stability or full UI rendering. The rollback executable is intentionally retained after success. A later cleanup process should remove it only after a longer stable period. When automatic updates are enabled, the desktop client also checks in the background every six hours and displays the result on the Updates page. Manual checks are available when a manifest URL and public key are configured, even if automatic checks are disabled. A discovered update is not installed automatically: the user must choose “Download, verify & restart”. The app then downloads and verifies the signed package, creates a fresh backup, launches the independent updater, and closes so the executable can be replaced. Failed background checks are surfaced in the Updates page; startup checks remain available when automatic updates are enabled.

Never place the private signing key in Dragon's repository or client configuration. Only the public verification key belongs in `dragon.toml`.
