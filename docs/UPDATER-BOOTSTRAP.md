# Main Body self-update and independent updater

Dragon's first update phase targets only the running Main Body installation. It does not distribute updates to connected Dragon instances. Discovery and installation are separate operations. Automatic checks are opt-in and disabled by default. Installing any release always requires an explicit user action in the desktop Main Body Updates page.

## Client configuration

Set these keys in `config/dragon.toml` after the release service has been provisioned:

```toml
auto_update_enabled = true
update_manifest_url = "https://raw.githubusercontent.com/OWNER/Dragon-Releases/dragon-updates/updates/stable/manifest-windows-x86_64.json"
update_public_key_hex = "<32-byte Ed25519 public key as 64 hex characters>"
update_channel = "stable"
```

The manifest URL is platform-specific: use `manifest-windows-x86_64.json` on Windows or `manifest-linux-x86_64.json` on Linux. The release workflow keeps these URLs current on the public `dragon-updates` branch; replace `stable` with `beta` or `development` for those channels. The public key is the contents of the `UPDATE-PUBLIC-KEY.txt` asset for that release. The source repository can remain private, but the release asset repository must be public because Dragon clients do not send GitHub credentials. See [the signed release publishing guide](RELEASE-PUBLISHING.md) for setup. Supported channels are `stable`, `beta`, and `development`. When automatic checks are enabled, the desktop client checks the signed manifest at startup and every six hours in the background. When automatic checks are disabled, the user can still request a manual check from the Updates page. A discovered release is only reported; it is never installed without the Main Body operator's explicit **Download, verify & restart** action. The package is downloaded and applied locally to this Main Body host only.

## Signed release format

The manifest is an `UpdateManifest` containing the exact UTF-8 `signed_payload` and hex Ed25519 `signature_hex`. The payload is a `SignedRelease` JSON object. Its package URL must use HTTPS, its target must match the current OS/architecture, and the installed version must satisfy the minimum-supported-version constraint. The package must be the directly executable Dragon binary for that target (not an archive), and its SHA-256 digest must match the signed manifest.

## Installation and recovery

After the user approves installation, Dragon re-fetches and verifies the manifest, streams the package to a sibling staging file while hashing it, creates a fresh integrity-checked data/configuration backup, and launches `dragon-updater` beside the installed executable. Dragon then exits so the independent updater can wait for the process to stop, preserve the previous executable, and activate the staged binary.

The updater launches the new Dragon executable with `DRAGON_UPDATE_HEALTH_FILE` and waits for an early startup acknowledgement. If the new process exits or does not acknowledge within the timeout, the updater restores and relaunches the previous executable. The health acknowledgement is an early startup signal, not proof of long-term stability or full UI rendering. The rollback executable is intentionally retained after success; a later cleanup process should remove it only after a longer stable period.

Install `dragon-updater` (or `dragon-updater.exe` on Windows) beside Dragon as part of the initial bootstrap package. The publisher must also host the signed manifest and directly executable packages for each supported target. Configure the matching fixed manifest URL and public key once; every later tagged release refreshes the manifest at that URL.

Never place the private signing key in Dragon's repository or client configuration. Only the public verification key belongs in `dragon.toml`.
