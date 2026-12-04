# Dragon 0.2.8

Dragon is an early Rust desktop foundation for a portable, local-first personal assistant. This release focuses on the desktop shell, local persistence, diagnostics and backups, stabilized LAN peer discovery, and the verification/cache foundations for signed updates.

## Current capabilities

- Native desktop dashboard built with `eframe`/`egui`.
- Local configuration and per-installation identity.
- SQLite-backed memory/task/diagnostic storage.
- Startup diagnostics and crash-report logging.
- Automatic local database/configuration backups with integrity checking and retention.
- IPv4 UDP LAN discovery for installations sharing the same `dragon_id` (UDP port 45872), with live peer-count refresh, visible beacon-send errors, and stricter beacon validation.
- Ed25519-signed update manifest verification, SHA-256 package verification, target/channel checks, and a local cache for verified artifacts.
- Windows PowerShell and Linux build-and-launch scripts.

## 0.2.8 peer-security foundation

Each installation now creates a persistent Ed25519 signing key stored separately in `config/peer-identity.key` (excluded from Git). Key creation uses exclusive file creation to avoid overwriting a concurrently created identity; competing processes retry bounded incomplete reads and converge on the completed key. Unix permissions are applied at creation and re-applied when loaded. The trust registry is size-bounded, must be a regular file, validates stored Ed25519 public keys and installation-ID consistency, and refuses silent replacement of a pinned key. The Network page displays a short public-key fingerprint and trusted-peer count. The local trust registry supports explicit fingerprint-confirmed approval and revocation, and the security module can sign and verify challenge messages. Registry updates use unique temporary files and platform-specific replace-existing semantics, including on Windows. Approval and revocation read-modify-write operations are serialized with an OS-backed lock that is released automatically when the owning process exits. These are local primitives only: there is not yet an on-wire pairing protocol, encrypted session transport, or a UI approval flow. The security hardening does not make LAN discovery authenticated. Do not treat discovered peers as trusted.

## 0.2.8 network-discovery notes

Discovery beacons are still unauthenticated announcements, not trusted connections. The current implementation supports one discovery listener per machine because it binds the fixed UDP port directly; running multiple Dragon processes on the same computer is not yet supported. Discovery is IPv4 broadcast only. An on-wire authenticated pairing protocol, encrypted sessions, consensus, Main Body election, and shared-memory replication remain future work.

## Important limitations

This is a foundation release, not a complete distributed assistant. LAN discovery is **not** secure pairing and does not provide authenticated or encrypted peer transport. There is no distributed consensus, Main Body election, shared-memory replication, peer-to-peer package serving, or automatic update installation/rollback in this release. The update verification code requires a configured trusted public key and update endpoint before it can be used operationally. Do not expose the discovery port to the public internet.

## Requirements

- A current stable Rust toolchain and Cargo.
- Windows or Linux. The included CI workflow checks both platforms; other platforms are not currently validated by this repository.

## Build and run

Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\build-and-launch.ps1
```

Or double-click `Launch-Dragon.cmd`.

Linux:

```bash
chmod +x build-and-launch.sh
./build-and-launch.sh
```

The scripts build the optimized release executable and launch it only after a successful build. The Windows script offers portable mode, which stores runtime data alongside the executable.

## LAN discovery

Dragon instances discover one another only when they share the same `dragon_id`; each installation must retain its own unique `instance_id`. Discovery uses IPv4 broadcast on UDP port `45872`. Private-network firewall rules and Wi-Fi client isolation can affect discovery. This discovery mechanism is unauthenticated and must not be treated as a trust boundary.

## Data and safety

Runtime data, local databases, logs, backups, update caches, and machine identity belong to the local installation and must not be committed. Never commit signing keys, private keys, tokens, or personal data. See `.gitignore` for exclusions.

Backups are local in this release. Verify a backup before relying on it, and preserve a separate copy of important data. Update package verification is not the same as a safe installer; installation remains out of scope for 0.2.6.

## Development

```bash
cargo check --all-targets
cargo test --all-targets
```

A committed `Cargo.lock` pins the validated dependency graph. GitHub Actions runs checks and tests on Windows and Ubuntu.

See [CHANGELOG.md](CHANGELOG.md) for release history.
