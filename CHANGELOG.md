# Changelog

## 0.2.6 — Distributed Update Foundation
- Added a local cache for signed manifests and packages that have already passed signature and SHA-256 verification.
- Added platform-target validation before an artifact is retained for this installation.
- Added update channel validation and a 2 GiB package-size safety limit.
- Preserved the signed update verification engine from 0.2.5.
- Peer-to-peer serving and installation remain intentionally gated until authenticated encrypted peer transport and rollback-safe platform installers are available.

## 0.2.5 — Update Infrastructure
- Added Ed25519 manifest verification and SHA-256 package verification.
- Added HTTPS-only manifest and package retrieval.
