# Changelog

## Unreleased
- Specify a concrete Noise XX identity-binding state machine: complete the encrypted handshake, then require role-separated Ed25519 signatures over the final Noise transcript hash and canonical Dragon context before a session is authenticated.
- Define fail-closed pairing gates, key separation, replay/reflection protections, and the required transport acceptance tests.
- Serialize trust-registry approval and revocation transactions with an OS-backed file lock that is released automatically when a process exits.
- Add a concurrent-approval regression test proving updates from multiple processes/threads are not lost.
- Retry bounded incomplete reads when another process is creating the installation key; fail closed if the key is not complete within two seconds.
- Add a concurrent key-creation regression test proving simultaneous starters converge on one identity.
- Write trust-registry updates through unique, exclusively created temporary files.
- Flush temporary data before replacement and the containing directory on Unix.
- Use Windows replace-existing file semantics for repeated trust approvals and revocations.
- Restrict temporary registry files to owner read/write on Unix and clean up failed writes.
- Remove a newly created identity key file if writing it fails (for example on a full disk), so a partial key can no longer block every later start.
- Log, instead of failing, an error while pruning old backups after a new backup has completed and verified.
- Show the Cargo package version in the footer instead of a hard-coded string.


## 0.2.8 — Authenticated Peer Foundation
- Harden concurrent identity-key creation so an existing per-installation key is never overwritten; apply restrictive Unix permissions at file creation and on load.
- Bound trust-registry reads to 1 MiB and reject non-regular files, malformed public keys, and mismatched registry/installation IDs.
- Refuse silent public-key replacement for an already trusted installation UUID.
- Add regression tests for key replacement and oversized trust registries.
- Generate and persist a unique Ed25519 signing key for each installation, separate from the shared Dragon identity.
- Restrict newly created private-key files to owner read/write on Unix systems; keep key files excluded from Git.
- Display the local public-key fingerprint and trusted-peer count on the Network page.
- Add explicit fingerprint-confirmed peer approval, trusted-peer lookup, and revocation primitives.
- Add challenge signing and Ed25519 signature verification.
- Add tests for key persistence, signature verification, fingerprint confirmation, revocation, and Dragon-identity mismatch.
- Discovery remains untrusted. No network pairing handshake or encrypted transport is claimed in this release.

## 0.2.7 — Network Discovery Stabilization
- Refresh the connected-installation count from the live peer list during UI updates.
- Surface UDP beacon send failures in the Network status panel.
- Reject malformed, mismatched, self, empty-hostname, oversized-hostname, and unsupported-protocol announcements.
- Add focused discovery validation tests.
- Correct standalone-mode status text.

## 0.2.6 — Distributed Update Foundation
- Added a local cache for signed manifests and packages that have already passed signature and SHA-256 verification.
- Added platform-target validation before an artifact is retained for this installation.
- Added update channel validation and a 2 GiB package-size safety limit.
- Preserved the signed update verification engine from 0.2.5.
- Peer-to-peer serving and installation remain gated until authenticated encrypted peer transport and rollback-safe platform installers are implemented.
