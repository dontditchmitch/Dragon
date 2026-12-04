# Dragon Cloud Services

Status: architecture and implementation contract. Cloud backup and automatic installation are not enabled by this document.

Dragon Cloud Services has three deliberately separate responsibilities: encrypted disaster-recovery backup, authenticated software-update distribution, and recovery/synchronization between Dragon installations.

## Security boundaries

- User data is encrypted on the originating installation before it leaves that device. GitHub and any future object-storage provider receive ciphertext only.
- Encryption keys are never stored in the Dragon source repository, release assets, backup objects, or update manifests. A recovery-key flow must be explicit and tested before cloud backup is enabled.
- Backup credentials and update-signing private keys are separate credentials with separate scopes and rotation procedures.
- Updates are accepted only after a pinned-key signature check, target/version compatibility checks, and artifact digest verification.
- A valid signature does not make an installer safe. Installation must be staged, reversible, and verified after restart.
- No cloud endpoint, repository, or LAN listener is exposed or activated by default without user configuration and consent.

## 1. Cloud Backup

### Scope

The shared Dragon data set is the primary backup target:
- conversations and message history;
- long-term memories and knowledge;
- research, projects, documents, and task/objective state;
- agent definitions/configuration and user preferences.

Installation-local settings, device identity, hardware information, local-only documents, and execution history are opt-in. Caches, temporary files, logs containing secrets, and model-training scratch data are excluded by default.

### Required behavior

1. Take a consistent SQLite snapshot using the database backup API or a coordinated WAL checkpoint; never copy a live database and assume it is consistent.
2. Build a versioned backup archive with a manifest containing schema version, Dragon version, creation time, included logical datasets, byte counts, and per-file SHA-256 hashes.
3. Encrypt the complete archive locally with an authenticated encryption scheme. Use a reviewed library; do not implement cryptography or invent a key-derivation scheme.
4. Upload ciphertext in resumable chunks to a storage-provider abstraction. The first GitHub-backed prototype may use a dedicated private repository only for small, immutable encrypted snapshots; Git is not the long-term object store.
5. Verify uploaded object size and digest, then mark the snapshot complete. Incomplete uploads are never considered restorable.
6. Retain a configurable number/age of verified snapshots and support explicit deletion.
7. Restore into a staging directory, authenticate/decrypt, validate manifest and hashes, run database integrity checks and schema migrations, then require a deliberate restore action. Never overwrite a live database in place.
8. Test recovery from a clean installation with only the recovery material and a cloud snapshot available.

### Storage abstraction

Define a provider-neutral interface for listing, uploading, downloading, and deleting immutable backup objects. Provider implementations must not receive plaintext or encryption keys. Keep GitHub storage as an initial adapter, not a hard dependency of the backup format.

## 2. Update Distribution

- Publish platform-specific packages as GitHub Release assets.
- Publish a signed, versioned manifest containing product, release channel, semantic version, target triple, minimum supported version, package URL, package size, SHA-256 digest, and release notes.
- Sign canonical manifest bytes with an offline/restricted Ed25519 release key. Ship only the pinned public key in the application.
- Fetch manifests and packages over HTTPS; reject redirects to non-HTTPS destinations.
- Verify signature, product, channel, platform target, compatibility, package size, and SHA-256 before caching.
- Stage the verified package separately from the running executable.
- Use a platform-specific installer/helper to apply updates. Preserve the prior working version until the new version starts and passes a health check.
- On failure, restore the previous version and record diagnostics.
- Never install arbitrary artifacts from the main branch. The main branch is a development source, not a production update channel.
- Support stable/beta channels and an explicit user-controlled update policy.

## 3. Main Body, replicas, and disaster recovery

- The elected Main Body coordinates synchronization; each installation maintains a durable local replica of shared state.
- Replication and cloud backup are different systems: replication handles normal continuity, while encrypted snapshots protect against loss/corruption affecting replicas.
- Main Body failover must use the cluster's quorum/term/commit-index rules. A missed heartbeat alone must never authorize two leaders.
- If the Main Body is lost, promote only a replica proven current under the committed replication state. If none is available, restore the newest verified cloud snapshot and record the recovery point/time.
- A newly elected Main Body resumes synchronization only after identity, membership, and durable state checks succeed.

## 4. Rollout plan

1. Contracts and threat model: provider interface, archive manifest, key lifecycle, recovery UX, update manifest schema, signing-key operations.
2. Encrypted backup core: snapshot consistency, authenticated encryption using a reviewed crate, archive verification, local restore staging, fault-injection tests.
3. Cloud storage adapter: resumable ciphertext upload/download, retention, retry behavior, credential isolation. Start with small encrypted GitHub snapshots only if repository limits and retention semantics are acceptable.
4. Release pipeline: reproducible platform builds, signed release manifests, release assets, key rotation/revocation procedure.
5. Safe updater: staged install, restart health check, rollback, user controls, offline behavior.
6. Main Body recovery: integrate verified replica promotion and snapshot restore with durable cluster state.

## Current implementation status

Dragon already has local automatic database/config backups, signed update-manifest verification primitives, HTTPS package download with SHA-256 verification, and a cache for verified packages. These are foundations only. The application does not yet provide encrypted cloud backup, cloud restore, a configured release-signing key, a release publishing pipeline, automatic installation/rollback, or end-to-end Main Body recovery. Do not advertise those capabilities as available until each stage is implemented and tested on Windows and Linux.
