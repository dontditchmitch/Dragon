# Dragon documentation

Start here. **[0.4.1 implementation status](0.4.1-STATUS.md) is the source of truth for what is implemented, what remains blocked, and whether the release is ready.** Design documents and roadmaps are not evidence that a feature has shipped.

## Start, build, and test

- [Project README](../README.md) — overview, prerequisites, and first build.
- [Beta testing](../BETA-TESTING.md) — automated test scripts and diagnostic collection.
- [Beta checklist](../BETA-TEST-CHECKLIST.md) — manual runtime and release-gate checks.

## Current release and development

- [0.4.1 status](0.4.1-STATUS.md) — authoritative implementation status and release blockers.
- [LLM roadmap](DRAGON-LLM-ROADMAP.md) — model-development direction and milestone history.
- [Dataset preparation](DATASET-PREPARATION.md) — supported inputs, preparation, provenance, and readiness.
- [Instruction tuning](INSTRUCTION-TUNING.md) — separate response-only SFT workflow.
- [Local model activation](LOCAL-MODEL-ACTIVATION.md) — checkpoint artifact contract and inference limits.
- [File structure and migration](FILE-STRUCTURE-PLAN.md) — required source organization and safe runtime-data migration.

## Architecture, security, and operations

- [Distributed coordination](DISTRIBUTED-COORDINATION.md) — coordination and leadership design.
- [Dragon Cloud Services](DRAGON-CLOUD-SERVICES.md) — service, backup, update, and recovery contracts.
- [Encrypted backup](ENCRYPTED-BACKUP.md) — encrypted local backup format.
- [Updater bootstrap](UPDATER-BOOTSTRAP.md) — update installation and rollback.
- [Release publishing](RELEASE-PUBLISHING.md) — signed Windows/Linux release workflow.
- [Secure peer protocol](SECURE-PEER-PROTOCOL.md) — peer pairing and transport status/design.
- [Noise identity binding](NOISE-IDENTITY-BINDING.md) — identity binding to the Noise XX handshake.

## Documentation maintenance rule

Current user instructions must describe the unified Model Workshop (Data, Training, Model). Retired standalone Training, Knowledge & Learning, and Models page instructions must be removed rather than copied forward. Keep old page names only in historical release notes when needed to explain past behavior.

## How these documents fit together

- Use the status page for current truth; do not infer implementation from a roadmap or design.
- Use feature guides for detailed procedures and contracts; link to them rather than duplicating their content in overview documents.
- Keep historical milestone notes only when they explain compatibility or design decisions. Label superseded guidance clearly.
- Update links and every affected guide, script, and changelog entry when behavior or paths change.
- Never include real user data, conversations, credentials, databases, logs, datasets, or model artifacts in documentation examples or Git.

