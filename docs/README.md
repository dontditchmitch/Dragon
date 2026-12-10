# Dragon documentation

This index is the entry point for Dragon documentation. **Implementation status lives in [0.4.1 Status](0.4.1-STATUS.md)**; architecture proposals and historical milestone documents do not prove that a feature is currently implemented.

## Getting started and testing

- [Project README](../README.md) — current overview, prerequisites, build and launch.
- [Beta testing](../BETA-TESTING.md) — supported test scripts and diagnostic collection.
- [Beta test checklist](../BETA-TEST-CHECKLIST.md) — manual smoke-test checklist.

## 0.4.1 release work

- [0.4.1 implementation status](0.4.1-STATUS.md) — verified foundations, blockers, and release gate.
- [0.4.1 file-system restructuring plan](FILE-STRUCTURE-PLAN.md) — target source/runtime layout and safe migration contract.
- [Dataset preparation](DATASET-PREPARATION.md) — import, preparation, provenance, and readiness contracts.
- [Instruction tuning](INSTRUCTION-TUNING.md) — response-only SFT corpus and lifecycle.
- [Local model activation](LOCAL-MODEL-ACTIVATION.md) — active checkpoint artifact contract and inference limits.
- [Dragon LLM roadmap](DRAGON-LLM-ROADMAP.md) — from-scratch model development plan.

## Architecture and operations

- [Distributed coordination](DISTRIBUTED-COORDINATION.md) — quorum and leadership safety model.
- [Dragon Cloud Services](DRAGON-CLOUD-SERVICES.md) — encrypted backup, update distribution, and recovery contracts.
- [Encrypted backup](ENCRYPTED-BACKUP.md) — local encrypted SQLite backup format.
- [Updater bootstrap](UPDATER-BOOTSTRAP.md) — Main Body update installation and rollback.
- [Release publishing](RELEASE-PUBLISHING.md) — signed Windows/Linux release publishing.

## Security

- [Secure peer protocol](SECURE-PEER-PROTOCOL.md) — pairing and authenticated transport design/status.
- [Noise identity binding](NOISE-IDENTITY-BINDING.md) — Ed25519 identity binding to a Noise XX transcript.

## Documentation rules

- Describe current behavior only when it is implemented and verified; otherwise label it planned or in progress.
- Do not describe CI compilation as proof of runtime behavior, memory bounds, secure transport, or end-to-end model capability.
- Keep versioned release status and changelog entries synchronized with code and tests.
- Treat user datasets, conversations, credentials, databases, logs, and model artifacts as private local data; never include real user data in examples or fixtures.
- When a path, command, workflow, UI label, or supported platform changes, update every affected guide and script in the same change.
