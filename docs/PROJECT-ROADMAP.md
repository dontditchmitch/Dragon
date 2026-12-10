# Dragon — Master Project Roadmap

This roadmap consolidates the repository's existing design and implementation documents. It separates documented foundations from work still required. A checkbox is not complete until acceptance evidence is recorded against the relevant commit, PR, and platform test.

Source documents: docs/0.4.1-STATUS.md; docs/FILE-STRUCTURE-PLAN.md; docs/DRAGON-LLM-ROADMAP.md; docs/DATASET-PREPARATION.md; docs/INSTRUCTION-TUNING.md; docs/LOCAL-MODEL-ACTIVATION.md; docs/DISTRIBUTED-COORDINATION.md; docs/SECURE-PEER-PROTOCOL.md; docs/NOISE-IDENTITY-BINDING.md; docs/UPDATER-BOOTSTRAP.md; docs/RELEASE-PUBLISHING.md; docs/DRAGON-CLOUD-SERVICES.md; docs/ENCRYPTED-BACKUP.md.

## Product direction and invariants

- Local-first, private desktop assistant; model inference and training run locally.
- CPU-only operation and conservative low-memory profile are primary constraints, including a 4 GB RAM target.
- No image/audio generation and no silent download or substitution of pretrained weights.
- Internet may be used for research, licensed dataset acquisition, and signed updates, but is not required for local inference or training.
- User datasets, checkpoints, databases, credentials, and machine-specific artifacts stay out of Git.
- Application permissions remain outside model authority; the model cannot grant itself OS privileges.
- Distributed instances coordinate through a Main Body. Updates currently target the Main Body only.
- Preserve backups, provenance, explicit approvals, rollback, and actionable diagnostics for risky operations.

## 0.4.1 — Assistant, data, training, migration, reliability

**Status: NOT READY. Phases A–D are partially implemented.** Package version remains 0.4.0 until all release gates pass. PR #36 is the active integration vehicle. This roadmap does not claim its latest archive has been pushed, compiled, or tested by CI.

### Phase A — Assistant, chat, and learning workflow

Documented foundations: persistent local conversation history; bounded inference worker; verified-checkpoint-only native model loading; no random-weight fallback; cancellation/progress primitives; personality prompt; imported-thread continuation; approval-gated learning proposals and export.

Remaining acceptance work:
- [ ] Demonstrate checkpoint-backed chat from a clean install with a verified active model.
- [ ] Demonstrate no-model, error, cancellation, queue rejection, and recovery states without phantom or blank messages.
- [ ] Verify conversation persistence, bounded UI history, and full SQLite history.
- [ ] Complete import → review/curation → explicit approval → instruction dataset preparation in the UI.
- [ ] Verify provenance and private-data authorization; no training without explicit approval.
- [ ] Audit all Assistant controls and failure, empty, and loading states.

Evidence: reproducible Windows/Linux walkthroughs, worker/history/error tests, and active-model artifact fingerprints.

### Phase B — Importers and dataset preparation

Documented foundations: TXT/Markdown intake; incremental CSV/TSV parsing; JSON/JSONL; common Alpaca, OpenAI role/content, ShareGPT, and Hugging Face conversation shapes; Dexie/personality integration; field mapping; provenance/privacy approval; staged split publication; size, record, traversal, and depth limits.

Remaining acceptance work:
- [ ] Build real-world fixtures for JSON, JSONL, Alpaca, OpenAI, ShareGPT, Hugging Face, Dexie, character cards/summaries, manual mappings, TXT, Markdown, CSV, and TSV.
- [ ] Verify malformed records produce actionable errors without crashing.
- [ ] Audit routing, content detection, mapping, preview, import, deduplication, split isolation, manifest generation, and rollback.
- [ ] Measure peak memory for every importer and preparation path on low-memory hardware. Do not claim constant-memory while previews, split records, or indexes remain resident.
- [ ] Reproduce and fix the reported Windows drag/drop process crash at its root cause.
- [ ] Test file picker and drag/drop independently on Windows and supported Linux.
- [ ] Verify symlink handling, traversal limits, cancellation, panic reporting, and failed-publication recovery.

Evidence: fixture report, memory measurements, Windows crash reproduction/regression, Linux import run, and privacy/provenance assertions.

### Phase C — Model Workshop, UI, source structure

Documented foundations: unified Model Workshop with Data, Training, and Model tabs; focused UI modules for dashboard, assistant, pages, workshop data, and workshop training; source ownership groups under core, storage, network, updates, assistant, intelligence, and UI.

Remaining acceptance work:
- [ ] Audit every visible Workshop control: it works, is explicitly disabled with an explanation, or is removed.
- [ ] Verify the five-stage flow: choose data → prepare/verify → configure → train/monitor → evaluate/promote.
- [ ] Verify progress, empty, busy, error, cancellation, pause/resume, restart/recovery, and completed-candidate states.
- [ ] Test resizing, narrow windows, long paths/names, keyboard interaction, tooltips, and no overlap/clipping.
- [ ] Finish presentation/service/data separation; moving methods alone is not sufficient.
- [ ] Remove redundant state, duplicate path construction/workflows, and stale navigation.
- [ ] Keep the file-structure plan synchronized with actual module ownership.

Evidence: control-by-control audit, Windows/Linux UI walkthroughs at multiple sizes, updated module map.

### Phase D — Training lifecycle, model integrity, migration, reliability

Documented foundations: byte-level BPE/tokenizer; CPU Transformer forward/backward and optimizer; disk-backed token corpus and resumable runner; checkpoint manifests and backup recovery; held-out evaluation; explicit candidate promotion; rollback artifacts; AppPaths and DRAGON_HOME; staged hash-verified runtime migration; diagnostics and backup foundations.

Remaining acceptance work:
- [ ] Demonstrate pretraining end to end: dataset → manifest → tokenizer → token corpus → training → checkpoint → held-out evaluation → candidate → explicit promotion → active inference.
- [ ] Demonstrate SFT separately: approved instruction corpus → deterministic source-isolated splits → SFT → checkpoint/resume → held-out evaluation → candidate → explicit promotion.
- [ ] Verify terminal stop, safe pause/resume, cancellation between optimizer steps, truthful progress, and errors.
- [ ] Compare deterministic resumed training with uninterrupted training, including weights, optimizer moments, and exact progress cursor.
- [ ] Verify checkpoint corruption, backup fallback, provenance, manifest/tokenizer/corpus fingerprints, promotion rejection, active-model preservation, and rollback.
- [ ] Complete migration for SQLite, backups, cache, imports, datasets, models, personality profiles, and logs. Retain sources and never overwrite conflicts.
- [ ] Test fresh and existing 0.4.0 installs, portable mode, populated legacy directories, WAL state, malformed markers, interruption at every migration boundary, restart/resume, rollback, and idempotence.
- [ ] Verify migrated model/tokenizer/checkpoint compatibility before migration completion.
- [ ] Complete actionable diagnostics, backup/restore workflows, versioned migrations, and recovery guidance.
- [ ] Run exact-head Rust formatting, compilation, unit/integration tests, and CI on Windows and Ubuntu/Linux.
- [ ] Validate CPU-only and 4 GB RAM behavior on representative hardware.

Evidence: lifecycle walkthroughs, deterministic resume/recovery tests, migration interruption matrix, exact-SHA CI, low-memory measurements.

### 0.4.1 release gate

- [ ] Phases A–D have evidence-backed completion.
- [ ] Exact PR head SHA recorded; Windows and Ubuntu/Linux CI green for that SHA.
- [ ] Cargo fmt/check/test and release builds pass on supported platforms.
- [ ] Beta checklist completed and known limitations documented.
- [ ] Fresh-install and upgrade/migration tests pass; backup and rollback verified.
- [ ] Release artifacts and docs agree on version; only then change package version from 0.4.0 to 0.4.1.
- [ ] User reviews and approves; do not merge or publish automatically.

## 0.5.x — Model quality and assistant behavior

Based on the from-scratch LLM and instruction-tuning plans; schedule after 0.4.1 gates.
- [ ] Establish a documented, legally usable starter pretraining corpus and reproducible baseline.
- [ ] Improve filtering, quality, provenance, license/language metadata, deduplication, split-leakage prevention, and safety screening.
- [ ] Complete separately versioned supervised instruction fine-tuning using Dragon-owned weights.
- [ ] Train turn structure, response formatting, tool-call syntax, refusal behavior, uncertainty, and concise responses.
- [ ] Add held-out instruction-following, factuality, basic reasoning, and tool-use evaluations.
- [ ] Improve tokenizer/training throughput within low-memory constraints.
- [ ] Add memory and remaining-time telemetry; assess quality beyond training loss.
- [ ] Improve inference with streaming output, KV cache, sampling, EOS/stop-token semantics, and weights-only checkpoint loading.
- [ ] Benchmark startup, CPU latency, peak memory, and artifact size on Windows/Linux.
- [ ] Quantize only after comparison with full-precision reference outputs.

## 0.6.x — Distributed Main Body and secure peer network

Based on distributed coordination, secure peer protocol, and Noise identity-binding designs.
- [ ] Finalize Main Body election/ownership and safe restart behavior.
- [ ] Define discovery, pairing, authentication, trust storage, revocation, and identity lifecycle.
- [ ] Implement authenticated encrypted peer sessions; bind cryptographic identity to stable Dragon device identity.
- [ ] Handle replay, downgrade, unknown peers, key rotation, re-pairing, device loss, and Main Body handoff.
- [ ] Synchronize approved memory/state across trusted instances with conflict handling and integrity checks.
- [ ] Transfer/recover authoritative state safely when Main Body changes.
- [ ] Keep updates Main-Body-only until rollout and quorum safety are proven.
- [ ] Test partitions, simultaneous startup, leader loss, reconnect, stale peer records, duplicate identities, and adversarial protocol cases.

## 0.7.x — Backup, update distribution, recovery

Based on encrypted backup, updater bootstrap, release publishing, and cloud-services designs.
- [ ] Complete encrypted backup UX: explicit passphrase, staged restore, integrity validation, confirmation, and restore only while Dragon is stopped.
- [ ] Keep identity, config, logs, cache, and private keys out of backup bundles unless separately approved.
- [ ] Add optional cloud transport behind a replaceable storage abstraction; local backup must work offline.
- [ ] Complete signed manifests/packages, platform/version checks, signature/hash verification, and signing-key rotation/revocation.
- [ ] Use independent updater so Dragon closes before installation.
- [ ] Back up before updates; stage, verify, report progress/failure, rollback, and support offline/manual updates.
- [ ] Stable/testing channels and configurable check/approval policies.
- [ ] Main Body-only rollout initially; staged replica rollout only after quorum safety.
- [ ] Publish Windows/Linux artifacts and manifests; keep signing private keys out of Git/client packages.
- [ ] Test interrupted downloads, invalid signatures, corrupt packages, disk exhaustion, failed startup, rollback, and offline recovery.

## 0.8.x — Optional cloud services and disaster recovery

Based on Dragon Cloud Services design; optional and subordinate to local-first operation.
- [ ] Define cloud security boundaries and least-privilege credentials.
- [ ] Implement client-side encrypted backup upload/download through replaceable storage providers.
- [ ] Add Main Body/replica disaster-recovery procedures and restore validation.
- [ ] Document retention, deletion, provider/account failure, key custody, and portability.
- [ ] Ensure cloud services do not receive plaintext private conversations/model artifacts absent a separately approved design.
- [ ] Keep Dragon fully usable without cloud connectivity.

## 1.0 — Stable release and maintenance

- [ ] Prior release gates satisfied and versioned.
- [ ] Supported-platform matrix, install/upgrade/uninstall docs, reproducible release builds.
- [ ] Security review of peer protocol, updater, backup/restore, local data handling, and model/tool boundaries.
- [ ] Performance/memory budgets published and measured on minimum supported hardware.
- [ ] Recovery, migration, rollback, and disaster-recovery drills documented.
- [ ] Public changelog, known limitations, support/bug-report process, release provenance.
- [ ] No critical/high-severity open release blockers.

## Cross-version engineering rules

- Keep code, tests, docs, and schemas in Git; keep user data, datasets, checkpoints, credentials, and machine artifacts out.
- Every migration is staged, integrity-checked, idempotent, conflict-safe, interruption-tested, and rollback-aware.
- Every model candidate is reproducible from provenance and verified artifacts; activation is explicit and rollback preserves the prior model.
- Risky operations preserve recoverable state and produce actionable diagnostics.
- CI evidence must match the exact commit SHA; older green runs do not validate newer source.
- Update this roadmap and detailed design docs when scope/status changes. Record evidence, not optimistic estimates.

## Detailed source documents

- [0.4.1 implementation status](0.4.1-STATUS.md)
- [File-system restructuring plan](FILE-STRUCTURE-PLAN.md)
- [From-scratch LLM roadmap](DRAGON-LLM-ROADMAP.md)
- [Dataset preparation](DATASET-PREPARATION.md)
- [Instruction tuning](INSTRUCTION-TUNING.md)
- [Local model activation](LOCAL-MODEL-ACTIVATION.md)
- [Distributed coordination](DISTRIBUTED-COORDINATION.md)
- [Secure peer protocol](SECURE-PEER-PROTOCOL.md)
- [Noise identity binding](NOISE-IDENTITY-BINDING.md)
- [Updater bootstrap](UPDATER-BOOTSTRAP.md)
- [Signed release publishing](RELEASE-PUBLISHING.md)
- [Cloud services](DRAGON-CLOUD-SERVICES.md)
- [Encrypted backup](ENCRYPTED-BACKUP.md)
