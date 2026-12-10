# Dragon 0.4.1 file-system restructuring plan

**Status: planned, not yet implemented.** This document defines the 0.4.1 target and migration acceptance criteria. The current repository remains in its existing layout until each migration phase is implemented and verified.

## Goals

- Make ownership boundaries obvious and reduce duplicated/overlapping modules.
- Keep the desktop shell thin; separate UI composition from domain logic.
- Separate application code, tests, scripts, documentation, and machine-local runtime data.
- Keep imported user data, credentials, databases, logs, caches, datasets, and model weights out of the source tree and Git.
- Preserve existing installations through an idempotent, recoverable migration.
- Avoid gratuitous abstractions or a large rewrite: move one coherent subsystem at a time and keep behavior unchanged.

## Target source layout

The exact module names may be adjusted to fit the Rust module graph, but ownership should follow this shape:

```text
.
├── Cargo.toml
├── Cargo.lock
├── build.rs
├── src/
│   ├── main.rs                 # startup composition and process entry point
│   ├── app/                    # eframe shell, navigation, focused pages/widgets
│   ├── assistant/              # chat orchestration, conversation UX, model worker
│   ├── core/                   # identity, configuration, hardware, diagnostics
│   ├── storage/                # SQLite repositories, migrations, backup contracts
│   ├── network/                # discovery, framing, peer security, coordination
│   ├── intelligence/
│   │   ├── data/               # import, parsing, provenance, preparation
│   │   ├── tokenizer/          # tokenizer and token-corpus artifacts
│   │   ├── model/              # config, tensors, transformer, autograd, inference
│   │   ├── training/           # pretraining, SFT, runners, profiles, controls
│   │   └── checkpoint/         # checkpoint format, integrity, promotion/rollback
│   ├── updates/                # manifest verification, cache, updater workflow
│   └── bin/                    # independent helper executables
├── tests/                      # cross-module and end-to-end regression tests
├── test-fixtures/              # small synthetic, non-private fixtures only
├── scripts/                    # build, test, diagnostics, release tooling
└── docs/                       # user, developer, architecture, security, release docs
```

Rust's module layout can use nested `mod.rs` or `module.rs` files consistently; do not mix styles without a reason. Keep `main.rs` limited to initialization, dependency wiring, and desktop launch. The UI's page files should own presentation only; data access and model/training behavior remain in services.

## Target runtime data layout

Runtime paths are rooted in one resolved application data directory. Portable mode may select a directory beside the executable; normal mode uses the platform's per-user application-data location. The same logical layout applies in both modes:

```text
<dragon-data>/
├── config/                     # settings and per-installation identity
├── database/                   # SQLite database and WAL/SHM files
├── logs/                       # rotating application and diagnostic logs
├── backups/                    # verified local recovery snapshots
├── cache/                      # disposable downloads and derived cache
├── imports/                    # original user-selected source files (opt-in copy)
├── datasets/
│   ├── prepared/               # approved, provenance-tracked datasets
│   └── tokenized/              # disk-backed token corpora
└── models/
    ├── runs/                   # resumable pretraining/SFT run state
    ├── candidates/             # evaluated but not active checkpoints
    ├── active/                 # one verified active artifact set
    └── rollback/               # prior known-good artifact sets
```

This is a logical contract, not a claim that every directory or workflow exists today. The implementation must keep paths centralized in the application path resolver; individual UI pages and training modules must not invent their own relative paths.

## Migration contract

1. **Inventory:** enumerate current paths from the existing path resolver and all hard-coded consumers before changing anything. Record a migration schema version.
2. **Plan:** determine source and destination for each data class. Do not migrate caches that can be safely rebuilt unless needed for continuity.
3. **Stage:** copy to a temporary destination on the same volume where possible. Do not remove or mutate the source.
4. **Verify:** compare file sizes and SHA-256 hashes; run SQLite integrity checks and validate model/checkpoint manifests and tokenizer fingerprints.
5. **Commit:** atomically write the new layout marker/path version only after all required data has passed verification. Preserve the original data until a later successful startup and explicit retention period.
6. **Recover:** on interruption, detect the incomplete staging state, resume safely or continue using the original layout. Never treat a partial copy as authoritative.
7. **Rollback:** provide a documented recovery route that switches back to the preserved original paths without deleting either copy.
8. **Repeatability:** rerunning the migration must be safe and must not duplicate, truncate, or overwrite valid user data.

If the destination already contains data, compare and reconcile rather than overwrite. Any ambiguous conflict must be reported for user action. Private data must not be uploaded or included in diagnostics by default.

## Documentation organization

- `docs/README.md` is the canonical documentation index.
- Keep user-facing build/import/chat instructions separate from developer architecture and security contracts.
- Mark historical milestone designs as historical; they must not be mistaken for current implementation status.
- Keep the changelog factual and distinguish implemented behavior from planned work.
- Update all path references, PowerShell and shell scripts, `.gitignore`, tests, and troubleshooting guides whenever a path changes.

## Phased implementation within 0.4.1

- **Phase A — map and guard:** inventory current paths, add path/migration tests, centralize path ownership, and publish the documentation index (this planning/documentation slice).
- **Phase B — code ownership:** move modules by subsystem with no behavior changes; compile and test after each coherent group.
- **Phase C — UI split:** decompose the large application UI into shell, navigation, and focused page modules while preserving layout and behavior.
- **Phase D — runtime layout:** implement the new directory resolver and schema-versioned, verified migration with interruption/rollback tests.
- **Phase E — cleanup:** remove obsolete paths and compatibility code only after migration tests and existing-install verification pass; update scripts and every document.

No phase is complete merely because files were renamed or the compiler passes. Existing-install migration and data preservation are release blockers.

## Acceptance checklist

- [ ] A checked-in source tree matches the responsibility-based ownership model.
- [ ] UI shell/pages and service/data layers have clear boundaries.
- [ ] No duplicate or stale module paths remain; all references and build scripts are updated.
- [ ] Runtime paths are centralized and documented for portable and per-user modes.
- [ ] Existing 0.4.0 data migrates idempotently and safely to the new layout.
- [ ] Interrupted migration and restart recover without data loss.
- [ ] Hash, SQLite integrity, and model artifact verification pass before path switch.
- [ ] Rollback preserves both original and migrated data until confirmed safe.
- [ ] Windows and Linux CI plus existing-install runtime checks pass.
- [ ] README, docs index, changelog, beta/testing guides, diagnostics, and all path-specific docs agree with the delivered layout.
