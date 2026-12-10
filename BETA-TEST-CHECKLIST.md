# Dragon 0.4.1 beta test checklist

**Release status:** 0.4.1 is unreleased. Do not treat this checklist as passed until each item has been exercised on the stated platform. See [0.4.1 status](docs/0.4.1-STATUS.md) and [file-system restructuring plan](docs/FILE-STRUCTURE-PLAN.md).

## Before testing

- [ ] Record the exact commit SHA and operating system/version.
- [ ] Use Windows 10/11 x64 and/or a supported Linux x86_64 environment.
- [ ] Install Git and the stable Rust toolchain.
- [ ] Close Dragon before making a manual backup.
- [ ] Keep a separate copy of important Dragon data.
- [ ] Inspect scripts before running them; never test migration against the only copy of valuable data.

## Automated checks

Windows:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\beta-test.ps1
```

Linux:

```bash
chmod +x beta-test.sh
./beta-test.sh
```

Record `cargo check`, `cargo test`, release-build, and launch outcomes separately. A passing compile/test run does not establish that drag/drop, UI layout, training, inference, or migration works at runtime.

## Application and UI

- [ ] App opens and remains responsive.
- [ ] Assistant conversation history loads and persists.
- [ ] With no verified active checkpoint, Assistant clearly reports model unavailability; it does not use random weights as a fake assistant.
- [ ] With a verified checkpoint, prompt/response, cancellation, and worker error recovery work.
- [ ] Model Workshop navigation and every visible control perform the indicated action or are clearly disabled/unavailable.
- [ ] Window resizing, narrow layouts, long filenames, progress, and error states remain readable without overlap or clipping.
- [ ] Diagnostics are actionable and do not expose secrets.

## Data and training

- [ ] Test text, Markdown, CSV, TSV, JSON, JSONL, Dexie, and supported instruction/conversation formats.
- [ ] Preview, mapping, malformed-record reporting, provenance, and privacy authorization behave correctly.
- [ ] Importing a file does not automatically start training or modify model weights.
- [ ] Large-file processing stays within the documented memory limits; do not claim bounded memory unless measured and covered by regression tests.
- [ ] Training updates weights, reports progress, and supports safe pause/resume/stop/checkpoint recovery.
- [ ] Held-out evaluation is required before explicit candidate promotion.
- [ ] Candidate activation and rollback preserve the previous active checkpoint.
- [ ] Approved chat examples enter a review queue before subsequent training.

## File-system migration (release blocker)

- [ ] Test a fresh installation and an existing 0.4.0 installation.
- [ ] Verify portable mode and standard per-user data paths.
- [ ] Verify every file copy using the migration integrity checks and validate SQLite/model artifacts.
- [ ] Interrupt migration at each staging/switch boundary, restart, and confirm safe resume or rollback.
- [ ] Confirm original data is retained until the new layout has passed verification and startup checks.
- [ ] Confirm migration is idempotent and does not overwrite conflicting destination data.
- [ ] Confirm databases, conversations, credentials, datasets, checkpoints, logs, and backups remain local and are not committed.

## Windows and Linux runtime

- [ ] Exercise Windows file drag/drop and file-picker imports (not only parser unit tests).
- [ ] Exercise Linux launch and data import if Linux remains supported.
- [ ] Test CPU-only safe profile and the documented 4 GB RAM constraints on representative hardware.
- [ ] Confirm PowerShell build-and-launch works without a persistent execution-policy change.

## Diagnostics and bug reports

Run `Collect-Dragon-Diagnostics.ps1` on Windows when useful. It excludes databases, identity files, configuration, and private keys, and asks before including logs. Review the archive before sharing; logs can still contain private text. Never send passwords, tokens, keys, databases, or personal documents.

A useful report includes exact reproduction steps, expected/actual behavior, commit SHA, OS, error text, and a screenshot for visual issues. Include diagnostics only after reviewing the archive.

## Restore and rollback

Close Dragon first. Preserve another copy of current data before manually restoring. Never overwrite a live database while Dragon is running. For 0.4.1 path migration, use the documented migration rollback procedure rather than manually deleting either the source or destination tree.
