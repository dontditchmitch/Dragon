# Dragon beta testing

Use this guide for a local, reviewable validation run. The current release gate and known gaps are in [0.4.1 status](docs/0.4.1-STATUS.md); the complete documentation map is [docs/README.md](docs/README.md).

## Included scripts

- `beta-test.ps1`: Windows backup, check, test, release build, then launch.
- `beta-test.sh`: Linux equivalent.
- `build-and-launch.ps1` / `build-and-launch.sh`: build and launch after a successful build.
- `Collect-Dragon-Diagnostics.ps1`: local diagnostic ZIP collector.
- `BETA-TEST-CHECKLIST.md`: manual functional checklist.

Scripts do not upload data. Diagnostic logs are included only after an explicit prompt; review the archive before sharing. Backups and logs may contain private content and must not be committed or shared without inspection.

## Windows

Run from the repository folder:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\beta-test.ps1
```

This uses a process-scoped execution-policy bypass for this invocation only; it does not change the machine or user policy permanently.

## Linux

```bash
chmod +x beta-test.sh
./beta-test.sh
```

## Before reporting results

Record the commit SHA, operating system, exact commands, pass/fail outcome, and any relevant diagnostics. CI compilation is not proof of UI runtime behavior, data migration safety, low-memory behavior, or a complete model-training workflow. Follow the current 0.4.1 checklist rather than relying on historical expectations in older release notes.
