# Dragon Beta Test Checklist

## Before testing
- Use Windows 10/11 x64 for the first pass.
- Install Git and the stable Rust toolchain.
- Close Dragon before running a test backup.
- Keep a separate copy of important Dragon data.
- Inspect the repository before running scripts.

## Windows one-command test
Run PowerShell from the repository folder:

\`\`\`powershell
Set-ExecutionPolicy -Scope Process Bypass
.\beta-test.ps1
\`\`\`

The script backs up the standard per-user Dragon data folder when present, runs cargo check, cargo test, and a release build, then launches only if all succeed. Backups in \`test-backups/\` may contain private data; never upload them.

## Functional checks
- [ ] App opens and remains responsive.
- [ ] Overview and every navigation page open.
- [ ] No overlapping or misaligned UI elements.
- [ ] Health page opens and diagnostics are visible.
- [ ] Backup behavior completes without errors.
- [ ] Network page starts discovery and reports status.
- [ ] Identity persists after restart.
- [ ] Logs contain no unexpected errors.

## Expected limitations
Assistant inference/chat, agent execution, authenticated pairing, encrypted transport, Main Body consensus/election, shared memory replication, and automatic update installation are not implemented. Most product pages remain placeholders. LAN discovery is unauthenticated.

## Diagnostic report
Run \`Collect-Dragon-Diagnostics.ps1\`. It excludes databases, identity files, configuration, and private keys. It asks before including logs; logs may contain private text. Inspect the ZIP before sharing. Never send passwords, tokens, keys, databases, or personal documents.

## Bug report
Include steps, expected behavior, actual behavior, exact error text, and a screenshot for visual issues. Include diagnostics only after reviewing the ZIP.

## Restore
Close Dragon first. Backups are in \`test-backups/\`. Make another copy of current data before manually restoring. Never overwrite live data while Dragon runs.
