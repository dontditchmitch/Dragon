# Dragon Beta Testing

Included:
- \`beta-test.ps1\`: Windows backup, check, test, release build, then launch.
- \`beta-test.sh\`: Linux equivalent.
- \`Collect-Dragon-Diagnostics.ps1\`: local diagnostic ZIP collector.
- \`BETA-TEST-CHECKLIST.md\`: functional test plan.

Scripts do not upload anything. Diagnostic logs are included only after an explicit prompt; review the archive before sharing.

Windows:
\`\`\`powershell
Set-ExecutionPolicy -Scope Process Bypass
.\beta-test.ps1
\`\`\`

Linux:
\`\`\`bash
chmod +x beta-test.sh
./beta-test.sh
\`\`\`
