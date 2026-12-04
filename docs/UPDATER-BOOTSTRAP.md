Build and install dragon-updater beside the Dragon application executable. The updater is a separate binary and must not be replaced by application self-updates.

Dragon must first verify the signed release manifest and SHA-256 package, then stage the verified platform executable in the same directory as the installed executable. Launch:

    dragon-updater --apply <pid> <installed> <staged> <rollback>

Dragon must then exit cleanly. The updater waits for process exit, preserves the previous executable, activates the staged executable, and launches it. If the new process exits during the initial eight-second startup window, the updater restores and restarts the previous executable.

The updater does not accept URLs, download files, or verify signatures. Those remain Dragon's responsibility. Never pass an unverified staged file.

Health-check limitation: this initial bootstrap detects immediate startup failure only. A Dragon startup acknowledgement is still needed before declaring an update healthy or deleting the rollback executable. The rollback image is deliberately retained.
