## Unreleased
- Persist consensus term, same-term vote, and commit index in SQLite using atomic transactions; reject term/commit regression and double-vote updates.
- Add restart-persistence and hard-state invariant regression tests.

## Unreleased
- Add the 0.3.0 distributed-coordination safety state machine: configured membership, monotonic terms, one vote per term, log freshness, majority election, higher-term step-down, and quorum-gated monotonic commit indexes.
- Test one-, two-, and three-member election behavior, stale candidates, double voting, step-down, quorum commit, and commit regression.
- Keep automatic promotion disabled until authenticated transport and durable consensus state are integrated.

# Changelog

## Unreleased
- Add a persistent per-installation X25519 static key for future Noise XX sessions, generated from the OS CSPRNG and stored separately from the Ed25519 identity.
- Restrict the Noise private-key file to owner read/write on Unix; use exclusive creation, bounded concurrent-creation reads, and fail-closed integrity checks.
- Add persistence and malformed-key regression tests for the Noise static key.
- Bind the selected Noise XX cipher suite identifier into the canonical peer-authentication context to prevent suite/downgrade ambiguity.
- Add deterministic, length-delimited canonical peer session-context encoding with sorted capabilities and strict validation of protocol version, peer identities, capability bounds, and 32-byte handshake hash.
- Add role-separated Ed25519 session-context signing and verification helpers to prevent initiator/responder reflection; helpers are not yet wired to a Noise transport.
- Add bounded peer-stream framing with a four-byte big-endian length prefix, strict 64 KiB maximum, and rejection of empty, oversized, and truncated frames. Framing is not encryption or authentication and is gated for use inside authenticated sessions only.
- Specify a concrete Noise XX identity-binding state machine: complete the encrypted handshake, then require role-separated Ed25519 signatures over the final Noise transcript hash and canonical Dragon context before a session is authenticated.
- Define fail-closed pairing gates, key separation, replay/reflection protections, and the required transport acceptance tests.
- Serialize trust-registry approval and revocation transactions with an OS-backed file lock that is released automatically when a process exits.
- Add a concurrent-approval regression test proving updates from multiple processes/threads are not lost.
- Retry bounded incomplete reads when another process is creating the installation key; fail closed if the key is not complete within two seconds.
- Add a concurrent key-creation regression test proving simultaneous starters converge on one identity.
- Write trust-registry updates through unique, exclusively created temporary files.
- Flush temporary data before replacement and the containing directory on Unix.
- Use Windows replace-existing file semantics for repeated trust approvals and revocations.
- Restrict temporary registry files to owner read/write on Unix and clean up failed writes.
- Remove a newly created identity key file if writing it fails (for example on a full disk), so a partial key can no longer block every later start.
- Log, instead of failing, an error while pruning old backups after a new backup has completed and verified.
- Show the Cargo package version in the footer instead of a hard-coded string.

## 0.2.8 — Authenticated Peer Foundation
- Harden concurrent identity-key creation and trust-registry updates.
- Generate and persist a unique Ed25519 signing key for each installation, separate from the shared Dragon identity.
- Add explicit fingerprint-confirmed peer approval and revocation primitives.
- Discovery remains untrusted. No network pairing handshake or encrypted transport is claimed in this release.
