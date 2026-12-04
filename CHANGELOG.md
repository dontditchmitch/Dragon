# Changelog

## Unreleased
- Assistant foundation: the Assistant page now has a working conversation view and message box. There is still no language model; sending a message reports that none is configured.
- Add `LanguageModel`, a model-agnostic generation interface, and one inference worker fed by a bounded queue (depth 4) so a slow model cannot build a backlog. A backend that panics fails that request instead of killing the worker.
- Persist conversations and messages in SQLite. Messages are insert-only, keyed by UUID and tagged with the writing installation, so histories can later be merged across installations as a union.
- Trim history to a character budget before each request, and format prompts as ChatML with forged control tokens in message text neutralized. The budget and token limit are fixed placeholders until they are derived from the model and hardware.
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

## 0.2.8 — Authenticated Peer Foundation
- Harden concurrent identity-key creation and trust-registry updates.
- Generate and persist a unique Ed25519 signing key for each installation, separate from the shared Dragon identity.
- Add explicit fingerprint-confirmed peer approval and revocation primitives.
- Discovery remains untrusted. No network pairing handshake or encrypted transport is claimed in this release.
