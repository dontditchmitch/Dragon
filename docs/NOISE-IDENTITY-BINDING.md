# Noise Handshake Identity Binding Decision

Status: implementation design; not yet implemented.

## Decision

Use the Noise XX handshake with the suite:

`Noise_XX_25519_ChaChaPoly_BLAKE2s`

Use the `snow` crate as the Noise framework implementation. It is a pure-Rust implementation, but its maintainers explicitly state it has not received a formal security audit. Pin the selected crate version in Cargo.lock and review dependency/MSRV changes before adoption.

Do not convert or reuse Dragon's Ed25519 signing seed as an X25519 private key. Each installation generates a separate, random X25519 Noise static key pair. The Noise static private key is installation-local, protected like the Ed25519 private key, never synchronized, and never included in backups shared with another installation. Its public key is authenticated by the Ed25519 identity after the Noise handshake.

## Authentication state machine

A Noise handshake alone is not an authenticated Dragon peer session. Treat the completed Noise transport as **provisional** and do not expose application services until both identity proofs have been verified.

1. The two peers exchange bounded Noise XX handshake messages over a reliable byte stream. Each message is length-prefixed and has a strict maximum size. The implementation rejects zero-length, oversized, truncated, and trailing/invalid handshake data.
2. Each side completes the Noise XX handshake and obtains the final Noise handshake hash. The hash commits to the handshake transcript, including both ephemeral keys and both Noise static public keys.
3. Both sides construct exactly the same canonical context using a versioned, length-delimited encoding (never ad-hoc JSON/TOML serialization):
   - domain separator: `dragon-peer-auth-v1`
   - protocol version and selected Noise suite
   - Dragon UUID
   - initiator installation UUID and responder installation UUID
   - initiator Ed25519 public key and responder Ed25519 public key
   - negotiated capability set in canonical sorted order
   - final Noise handshake hash
4. Each side signs a role-separated message with its existing Ed25519 identity key:
   - `dragon-peer-auth-v1/initiator` || canonical_context
   - `dragon-peer-auth-v1/responder` || canonical_context
5. Exchange these two signatures inside the provisional encrypted Noise transport. Verify each signature against the exact Ed25519 public key already pinned in the local trust registry. Verify Dragon UUID, installation IDs, expected remote identity, role ordering, protocol version, suite, and capabilities before accepting.
6. Both sides derive a short authentication string from the final handshake hash and canonical context. Display it for user comparison during pairing. A matching string is a user-facing confirmation aid; it does not replace signature verification.
7. Only after the remote signature is valid and the local user has approved the pending pairing may the peer be persisted as trusted and the session transition to **Authenticated**. Until then, no application message, task, file, or privileged service is available.

This construction binds the Noise static keys to the pinned Ed25519 identities because the final handshake hash commits to the Noise static keys and each Ed25519 signature authenticates that hash together with the complete Dragon/peer context. Role-specific signatures prevent reflection between initiator and responder.

## Trust and lifecycle rules

- Discovery is only an address locator. Never take the Ed25519 identity or Noise key from a beacon as authenticated.
- Pairing is bilateral: each installation independently approves the pending remote identity and persists its own pin only after successful authentication and confirmation.
- A first-time pairing must compare the full Ed25519 fingerprint through a trusted out-of-band channel or equivalent explicit user confirmation. The short authentication string compares the live handshake.
- Existing pinned keys must match exactly. A changed Ed25519 key or Noise static key is a security event; require explicit re-pairing/key replacement.
- Fresh Noise ephemeral keys are required for every handshake. Never reuse handshake state or transport cipher state.
- Revocation blocks new handshakes immediately and closes any active session associated with the revoked installation.
- Capability negotiation is authenticated by inclusion in the canonical context. Authorization is still checked separately for every application operation.
- All parsing and cryptographic failures fail closed. Do not log signatures, private keys, session keys, or sensitive plaintext.

## Required tests before network integration

- Two-party XX handshake and encrypted bidirectional transport round-trip.
- Identity-signature verification for both roles.
- Reject a wrong Dragon UUID, installation UUID, pinned Ed25519 key, signature, role, suite, or capability set.
- Reject changed Noise static key under the same pinned Ed25519 identity unless explicit replacement was approved.
- Reject altered context, altered handshake hash, replayed signatures from a prior handshake, and initiator/responder reflection.
- Reject malformed, truncated, zero-length, and oversized frames.
- Verify no application data is accepted before both identity proofs and pairing approvals complete.
- Verify revocation closes an established session and prevents reconnect.
- Windows/Linux interoperability and restart/reconnect tests.

## Dependency note

Snow 0.10.0 requires Rust 1.85 and uses getrandom 0.3 in its default crypto resolver. Dragon currently has a direct getrandom 0.2 dependency. Cargo can resolve both major-minor lines side by side, but this must be verified in the lockfile and on both CI platforms. Do not raise Dragon's documented toolchain requirement implicitly; record any intentional MSRV change.
