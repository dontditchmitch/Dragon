# Secure Peer Communication — 0.2.9 Design

## Status

This document is the implementation contract for the next peer-security milestone. Dragon 0.2.8 provides persistent per-installation Ed25519 identity keys and a local explicit trust registry. It does **not** provide an authenticated network handshake, encrypted sessions, or secure pairing over the network.

Do not expose peer application services or accept commands based on discovery beacons or a trust-registry entry alone.

## Goals

1. Pair two installations of the same Dragon identity only after an explicit user action on both sides.
2. Authenticate each installation against its pinned Ed25519 public key.
3. Establish forward-secret, mutually authenticated encrypted sessions.
4. Reject replayed, malformed, oversized, downgraded, and cross-Dragon handshakes.
5. Make revocation effective for new sessions and define how active sessions are closed.
6. Keep LAN discovery as an untrusted locator only.
7. Preserve offline operation and never require a cloud service.

## Non-goals for 0.2.9

- Main Body election, consensus, quorum, or shared-memory replication.
- Automatic trust based on matching Dragon IDs, hostnames, IP addresses, or discovery.
- Public-internet exposure, relay services, or NAT traversal.
- Peer file serving, remote shell, arbitrary command execution, or distributed updates.
- Silent pairing or trust-on-first-use.

## Cryptographic protocol direction

Use a reviewed Noise protocol implementation rather than designing a bespoke encryption handshake. The implementation must select and pin one supported Noise suite, use fresh cryptographically secure ephemeral keys per session, and bind the handshake to a canonical Dragon context.

The existing Ed25519 signing key is an identity/signature key. Do not reinterpret or reuse its raw bytes as an X25519/Noise static-DH key. Dragon's detailed identity-binding construction is specified in [NOISE-IDENTITY-BINDING.md](NOISE-IDENTITY-BINDING.md): complete Noise XX, then require both peers to sign the final handshake hash plus a canonical, role-separated Dragon context inside the provisional encrypted channel. No application service is available until both signatures and both pairing approvals have succeeded.

The authenticated context must include at minimum:

- Protocol name and version.
- Shared Dragon UUID.
- Both installation UUIDs, with initiator/responder roles unambiguous.
- Both Ed25519 public keys.
- Negotiated transport/service capabilities.
- Fresh handshake transcript and nonces.

A session is accepted only after the transcript proves possession of the private key corresponding to the pinned Ed25519 public key and both sides agree on the same context. Do not trust fields supplied only by a discovery beacon.

## Pairing flow

1. Discovery displays a candidate installation as **untrusted**.
2. The initiating user selects Pair. The UI shows the remote hostname, Dragon UUID, installation UUID, and full fingerprint.
3. The receiving installation displays a pending request with the initiator's details. It must require explicit approval.
4. Both installations perform the authenticated encrypted handshake.
5. Both users compare/confirm a short authentication string derived from the completed transcript, or use an equivalent authenticated out-of-band confirmation. A fingerprint copied from the same unauthenticated channel is not sufficient by itself.
6. Each installation persists the other installation's Ed25519 identity only after all checks and user confirmation succeed.
7. The UI reports **Paired / encrypted session active** only after the session is established. Failed, pending, and merely discovered peers must have distinct states.

Pairing must expire, be cancellable, and be rate-limited. A rejected or expired request must not create a trust record.

## Session and transport requirements

- Use a bounded, length-prefixed frame format with strict maximum frame sizes.
- Authenticate every session before exposing application-level services.
- Use Noise transport encryption with independent send/receive cipher states and monotonic transport nonces managed by the protocol library.
- Close sessions on authentication failure, protocol violation, revocation, or Dragon identity mismatch.
- Apply connection, handshake, and per-peer resource limits.
- Never log private keys, session keys, plaintext secrets, or full sensitive payloads.
- Treat hostname, address, and discovery metadata as untrusted display/routing hints.
- Do not permit a peer to request privileged actions merely because it is paired; authorization must be capability-based and separately enforced.

## Trust storage requirements

- Private identity keys remain per-installation, excluded from Git, and never copied during peer synchronization or backup replication.
- Trust records are keyed by installation UUID and contain the exact pinned Ed25519 public key, approval time, and schema version.
- A changed key for an existing installation UUID is a security event. Require an explicit re-pair/replacement flow; never silently overwrite the pin.
- Revocation must prevent new handshakes immediately and terminate active sessions.
- Registry writes must be crash-safe, resistant to concurrent writers, and tested on Windows and Unix.
- On malformed or unsupported trust data, fail closed and preserve the original file for recovery.

## Threat model and acceptance tests

Tests must cover:

- Wrong Dragon UUID, installation UUID, or pinned public key.
- Invalid Ed25519 signatures and invalid Noise static-key binding.
- Replay of old handshake messages and authentication strings.
- Handshake transcript alteration and protocol downgrade.
- Duplicate installation IDs and changed public keys.
- Expired, rejected, and cancelled pairing requests.
- Concurrent pairing attempts and connection floods.
- Oversized frames, truncated frames, invalid lengths, and malformed messages.
- Revocation during an active session.
- Restart and reconnect using persisted trust.
- Windows and Linux interoperability, including key-file and trust-registry behavior.

## Release gate

0.2.9 must not be labeled secure peer communication until the authenticated handshake, encrypted transport, explicit bilateral approval UI, trust persistence, revocation behavior, and Windows/Linux test matrix are implemented and passing. CI compilation alone is not sufficient; include protocol tests and a manual two-installation LAN test checklist.

Until then, the Network page and documentation must continue to state clearly that discovery is unauthenticated and no encrypted peer session is active.
