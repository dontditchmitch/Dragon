# Dragon 0.4.1 (in development)

Dragon 0.4.1 is an **unreleased development target**. This branch is still under active implementation and is not a stable release. Dragon is a portable, local-first Rust desktop assistant with a native CPU language-model research and training stack. The release gate and current verified/unfinished capabilities are tracked in [the 0.4.1 implementation status](docs/0.4.1-STATUS.md).

## Current capabilities

- Native desktop dashboard built with `eframe`/`egui`.
- Local configuration and per-installation identity.
- SQLite-backed memory/task/diagnostic storage.
- Startup diagnostics and crash-report logging.
- Automatic local database/configuration backups with integrity checking and retention.
- IPv4 UDP LAN discovery for installations sharing the same `dragon_id` (UDP port 45872), with live peer-count refresh, visible beacon-send errors, and stricter beacon validation.
- Ed25519-signed update manifest verification, SHA-256 package verification, target/channel checks, a local cache for verified artifacts, background update discovery, and explicit user-approved installation through the independent updater.
- A Windows/Linux signed release pipeline that automatically builds and publishes on matching `v*` tags. Each release refreshes fixed channel manifest URLs on a dedicated `dragon-updates` branch, allowing installed clients to keep discovering updates without changing configuration. Public source repositories can host their own releases; private source repositories can use a separate public release host. See [release publishing](docs/RELEASE-PUBLISHING.md).
- In-app update configuration for the trusted manifest URL, Ed25519 public key, stable/beta/development channel, and automatic background checks.
- Windows PowerShell and Linux build-and-launch scripts.

## Dragon's own language model

Dragon's LLM is being developed from scratch. Native foundations include a deterministic byte-level BPE tokenizer, validated decoder-only Transformer configuration, a dependency-free f32 CPU tensor core, RoPE and causal attention, RMSNorm, SwiGLU, deterministic decoder-block initialization, and a complete decoder forward pass that returns vocabulary logits. Training primitives include next-token cross-entropy and logits gradients, deterministic token batching, gradient clipping, warmup/cosine learning-rate scheduling, and AdamW with serializable optimizer state. Explicit reverse-mode gradients are implemented and finite-difference checked for matrix multiplication, RMSNorm, RoPE, causal attention, and SwiGLU. A complete pre-norm decoder-block backward pass now propagates input gradients and gradients for all block parameters, including both residual paths. Whole-model loss backpropagation traverses all decoder blocks and accumulates gradients for the tied input/output embedding table. A single-batch `train_step` applies AdamW to all model parameters with transactional model/optimizer updates. A bounded deterministic corpus runner repeats sequential token batches for a configured number of optimizer steps and supports capped held-out validation. The versioned checkpoint layer stores model weights and AdamW moments in a compact binary payload with a streaming SHA-256 checksum, compatibility checks, backup-aware replacement, and automatic fallback to the previous checkpoint when the primary file is invalid. The corpus runner now resumes from an exact deterministic batch cursor, supports periodic checkpoint callbacks and graceful stop requests, and has an interrupted-versus-uninterrupted equivalence test. The Model Workshop now connects the local dataset workflow to a background CPU training job. It learns a local byte-BPE tokenizer, writes a disk-backed token corpus, trains a conservative small Transformer with bounded batches, reports live loss/throughput metrics, supports in-run pause/resume and checkpointed stop, evaluates held-out validation and test splits, and presents an explicitly promoted candidate. The first GUI profile caps training text at 2 MiB and each evaluation split at 512 KiB to keep tokenizer training bounded on low-memory machines. Candidate promotion verifies the full artifact set and preserves any prior active model as a rollback directory. Training runs are restartable: Dragon stores a versioned run manifest, tokenizer, exact disk-backed train/validation/test token corpora, SHA-256 fingerprints, model weights, AdamW moments, and a progress cursor. It writes an initial checkpoint and checkpoints every 10 optimizer steps, retaining a previous checkpoint fallback. Model Workshop → Training can scan saved runs, resume interrupted runs, and restore evaluated candidates after a restart. Recovery validates the checkpoint, corpus/tokenizer/dataset fingerprints, model architecture, optimizer schedule, seed, and batch profile; held-out losses remain attached to completed candidates. The reference model is randomly initialized and is not trained until a user supplies a corpus and starts a run, so it is not a useful chat model by default. The Assistant can now load a trained Dragon checkpoint from local active-model artifacts and perform deterministic autoregressive greedy decoding; without a verified promoted checkpoint it remains unavailable rather than using random weights. See [the Dragon LLM development plan](docs/DRAGON-LLM-ROADMAP.md) and [local model activation](docs/LOCAL-MODEL-ACTIVATION.md) for the staged implementation and artifact contract.

The desktop application remains usable without a trained Dragon checkpoint. Training data, tokenizer files, and model checkpoints are local artifacts and must not be committed to Git.

## Peer security status

Each installation has a persistent Ed25519 signing identity and a local explicit trust registry. Key creation and trust updates are hardened against concurrent writers; Unix private-key and temporary registry files use restrictive permissions. The Network page displays the local public-key fingerprint and trusted-peer count. These are local primitives only: there is no on-wire pairing protocol, encrypted session transport, or UI approval flow. LAN discovery remains unauthenticated.

Dragon's Noise XX identity-binding and pairing design is documented in `docs/SECURE-PEER-PROTOCOL.md` and `docs/NOISE-IDENTITY-BINDING.md`. Snow 0.10.0 is the candidate Noise implementation; it has not received a formal security audit and has a Rust 1.85 MSRV. Dependency adoption is gated on lockfile and cross-platform CI verification.

## Bounded peer framing foundation

`src/peer_frame.rs` provides a strict four-byte big-endian length prefix and a 64 KiB maximum frame size. It rejects empty and oversized frames before payload allocation and detects truncated payloads. This is framing only, not encryption or authentication; it must only be used inside a successfully authenticated transport.

## Important limitations

This is a foundation release, not a complete distributed assistant. LAN discovery is **not** secure pairing and does not provide authenticated or encrypted peer transport. There is no distributed consensus, Main Body election, shared-memory replication, or peer-to-peer package serving. Signed client updates use an independent local updater with an early-startup rollback check. The signed update client requires a configured trusted public key and update endpoint before it can be used operationally. Configure these in Settings → GitHub live updates. Do not expose the discovery port to the public internet.

## Requirements

- A current stable Rust toolchain and Cargo.
- Windows or Linux. The included CI workflow checks both platforms; other platforms are not currently validated by this repository.

## Build and run

Windows PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\build-and-launch.ps1
```

Or double-click `Launch-Dragon.cmd`.

Linux:

```bash
chmod +x build-and-launch.sh
./build-and-launch.sh
```

The scripts build the optimized release executable and launch it only after a successful build. The Windows script offers portable mode, which stores runtime data alongside the executable.

## LAN discovery

Dragon instances discover one another only when they share the same `dragon_id`; each installation must retain its own unique `instance_id`. Discovery uses IPv4 broadcast on UDP port `45872`. Private-network firewall rules and Wi-Fi client isolation can affect discovery. This discovery mechanism is unauthenticated and must not be treated as a trust boundary. Peer identity code also provides role-separated Ed25519 signatures over deterministic, validated canonical session context; it is not yet connected to a Noise transport, and does not by itself establish an encrypted or authenticated network session.

## Data and safety

Runtime data, local databases, logs, backups, update caches, machine identity, training corpora, and model checkpoints belong to the local installation or external artifact storage and must not be committed. Never commit signing keys, private keys, tokens, or personal data. See `.gitignore` for exclusions.

Backups are local in this release. Verify a backup before relying on it, and preserve a separate copy. Update package verification is distinct from installation safety; Dragon keeps installation user-approved and uses the independent updater's backup and startup health-check flow.

## Development

```bash
cargo check --locked --all-targets
cargo test --locked --all-targets
```

A committed `Cargo.lock` pins the validated dependency graph. GitHub Actions runs checks and tests on Windows and Ubuntu.

See [CHANGELOG.md](CHANGELOG.md) for release history.

## Dataset preparation

Model Workshop → Training currently accepts local text/Markdown and structured CSV/TSV corpus inputs. CSV/TSV parsing is row-at-a-time and supports quoted fields, escaped quotes, embedded delimiters, multiline values, and CRLF. The current preparation implementation still accumulates train/validation/test split records before writing, so it is **not yet a bounded-memory end-to-end pipeline**. JSON/JSONL import also has whole-file limits. See [dataset preparation](docs/DATASET-PREPARATION.md) and [0.4.1 status](docs/0.4.1-STATUS.md) for verified behavior and remaining work. Both require explicit handling of private data, retain local integrity-checked artifacts, and require evaluation and explicit candidate promotion. See [local dataset preparation](docs/DATASET-PREPARATION.md), [instruction tuning](docs/INSTRUCTION-TUNING.md), and the [Dragon LLM development plan](docs/DRAGON-LLM-ROADMAP.md).

## Assistant foundation

Dragon includes a local conversation interface, persistent conversation history, and a bounded model-agnostic inference worker. No trained model weights or external inference runtime are bundled; the interface reports that clearly. The intended backend is Dragon's own language model trained from scratch.

## Documentation map and 0.4.1 file-system work

The documentation index is [docs/README.md](docs/README.md). It groups the user guides, developer workflows, architecture contracts, security boundaries, and release/testing instructions. The planned source/runtime layout and compatibility migration are specified in [the 0.4.1 file-structure plan](docs/FILE-STRUCTURE-PLAN.md).

As part of 0.4.1, Dragon's source tree will be reorganized by responsibility (application UI, core services, networking, intelligence/data/model/training, and updates), and the runtime data layout will be made explicit and schema-versioned. This is a migration, not a clean-install-only rename: existing user data must be detected, copied or migrated safely, verified, and retained for rollback before Dragon switches to a new location. No user data, model artifacts, credentials, or local databases are to be moved into Git.
