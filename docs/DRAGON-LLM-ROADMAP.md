# Dragon LLM — From-Scratch Development Plan

> **Current navigation:** All data intake, preparation, training, and model management now live in **Model Workshop**, under its Data, Training, and Model tabs. References below to a separate Training page are historical milestone descriptions, not current navigation or instructions. Follow `docs/0.4.1-STATUS.md` for shipped behavior and open release gates.

## Mission

Dragon will develop and own its language model: tokenizer, architecture, initialization, training pipeline, checkpoints, evaluation, inference, and deployment format. The model will not depend on another model's pretrained weights. No third-party model runtime or remote inference service is a requirement of the long-term design.

This is a research and engineering program, not a claim that an initial small model will match large commercial assistants. Capability must be demonstrated by repeatable evaluation.

## Non-goals

- Do not download or silently substitute pretrained model weights.
- Do not make internet access a requirement for training or inference.
- Do not claim useful general intelligence from parameter count alone.
- Do not commit datasets, checkpoints, local corpora, or machine-specific artifacts to Git.
- Do not make training a prerequisite for launching the Dragon desktop shell.

## Initial architecture hypothesis

The first experiment will use a decoder-only Transformer with:

- Causal multi-head self-attention.
- Rotary positional embeddings (RoPE).
- RMSNorm.
- SwiGLU feed-forward blocks.
- Bias-free linear projections.
- Tied input/output token embeddings.
- Next-token prediction as the pretraining objective.

The exact architecture remains an experimental choice. The configuration is versioned and validated so future runs can record precisely what was trained.

The starter configuration is an approximately 45-million-parameter research model:
- vocabulary: 8,192 byte-BPE tokens;
- context length: 1,024 tokens;
- hidden size: 640;
- layers: 8;
- attention heads: 10;
- SwiGLU intermediate size: 1,728.

Parameter estimates are approximate and must be reconciled with the eventual implementation before allocating a training run.

## Training experience and usability

The desktop app must expose model training as a guided, understandable workflow rather than requiring users to edit TOML or run raw commands.

- Add a dedicated Model Model Workshop → Training with a five-stage flow: choose data, prepare/verify, configure, train/monitor, evaluate/promote. The initial GUI training path is now connected.
- Provide a conservative CPU starter profile and explain its small architecture, tokenizer and dataset size limits. Advanced optimizer/model controls remain a follow-up.
- Show dataset provenance, license, language, size, preprocessing, split counts, and privacy status before training can start.
- Display live training loss, tokens processed, tokens/second, elapsed time, gradient norm, learning rate, and evaluation losses. Memory and reliable remaining-time estimates remain follow-up work.
- Provide in-run pause/resume/stop controls, periodic checkpointing, visible errors, and checkpoint preservation on stop. Model Workshop → Training now scans saved runs and exposes explicit restart/resume controls after Dragon restarts.
- Explain that pretraining and assistant instruction tuning are different stages; never imply a checkpoint is useful or active until evaluation and explicit promotion.
- Keep all controls responsive and accessible at smaller window sizes; use plain labels, tooltips/help text, and sensible defaults.
- The Start button is enabled only when all prepared splits and the manifest exist and the configured step count is valid. The first GUI profile intentionally enforces small dataset limits.

## Milestones

### 0 — Reproducible foundations (implemented)

- Establish a byte-level BPE tokenizer with all 256 bytes as fallback tokens.
- Make merge training deterministic, independent of hash-map iteration order.
- Validate tokenizer artifacts and round-trip arbitrary valid UTF-8 text.
- Define and validate a versionable model configuration.
- Keep all model artifacts outside the source repository.

### 1 — Tensor and model implementation (whole-model backward pass and single-step trainer implemented)

- Choose and document a CPU tensor strategy after benchmark prototypes.
- Implement deterministic parameter initialization with explicit seeds.
- Implement embeddings, RMSNorm, RoPE, causal attention, SwiGLU, residual paths, and tied output projection.
- Compose operation-level derivatives into decoder-block and whole-model backpropagation, including tied embeddings.
- Add shape, numerical-stability, causality, and gradient tests.
- Keep the reference implementation simple and inspectable before optimizing.

Current implementation includes a dependency-free f32 CPU tensor core, RoPE and causal multi-head attention, RMSNorm, SwiGLU, deterministic decoder-block initialization, and a complete decoder forward pass that returns per-position vocabulary logits. The model has a conservative 128-million-parameter reference ceiling. This is untrained random initialization; it is not a useful language model and is not connected to the Assistant chat UI. Training primitives include stable next-token cross-entropy with logits derivatives, deterministic sequential token batching, global gradient clipping, warmup/cosine learning-rate scheduling, and AdamW with restorable moment state. An explicit reverse-mode gradient module covers matrix multiplication, learned-scale RMSNorm, RoPE, causal multi-head attention, and SwiGLU. These derivatives are composed into a complete pre-norm decoder-block backward pass, including both residual paths and gradients for every block parameter. Whole-model loss backpropagation traverses the final RMSNorm, every decoder block, and the tied output projection; it accumulates the output-side and input-lookup gradients into the shared embedding table. A single-batch `train_step` applies AdamW transactionally. The corpus runner repeats deterministic sequential batches, emits per-step loss/gradient/LR/throughput metrics, and performs bounded held-out validation without updating optimizer state. The versioned checkpoint API persists model configuration and weights, optimizer configuration and moments, run progress, tokenizer and dataset-manifest fingerprints, code revision, and timestamp. Weight and optimizer arrays use a compact little-endian binary payload with streaming SHA-256 verification, bounded parameter counts, compatibility checks, and a synced temporary file, a previous-file backup, and automatic restore fallback when the primary checkpoint fails validation. The corpus runner resumes from an exact deterministic batch cursor, supports periodic checkpoint callbacks, and honors graceful stop requests between optimizer steps. An automated test compares an interrupted-and-resumed run against an uninterrupted run and checks exact model parameters and optimizer moments.

### 2 — Training engine (disk-backed corpus runner, checkpoint persistence, and durable run recovery implemented)

- Add bounded local corpus file streaming and deterministic run metadata. Versioned fixed-width token files provide validated length/header, bounded random-access batch reads, bounded held-out split reads, and streaming SHA-256 fingerprinting. Model Workshop → Training now connects these files to the resumable runner.
- Keep checkpoint and corpus artifacts outside Git.
- Benchmark checkpoint save/load peak memory and throughput on representative Windows and Linux machines.
- Test recovery behavior under interrupted writes and filesystem errors.
- Report tokens/second, loss, validation loss, memory use, and elapsed time.

### 3 — Data pipeline

- Require explicit dataset manifests with source, license/terms, collection date, language, content hash, and preprocessing recipe.
- Deduplicate and filter malformed, low-quality, and unsafe material.
- Keep personally identifying or private user data out of pretraining unless separately authorized and appropriately governed.
- Split train/validation/test data before training and prevent leakage.
- Store datasets outside Git and make each run reproducible from a manifest.

### 4 — Language pretraining

- Begin with a small, legally usable, well-documented corpus.
- Establish a baseline and publish internal evaluation results before scaling.
- Track training loss and held-out validation loss; detect divergence and overfitting.
- Do not infer knowledge or reasoning ability from a falling training loss alone.

### 5 — Assistant behavior (instruction dataset foundation implemented; fine-tuning pending)

- Prepare explicit JSONL instruction/response examples with provenance, license, language, source IDs, duplicate filtering, and private-data authorization.
- Deterministically isolate source IDs across train/validation/test splits and emit SHA-256 hashes plus a versioned manifest. This is a data-preparation foundation only; it does not yet update model weights.
- Create a separately versioned instruction fine-tuning stage using only Dragon-owned initialized weights.
- Teach turn structure, tool-call syntax, refusal behavior, uncertainty, and concise responses.
- Build held-out tests for instruction following, factuality, basic reasoning, and tool-use reliability.
- Add durable restartable training recovery and an instruction-tuning worker that restores a verified pretrained checkpoint without modifying the source checkpoint.
- Keep model behavior policy and application-side permissions separate: the model never grants itself operating-system privileges.

### 5 — Desktop training lifecycle (CPU workflow and durable resume implemented; instruction tuning pending)

- Connect local dataset preparation to a background worker.
- Train a local byte-BPE tokenizer from the training split and persist it with the exact dataset manifest.
- Convert training text to a seekable on-disk token corpus and train the native Transformer from bounded batches.
- Show live loss, gradient norm, learning rate, token throughput, and elapsed time.
- Support pause/resume during a live process and stop between optimizer steps with a checkpoint saved. Runs persist a versioned manifest, tokenizer, exact train/validation/test token corpora, and SHA-256 fingerprints. An initial checkpoint plus periodic 10-step checkpoints retain model weights, AdamW moments, and the exact progress cursor; the prior checkpoint remains available as a fallback. Held-out validation/test losses and evaluated status are persisted so a completed candidate can be restored and explicitly promoted after an application restart.
- Scan saved runs from the Model Workshop → Training and explicitly resume interrupted runs or restore completed candidates after an application restart. Before continuing, verify dataset/tokenizer/corpus fingerprints, checkpoint checksum, model architecture, optimizer schedule, seed, and batch configuration.
- Evaluate validation and test splits before a candidate is shown.
- Require explicit promotion; verify artifact compatibility and preserve the previous active model as a rollback directory.
- Current starter limits: 2 MiB training text, 512 KiB validation/test text, vocabulary up to 512, context 128, hidden size 64, two layers. These conservative limits are a first CPU experiment, not a quality guarantee.
- Follow up with better progress/memory telemetry, tokenizer performance improvements, model quality evaluation, and a separate instruction-tuning workflow.

### 6 — Local inference and packaging (initial inference path implemented; optimization and deployment workflow pending)

- Load the native checkpoint format only after verifying the tokenizer fingerprint, exact dataset-manifest fingerprint, checkpoint checksum, architecture metadata, and tokenizer/model vocabulary agreement.
- Connect the verified model to the Assistant through the model-agnostic LanguageModel interface.
- Implement autoregressive greedy next-token decoding with model-specific role serialization, bounded context construction, a 128-token cap, and cooperative cancellation.
- Load only the explicitly staged data/models/active artifact set. Missing artifacts keep the Assistant shell available but do not silently create or activate random weights.
- Preflight active checkpoint size against a conservative 400 MiB on-disk limit for low-memory machines. The checkpoint reader still restores training optimizer state before it is discarded; a weights-only inference loader is a follow-up memory optimization.
- Add a Model Workshop Model tab and document the required tokenizer, dataset manifest, and checkpoint files.
- Add streaming token output, KV-cache support, sampling controls, EOS/stop-token semantics, and weights-only checkpoint loading.
- Wire training completion/evaluation and explicit promotion into a safe model activation workflow.
- Quantize only after validating full-precision outputs against reference results.
- Benchmark CPU latency, peak resident memory, model size, and startup time on representative Windows and Linux machines.
- Degrade gracefully on low-memory systems; never load a model that exceeds configured memory limits.

## Hardware and scope

Training hardware is not yet specified. The initial implementation must therefore be small, deterministic, resumable, and benchmark-driven. A low-end CPU target is a deployment constraint, not a promise that useful pretraining can be completed quickly on that same machine.

The desktop assistant should remain usable when no trained Dragon checkpoint exists. Training, inference, and GUI integration are separate subsystems.

## Data and artifact policy

- Source code, small tests, architecture configs, and dataset manifests may be versioned.
- Raw datasets, tokenized corpora, checkpoints, optimizer states, generated samples, and profiling output belong in ignored local data directories or external artifact storage.
- Every dataset must have documented licensing/usage terms and provenance.
- Every checkpoint must record code revision, architecture config, tokenizer hash, dataset-manifest hash, seed, optimizer, and training step.

## Acceptance criteria

A milestone is not complete merely because it compiles. Each stage must have automated correctness tests, deterministic reproducibility checks where applicable, documented limitations, and benchmark evidence before moving to the next stage.
