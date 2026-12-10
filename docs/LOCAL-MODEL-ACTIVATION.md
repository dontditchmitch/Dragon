# Local Dragon Model Activation

Dragon's Assistant can run its native decoder-only Transformer when a trained Dragon checkpoint is installed locally. It does not download weights, load third-party model formats, or use random initialization as a fallback.

## Active artifact directory

Place the three matching artifacts in the installation data directory:

```text
data/
  models/
    active/
      tokenizer.json
      dataset-manifest.json
      model.ckpt
```

The actual data directory is resolved by Dragon's per-user or portable installation path. Do not place these files in the Git repository.

### Required files

- **tokenizer.json** — the serialized Dragon byte-level BPE tokenizer. It must pass the tokenizer format and merge-table validation.
- **dataset-manifest.json** — the exact UTF-8 dataset manifest used for the training run. Dragon hashes the file bytes; reformatting JSON or changing whitespace after training changes the fingerprint and causes activation to fail.
- **model.ckpt** — a Dragon-native checkpoint produced by the versioned checkpoint writer. It must contain a matching tokenizer fingerprint and dataset-manifest fingerprint and pass the checkpoint SHA-256 integrity check.

The model vocabulary size must equal the tokenizer vocabulary size. The checkpoint loader also validates the architecture, parameter count, optimizer state, and finite model weights.

## Runtime behavior

At startup Dragon checks the active directory:

- If the directory or all three artifacts are absent, the desktop shell starts normally and the Assistant reports that no local model is configured.
- If the artifact set is incomplete, mismatched, corrupt, or too large, Dragon records a diagnostic and leaves the Assistant unavailable. It does not activate random weights or contact a remote inference service.
- A valid checkpoint is loaded into the native CPU Transformer and exposed through the Assistant's model-agnostic inference worker.

Generation currently uses a plain role-labelled prompt, greedy next-token selection, a maximum of 128 generated tokens per reply, and a context window bounded by the model configuration. Stop requests are checked between generated tokens. The current forward path recomputes the full context for each token; there is no KV cache or token-streaming UI yet.

## Low-memory guard

The active checkpoint file is limited to 400 MiB before loading. This is a conservative guard intended for low-memory machines, not a guarantee of a particular latency or resident-memory ceiling. The current checkpoint reader also restores the AdamW moment arrays before discarding the optimizer for inference; a weights-only loader is planned to reduce peak memory further.

The default research configuration is larger than this active-checkpoint guard allows. Choose and train a smaller architecture for low-memory deployment, then evaluate it before promotion. Parameter count alone does not establish useful assistant behavior.

## Training and promotion status

Model Workshop → Training connects local dataset preparation to a background native CPU training job. Dragon learns a byte-BPE tokenizer from the training split, writes a disk-backed token corpus, and trains bounded batches while reporting loss, gradient norm, learning rate, tokens processed, throughput, and elapsed time. The restartable run stores its versioned manifest, tokenizer, train/validation/test token corpora, fingerprints, model weights, AdamW moments, and exact progress cursor. It writes an initial checkpoint and checkpoints every 10 optimizer steps while retaining a previous-checkpoint fallback. Saved runs can be scanned and resumed after an application restart, subject to integrity and configuration checks.

The first GUI profile is deliberately conservative for CPU-only, low-memory devices. The exact limits and architecture are defined by the active training profile in the application; they should not be inferred from this document as a guarantee of runtime memory or model quality.

After training, Dragon evaluates held-out validation and test splits and offers a candidate for explicit promotion. Promotion verifies the full artifact set and preserves the previous active model as a rollback directory. No candidate is promoted automatically. For the separate response-only supervised fine-tuning lifecycle, see [instruction tuning](INSTRUCTION-TUNING.md).

Never overwrite an existing active model while Dragon is running. Preserve the previous checkpoint and its matching tokenizer/manifest as a rollback set. Only promote a complete, evaluated artifact set whose checkpoint fingerprints match the accompanying files.
