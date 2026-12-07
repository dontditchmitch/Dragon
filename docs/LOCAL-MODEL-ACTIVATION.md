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

The Training page currently prepares local datasets and explains the training workflow. It does not yet launch a complete desktop training run, evaluate a candidate model, or promote its outputs into the active directory. Until that lifecycle is connected, model artifact creation and promotion remain a developer-managed process using Dragon's native tokenizer, trainer, and checkpoint APIs.

Never overwrite an existing active model while Dragon is running. Preserve the previous checkpoint and its matching tokenizer/manifest as a rollback set. Only promote a complete, evaluated artifact set whose checkpoint fingerprints match the accompanying files.
