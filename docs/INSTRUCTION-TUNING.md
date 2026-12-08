# Dragon supervised instruction corpus

This stage converts a prepared, provenance-tracked instruction JSONL split into causal next-token sequences with a **response-only loss mask**. Prompt tokens are context, not targets. This avoids teaching the model to spend its loss budget reproducing the instruction text.

## Input contract

Use the three JSONL files and `instruction-manifest.json` created by Dragon's instruction dataset preparation step. Each non-empty line is one JSON object:

```json
{
  "instruction": "Explain what a checksum is.",
  "response": "A checksum is a short value computed from data...",
  "source_id": "document-or-conversation-stable-id",
  "source": "Human-curated training example",
  "license": "CC0",
  "contains_private_data": false
}
```

The preparation step requires at least 10 unique examples and at least 3 distinct source IDs, isolates each source ID into exactly one split, rejects unauthorized private data, and writes SHA-256 hashes into the manifest.

## Encoding contract

`load_supervised_split(path, expected_sha256, tokenizer, max_sequence_tokens)` verifies the exact split hash before parsing. It rejects invalid records, over-sized files, and examples longer than the configured sequence limit; it never truncates an answer silently.

Each example is serialized as:

```text
### Instruction:
{instruction}
### Response:
{response}
```

The encoder returns shifted `input_ids` and `target_ids` plus an aligned `loss_mask`. Prompt targets are false; every response target is true, including the first response token predicted from the final prompt token. The current tokenizer/model has no dedicated end-of-turn token, so this stage does not invent one.

## Integrated SFT lifecycle

The Training page now includes a separate SFT workflow. Select an evaluated Dragon pretraining run and a prepared instruction dataset directory. Dragon verifies the source tokenizer/checkpoint and each instruction split hash, copies the supervised dataset into a distinct local SFT run, initializes candidate weights from the source model, and starts a fresh optimizer. The source run is never modified.

SFT checkpoints persist candidate weights, AdamW moments, optimizer step, sequence cursor, tokenizer fingerprint, and instruction-manifest fingerprint. Pause/stop are cooperative between optimizer steps; a stopped run can be resumed by entering its SFT run directory. Validation loss is response-only and periodically sampled; final validation and held-out test loss are evaluated before a run is marked eligible. Promotion requires an explicit action, verifies the staged native model, and preserves the previous active model as a rollback backup.

SFT artifacts remain local under `data/models/sft-runs`; datasets and weights are not uploaded or committed to Git.

## Current boundary

This is the data-to-supervision boundary, not yet a complete SFT training run. The existing model loss/backward path currently averages every target position and does not consume the response mask. Do not feed these sequences to ordinary pretraining loss and call that instruction tuning. The next implementation step is masked cross-entropy/backpropagation, followed by a distinct resumable SFT worker that preserves the source checkpoint, persists optimizer state and cursor, evaluates on validation/test, and requires explicit promotion.

The module uses bounded local files and does not upload or commit user datasets, tokenized corpora, or model checkpoints.
