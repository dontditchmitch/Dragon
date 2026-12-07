## Unreleased

- Fix: assistant replies were only collected while the Assistant page was open. A reply that finished while another page was showing stayed unsaved until the user came back, and was lost if Dragon was closed first. Replies are now collected on every frame.
- Add a Stop button and cooperative cancellation (`CancelToken` on `GenerationRequest`). A request cancelled while queued never reaches the model; a cancelled result is discarded; the question stays in the history and no reply is saved. A backend that ignores the token still works, but the assistant stays busy until that generation ends.
- Fix: a model that returns a blank reply no longer adds an empty message to the history; the user sees "The model returned an empty reply."
- Bound the in-memory conversation view to the same 200-message window that is reloaded at startup, so long sessions do not grow the per-frame drawing cost and per-send clone without limit. The database keeps the full history.
- Add tests for conversation storage (ordering, limits, latest conversation, role and foreign-key enforcement, rejected-send rollback) and for in-flight/actually-queued cancellation, blank replies and history bounds.
- Add native LLM training primitives: stable next-token cross-entropy and logits gradients, sequential token batching, global gradient clipping, warmup/cosine learning-rate scheduling, and AdamW with serializable optimizer state.
- Verify the cross-entropy logits derivative against finite differences.
- Document that full Transformer backpropagation, end-to-end training, model checkpoints, and production inference remain pending.

## Unreleased

- Add Dragon's first complete decoder-only Transformer forward pass with deterministic initialization, tied embeddings, per-position logits, and greedy next-token selection.
- Enforce a conservative reference-model parameter ceiling and validate token IDs, empty inputs, and context bounds before inference.
- Keep the untrained reference model separate from the Assistant UI; training, checkpoint loading, and useful generation are not yet available.
- Extend decoder tests for finite logits, reproducibility, causal prefix invariance, greedy token bounds, invalid inputs, context overflow, and model-size limits.

## Unreleased
- Begin Dragon's from-scratch LLM program with a deterministic byte-level BPE tokenizer and validated decoder-only Transformer configuration; no pretrained weights or external model runtime are used by these foundations.
- Document staged model, training, evaluation, data provenance, checkpoint recovery, and local deployment requirements.
- Fix a mutability error in the coordination restart regression test that caused both Windows and Ubuntu CI checks to fail.

## Unreleased

- Integrated the local Assistant conversation view and persistent chat history into the current Dragon mainline.
- Added a bounded inference worker interface for Dragon's future native model.
- Prevented queue rejection from leaving a phantom persisted user message; rejected submissions roll back their message row and remain in the input box.
- Removed the hard-coded ChatML assumption; prompt serialization belongs to the selected model backend.
