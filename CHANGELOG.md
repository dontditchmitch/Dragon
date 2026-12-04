## Unreleased
- Begin Dragon's from-scratch LLM program with a deterministic byte-level BPE tokenizer and validated decoder-only Transformer configuration; no pretrained weights or external model runtime are used by these foundations.
- Document staged model, training, evaluation, data provenance, checkpoint recovery, and local deployment requirements.
- Fix a mutability error in the coordination restart regression test that caused both Windows and Ubuntu CI checks to fail.

## Unreleased

- Integrated the local Assistant conversation view and persistent chat history into the current Dragon mainline.
- Added a bounded inference worker interface for Dragon's future native model.
- Prevented queue rejection from leaving a phantom persisted user message; rejected submissions roll back their message row and remain in the input box.
- Removed the hard-coded ChatML assumption; prompt serialization belongs to the selected model backend.
