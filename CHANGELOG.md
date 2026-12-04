## Unreleased
- Begin Dragon's from-scratch LLM program with a deterministic byte-level BPE tokenizer and validated decoder-only Transformer configuration; no pretrained weights or external model runtime are used by these foundations.
- Document staged model, training, evaluation, data provenance, checkpoint recovery, and local deployment requirements.
- Fix a mutability error in the coordination restart regression test that caused both Windows and Ubuntu CI checks to fail.
