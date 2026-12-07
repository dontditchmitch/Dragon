# Local Dataset Preparation

Dragon's dataset preparation module is available from the desktop Training page. It accepts user-supplied UTF-8 text file paths and explicit provenance metadata, then writes deterministic local train/validation/test splits and a manifest. It does not train a model, tokenize text, access conversation history, or upload data.

## Inputs

Use the desktop Training page or call `intelligence::prepare_dataset` with one or more UTF-8 text files and explicit metadata:

- Dataset name and source description.
- License or usage terms.
- Language.
- Collection date in `YYYY-MM-DD` form.
- Whether private data is present and, if so, explicit authorization.
- An output directory outside the Dragon source repository.

The module rejects missing provenance, unauthorized private data, an empty source list, non-regular files, source files larger than 256 MiB, and records larger than 1 MiB. The output directory must not contain the source files. Choose a location outside the Dragon source repository; Dragon does not silently move or copy the original source files.

## Processing

Each non-empty line is treated as one record. Dragon trims leading/trailing whitespace, collapses internal whitespace, and removes exact duplicates after normalization. A record's SHA-256 digest determines its stable split: 80% training, 10% validation, and 10% test. This content-based assignment keeps duplicate records from leaking across splits and produces the same results on repeat runs.

The output directory contains:

- `train.txt`
- `validation.txt`
- `test.txt`
- `dataset-manifest.json`

The manifest records source paths, source hashes and byte sizes, provenance, preprocessing, privacy authorization, record counts, and hashes for each prepared split. The manifest is written last. Keep the entire output directory outside Git and protect it according to the dataset's license and privacy requirements.

## Current boundary

The desktop page currently prepares auditable corpus files only. The current trainer still consumes token slices in memory; disk-backed token streaming, tokenizer artifact management, a training job launcher, evaluation workflow, and model promotion are not yet connected to the UI. The Assistant continues to use its existing no-model behavior rather than untrained random weights. Dataset preparation retains normalized records in memory while building splits, so treat the 256 MiB per-source limit as an upper bound, not a recommendation for low-memory devices.
