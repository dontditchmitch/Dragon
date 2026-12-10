# Local Dataset Preparation

Dragon's Model Workshop → Training supports native desktop drag-and-drop intake. Drop one or more files or a folder onto the dataset drop zone. Folders are scanned recursively; symbolic links are ignored. Supported general-corpus files are UTF-8 .txt, .md, and .csv. Dropped .json and .jsonl files are routed to structured supervised-training preview rather than being treated as ordinary prose.

The drop-first landing page automatically prepares and evaluates dropped text files into a unique local dataset folder. Structured JSON/JSONL is previewed automatically and then requires the supervised-training preparation and approval flow. Originals remain untouched. Original files are read in place and are not moved, uploaded, or copied into the repository.

## Provenance and approval

Before preparation, review and complete the dataset name, source description, license/usage terms, language, and collection date. Dragon deliberately does not guess a dataset's license or whether its content is authorized for training. If private data is present, explicitly confirm authorization. Dropping data does not start training or change model weights.

## Processing

Each non-empty line in a generic corpus file is treated as one record. Dragon trims leading/trailing whitespace, collapses internal whitespace, and removes exact duplicates after normalization. A record's SHA-256 digest determines its stable split: 80% training, 10% validation, and 10% test. This content-based assignment keeps duplicate records from leaking across splits and produces the same results on repeat runs.

The output directory contains train.txt, validation.txt, test.txt, and dataset-manifest.json. The manifest records source paths, source hashes and byte sizes, provenance, preprocessing, privacy authorization, record counts, and hashes for each prepared split. The manifest is written last. Each source is limited to 256 MiB and each record to 1 MiB. Preparation runs in the background so the UI remains responsive.

## Supported formats and current boundaries

The desktop Model Workshop Data tab is drag-and-drop first. Dropped UTF-8 text files and folders are prepared and evaluated automatically; `.json` and `.jsonl` files are routed to structured supervised-training preview. Training still requires a separate approval after dataset evaluation. Advanced provenance, mapping, and run-recovery controls are tucked under Advanced training controls.

The native pretraining worker has been expanded from a 512-token vocabulary / 64-wide, 2-layer decoder to a 1,024-token vocabulary / 96-wide, 3-layer decoder. The low-memory corpus limit is now 16 MiB for training and 4 MiB for each evaluation split. Existing smaller-model checkpoints remain resumable. The larger settings are a measured code-level increase, not a claim of verified performance on every 4 GB machine; memory usage still needs benchmarking.

- JSON/JSONL instruction fine-tuning: in the Model Workshop → Training, enter a `.json` or `.jsonl` source path, a default source name, and license/usage terms, then choose **Preview JSON records**. The preview runs in the background and displays the usable example count, up to five mapping warnings, and the first three extracted examples. The subsequent instruction-split preparation uses two bounded streaming passes over the source: the first validates records, deduplicates by content hash, tracks source IDs, and hashes original bytes; the second revalidates the unchanged source and streams serialized records directly to buffered train/validation/test staging files while computing each output hash. Records are limited to 256 KiB and the source to 32 MiB. The staged split files are flushed and synced, then published with the manifest last; previous outputs are staged for rollback if publication fails. This removes the in-memory example and split-output vectors, but deduplication hashes and distinct source IDs remain in memory, so memory still scales with the number of unique examples/sources. Dotted field paths and an optional record-array path are configurable. Supported shapes include top-level arrays, common `records`/`data`/`examples`/`items` containers, instruction/response, question/answer, user/assistant message pairs, and simple knowledge records. JSON documents are limited to 32 MiB; explicit `.jsonl` files are streamed up to 256 MiB with a 1 MiB maximum record size, 100,000 non-empty source records, and 32 nesting levels. JSONL preview retains normalized preview records for review but does not retain the source file or a parallel in-memory JSON value list. A single JSON document and auto-detected JSONL with a `.json` extension still use the bounded 32 MiB whole-document path. Unmapped records are excluded and reported. After reviewing the preview, choose **Prepare instruction splits**; Dragon converts the records to its existing provenance-aware SFT format, performs source-isolated train/validation/test splitting, and writes local artifacts. The original source file is never modified. Preparation does not start training: the separate **Yes — train on this validated instruction dataset** approval is still required before SFT can start. Specify the true source and license/terms; Dragon does not infer legal permission. Private data requires the separate explicit authorization acknowledgement.
- Capacity policy API: `TrainingProfile` exposes Low Memory (default), Balanced, and High Capacity limits plus a RAM safety assessment. The current native pretraining worker now uses the expanded low-memory architecture and 16 MiB / 4 MiB / 4 MiB split limits. Balanced and High Capacity remain policy definitions, not yet selectable trainer configurations. Estimated memory is a guardrail, not a guarantee.

- Generic pretraining: UTF-8 .txt, .md, and .csv files, including recursively scanned folders.
- Instruction fine-tuning: .jsonl is routed to the existing curated instruction-dataset preparation flow. It still requires the expected instruction/response schema and an evaluated Dragon pretraining run.
- PDF, DOCX, ZIP archives, binary documents, and other formats are not currently extracted by the importer. Convert them to supported UTF-8 text first.
- The generic importer does not automatically infer a license, validate factual accuracy, or classify arbitrary structured records into instruction examples.

Prepared datasets and model artifacts remain local and must stay outside Git. The existing native trainer consumes the prepared train/validation/test splits, evaluates a candidate, and requires explicit promotion. No third-party model checkpoint is imported.

## Conversation dataset readiness

The approved-conversation preparation flow also exposes a read-only readiness assessment through `assess_prepared_conversations(output_dir)`. It first verifies the format-v2 manifest and every recorded artifact's SHA-256 and byte size, then checks that the tokenizer parses and validates, that the three token corpora are structurally valid and every token ID fits the tokenizer vocabulary (checked as a bounded streaming scan), and that the preserved approved examples and source-provenance totals agree with the split counts.

The readiness policy currently requires at least 10 training conversations, 2 validation conversations, and 2 test conversations, plus enough tokens in every split for one complete default 128-token next-token batch (129 tokens). It reports one of three states:

- **Ready** — all structural and current trainer-compatibility checks pass without warnings.
- **Warnings** — the dataset passes blocking checks, but is small or has limited held-out evaluation data.
- **Blocked** — required artifacts, integrity, provenance counts, split sizes, tokenizer validation, or minimum batch requirements fail. The report includes actionable blockers.

This is a structural and compatibility check, not a judge of factual correctness, conversational quality, safety, representativeness, or legal permission. A warning state is trainable; a blocked state is not. The assessment does not start training, alter model weights, or promote a candidate.

## Training-interface readiness gate for supervised fine-tuning

After Dragon prepares an imported conversation/Q&A dataset, the Model Workshop → Training runs `assess_instruction_dataset(output_dir)` before showing the approval action. It verifies the manifest version, all three split hashes and record counts, UTF-8/JSONL structure, required instruction/response/provenance fields, duplicate instruction-response pairs, source isolation between splits, and private-data authorization metadata.

The interface reports **Ready**, **Warnings**, or **Blocked** with passed checks and actionable diagnostics. Blocked datasets cannot be approved for SFT. Warning-state datasets require a separate explicit approval. Readiness approval does not bypass the separate requirement for an evaluated Dragon starting model: the SFT worker rechecks model/checkpoint/tokenizer compatibility when training starts. No model weights are changed by dataset preparation or readiness assessment.
