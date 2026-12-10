- Preserve the last known-good checkpoint backup during repair: checkpoint replacement no longer deletes an existing `.bak` before the new primary is installed. If installation fails after the primary is moved aside, recovery restores the retained backup. Extend regression coverage to corrupt a primary, recover from `.bak`, repair the primary, and confirm the backup remains intact. Automated verification is pending.
- Revalidate pretraining candidates at promotion time: verify the dataset-manifest fingerprint and all train/validation/test token-corpus integrity hashes, then recompute held-out validation and test losses and compare them with the persisted evaluation metrics before replacing the active model. Add regression coverage proving a tampered corpus cannot be promoted and the existing active model remains loadable. Automated verification is pending.
## Unreleased — Dragon 0.4.1
- Bind SFT source provenance to the checkpoint artifact actually restored. Checkpoint loading now reports whether the primary or `.bak` supplied the model; SFT hashes and rechecks that exact file during training and promotion. Add coverage where a corrupt primary recovers from `.bak`, verify the recorded hash matches the recovered backup, and reject promotion after that backup changes. Automated verification is pending.
- Add an SFT recovery regression that interrupts response-only training after a checkpoint, reloads model weights and AdamW moments, resumes from the saved sequence cursor, and asserts the final parameters, optimizer state, and progress exactly match an uninterrupted run. Automated verification is pending.
- Recover SFT run manifests after an interrupted replacement: read the stable `run.json.bak` when the primary is corrupt or missing, preserve that backup while repairing the primary, and remove it only after a successful replacement. Add regression coverage for fallback recovery and subsequent repair. Automated verification is pending.
- Make SFT run-manifest updates safe when replacing existing files on Windows: stage and sync the new artifact, preserve the previous manifest under a unique backup name, restore it if installation fails, and clean up after success. Add a regression test for replacing an existing artifact. CI verification is pending.
- Make shared pretraining/SFT stop control terminal: late pause or resume requests can no longer revive a stopped worker, and resume only transitions a genuinely paused run. Add regression tests for stopped-state permanence and invalid resume transitions. Automated CI verification is pending for this change.
- Stream approved personality-example JSONL exports to a unique staged file instead of building the complete serialized export in memory. Enforce a 256 MiB output limit, flush and sync before replacement, retain a backup of the previous export during installation, and attempt restoration if installation fails.
- Add regression coverage proving that an export with no approved examples fails without replacing an existing valid export; the existing JSONL parsing test also verifies valid newline-delimited output.
- Refresh the 0.4.1 status record to PR #36 head `b50455ab3d887aa84e7420c1b9c55dde7d1f1535`. GitHub reports no exact-head pull-request workflow run; current CI and runtime acceptance remain unverified. The earlier successful CI runs validate older commits only.

- Reconcile the CI status record with PR head `125b8212f72aad53d3d14d4944f096f7574dbc04`: the workflow is enabled and configured for pull requests, but GitHub reports no exact-head run or commit status. The missing run's cause is not established; no test pass is inferred.
- Remove obsolete standalone Training, Knowledge & Learning, and Models navigation instructions from current README, importer, SFT, model activation, and LLM workflow guides; standardize current directions on Model Workshop → Data / Training / Model. Historical release notes retain retired names only to explain past behavior.
- Refresh the 0.4.1 status guide with the current branch head and exact-head CI state; no workflow run exists for the latest documentation head, so the branch remains unverified.
- Update the no-model chat guidance to direct users to Model Workshop → Training and explicitly describe verified-candidate promotion; add a regression test preventing the obsolete Training-page wording from returning.
- Fix the stale Home-page “Add knowledge” shortcut after Training navigation moved into Model Workshop; run 48639225654 caught the removed `Page::Training` variant on both Windows and Ubuntu. The correction is pushed, but no workflow has yet been reported for the latest PR head; it remains unverified.
- Split the unified Model Workshop into distinct Data, Training, and Model tabs; moved the former combined Data/Training view into separate focused page methods. Full UI audit and service/presentation separation remain outstanding.
- Consolidate legacy Training/Knowledge and Models navigation into a single Model Workshop with Data & Training and Model tabs; deeper page separation and the full UI functional audit remain in progress.
- Verify the corrected instruction split-writer implementation with passing Windows and Ubuntu Rust checks/tests and signed release tooling (run 48637895171 on commit d90f00a). This evidence predates the subsequent Model Workshop UI change, which still requires fresh CI.
- Verify the corrected JSONL streaming parser and regression fixtures with passing Ubuntu and Windows Rust CI plus signed-release tooling tests (run 48633329519 on commit 7d44141a). This CI result does not represent full 0.4.1 release acceptance.

- Fix malformed Rust escape text that broke compilation in the explicit JSONL streaming path; correct JSONL regression fixtures to encode actual JSON records and newline separators, and enforce the 100,000 limit against non-empty source records (not only successfully mapped outputs). These corrections passed Windows and Ubuntu CI in run 48633329519 on commit 7d44141a.
- Fix a Rust byte-literal escaping error found by Windows and Ubuntu CI in the new split writer; exact-head CI is pending for the correction.
- Stream supervised instruction JSONL preparation through two bounded source passes: validate/deduplicate/hash on pass one, then serialize directly to buffered staged train/validation/test files on pass two. Recheck the source hash to detect changes between passes, compute output hashes while writing, flush/sync staged files, and publish the manifest last with rollback of prior outputs on publication failure. Input is limited to 32 MiB and individual records to 256 KiB. Retain only deduplication hashes and distinct source IDs in memory; this is not constant-memory because those indexes grow with the dataset.
- Stream explicit `.jsonl` previews line-by-line with a bounded 1 MiB record buffer and 256 MiB source-file limit; map and normalize each record without holding a second in-memory `Vec<Value>`. Add regression tests for streamed input and oversized records. JSON documents and content-detected JSONL using a `.json` extension remain capped at 32 MiB; preview output records are still retained in memory.
- Consolidate documentation navigation and ownership: `docs/README.md` is the compact index, `docs/0.4.1-STATUS.md` is the authoritative release-status record, and feature/architecture guides own their detailed contracts. Keep implementation claims tied to verification and link to detailed guides instead of repeating their procedures.
- Refresh 0.4.1 status with successful pull-request CI run `48630727333` for head `1e442e0a7cfc23822fa86565499e934b77970ff9`; runtime, importer, Model Workshop, source restructuring, and migration blockers remain open.
- Record the successful Windows and Ubuntu Rust check/test jobs and signed release-tooling job for PR #36 commit `85ed2ab`; this is CI evidence only and does not close runtime, migration, or end-to-end release gates.
- Keep the responsibility-based source-tree restructuring and schema-versioned runtime-data migration documented in `docs/FILE-STRUCTURE-PLAN.md` and `docs/0.4.1-STATUS.md` as required, unfinished 0.4.1 work until implementation and migration tests are complete.
- Add a documentation index and a versioned 0.4.1 file-system restructuring plan covering source ownership, runtime data boundaries, schema-versioned migration, compatibility, backup, verification, and rollback.
- Expand 0.4.1 release scope to include the actual source-tree and runtime-data layout migration; document the migration as incomplete until code, tests, and upgrade-path verification land.
- Reconcile README, implementation status, and release documentation so planned architecture changes are not described as already implemented.
- Add structured CSV and TSV corpus intake to the local dataset preparation path. Delimited rows are parsed incrementally (one row at a time), support quoted fields, escaped quotes, embedded delimiters, multiline quoted values, and CRLF line endings; column headers are retained as field labels in prepared records.
- Add regression coverage for CSV quoting/multiline fields, TSV delimiters, and unterminated quoted fields. This is an incremental parser improvement; end-to-end large-file streaming and bounded-memory split writing remain outstanding and are not claimed as complete.
- Update the dataset drag-and-drop guidance to list TSV alongside the supported text and CSV inputs.

- Correct Rust escape literals in the incremental CSV/TSV parser and regression tests so the source compiles and CRLF/tab/newline test inputs exercise actual control characters.
- Enforce the maximum delimited-record size across the entire row rather than resetting the byte counter at each column delimiter; escaped quote bytes are included in the limit.
- Document the unreleased 0.4.1 status, current ingestion limitations, and outstanding release gates.

## [0.4.0]
- First native local-first Dragon assistant release line: desktop application, local conversation and memory storage, model management, and modular assistant workflows.
- Added native CPU Transformer pretraining and supervised instruction fine-tuning foundations, including tokenizer/data preparation, checkpointing, evaluation, and explicit model promotion/rollback.
- Added JSON/JSONL character and conversation import, personality/lore organization, resumable conversation continuity, and guided knowledge/training preparation.
- Added signed update discovery and packaging for Windows and Linux, plus hardware-aware training memory recommendations and guardrails.

- Reworked the Assistant into a conversation-first workspace with a compact personality/import sidebar, model readiness, a centered message history, a persistent composer, Enter-to-send and Shift+Enter newline behavior, and a fresh-chat action that preserves existing conversation history.
- Moved personality learning review into a secondary expandable area so everyday chat remains the primary interaction; kept explicit approval and the no-automatic-weight-training safeguard.

- Fix recovery discovery for newly trained 96-wide, 3-layer native models while retaining compatibility with legacy 64-wide checkpoints; add architecture-compatibility regression coverage.
- Require fresh private-data authorization when the selected character file, source/license metadata, or JSON field mapping changes.
- Treat parser-detected private character archives as authoritative; the UI can no longer uncheck privacy classification to bypass authorization.
- Reset private-import consent when the selected source file changes, and invalidate stale SFT preparation status when source metadata or JSON mapping changes.
- Prevent pretraining, supervised fine-tuning, and dataset preparation/resume actions from starting concurrently.
- Invalidate general dataset approval when source paths, output folder, provenance, language, collection date, or privacy declarations are edited.
- Clarify that imported conversation history is excluded from training unless examples are individually reviewed and approved for SFT.
- Report additional structured files dropped together with the first file instead of silently ignoring them.
- Replace obsolete 0.2.8 changelog and footer branding with the current package version and local-first assistant identity.
- Fix character-profile import authorization: non-private profiles can be added without a privacy attestation, while private conversations still require explicit permission.
- Clarify that Dexie character archives automatically include their linked full conversation threads; adding a profile does not implicitly approve dialogue for model training.
- Add regression tests for both non-private and private profile authorization paths.
- Detect installed and currently available system RAM on Windows, Linux, and macOS; refresh available memory while the Model Workshop Training tab is open.
- Derive a conservative training budget from 70% of currently available RAM, recommend Low Memory/Balanced/High Capacity accordingly, and reject pretraining or SFT runs whose estimated peak memory exceeds that budget. Unknown memory detection falls back to a conservative 512 MiB budget.
- Revoke supervised fine-tuning approval whenever the prepared dataset directory is edited, preventing a stale approval from authorizing a different dataset.
- Simplified Model Workshop Data tab into a guided import flow: plain-language format detection, personality/conversation/knowledge classification, and a clear separation between importing character data and training model weights.
- Added sensible source, usage-terms, dataset-name, and local output-folder defaults so ordinary imports require fewer manual fields.
- Moved custom JSON field mapping and provenance editing into collapsed advanced options; retained explicit authorization for private/personal data.
- Kept training preparation and model changes behind separate review and approval steps.

- Redesigned the primary workspace navigation around Home, Assistant, Model Workshop Data tab, Models, and Activity & Health.
- Moved secondary and incomplete capabilities into a collapsed Advanced section to reduce first-run complexity.
- Added Home actions for starting a conversation and adding knowledge, plus a concise model/memory/system status summary.
- Added a background activity summary for imports, dataset preparation, and model training.
- Preserved existing backend workflows and settings while making everyday assistant use the primary path.

- Fix an immediate memory spike while previewing imported character archives by borrowing profile data during UI rendering and cloning it only after explicit import.


- Fix all `PersonalityProfile` initializers for the expanded imported-thread and lorebook fields so Windows and Linux builds compile.
- Import linked Perchance/Dexie lorebook entries alongside character profiles and complete conversations. Dragon retains compact lore text and triggers, drops source embedding caches, links entries through each thread's loreBookId, and supplies lore to the selected personality as untrusted reference notes rather than executable instructions.
- Preserve complete imported character conversations separately from bounded SFT examples. The Assistant can open and continue a selected imported thread; the local SQLite copy is created once and reused on subsequent opens. Legacy personality profile files remain readable.
- Replace the Model Workshop → Training's crowded default view with a drag-and-drop landing page; dropped text files are prepared and evaluated in the background, while JSON/JSONL files are previewed and routed to supervised training. Advanced provenance, mapping, and recovery controls remain available on demand.
- Increase native pretraining capacity to a 1,024-token vocabulary and a 96-wide, 3-layer decoder; raise generic corpus limits to 16 MiB train and 4 MiB per evaluation split. Keep legacy 64-wide, 2-layer checkpoints resumable. Balanced and High Capacity profiles remain definitions and are not yet selectable trainer configurations.
- Integrate JSON and JSONL into the desktop SFT workflow: background preview, nested dotted-path field mapping, arrays/common record containers, question/answer and instruction/response pairs, conversation message pairing, and knowledge-record conversion. Previewed examples feed the existing provenance-aware, source-isolated split preparation; source files remain untouched and training still requires separate explicit approval. Add an end-to-end preparation test.
- Add Low Memory (default), Balanced, and High Capacity training profile definitions with monotonic dataset/model limits and conservative available-RAM assessment helpers. These profiles are exposed as reusable policy primitives; the existing trainer/UI has not yet been switched to profile-driven allocation.
- Make dataset provenance fields (source description, license/terms, language, and collection date) optional. Private-data declaration remains optional when not applicable; if private data is declared, explicit authorization is still required.
- Automatically evaluate every prepared text dataset before offering training: verify manifest version, train/validation/test hashes and record counts, report duplicate and trainer-capacity warnings, and require explicit user approval before Start Training is enabled. Evaluation runs in the background; failed integrity checks block training.
- Add desktop drag-and-drop dataset intake for UTF-8 text/Markdown/CSV files and recursively scanned folders; route JSONL files to the existing supervised instruction fine-tuning workflow, auto-select a local dataset output directory, and keep preparation/training behind provenance review and explicit user actions.
- Streamline the Model Workshop → Training with a clear pretraining-versus-instruction-tuning quick start and a selector for evaluated Dragon starting models, avoiding manual run-path entry in the common workflow.
- Remove the earlier character-count pre-trim before inference so tokenizer-aware context packing, rather than approximate character counts, decides which conversation turns fit.
- Add configurable native decoding controls: temperature, nucleus (top-p) sampling, recent-output repetition penalty, and a reproducible sampling seed. Settings apply to the next reply and remain backward-compatible with older configuration files.
- Improve native inference context packing using the model's actual token window: preserve Dragon's core instruction and system messages, discard oldest conversational turns first, and retain the newest turn when truncation is unavoidable.
- Add a conservative recent-output repetition penalty to reduce short autoregressive loops without penalizing words in the user's prompt.
- Add incremental native Assistant response streaming: the inference worker publishes UTF-8-safe decoded snapshots while Dragon generates, the conversation UI displays partial output live, and completed replies are still persisted once at the end. Existing non-streaming model backends remain compatible through a default adapter.
- Clarified and constrained the current GitHub update rollout to the running Main Body installation only; connected Dragon instances are not updated or restarted.
- Added an in-app GitHub live-update settings page for the signed manifest URL, trusted public key, update channel, and automatic check preference.
- Added tag-triggered Windows/Linux signed release publishing and fixed channel manifest URLs on a dedicated `dragon-updates` branch. Clients can discover later releases without changing their configured manifest URL.
- Add end-to-end instruction dataset preparation in a background worker and integrate response-only supervised fine-tuning as an isolated background job initialized from a verified evaluated Dragon checkpoint. SFT artifacts, source-checkpoint identity, optimizer state, sequence cursor, periodic recovery checkpoints, response-only validation/test evaluation, and explicit staged promotion are persisted independently from pretraining; the previous active model is retained for rollback.
- Add a deterministic response-only instruction fine-tuning runner with supervised-token-weighted validation, cooperative stop, checkpoint callbacks, and resumable sequence cursor.
- Add masked cross-entropy and complete decoder backpropagation/optimizer updates for response-only supervised instruction tuning; prompt tokens remain context but contribute no loss.
- Fix: dataset preparation now runs on a background worker instead of the UI thread, so large source files no longer freeze the window. Preparation and training cannot run at the same time, since preparation replaces the split files and manifest.
- Add response-only supervised instruction corpus encoding: verify each prepared split against its manifest SHA-256, tokenize instruction/response pairs, and emit aligned causal input/target sequences with prompt-masked and response-enabled loss positions.
- Reject malformed, oversized, unauthorized/missing provenance fields, and over-context examples instead of silently truncating training targets. Add tests for response-mask alignment, split integrity, and overlong examples.
- Document the current boundary: masked loss/backpropagation and a separate resumable SFT worker are still required before this corpus can be used to fine-tune weights.
- Fix: the Assistant now tells the user whether no model is installed or an installed model failed to load (with the reason), instead of saying model loading is "planned for a later release".
- Fix: the Model Workshop → Training no longer stays stuck in "running" if the training worker exits without a final event; a stopped run with zero steps no longer claims a checkpoint path.
- Fix: failing to start the training or update-check worker thread is reported in the UI instead of panicking at startup/click.
- Harden model promotion: staged files are flushed to disk and the staged copy is verified before it replaces the active model.
- Add native Assistant inference through Dragon's own autoregressive Transformer: verified tokenizer, dataset-manifest, and checkpoint loading; greedy next-token generation; bounded prompt/context handling; cooperative cancellation; and a 128-token generation cap.
- Add a final-position-only logits path so generation avoids allocating the full sequence-by-vocabulary logits matrix on every token; verify it matches the last row of the reference forward pass.
- Load only explicitly staged artifacts from data/models/active. Reject incomplete, corrupt, mismatched, or oversized artifacts; never substitute random weights or remote inference. If no model is installed, preserve the usable conversation UI and report that no model is configured.
- Add a Native Model Workshop Model tab describing the active artifact contract and low-memory checkpoint limit, plus tests for native checkpoint loading, generation bounds, incomplete artifacts, and lossy UTF-8 decoding.
- Fix: assistant replies are collected every frame, so navigating away from the Assistant page cannot leave a finished reply unsaved.
- Add a Stop button and cooperative request cancellation. Cancelled queued requests are skipped; cancelled output is discarded; the user question remains in history.
- Fix: blank model replies are reported rather than saved as empty messages.
- Bound the in-memory conversation view to the 200-message reload window while retaining full history in SQLite.
- Add tests for real queued cancellation, rejected-send rollback, in-flight cancellation, blank replies, history bounds, and conversation storage.

- Add disk-backed token-corpus training batches and explicit-approval conversation dataset preparation with source-level split isolation. Training reads bounded token batches from disk, but conversation preparation still materializes approved examples and encoded split tokens in memory; use modest datasets on low-memory devices. The engine milestone does not yet wire training controls, disk-backed validation, checkpoint promotion, or native Assistant inference into the desktop UI.
- Connect the local dataset-preparation module to the desktop Model Workshop → Training. Users can enter local UTF-8 source paths, provenance/license/language/date metadata, choose an output directory, and explicitly authorize private data before preparation.
- Export the dataset-preparation API and update the dataset guide and README with the active GUI workflow and its memory/training limitations.

- Connect the Model Workshop → Training to a background native training worker: learn a byte-BPE tokenizer from the selected train split, write a disk-backed token corpus, train a small CPU Transformer, and save resumable checkpoints.
- Add live training metrics and in-run pause/resume/stop controls. Stop requests are honored between optimizer steps and preserve the latest checkpoint.
- Evaluate held-out validation and test splits before presenting a candidate. Explicit promotion verifies tokenizer/manifest/checkpoint compatibility and atomically swaps the active artifact directory while preserving the previous model as a rollback directory.
- Add a low-memory starter profile with strict source-split byte limits, bounded sequence batches, and no automatic promotion. Restart Dragon after promotion to load the newly active model.

## [0.2.9] - 2026-12-07
- Add non-blocking background update discovery with six-hour polling when enabled, manual checks, channel/platform/minimum-version validation, and an in-app update status.
- Add explicit in-app download, signature/hash verification, pre-install backup, and restart handoff through the independent updater; automatic checks remain opt-in and installs require user confirmation.
- Add a Windows/Linux release workflow that builds bootstrap bundles, creates target-specific signed manifests, and publishes only binaries/manifests to a configured public release repository.
- Add local Ed25519 key generation, manifest signing tooling, signing tests, and a guide that keeps the private seed out of source control and client configuration.
- Fix manual update status retention so a completed check remains visible instead of being overwritten by the initial disabled state.

- Add compact binary checkpoints for model weights and AdamW moments, with versioned metadata, streaming SHA-256 integrity verification, tokenizer/dataset compatibility checks, finite-state validation, backup-aware replacement, and automatic fallback when the primary checkpoint is invalid.
- Add resumable corpus training from an exact deterministic batch cursor, periodic checkpoint callbacks, and graceful stop handling between optimizer steps.
- Verify checkpoint round trips, corruption/truncation rejection, backup retention, and exact equivalence between interrupted/resumed and uninterrupted training.

- Add a bounded deterministic corpus training runner that repeats sequential token batches for a configured update count.
- Add capped held-out validation and per-step loss, gradient norm, learning-rate, token-throughput, and elapsed-time metrics.
- Preserve model errors in runner results and test training progress, validation non-mutation, context limits, and undersized corpora.

- Add a transactional model `train_step` that applies AdamW to the full tied-embedding decoder using the configured learning-rate schedule.
- Keep model parameters and optimizer moments unchanged when a training update fails; test successful updates and optimizer-state restoration.
- Export structured training-step results and document that corpus orchestration, validation, and checkpoints remain pending.

- Add whole-model next-token loss backpropagation through final RMSNorm, all decoder blocks, and the tied input/output embedding table.
- Accumulate tied embedding gradients from both output projection and input lookup paths; verify a shared embedding gradient against finite differences.
- Return structured model gradients without mutating model weights; optimizer-driven training loop remains pending.

- Compose operation-level derivatives into a complete pre-norm decoder-block backward pass, including both residual paths and all block parameter gradients.
- Add finite-difference checks for decoder-block input and parameter gradients; whole-model backpropagation remains pending.
- Add explicit reverse-mode gradients for matrix multiplication, learned-scale RMSNorm, RoPE, causal multi-head attention, and SwiGLU.
- Add finite-difference checks for the operation-level backward functions; full decoder-block/model gradient composition remains pending.
- Add native LLM training primitives: stable next-token cross-entropy and logits gradients, sequential token batching, global gradient clipping, warmup/cosine learning-rate scheduling, and AdamW with serializable optimizer state.
- Verify the cross-entropy logits derivative against finite differences.
- Document that full Transformer backpropagation, end-to-end training, model checkpoints, and production inference remain pending.

- Add Dragon's first complete decoder-only Transformer forward pass with deterministic initialization, tied embeddings, per-position logits, and greedy next-token selection.
- Enforce a conservative reference-model parameter ceiling and validate token IDs, empty inputs, and context bounds before inference.
- Keep the untrained reference model separate from the Assistant UI; training, checkpoint loading, and useful generation are not yet available.
- Extend decoder tests for finite logits, reproducibility, causality, greedy token bounds, invalid inputs, context overflow, and model-size limits.

- Begin Dragon's from-scratch LLM program with a deterministic byte-level BPE tokenizer and validated decoder-only Transformer configuration; no pretrained weights or external model runtime are used by these foundations.
- Document staged model, training, evaluation, data provenance, checkpoint recovery, and local deployment requirements.
- Fix a mutability error in the coordination restart regression test that caused both Windows and Ubuntu CI checks to fail.

- Integrated the local Assistant conversation view and persistent chat history into the current Dragon mainline.
- Added a bounded inference worker interface for Dragon's future native model.
- Prevented queue rejection from leaving a phantom persisted user message; rejected submissions roll back their message row and remain in the input box.
- Removed the hard-coded ChatML assumption; prompt serialization belongs to the selected model backend.
