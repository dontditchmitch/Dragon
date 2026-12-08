use crate::{
    assistant::Assistant, backup::BackupManager, config::{AppPaths, Settings},
    core::Identity, hardware::HardwareSnapshot, memory::Database,
    network::NodeState, peer_security::PeerSecurity,
    update_service::{UpdateService, UpdateStatus},
    intelligence::{prepare_dataset, DatasetPrepareRequest, TrainingMetrics},
    intelligence::training_service::{find_resumable_runs, promote_candidate, TrainingEvent, TrainingJob, TrainingJobConfig, TrainingRunInfo},
};
use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page { Overview, Assistant, Personality, Training, Agents, Tasks, Memory, Network, Files, Models, Health, Changelog, Updates, Settings }

pub struct DragonApp {
    identity: Identity,
    hardware: HardwareSnapshot,
    node: NodeState,
    database: Database,
    settings: Settings,
    peer_security: PeerSecurity,
    assistant: Assistant,
    update_service: UpdateService,
    update_status: UpdateStatus,
    status: String,
    page: Page,
    dataset_name: String,
    dataset_description: String,
    dataset_license: String,
    dataset_language: String,
    dataset_collected_on: String,
    dataset_source_paths: String,
    dataset_output_dir: String,
    dataset_contains_private: bool,
    dataset_private_authorized: bool,
    personality_rows: Vec<crate::memory::PersonalityRow>,
    personality_proposals: Vec<crate::memory::ProposalRow>,
    personality_readings: Vec<crate::personality::StateReading>,
    personality_notes: Vec<String>,
    personality_file: String,
    personality_status: Option<String>,
    dataset_status: Option<String>,
    /// Receives the final status of a background dataset-preparation run.
    dataset_job: Option<std::sync::mpsc::Receiver<String>>,
    training_job: Option<TrainingJob>,
    training_status: String,
    training_progress: Option<TrainingMetrics>,
    training_steps: String,
    training_paused: bool,
    training_candidate: Option<std::path::PathBuf>,
    training_validation_loss: Option<f32>,
    training_test_loss: Option<f32>,
    resumable_runs: Vec<TrainingRunInfo>,
    resume_runs_status: String,
}

impl DragonApp {
    pub fn new(identity: Identity, hardware: HardwareSnapshot, node: NodeState,
        database: Database, settings: Settings, peer_security: PeerSecurity, assistant: Assistant,
        update_service: UpdateService) -> Self {
        let mut app = Self { identity, hardware, node, database, settings,
            peer_security, assistant, update_service, update_status: UpdateStatus::Disabled,
            status: "Core initialized".into(), page: Page::Overview,
            dataset_name: "Dragon local corpus".into(),
            dataset_description: String::new(),
            dataset_license: String::new(),
            dataset_language: "en".into(),
            dataset_collected_on: chrono::Utc::now().format("%Y-%m-%d").to_string(),
            dataset_source_paths: String::new(),
            dataset_output_dir: String::new(),
            dataset_contains_private: false,
            dataset_private_authorized: false,
            dataset_status: None,
            dataset_job: None,
            training_job: None,
            training_status: "No training run started".into(),
            training_progress: None,
            training_steps: "500".into(),
            training_paused: false,
            training_candidate: None,
            training_validation_loss: None,
            training_test_loss: None,
            resumable_runs: Vec::new(),
            resume_runs_status: "Saved runs have not been scanned yet.".into(),
            personality_rows: Vec::new(),
            personality_proposals: Vec::new(),
            personality_readings: Vec::new(),
            personality_notes: Vec::new(),
            personality_file: String::new(),
            personality_status: None,
        };
        app.reload_personality();
        app
    }

    /// Reload stored traits and hand the resulting style note to the Assistant.
    fn reload_personality(&mut self) {
        match self.database.list_weight_proposals() {
            Ok(rows) => self.personality_proposals = rows,
            Err(error) => self.personality_status = Some(format!("Could not load proposals: {error}")),
        }
        match self.database.list_personality_traits() {
            Ok(rows) => {
                self.assistant.set_style_note(crate::personality::style_note(&rows));
                self.personality_rows = rows;
            }
            Err(error) => self.personality_status = Some(format!("Could not load the personality profile: {error}")),
        }
    }

    fn dataset_dir_for_personality(&self) -> Option<std::path::PathBuf> {
        let dir = self.dataset_output_dir.trim();
        if dir.is_empty() { None } else { Some(std::path::PathBuf::from(dir)) }
    }

    fn refresh_personality(&mut self) {
        let dir = self.dataset_dir_for_personality();
        self.personality_status = Some(match crate::agents::refresh_via_submanager(&self.database, dir.as_deref()) {
            Ok(summary) => {
                self.personality_readings = summary.readings;
                self.personality_notes = summary.notes;
                format!(
                    "SubManager review finished: {} derived trait(s), {} new weight-shift proposal(s) awaiting your decision.",
                    summary.derived_traits, summary.proposals_added
                )
            }
            Err(error) => format!("Refresh failed: {error:#}"),
        });
        self.reload_personality();
    }

    fn personality_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Personality profile");
        ui.label("Traits and quirks colour how Dragon writes its replies: tone and manner only. They never change what Dragon is allowed to do and never override honesty or safety checks.");
        ui.add_space(6.0);
        ui.label("Sources: files you submit, plus automatic simple statistics over your own stored memories and chat messages and over your prepared training text. Derived traits are generic phrases; no message text is copied into the profile. Switch any trait off with its checkbox.");
        ui.add_space(8.0);

        ui.heading("Submit a trait file");
        ui.label("A UTF-8 text file up to 64 KiB. Lines starting with `trait:` or `quirk:` (or `- `) are read; everything else is ignored. Separate several files with a semicolon.");
        ui.add(egui::TextEdit::singleline(&mut self.personality_file).desired_width(f32::INFINITY)
            .hint_text(r#"C:\Profiles\dragon-traits.txt"#));
        ui.horizontal(|ui| {
            let can_import = !self.personality_file.trim().is_empty();
            if ui.add_enabled(can_import, egui::Button::new("Import trait file")).clicked() {
                let mut messages = Vec::new();
                for path in self.personality_file.split(';').map(str::trim).filter(|p| !p.is_empty()) {
                    messages.push(match crate::personality::import_trait_file(&self.database, std::path::Path::new(path)) {
                        Ok(added) => format!("{path}: {added} new trait(s)"),
                        Err(error) => format!("{path}: {error:#}"),
                    });
                }
                self.personality_status = Some(messages.join(" | "));
                self.reload_personality();
            }
            if ui.button("Refresh from memories and training data").clicked() {
                self.refresh_personality();
            }
        });
        if let Some(status) = &self.personality_status {
            ui.add_space(4.0);
            ui.label(status);
        }

        ui.add_space(10.0);
        ui.heading("Current profile");
        if self.personality_rows.is_empty() {
            ui.label("No traits yet. Submit a file, or chat a little so Dragon has something to learn your style from.");
        }
        let mut toggle: Option<(String, bool)> = None;
        let mut remove: Option<String> = None;
        for row in &self.personality_rows {
            ui.horizontal(|ui| {
                let mut enabled = row.enabled;
                if ui.checkbox(&mut enabled, "").changed() {
                    toggle = Some((row.id.clone(), enabled));
                }
                ui.label(format!("[{}] {}", row.kind, row.text));
                ui.weak(match row.source.as_str() {
                    "submitted" => "from a submitted file",
                    "memory" => "from memories",
                    _ => "from training data",
                });
                if row.source == "submitted" && ui.small_button("Remove").clicked() {
                    remove = Some(row.id.clone());
                }
            });
        }
        let mut changed = false;
        if let Some((id, enabled)) = toggle {
            if let Err(error) = self.database.set_personality_trait_enabled(&id, enabled) {
                self.personality_status = Some(format!("Could not update trait: {error}"));
            }
            changed = true;
        }
        if let Some(id) = remove {
            if let Err(error) = self.database.delete_personality_trait(&id) {
                self.personality_status = Some(format!("Could not remove trait: {error}"));
            }
            changed = true;
        }
        if changed { self.reload_personality(); }

        ui.add_space(10.0);
        ui.heading("SubManager: emotion and state map");
        ui.label("The SubManager is an agent that talks only to the Manager. It reads your memories and training text against this map and can only propose model changes; it cannot change weights itself.");
        egui::CollapsingHeader::new("Emotion and state map").show(ui, |ui| {
            for state in crate::personality::EMOTION_MAP {
                let valence = match state.valence { 1 => "positive", 0 => "neutral", _ => "negative" };
                ui.label(format!("{} ({valence}): {}", state.name, state.cues.join(", ")));
            }
        });
        if !self.personality_readings.is_empty() {
            ui.label("Latest reading from your memories:");
            for reading in &self.personality_readings {
                ui.label(format!("• {}: {:.0}% of {} samples", reading.name, reading.share * 100.0, reading.sample_count));
            }
        }
        for note in &self.personality_notes {
            ui.weak(note);
        }

        ui.add_space(6.0);
        ui.heading("Weight-shift proposals");
        ui.label("Approving a proposal records your consent for a future evaluated fine-tuning run. It does not change the model. Any real change still goes through training, evaluation, promotion and rollback.");
        if self.personality_proposals.is_empty() {
            ui.label("No proposals.");
        }
        let mut decision: Option<(String, bool)> = None;
        for proposal in &self.personality_proposals {
            ui.group(|ui| {
                ui.label(format!("{} — {}", proposal.state, proposal.status));
                ui.label(&proposal.rationale);
                if proposal.status == "pending" {
                    ui.horizontal(|ui| {
                        if ui.button("Approve").clicked() { decision = Some((proposal.id.clone(), true)); }
                        if ui.button("Reject").clicked() { decision = Some((proposal.id.clone(), false)); }
                    });
                }
            });
        }
        if let Some((id, approved)) = decision {
            if let Err(error) = self.database.decide_weight_proposal(&id, approved) {
                self.personality_status = Some(format!("Could not record decision: {error}"));
            }
            self.reload_personality();
        }

        ui.add_space(10.0);
        ui.heading("What the Assistant receives");
        match crate::personality::style_note(&self.personality_rows) {
            Some(note) => { ui.monospace(note); }
            None => { ui.label("Nothing: no enabled traits."); }
        }
        ui.weak("The current small native models have a short context window, so the note is kept brief and its effect on replies will be modest.");
    }

    fn models_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dragon Native Models");
        ui.label(format!("Assistant backend: {}", self.assistant.model_name()));
        ui.add_space(8.0);
        ui.heading("Active model artifacts");
        ui.monospace("data/models/active/");
        ui.label("Dragon loads a model only when all three files are present and their fingerprints match:");
        ui.label("• tokenizer.json — Dragon byte-BPE tokenizer");
        ui.label("• dataset-manifest.json — exact training dataset manifest");
        ui.label("• model.ckpt — integrity-checked native checkpoint");
        ui.add_space(8.0);
        ui.label("The checkpoint must have been trained with the matching tokenizer and dataset manifest. A missing or invalid artifact is never replaced with random weights or a remote model.");
        ui.label("For low-memory systems, active inference checkpoints are limited to approximately 400 MiB on disk. Generation currently uses deterministic greedy decoding and is capped at 128 tokens.");
        ui.add_space(8.0);
        ui.label("If no trained model is installed, the Assistant remains available as a conversation/history interface and reports that no model is configured.");
    }

    fn updates_page(&mut self, ui: &mut egui::Ui) {
        self.update_service.poll(&mut self.update_status);
        ui.heading("Dragon Updates");
        ui.label(format!("Installed version: {}", env!("CARGO_PKG_VERSION")));
        ui.label(format!("Update channel: {}", self.settings.update_channel));
        ui.add_space(8.0);

        match &self.update_status {
            UpdateStatus::Disabled => {
                ui.label("Automatic background checks are disabled. You can still check manually.");
            }
            UpdateStatus::NotConfigured => {
                ui.label("Update source not configured. Add a trusted HTTPS manifest URL and Ed25519 public key in config/dragon.toml.");
            }
            UpdateStatus::Checking => {
                ui.label("Checking the signed release manifest…");
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
            }
            UpdateStatus::UpToDate { version } => {
                ui.label(format!("Dragon is up to date ({version})."));
            }
            UpdateStatus::Available(release) => {
                ui.colored_label(egui::Color32::from_rgb(80, 170, 110),
                    format!("Update available: {}", release.version));
                if !release.release_notes.trim().is_empty() {
                    ui.label(&release.release_notes);
                }
            }
            UpdateStatus::Failed(error) => {
                ui.colored_label(egui::Color32::from_rgb(200, 80, 60),
                    format!("Update check failed: {error}"));
            }
        }

        ui.add_space(8.0);
        let configured = !self.settings.update_manifest_url.trim().is_empty()
            && !self.settings.update_public_key_hex.trim().is_empty();
        let mut check_now = false;
        let mut apply_now = false;
        ui.horizontal(|ui| {
            if ui.add_enabled(configured, egui::Button::new("Check now")).clicked() {
                check_now = true;
            }
            if matches!(&self.update_status, UpdateStatus::Available(_))
                && ui.button("Download, verify & restart").clicked()
            {
                apply_now = true;
            }
        });
        if check_now {
            self.update_service.request_check();
            self.update_status = UpdateStatus::Checking;
        }
        if apply_now {
            self.update_status = UpdateStatus::Checking;
            let result = (|| -> anyhow::Result<bool> {
                let paths = AppPaths::discover()?;
                let backups = BackupManager::new(&paths);
                crate::update_flow::stage_and_handoff(
                    &paths, &self.settings, &self.database, &backups
                )
            })();
            match result {
                Ok(true) => {
                    ui.label("Verified update staged. Dragon is closing so the independent updater can replace the executable.");
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
                Ok(false) => {
                    self.update_status = UpdateStatus::Failed(
                        "No update was staged. Check the update source and installed version.".into()
                    );
                }
                Err(error) => {
                    self.update_status = UpdateStatus::Failed(format!("{error:#}"));
                }
            }
        }

        ui.add_space(12.0);
        ui.heading("How delivery works");
        ui.label("Dragon checks signed release metadata in the background every six hours when automatic checks are enabled.");
        ui.label("A compatible update is downloaded only after you choose Download, verify & restart. The package is hash-checked, a recovery backup is created, and the separate updater performs the executable swap after Dragon exits.");
        ui.label("The previous executable is retained for rollback if the new build fails its startup health check.");
        ui.add_space(8.0);
        ui.heading("Safety policy");
        ui.label("• Ed25519 signatures and SHA-256 package hashes are verified.");
        ui.label("• OS/architecture, release channel, version, and minimum-version constraints are checked.");
        ui.label("• Update checks never replace a running executable.");
        ui.label("• Installation requires an explicit action and a fresh backup.");
        ui.label("• The publisher must provide a signed manifest and a directly executable platform package.");
    }

    fn assistant_page(&mut self, ui: &mut egui::Ui) {
        // Replies are collected every frame in `update`, so they are saved and
        // shown even if the user opened another page while Dragon was answering.
        let busy = self.assistant.is_busy();
        let stopping = self.assistant.is_cancelling();

        ui.heading("Assistant");
        ui.label(format!("Model: {}", self.assistant.model_name()));
        ui.separator();

        let history_height = (ui.available_height() - 110.0).max(80.0);
        egui::ScrollArea::vertical()
            .max_height(history_height)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if self.assistant.messages.is_empty() {
                    ui.label("No messages yet.");
                }
                for message in &self.assistant.messages {
                    ui.group(|ui| {
                        ui.strong(message.role.label());
                        ui.label(&message.content);
                    });
                }
                if busy {
                    ui.label(if stopping { "Stopping…" } else { "Dragon is thinking…" });
                }
            });

        if let Some(notice) = &self.assistant.notice {
            ui.colored_label(egui::Color32::from_rgb(200, 80, 60), notice.as_str());
        }
        ui.separator();

        let mut send_requested = false;
        let mut stop_requested = false;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 90.0).max(120.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.assistant.input)
                    .desired_rows(3)
                    .desired_width(width)
                    .hint_text("Message Dragon…"),
            );
            if busy {
                let label = if stopping { "Stopping…" } else { "Stop" };
                if ui.add_enabled(!stopping, egui::Button::new(label)).clicked() {
                    stop_requested = true;
                }
            } else {
                let can_send = !self.assistant.input.trim().is_empty();
                if ui.add_enabled(can_send, egui::Button::new("Send")).clicked() {
                    send_requested = true;
                }
            }
        });

        if stop_requested {
            self.assistant.cancel();
        }

        if send_requested {
            let text = std::mem::take(&mut self.assistant.input);
            self.assistant.notice = None;
            if let Err(error) = self.assistant.send(&self.database, &text) {
                // Keep what the user typed so a rejected message is not lost.
                self.assistant.input = text;
                self.assistant.notice = Some(format!("{error:#}"));
            }
        }
    }

    /// Dataset intake is active; model training and Assistant promotion remain
    /// deliberately disabled until token streaming and evaluation are integrated.
    fn poll_dataset_job(&mut self) {
        let Some(receiver) = &self.dataset_job else { return };
        match receiver.try_recv() {
            Ok(status) => {
                let prepared = status.starts_with("Prepared");
                self.dataset_status = Some(status);
                self.dataset_job = None;
                // New training text is available: refresh the derived style traits.
                if prepared { self.refresh_personality(); }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.dataset_status = Some("Dataset preparation failed: the worker exited unexpectedly. See the logs for details.".into());
                self.dataset_job = None;
            }
        }
    }

    fn poll_training(&mut self) {
        let mut received = Vec::new();
        let mut worker_gone = false;
        if let Some(job) = &self.training_job {
            loop {
                match job.try_recv() {
                    Ok(event) => received.push(event),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        worker_gone = true;
                        break;
                    }
                }
            }
        }
        for event in received {
            match event {
                TrainingEvent::Preparing(message) => self.training_status = message,
                TrainingEvent::Progress(metrics) => {
                    self.training_status = format!("Training step {}", metrics.optimizer_step);
                    self.training_progress = Some(metrics);
                }
                TrainingEvent::Paused => self.training_status = "Training paused".into(),
                TrainingEvent::Resumed => self.training_status = "Training resumed".into(),
                TrainingEvent::CandidateReady { run_dir, steps, validation_loss, test_loss, tokens_per_second } => {
                    self.training_status = if tokens_per_second > 0.0 {
                        format!("Candidate evaluated successfully: {steps} total steps, {tokens_per_second:.1} tokens/sec in the latest run segment")
                    } else {
                        format!("Candidate evaluated successfully: {steps} total steps; no additional training was needed before evaluation")
                    };
                    self.training_candidate = Some(run_dir);
                    self.training_validation_loss = Some(validation_loss);
                    self.training_test_loss = Some(test_loss);
                    self.training_job = None;
                    self.training_paused = false;
                }
                TrainingEvent::Stopped { checkpoint, steps } => {
                    let saved = checkpoint.filter(|_| steps > 0);
                    self.training_status = format!(
                        "Training stopped after {steps} steps. Checkpoint: {}. This run is not eligible for promotion.",
                        saved.map(|path| path.display().to_string()).unwrap_or_else(|| "not saved".into())
                    );
                    self.training_job = None;
                    self.training_paused = false;
                }
                TrainingEvent::Failed(error) => {
                    self.training_status = format!("Training failed: {error}");
                    self.training_job = None;
                    self.training_paused = false;
                }
            }
        }
        if worker_gone && self.training_job.is_some() {
            self.training_status = "Training failed: the worker exited unexpectedly. See the logs for details.".into();
            self.training_job = None;
            self.training_paused = false;
        }
    }

    fn training_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dragon Model Training");
        ui.label("Prepare a local, provenance-tracked text corpus. Source data stays on this device.");
        ui.add_space(8.0);

        ui.group(|ui| {
            ui.heading("Training status");
            ui.label(&self.training_status);
            ui.label("Dragon trains its own small CPU Transformer from the prepared dataset. No pretrained weights or remote training service are used.");
            if let Some(metrics) = &self.training_progress {
                ui.add_space(4.0);
                egui::Grid::new("training_metrics").num_columns(2).striped(true).show(ui, |ui| {
                    ui.label("Step"); ui.label(metrics.optimizer_step.to_string()); ui.end_row();
                    ui.label("Training loss"); ui.label(format!("{:.5}", metrics.training_loss)); ui.end_row();
                    ui.label("Gradient norm"); ui.label(format!("{:.4}", metrics.gradient_norm)); ui.end_row();
                    ui.label("Learning rate"); ui.label(format!("{:.6}", metrics.learning_rate)); ui.end_row();
                    ui.label("Tokens processed"); ui.label(metrics.tokens_processed.to_string()); ui.end_row();
                    ui.label("Throughput"); ui.label(format!("{:.1} tokens/sec", metrics.tokens_per_second)); ui.end_row();
                    ui.label("Elapsed"); ui.label(format!("{:.1}s", metrics.elapsed_seconds)); ui.end_row();
                });
            }
        });

        ui.add_space(10.0);
        ui.heading("1. Import and prepare local text");
        ui.label("Enter one or more UTF-8 text file paths. Separate multiple paths with a semicolon.");
        ui.label("Each source file is limited to 256 MiB and each record to 1 MiB.");
        ui.horizontal(|ui| {
            ui.label("Dataset name");
            ui.text_edit_singleline(&mut self.dataset_name);
        });
        ui.horizontal(|ui| {
            ui.label("Source description");
            ui.text_edit_singleline(&mut self.dataset_description);
        });
        ui.horizontal(|ui| {
            ui.label("License / terms");
            ui.text_edit_singleline(&mut self.dataset_license);
        });
        ui.horizontal(|ui| {
            ui.label("Language");
            ui.text_edit_singleline(&mut self.dataset_language);
            ui.label("Collected on (YYYY-MM-DD)");
            ui.text_edit_singleline(&mut self.dataset_collected_on);
        });
        ui.label("Source file paths");
        ui.add(egui::TextEdit::multiline(&mut self.dataset_source_paths)
            .desired_rows(3).desired_width(f32::INFINITY)
            .hint_text(r#"C:\Datasets\corpus.txt; D:\Data\more-text.txt"#));
        ui.label("Prepared dataset output directory");
        ui.text_edit_singleline(&mut self.dataset_output_dir);
        ui.checkbox(&mut self.dataset_contains_private, "This dataset contains private or personal data");
        if self.dataset_contains_private {
            ui.checkbox(&mut self.dataset_private_authorized,
                "I have explicit authorization to use this private data for model training");
        } else {
            self.dataset_private_authorized = false;
        }

        let can_prepare = self.training_job.is_none()
            && self.dataset_job.is_none()
            && !self.dataset_name.trim().is_empty()
            && !self.dataset_description.trim().is_empty()
            && !self.dataset_license.trim().is_empty()
            && !self.dataset_language.trim().is_empty()
            && !self.dataset_source_paths.trim().is_empty()
            && !self.dataset_output_dir.trim().is_empty()
            && (!self.dataset_contains_private || self.dataset_private_authorized);
        if ui.add_enabled(can_prepare, egui::Button::new("Prepare dataset and create manifest")).clicked() {
            let source_files = self.dataset_source_paths.split(';')
                .map(str::trim).filter(|path| !path.is_empty())
                .map(std::path::PathBuf::from).collect::<Vec<_>>();
            let request = DatasetPrepareRequest {
                name: self.dataset_name.clone(),
                source_description: self.dataset_description.clone(),
                license: self.dataset_license.clone(),
                language: self.dataset_language.clone(),
                collected_on: self.dataset_collected_on.clone(),
                contains_private_data: self.dataset_contains_private,
                private_data_authorized: self.dataset_private_authorized,
                source_files,
                output_dir: self.dataset_output_dir.trim().into(),
            };
            // Preparation hashes and reads up to 256 MiB per source, so it runs on a
            // worker thread; running it here would freeze the whole window.
            let (sender, receiver) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new()
                .name("dragon-dataset-prepare".into())
                .spawn(move || {
                    let status = match prepare_dataset(&request) {
                        Ok(summary) => format!(
                            "Prepared: {} records kept, {} duplicates removed. Train {}, validation {}, test {}. Manifest: {}",
                            summary.records_kept, summary.duplicates_removed, summary.train_records,
                            summary.validation_records, summary.test_records, summary.manifest_path.display()
                        ),
                        Err(error) => format!("Dataset preparation failed: {error}"),
                    };
                    let _ = sender.send(status);
                });
            match spawned {
                Ok(_) => {
                    self.dataset_job = Some(receiver);
                    self.dataset_status = Some("Preparing dataset… this can take a while for large files.".into());
                }
                Err(error) => self.dataset_status = Some(format!("Could not start dataset preparation: {error}")),
            }
        }
        if let Some(status) = &self.dataset_status {
            ui.add_space(6.0);
            ui.label(status);
        }

        ui.add_space(10.0);
        ui.heading("2. Train and evaluate a native model");
        ui.label("The first integrated training profile is intentionally small for CPU-only and low-memory devices: 512-token maximum vocabulary, 128-token context, 64 hidden dimensions, and 2 Transformer layers.");
        ui.label("For safety, this initial trainer accepts up to 2 MiB of training text and 512 KiB each for validation and test text. It uses bounded disk-backed batches and saves resumable checkpoints every 10 steps.");
        ui.horizontal(|ui| {
            ui.label("Total training steps");
            ui.add(egui::TextEdit::singleline(&mut self.training_steps).desired_width(100.0));
        });
        let steps = self.training_steps.trim().parse::<u64>().ok()
            .filter(|value| (1..=100_000).contains(value));
        let dataset_dir = std::path::PathBuf::from(self.dataset_output_dir.trim());
        let dataset_ready = ["dataset-manifest.json", "train.txt", "validation.txt", "test.txt"]
            .iter().all(|name| dataset_dir.join(name).is_file());
        let mut start_training = false;
        let mut pause_training = false;
        let mut resume_training = false;
        let mut stop_training = false;
        let mut promote = false;
        let mut refresh_runs = false;
        let mut resume_target: Option<std::path::PathBuf> = None;
        let mut restore_candidate_target: Option<(std::path::PathBuf, f32, f32)> = None;
        ui.horizontal_wrapped(|ui| {
            if self.training_job.is_none() {
                start_training = ui.add_enabled(
                    steps.is_some() && dataset_ready && self.dataset_job.is_none() && !self.dataset_output_dir.trim().is_empty(),
                    egui::Button::new("Start training")
                ).clicked();
            } else {
                if self.training_paused {
                    resume_training = ui.button("Resume").clicked();
                } else {
                    pause_training = ui.button("Pause").clicked();
                }
                stop_training = ui.button("Stop and save checkpoint").clicked();
            }
            if self.training_candidate.is_some() {
                promote = ui.button("Promote candidate to Assistant").clicked();
            }
        });

        ui.add_space(8.0);
        ui.group(|ui| {
            ui.heading("Saved runs and evaluated candidates");
            ui.label("Runs are stored locally with their tokenizer, dataset manifest, token corpora, and integrity-checked model/optimizer checkpoint.");
            if ui.add_enabled(self.training_job.is_none(), egui::Button::new("Scan saved runs")).clicked() { refresh_runs = true; }
            ui.label(&self.resume_runs_status);
            if self.resumable_runs.is_empty() {
                ui.label("No verified saved runs found. Interrupted runs appear after their first checkpoint; evaluated candidates remain available until promoted.");
            } else {
                for run in self.resumable_runs.iter().take(8) {
                    let name = run.run_dir.file_name().and_then(|v| v.to_str()).unwrap_or("saved run");
                    if run.status == "evaluated" {
                        if let (Some(validation), Some(test)) = (run.validation_loss, run.test_loss) {
                            let label = format!("Restore candidate {name} — validation {validation:.4}, test {test:.4}");
                            if self.training_job.is_some() {
                                ui.label(label);
                            } else if ui.button(label).clicked() {
                                restore_candidate_target = Some((run.run_dir.clone(), validation, test));
                            }
                        } else {
                            ui.label(format!("{name} — evaluated candidate is missing persisted metrics"));
                        }
                    } else {
                        let label = format!("Resume {name} — step {}/{} ({})", run.completed_steps, run.max_steps, run.status);
                        if self.training_job.is_some() {
                            ui.label(label);
                        } else if ui.button(label).clicked() {
                            resume_target = Some(run.run_dir.clone());
                        }
                    }
                }
            }
        });

        if refresh_runs {
            match AppPaths::discover() {
                Ok(paths) => match find_resumable_runs(paths.data.join("models").join("runs")) {
                    Ok(runs) => {
                        self.resume_runs_status = format!("Found {} verified saved run(s) and candidate(s).", runs.len());
                        self.resumable_runs = runs;
                    }
                    Err(error) => self.resume_runs_status = format!("Could not scan saved runs: {error}"),
                },
                Err(error) => self.resume_runs_status = format!("Could not resolve Dragon data directory: {error}"),
            }
        }

        if let Some((run_dir, validation_loss, test_loss)) = restore_candidate_target {
            self.training_candidate = Some(run_dir.clone());
            self.training_validation_loss = Some(validation_loss);
            self.training_test_loss = Some(test_loss);
            self.training_status = format!("Restored evaluated candidate {}. Review its held-out losses and promote only if appropriate.", run_dir.display());
        }

        if let Some(run_dir) = resume_target {
            match AppPaths::discover() {
                Ok(paths) => {
                    self.training_candidate = None;
                    self.training_progress = None;
                    self.training_validation_loss = None;
                    self.training_test_loss = None;
                    self.training_paused = false;
                    self.training_status = format!("Restoring saved run {}…", run_dir.display());
                    self.training_job = Some(TrainingJob::start(TrainingJobConfig {
                        dataset_dir: std::path::PathBuf::new(),
                        runs_dir: paths.data.join("models").join("runs"),
                        max_steps: steps.unwrap_or(500),
                        seed: 42,
                        resume_run: Some(run_dir),
                    }));
                }
                Err(error) => self.training_status = format!("Could not resolve Dragon data directory: {error}"),
            }
        }

        if start_training {
            match AppPaths::discover() {
                Ok(paths) => {
                    self.training_candidate = None;
                    self.training_progress = None;
                    self.training_validation_loss = None;
                    self.training_test_loss = None;
                    self.training_paused = false;
                    self.training_status = "Starting training worker…".into();
                    self.training_job = Some(TrainingJob::start(TrainingJobConfig {
                        dataset_dir,
                        runs_dir: paths.data.join("models").join("runs"),
                        max_steps: steps.unwrap(),
                        seed: 42,
                        resume_run: None,
                    }));
                }
                Err(error) => self.training_status = format!("Could not resolve Dragon data directory: {error}"),
            }
        }
        if pause_training {
            if let Some(job) = &self.training_job { job.pause(); }
            self.training_paused = true;
            self.training_status = "Pause requested; the worker will pause between training steps.".into();
        }
        if resume_training {
            if let Some(job) = &self.training_job { job.resume(); }
            self.training_paused = false;
            self.training_status = "Resume requested.".into();
        }
        if stop_training {
            if let Some(job) = &self.training_job { job.stop(); }
            self.training_status = "Stop requested; saving the latest safe checkpoint…".into();
        }
        if promote {
            if let Some(candidate) = self.training_candidate.clone() {
                match AppPaths::discover() {
                    Ok(paths) => {
                        let active = paths.data.join("models").join("active");
                        match promote_candidate(&candidate, &active) {
                            Ok(backup) => {
                                self.training_status = format!(
                                    "Candidate promoted. Restart Dragon to load it. Previous active model backup: {}",
                                    backup.map(|path| path.display().to_string()).unwrap_or_else(|| "none (first model)".into())
                                );
                                self.training_candidate = None;
                            }
                            Err(error) => self.training_status = format!("Promotion failed: {error}"),
                        }
                    }
                    Err(error) => self.training_status = format!("Could not resolve active model path: {error}"),
                }
            }
        }

        if self.training_candidate.is_some() {
            ui.add_space(6.0);
            ui.group(|ui| {
                ui.heading("Evaluated candidate");
                if let Some(loss) = self.training_validation_loss {
                    ui.label(format!("Validation loss: {loss:.5}"));
                }
                if let Some(loss) = self.training_test_loss {
                    ui.label(format!("Held-out test loss: {loss:.5}"));
                }
                ui.label("Promotion is explicit. Dragon preserves the previous active model as a rollback directory. Restart Dragon after promotion to load the new model.");
            });
        }

        ui.add_space(10.0);
        ui.heading("Privacy and data safety");
        ui.label("• Dragon never reads conversation history for training.");
        ui.label("• Private datasets require an explicit authorization acknowledgement.");
        ui.label("• Raw datasets and prepared splits remain at the paths you choose; they are not uploaded.");
        ui.label("• Dataset provenance, source hashes, split hashes, and record counts are stored in dataset-manifest.json.");
        ui.label("• Tokenizer, token corpora, and checkpoints are stored under Dragon's local data directory, not in Git.");
        ui.label("• Checkpoints are saved every 10 optimizer steps and after a stop request; the previous checkpoint is retained as a backup.");
        ui.label("• Restart Dragon, scan saved runs, and select Resume to restore model weights, AdamW moments, progress cursor, tokenizer, and exact token corpora.");
        ui.label("• Partial runs remain ineligible for promotion until resumed through the configured step limit and evaluated.");
    }

    fn placeholder(ui: &mut egui::Ui, title: &str, description: &str) {
        ui.heading(title);
        ui.add_space(8.0);
        ui.label(description);
        ui.add_space(12.0);
        ui.group(|ui| {
            ui.label("This capability is planned for a later Dragon release.");
            ui.label("Its functionality will be added in a later development stage.");
        });
    }

    fn overview(&self, ui: &mut egui::Ui) {
        ui.heading("Dragon Overview");
        ui.label(&self.status);
        ui.add_space(12.0);
        egui::Grid::new("status_grid").num_columns(2).striped(true).show(ui, |ui| {
            ui.label("Dragon identity"); ui.monospace(self.identity.dragon_id.to_string()); ui.end_row();
            ui.label("This installation"); ui.monospace(self.identity.instance_id.to_string()); ui.end_row();
            ui.label("Hostname"); ui.label(&self.identity.hostname); ui.end_row();
            ui.label("Role"); ui.label(format!("{:?}", self.node.role)); ui.end_row();
            ui.label("Current leader"); ui.monospace(if self.node.role == crate::network::Role::Standalone { "Not elected" } else { self.node.leader_instance.as_str() }); ui.end_row();
            ui.label("Connected instances"); ui.label(self.node.connected_instances.to_string()); ui.end_row();
            ui.label("CPU threads"); ui.label(self.hardware.logical_cpus.to_string()); ui.end_row();
            ui.label("Memory (MB)");
            ui.label(if self.hardware.total_memory_mb == 0 { "Not yet detected".into() }
                else { self.hardware.total_memory_mb.to_string() }); ui.end_row();
            ui.label("Platform"); ui.label(format!("{} / {}", self.hardware.os, self.hardware.architecture)); ui.end_row();
            ui.label("Stored memories"); ui.label(self.database.memory_count().unwrap_or(0).to_string()); ui.end_row();
        });
        ui.add_space(16.0);
        ui.heading("Runtime policy");
        ui.label(format!("CPU worker limit: {}", self.settings.cpu_worker_limit));
        ui.label(format!("Internet research: {}", if self.settings.allow_internet_research {
            "enabled by configuration" } else { "disabled" }));
        ui.label(format!("Destructive action approval: {}", self.settings.require_approval_for_destructive_actions));
        ui.add_space(8.0);
        ui.label("Local peer discovery is active; leadership and replication are not active yet.");
        ui.label("This installation is standalone. Main Body leadership is not active until consensus is implemented.");
    }
}

impl eframe::App for DragonApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_training();
        self.poll_dataset_job();
        if self.dataset_job.is_some() { ctx.request_repaint_after(std::time::Duration::from_millis(200)); }
        if self.training_job.is_some() { ctx.request_repaint_after(std::time::Duration::from_millis(200)); }
        // Keep the dashboard count derived from the current, expiring peer list.
        self.node.refresh_count();
        // egui only redraws on input; without this, peer counts, discovery status
        // and peer expiry would stay frozen until the mouse moves.
        ctx.request_repaint_after(std::time::Duration::from_secs(1));
        // Collect finished assistant replies on every page, not just the Assistant
        // page, so a reply is never left unsaved because the user looked elsewhere.
        self.assistant.poll(&self.database);
        if self.assistant.is_busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("🐉 Dragon");
                ui.separator();
                ui.label("Local-first autonomous assistant");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("{:?}", self.node.role));
                });
            });
        });

        egui::SidePanel::left("navigation").resizable(false).default_width(172.0).show(ctx, |ui| {
            ui.heading("Control Center");
            ui.separator();
            ui.selectable_value(&mut self.page, Page::Overview, "Overview");
            ui.selectable_value(&mut self.page, Page::Assistant, "Assistant");
            ui.selectable_value(&mut self.page, Page::Personality, "Personality");
            ui.selectable_value(&mut self.page, Page::Training, "Model Training");
            ui.selectable_value(&mut self.page, Page::Agents, "Agents");
            ui.selectable_value(&mut self.page, Page::Tasks, "Tasks");
            ui.selectable_value(&mut self.page, Page::Memory, "Memory");
            ui.selectable_value(&mut self.page, Page::Network, "Network");
            ui.selectable_value(&mut self.page, Page::Files, "Files & Server");
            ui.selectable_value(&mut self.page, Page::Models, "Models");
            ui.selectable_value(&mut self.page, Page::Health, "System Health");
            ui.selectable_value(&mut self.page, Page::Changelog, "Changelog");
            ui.selectable_value(&mut self.page, Page::Updates, "Updates");
            ui.selectable_value(&mut self.page, Page::Settings, "Settings");
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if self.page == Page::Assistant {
                self.assistant_page(ui);
                return;
            }
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                match self.page {
                    Page::Overview => self.overview(ui),
                    Page::Assistant => {},
                    Page::Personality => self.personality_page(ui),
                    Page::Training => self.training_page(ui),
                    Page::Agents => Self::placeholder(ui, "Agents", "Concurrent agent management and resource-aware scheduling will appear here."),
                    Page::Tasks => Self::placeholder(ui, "Tasks", "Task planning, execution status, checkpoints, and recovery will appear here."),
                    Page::Memory => Self::placeholder(ui, "Memory", "Shared and device-local memory browsing and management will appear here."),
                    Page::Network => {
                        ui.heading("Network & Connected Installations");
                        ui.label(self.node.discovery_status());
                        ui.add_space(8.0);
                        ui.label(format!("Dragon identity: {}", self.identity.dragon_id));
                        ui.label(format!("This installation: {}", self.identity.instance_id));
                        ui.label("Discovery scope: same Dragon identity on the local IPv4 broadcast network.");
                        ui.add_space(6.0);
                        ui.label("This installation public-key fingerprint (verify out of band):");
                        ui.monospace(self.peer_security.fingerprint());
                        ui.label(format!("Trusted peers: {}", self.peer_security.trusted_peers().map(|peers| peers.len()).unwrap_or(0)));
                        ui.label("Pairing is not automatic. A future pairing workflow will require explicit fingerprint confirmation.");
                        ui.add_space(12.0);
                        let peers = self.node.peers();
                        ui.heading(format!("Discovered peers ({})", peers.len()));
                        if peers.is_empty() { ui.label("No matching Dragon installations discovered yet."); }
                        for peer in peers {
                            ui.group(|ui| {
                                ui.horizontal(|ui| { ui.strong(&peer.hostname); ui.label("• discovered"); });
                                ui.monospace(peer.instance_id.to_string());
                                ui.label(format!("Address: {}", peer.address));
                                ui.label(format!("Protocol: {}", peer.protocol));
                            });
                        }
                        ui.add_space(12.0);
                        ui.heading("Security & leadership");
                        ui.label("Discovery beacons identify matching installations; they do not authorize a connection.");
                        ui.label("Persistent Ed25519 identity and a local trusted-peer registry are now available. Authenticated network sessions, encrypted transport, quorum election, and memory replication are not enabled in this build.");
                        ui.label("No automatic Main Body promotion is performed. This node remains standalone until the consensus layer is implemented.");
                    },
                    Page::Files => Self::placeholder(ui, "Files & Server", "The local file server, shared folders, and access controls will appear here."),
                    Page::Models => self.models_page(ui),
                    Page::Health => {
                        ui.heading("System Health & Recovery");
                        ui.label(format!("Diagnostic events recorded: {}", self.database.diagnostic_count().unwrap_or(0)));
                        ui.label("Automatic backup: startup check; daily thereafter; keeps the 7 newest snapshots.");
                        ui.label("Backup location: data/backups");
                        ui.label("Crash reports and rolling application logs: logs/");
                        ui.add_space(8.0);
                        ui.label("Backups include the SQLite database and core configuration/identity files.");
                        ui.label("Restore procedure: stop Dragon, preserve the current data folder, then restore a verified snapshot.");
                        ui.label("Self-repair is not enabled yet. Future repairs must test in isolation and preserve a rollback point.");
                    }
                    Page::Changelog => {
                        ui.heading("Dragon Changelog");
                        ui.label("0.2.8 — Authenticated Peer Foundation");
                        ui.label("• Added persistent per-installation Ed25519 signing identity.");
                        ui.label("• Added explicit fingerprint-confirmed peer approval and revocation primitives.");
                        ui.label("• Added signed challenge verification and trust-registry tests.");
                        ui.label("• Network discovery remains untrusted; encrypted sessions are not enabled.");
                        ui.add_space(8.0);
                        ui.label("0.2.7 — Network Discovery Stabilization");
                        ui.label("• Connected-instance count now refreshes from the live peer list.");
                        ui.label("• Discovery beacon send failures are visible in network status.");
                        ui.label("• Beacon validation rejects malformed, mismatched, self, and unsupported-protocol announcements.");
                        ui.label("• Added focused discovery validation tests.");
                        ui.add_space(8.0);
                        ui.label("0.2.6 — Distributed Update Foundation");
                        ui.label("• Added same-Dragon LAN discovery beacons and live peer status.");
                        ui.label("• Added stale peer expiry and discovery diagnostics.");
                        ui.label("• Preserved recovery and diagnostics from 0.1.1.");
                        ui.label("• Added verified database/configuration backup snapshots.");
                        ui.label("• Added seven-generation backup retention and daily startup checks.");
                        ui.label("• Added structured diagnostic-event storage.");
                        ui.label("• Added rolling application logs and panic crash reports.");
                        ui.label("• Added System Health and Changelog navigation pages.");
                        ui.label("• Added backup integrity verification before a snapshot is retained.");
                        ui.add_space(10.0);
                        ui.label("Known limitations: no in-app restore workflow, no automated self-repair, and no distributed backup replication yet.");
                    }
                    Page::Updates => self.updates_page(ui),
                    Page::Settings => Self::placeholder(ui, "Settings", "Application, privacy, network, and resource settings will appear here."),
                }
            });
        });

        egui::TopBottomPanel::bottom("footer").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Dragon {} — Authenticated Peer Foundation", env!("CARGO_PKG_VERSION")));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label("Local data • No cloud dependency");
                });
            });
        });
    }
}
