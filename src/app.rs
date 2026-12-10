use crate::{
    assistant::Assistant, backup::BackupManager, config::{AppPaths, Settings},
    core::Identity, hardware::HardwareSnapshot, memory::Database,
    network::NodeState, peer_security::PeerSecurity,
    update_service::{UpdateService, UpdateStatus},
    intelligence::{prepare_dataset, evaluate_prepared_dataset, collect_supported_text_files, DatasetPrepareRequest, TrainingMetrics, JsonFieldMapping, JsonDatasetPreview, preview_json_dataset, assess_instruction_dataset},
    intelligence::training_service::{find_resumable_runs, promote_candidate, TrainingEvent, TrainingJob, TrainingJobConfig, TrainingRunInfo},
    intelligence::{InstructionTrainingEvent, InstructionTrainingJob, InstructionTrainingJobConfig, promote_instruction_candidate},
};
use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page { Overview, Assistant, Workshop, Agents, Tasks, Memory, Network, Files, Health, Changelog, Updates, Settings }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkshopTab { Data, Training, Model }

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
    workshop_tab: WorkshopTab,
    dataset_name: String,
    dataset_description: String,
    dataset_license: String,
    dataset_language: String,
    dataset_collected_on: String,
    dataset_source_paths: String,
    dataset_output_dir: String,
    dataset_contains_private: bool,
    dataset_private_authorized: bool,
    dataset_status: Option<String>,
    dataset_training_approved: bool,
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
    sft_source_run: String,
    sft_dataset_dir: String,
    sft_steps: String,
    sft_resume_run: String,
    sft_job: Option<InstructionTrainingJob>,
    sft_candidate: Option<std::path::PathBuf>,
    sft_status: String,
    sft_progress: Option<crate::intelligence::InstructionTrainingMetrics>,
    sft_validation_loss: Option<f32>,
    sft_test_loss: Option<f32>,
    sft_input_jsonl: String,
    sft_json_source: String,
    sft_json_license: String,
    sft_json_mapping: JsonFieldMapping,
    sft_json_preview_job: Option<std::sync::mpsc::Receiver<Result<JsonDatasetPreview, String>>>,
    sft_json_preview: Option<JsonDatasetPreview>,
    sft_dataset_name: String,
    sft_language: String,
    sft_output_dir: String,
    sft_contains_private: bool,
    sft_private_authorized: bool,
    sft_prepare_job: Option<std::sync::mpsc::Receiver<String>>,
    sft_prepare_status: Option<String>,
    sft_training_approved: bool,
    personality_preference_input: String,
    personality_correction_input: String,
    selected_personality_thread_id: Option<String>,
}

/// Private conversation imports require explicit authorization; non-private
/// character profiles must remain importable without a privacy attestation.
fn can_add_personality_profile(contains_private: bool, private_authorized: bool) -> bool {
    !contains_private || private_authorized
}

/// Run untrusted document parsing away from the UI thread with a larger stack.
/// A parser panic is converted into an import error instead of taking down Dragon.
fn preview_json_dataset_safely(
    path: std::path::PathBuf,
    mapping: &JsonFieldMapping,
    source: &str,
    license: &str,
) -> Result<JsonDatasetPreview, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        preview_json_dataset(path, mapping, source, license)
    }))
    .map_err(|_| "Document parser encountered an unexpected panic; Dragon kept running. Check the source file and application logs.".to_owned())?
    .map_err(|error| error.to_string())
}

impl DragonApp {
    pub fn new(identity: Identity, hardware: HardwareSnapshot, node: NodeState,
        database: Database, settings: Settings, peer_security: PeerSecurity, assistant: Assistant,
        update_service: UpdateService) -> Self {
        Self { identity, hardware, node, database, settings,
            peer_security, assistant, update_service, update_status: UpdateStatus::Disabled,
            status: "Core initialized".into(), page: Page::Overview, workshop_tab: WorkshopTab::Data,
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
            dataset_training_approved: false,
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
            sft_source_run: String::new(), sft_dataset_dir: String::new(),
            sft_steps: "200".into(), sft_resume_run: String::new(), sft_job: None,
            sft_candidate: None, sft_status: "No SFT run started".into(),
            sft_progress: None, sft_validation_loss: None, sft_test_loss: None,
            sft_input_jsonl: String::new(), sft_json_source: "Local user import".into(), sft_json_license: "User-provided source; verify usage rights before training".into(),
            sft_json_mapping: JsonFieldMapping::defaults(), sft_json_preview_job: None, sft_json_preview: None,
            sft_dataset_name: "Dragon imported knowledge".into(),
            sft_language: "en".into(), sft_output_dir: AppPaths::discover().ok().map(|paths| paths.data.join("datasets").join("imports").display().to_string()).unwrap_or_default(),
            sft_contains_private: false, sft_private_authorized: false,
            sft_prepare_job: None, sft_prepare_status: None, sft_training_approved: false,
            personality_preference_input: String::new(),
            personality_correction_input: String::new(),
            selected_personality_thread_id: None,
        }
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
        ui.label("For low-memory systems, active inference checkpoints are limited to approximately 400 MiB on disk. Generation supports configurable temperature, top-p sampling, repetition penalty, and a reproducible seed; replies remain capped at 128 tokens.");
        ui.add_space(8.0);
        ui.label("If no trained model is installed, the Assistant remains available as a conversation/history interface and reports that no model is configured.");
    }

    fn settings_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Application Settings");
        ui.label("Configure signed GitHub updates for the Main Body host running this Dragon instance.");
        ui.add_space(10.0);

        ui.heading("Assistant generation");
        ui.label("These settings affect the next reply. Temperature 0 makes output deterministic; higher values increase variation.");
        ui.add(egui::Slider::new(&mut self.settings.generation_temperature, 0.0..=2.0).text("Temperature"));
        ui.add(egui::Slider::new(&mut self.settings.generation_top_p, 0.05..=1.0).text("Top-p"));
        ui.add(egui::Slider::new(&mut self.settings.generation_repetition_penalty, 1.0..=2.0).text("Repetition penalty"));
        ui.horizontal(|ui| {
            ui.label("Sampling seed");
            ui.add(egui::DragValue::new(&mut self.settings.generation_seed).speed(1));
        });
        ui.label("A fixed seed makes sampling reproducible for the same model and conversation.");
        ui.add_space(12.0);

        ui.heading("Main Body GitHub updates");
        ui.label("Update scope: this installation only. Connected Dragon instances are not updated or restarted.");
        ui.checkbox(&mut self.settings.auto_update_enabled, "Check for updates automatically");
        ui.label("When enabled, Dragon checks at startup and every six hours. Updates are never installed without your approval.");
        ui.add_space(6.0);
        ui.label("Signed manifest URL (HTTPS)");
        ui.add(egui::TextEdit::singleline(&mut self.settings.update_manifest_url)
            .desired_width(f32::INFINITY)
            .hint_text("https://raw.githubusercontent.com/OWNER/REPO/dragon-updates/updates/stable/manifest-windows-x86_64.json"));
        ui.label("Use the matching OS manifest under updates/stable, updates/beta, or updates/development on the dragon-updates branch.");
        ui.add_space(6.0);
        ui.label("Trusted Ed25519 public key (64 hexadecimal characters)");
        ui.add(egui::TextEdit::singleline(&mut self.settings.update_public_key_hex)
            .desired_width(f32::INFINITY)
            .password(true)
            .hint_text("Public key from UPDATE-PUBLIC-KEY.txt"));
        ui.label("Only the public verification key belongs here. Never enter or distribute the private signing key.");
        ui.add_space(6.0);
        egui::ComboBox::from_label("Update channel")
            .selected_text(&self.settings.update_channel)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.settings.update_channel, "stable".into(), "Stable");
                ui.selectable_value(&mut self.settings.update_channel, "beta".into(), "Beta");
                ui.selectable_value(&mut self.settings.update_channel, "development".into(), "Development");
            });
        ui.add_space(10.0);

        let mut save = false;
        ui.horizontal(|ui| {
            if ui.button("Save settings").clicked() { save = true; }
            if ui.button("Check for updates now").clicked() {
                self.update_service.request_check();
                self.update_status = UpdateStatus::Checking;
                self.page = Page::Updates;
            }
        });
        if save {            let result = (|| -> anyhow::Result<()> {                anyhow::ensure!(                    ["stable", "beta", "development"].contains(&self.settings.update_channel.as_str()),
                    "Choose a supported update channel."
                );
                if !self.settings.update_manifest_url.trim().is_empty() {
                    anyhow::ensure!(self.settings.update_manifest_url.starts_with("https://"),
                        "The update manifest URL must use HTTPS.");
                }
                if !self.settings.update_public_key_hex.trim().is_empty() {
                    anyhow::ensure!(self.settings.update_public_key_hex.len() == 64
                        && self.settings.update_public_key_hex.chars().all(|c| c.is_ascii_hexdigit()),
                        "The Ed25519 public key must contain exactly 64 hexadecimal characters.");
                }
                let generation = crate::assistant::GenerationOptions {
                    temperature: self.settings.generation_temperature,
                    top_p: self.settings.generation_top_p,
                    repetition_penalty: self.settings.generation_repetition_penalty,
                    seed: self.settings.generation_seed,
                }.validate()?;
                let paths = AppPaths::discover()?;
                paths.ensure()?;
                self.settings.save(&paths.config.join("dragon.toml"))?;
                self.assistant.configure_generation(generation)?;
                self.update_service = UpdateService::start(self.settings.clone());
                self.update_status = if self.settings.update_manifest_url.trim().is_empty()
                    || self.settings.update_public_key_hex.trim().is_empty() {
                    UpdateStatus::NotConfigured
                } else {
                    UpdateStatus::Disabled
                };
                Ok(())
            })();
            match result {
                Ok(()) => self.status = "Update settings saved.".into(),
                Err(error) => self.status = format!("Could not save update settings: {error:#}"),
            }
        }
        ui.add_space(8.0);
        ui.label(&self.status);
        ui.add_space(10.0);
        ui.heading("How to enable GitHub delivery");
        ui.label("After each signed tag release, the workflow refreshes a stable manifest URL on the public dragon-updates branch. Use the channel-specific URL so clients continue discovering future releases without changing their configuration.");
        ui.label("The source repository may be private, but client downloads must be hosted publicly because Dragon does not embed GitHub credentials.");
    }

    fn updates_page(&mut self, ui: &mut egui::Ui) {
        self.update_service.poll(&mut self.update_status);
        ui.heading("Main Body Updates");
        ui.label(format!("Update target: {} ({})", self.identity.hostname, self.identity.instance_id));
        ui.label("This operation updates only the current Main Body executable. It does not distribute packages to connected instances.");
        ui.label(format!("Installed version: {}", env!("DRAGON_BUILD_VERSION")));
        ui.label(format!("Update channel: {}", self.settings.update_channel));
        ui.add_space(8.0);

        match &self.update_status {
            UpdateStatus::Disabled => {
                ui.label("Automatic background checks are disabled. You can still check manually.");
            }
            UpdateStatus::NotConfigured => {
                ui.label("Update trust key is not configured in this build. Complete the one-time GitHub signing setup, then install the next packaged build.");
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
        ui.label("Dragon checks the latest signed package published from the main branch at startup and every six hours. It downloads a prebuilt executable; source code is never downloaded or compiled on this computer.");
        ui.label("A compatible update is downloaded only after you approve Download, verify & restart. The package is signature/hash-checked, a recovery backup is created, and the independent updater replaces this Main Body executable after Dragon exits.");
        ui.label("The previous executable is retained for rollback if the new build fails its startup health check. Connected instances are left untouched.");
        ui.add_space(8.0);
        ui.heading("Safety policy");
        ui.label("• Ed25519 signatures and SHA-256 package hashes are verified.");
        ui.label("• OS/architecture, release channel, version, and minimum-version constraints are checked.");
        ui.label("• Update checks never replace a running executable.");
        ui.label("• Installation requires an explicit action and a fresh backup.");
        ui.label("• The publisher must provide a signed manifest and a directly executable platform package.");
    }

    fn assistant_page(&mut self, ui: &mut egui::Ui) {
        // Conversation-first workspace: keep model and personality controls secondary.
        let busy = self.assistant.is_busy();
        let stopping = self.assistant.is_cancelling();
        let available = ui.available_size();
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_min_width(190.0);
                ui.set_max_width(210.0);
                ui.heading("Dragon");
                ui.label(if busy { "● Responding" } else if self.assistant.model_name().starts_with("none") { "○ Model unavailable" } else { "● Ready" });
                ui.separator();
                if ui.add_sized([ui.available_width(), 34.0], egui::Button::new("＋  New chat")).clicked() {
                    match self.assistant.start_new_conversation(&self.database) {
                        Ok(()) => self.assistant.notice = None,
                        Err(error) => self.assistant.notice = Some(format!("Could not start a new conversation: {error:#}")),
                    }
                }
                ui.add_space(8.0);
                ui.label("PERSONALITY");
                let profiles = self.assistant.personality_profiles().to_vec();
                let mut selected = self.assistant.active_personality_id().map(str::to_owned);
                egui::ComboBox::from_id_salt("assistant_personality_profile")
                    .selected_text(self.assistant.active_personality_name().unwrap_or("Dragon default"))
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut selected, None, "Dragon default");
                        for profile in &profiles {
                            ui.selectable_value(&mut selected, Some(profile.profile_id.clone()), &profile.name);
                        }
                    });
                if selected.as_deref() != self.assistant.active_personality_id() {
                    if let Err(error) = self.assistant.set_active_personality(selected.as_deref()) {
                        self.assistant.notice = Some(format!("Could not change personality: {error:#}"));
                    } else {
                        self.settings.active_personality_id = selected.clone();
                        if let Ok(paths) = AppPaths::discover() {
                            if paths.ensure().and_then(|_| self.settings.save(&paths.config.join("dragon.toml"))).is_err() {
                                self.assistant.notice = Some("Personality changed for this session but could not be saved.".into());
                            }
                        }
                    }
                }
                if let Some(profile_id) = self.assistant.active_personality_id().map(str::to_owned) {
                    let threads = self.assistant.personality_profiles().iter()
                        .find(|profile| profile.profile_id == profile_id)
                        .map(|profile| profile.conversation_threads.iter()
                            .map(|thread| (thread.thread_id.clone(), thread.thread_name.clone(), thread.turns.len()))
                            .collect::<Vec<_>>()).unwrap_or_default();
                    if !threads.is_empty() {
                        ui.add_space(8.0);
                        ui.label("IMPORTED CHATS");
                        egui::ComboBox::from_id_salt("assistant_imported_conversation")
                            .selected_text(self.selected_personality_thread_id.as_ref()
                                .and_then(|id| threads.iter().find(|thread| &thread.0 == id))
                                .map(|thread| thread.1.as_str()).unwrap_or("Choose a conversation"))
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                for (id, name, count) in &threads {
                                    ui.selectable_value(&mut self.selected_personality_thread_id, Some(id.clone()),
                                        format!("{name} ({count})"));
                                }
                            });
                        if ui.add_enabled(!busy && self.selected_personality_thread_id.is_some(),
                            egui::Button::new("Continue imported chat")).clicked() {
                            if let Some(thread_id) = self.selected_personality_thread_id.as_deref() {
                                if let Err(error) = self.assistant.open_personality_thread(&self.database, &profile_id, thread_id) {
                                    self.assistant.notice = Some(format!("Could not open imported conversation: {error:#}"));
                                }
                            }
                        }
                    }
                }
                ui.add_space(10.0);
                ui.separator();
                ui.label("MODEL");
                ui.label(self.assistant.model_name());
                ui.add_space(6.0);
                ui.label("Your conversations and imported knowledge stay on this device.");
                ui.add_space(8.0);
                if ui.button("Knowledge & Learning").clicked() { self.page = Page::Training; }
                if ui.button("Model settings").clicked() { self.page = Page::Models; }
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_min_width((available.x - 230.0).max(240.0));
                ui.set_max_width(f32::INFINITY);
                ui.horizontal(|ui| {
                    ui.heading(self.assistant.active_personality_name().unwrap_or("New conversation"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(if busy { "Generating…" } else { "Local conversation" });
                    });
                });
                ui.separator();
                let composer_height = 112.0;
                let history_height = (ui.available_height() - composer_height - 20.0).max(100.0);
                egui::ScrollArea::vertical()
                    .id_salt("dragon_chat_history")
                    .max_height(history_height)
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.add_space(8.0);
                        if self.assistant.messages.is_empty() && !busy {
                            ui.vertical_centered(|ui| {
                                ui.add_space(55.0);
                                ui.heading("What can I help with?");
                                ui.label("Ask Dragon a question, continue an imported conversation, or add knowledge.");
                                ui.add_space(20.0);
                            });
                        }
                        for message in &self.assistant.messages {
                            match message.role {
                                crate::assistant::ChatRole::User => {
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                                        egui::Frame::group(ui.style()).fill(ui.visuals().faint_bg_color)
                                            .inner_margin(egui::Margin::symmetric(14.0, 10.0))
                                            .show(ui, |ui| {
                                                ui.set_max_width(ui.available_width().min(620.0));
                                                ui.label(&message.content);
                                            });
                                    });
                                }
                                crate::assistant::ChatRole::Assistant => {
                                    ui.horizontal(|ui| { ui.strong("Dragon"); });
                                    egui::Frame::default().inner_margin(egui::Margin::symmetric(12.0, 5.0))
                                        .show(ui, |ui| {
                                            ui.set_max_width(ui.available_width().min(760.0));
                                            ui.label(&message.content);
                                        });
                                }
                                crate::assistant::ChatRole::System => {}
                            }
                            ui.add_space(10.0);
                        }
                        if busy {
                            let partial = self.assistant.streaming_reply();
                            ui.strong("Dragon");
                            if partial.is_empty() {
                                ui.label(if stopping { "Stopping…" } else { "Thinking…" });
                            } else {
                                ui.label(partial);
                            }
                        }
                    });
                if let Some(notice) = &self.assistant.notice {
                    ui.colored_label(egui::Color32::from_rgb(200, 80, 60), notice);
                }
                ui.add_space(6.0);
                egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(10.0)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let input_width = (ui.available_width() - 90.0).max(120.0);
                        let response = ui.add_sized([input_width, 66.0],
                            egui::TextEdit::multiline(&mut self.assistant.input)
                                .desired_rows(2).hint_text("Message Dragon…"));
                        let enter_send = response.has_focus() && ui.input(|input|
                            input.key_pressed(egui::Key::Enter) && !input.modifiers.shift);
                        let mut send = enter_send;
                        let mut stop = false;
                        if busy {
                            stop = ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping…" } else { "Stop" })).clicked();
                        } else {
                            send |= ui.add_enabled(!self.assistant.input.trim().is_empty(),
                                egui::Button::new("Send")).clicked();
                        }
                        if stop { self.assistant.cancel(); }
                        if send && !busy {
                            let text = std::mem::take(&mut self.assistant.input);
                            self.assistant.notice = None;
                            if let Err(error) = self.assistant.send(&self.database, &text) {
                                self.assistant.input = text;
                                self.assistant.notice = Some(format!("{error:#}"));
                            }
                        }
                    });
                    ui.label("Enter to send · Shift+Enter for a new line");
                });
                ui.collapsing("Personality & learning", |ui| {
                    if self.assistant.active_personality_id().is_none() {
                        ui.label("Choose a personality to review preferences and conversation-learning examples.");
                    } else {
                        ui.label("Conversation learning is reviewed and saved as examples. It never changes model weights automatically.");
                        if ui.button("Review recent conversation for learning").clicked() {
                            if let Err(error) = self.assistant.propose_conversation_learning() {
                                self.assistant.notice = Some(format!("Could not prepare learning proposal: {error:#}"));
                            }
                        }
                        if let Some(preview) = self.assistant.learning_proposal_preview() {
                            ui.monospace(preview);
                            ui.horizontal(|ui| {
                                if ui.button("Approve and save").clicked() {
                                    match self.assistant.approve_conversation_learning() {
                                        Ok(()) => self.assistant.notice = Some("Approved examples saved. No model retraining was started.".into()),
                                        Err(error) => self.assistant.notice = Some(format!("Could not save examples: {error:#}")),
                                    }
                                }
                                if ui.button("Discard").clicked() { self.assistant.discard_learning_proposal(); }
                            });
                        }
                    }
                });
            });
        });
    }

    /// Dataset intake is active; model training and Assistant promotion remain
    /// deliberately disabled until token streaming and evaluation are integrated.
    fn poll_dataset_job(&mut self) {
        let Some(receiver) = &self.dataset_job else { return };
        match receiver.try_recv() {
            Ok(status) => {
                self.dataset_status = Some(status);
                self.dataset_job = None;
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

    fn poll_sft_dataset(&mut self) {
        let preview_result = self.sft_json_preview_job.as_ref().map(|receiver| receiver.try_recv());
        match preview_result {
            Some(Ok(Ok(preview))) => { if !preview.personality_profiles.is_empty() { self.sft_contains_private = true; } self.sft_json_preview = Some(preview); self.sft_json_preview_job = None; }
            Some(Ok(Err(error))) => { self.sft_json_preview = None; self.sft_prepare_status = Some(format!("File preview failed: {error}")); self.sft_json_preview_job = None; }
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => {}
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => { self.sft_prepare_status = Some("JSON preview worker exited unexpectedly.".into()); self.sft_json_preview_job = None; }
        }
        let Some(receiver) = &self.sft_prepare_job else { return };
        match receiver.try_recv() {
            Ok(status) => {
                if status.starts_with("READINESS_") { self.sft_dataset_dir = self.sft_output_dir.clone(); self.sft_training_approved = false; }
                self.sft_prepare_status = Some(status);
                self.sft_prepare_job = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.sft_prepare_status = Some("Instruction dataset preparation failed: worker exited unexpectedly.".into());
                self.sft_prepare_job = None;
            }
        }
    }

    fn poll_sft(&mut self) {
        let mut received = Vec::new();
        let mut disconnected = false;
        if let Some(job) = &self.sft_job {
            loop {
                match job.try_recv() {
                    Ok(event) => received.push(event),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => { disconnected = true; break; }
                }
            }
        }
        for event in received {
            match event {
                InstructionTrainingEvent::Preparing(message) => self.sft_status = message,
                InstructionTrainingEvent::Progress(metrics) => {
                    self.sft_status = format!("SFT step {}", metrics.optimizer_step);
                    self.sft_progress = Some(metrics);
                }
                InstructionTrainingEvent::Paused => self.sft_status = "SFT paused".into(),
                InstructionTrainingEvent::Resumed => self.sft_status = "SFT resumed".into(),
                InstructionTrainingEvent::Stopped { run_dir, steps } => {
                    self.sft_status = format!("SFT stopped at step {steps}; resumable run: {}", run_dir.display());
                    self.sft_job = None;
                }
                InstructionTrainingEvent::CandidateReady { run_dir, steps, validation_loss, test_loss } => {
                    self.sft_status = format!("SFT candidate evaluated after {steps} steps.");
                    self.sft_candidate = Some(run_dir);
                    self.sft_validation_loss = Some(validation_loss);
                    self.sft_test_loss = Some(test_loss);
                    self.sft_job = None;
                }
                InstructionTrainingEvent::Failed(error) => {
                    self.sft_status = format!("SFT failed: {error}");
                    self.sft_job = None;
                }
            }
        }
        if disconnected && self.sft_job.is_some() {
            self.sft_status = "SFT worker exited unexpectedly; inspect logs and saved checkpoint.".into();
            self.sft_job = None;
        }
    }

    fn instruction_tuning_panel(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.heading("Add knowledge or a character");
        ui.label("Choose a JSON, JSONL, TXT, or Markdown file. Dragon detects the format and organizes conversations, personality details, and reference knowledge. Original files are never modified.");
        ui.label("Training is a separate, optional step. Importing a character does not change model weights.");
        ui.label("File path (you can also drop a file into this window):");
        if ui.text_edit_singleline(&mut self.sft_input_jsonl).changed() { self.sft_json_preview = None; self.sft_training_approved = false; self.sft_private_authorized = false; self.sft_contains_private = false; self.sft_prepare_status = None; }
        let mut mapping_changed = false;
        ui.collapsing("Advanced import options", |ui| {
            ui.label("Source and usage terms are saved with training datasets.");            ui.horizontal(|ui| {
                ui.label("Source"); if ui.text_edit_singleline(&mut self.sft_json_source).changed() { self.sft_json_preview = None; self.sft_training_approved = false; self.sft_private_authorized = false; self.sft_prepare_status = None; }
            });
            ui.horizontal(|ui| {                ui.label("License / terms"); if ui.text_edit_singleline(&mut self.sft_json_license).changed() { self.sft_json_preview = None; self.sft_training_approved = false; self.sft_private_authorized = false; self.sft_prepare_status = None; }
            });
            ui.separator();
            ui.label("Custom JSON field mapping (usually detected automatically):");            let mut field = |ui: &mut egui::Ui, label: &str, value: &mut Option<String>| {
                let mut changed = false;
                ui.horizontal(|ui| { ui.label(label); changed = ui.text_edit_singleline(value.get_or_insert_with(String::new)).changed(); });
                changed
            };
            mapping_changed |= field(ui, "Record array path", &mut self.sft_json_mapping.record_array);
            mapping_changed |= field(ui, "Source ID", &mut self.sft_json_mapping.source_id);
            mapping_changed |= field(ui, "Source", &mut self.sft_json_mapping.source);
            mapping_changed |= field(ui, "License", &mut self.sft_json_mapping.license);
            mapping_changed |= field(ui, "Instruction", &mut self.sft_json_mapping.instruction);
            mapping_changed |= field(ui, "Response", &mut self.sft_json_mapping.response);
            mapping_changed |= field(ui, "Question", &mut self.sft_json_mapping.question);
            mapping_changed |= field(ui, "Answer", &mut self.sft_json_mapping.answer);
            mapping_changed |= field(ui, "Conversation messages", &mut self.sft_json_mapping.messages);
            mapping_changed |= field(ui, "Message role", &mut self.sft_json_mapping.role);
            mapping_changed |= field(ui, "Message content", &mut self.sft_json_mapping.content);
            ui.label("Leave default fields unchanged for standard instruction/response or chat-message JSON.");
        });
        if mapping_changed { self.sft_json_preview = None; self.sft_training_approved = false; self.sft_private_authorized = false; self.sft_prepare_status = None; }
        let preview_enabled = self.sft_json_preview_job.is_none() && self.sft_prepare_job.is_none()
            && !self.sft_input_jsonl.trim().is_empty() && !self.sft_json_source.trim().is_empty()
            && !self.sft_json_license.trim().is_empty();
        if ui.add_enabled(preview_enabled, egui::Button::new("Preview and auto-parse file")).clicked() {
            let path: std::path::PathBuf = self.sft_input_jsonl.trim().into();
            let mapping = self.sft_json_mapping.clone();
            let source = self.sft_json_source.clone();
            let license = self.sft_json_license.clone();
            let (sender, receiver) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("dragon-json-preview".into()).stack_size(8 * 1024 * 1024).spawn(move || {
                let result = preview_json_dataset_safely(path, &mapping, &source, &license);
                let _ = sender.send(result);
            });
            match spawned {
                Ok(_) => { self.sft_json_preview_job = Some(receiver); self.sft_json_preview = None; self.sft_prepare_status = Some("Detecting format and parsing conversation data in the background…".into()); }
                Err(error) => self.sft_prepare_status = Some(format!("Could not start JSON preview: {error}")),
            }
        }
        if self.sft_json_preview_job.is_some() {
            ui.add(egui::ProgressBar::new(0.0).animate(true)
                .desired_width(f32::INFINITY).text("Reading and parsing document — working…"));
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
        if let Some(preview) = &self.sft_json_preview {
            ui.group(|ui| {
                let distinct_sources = preview.records.iter()
                    .map(|record| record.source_id.as_str())
                    .collect::<std::collections::BTreeSet<_>>().len();
                let approved_personality = preview.personality_profiles.iter()
                    .flat_map(|profile| profile.conversation_examples.iter())
                    .filter(|example| example.training_approved).count();
                let pending_personality = preview.personality_profiles.iter()
                    .flat_map(|profile| profile.conversation_examples.iter())
                    .filter(|example| !example.training_approved).count();
                ui.strong(format!("{} preview: {} usable examples", preview.format, preview.records.len()));
                ui.label(format!("SFT readiness: {} examples · {} independent source(s)", preview.records.len(), distinct_sources));
                if preview.records.len() < 10 {
                    ui.colored_label(egui::Color32::YELLOW,
                        format!("Not ready: at least 10 unique instruction/response examples are required ({} more needed).", 10 - preview.records.len()));
                } else if distinct_sources < 3 {
                    ui.colored_label(egui::Color32::YELLOW,
                        format!("Not ready: at least 3 independent source IDs are required for train/validation/test isolation ({} more needed).", 3 - distinct_sources));
                } else {
                    ui.label("Basic example/source minimums met. Final preparation still checks source split distribution and tokenized split lengths.");
                }
                if approved_personality + pending_personality > 0 {
                    ui.label(format!("Personality archive: {} approved example(s), {} awaiting review.", approved_personality, pending_personality));
                    if preview.records.is_empty() && pending_personality > 0 {
                        ui.colored_label(egui::Color32::YELLOW,
                            "These imported character examples are not yet training-approved. Add the profile to Personality, review examples on the Assistant page, approve suitable examples, then export approved examples to SFT.");
                    }
                }
                for warning in preview.warnings.iter().take(5) { ui.colored_label(egui::Color32::YELLOW, warning); }
                for (index, record) in preview.records.iter().take(3).enumerate() {
                    ui.label(format!("Example {} — {:?}", index + 1, record.kind));
                    ui.label(format!("Input: {}", record.instruction.chars().take(180).collect::<String>()));
                    ui.label(format!("Target: {}", record.response.chars().take(180).collect::<String>()));
                }
                if preview.records.len() > 3 { ui.label(format!("…and {} more examples", preview.records.len() - 3)); }
            });
        }
        ui.collapsing("Training preparation options", |ui| {
            ui.horizontal(|ui| {
                ui.label("Dataset name"); ui.text_edit_singleline(&mut self.sft_dataset_name);
                ui.label("Language"); ui.text_edit_singleline(&mut self.sft_language);
            });
            ui.label("Output folder (defaults to Dragon's local data directory):");
            ui.text_edit_singleline(&mut self.sft_output_dir);
        });
        let profile_contains_private = self.sft_json_preview.as_ref().is_some_and(|preview|
            preview.personality_profiles.iter().any(|profile| profile.contains_private_data));
        if profile_contains_private {
            // Parser-derived privacy classification is authoritative; a UI checkbox
            // must never downgrade an archive identified as private.
            self.sft_contains_private = true;
            ui.label("This character archive contains private conversation data. Explicit permission is required.");
            ui.checkbox(&mut self.sft_private_authorized, "I have permission to import and use this data for the selected purpose");
        } else {
            if ui.checkbox(&mut self.sft_contains_private, "This file contains private or personal conversations").changed() {
                self.sft_private_authorized = false;
                self.sft_training_approved = false;
                self.sft_prepare_status = None;
            }
            if self.sft_contains_private {
                ui.checkbox(&mut self.sft_private_authorized, "I have permission to import and use this data for the selected purpose");
            } else { self.sft_private_authorized = false; }
        }
        // Borrow the preview for rendering. Character archives can contain
        // thousands of full conversation turns; cloning the entire profile set
        // on every egui frame caused an immediate memory spike after preview.
        let mut add_character_data = false;
        if let Some(profiles) = self.sft_json_preview.as_ref().map(|preview| &preview.personality_profiles) {
            if !profiles.is_empty() {
                ui.group(|ui| {
                    ui.heading("Character personality data detected");
                    for profile in profiles {
                        ui.label(format!("{} — {} conversation(s), {} dialogue examples, {} lore entries", profile.name, profile.imported_thread_count, profile.imported_exchange_count, profile.lore_entries.len()));
                    }
                    ui.label("Character identity, writing style, complete conversations, and linked lorebook text are organized together in Personality. Dragon automatically extracts conversations linked to each character from the archive. Lore is retained as reference knowledge, not training data. Adding the profile does not approve dialogue for training; review examples on the Assistant page and approve them individually before SFT.");
                    add_character_data = ui.add_enabled(can_add_personality_profile(self.sft_contains_private, self.sft_private_authorized), egui::Button::new("Add character profile to Personality")).clicked();
                });
            }
        }
        // Clone the large data only in response to the user's explicit import
        // action, never during ordinary rendering.
        if add_character_data {
            let profiles = self.sft_json_preview.as_ref()
                .map(|preview| preview.personality_profiles.clone()).unwrap_or_default();
            match AppPaths::discover() {
                Ok(paths) => match crate::intelligence::personality_data::save_personality_profiles(&paths.data, &profiles) {
                    Ok(saved) => {
                        match self.assistant.reload_personality_profiles(&paths.data) {
                            Ok(()) => self.sft_prepare_status = Some(format!("Added {} character personality profile(s). They are now available in the Assistant personality selector. Saved locally under {}.", saved.len(), paths.data.join("personality").join("profiles").display())),
                            Err(error) => self.sft_prepare_status = Some(format!("Profiles were saved, but the Assistant could not reload them: {error:#}")),
                        }
                    },
                    Err(error) => self.sft_prepare_status = Some(format!("Personality import failed: {error}")),
                },
                Err(error) => self.sft_prepare_status = Some(format!("Could not locate Dragon data directory: {error}")),
            }
        }
        let can_prepare_sft = self.training_job.is_none() && self.dataset_job.is_none()
            && self.sft_prepare_job.is_none() && self.sft_job.is_none()
            && !self.sft_input_jsonl.trim().is_empty()
            && !self.sft_dataset_name.trim().is_empty()
            && !self.sft_language.trim().is_empty()
            && !self.sft_output_dir.trim().is_empty()
            && !self.sft_json_source.trim().is_empty() && !self.sft_json_license.trim().is_empty()
            && self.sft_json_preview.as_ref().is_some_and(|preview| !preview.records.is_empty())
            && (!self.sft_contains_private || self.sft_private_authorized);
        if ui.add_enabled(can_prepare_sft, egui::Button::new("Prepare instruction splits")).clicked() {
            self.sft_training_approved = false;
            self.sft_dataset_dir.clear();
            self.sft_prepare_status = Some("Preparing instruction splits and checking readiness…".into());
            let input_path: std::path::PathBuf = self.sft_input_jsonl.trim().into();
            let output_dir: std::path::PathBuf = self.sft_output_dir.trim().into();
            let dataset_name = self.sft_dataset_name.clone();
            let language = self.sft_language.clone();
            let source = self.sft_json_source.clone();
            let license = self.sft_json_license.clone();
            let mapping = self.sft_json_mapping.clone();
            let contains_private = self.sft_contains_private;
            let private_authorized = self.sft_private_authorized;
            let (sender, receiver) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("dragon-sft-dataset-prepare".into()).stack_size(8 * 1024 * 1024).spawn(move || {
                let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::intelligence::json_dataset::prepare_json_instruction_dataset(
                        &input_path, &output_dir, &dataset_name, &language, &source, &license,
                        contains_private, private_authorized, &mapping,
                    )
                })).map_err(|_| "document preparation encountered an unexpected panic".to_owned())
                    .and_then(|result| result);
                let message = match prepared {
                    Ok(summary) => match assess_instruction_dataset(&output_dir) {
                        Ok(report) => {
                            let state = match report.status {
                                crate::intelligence::InstructionReadinessStatus::Ready => "READY",
                                crate::intelligence::InstructionReadinessStatus::Warnings => "WARNINGS",
                                crate::intelligence::InstructionReadinessStatus::Blocked => "BLOCKED",
                            };
                            let mut details = format!(
                                "READINESS_{state}: {} unique examples — train {}, validation {}, test {}; {} independent sources. Manifest: {}",
                                report.records_total, report.records_train, report.records_validation,
                                report.records_test, report.distinct_sources, summary.manifest_path.display()
                            );
                            if !report.checks_passed.is_empty() {
                                details.push_str(&format!("\nPassed: {}", report.checks_passed.join(" ")));
                            }
                            if !report.warnings.is_empty() {
                                details.push_str(&format!("\nWarnings: {}", report.warnings.join(" ")));
                            }
                            if !report.blockers.is_empty() {
                                details.push_str(&format!("\nBlockers: {}", report.blockers.join(" ")));
                            }
                            details.push_str("\nSFT also requires an evaluated starting model; model/tokenizer compatibility is checked again when training starts.");
                            details
                        }
                        Err(error) => format!("READINESS_BLOCKED: Dataset was prepared, but readiness verification failed: {error}. Re-prepare or repair the dataset before training."),
                    },
                    Err(error) => format!("Instruction dataset preparation failed: {error}"),
                };
                let _ = sender.send(message);
            });
            match spawned {
                Ok(_) => {
                    self.sft_prepare_job = Some(receiver);
                    self.sft_prepare_status = Some("Preparing instruction splits in the background…".into());
                }
                Err(error) => self.sft_prepare_status = Some(format!("Could not start instruction dataset preparation: {error}")),
            }
        }
        if self.sft_prepare_job.is_some() {
            ui.add(egui::ProgressBar::new(0.0).animate(true)
                .desired_width(f32::INFINITY).text("Importing and preparing document — working…"));
        }
        if let Some(status) = &self.sft_prepare_status {
            if status.starts_with("READINESS_BLOCKED:") {
                ui.colored_label(egui::Color32::from_rgb(210, 90, 75), status.as_str());
                ui.label("Training approval is disabled until the blockers are corrected and the dataset is prepared again.");
            } else if status.starts_with("READINESS_WARNINGS:") {
                ui.colored_label(egui::Color32::YELLOW, status.as_str());
                if !self.sft_training_approved
                    && ui.button("Review warnings and approve this dataset for SFT").clicked()
                {
                    self.sft_training_approved = true;
                    self.sft_status = "Dataset approved with warnings. SFT will still verify the selected starting model and tokenizer before creating a run.".into();
                } else if self.sft_training_approved {
                    ui.label("Dataset approved with warnings. Model compatibility is checked again when SFT starts.");
                }
            } else if status.starts_with("READINESS_READY:") {
                ui.colored_label(egui::Color32::from_rgb(90, 180, 120), status.as_str());
                if !self.sft_training_approved
                    && ui.button("Approve validated dataset for SFT").clicked()
                {
                    self.sft_training_approved = true;
                    self.sft_status = "Dataset approved. SFT will verify the selected starting model and tokenizer before creating a run.".into();
                } else if self.sft_training_approved {
                    ui.label("Dataset approved for supervised fine-tuning.");
                }
            } else {
                ui.label(status);
            }
        }
        ui.label("The resulting directory is selected as the SFT dataset after preparation completes.");        ui.label("Starting model — select an evaluated Dragon pretraining run:");
        let mut scan_sources = false;
        if ui.button("Find evaluated starting models").clicked() { scan_sources = true; }
        if scan_sources {
            match AppPaths::discover() {                Ok(paths) => match find_resumable_runs(paths.data.join("models").join("runs")) {
                    Ok(runs) => {
                        let count = runs.iter().filter(|run| run.status == "evaluated").count();
                        self.resumable_runs = runs;
                        self.resume_runs_status = format!("Found {count} evaluated starting model(s).");
                    }                    Err(error) => self.sft_status = format!("Could not scan starting models: {error}"),
                },
                Err(error) => self.sft_status = format!("Could not resolve Dragon data directory: {error}"),
            }
        }
        let evaluated_count = self.resumable_runs.iter().filter(|run| run.status == "evaluated").count();
        if evaluated_count > 0 {
            let selected_name = std::path::Path::new(&self.sft_source_run)
                .file_name().and_then(|name| name.to_str()).unwrap_or("Choose a starting model");
            egui::ComboBox::from_id_salt("sft_source_run_selector")
                .selected_text(selected_name)
                .show_ui(ui, |ui| {
                    for run in self.resumable_runs.iter().filter(|run| run.status == "evaluated") {
                        let name = run.run_dir.file_name().and_then(|value| value.to_str()).unwrap_or("evaluated run");
                        let label = format!("{name} — validation {:.4}, test {:.4}",
                            run.validation_loss.unwrap_or(f32::INFINITY),
                            run.test_loss.unwrap_or(f32::INFINITY));
                        ui.selectable_value(&mut self.sft_source_run, run.run_dir.display().to_string(), label);
                    }
                });
        } else {
            ui.label("No evaluated starting model found yet. Complete and evaluate a pretraining run, then scan again.");
        }
        ui.collapsing("Use a custom Dragon run directory", |ui| {
            ui.text_edit_singleline(&mut self.sft_source_run);
        });
        ui.label("Prepared instruction dataset directory:");
        if ui.text_edit_singleline(&mut self.sft_dataset_dir).changed() {
            // Dataset approval is tied to the exact prepared folder. Editing the
            // path must revoke approval so a different dataset cannot be trained
            // under a stale consent action.
            self.sft_training_approved = false;
            self.sft_status = "Dataset folder changed. Review and approve it again before training.".into();
        }
        ui.horizontal(|ui| {
            ui.label("SFT steps");
            ui.add(egui::TextEdit::singleline(&mut self.sft_steps).desired_width(90.0));
        });
        ui.label(&self.sft_status);
        if let Some(metrics) = &self.sft_progress {
            egui::Grid::new("sft_metrics").num_columns(2).striped(true).show(ui, |ui| {
                ui.label("Step"); ui.label(metrics.optimizer_step.to_string()); ui.end_row();
                ui.label("Response-only loss"); ui.label(format!("{:.5}", metrics.training_loss)); ui.end_row();
                ui.label("Validation loss");
                ui.label(metrics.validation_loss.map(|v| format!("{v:.5}")).unwrap_or_else(|| "—".into())); ui.end_row();
                ui.label("Tokens/sec"); ui.label(format!("{:.1}", metrics.tokens_per_second)); ui.end_row();
            });
        }
        let mut start = false; let mut pause = false; let mut resume = false;
        let mut stop = false; let mut promote = false; let mut resume_saved = false;
        ui.horizontal_wrapped(|ui| {
            if self.sft_job.is_none() {
                let valid_steps = self.sft_steps.trim().parse::<u64>().is_ok_and(|n| (1..=100_000).contains(&n));
                start = ui.add_enabled(valid_steps && self.training_job.is_none() && self.dataset_job.is_none()
                    && self.sft_prepare_job.is_none() && !self.sft_source_run.trim().is_empty()
                    && !self.sft_dataset_dir.trim().is_empty() && self.sft_training_approved, egui::Button::new("Start SFT (approved dataset)")).clicked();
            } else {
                pause = ui.button("Pause SFT").clicked();
                resume = ui.button("Resume SFT").clicked();
                stop = ui.button("Stop and checkpoint SFT").clicked();
            }
            if self.sft_candidate.is_some() { promote = ui.button("Promote SFT candidate").clicked(); }
        });
        ui.label("To resume after restarting Dragon, enter the saved SFT run directory:");
        ui.text_edit_singleline(&mut self.sft_resume_run);
        if self.sft_job.is_none() && self.training_job.is_none() && self.dataset_job.is_none()
            && self.sft_prepare_job.is_none() && !self.sft_resume_run.trim().is_empty() {
            resume_saved = ui.button("Resume saved SFT run").clicked();
        }
        if start || resume_saved {
            match AppPaths::discover() {
                Ok(paths) => {
                    let resume_path = if resume_saved { Some(self.sft_resume_run.trim().into()) } else { None };
                    self.sft_candidate = None; self.sft_progress = None;
                    self.sft_validation_loss = None; self.sft_test_loss = None;
                    self.sft_status = "Starting SFT worker…".into();
                    self.sft_job = Some(InstructionTrainingJob::start(InstructionTrainingJobConfig {
                        dataset_dir: self.sft_dataset_dir.trim().into(),
                        source_run_dir: self.sft_source_run.trim().into(),
                        runs_dir: paths.data.join("models").join("sft-runs"),
                        max_steps: self.sft_steps.trim().parse().unwrap_or(200),
                        seed: 73, resume_run: resume_path,
                    }));
                }
                Err(error) => self.sft_status = format!("Could not resolve Dragon data directory: {error}"),
            }
        }
        if pause { if let Some(job) = &self.sft_job { job.pause(); } }
        if resume { if let Some(job) = &self.sft_job { job.resume(); } }
        if stop { if let Some(job) = &self.sft_job { job.stop(); } }
        if promote {
            if let Some(candidate) = self.sft_candidate.clone() {
                match AppPaths::discover() {
                    Ok(paths) => match promote_instruction_candidate(&candidate, paths.data.join("models").join("active")) {
                        Ok(backup) => {
                            self.sft_status = format!("SFT model promoted. Restart Dragon to load it. Previous active model backup: {}",
                                backup.map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()));
                            self.sft_candidate = None;
                        }
                        Err(error) => self.sft_status = format!("SFT promotion failed: {error}"),
                    },
                    Err(error) => self.sft_status = format!("Could not resolve active model directory: {error}"),
                }
            }
        }
        if self.sft_candidate.is_some() {
            ui.group(|ui| {
                ui.heading("Evaluated SFT candidate");
                if let Some(loss) = self.sft_validation_loss { ui.label(format!("Validation loss: {loss:.5}")); }
                if let Some(loss) = self.sft_test_loss { ui.label(format!("Held-out test loss: {loss:.5}")); }
                ui.label("Promotion is explicit. The previous active model is retained as a rollback directory. Restart Dragon after promotion.");
            });
        }
    }

    /// Simplified training landing page. Normal intake starts with drag-and-drop;
    /// provenance, mapping and recovery controls remain available under Advanced.
    fn workshop_data_page(&mut self, ui: &mut egui::Ui) {

        // Available RAM changes while other applications run; refresh it when
        // the training screen is visible instead of trusting startup values.
        self.hardware = crate::hardware::HardwareSnapshot::detect();
        let dropped = ui.ctx().input(|input| input.raw.dropped_files.clone());
        let mut accepted = Vec::new();
        let mut structured = Vec::new();
        let mut errors = Vec::new();
        for file in dropped {
            let Some(path) = file.path else { continue };
            let extension = path.extension().and_then(|value| value.to_str()).unwrap_or("");
            if ["json", "jsonl", "txt", "md", "markdown"].iter().any(|supported| extension.eq_ignore_ascii_case(supported)) {
                if path.is_file() { structured.push(path); }
                else { errors.push(format!("{} is not a regular JSON file", path.display())); }
            } else {
                match collect_supported_text_files(std::slice::from_ref(&path)) {
                    Ok(paths) => accepted.extend(paths),
                    Err(error) => errors.push(format!("{}: {error}", path.display())),
                }
            }
        }
        if !accepted.is_empty() {
            let mut known = self.dataset_source_paths.split(';').map(str::trim)
                .filter(|value| !value.is_empty()).map(str::to_owned)
                .collect::<std::collections::BTreeSet<_>>();
            for path in &accepted { known.insert(path.display().to_string()); }
            self.dataset_source_paths = known.into_iter().collect::<Vec<_>>().join("; ");
            self.dataset_training_approved = false;
            if self.dataset_job.is_none() && self.training_job.is_none() {
                match AppPaths::discover() {
                    Ok(paths) => {
                        let output_dir = paths.data.join("datasets")
                            .join(format!("drop-{}", uuid::Uuid::new_v4()));
                        self.dataset_output_dir = output_dir.display().to_string();
                        let request = DatasetPrepareRequest {
                            name: self.dataset_name.clone(),
                            source_description: self.dataset_description.clone(),
                            license: self.dataset_license.clone(),
                            language: self.dataset_language.clone(),
                            collected_on: self.dataset_collected_on.clone(),
                            contains_private_data: self.dataset_contains_private,
                            private_data_authorized: self.dataset_private_authorized,
                            source_files: accepted.clone(),
                            output_dir: output_dir.clone(),
                        };
                        let (sender, receiver) = std::sync::mpsc::channel();
                        let spawned = std::thread::Builder::new()
                            .name("dragon-drop-dataset-prepare".into())
                            .spawn(move || {
                                let status = match prepare_dataset(&request) {
                                    Ok(summary) => match evaluate_prepared_dataset(&request.output_dir) {
                                        Ok(evaluation) => {
                                            let outcome = if evaluation.training_compatible { "EVALUATION_PASSED" } else { "EVALUATION_BLOCKED" };
                                            format!("{}: {} unique records from {} source records; {} duplicates removed. Train {} bytes, validation {} bytes, test {} bytes. {} Manifest: {}",
                                                outcome, evaluation.records_kept, evaluation.records_seen,
                                                evaluation.duplicates_removed, evaluation.train_bytes,
                                                evaluation.validation_bytes, evaluation.test_bytes,
                                                evaluation.warnings.join(" "), summary.manifest_path.display())
                                        }
                                        Err(error) => format!("EVALUATION_FAILED: {error}"),
                                    },
                                    Err(error) => format!("Dataset preparation failed: {error}"),
                                };
                                let _ = sender.send(status);
                            });
                        match spawned {
                            Ok(_) => {
                                self.dataset_job = Some(receiver);
                                self.dataset_status = Some(format!("Preparing and checking {} dropped file(s) automatically…", accepted.len()));
                            }
                            Err(error) => self.dataset_status = Some(format!("Could not start dataset preparation: {error}")),
                        }
                    }
                    Err(error) => self.dataset_status = Some(format!("Could not locate Dragon's local data directory: {error}")),                }
            } else {
                self.dataset_status = Some("Files received. Wait for the active training task to finish before preparing another dataset.".into());
            }
        }        if let Some(path) = structured.first() {
            if structured.len() > 1 {
                let skipped = structured.iter().skip(1).map(|item| item.display().to_string()).collect::<Vec<_>>().join(", ");
                self.sft_prepare_status = Some(format!("Loaded {}. Additional structured files were not imported: {}. Import them one at a time.", path.display(), skipped));
            }
            self.sft_private_authorized = false;
            self.sft_input_jsonl = path.display().to_string();
            if self.sft_json_source.trim().is_empty() {
                self.sft_json_source = path.file_name().and_then(|n| n.to_str()).unwrap_or("User-provided dataset").to_owned();
            }
            if self.sft_json_license.trim().is_empty() {                self.sft_json_license = "User-provided — verify usage rights before training".into();
            }
            self.sft_json_preview = None;
            self.sft_training_approved = false;
            if self.sft_json_preview_job.is_none() && self.sft_prepare_job.is_none() {
                if self.sft_output_dir.trim().is_empty() {
                    if let Ok(paths) = AppPaths::discover() {
                        self.sft_output_dir = paths.data.join("datasets")
                            .join(format!("json-sft-{}", uuid::Uuid::new_v4())).display().to_string();
                    }
                }
                let input = path.clone();
                let mapping = self.sft_json_mapping.clone();
                let source = self.sft_json_source.clone();
                let license = self.sft_json_license.clone();
                let (sender, receiver) = std::sync::mpsc::channel();
                let spawned = std::thread::Builder::new().name("dragon-drop-json-preview".into()).stack_size(8 * 1024 * 1024).spawn(move || {
                    let result = preview_json_dataset_safely(input, &mapping, &source, &license);
                    let _ = sender.send(result);
                });
                match spawned {
                    Ok(_) => self.sft_json_preview_job = Some(receiver),
                    Err(error) => self.sft_prepare_status = Some(format!("Could not preview dropped file: {error}")),
                }
            }
            self.dataset_status = Some(format!("Structured dataset received: {}. Dragon is detecting the format and parsing it automatically. Review extracted examples, personality traits, source rights, and approve preparation before supervised training.", path.display()));
        }
        if !errors.is_empty() {
            self.dataset_status = Some(format!("Some dropped items could not be imported: {}", errors.join(" | ")));
        }

        ui.heading("Train Dragon");
        ui.label("Drop your training files or a folder below. Dragon keeps the originals in place and prepares local training data.");
        let hovering = ui.ctx().input(|input| !input.raw.hovered_files.is_empty());
        let frame = egui::Frame::group(ui.style()).inner_margin(egui::Margin::same(22.0));
        frame.show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(150.0);
            ui.vertical_centered(|ui| {
                ui.add_space(16.0);
                ui.heading(if hovering { "Release to add training data" } else { "Drag & drop training data here" });
                ui.label("Text: .txt, .md, .csv, .tsv and folders");
                ui.label("Structured: .json, .jsonl, .txt and .md conversations, Q&A, or reference material");
                ui.label("Imports stay local. Dragon previews and checks data before any training begins.");
                ui.add_space(16.0);
            });
        });
        if let Some(status) = &self.dataset_status {
            ui.add_space(8.0);
            ui.label(status);
        }
        if self.dataset_job.is_some() {
            ui.add(egui::ProgressBar::new(0.0).animate(true)
                .desired_width(f32::INFINITY).text("Importing files and preparing corpus — working…"));
        }
        ui.add_space(8.0);
    }

    fn workshop_training_page(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.heading("Training progress");
            ui.label(&self.training_status);
            if self.dataset_status.as_deref().is_some_and(|status| status.starts_with("EVALUATION_PASSED:"))
                && self.training_job.is_none()
                && !self.dataset_training_approved
            {
                ui.label("Dataset checks passed. Review the source and license, then approve to begin training.");
                if ui.button("Approve dataset and start training").clicked() {
                    match (AppPaths::discover(), self.training_steps.trim().parse::<u64>().ok().filter(|steps| (1..=100_000).contains(steps))) {
                        (Ok(paths), Some(steps)) => {
                            self.dataset_training_approved = true;
                            self.training_candidate = None;
                            self.training_progress = None;
                            self.training_validation_loss = None;
                            self.training_test_loss = None;
                            self.training_paused = false;
                            self.training_status = "Training started with the evaluated and approved dataset.".into();
                            self.training_job = Some(TrainingJob::start(TrainingJobConfig {
                                dataset_dir: self.dataset_output_dir.trim().into(),
                                runs_dir: paths.data.join("models").join("runs"),
                                max_steps: steps,
                                seed: 42,
                                resume_run: None,
                            }));
                        }
                        (Err(error), _) => self.training_status = format!("Could not start training: {error}"),
                        (_, None) => self.training_status = "Training steps must be between 1 and 100,000. Adjust this in Advanced training controls.".into(),
                    }
                }
            }
            if let Some(metrics) = &self.training_progress {
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("Step {}", metrics.optimizer_step));
                    ui.label(format!("Loss {:.4}", metrics.training_loss));
                    ui.label(format!("{:.1} tokens/sec", metrics.tokens_per_second));
                });
            }
            if self.training_job.is_some() {
                ui.horizontal(|ui| {
                    if self.training_paused {
                        if ui.button("Resume").clicked() {
                            if let Some(job) = &self.training_job { job.resume(); }
                            self.training_paused = false;
                        }
                    } else if ui.button("Pause").clicked() {
                        if let Some(job) = &self.training_job { job.pause(); }
                        self.training_paused = true;
                    }
                    if ui.button("Stop and save").clicked() {
                        if let Some(job) = &self.training_job { job.stop(); }
                    }
                });
            }
            if self.training_candidate.is_some() && ui.button("Promote evaluated candidate to Assistant").clicked() {
                if let Some(candidate) = self.training_candidate.clone() {
                    if let Ok(paths) = AppPaths::discover() {
                        let active = paths.data.join("models").join("active");
                        match promote_candidate(&candidate, &active) {
                            Ok(_) => { self.training_candidate = None; self.training_status = "Evaluated candidate promoted. Restart Dragon to load it.".into(); }
                            Err(error) => self.training_status = format!("Promotion failed: {error}"),
                        }
                    }
                }
            }
        });
        ui.collapsing("Advanced training controls", |ui| self.training_advanced_page(ui));
    }

    fn training_advanced_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dragon Model Training");
        ui.label("Prepare a local, provenance-tracked text corpus. Source data stays on this device.");

                ui.add_space(6.0);
        ui.group(|ui| {
            ui.heading("Quick start — choose the right training path");
            ui.label("General text corpus: use steps 1 and 2. Dragon learns a tokenizer and initializes a new native model; there is no model to load first.");
            ui.label("Question/answer or chat examples: use step 3 (supervised fine-tuning). This requires an evaluated Dragon pretraining run as the starting model.");
            ui.label("Dragon does not import third-party model checkpoints. All datasets, runs, and model artifacts stay local.");
        });
        ui.add_space(8.0);

        ui.group(|ui| {
            ui.heading("Training status");
            ui.label(&self.training_status);
            ui.label("Dragon trains its own small CPU Transformer from the prepared dataset. No pretrained weights or remote training service are used.");
            let available_bytes = self.hardware.available_memory_mb.saturating_mul(1024 * 1024);
            let budget_mb = crate::intelligence::training_memory_budget(available_bytes) / (1024 * 1024);
            let profile = crate::intelligence::recommend_profile(available_bytes);
            egui::Grid::new("training_hardware_budget").num_columns(2).striped(true).show(ui, |ui| {
                ui.label("Detected CPU threads"); ui.label(self.hardware.logical_cpus.to_string()); ui.end_row();
                ui.label("Installed RAM"); ui.label(if self.hardware.total_memory_mb == 0 { "Unknown".into() } else { format!("{} MiB", self.hardware.total_memory_mb) }); ui.end_row();
                ui.label("Currently available RAM"); ui.label(if self.hardware.available_memory_mb == 0 { "Unknown".into() } else { format!("{} MiB", self.hardware.available_memory_mb) }); ui.end_row();
                ui.label("Safe training memory budget"); ui.label(format!("{} MiB", budget_mb)); ui.end_row();
                ui.label("Recommended capacity"); ui.label(profile.label()); ui.end_row();
            });
            ui.label("Dragon reserves 30% of available RAM for the operating system and other applications, then checks each model's estimated training memory before allocating it.");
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
            if ui.text_edit_singleline(&mut self.dataset_name).changed() { self.dataset_training_approved = false; self.dataset_status = None; }
        });
        ui.horizontal(|ui| {
            ui.label("Source description (optional)");
            if ui.text_edit_singleline(&mut self.dataset_description).changed() { self.dataset_training_approved = false; self.dataset_status = None; }
        });
        ui.horizontal(|ui| {
            ui.label("License / terms (optional)");
            if ui.text_edit_singleline(&mut self.dataset_license).changed() { self.dataset_training_approved = false; self.dataset_status = None; }
        });
        ui.horizontal(|ui| {
            ui.label("Language (optional)");            if ui.text_edit_singleline(&mut self.dataset_language).changed() { self.dataset_training_approved = false; self.dataset_status = None; }
            ui.label("Collected on (optional, YYYY-MM-DD)");
            if ui.text_edit_singleline(&mut self.dataset_collected_on).changed() { self.dataset_training_approved = false; self.dataset_status = None; }
        });
        ui.label("Source file paths");
        if ui.add(egui::TextEdit::multiline(&mut self.dataset_source_paths)            .desired_rows(3).desired_width(f32::INFINITY)
            .hint_text(r#"C:\Datasets\corpus.txt; D:\Data\more-text.txt"#)).changed() {
            self.dataset_training_approved = false;
            self.dataset_status = None;
        }
        ui.label("Prepared dataset output directory");
        if ui.text_edit_singleline(&mut self.dataset_output_dir).changed() {
            self.dataset_training_approved = false;
            self.dataset_status = None;
        }
        ui.checkbox(&mut self.dataset_contains_private, "This dataset contains private or personal data (optional)");
        ui.label("Leave unchecked if not applicable. If you identify private data, authorization is still required before training.");
        if self.dataset_contains_private {
            ui.checkbox(&mut self.dataset_private_authorized,
                "I have explicit authorization to use this private data for model training");        } else {
            self.dataset_private_authorized = false;
        }

        let can_prepare = self.training_job.is_none() && self.sft_job.is_none()
            && self.sft_prepare_job.is_none() && self.dataset_job.is_none()
            && !self.dataset_name.trim().is_empty()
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
                        Ok(summary) => match evaluate_prepared_dataset(&request.output_dir) {
                        Ok(evaluation) => {
                            let outcome = if evaluation.training_compatible { "EVALUATION_PASSED" } else { "EVALUATION_BLOCKED" };
                            let warning_text = if evaluation.warnings.is_empty() {
                                "No dataset-size or duplicate warnings.".to_owned()
                            } else { format!("Warnings: {}", evaluation.warnings.join(" ")) };
                            format!(
                                "{}: Automatic evaluation completed. {} unique records from {} source records; {} duplicates removed. Split sizes: train {} bytes ({} records), validation {} bytes ({} records), test {} bytes ({} records). {} {} Manifest: {}",
                                outcome, evaluation.records_kept, evaluation.records_seen, evaluation.duplicates_removed,
                                evaluation.train_bytes, summary.train_records, evaluation.validation_bytes,
                                summary.validation_records, evaluation.test_bytes, summary.test_records,
                                warning_text, if evaluation.training_compatible { "Review provenance, then choose whether to train." } else { "Training is blocked by current trainer size limits." }, summary.manifest_path.display()
                            )
                        }
                        Err(error) => format!("EVALUATION_FAILED: Preparation completed, but automatic evaluation failed: {error}. Training is blocked until corrected."),
                    },
                        Err(error) => format!("Dataset preparation failed: {error}"),
                    };
                    let _ = sender.send(status);
                });
            match spawned {
                Ok(_) => {
                    self.dataset_training_approved = false;
                    self.dataset_job = Some(receiver);
                    self.dataset_status = Some("Preparing and automatically evaluating dataset… this can take a while for large files.".into());
                }
                Err(error) => self.dataset_status = Some(format!("Could not start dataset preparation: {error}")),
            }
        }
        if let Some(status) = &self.dataset_status {
            ui.add_space(6.0);
            ui.label(status);
            if status.starts_with("EVALUATION_PASSED:") {
                if !self.dataset_training_approved {
                    if ui.button("Yes — start training on this evaluated dataset").clicked() {
                        self.dataset_training_approved = true;
                        match (AppPaths::discover(), self.training_steps.trim().parse::<u64>().ok().filter(|value| (1..=100_000).contains(value))) {
                            (Ok(paths), Some(steps)) => {
                                self.training_candidate = None;
                                self.training_progress = None;
                                self.training_validation_loss = None;
                                self.training_test_loss = None;
                                self.training_paused = false;
                                self.training_status = "Training started with the evaluated and approved dataset.".into();
                                self.training_job = Some(TrainingJob::start(TrainingJobConfig {
                                    dataset_dir: self.dataset_output_dir.trim().into(),
                                    runs_dir: paths.data.join("models").join("runs"),
                                    max_steps: steps,
                                    seed: 42,
                                    resume_run: None,
                                }));
                            }
                            (Err(error), _) => self.training_status = format!("Could not start training: {error}"),
                            (_, None) => self.training_status = "Dataset approved, but training steps must be between 1 and 100,000. Correct the step count and use Start training below.".into(),
                        }
                    }
                } else if self.training_job.is_some() {
                    ui.label("Training has been approved and started.");
                } else {
                    ui.label("Dataset approved for training. Use Start training below when ready.");
                }
            } else if status.starts_with("EVALUATION_BLOCKED:") || status.starts_with("EVALUATION_FAILED:") {
                ui.colored_label(egui::Color32::from_rgb(200, 80, 60), "Training is blocked because automatic evaluation did not pass.");
            }
        }

        ui.add_space(10.0);
        ui.heading("2. Train and evaluate a native model");
        ui.label("The expanded CPU trainer uses a 1,024-token vocabulary, 128-token context, 96 hidden dimensions, and 3 Transformer layers.");
        ui.label("The current low-memory profile accepts up to 16 MiB of training text and 4 MiB each for validation and test text. It uses disk-backed batches and saves resumable checkpoints every 10 steps.");
        ui.horizontal(|ui| {
            ui.label("Total training steps");
            ui.add(egui::TextEdit::singleline(&mut self.training_steps).desired_width(100.0));
        });
        let steps = self.training_steps.trim().parse::<u64>().ok()
            .filter(|value| (1..=100_000).contains(value));
        let dataset_dir = std::path::PathBuf::from(self.dataset_output_dir.trim());
        let dataset_ready = self.dataset_training_approved
            && self.dataset_status.as_deref().is_some_and(|status| status.starts_with("EVALUATION_PASSED:"))
            && ["dataset-manifest.json", "train.txt", "validation.txt", "test.txt"]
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
                    steps.is_some() && dataset_ready && self.dataset_job.is_none() && self.sft_job.is_none()
                        && self.sft_prepare_job.is_none() && !self.dataset_output_dir.trim().is_empty(),
                    egui::Button::new("Start training (approved dataset)")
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
            }        }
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
                    self.training_validation_loss = None;                    self.training_test_loss = None;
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
        ui.label("• Conversation history is never used for training unless examples are explicitly reviewed and approved for supervised fine-tuning.");
        ui.label("• Private datasets require an explicit authorization acknowledgement for each preparation run.");
        ui.label("• Raw datasets and prepared splits remain at the paths you choose; they are not uploaded.");
        ui.label("• Dataset provenance, source hashes, split hashes, and record counts are stored in dataset-manifest.json.");
        ui.label("• Tokenizer, token corpora, and checkpoints are stored under Dragon's local data directory, not in Git.");
        ui.label("• Checkpoints are saved every 10 optimizer steps and after a stop request; the previous checkpoint is retained as a backup.");
        ui.label("• Restart Dragon, scan saved runs, and select Resume to restore model weights, AdamW moments, progress cursor, tokenizer, and exact token corpora.");
        ui.label("• Partial runs remain ineligible for promotion until resumed through the configured step limit and evaluated.");
        self.instruction_tuning_panel(ui);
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

    fn overview(&mut self, ui: &mut egui::Ui) {
        ui.heading("Welcome to Dragon");
        ui.label("Your local assistant, knowledge, and learning workspace.");
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.add_sized([190.0, 38.0], egui::Button::new("Start a conversation")).clicked() {
                self.page = Page::Assistant;
            }
            if ui.add_sized([190.0, 38.0], egui::Button::new("Add knowledge")).clicked() {
                self.page = Page::Training;
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.strong("Dragon status");
            ui.label(&self.status);
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Model: {}", self.assistant.model_name()));
                ui.separator();
                ui.label(format!("Memories: {}", self.database.memory_count().unwrap_or(0)));
                ui.separator();
                ui.label(format!("System: {} / {}", self.hardware.os, self.hardware.architecture));
            });
        });
        ui.add_space(14.0);
        ui.heading("Installation details");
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
        self.poll_sft();
        self.poll_sft_dataset();
        self.poll_dataset_job();
        if self.dataset_job.is_some() || self.sft_prepare_job.is_some() || self.sft_json_preview_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.training_job.is_some() || self.sft_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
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
                ui.heading("🐉 Dragon");                ui.separator();
                ui.label("Your private, local assistant");                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("{:?}", self.node.role));
                });
            });
        });

        egui::SidePanel::left("navigation").resizable(true).default_width(190.0).min_width(160.0).show(ctx, |ui| {
            ui.add_space(4.0);
            ui.heading("Workspace");
            ui.separator();
            ui.selectable_value(&mut self.page, Page::Overview, "Home");
            ui.selectable_value(&mut self.page, Page::Assistant, "Assistant");            ui.selectable_value(&mut self.page, Page::Workshop, "Model Workshop");
            ui.selectable_value(&mut self.page, Page::Health, "Activity & Health");
            ui.add_space(12.0);
            egui::CollapsingHeader::new("Advanced")
                .default_open(false)
                .show(ui, |ui| {
                    ui.selectable_value(&mut self.page, Page::Agents, "Agents");
                    ui.selectable_value(&mut self.page, Page::Tasks, "Tasks");
                    ui.selectable_value(&mut self.page, Page::Memory, "Memory");
                    ui.selectable_value(&mut self.page, Page::Network, "Network");
                    ui.selectable_value(&mut self.page, Page::Files, "Files & Server");
                    ui.selectable_value(&mut self.page, Page::Changelog, "Changelog");
                    ui.selectable_value(&mut self.page, Page::Updates, "Updates");
                    ui.selectable_value(&mut self.page, Page::Settings, "Settings");
                });
            ui.add_space(12.0);
            ui.separator();
            ui.small("Automatic by default");
            ui.small("Advanced controls stay out of the way.");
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
                    Page::Workshop => {
                        ui.heading("Model Workshop");
                        ui.label("Import and prepare local data, train Dragon, and manage verified model checkpoints.");
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.workshop_tab, WorkshopTab::Data, "Data");
                            ui.selectable_value(&mut self.workshop_tab, WorkshopTab::Training, "Training");
                            ui.selectable_value(&mut self.workshop_tab, WorkshopTab::Model, "Model");
                        });
                        ui.separator();
                        match self.workshop_tab {
                            WorkshopTab::Data => self.workshop_data_page(ui),
                            WorkshopTab::Training => self.workshop_training_page(ui),
                            WorkshopTab::Model => self.models_page(ui),
                        }
                    },
                    Page::Agents => Self::placeholder(ui, "Agents", "Agent orchestration is an advanced capability and is not required for everyday assistant use."),
                    Page::Tasks => Self::placeholder(ui, "Tasks", "Task planning and orchestration are advanced capabilities. The core assistant remains usable without configuring them."),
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
                    Page::Health => {
                        ui.heading("Activity & System Health");
                        ui.label("A live summary of background work and system recovery status.");
                        ui.add_space(8.0);
                        ui.heading("Current activity");
                        ui.label(format!("Document import: {}", self.dataset_status.as_deref().unwrap_or("Idle")));
                        ui.label(format!("Conversation import: {}", if self.sft_json_preview_job.is_some() { "Reading and analyzing file…" } else { self.sft_prepare_status.as_deref().unwrap_or("Idle") }));
                        ui.label(format!("Dataset preparation: {}", if self.dataset_job.is_some() || self.sft_prepare_job.is_some() { "In progress" } else { "Idle" }));
                        ui.label(format!("Model training: {}", if self.training_job.is_some() { self.training_status.as_str() } else { "Idle" }));
                        ui.label(format!("Instruction training: {}", if self.sft_job.is_some() { self.sft_status.as_str() } else { "Idle" }));
                        ui.add_space(12.0);
                        ui.heading("Recovery & diagnostics");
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
                        ui.label(format!("{} — Current Dragon build", env!("CARGO_PKG_VERSION")));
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
                    Page::Settings => self.settings_page(ui),
                }
            });
        });

        egui::TopBottomPanel::bottom("footer").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Dragon {} — Local-first AI Assistant", env!("CARGO_PKG_VERSION")));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label("Local data • No cloud dependency");
                });
            });
        });
    }
}

#[cfg(test)]
mod personality_import_authorization_tests {
    use super::can_add_personality_profile;

    #[test]
    fn non_private_character_profiles_can_be_added_without_private_authorization() {
        assert!(can_add_personality_profile(false, false));
    }

    #[test]
    fn private_character_profiles_require_explicit_authorization() {
        assert!(!can_add_personality_profile(true, false));
        assert!(can_add_personality_profile(true, true));
    }
}