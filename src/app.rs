use crate::{
    assistant::Assistant, backup::BackupManager, config::{AppPaths, Settings},
    core::Identity, hardware::HardwareSnapshot, memory::Database,
    network::NodeState, peer_security::PeerSecurity,
    update_service::{UpdateService, UpdateStatus},
    intelligence::{prepare_dataset, DatasetPrepareRequest},
};
use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page { Overview, Assistant, Training, Agents, Tasks, Memory, Network, Files, Models, Health, Changelog, Updates, Settings }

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
    dataset_status: Option<String>,
}

impl DragonApp {
    pub fn new(identity: Identity, hardware: HardwareSnapshot, node: NodeState,
        database: Database, settings: Settings, peer_security: PeerSecurity, assistant: Assistant,
        update_service: UpdateService) -> Self {
        Self { identity, hardware, node, database, settings,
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
    fn training_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dragon Model Training");
        ui.label("Prepare a local, provenance-tracked text corpus. Source data stays on this device.");
        ui.add_space(8.0);

        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.heading("Current status");
                ui.colored_label(egui::Color32::from_rgb(80, 170, 110), "Dataset preparation available");
            });
            ui.label("The native tokenizer, Transformer, optimizer, validation loop, and resumable checkpoints are implemented.");
            ui.label("Dataset preparation is available below. End-to-end model training and Assistant inference are not yet connected.");
            ui.label("Dragon's Assistant will not load random or untrained weights.");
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

        let can_prepare = !self.dataset_name.trim().is_empty()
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
            self.dataset_status = Some(match prepare_dataset(&request) {
                Ok(summary) => format!(
                    "Prepared successfully: {} records kept, {} duplicates removed. Train: {}, validation: {}, test: {}. Manifest: {}",
                    summary.records_kept, summary.duplicates_removed, summary.train_records,
                    summary.validation_records, summary.test_records, summary.manifest_path.display()
                ),
                Err(error) => format!("Dataset preparation failed: {error}"),
            });
        }
        if let Some(status) = &self.dataset_status {
            ui.add_space(6.0);
            ui.label(status);
        }

        ui.add_space(10.0);
        ui.heading("2. Training and model activation");
        ui.label("Not enabled in this build. Prepared splits and the manifest are ready for the next integration stage, but the trainer still consumes in-memory token arrays.");
        ui.label("Next: bounded tokenization and disk-backed batch streaming, followed by training controls, held-out evaluation, and explicit model promotion.");

        ui.add_space(10.0);
        ui.heading("Privacy and data safety");
        ui.label("• Dragon never reads conversation history for training.");
        ui.label("• Private datasets require an explicit authorization acknowledgement.");
        ui.label("• Raw datasets and prepared splits remain at the paths you choose; they are not uploaded.");
        ui.label("• Dataset provenance, source hashes, split hashes, and record counts are stored in dataset-manifest.json.");
        ui.label("• Do not put raw datasets, prepared splits, or checkpoints inside the Git repository.");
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
