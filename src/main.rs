mod agents;
mod app;
mod assistant;
mod backup;
mod config;
mod coordination;
mod core;
mod diagnostics;
mod encrypted_backup;
mod hardware;
mod intelligence;
mod memory;
mod network;
mod personality;
mod peer_frame;
mod peer_security;
mod updater;
mod update_cache;
mod update_flow;
mod update_service;

use assistant::LanguageModel;
use anyhow::Context;
fn main() -> anyhow::Result<()> {
    let paths=config::AppPaths::discover()?; paths.ensure()?;
    let _log_guard=diagnostics::initialize(&paths.logs).context("initialize Dragon diagnostics")?;
    tracing::info!("Dragon startup beginning");
    let settings=config::Settings::load_or_create(&paths)?;
    let identity=core::Identity::load_or_create(&paths)?;
    let hardware=hardware::HardwareSnapshot::detect();
    let database=memory::Database::open(&paths.database)?; database.initialize()?;
    let backups=backup::BackupManager::new(&paths);
    match backups.run_if_due(&paths,&database){
        Ok(Some(path))=>tracing::info!(backup=%path.display(),"automatic backup completed"),
        Ok(None)=>tracing::debug!("automatic backup not due"),
        Err(error)=>{let message=format!("{error:#}");let _=database.record_diagnostic("error","backup","Automatic backup failed",Some(&message));tracing::error!(error=%message,"automatic backup failed");}
    }
    // Update discovery runs in the desktop background. Applying an update is
    // always an explicit user action from the Updates page.
    let peer_security=peer_security::PeerSecurity::load_or_create(&paths.config,identity.dragon_id,identity.instance_id)?;
    let node=network::NodeState::standalone_main(identity.clone());
    if let Err(error)=node.start_discovery(identity.clone()){let message=format!("{error:#}");let _=database.record_diagnostic("warning","network","Local discovery could not start",Some(&message));tracing::warn!(error=%message,"local discovery unavailable");}
    tracing::info!(dragon_id=%identity.dragon_id,instance_id=%identity.instance_id,hostname=%identity.hostname,"Dragon initialized");
    let active_model_dir=paths.data.join("models").join("active");
    let model: std::sync::Arc<dyn assistant::LanguageModel> =
        match intelligence::NativeLanguageModel::load_if_present(&active_model_dir) {
            Ok(Some(model)) => {
                tracing::info!(model=%model.name(),path=%active_model_dir.display(),"loaded verified native model");
                std::sync::Arc::new(model)
            }
            Ok(None) => {
                tracing::info!(path=%active_model_dir.display(),"no promoted native model is installed");
                std::sync::Arc::new(assistant::NoModel::not_installed())
            }
            Err(error) => {
                let message=format!("{error:#}");
                let _=database.record_diagnostic("error","model","Active native model could not be loaded",Some(&message));
                tracing::error!(error=%message,"active native model rejected; assistant remains unavailable");
                std::sync::Arc::new(assistant::NoModel::load_failed(&message))
            }
        };
    if let Err(error)=agents::refresh_via_submanager(&database,None){
        let message=format!("{error:#}");
        let _=database.record_diagnostic("warning","personality","Personality refresh failed",Some(&message));
        tracing::warn!(error=%message,"personality refresh failed");
    }
    let mut assistant=assistant::Assistant::new(&database,identity.instance_id,model).context("start assistant worker")?;
    match database.list_personality_traits() {
        Ok(rows)=>assistant.set_style_note(personality::style_note(&rows)),
        Err(error)=>tracing::warn!(error=%error,"could not load personality style note"),
    }
    assistant.configure_generation(assistant::GenerationOptions {
        temperature: settings.generation_temperature,
        top_p: settings.generation_top_p,
        repetition_penalty: settings.generation_repetition_penalty,
        seed: settings.generation_seed,
    })?;
    let update_service=update_service::UpdateService::start(settings.clone());
    let app=app::DragonApp::new(identity,hardware,node,database,settings,peer_security,assistant,update_service);
    eframe::run_native("Dragon",eframe::NativeOptions::default(),Box::new(move |_cc|{
        acknowledge_update_startup();Ok(Box::new(app))
    })).map_err(|error|anyhow::anyhow!("Failed to start Dragon desktop interface: {error:?}"))?;
    Ok(())
}
fn acknowledge_update_startup(){
    if let Some(path)=std::env::var_os("DRAGON_UPDATE_HEALTH_FILE"){
        if let Err(error)=std::fs::write(std::path::PathBuf::from(path),"ok\n"){
            tracing::error!(error=%error,"could not acknowledge update startup");
        }
    }
}
