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
mod peer_frame;
mod peer_security;
mod updater;
mod update_cache;
mod update_flow;
mod update_service;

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
    if settings.auto_update_enabled {
        match update_flow::stage_and_handoff(&paths,&settings,&database,&backups) {
            Ok(true)=>{tracing::info!("update handoff started; exiting for replacement");return Ok(());}
            Ok(false)=>{},
            Err(error)=>{let message=format!("{error:#}");let _=database.record_diagnostic("warning","updater","Automatic update check failed",Some(&message));tracing::warn!(error=%message,"automatic update skipped; continuing current version");}
        }
    }
    let peer_security=peer_security::PeerSecurity::load_or_create(&paths.config,identity.dragon_id,identity.instance_id)?;
    let node=network::NodeState::standalone_main(identity.clone());
    if let Err(error)=node.start_discovery(identity.clone()){let message=format!("{error:#}");let _=database.record_diagnostic("warning","network","Local discovery could not start",Some(&message));tracing::warn!(error=%message,"local discovery unavailable");}
    tracing::info!(dragon_id=%identity.dragon_id,instance_id=%identity.instance_id,hostname=%identity.hostname,"Dragon initialized");
    let assistant=assistant::Assistant::new(&database,identity.instance_id,std::sync::Arc::new(assistant::NoModel)).context("start assistant worker")?;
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
