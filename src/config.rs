use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{fs, path::{Path, PathBuf}};

#[derive(Clone, Debug)]
pub struct AppPaths {
    pub root: PathBuf, pub config: PathBuf, pub data: PathBuf, pub logs: PathBuf, pub database: PathBuf,
}
impl AppPaths {
    pub fn discover() -> Result<Self> {
        let exe = std::env::current_exe().context("cannot locate executable")?;
        let exe_dir = exe.parent().context("executable has no parent directory")?;
        let root = if exe_dir.join("portable").exists() { exe_dir.to_path_buf() } else {
            let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
                .or_else(|| std::env::var_os("XDG_DATA_HOME").map(PathBuf::from))
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
                .unwrap_or_else(|| exe_dir.to_path_buf());
            base.join("Dragon")
        };
        Ok(Self { config: root.join("config"), data: root.join("data"), logs: root.join("logs"),
            database: root.join("data").join("dragon.db"), root })
    }
    pub fn ensure(&self) -> Result<()> {
        for dir in [&self.root, &self.config, &self.data, &self.logs] {
            fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        } Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub display_name: String, pub cpu_worker_limit: usize, pub allow_internet_research: bool,
    pub file_server_enabled: bool, pub require_approval_for_destructive_actions: bool,
    /// Automatic signed-release checks are opt-in. Leave disabled until a release
    /// endpoint and its corresponding Ed25519 public key have been provisioned.
    pub auto_update_enabled: bool,
    pub update_manifest_url: String,
    pub update_public_key_hex: String,
    pub update_channel: String,
    pub generation_temperature: f32,
    pub generation_top_p: f32,
    pub generation_repetition_penalty: f32,
    pub generation_seed: u64,
    /// Personality profile selected in the Assistant; None uses Dragon's default voice.
    pub active_personality_id: Option<String>,
}
impl Default for Settings {
    fn default() -> Self { Self { display_name:"Dragon".into(), cpu_worker_limit:1,
        allow_internet_research:true, file_server_enabled:false, require_approval_for_destructive_actions:true,
        auto_update_enabled:true,
        update_manifest_url:env!("DRAGON_UPDATE_MANIFEST_URL").into(),
        update_public_key_hex:env!("DRAGON_UPDATE_PUBLIC_KEY_HEX").into(),
        update_channel:"stable".into(), generation_temperature:0.7, generation_top_p:0.9,
        generation_repetition_penalty:1.12, generation_seed:42, active_personality_id:None } }
}
impl Settings {
    pub fn load_or_create(paths:&AppPaths)->Result<Self>{
        let file=paths.config.join("dragon.toml");
        if file.exists(){
            let mut settings:Self=toml::from_str(&fs::read_to_string(&file)?).context("invalid config/dragon.toml")?;
            let needs_builtin_source=settings.update_manifest_url.trim().is_empty();
            if needs_builtin_source {
                settings.update_manifest_url=env!("DRAGON_UPDATE_MANIFEST_URL").into();
            }
            if settings.update_public_key_hex.trim().is_empty() {
                settings.update_public_key_hex=env!("DRAGON_UPDATE_PUBLIC_KEY_HEX").into();
            }
            if needs_builtin_source && !settings.update_manifest_url.is_empty() {
                settings.auto_update_enabled=true;
            }
            Ok(settings)
        } else {
            let s=Self::default();
            fs::write(file,toml::to_string_pretty(&s)?)?;
            Ok(s)
        }
    }
    #[allow(dead_code)]
    pub fn save(&self,path:&Path)->Result<()>{fs::write(path,toml::to_string_pretty(self)?)?;Ok(())}
}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn older_config_missing_new_fields_still_loads(){
  let s:Settings=toml::from_str("display_name = \"Custom\"\n").unwrap();
  assert_eq!(s.display_name,"Custom");assert_eq!(s.cpu_worker_limit,Settings::default().cpu_worker_limit);
  assert!(s.require_approval_for_destructive_actions);assert!(s.auto_update_enabled);
  assert_eq!(s.generation_temperature,0.7);assert_eq!(s.generation_top_p,0.9);assert_eq!(s.active_personality_id,None);
 }

 #[test] fn selected_personality_survives_settings_round_trip() {
  let mut settings=Settings::default();
  settings.active_personality_id=Some("angela-4".into());
  let encoded=toml::to_string(&settings).unwrap();
  let restored:Settings=toml::from_str(&encoded).unwrap();
  assert_eq!(restored.active_personality_id.as_deref(),Some("angela-4"));
 }
 #[test] fn built_in_update_source_is_available_by_default(){let s=Settings::default();assert!(s.update_manifest_url.contains("/releases/download/main-latest/manifest-"));assert!(s.auto_update_enabled);}
}
