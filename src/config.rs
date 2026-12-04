use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{fs, path::{Path, PathBuf}};

#[derive(Clone, Debug)]
pub struct AppPaths {
    pub root: PathBuf,
    pub config: PathBuf,
    pub data: PathBuf,
    pub logs: PathBuf,
    pub database: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Result<Self> {
        let exe = std::env::current_exe().context("cannot locate executable")?;
        let exe_dir = exe.parent().context("executable has no parent directory")?;
        let root = if exe_dir.join("portable").exists() {
            exe_dir.to_path_buf()
        } else {
            let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
                .or_else(|| std::env::var_os("XDG_DATA_HOME").map(PathBuf::from))
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
                .unwrap_or_else(|| exe_dir.to_path_buf());
            base.join("Dragon")
        };
        Ok(Self { config: root.join("config"), data: root.join("data"),
            logs: root.join("logs"), database: root.join("data").join("dragon.db"), root })
    }

    pub fn ensure(&self) -> Result<()> {
        for dir in [&self.root, &self.config, &self.data, &self.logs] {
            fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
        }
        Ok(())
    }
}

/// `#[serde(default)]` lets an existing dragon.toml that predates a newly added
/// setting still load, instead of failing startup with a missing-field error.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub display_name: String,
    pub cpu_worker_limit: usize,
    pub allow_internet_research: bool,
    pub file_server_enabled: bool,
    pub require_approval_for_destructive_actions: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { display_name: "Dragon".into(), cpu_worker_limit: 1,
            allow_internet_research: true, file_server_enabled: false,
            require_approval_for_destructive_actions: true }
    }
}

impl Settings {
    pub fn load_or_create(paths: &AppPaths) -> Result<Self> {
        let file = paths.config.join("dragon.toml");
        if file.exists() {
            let raw = fs::read_to_string(&file)?;
            Ok(toml::from_str(&raw).context("invalid config/dragon.toml")?)
        } else {
            let settings = Self::default();
            fs::write(file, toml::to_string_pretty(&settings)?)?;
            Ok(settings)
        }
    }

    #[allow(dead_code)]
    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_config_missing_new_fields_still_loads() {
        let settings: Settings = toml::from_str("display_name = \"Custom\"\n").unwrap();
        assert_eq!(settings.display_name, "Custom");
        assert_eq!(settings.cpu_worker_limit, Settings::default().cpu_worker_limit);
        assert!(settings.require_approval_for_destructive_actions);
    }
}
