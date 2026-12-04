use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Identity {
    /// Stable across all synchronized bodies belonging to this Dragon.
    pub dragon_id: Uuid,
    /// Unique to this installation.
    pub instance_id: Uuid,
    pub hostname: String,
}

impl Identity {
    pub fn load_or_create(paths: &crate::config::AppPaths) -> Result<Self> {
        let file = paths.config.join("identity.toml");
        if file.exists() {
            return Ok(toml::from_str(&fs::read_to_string(file)?)?);
        }
        let identity = Self {
            dragon_id: Uuid::new_v4(),
            instance_id: Uuid::new_v4(),
            hostname: hostname::get().unwrap_or_default().to_string_lossy().into_owned(),
        };
        fs::write(&file, toml::to_string_pretty(&identity)?)
            .with_context(|| format!("cannot write {}", file.display()))?;
        Ok(identity)
    }
}
