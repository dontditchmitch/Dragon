#[derive(Clone, Debug)]
pub struct HardwareSnapshot {
    pub logical_cpus: usize,
    pub total_memory_mb: u64,
    pub os: String,
    pub architecture: String,
}

impl HardwareSnapshot {
    pub fn detect() -> Self {
        Self {
            logical_cpus: std::thread::available_parallelism().map(usize::from).unwrap_or(1),
            // Avoid a heavyweight system-inspection dependency in the minimal core.
            total_memory_mb: 0,
            os: std::env::consts::OS.into(),
            architecture: std::env::consts::ARCH.into(),
        }
    }
}
