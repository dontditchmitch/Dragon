//! Lightweight cross-platform physical/available memory detection for training safeguards.
#[derive(Clone, Debug)]
pub struct HardwareSnapshot {
    pub logical_cpus: usize,
    pub total_memory_mb: u64,
    pub available_memory_mb: u64,
    pub training_budget_mb: u64,
    pub os: String,
    pub architecture: String,
}

impl HardwareSnapshot {
    pub fn detect() -> Self {
        let (total_bytes, available_bytes) = detect_memory_bytes();
        // Keep 30% of currently available RAM for the OS, Dragon's UI, caches,
        // and allocator overhead. Training re-detects immediately before launch.
        let budget_bytes = available_bytes.saturating_mul(70) / 100;
        Self {
            logical_cpus: std::thread::available_parallelism().map(usize::from).unwrap_or(1),
            total_memory_mb: total_bytes / (1024 * 1024),
            available_memory_mb: available_bytes / (1024 * 1024),
            training_budget_mb: budget_bytes / (1024 * 1024),
            os: std::env::consts::OS.into(),
            architecture: std::env::consts::ARCH.into(),
        }
    }
}

#[cfg(target_os = "linux")]
fn detect_memory_bytes() -> (u64, u64) {
    let Ok(contents) = std::fs::read_to_string("/proc/meminfo") else { return (0, 0) };
    let mut total = 0_u64;
    let mut available = 0_u64;
    let mut free = 0_u64;
    for line in contents.lines() {
        let mut fields = line.split_whitespace();
        let Some(key) = fields.next() else { continue };
        let value = fields.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        match key {
            "MemTotal:" => total = value.saturating_mul(1024),
            "MemAvailable:" => available = value.saturating_mul(1024),
            "MemFree:" => free = value.saturating_mul(1024),
            _ => {}
        }
    }
    if available == 0 { available = free; }
    (total, available.min(total))
}

#[cfg(target_os = "windows")]
fn detect_memory_bytes() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32, memory_load: u32, total_phys: u64, avail_phys: u64,
        total_page_file: u64, avail_page_file: u64, total_virtual: u64,
        avail_virtual: u64, avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32; }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32, memory_load: 0,
        total_phys: 0, avail_phys: 0, total_page_file: 0, avail_page_file: 0,
        total_virtual: 0, avail_virtual: 0, avail_extended_virtual: 0,
    };
    // SAFETY: status has the documented MEMORYSTATUSEX layout and valid size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 { (0, 0) } else { (status.total_phys, status.avail_phys) }
}

#[cfg(target_os = "macos")]
fn detect_memory_bytes() -> (u64, u64) {
    fn query_u64(name: &str) -> Option<u64> {
        use std::ffi::CString;
        let key = CString::new(name).ok()?;
        let mut value = 0_u64;
        let mut size = std::mem::size_of::<u64>();
        unsafe extern "C" { fn sysctlbyname(name: *const i8, oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize, newp: *mut std::ffi::c_void, newlen: usize) -> i32; }
        // SAFETY: output points to a correctly sized u64; no input buffer is supplied.
        let result = unsafe { sysctlbyname(key.as_ptr(), (&mut value as *mut u64).cast(),
            &mut size, std::ptr::null_mut(), 0) };
        if result == 0 && size == std::mem::size_of::<u64>() { Some(value) } else { None }
    }
    let total = query_u64("hw.memsize").unwrap_or(0);
    let page_size = query_u64("hw.pagesize").unwrap_or(0);
    let free = query_u64("vm.page_free_count").unwrap_or(0);
    let inactive = query_u64("vm.page_inactive_count").unwrap_or(0);
    let speculative = query_u64("vm.page_speculative_count").unwrap_or(0);
    let available_pages = free.saturating_add(inactive).saturating_add(speculative);
    (total, available_pages.saturating_mul(page_size).min(total))
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn detect_memory_bytes() -> (u64, u64) { (0, 0) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detected_snapshot_has_consistent_memory_budget() {
        let snapshot = HardwareSnapshot::detect();
        assert!(snapshot.logical_cpus >= 1);
        if snapshot.available_memory_mb > 0 {
            assert!(snapshot.total_memory_mb >= snapshot.available_memory_mb);
            assert!(snapshot.training_budget_mb <= snapshot.available_memory_mb);
            let expected_budget_mb = snapshot.available_memory_mb.saturating_mul(70) / 100;
            // Snapshot fields are rounded down to whole MiB independently;
            // allow at most one MiB of display-rounding difference.
            assert!(snapshot.training_budget_mb.abs_diff(expected_budget_mb) <= 1);
        }
    }
}
