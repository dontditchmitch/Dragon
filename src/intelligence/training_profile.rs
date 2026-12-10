//! Explicit trainer capacity profiles with conservative RAM estimates.
//! Profiles describe supported limits; callers must select a profile before
//! applying its limits. Low Memory remains the safe default.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingProfile { #[default] LowMemory, Balanced, HighCapacity }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingCapacity {
    pub max_training_bytes: u64,
    pub max_validation_bytes: u64,
    pub max_test_bytes: u64,
    pub vocabulary_size: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub layers: usize,
    pub estimated_peak_ram_bytes: u64,
}

impl TrainingProfile {
    pub fn capacity(self) -> TrainingCapacity {
        match self {
            Self::LowMemory => TrainingCapacity { max_training_bytes: 16*1024*1024, max_validation_bytes: 4*1024*1024, max_test_bytes: 4*1024*1024, vocabulary_size: 1024, context_length: 128, hidden_size: 96, layers: 3, estimated_peak_ram_bytes: 512*1024*1024 },
            Self::Balanced => TrainingCapacity { max_training_bytes: 32*1024*1024, max_validation_bytes: 8*1024*1024, max_test_bytes: 8*1024*1024, vocabulary_size: 2048, context_length: 256, hidden_size: 128, layers: 4, estimated_peak_ram_bytes: 1024*1024*1024 },
            Self::HighCapacity => TrainingCapacity { max_training_bytes: 64*1024*1024, max_validation_bytes: 16*1024*1024, max_test_bytes: 16*1024*1024, vocabulary_size: 4096, context_length: 512, hidden_size: 256, layers: 6, estimated_peak_ram_bytes: 3*1024*1024*1024 },
        }
    }
    pub fn label(self) -> &'static str { match self { Self::LowMemory => "Low Memory", Self::Balanced => "Balanced", Self::HighCapacity => "High Capacity" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityDecision { Fits, Warning, Blocked }

/// Apply a 70% of available-memory safety budget; never treats an estimate as
/// a guarantee because allocator/runtime overhead and OS pressure vary.
/// Select the largest supported profile that fits within 70% of currently
/// available RAM. Unknown memory falls back to Low Memory.
pub fn recommend_profile(available_memory_bytes: u64) -> TrainingProfile {
    if available_memory_bytes == 0 { return TrainingProfile::LowMemory; }
    [TrainingProfile::HighCapacity, TrainingProfile::Balanced, TrainingProfile::LowMemory]
        .into_iter()
        .find(|profile| assess_memory(*profile, available_memory_bytes) == CapacityDecision::Fits)
        .unwrap_or(TrainingProfile::LowMemory)
}

/// Budget available to model training after reserving 30% of free RAM.
pub fn training_memory_budget(available_memory_bytes: u64) -> u64 {
    if available_memory_bytes == 0 { 512 * 1024 * 1024 }
    else { available_memory_bytes.saturating_mul(70) / 100 }
}

/// Reject a run before allocating model/optimizer/activation tensors if its
/// estimated peak exceeds the hardware-derived budget. The estimate is
/// intentionally conservative but cannot account for every allocator buffer.
pub fn check_training_memory(required_bytes: u64, available_memory_bytes: u64) -> Result<u64, String> {
    let budget = training_memory_budget(available_memory_bytes);
    if required_bytes > budget {
        return Err(format!(
            "training needs an estimated {} MiB, but Dragon's safe memory budget is {} MiB. Close other applications or use a smaller model/dataset.",
            required_bytes / (1024 * 1024), budget / (1024 * 1024)
        ));
    }
    Ok(budget)
}

pub fn assess_memory(profile: TrainingProfile, available_memory_bytes: u64) -> CapacityDecision {
    let required = profile.capacity().estimated_peak_ram_bytes;
    let safe_budget = available_memory_bytes.saturating_mul(70) / 100;
    if required <= safe_budget { CapacityDecision::Fits }
    else if required <= available_memory_bytes { CapacityDecision::Warning }
    else { CapacityDecision::Blocked }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn low_memory_is_the_default_and_smallest_profile() {
        assert_eq!(TrainingProfile::default(), TrainingProfile::LowMemory);
        assert!(TrainingProfile::LowMemory.capacity().estimated_peak_ram_bytes < TrainingProfile::Balanced.capacity().estimated_peak_ram_bytes);
        assert!(TrainingProfile::Balanced.capacity().estimated_peak_ram_bytes < TrainingProfile::HighCapacity.capacity().estimated_peak_ram_bytes);
    }
    #[test] fn memory_guardrail_blocks_estimates_above_available_ram() {
        assert_eq!(assess_memory(TrainingProfile::HighCapacity, 1024*1024*1024), CapacityDecision::Blocked);
        assert_eq!(assess_memory(TrainingProfile::LowMemory, 1024*1024*1024), CapacityDecision::Fits);
    }
    #[test] fn hardware_memory_selects_a_safe_profile_and_budget() {
        assert_eq!(recommend_profile(0), TrainingProfile::LowMemory);
        assert_eq!(recommend_profile(1024 * 1024 * 1024), TrainingProfile::LowMemory);
        assert_eq!(recommend_profile(2 * 1024 * 1024 * 1024), TrainingProfile::Balanced);
        assert_eq!(recommend_profile(6 * 1024 * 1024 * 1024), TrainingProfile::HighCapacity);
        assert_eq!(training_memory_budget(2 * 1024 * 1024 * 1024), (2 * 1024 * 1024 * 1024_u64) * 70 / 100);
        assert!(check_training_memory(600 * 1024 * 1024, 1024 * 1024 * 1024).is_err());
        assert!(check_training_memory(400 * 1024 * 1024, 1024 * 1024 * 1024).is_ok());
    }

    #[test] fn profile_limits_are_monotonic() {
        let low = TrainingProfile::LowMemory.capacity();
        let balanced = TrainingProfile::Balanced.capacity();
        let high = TrainingProfile::HighCapacity.capacity();

        assert!(low.max_training_bytes < balanced.max_training_bytes);
        assert!(balanced.max_training_bytes < high.max_training_bytes);
        assert!(low.max_validation_bytes < balanced.max_validation_bytes);
        assert!(balanced.max_validation_bytes < high.max_validation_bytes);
        assert!(low.max_test_bytes < balanced.max_test_bytes);
        assert!(balanced.max_test_bytes < high.max_test_bytes);
        assert!(low.vocabulary_size < balanced.vocabulary_size);
        assert!(balanced.vocabulary_size < high.vocabulary_size);
        assert!(low.context_length < balanced.context_length);
        assert!(balanced.context_length < high.context_length);
        assert!(low.hidden_size < balanced.hidden_size);
        assert!(balanced.hidden_size < high.hidden_size);
        assert!(low.layers < balanced.layers);
        assert!(balanced.layers < high.layers);
        assert!(low.estimated_peak_ram_bytes < balanced.estimated_peak_ram_bytes);
        assert!(balanced.estimated_peak_ram_bytes < high.estimated_peak_ram_bytes);
    }
}
