use serde::{Deserialize, Serialize};
use std::fmt;

/// Configuration for Dragon's planned decoder-only Transformer.
///
/// This describes the architecture; it does not yet allocate model weights or
/// execute inference. Embeddings are assumed to be tied for parameter estimates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 8_192,
            context_length: 1_024,
            hidden_size: 640,
            num_layers: 8,
            num_attention_heads: 10,
            intermediate_size: 1_728,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelConfigError {
    Zero(&'static str),
    HiddenSizeNotDivisibleByHeads,
    OddHeadDimension,
    VocabularyTooSmall,
    SizeOverflow,
    InvalidMemoryDimensions,
}

impl fmt::Display for ModelConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero(field) => write!(f, "{field} must be greater than zero"),
            Self::HiddenSizeNotDivisibleByHeads => {
                write!(f, "hidden_size must be divisible by num_attention_heads")
            }
            Self::OddHeadDimension => write!(f, "rotary attention requires an even head dimension"),
            Self::VocabularyTooSmall => write!(f, "vocab_size must include all 256 byte tokens"),
            Self::SizeOverflow => write!(f, "model memory or parameter estimate overflowed"),
            Self::InvalidMemoryDimensions => write!(f, "batch and sequence sizes must be non-zero and cached context must fit the model context"),
        }
    }
}

impl std::error::Error for ModelConfigError {}

/// Approximate f32 memory requirements for planning a model run.
/// Activation storage is a conservative planning estimate, not an allocator guarantee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMemoryEstimate {
    pub parameter_bytes: u64,
    pub gradient_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_bytes: u64,
}

impl ModelMemoryEstimate {
    pub fn inference_bytes(self) -> Option<u64> {
        self.parameter_bytes.checked_add(self.kv_cache_bytes)
    }

    pub fn training_bytes(self) -> Option<u64> {
        self.parameter_bytes.checked_add(self.gradient_bytes)?
            .checked_add(self.optimizer_state_bytes)?
            .checked_add(self.activation_bytes)
    }
}

impl ModelConfig {
    pub fn validate(&self) -> Result<(), ModelConfigError> {
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("context_length", self.context_length),
            ("hidden_size", self.hidden_size),
            ("num_layers", self.num_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("intermediate_size", self.intermediate_size),
        ] {
            if value == 0 {
                return Err(ModelConfigError::Zero(name));
            }
        }
        if self.vocab_size < 256 {
            return Err(ModelConfigError::VocabularyTooSmall);
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(ModelConfigError::HiddenSizeNotDivisibleByHeads);
        }
        if (self.hidden_size / self.num_attention_heads) % 2 != 0 {
            return Err(ModelConfigError::OddHeadDimension);
        }
        Ok(())
    }

    /// Approximate parameter count for a standard MHA + SwiGLU decoder.
    ///
    /// Includes token embeddings, attention projections, SwiGLU projections,
    /// and normalization vectors. Assumes tied input/output embeddings and
    /// excludes biases because the planned architecture is bias-free.
    pub fn estimated_parameters(&self) -> Result<u64, ModelConfigError> {
        self.validate()?;
        let vocab = self.vocab_size as u64;
        let hidden = self.hidden_size as u64;
        let intermediate = self.intermediate_size as u64;
        let layers = self.num_layers as u64;

        let embeddings = vocab.checked_mul(hidden).ok_or(ModelConfigError::SizeOverflow)?;
        let hidden_squared = hidden.checked_mul(hidden).ok_or(ModelConfigError::SizeOverflow)?;
        let hidden_intermediate = hidden.checked_mul(intermediate).ok_or(ModelConfigError::SizeOverflow)?;
        let attention = 4_u64.checked_mul(hidden_squared).ok_or(ModelConfigError::SizeOverflow)?;
        let swiglu = 3_u64.checked_mul(hidden_intermediate).ok_or(ModelConfigError::SizeOverflow)?;
        let norms = 2_u64.checked_mul(hidden).ok_or(ModelConfigError::SizeOverflow)?;
        let per_layer = attention.checked_add(swiglu).and_then(|v| v.checked_add(norms))
            .ok_or(ModelConfigError::SizeOverflow)?;
        embeddings.checked_add(layers.checked_mul(per_layer).ok_or(ModelConfigError::SizeOverflow)?)
            .and_then(|v| v.checked_add(hidden)).ok_or(ModelConfigError::SizeOverflow)
    }

    /// Estimate memory for f32 inference and training at the requested batch,
    /// sequence and cached-context sizes. Training includes weights, gradients,
    /// Adam first/second moments, and a planning allowance of 8 hidden-state
    /// tensors per layer/token. Allocator overhead and temporary matmul buffers
    /// are not included, so callers should retain additional headroom.
    pub fn estimate_memory(
        &self, batch_size: usize, sequence_length: usize, cached_context: usize,
    ) -> Result<ModelMemoryEstimate, ModelConfigError> {
        self.validate()?;
        if batch_size == 0 || sequence_length == 0 || sequence_length > self.context_length || cached_context > self.context_length {
            return Err(ModelConfigError::InvalidMemoryDimensions);
        }
        let parameters = self.estimated_parameters()?;
        let bytes = |count: u64| count.checked_mul(4).ok_or(ModelConfigError::SizeOverflow);
        let parameter_bytes = bytes(parameters)?;
        let gradient_bytes = parameter_bytes;
        let optimizer_state_bytes = parameter_bytes.checked_mul(2).ok_or(ModelConfigError::SizeOverflow)?;
        let batch = u64::try_from(batch_size).map_err(|_| ModelConfigError::SizeOverflow)?;
        let sequence = u64::try_from(sequence_length).map_err(|_| ModelConfigError::SizeOverflow)?;
        let cached = u64::try_from(cached_context).map_err(|_| ModelConfigError::SizeOverflow)?;
        let layers = self.num_layers as u64;
        let hidden = self.hidden_size as u64;
        let kv_elements = batch.checked_mul(layers).and_then(|v| v.checked_mul(cached))
            .and_then(|v| v.checked_mul(hidden)).and_then(|v| v.checked_mul(2))
            .ok_or(ModelConfigError::SizeOverflow)?;
        let activation_elements = batch.checked_mul(sequence).and_then(|v| v.checked_mul(layers))
            .and_then(|v| v.checked_mul(hidden)).and_then(|v| v.checked_mul(8))
            .ok_or(ModelConfigError::SizeOverflow)?;
        Ok(ModelMemoryEstimate {
            parameter_bytes,
            gradient_bytes,
            optimizer_state_bytes,
            kv_cache_bytes: bytes(kv_elements)?,
            activation_bytes: bytes(activation_elements)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_configuration_is_valid_and_in_expected_scale() {
        let config = ModelConfig::default();
        config.validate().unwrap();
        let parameters = config.estimated_parameters().unwrap();
        assert!(parameters > 40_000_000);
        assert!(parameters < 50_000_000);
    }

    #[test]
    fn memory_estimate_accounts_for_training_and_inference() {
        let config = ModelConfig { vocab_size: 512, context_length: 128, hidden_size: 64,
            num_layers: 2, num_attention_heads: 4, intermediate_size: 128 };
        let estimate = config.estimate_memory(1, 64, 128).unwrap();
        assert_eq!(estimate.gradient_bytes, estimate.parameter_bytes);
        assert_eq!(estimate.optimizer_state_bytes, estimate.parameter_bytes * 2);
        assert!(estimate.training_bytes().unwrap() > estimate.inference_bytes().unwrap());
        assert!(estimate.kv_cache_bytes > 0);
    }

    #[test]
    fn memory_estimate_rejects_invalid_dimensions() {
        let config = ModelConfig::default();
        assert_eq!(config.estimate_memory(0, 1, 1), Err(ModelConfigError::InvalidMemoryDimensions));
        assert_eq!(config.estimate_memory(1, 1_025, 1), Err(ModelConfigError::InvalidMemoryDimensions));
    }

    #[test]
    fn rejects_invalid_attention_dimensions() {
        let mut config = ModelConfig::default();
        config.hidden_size = 641;
        assert_eq!(config.validate(), Err(ModelConfigError::HiddenSizeNotDivisibleByHeads));
    }

    #[test]
    fn rejects_odd_rotary_head_dimension() {
        let mut config = ModelConfig::default();
        config.hidden_size = 630;
        config.num_attention_heads = 10;
        assert_eq!(config.validate(), Err(ModelConfigError::OddHeadDimension));
    }

    #[test]
    fn rejects_vocabulary_smaller_than_byte_alphabet() {
        let mut config = ModelConfig::default();
        config.vocab_size = 255;
        assert_eq!(config.validate(), Err(ModelConfigError::VocabularyTooSmall));
    }
}
