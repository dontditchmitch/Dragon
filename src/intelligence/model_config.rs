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
        }
    }
}

impl std::error::Error for ModelConfigError {}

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

        let embeddings = vocab.checked_mul(hidden).expect("validated model size overflow");
        let attention = 4_u64.checked_mul(hidden * hidden).expect("attention size overflow");
        let swiglu = 3_u64.checked_mul(hidden * intermediate).expect("feed-forward size overflow");
        let norms = 2 * hidden;
        let per_layer = attention + swiglu + norms;
        Ok(embeddings + layers * per_layer + hidden)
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
