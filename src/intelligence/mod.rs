//! Dragon's native, from-scratch language-model foundations.
//!
//! This module contains no pretrained weights or external model runtime. It
//! provides a reproducible tokenizer, validated architecture configuration,
//! CPU tensor primitives, Transformer blocks, and a decoder forward pass.
//! Training, checkpoint loading, and production inference are still pending.
pub mod model;
pub mod model_config;
pub mod tensor;
pub mod transformer;
pub mod tokenizer;

pub use model::{DecoderModel, ModelError, MAX_REFERENCE_MODEL_PARAMETERS};
pub use model_config::{ModelConfig, ModelConfigError};
pub use tensor::{Tensor2D, TensorError};
pub use transformer::{apply_rope, causal_self_attention};
pub use tokenizer::{Tokenizer, TokenizerError};
