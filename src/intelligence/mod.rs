//! Dragon's native, from-scratch language-model foundations.
//!
//! This module deliberately contains no pretrained weights or external model
//! runtime. The first milestone establishes a reproducible tokenizer and a
//! validated model configuration before tensor execution and training arrive.
pub mod model_config;
pub mod tensor;
pub mod transformer;
pub mod tokenizer;

pub use model_config::{ModelConfig, ModelConfigError};
pub use tensor::{Tensor2D, TensorError};
pub use transformer::{apply_rope, causal_self_attention};
pub use tokenizer::{Tokenizer, TokenizerError};
