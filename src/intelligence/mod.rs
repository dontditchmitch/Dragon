//! Dragon's native, from-scratch language-model foundations.
//!
//! This module contains no pretrained weights or external model runtime. It
//! provides a reproducible tokenizer, validated architecture configuration,
//! CPU tensor primitives, Transformer blocks, a decoder forward/backward pass,
//! and reusable training primitives.
pub mod artifact_io;
pub mod autograd;
pub mod checkpoint;
pub mod dataset;
pub mod dataset_prepare;
pub mod local_dataset;
pub mod json_dataset;
pub mod personality_data;
pub mod training_profile;
pub mod training_control;
pub mod model;
pub mod model_config;
pub mod inference;
pub mod instruction_dataset;
pub mod instruction_corpus;
pub mod instruction_runner;
pub mod instruction_training_service;
pub mod tensor;
pub mod training;
pub mod training_runner;
pub mod training_service;
pub mod transformer;
pub mod tokenizer;
pub mod streaming_runner;
pub mod token_corpus;

pub use dataset_prepare::{assess_prepared_conversations, prepare_approved_conversations, verify_prepared_conversations, DatasetPreparationConfig, DatasetReadiness, DatasetReadinessStatus, PreparationError, PreparedDataset};
pub use dataset::{count_splits, read_approved_conversations, split_for_source, ConversationExample, ConversationTurn, DatasetError, DatasetManifest, DatasetSource, DatasetSplit};
pub use json_dataset::{preview_json_dataset, JsonDatasetKind, JsonDatasetPreview, JsonFieldMapping, JsonImportError, JsonTrainingRecord};
pub use training_profile::{assess_memory, check_training_memory, recommend_profile, training_memory_budget, CapacityDecision, TrainingCapacity, TrainingProfile};
pub use local_dataset::{collect_supported_text_files, evaluate_prepared_dataset, prepare_dataset, DatasetEvaluation, DatasetPrepareRequest, DatasetPrepareSummary};
pub use checkpoint::{
    load_checkpoint, load_checkpoint_with_origin, save_checkpoint, tokenizer_fingerprint, CheckpointMetadata,
    RestoredTrainingState, TrainingProgress,
};
pub use model::{DecoderModel, DecoderModelGradients, ModelError, TrainingStepResult, MAX_REFERENCE_MODEL_PARAMETERS};
pub use model_config::{ModelConfig, ModelConfigError};
pub use inference::NativeLanguageModel;
pub use instruction_dataset::{assess_instruction_dataset, prepare_instruction_dataset, InstructionDatasetManifest, InstructionDatasetReadiness, InstructionDatasetRequest, InstructionDatasetSummary, InstructionExample, InstructionReadinessStatus};
pub use instruction_corpus::{load_supervised_split, InstructionCorpusError, SupervisedCorpus, SupervisedSequence};
pub use instruction_runner::{evaluate_instruction_corpus, run_instruction_training, InstructionRunConfig, InstructionRunSummary, InstructionTrainingMetrics};
pub use instruction_training_service::{promote_instruction_candidate, InstructionTrainingEvent, InstructionTrainingJob, InstructionTrainingJobConfig};
pub use tensor::{Tensor2D, TensorError};
pub use training::{
    clip_gradients, cross_entropy_with_gradients, cross_entropy_with_masked_gradients, global_gradient_norm, AdamW, AdamWState,
    TokenBatch, TokenBatcher, TrainingConfig, TrainingError,
};
pub use training_runner::{
    evaluate_corpus, run_training, run_training_resumable, TrainingMetrics, TrainingRunConfig,
    TrainingRunError, TrainingRunSummary,
};
pub use transformer::{apply_rope, causal_self_attention, AttentionKvCache, TransformerBlockGradients, TransformerBlockWeights};
pub use tokenizer::{Tokenizer, TokenizerError};
pub use token_corpus::{write_token_corpus, TokenCorpus, TokenCorpusError};
pub use streaming_runner::run_training_from_token_corpus;
