//! Deterministic corpus-level orchestration for Dragon's native decoder.
//!
//! The runner consumes caller-owned token slices in bounded batches. It never
//! loads a corpus file or stores training data in the repository. A short
//! corpus is rejected instead of silently producing zero updates.

use super::{
    checkpoint::TrainingProgress,
    model::{DecoderModel, ModelError},
    training::{AdamW, TokenBatcher, TrainingError},
};
use serde::Serialize;
use std::{fmt, time::Instant};

/// Errors from a corpus run, preserving model failures separately from
/// batching/configuration failures.
#[derive(Debug)]
pub enum TrainingRunError {
    Training(TrainingError),
    Model(ModelError),
    Checkpoint(String),
}

impl fmt::Display for TrainingRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Training(error) => write!(f, "training runner failed: {error}"),
            Self::Model(error) => write!(f, "model training/evaluation failed: {error}"),
            Self::Checkpoint(error) => write!(f, "checkpoint callback failed: {error}"),
        }
    }
}
impl std::error::Error for TrainingRunError {}
impl From<TrainingError> for TrainingRunError {
    fn from(error: TrainingError) -> Self { Self::Training(error) }
}
impl From<ModelError> for TrainingRunError {
    fn from(error: ModelError) -> Self { Self::Model(error) }
}

/// Bounds each training/evaluation allocation and controls the run length.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TrainingRunConfig {
    pub batch_size: usize,
    pub sequence_length: usize,
    pub max_steps: u64,
    /// Run held-out validation after every N optimizer updates. Zero disables it.
    pub validation_interval: u64,
    /// Maximum validation batches per validation pass; prevents unbounded work.
    pub max_validation_batches: usize,
}

impl Default for TrainingRunConfig {
    fn default() -> Self {
        Self {
            batch_size: 1,
            sequence_length: 128,
            max_steps: 1_000,
            validation_interval: 100,
            max_validation_batches: 32,
        }
    }
}

impl TrainingRunConfig {
    pub fn validate(&self, context_length: usize) -> Result<(), TrainingError> {
        if self.batch_size == 0 || self.sequence_length == 0 || self.max_steps == 0 {
            return Err(TrainingError::InvalidConfig("training run dimensions/max_steps"));
        }
        if self.sequence_length > context_length {
            return Err(TrainingError::InvalidConfig("sequence_length exceeds model context"));
        }
        if self.validation_interval > 0 && self.max_validation_batches == 0 {
            return Err(TrainingError::InvalidConfig("max_validation_batches"));
        }
        self.batch_size.checked_mul(self.sequence_length)
            .ok_or(TrainingError::InvalidConfig("training batch size overflow"))?;
        Ok(())
    }
}

/// One progress sample. Validation loss is populated only when validation ran.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingMetrics {
    pub optimizer_step: u64,
    pub training_loss: f32,
    pub validation_loss: Option<f32>,
    pub gradient_norm: f32,
    pub learning_rate: f32,
    pub tokens_processed: u64,
    pub elapsed_seconds: f64,
    pub tokens_per_second: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingRunSummary {
    pub steps_completed: u64,
    pub tokens_processed: u64,
    pub final_training_loss: f32,
    pub final_validation_loss: Option<f32>,
    pub elapsed_seconds: f64,
    pub tokens_per_second: f64,
    pub stopped_early: bool,
}

/// Stable run identity excludes max_steps so an interrupted run can be resumed
/// with a different number of additional steps while preserving batch semantics.
#[derive(Serialize)]
struct TrainingRunIdentity {
    batch_size: usize,
    sequence_length: usize,
    validation_interval: u64,
    max_validation_batches: usize,
}

/// Run a fresh deterministic training segment using the legacy convenience API.
pub fn run_training<F>(
    model: &mut DecoderModel,
    optimizer: &mut AdamW,
    training_tokens: &[u32],
    validation_tokens: Option<&[u32]>,
    config: &TrainingRunConfig,
    on_progress: F,
) -> Result<TrainingRunSummary, TrainingRunError>
where
    F: FnMut(&TrainingMetrics),
{
    let mut progress = TrainingProgress {
        optimizer_step: optimizer.state().step,
        tokens_processed: 0,
        next_batch_index: 0,
        seed: 0,
        run_config_json: String::new(),
    };
    run_training_resumable(
        model, optimizer, training_tokens, validation_tokens, config, &mut progress,
        0, || false, |_, _, _| Ok(()), on_progress,
    )
}

/// Train from a persisted progress cursor. max_steps is the number of additional
/// updates for this invocation. A stop request is honored between optimizer
/// steps; checkpoint callbacks run periodically and once more before return.
///
/// The caller can wire the callback directly to save_checkpoint. The progress
/// object is advanced only after a successful model/optimizer update.
pub fn run_training_resumable<F, S, C>(
    model: &mut DecoderModel,
    optimizer: &mut AdamW,
    training_tokens: &[u32],
    validation_tokens: Option<&[u32]>,
    config: &TrainingRunConfig,
    progress: &mut TrainingProgress,
    checkpoint_interval: u64,
    mut should_stop: S,
    mut on_checkpoint: C,
    mut on_progress: F,
) -> Result<TrainingRunSummary, TrainingRunError>
where
    F: FnMut(&TrainingMetrics),
    S: FnMut() -> bool,
    C: FnMut(&DecoderModel, &AdamW, &TrainingProgress) -> Result<(), String>,
{
    config.validate(model.config().context_length)?;
    if progress.optimizer_step != optimizer.state().step {
        return Err(TrainingError::InvalidConfig(
            "checkpoint progress does not match optimizer step",
        ).into());
    }

    let identity = serde_json::to_string(&TrainingRunIdentity {
        batch_size: config.batch_size,
        sequence_length: config.sequence_length,
        validation_interval: config.validation_interval,
        max_validation_batches: config.max_validation_batches,
    }).map_err(|error| TrainingRunError::Checkpoint(error.to_string()))?;
    if progress.run_config_json.is_empty() {
        progress.run_config_json = identity;
    } else if progress.run_config_json != identity {
        return Err(TrainingError::InvalidConfig(
            "resume configuration does not match checkpoint",
        ).into());
    }

    let stride = config.batch_size.checked_mul(config.sequence_length)
        .ok_or(TrainingError::InvalidConfig("training batch size overflow"))?;
    // Validate that at least one complete batch exists before entering the loop.
    let _ = TokenBatcher::new(training_tokens, config.batch_size, config.sequence_length)?;
    let batches_per_pass = (training_tokens.len() - 1) / stride;
    let initial_tokens_processed = progress.tokens_processed;
    let mut steps_completed = 0_u64;
    let mut final_training_loss = f32::NAN;
    let mut final_validation_loss = None;
    let mut stopped_early = false;
    let mut last_checkpoint_step = None;
    let started = Instant::now();

    while steps_completed < config.max_steps {
        if should_stop() {
            stopped_early = true;
            break;
        }

        let local_batch_index = (progress.next_batch_index % batches_per_pass as u64) as usize;
        let mut batches = TokenBatcher::at_batch(
            training_tokens,
            config.batch_size,
            config.sequence_length,
            local_batch_index,
        )?;
        let batch = batches.next_batch().ok_or(TrainingError::InvalidConfig(
            "resume cursor does not point to a complete batch",
        ))?;

        let result = model.train_step(&batch.inputs, &batch.targets, 0, optimizer)?;
        steps_completed = steps_completed.checked_add(1).ok_or(TrainingError::StepOverflow)?;
        progress.optimizer_step = result.optimizer_step;
        progress.next_batch_index = progress.next_batch_index
            .checked_add(1).ok_or(TrainingError::StepOverflow)?;
        progress.tokens_processed = progress.tokens_processed
            .checked_add(stride as u64).ok_or(TrainingError::StepOverflow)?;
        final_training_loss = result.loss;

        let validation_loss = if config.validation_interval > 0
            && progress.optimizer_step % config.validation_interval == 0
        {
            match validation_tokens {
                Some(tokens) => Some(evaluate_corpus(
                    model,
                    tokens,
                    config.batch_size,
                    config.sequence_length,
                    config.max_validation_batches,
                )?),
                None => None,
            }
        } else {
            None
        };
        if validation_loss.is_some() {
            final_validation_loss = validation_loss;
        }

        let elapsed_seconds = started.elapsed().as_secs_f64();
        let metrics = TrainingMetrics {
            optimizer_step: result.optimizer_step,
            training_loss: result.loss,
            validation_loss,
            gradient_norm: result.gradient_norm,
            learning_rate: result.learning_rate,
            tokens_processed: progress.tokens_processed,
            elapsed_seconds,
            tokens_per_second: if elapsed_seconds > 0.0 {
                (progress.tokens_processed - initial_tokens_processed) as f64 / elapsed_seconds
            } else { 0.0 },
        };
        on_progress(&metrics);

        if checkpoint_interval > 0
            && progress.optimizer_step % checkpoint_interval == 0
        {
            on_checkpoint(model, optimizer, progress)
                .map_err(TrainingRunError::Checkpoint)?;
            last_checkpoint_step = Some(progress.optimizer_step);
        }
    }

    if last_checkpoint_step != Some(progress.optimizer_step) {
        on_checkpoint(model, optimizer, progress)
            .map_err(TrainingRunError::Checkpoint)?;
    }

    let elapsed_seconds = started.elapsed().as_secs_f64();
    let tokens_this_invocation = progress.tokens_processed - initial_tokens_processed;
    Ok(TrainingRunSummary {
        steps_completed,
        tokens_processed: tokens_this_invocation,
        final_training_loss,
        final_validation_loss,
        elapsed_seconds,
        tokens_per_second: if elapsed_seconds > 0.0 {
            tokens_this_invocation as f64 / elapsed_seconds
        } else { 0.0 },
        stopped_early,
    })
}

/// Evaluate mean next-token cross-entropy without mutating model or optimizer.
///
/// Evaluation is bounded by max_batches and uses the same deterministic
/// sequential batching rules as training.
pub fn evaluate_corpus(
    model: &DecoderModel,
    tokens: &[u32],
    batch_size: usize,
    sequence_length: usize,
    max_batches: usize,
) -> Result<f32, TrainingRunError> {
    if max_batches == 0 || batch_size == 0 || sequence_length == 0
        || sequence_length > model.config().context_length
    {
        return Err(TrainingError::InvalidConfig("validation batch/context limits").into());
    }
    let mut batches = TokenBatcher::new(tokens, batch_size, sequence_length)?;
    let mut weighted_loss = 0.0_f64;
    let mut evaluated_tokens = 0_u64;
    for _ in 0..max_batches {
        let Some(batch) = batches.next_batch() else { break };
        let logits = model.forward(&batch.inputs, 0)?;
        if logits.rows() != batch.targets.len()
            || !logits.as_slice().iter().all(|value| value.is_finite())
        {
            return Err(TrainingError::ShapeMismatch.into());
        }
        // Validation needs only the scalar loss; avoid allocating a second
        // logits-sized gradient tensor on memory-constrained CPU systems.
        let vocabulary = logits.cols();
        let mut batch_loss = 0.0_f64;
        for (row, target) in batch.targets.iter().enumerate() {
            let target_index = *target as usize;
            if target_index >= vocabulary {
                return Err(TrainingError::InvalidTarget {
                    target: *target,
                    vocabulary,
                }.into());
            }
            let row_values = &logits.as_slice()[row * vocabulary..(row + 1) * vocabulary];
            let maximum = row_values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator = row_values.iter()
                .map(|value| (f64::from(*value - maximum)).exp())
                .sum::<f64>();
            batch_loss += f64::from(maximum)
                + denominator.ln()
                - f64::from(row_values[target_index]);
        }
        let loss = (batch_loss / batch.targets.len() as f64) as f32;
        let count = batch.targets.len() as u64;
        weighted_loss += f64::from(loss) * count as f64;
        evaluated_tokens += count;
    }
    if evaluated_tokens == 0 {
        return Err(TrainingError::InvalidConfig(
            "validation corpus contains no complete batch",
        ).into());
    }
    Ok((weighted_loss / evaluated_tokens as f64) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intelligence::{
        load_checkpoint, save_checkpoint, tokenizer_fingerprint, AdamW, CheckpointMetadata,
        ModelConfig, Tokenizer, TrainingConfig, TrainingProgress,
    };
    use std::cell::Cell;

    fn small_model() -> DecoderModel {
        DecoderModel::new(ModelConfig {
            vocab_size: 256,
            context_length: 8,
            hidden_size: 8,
            num_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
        }, 7).unwrap()
    }

    #[test]
    fn corpus_runner_trains_and_reports_validation_metrics() {
        let mut model = small_model();
        let training = TrainingConfig {
            learning_rate: 1e-3,
            warmup_steps: 0,
            total_steps: 4,
            ..TrainingConfig::default()
        };
        let mut optimizer = AdamW::new(training, model.parameter_count() as usize).unwrap();
        let train_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let validation_tokens = [3, 4, 5, 6, 7, 8, 9, 10, 11];
        let config = TrainingRunConfig {
            batch_size: 1,
            sequence_length: 2,
            max_steps: 3,
            validation_interval: 1,
            max_validation_batches: 2,
        };
        let mut reports = Vec::new();
        let summary = run_training(
            &mut model,
            &mut optimizer,
            &train_tokens,
            Some(&validation_tokens),
            &config,
            |metrics| reports.push(metrics.clone()),
        ).unwrap();

        assert_eq!(summary.steps_completed, 3);
        assert_eq!(optimizer.state().step, 3);
        assert_eq!(summary.tokens_processed, 6);
        assert!(summary.final_training_loss.is_finite());
        assert!(summary.final_validation_loss.unwrap().is_finite());
        assert_eq!(reports.len(), 3);
        assert!(reports.iter().all(|sample| sample.validation_loss.is_some()));
    }

    #[test]
    fn validation_does_not_change_optimizer_state() {
        let model = small_model();
        let optimizer = AdamW::new(TrainingConfig::default(), model.parameter_count() as usize).unwrap();
        let state = optimizer.state().clone();
        let loss = evaluate_corpus(&model, &[1, 2, 3, 4, 5], 1, 2, 2).unwrap();
        assert!(loss.is_finite());
        assert_eq!(optimizer.state(), &state);
    }

    #[test]
    fn rejects_context_overflow_and_short_corpora() {
        let mut model = small_model();
        let mut optimizer = AdamW::new(TrainingConfig::default(), model.parameter_count() as usize).unwrap();
        let too_long = TrainingRunConfig {
            sequence_length: 9,
            max_steps: 1,
            ..TrainingRunConfig::default()
        };
        assert!(run_training(&mut model, &mut optimizer, &[1; 20], None, &too_long, |_| {}).is_err());
        let valid = TrainingRunConfig {
            batch_size: 2,
            sequence_length: 4,
            max_steps: 1,
            validation_interval: 0,
            max_validation_batches: 0,
        };
        assert!(run_training(&mut model, &mut optimizer, &[1, 2, 3], None, &valid, |_| {}).is_err());
    }
    
    #[test]
    fn interrupted_training_resumes_identically_to_uninterrupted_run() {
        let train_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let run_config = TrainingRunConfig {
            batch_size: 1,
            sequence_length: 2,
            max_steps: 4,
            validation_interval: 0,
            max_validation_batches: 0,
        };
        let optimizer_config = TrainingConfig {
            learning_rate: 1e-3,
            warmup_steps: 0,
            total_steps: 4,
            ..TrainingConfig::default()
        };

        let mut uninterrupted_model = small_model();
        let mut uninterrupted_optimizer =
            AdamW::new(optimizer_config.clone(), uninterrupted_model.parameter_count() as usize).unwrap();
        run_training(
            &mut uninterrupted_model,
            &mut uninterrupted_optimizer,
            &train_tokens,
            None,
            &run_config,
            |_| {},
        ).unwrap();

        let tokenizer = Tokenizer::train(["dragon checkpoint resume"], 256, 2).unwrap();
        let tokenizer_hash = tokenizer_fingerprint(&tokenizer).unwrap();
        let dataset_hash = "c".repeat(64);
        let metadata = CheckpointMetadata {
            tokenizer_sha256: tokenizer_hash.clone(),
            dataset_manifest_sha256: dataset_hash.clone(),
            code_revision: "test".into(),
            created_unix_seconds: 1,
        };
        let checkpoint_path = std::env::temp_dir()
            .join(format!("dragon-resume-{}.ckpt", std::process::id()));

        let mut interrupted_model = small_model();
        let mut interrupted_optimizer =
            AdamW::new(optimizer_config, interrupted_model.parameter_count() as usize).unwrap();
        let mut progress = TrainingProgress {
            optimizer_step: 0,
            tokens_processed: 0,
            next_batch_index: 0,
            seed: 7,
            run_config_json: String::new(),
        };
        let progress_reports = Cell::new(0_u64);
        let interrupted = run_training_resumable(
            &mut interrupted_model,
            &mut interrupted_optimizer,
            &train_tokens,
            None,
            &run_config,
            &mut progress,
            2,
            || progress_reports.get() >= 2,
            |model, optimizer, progress| {
                save_checkpoint(
                    &checkpoint_path,
                    model,
                    optimizer,
                    progress.clone(),
                    metadata.clone(),
                )
            },
            |_| progress_reports.set(progress_reports.get() + 1),
        ).unwrap();
        assert!(interrupted.stopped_early);
        assert_eq!(progress.optimizer_step, 2);
        assert_eq!(progress.next_batch_index, 2);

        let restored = load_checkpoint(&checkpoint_path, &tokenizer_hash, &dataset_hash).unwrap();
        let mut resumed_model = restored.model;
        let mut resumed_optimizer = restored.optimizer;
        let mut resumed_progress = restored.progress;
        let continuation_config = TrainingRunConfig {
            max_steps: 2,
            ..run_config
        };
        let resumed = run_training_resumable(
            &mut resumed_model,
            &mut resumed_optimizer,
            &train_tokens,
            None,
            &continuation_config,
            &mut resumed_progress,
            0,
            || false,
            |_, _, _| Ok(()),
            |_| {},
        ).unwrap();

        assert_eq!(resumed.steps_completed, 2);
        assert_eq!(
            resumed_model.checkpoint_parameters(),
            uninterrupted_model.checkpoint_parameters(),
        );
        assert_eq!(resumed_optimizer.state(), uninterrupted_optimizer.state());
        assert_eq!(resumed_progress.optimizer_step, 4);
        let _ = std::fs::remove_file(&checkpoint_path);
        let _ = std::fs::remove_file(checkpoint_path.with_file_name(
            format!("{}.bak", checkpoint_path.file_name().unwrap().to_string_lossy()),
        ));
    }


}
