//! Deterministic corpus-level orchestration for Dragon's native decoder.
//!
//! The runner consumes caller-owned token slices in bounded batches. It never
//! loads a corpus file or stores training data in the repository. A short
//! corpus is rejected instead of silently producing zero updates.

use super::{
    model::{DecoderModel, ModelError},
    training::{cross_entropy_with_gradients, TokenBatcher, TrainingError},
};
use std::{fmt, time::Instant};

/// Errors from a corpus run, preserving model failures separately from
/// batching/configuration failures.
#[derive(Debug)]
pub enum TrainingRunError {
    Training(TrainingError),
    Model(ModelError),
}

impl fmt::Display for TrainingRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Training(error) => write!(f, "training runner failed: {error}"),
            Self::Model(error) => write!(f, "model training/evaluation failed: {error}"),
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
}

/// Run deterministic sequential next-token training for at most max_steps.
///
/// When the end of the supplied corpus is reached, the runner begins another
/// deterministic pass from its start. The caller owns corpus loading/splitting
/// and must supply a genuinely held-out validation slice.
pub fn run_training<F>(
    model: &mut DecoderModel,
    optimizer: &mut super::training::AdamW,
    training_tokens: &[u32],
    validation_tokens: Option<&[u32]>,
    config: &TrainingRunConfig,
    mut on_progress: F,
) -> Result<TrainingRunSummary, TrainingRunError>
where
    F: FnMut(&TrainingMetrics),
{
    config.validate(model.config().context_length)?;
    let stride = config.batch_size * config.sequence_length;
    let mut steps_completed = 0_u64;
    let mut tokens_processed = 0_u64;
    let mut final_training_loss = f32::NAN;
    let mut final_validation_loss = None;
    let started = Instant::now();

    while steps_completed < config.max_steps {
        let mut batches = TokenBatcher::new(
            training_tokens,
            config.batch_size,
            config.sequence_length,
        )?;
        let mut made_progress = false;

        while steps_completed < config.max_steps {
            let Some(batch) = batches.next_batch() else { break };
            let result = model.train_step(&batch.inputs, &batch.targets, 0, optimizer)?;
            steps_completed += 1;
            tokens_processed = tokens_processed.saturating_add(stride as u64);
            final_training_loss = result.loss;
            made_progress = true;

            let validation_loss = if config.validation_interval > 0
                && steps_completed % config.validation_interval == 0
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
                tokens_processed,
                elapsed_seconds,
                tokens_per_second: if elapsed_seconds > 0.0 {
                    tokens_processed as f64 / elapsed_seconds
                } else { 0.0 },
            };
            on_progress(&metrics);
        }

        if !made_progress {
            return Err(TrainingError::InvalidConfig(
                "training corpus contains no complete batch",
            ).into());
        }
    }

    let elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(TrainingRunSummary {
        steps_completed,
        tokens_processed,
        final_training_loss,
        final_validation_loss,
        elapsed_seconds,
        tokens_per_second: if elapsed_seconds > 0.0 {
            tokens_processed as f64 / elapsed_seconds
        } else { 0.0 },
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
    use crate::intelligence::{AdamW, ModelConfig, TrainingConfig};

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
}
