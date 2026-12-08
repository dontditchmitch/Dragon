//! Training primitives for Dragon's native language model.
//!
//! Provides stable next-token loss and its logits derivative, deterministic
//! token batching, gradient clipping, warmup/cosine scheduling, and AdamW
//! with restorable optimizer state.
//!
//! This is not yet an end-to-end Transformer trainer: the decoder has no
//! backward pass, so parameter gradients must come from a future model
//! backpropagation implementation.

use super::Tensor2D;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum TrainingError {
    InvalidConfig(&'static str),
    ShapeMismatch,
    EmptyBatch,
    InvalidTarget { target: u32, vocabulary: usize },
    NonFiniteValue,
    StateLengthMismatch { expected: usize, actual: usize },
    StepOverflow,
}

impl fmt::Display for TrainingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(field) => write!(f, "invalid training configuration: {field}"),
            Self::ShapeMismatch => write!(f, "training tensor and target shapes do not match"),
            Self::EmptyBatch => write!(f, "training batch must not be empty"),
            Self::InvalidTarget { target, vocabulary } => {
                write!(f, "target token {target} is outside vocabulary size {vocabulary}")
            }
            Self::NonFiniteValue => write!(f, "training values must all be finite"),
            Self::StateLengthMismatch { expected, actual } => {
                write!(f, "optimizer state expects {expected} parameters, received {actual}")
            }
            Self::StepOverflow => write!(f, "optimizer step counter overflow"),
        }
    }
}
impl std::error::Error for TrainingError {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub max_gradient_norm: f32,
    pub warmup_steps: u64,
    pub total_steps: u64,
}
impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.1,
            max_gradient_norm: 1.0,
            warmup_steps: 100,
            total_steps: 10_000,
        }
    }
}
impl TrainingConfig {
    pub fn validate(&self) -> Result<(), TrainingError> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(TrainingError::InvalidConfig("learning_rate"));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(TrainingError::InvalidConfig("beta1"));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(TrainingError::InvalidConfig("beta2"));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(TrainingError::InvalidConfig("epsilon"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(TrainingError::InvalidConfig("weight_decay"));
        }
        if !self.max_gradient_norm.is_finite() || self.max_gradient_norm <= 0.0 {
            return Err(TrainingError::InvalidConfig("max_gradient_norm"));
        }
        if self.total_steps == 0 || self.warmup_steps > self.total_steps {
            return Err(TrainingError::InvalidConfig("warmup_steps/total_steps"));
        }
        Ok(())
    }

    /// Linear warmup followed by cosine decay to zero.
    pub fn learning_rate_at(&self, completed_steps: u64) -> f32 {
        if self.warmup_steps > 0 && completed_steps < self.warmup_steps {
            return self.learning_rate * (completed_steps + 1) as f32
                / self.warmup_steps as f32;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let elapsed = completed_steps.saturating_sub(self.warmup_steps).min(decay_steps);
        let progress = elapsed as f32 / decay_steps as f32;
        self.learning_rate * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
    }
}

/// Stable mean cross-entropy and derivative with respect to logits.
/// logits is [batch, vocabulary], with one target token ID per row.
pub fn cross_entropy_with_gradients(
    logits: &Tensor2D,
    targets: &[u32],
) -> Result<(f32, Tensor2D), TrainingError> {
    cross_entropy_with_masked_gradients(logits, targets, &vec![true; targets.len()])
}

/// Stable mean cross-entropy over only enabled target positions. Masked rows
/// contribute neither loss nor gradient; the denominator is supervised tokens.
pub fn cross_entropy_with_masked_gradients(
    logits: &Tensor2D,
    targets: &[u32],
    loss_mask: &[bool],
) -> Result<(f32, Tensor2D), TrainingError> {
    if logits.rows() != targets.len() || targets.len() != loss_mask.len() {
        return Err(TrainingError::ShapeMismatch);
    }
    if targets.is_empty() || !loss_mask.iter().any(|enabled| *enabled) {
        return Err(TrainingError::EmptyBatch);
    }
    if !logits.as_slice().iter().all(|value| value.is_finite()) {
        return Err(TrainingError::NonFiniteValue);
    }

    let batch = logits.rows();
    let vocabulary = logits.cols();
    let supervised = loss_mask.iter().filter(|enabled| **enabled).count();
    let mut loss = 0.0_f64;
    let mut gradients = vec![0.0_f32; batch.checked_mul(vocabulary)
        .ok_or(TrainingError::InvalidConfig("logit gradient size overflow"))?];
    for (row, target) in targets.iter().enumerate() {
        let target_index = *target as usize;
        if target_index >= vocabulary {
            return Err(TrainingError::InvalidTarget { target: *target, vocabulary });
        }
        if !loss_mask[row] { continue; }
        let row_start = row * vocabulary;
        let values = &logits.as_slice()[row_start..row_start + vocabulary];
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exponentials = Vec::with_capacity(vocabulary);
        let mut denominator = 0.0_f64;
        for value in values {
            let exponential = (*value - maximum).exp();
            exponentials.push(exponential);
            denominator += exponential as f64;
        }
        let target_probability = exponentials[target_index] as f64 / denominator;
        loss -= target_probability.max(f64::MIN_POSITIVE).ln();
        for (index, exponential) in exponentials.into_iter().enumerate() {
            let probability = exponential as f64 / denominator;
            let derivative = probability - (if index == target_index { 1.0 } else { 0.0 });
            gradients[row_start + index] = (derivative / supervised as f64) as f32;
        }
    }
    Ok((
        (loss / supervised as f64) as f32,
        Tensor2D::from_vec(batch, vocabulary, gradients)
            .map_err(|_| TrainingError::ShapeMismatch)?,
    ))
}

pub fn global_gradient_norm(gradients: &[f32]) -> Result<f32, TrainingError> {
    if !gradients.iter().all(|value| value.is_finite()) {
        return Err(TrainingError::NonFiniteValue);
    }
    let squared_norm = gradients.iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    Ok(squared_norm.sqrt() as f32)
}

/// Clip gradients in place and return their pre-clipping global norm.
pub fn clip_gradients(
    gradients: &mut [f32],
    maximum_norm: f32,
) -> Result<f32, TrainingError> {
    if !maximum_norm.is_finite() || maximum_norm <= 0.0 {
        return Err(TrainingError::InvalidConfig("maximum_norm"));
    }
    let norm = global_gradient_norm(gradients)?;
    if norm > maximum_norm {
        let scale = maximum_norm / norm;
        for gradient in gradients {
            *gradient *= scale;
        }
    }
    Ok(norm)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdamWState {
    pub step: u64,
    pub first_moment: Vec<f32>,
    pub second_moment: Vec<f32>,
}
impl AdamWState {
    pub fn new(parameter_count: usize) -> Self {
        Self {
            step: 0,
            first_moment: vec![0.0; parameter_count],
            second_moment: vec![0.0; parameter_count],
        }
    }
    pub fn validate(&self, parameter_count: usize) -> Result<(), TrainingError> {
        if self.first_moment.len() != parameter_count {
            return Err(TrainingError::StateLengthMismatch {
                expected: parameter_count, actual: self.first_moment.len()
            });
        }
        if self.second_moment.len() != parameter_count {
            return Err(TrainingError::StateLengthMismatch {
                expected: parameter_count, actual: self.second_moment.len()
            });
        }
        if !self.first_moment.iter().all(|value| value.is_finite())
            || !self.second_moment.iter().all(|value| value.is_finite())
            || self.second_moment.iter().any(|value| *value < 0.0)
        {
            return Err(TrainingError::NonFiniteValue);
        }
        Ok(())
    }
}

/// AdamW optimizer over a caller-owned flat parameter vector.
#[derive(Clone, Debug)]
pub struct AdamW {
    config: TrainingConfig,
    state: AdamWState,
}
impl AdamW {
    pub fn new(config: TrainingConfig, parameter_count: usize) -> Result<Self, TrainingError> {
        config.validate()?;
        Ok(Self { config, state: AdamWState::new(parameter_count) })
    }
    pub fn from_state(
        config: TrainingConfig,
        state: AdamWState,
        parameter_count: usize,
    ) -> Result<Self, TrainingError> {
        config.validate()?;
        state.validate(parameter_count)?;
        Ok(Self { config, state })
    }
    pub fn state(&self) -> &AdamWState { &self.state }
    pub fn config(&self) -> &TrainingConfig { &self.config }

    /// Apply one AdamW update. Gradients are clipped before moment updates.
    pub fn step(
        &mut self,
        parameters: &mut [f32],
        gradients: &mut [f32],
        learning_rate: f32,
    ) -> Result<f32, TrainingError> {
        if parameters.len() != self.state.first_moment.len() {
            return Err(TrainingError::StateLengthMismatch {
                expected: self.state.first_moment.len(), actual: parameters.len()
            });
        }
        if gradients.len() != parameters.len() {
            return Err(TrainingError::StateLengthMismatch {
                expected: parameters.len(), actual: gradients.len()
            });
        }
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(TrainingError::InvalidConfig("step learning_rate"));
        }
        if !parameters.iter().all(|value| value.is_finite()) {
            return Err(TrainingError::NonFiniteValue);
        }
        let gradient_norm = clip_gradients(gradients, self.config.max_gradient_norm)?;
        let next_step = self.state.step.checked_add(1).ok_or(TrainingError::StepOverflow)?;
        let step = next_step as f64;
        let correction1 = 1.0 - f64::from(self.config.beta1).powf(step);
        let correction2 = 1.0 - f64::from(self.config.beta2).powf(step);
        for index in 0..parameters.len() {
            let gradient = gradients[index];
            let first = self.config.beta1 * self.state.first_moment[index]
                + (1.0 - self.config.beta1) * gradient;
            let second = self.config.beta2 * self.state.second_moment[index]
                + (1.0 - self.config.beta2) * gradient * gradient;
            self.state.first_moment[index] = first;
            self.state.second_moment[index] = second;
            let first_hat = f64::from(first) / correction1;
            let second_hat = f64::from(second) / correction2;
            let adaptive = (first_hat
                / (second_hat.sqrt() + f64::from(self.config.epsilon))) as f32;
            let decayed = parameters[index]
                * (1.0 - learning_rate * self.config.weight_decay);
            parameters[index] = decayed - learning_rate * adaptive;
        }
        if !parameters.iter().all(|value| value.is_finite()) {
            return Err(TrainingError::NonFiniteValue);
        }
        self.state.step = next_step;
        Ok(gradient_norm)
    }
}

/// A contiguous next-token batch from a tokenized corpus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBatch {
    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
    pub batch_size: usize,
    pub sequence_length: usize,
}

/// Sequential, reproducible batch iterator over a flat token stream.
pub struct TokenBatcher<'a> {
    tokens: &'a [u32],
    batch_size: usize,
    sequence_length: usize,
    cursor: usize,
}
impl<'a> TokenBatcher<'a> {
    pub fn new(
        tokens: &'a [u32],
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<Self, TrainingError> {
        if batch_size == 0 || sequence_length == 0 {
            return Err(TrainingError::InvalidConfig("batch_size/sequence_length"));
        }
        let required = batch_size.checked_mul(sequence_length)
            .and_then(|value| value.checked_add(1))
            .ok_or(TrainingError::InvalidConfig("batch dimensions overflow"))?;
        if tokens.len() < required {
            return Err(TrainingError::InvalidConfig("token corpus is too short"));
        }
        Ok(Self { tokens, batch_size, sequence_length, cursor: 0 })
    }

    /// Create a batch iterator positioned at an exact zero-based batch index.
    /// This supports deterministic resume without replaying earlier batches.
    pub fn at_batch(
        tokens: &'a [u32],
        batch_size: usize,
        sequence_length: usize,
        batch_index: usize,
    ) -> Result<Self, TrainingError> {
        let mut batcher = Self::new(tokens, batch_size, sequence_length)?;
        let stride = batch_size.checked_mul(sequence_length)
            .ok_or(TrainingError::InvalidConfig("batch dimensions overflow"))?;
        let batches_per_pass = (tokens.len() - 1) / stride;
        if batch_index >= batches_per_pass {
            return Err(TrainingError::InvalidConfig("batch index is outside corpus pass"));
        }
        batcher.cursor = batch_index.checked_mul(stride)
            .ok_or(TrainingError::InvalidConfig("batch cursor overflow"))?;
        Ok(batcher)
    }

    pub fn next_batch(&mut self) -> Option<TokenBatch> {
        let stride = self.batch_size.checked_mul(self.sequence_length)?;
        let end = self.cursor.checked_add(stride)?.checked_add(1)?;
        if end > self.tokens.len() { return None; }
        let mut inputs = Vec::with_capacity(stride);
        let mut targets = Vec::with_capacity(stride);
        for batch in 0..self.batch_size {
            let start = self.cursor + batch * self.sequence_length;
            inputs.extend_from_slice(&self.tokens[start..start + self.sequence_length]);
            targets.extend_from_slice(&self.tokens[start + 1..start + self.sequence_length + 1]);
        }
        self.cursor += stride;
        Some(TokenBatch { inputs, targets, batch_size: self.batch_size,
            sequence_length: self.sequence_length })
    }
    pub fn position(&self) -> usize { self.cursor }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_entropy_and_logits_gradient_are_finite_and_normalized() {
        let logits = Tensor2D::from_vec(2, 3, vec![2.0, 0.0, -1.0, 0.0, 1.0, 2.0]).unwrap();
        let (loss, gradients) = cross_entropy_with_gradients(&logits, &[0, 2]).unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        assert_eq!((gradients.rows(), gradients.cols()), (2, 3));
        for row in 0..2 {
            let sum = (0..3).map(|column| gradients.get(row, column).unwrap()).sum::<f32>();
            assert!(sum.abs() < 1e-6);
        }
        assert!(gradients.as_slice().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn cross_entropy_gradient_matches_finite_difference() {
        let values = vec![0.4_f32, -0.2, 1.1];
        let logits = Tensor2D::from_vec(1, 3, values.clone()).unwrap();
        let (_, gradient) = cross_entropy_with_gradients(&logits, &[2]).unwrap();
        let epsilon = 1e-3_f32;
        for index in 0..3 {
            let mut plus = values.clone();
            let mut minus = values.clone();
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let plus_loss = cross_entropy_with_gradients(
                &Tensor2D::from_vec(1, 3, plus).unwrap(), &[2]
            ).unwrap().0;
            let minus_loss = cross_entropy_with_gradients(
                &Tensor2D::from_vec(1, 3, minus).unwrap(), &[2]
            ).unwrap().0;
            let numerical = (plus_loss - minus_loss) / (2.0 * epsilon);
            assert!((numerical - gradient.get(0, index).unwrap()).abs() < 2e-4);
        }
    }

    #[test]
    fn masked_cross_entropy_ignores_prompt_targets_and_normalizes_supervised_rows() {
        let logits = Tensor2D::from_vec(
            2, 3, vec![3.0, 0.0, -1.0, 0.0, 1.0, 2.0],
        ).unwrap();
        let (masked_loss, gradients) =
            cross_entropy_with_masked_gradients(&logits, &[0, 2], &[false, true]).unwrap();
        let (expected_loss, expected_gradient) = cross_entropy_with_gradients(
            &Tensor2D::from_vec(1, 3, vec![0.0, 1.0, 2.0]).unwrap(), &[2],
        ).unwrap();
        assert!((masked_loss - expected_loss).abs() < 1e-6);
        assert!(gradients.as_slice()[..3].iter().all(|value| *value == 0.0));
        for (actual, expected) in gradients.as_slice()[3..].iter().zip(expected_gradient.as_slice()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn masked_cross_entropy_rejects_empty_or_misaligned_masks() {
        let logits = Tensor2D::zeros(2, 4).unwrap();
        assert!(matches!(
            cross_entropy_with_masked_gradients(&logits, &[0, 1], &[false, false]),
            Err(TrainingError::EmptyBatch)
        ));
        assert!(matches!(
            cross_entropy_with_masked_gradients(&logits, &[0, 1], &[true]),
            Err(TrainingError::ShapeMismatch)
        ));
    }

    #[test]
    fn cross_entropy_rejects_invalid_targets_and_shapes() {
        let logits = Tensor2D::zeros(1, 4).unwrap();
        assert!(matches!(cross_entropy_with_gradients(&logits, &[4]),
            Err(TrainingError::InvalidTarget { .. })));
        assert!(matches!(cross_entropy_with_gradients(&logits, &[]),
            Err(TrainingError::ShapeMismatch)));
    }

    #[test]
    fn gradient_clipping_enforces_global_norm() {
        let mut gradients = vec![3.0, 4.0];
        let original = clip_gradients(&mut gradients, 1.0).unwrap();
        assert!((original - 5.0).abs() < 1e-6);
        assert!((global_gradient_norm(&gradients).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn adamw_updates_parameters_and_restores_state() {
        let config = TrainingConfig { warmup_steps: 0, total_steps: 20,
            ..TrainingConfig::default() };
        let mut optimizer = AdamW::new(config.clone(), 2).unwrap();
        let mut parameters = vec![1.0, -1.0];
        let mut gradients = vec![0.5, -0.25];
        optimizer.step(&mut parameters, &mut gradients, 0.01).unwrap();
        assert_ne!(parameters, vec![1.0, -1.0]);
        let restored = AdamW::from_state(config, optimizer.state().clone(), 2).unwrap();
        assert_eq!(restored.state(), optimizer.state());
    }

    #[test]
    fn schedule_warms_up_then_decays_to_zero() {
        let config = TrainingConfig { learning_rate: 1.0, warmup_steps: 2,
            total_steps: 6, ..TrainingConfig::default() };
        assert!((config.learning_rate_at(0) - 0.5).abs() < 1e-6);
        assert!((config.learning_rate_at(1) - 1.0).abs() < 1e-6);
        assert!(config.learning_rate_at(6).abs() < 1e-6);
    }

    #[test]
    fn token_batches_are_sequential_and_shifted_one_token() {
        let tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut batches = TokenBatcher::new(&tokens, 2, 2).unwrap();
        let first = batches.next_batch().unwrap();
        assert_eq!(first.inputs, vec![10, 11, 12, 13]);
        assert_eq!(first.targets, vec![11, 12, 13, 14]);
        assert_eq!(batches.position(), 4);
        assert_eq!(batches.next_batch().unwrap().inputs, vec![14, 15, 16, 17]);
        assert!(batches.next_batch().is_none());
    }
}
