//! Dragon's small, inspectable decoder-only Transformer reference model.
//!
//! This is a forward-pass implementation, not a trained assistant. It starts
//! from deterministic random weights and therefore must not be presented as
//! capable of useful language generation until a trained checkpoint exists.

use super::{
    autograd::rms_norm_scaled_backward,
    model_config::{ModelConfig, ModelConfigError},
    tensor::{Tensor2D, TensorError},
    training::{cross_entropy_with_gradients, AdamW, TrainingError},
    transformer::{rms_norm_scaled, AttentionKvCache, TransformerBlockGradients, TransformerBlockWeights},
};
use std::{cmp::Ordering, fmt};

/// A conservative ceiling for the reference f32 model: 128 million parameters
/// is approximately 512 MiB for weights alone. Training will need a separate,
/// stricter memory budget for gradients and optimizer state.
pub const MAX_REFERENCE_MODEL_PARAMETERS: u64 = 128_000_000;

#[derive(Debug)]
pub enum ModelError {
    InvalidConfig(ModelConfigError),
    Tensor(TensorError),
    Training(TrainingError),
    EmptySequence,
    ContextExceeded { requested: usize, maximum: usize },
    InvalidToken { token: u32, vocabulary: usize },
    ParameterLimitExceeded { requested: u64, maximum: u64 },
    AllocationSizeOverflow,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(error) => write!(f, "invalid model configuration: {error}"),
            Self::Tensor(error) => write!(f, "tensor operation failed: {error}"),
            Self::Training(error) => write!(f, "training operation failed: {error}"),
            Self::EmptySequence => write!(f, "model input must contain at least one token"),
            Self::ContextExceeded { requested, maximum } => {
                write!(f, "requested context position {requested} exceeds model limit {maximum}")
            }
            Self::InvalidToken { token, vocabulary } => {
                write!(f, "token ID {token} is outside vocabulary size {vocabulary}")
            }
            Self::ParameterLimitExceeded { requested, maximum } => write!(
                f,
                "model has {requested} parameters; reference CPU limit is {maximum}"
            ),
            Self::AllocationSizeOverflow => write!(f, "model allocation size overflow"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<ModelConfigError> for ModelError {
    fn from(error: ModelConfigError) -> Self {
        Self::InvalidConfig(error)
    }
}

impl From<TensorError> for ModelError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<TrainingError> for ModelError {
    fn from(error: TrainingError) -> Self {
        Self::Training(error)
    }
}

/// Summary returned after one successful optimizer-backed model update.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingStepResult {
    pub loss: f32,
    pub gradient_norm: f32,
    pub learning_rate: f32,
    pub optimizer_step: u64,
}

/// Gradients for the model's tied embedding table, final normalization,
/// and decoder blocks in forward layer order.
#[derive(Clone, Debug)]
pub struct DecoderModelGradients {
    pub token_embeddings: Tensor2D,
    pub final_norm: Vec<f32>,
    pub blocks: Vec<TransformerBlockGradients>,
}

/// A decoder-only Transformer with tied input/output token embeddings.
pub struct DecoderModel {
    config: ModelConfig,
    token_embeddings: Tensor2D,
    blocks: Vec<TransformerBlockWeights>,
    final_norm: Vec<f32>,
    parameter_count: u64,
}

impl DecoderModel {
    /// Initialize a reproducible reference model. The seed is recorded by the
    /// caller; no pretrained or downloaded weights are loaded.
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self, ModelError> {
        config.validate()?;
        let parameter_count = config.estimated_parameters()?;
        if parameter_count > MAX_REFERENCE_MODEL_PARAMETERS {
            return Err(ModelError::ParameterLimitExceeded {
                requested: parameter_count,
                maximum: MAX_REFERENCE_MODEL_PARAMETERS,
            });
        }

        let embedding_count = config
            .vocab_size
            .checked_mul(config.hidden_size)
            .ok_or(ModelError::AllocationSizeOverflow)?;
        let mut embedding_values = Vec::new();
        embedding_values
            .try_reserve_exact(embedding_count)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;

        let mut rng = DeterministicRng::new(seed);
        let embedding_limit = 1.0 / (config.hidden_size as f32).sqrt();
        for _ in 0..embedding_count {
            embedding_values.push((rng.next_f32() * 2.0 - 1.0) * embedding_limit);
        }
        let token_embeddings =
            Tensor2D::from_vec(config.vocab_size, config.hidden_size, embedding_values)?;

        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(config.num_layers)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for layer in 0..config.num_layers {
            let layer_seed = mix_seed(seed.wrapping_add(layer as u64));
            blocks.push(TransformerBlockWeights::deterministic(
                config.hidden_size,
                config.intermediate_size,
                config.num_attention_heads,
                layer_seed,
            )?);
        }

        Ok(Self {
            final_norm: vec![1.0; config.hidden_size],
            config,
            token_embeddings,
            blocks,
            parameter_count,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn parameter_count(&self) -> u64 {
        self.parameter_count
    }

    /// Run the complete decoder forward pass and return [sequence, vocabulary]
    /// next-token logits. position_offset supports callers that manage
    /// positional offsets; this reference implementation recomputes the
    /// supplied sequence and does not yet maintain a KV cache.
    pub fn forward(
        &self,
        token_ids: &[u32],
        position_offset: usize,
    ) -> Result<Tensor2D, ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::EmptySequence);
        }

        let end_position = position_offset
            .checked_add(token_ids.len())
            .ok_or(ModelError::AllocationSizeOverflow)?;
        if end_position > self.config.context_length {
            return Err(ModelError::ContextExceeded {
                requested: end_position,
                maximum: self.config.context_length,
            });
        }

        let hidden_size = self.config.hidden_size;
        let embedding_count = token_ids
            .len()
            .checked_mul(hidden_size)
            .ok_or(ModelError::AllocationSizeOverflow)?;
        let mut embedded = Vec::new();
        embedded
            .try_reserve_exact(embedding_count)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;

        for token in token_ids {
            let token_index = *token as usize;
            if token_index >= self.config.vocab_size {
                return Err(ModelError::InvalidToken {
                    token: *token,
                    vocabulary: self.config.vocab_size,
                });
            }
            let start = token_index * hidden_size;
            embedded.extend_from_slice(
                &self.token_embeddings.as_slice()[start..start + hidden_size],
            );
        }

        let mut hidden = Tensor2D::from_vec(token_ids.len(), hidden_size, embedded)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden, position_offset)?;
        }
        hidden = rms_norm_scaled(&hidden, &self.final_norm, 1e-5)?;

        // Tied output projection: logits = hidden states × token embedding transpose.
        let logit_count = token_ids
            .len()
            .checked_mul(self.config.vocab_size)
            .ok_or(ModelError::AllocationSizeOverflow)?;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(logit_count)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for row in 0..hidden.rows() {
            for token in 0..self.config.vocab_size {
                let embedding_start = token * hidden_size;
                let mut dot = 0.0_f32;
                for feature in 0..hidden_size {
                    dot += hidden.get(row, feature).ok_or(TensorError::InvalidShape)?
                        * self.token_embeddings.as_slice()[embedding_start + feature];
                }
                logits.push(dot);
            }
        }

        Ok(Tensor2D::from_vec(
            token_ids.len(),
            self.config.vocab_size,
            logits,
        )?)
    }

    /// Compute vocabulary logits only for the final input position.
    ///
    /// This is the inference path: unlike forward(), it avoids allocating a
    /// sequence-by-vocabulary logits matrix for every generated token.
    pub fn forward_last(
        &self,
        token_ids: &[u32],
        position_offset: usize,
    ) -> Result<Vec<f32>, ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::EmptySequence);
        }
        let end_position = position_offset
            .checked_add(token_ids.len())
            .ok_or(ModelError::AllocationSizeOverflow)?;
        if end_position > self.config.context_length {
            return Err(ModelError::ContextExceeded {
                requested: end_position,
                maximum: self.config.context_length,
            });
        }

        let hidden_size = self.config.hidden_size;
        let embedding_count = token_ids.len()
            .checked_mul(hidden_size)
            .ok_or(ModelError::AllocationSizeOverflow)?;
        let mut embedded = Vec::new();
        embedded.try_reserve_exact(embedding_count)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for token in token_ids {
            let token_index = *token as usize;
            if token_index >= self.config.vocab_size {
                return Err(ModelError::InvalidToken {
                    token: *token,
                    vocabulary: self.config.vocab_size,
                });
            }
            let start = token_index * hidden_size;
            embedded.extend_from_slice(
                &self.token_embeddings.as_slice()[start..start + hidden_size],
            );
        }

        let mut hidden = Tensor2D::from_vec(token_ids.len(), hidden_size, embedded)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden, position_offset)?;
        }
        hidden = rms_norm_scaled(&hidden, &self.final_norm, 1e-5)?;
        let last_row = hidden.rows() - 1;
        let mut logits = Vec::new();
        logits.try_reserve_exact(self.config.vocab_size)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for token in 0..self.config.vocab_size {
            let embedding_start = token * hidden_size;
            let mut dot = 0.0_f32;
            for feature in 0..hidden_size {
                dot += hidden.get(last_row, feature).ok_or(TensorError::InvalidShape)?
                    * self.token_embeddings.as_slice()[embedding_start + feature];
            }
            logits.push(dot);
        }
        Ok(logits)
    }

    /// Allocate one empty key/value cache for each decoder layer.
    pub fn new_kv_cache(&self) -> Vec<AttentionKvCache> {
        (0..self.blocks.len()).map(|_| AttentionKvCache::default()).collect()
    }

    /// Process one token at its absolute position and return next-token logits.
    /// Calls must be sequential: position zero, one, two, and so on.
    pub fn forward_cached_token(
        &self,
        token_id: u32,
        position: usize,
        caches: &mut [AttentionKvCache],
    ) -> Result<Vec<f32>, ModelError> {
        if position >= self.config.context_length {
            return Err(ModelError::ContextExceeded {
                requested: position + 1,
                maximum: self.config.context_length,
            });
        }
        if caches.len() != self.blocks.len()
            || caches.iter().any(|cache| cache.len() != position) {
            return Err(ModelError::Tensor(TensorError::InvalidShape));
        }
        let token_index = token_id as usize;
        if token_index >= self.config.vocab_size {
            return Err(ModelError::InvalidToken {
                token: token_id,
                vocabulary: self.config.vocab_size,
            });
        }
        let hidden_size = self.config.hidden_size;
        let start = token_index * hidden_size;
        let mut hidden = Tensor2D::from_vec(
            1, hidden_size,
            self.token_embeddings.as_slice()[start..start + hidden_size].to_vec(),
        )?;
        for (block, cache) in self.blocks.iter().zip(caches.iter_mut()) {
            hidden = block.forward_cached(&hidden, position, cache)?;
        }
        hidden = rms_norm_scaled(&hidden, &self.final_norm, 1e-5)?;
        let mut logits = Vec::new();
        logits.try_reserve_exact(self.config.vocab_size)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for token in 0..self.config.vocab_size {
            let embedding_start = token * hidden_size;
            let mut dot = 0.0_f32;
            for feature in 0..hidden_size {
                dot += hidden.get(0, feature).ok_or(TensorError::InvalidShape)?
                    * self.token_embeddings.as_slice()[embedding_start + feature];
            }
            logits.push(dot);
        }
        Ok(logits)
    }

    /// Compute mean next-token cross-entropy and backpropagate it through the
    /// complete decoder, including the tied input/output token embedding table.
    ///
    /// This is the first end-to-end model gradient path. It returns gradients
    /// without mutating parameters; optimizer integration remains a separate step.
    pub fn loss_and_backward(
        &self,
        token_ids: &[u32],
        target_ids: &[u32],
        position_offset: usize,
    ) -> Result<(f32, DecoderModelGradients), ModelError> {
        self.loss_and_backward_masked(token_ids, target_ids, &vec![true; target_ids.len()], position_offset)
    }

    /// Backpropagate response-only supervision. Prompt positions still provide
    /// causal context, but only enabled target positions contribute to loss.
    pub fn loss_and_backward_masked(
        &self,
        token_ids: &[u32],
        target_ids: &[u32],
        loss_mask: &[bool],
        position_offset: usize,
    ) -> Result<(f32, DecoderModelGradients), ModelError> {
        if token_ids.is_empty() {
            return Err(ModelError::EmptySequence);
        }
        if token_ids.len() != target_ids.len() || target_ids.len() != loss_mask.len() {
            return Err(ModelError::Training(TrainingError::ShapeMismatch));
        }
        let end_position = position_offset
            .checked_add(token_ids.len())
            .ok_or(ModelError::AllocationSizeOverflow)?;
        if end_position > self.config.context_length {
            return Err(ModelError::ContextExceeded {
                requested: end_position,
                maximum: self.config.context_length,
            });
        }

        let hidden_size = self.config.hidden_size;
        let embedding_count = token_ids.len()
            .checked_mul(hidden_size)
            .ok_or(ModelError::AllocationSizeOverflow)?;
        let mut embedded = Vec::new();
        embedded.try_reserve_exact(embedding_count)
            .map_err(|_| ModelError::AllocationSizeOverflow)?;
        for token in token_ids {
            let token_index = *token as usize;
            if token_index >= self.config.vocab_size {
                return Err(ModelError::InvalidToken {
                    token: *token,
                    vocabulary: self.config.vocab_size,
                });
            }
            let start = token_index * hidden_size;
            embedded.extend_from_slice(&self.token_embeddings.as_slice()[start..start + hidden_size]);
        }

        // Keep each block input for reverse traversal. The first entry is the
        // token embedding output; each subsequent entry is one block output.
        let mut hidden_states = Vec::with_capacity(self.blocks.len() + 1);
        hidden_states.push(Tensor2D::from_vec(token_ids.len(), hidden_size, embedded)?);
        for block in &self.blocks {
            let next = block.forward(hidden_states.last().ok_or(TensorError::InvalidShape)?, position_offset)?;
            hidden_states.push(next);
        }
        let final_block_output = hidden_states.last().ok_or(TensorError::InvalidShape)?;
        let final_hidden = rms_norm_scaled(final_block_output, &self.final_norm, 1e-5)?;

        // Tied output projection: logits = final_hidden × token_embeddings^T.
        let mut logits = Tensor2D::zeros(token_ids.len(), self.config.vocab_size)?;
        for row in 0..token_ids.len() {
            for token in 0..self.config.vocab_size {
                let embedding_start = token * hidden_size;
                let mut dot = 0.0_f32;
                for feature in 0..hidden_size {
                    dot += final_hidden.get(row, feature).ok_or(TensorError::InvalidShape)?
                        * self.token_embeddings.as_slice()[embedding_start + feature];
                }
                logits.set(row, token, dot);
            }
        }
        let (loss, logits_gradient) = super::training::cross_entropy_with_masked_gradients(&logits, target_ids, loss_mask)?;

        // Backpropagate through the tied output projection. This produces an
        // output-side embedding gradient that will later be accumulated with
        // the input lookup gradient from the tokenization path.
        let mut final_hidden_gradient = Tensor2D::zeros(token_ids.len(), hidden_size)?;
        let mut embedding_gradient = Tensor2D::zeros(self.config.vocab_size, hidden_size)?;
        for row in 0..token_ids.len() {
            for token in 0..self.config.vocab_size {
                let d_logit = logits_gradient.get(row, token).ok_or(TensorError::InvalidShape)?;
                let embedding_start = token * hidden_size;
                for feature in 0..hidden_size {
                    let old_hidden = final_hidden_gradient.get(row, feature).ok_or(TensorError::InvalidShape)?;
                    let embedding = self.token_embeddings.as_slice()[embedding_start + feature];
                    final_hidden_gradient.set(row, feature, old_hidden + d_logit * embedding);

                    let old_embedding = embedding_gradient.get(token, feature).ok_or(TensorError::InvalidShape)?;
                    let hidden_value = final_hidden.get(row, feature).ok_or(TensorError::InvalidShape)?;
                    embedding_gradient.set(token, feature, old_embedding + d_logit * hidden_value);
                }
            }
        }

        let (mut hidden_gradient, final_norm_gradient) = rms_norm_scaled_backward(
            final_block_output, &self.final_norm, 1e-5, &final_hidden_gradient,
        )?;

        // Reverse through all decoder blocks and restore gradients to forward order.
        let mut block_gradients = Vec::with_capacity(self.blocks.len());
        for layer in (0..self.blocks.len()).rev() {
            let (input_gradient, block_gradient) = self.blocks[layer].backward(
                &hidden_states[layer], position_offset, &hidden_gradient,
            )?;
            hidden_gradient = input_gradient;
            block_gradients.push(block_gradient);
        }
        block_gradients.reverse();

        // Accumulate the input embedding lookup path into the same tied table.
        for (row, token) in token_ids.iter().enumerate() {
            let token_index = *token as usize;
            for feature in 0..hidden_size {
                let old = embedding_gradient.get(token_index, feature).ok_or(TensorError::InvalidShape)?;
                let input_gradient = hidden_gradient.get(row, feature).ok_or(TensorError::InvalidShape)?;
                embedding_gradient.set(token_index, feature, old + input_gradient);
            }
        }

        Ok((loss, DecoderModelGradients {
            token_embeddings: embedding_gradient,
            final_norm: final_norm_gradient,
            blocks: block_gradients,
        }))
    }

    /// Apply one transactional AdamW update using this model's own gradients.
    ///
    /// Parameters and optimizer state are staged on copies and committed only
    /// after the optimizer step succeeds, preventing a failed update from
    /// leaving partially modified model weights or moments.
    pub fn train_step(
        &mut self,
        token_ids: &[u32],
        target_ids: &[u32],
        position_offset: usize,
        optimizer: &mut AdamW,
    ) -> Result<TrainingStepResult, ModelError> {
        self.train_step_masked(token_ids, target_ids, &vec![true; target_ids.len()], position_offset, optimizer)
    }

    /// Transactional optimizer update using only the enabled target positions.
    pub fn train_step_masked(
        &mut self,
        token_ids: &[u32],
        target_ids: &[u32],
        loss_mask: &[bool],
        position_offset: usize,
        optimizer: &mut AdamW,
    ) -> Result<TrainingStepResult, ModelError> {
        let (loss, model_gradients) = self.loss_and_backward_masked(token_ids, target_ids, loss_mask, position_offset)?;
        let mut parameters = self.flatten_parameters();
        let mut gradients = self.flatten_gradients(&model_gradients);
        if parameters.len() != self.parameter_count as usize {
            return Err(ModelError::Training(TrainingError::StateLengthMismatch {
                expected: self.parameter_count as usize,
                actual: parameters.len(),
            }));
        }
        if gradients.len() != parameters.len() {
            return Err(ModelError::Training(TrainingError::StateLengthMismatch {
                expected: parameters.len(),
                actual: gradients.len(),
            }));
        }

        let mut candidate_optimizer = optimizer.clone();
        let learning_rate = candidate_optimizer.config()
            .learning_rate_at(candidate_optimizer.state().step);
        let gradient_norm = candidate_optimizer.step(&mut parameters, &mut gradients, learning_rate)?;

        // Length is checked before any parameter mutation; copying fixed-size
        // slices cannot fail after this point.
        self.copy_parameters_from_flat(&parameters)?;
        let optimizer_step = candidate_optimizer.state().step;
        *optimizer = candidate_optimizer;
        Ok(TrainingStepResult { loss, gradient_norm, learning_rate, optimizer_step })
    }

    pub(crate) fn checkpoint_parameters(&self) -> Vec<f32> { self.flatten_parameters() }

    pub(crate) fn restore_checkpoint_parameters(&mut self, values: &[f32]) -> Result<(), ModelError> {
        if !values.iter().all(|v| v.is_finite()) {
            return Err(ModelError::Training(TrainingError::NonFiniteValue));
        }
        self.copy_parameters_from_flat(values)
    }

    fn flatten_parameters(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.parameter_count as usize);
        values.extend_from_slice(self.token_embeddings.as_slice());
        values.extend_from_slice(&self.final_norm);
        for block in &self.blocks {
            values.extend_from_slice(&block.attention_norm);
            values.extend_from_slice(block.query.as_slice());
            values.extend_from_slice(block.key.as_slice());
            values.extend_from_slice(block.value.as_slice());
            values.extend_from_slice(block.attention_output.as_slice());
            values.extend_from_slice(&block.feed_forward_norm);
            values.extend_from_slice(block.gate.as_slice());
            values.extend_from_slice(block.up.as_slice());
            values.extend_from_slice(block.down.as_slice());
        }
        values
    }

    fn flatten_gradients(&self, gradients: &DecoderModelGradients) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.parameter_count as usize);
        values.extend_from_slice(gradients.token_embeddings.as_slice());
        values.extend_from_slice(&gradients.final_norm);
        for block in &gradients.blocks {
            values.extend_from_slice(&block.attention_norm);
            values.extend_from_slice(block.query.as_slice());
            values.extend_from_slice(block.key.as_slice());
            values.extend_from_slice(block.value.as_slice());
            values.extend_from_slice(block.attention_output.as_slice());
            values.extend_from_slice(&block.feed_forward_norm);
            values.extend_from_slice(block.gate.as_slice());
            values.extend_from_slice(block.up.as_slice());
            values.extend_from_slice(block.down.as_slice());
        }
        values
    }

    fn copy_parameters_from_flat(&mut self, values: &[f32]) -> Result<(), ModelError> {
        if values.len() != self.parameter_count as usize {
            return Err(ModelError::Training(TrainingError::StateLengthMismatch {
                expected: self.parameter_count as usize,
                actual: values.len(),
            }));
        }
        let mut cursor = 0usize;
        copy_slice(self.token_embeddings.data_mut(), values, &mut cursor)?;
        copy_slice(&mut self.final_norm, values, &mut cursor)?;
        for block in &mut self.blocks {
            copy_slice(&mut block.attention_norm, values, &mut cursor)?;
            copy_slice(block.query.data_mut(), values, &mut cursor)?;
            copy_slice(block.key.data_mut(), values, &mut cursor)?;
            copy_slice(block.value.data_mut(), values, &mut cursor)?;
            copy_slice(block.attention_output.data_mut(), values, &mut cursor)?;
            copy_slice(&mut block.feed_forward_norm, values, &mut cursor)?;
            copy_slice(block.gate.data_mut(), values, &mut cursor)?;
            copy_slice(block.up.data_mut(), values, &mut cursor)?;
            copy_slice(block.down.data_mut(), values, &mut cursor)?;
        }
        if cursor != values.len() {
            return Err(ModelError::Training(TrainingError::StateLengthMismatch {
                expected: cursor,
                actual: values.len(),
            }));
        }
        Ok(())
    }

    /// Select the highest-logit token at the final sequence position.
    /// Sampling strategies are intentionally kept outside this reference core.
    pub fn greedy_next_token(
        &self,
        token_ids: &[u32],
        position_offset: usize,
    ) -> Result<u32, ModelError> {
        let logits = self.forward(token_ids, position_offset)?;
        let row_start = (logits.rows() - 1) * logits.cols();
        let row = &logits.as_slice()[row_start..row_start + logits.cols()];
        let mut best_index = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (index, value) in row.iter().enumerate() {
            if value.total_cmp(&best_value) == Ordering::Greater {
                best_index = index;
                best_value = *value;
            }
        }
        Ok(best_index as u32)
    }
}

fn copy_slice(destination: &mut [f32], source: &[f32], cursor: &mut usize) -> Result<(), ModelError> {
    let end = cursor.checked_add(destination.len()).ok_or(ModelError::AllocationSizeOverflow)?;
    if end > source.len() {
        return Err(ModelError::Training(TrainingError::StateLengthMismatch {
            expected: end,
            actual: source.len(),
        }));
    }
    destination.copy_from_slice(&source[*cursor..end]);
    *cursor = end;
    Ok(())
}

/// Small deterministic generator used only for reproducible initialization.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0xA076_1D64_78BD_642F
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix_seed(self.state)
    }

    fn next_f32(&mut self) -> f32 {
        let mantissa = (self.next_u64() >> 40) as u32;
        mantissa as f32 / 16_777_216.0
    }
}

fn mix_seed(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 300,
            context_length: 8,
            hidden_size: 8,
            num_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 12,
        }
    }

    #[test]
    fn full_forward_pass_returns_finite_sequence_logits() {
        let model = DecoderModel::new(small_config(), 7).unwrap();
        let logits = model.forward(&[1, 2, 3], 0).unwrap();
        assert_eq!((logits.rows(), logits.cols()), (3, 300));
        assert!(logits.as_slice().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn final_position_logits_match_last_row_of_full_forward() {
        let model = DecoderModel::new(small_config(), 17).unwrap();
        let full = model.forward(&[8, 9, 10, 11], 0).unwrap();
        let final_logits = model.forward_last(&[8, 9, 10, 11], 0).unwrap();
        assert_eq!(final_logits.len(), full.cols());
        for (column, value) in final_logits.iter().enumerate() {
            assert!((*value - full.get(3, column).unwrap()).abs() < 1e-6);
        }
    }

    #[test]
    fn initialization_and_forward_pass_are_deterministic() {
        let first = DecoderModel::new(small_config(), 42).unwrap();
        let second = DecoderModel::new(small_config(), 42).unwrap();
        assert_eq!(
            first.forward(&[4, 5, 6], 0).unwrap(),
            second.forward(&[4, 5, 6], 0).unwrap()
        );
    }

    #[test]
    fn causal_forward_pass_does_not_change_prefix_logits() {
        let model = DecoderModel::new(small_config(), 11).unwrap();
        let prefix = model.forward(&[1, 2], 0).unwrap();
        let extended = model.forward(&[1, 2, 3], 0).unwrap();
        for row in 0..2 {
            for column in 0..300 {
                assert!(
                    (prefix.get(row, column).unwrap() - extended.get(row, column).unwrap()).abs()
                        < 1e-5
                );
            }
        }
    }

    #[test]
    fn whole_model_backward_matches_tied_embedding_finite_difference() {
        use super::super::training::cross_entropy_with_gradients;

        fn objective(model: &DecoderModel, inputs: &[u32], targets: &[u32]) -> f32 {
            let logits = model.forward(inputs, 0).unwrap();
            cross_entropy_with_gradients(&logits, targets).unwrap().0
        }
        fn numerical<F: Fn(f32) -> f32>(value: f32, f: F) -> f32 {
            let epsilon = 1e-3;
            (f(value + epsilon) - f(value - epsilon)) / (2.0 * epsilon)
        }

        let model = DecoderModel::new(small_config(), 73).unwrap();
        let inputs = [1, 2, 1];
        let targets = [2, 1, 3];
        let (loss, gradients) = model.loss_and_backward(&inputs, &targets, 0).unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        assert_eq!(gradients.blocks.len(), model.blocks.len());
        assert!(gradients.token_embeddings.as_slice().iter().all(|value| value.is_finite()));

        let original = model.token_embeddings.get(1, 0).unwrap();
        let numeric = numerical(original, |candidate| {
            let mut changed = DecoderModel::new(small_config(), 73).unwrap();
            changed.token_embeddings.set(1, 0, candidate);
            objective(&changed, &inputs, &targets)
        });
        let analytic = gradients.token_embeddings.get(1, 0).unwrap();
        assert!((numeric - analytic).abs() < 2e-3, "numeric={numeric}, analytic={analytic}");
    }

    #[test]
    fn optimizer_backed_train_step_updates_model_and_restorable_state() {
        use super::super::training::TrainingConfig;

        let mut model = DecoderModel::new(small_config(), 83).unwrap();
        let parameter_count = model.parameter_count() as usize;
        let mut config = TrainingConfig::default();
        config.learning_rate = 1e-3;
        config.warmup_steps = 0;
        config.total_steps = 20;
        let mut optimizer = AdamW::new(config.clone(), parameter_count).unwrap();
        let before = model.token_embeddings.as_slice().to_vec();
        let result = model.train_step(&[1, 2, 1], &[2, 1, 3], 0, &mut optimizer).unwrap();

        assert!(result.loss.is_finite() && result.loss > 0.0);
        assert!(result.gradient_norm.is_finite());
        assert!(result.learning_rate > 0.0);
        assert_eq!(result.optimizer_step, 1);
        assert_eq!(optimizer.state().step, 1);
        assert_ne!(before, model.token_embeddings.as_slice());

        let restored = AdamW::from_state(config, optimizer.state().clone(), parameter_count).unwrap();
        assert_eq!(restored.state().step, 1);
        assert_eq!(restored.state().first_moment, optimizer.state().first_moment);
    }

    #[test]
    fn failed_optimizer_update_does_not_mutate_model_or_optimizer() {
        use super::super::training::TrainingConfig;

        let mut model = DecoderModel::new(small_config(), 89).unwrap();
        let parameter_count = model.parameter_count() as usize;
        let config = TrainingConfig::default();
        let mut optimizer = AdamW::new(config, parameter_count - 1).unwrap();
        let before = model.token_embeddings.as_slice().to_vec();
        let state_before = optimizer.state().clone();
        assert!(matches!(
            model.train_step(&[1, 2], &[2, 3], 0, &mut optimizer),
            Err(ModelError::Training(TrainingError::StateLengthMismatch { .. }))
        ));
        assert_eq!(before, model.token_embeddings.as_slice());
        assert_eq!(state_before, *optimizer.state());
    }

    #[test]
    fn masked_model_loss_matches_only_supervised_causal_positions() {
        let model = DecoderModel::new(small_config(), 91).unwrap();
        let inputs = [1, 2, 3];
        let targets = [2, 3, 4];
        let mask = [false, false, true];
        let (loss, gradients) = model.loss_and_backward_masked(&inputs, &targets, &mask, 0).unwrap();
        let logits = model.forward(&inputs, 0).unwrap();
        let selected = Tensor2D::from_vec(
            1, logits.cols(),
            logits.as_slice()[2 * logits.cols()..3 * logits.cols()].to_vec(),
        ).unwrap();
        let expected = super::super::training::cross_entropy_with_gradients(&selected, &[4]).unwrap().0;
        assert!((loss - expected).abs() < 1e-5);
        assert!(gradients.token_embeddings.as_slice().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn whole_model_backward_rejects_invalid_targets_and_shapes() {
        let model = DecoderModel::new(small_config(), 79).unwrap();
        assert!(matches!(
            model.loss_and_backward(&[1, 2], &[1], 0),
            Err(ModelError::Training(TrainingError::ShapeMismatch))
        ));
        assert!(matches!(
            model.loss_and_backward(&[1], &[300], 0),
            Err(ModelError::Training(TrainingError::InvalidTarget { .. }))
        ));
    }

    #[test]
    fn cached_token_logits_match_full_context_logits_at_every_position() {
        let model = DecoderModel::new(small_config(), 123).unwrap();
        let tokens = [1_u32, 7, 3, 11, 5, 2];
        let mut caches = model.new_kv_cache();

        for (position, token) in tokens.iter().copied().enumerate() {
            let cached = model.forward_cached_token(token, position, &mut caches).unwrap();
            let full = model.forward_last(&tokens[..=position], 0).unwrap();
            assert_eq!(cached.len(), full.len());
            for (index, (left, right)) in cached.iter().zip(full.iter()).enumerate() {
                assert!(
                    (left - right).abs() < 2e-5,
                    "cached/full mismatch at position {position}, logit {index}: {left} vs {right}"
                );
            }
            assert!(caches.iter().all(|cache| cache.len() == position + 1));
        }
    }

    #[test]
    fn cached_token_rejects_skipped_positions_without_mutating_cache() {
        let model = DecoderModel::new(small_config(), 124).unwrap();
        let mut caches = model.new_kv_cache();
        assert!(model.forward_cached_token(1, 1, &mut caches).is_err());
        assert!(caches.iter().all(|cache| cache.is_empty()));
    }

    #[test]
    fn greedy_generation_returns_a_valid_vocabulary_id() {
        let model = DecoderModel::new(small_config(), 13).unwrap();
        let token = model.greedy_next_token(&[1, 2, 3], 0).unwrap();
        assert!((token as usize) < model.config().vocab_size);
    }

    #[test]
    fn rejects_empty_and_out_of_range_input() {
        let model = DecoderModel::new(small_config(), 17).unwrap();
        assert!(matches!(
            model.forward(&[], 0),
            Err(ModelError::EmptySequence)
        ));
        assert!(matches!(
            model.forward(&[300], 0),
            Err(ModelError::InvalidToken { .. })
        ));
    }

    #[test]
    fn rejects_context_overflow() {
        let model = DecoderModel::new(small_config(), 19).unwrap();
        assert!(matches!(
            model.forward(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 0),
            Err(ModelError::ContextExceeded { .. })
        ));
        assert!(matches!(
            model.forward(&[1, 2], 7),
            Err(ModelError::ContextExceeded { .. })
        ));
    }

    #[test]
    fn refuses_models_above_the_reference_memory_ceiling() {
        let mut config = small_config();
        config.vocab_size = 100_000_000;
        assert!(matches!(
            DecoderModel::new(config, 23),
            Err(ModelError::ParameterLimitExceeded { .. })
        ));
    }
}
