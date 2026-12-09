//! Reference Transformer primitives built on Dragon's small CPU tensor core.
use super::{
    autograd::{causal_self_attention_backward, matmul_backward, rms_norm_scaled_backward, swiglu_backward},
    Tensor2D, TensorError,
};

const ROPE_BASE: f32 = 10_000.0;

/// Apply rotary positional embeddings to each attention head.
///
/// Input is [sequence, hidden]. The even/odd feature pairs are rotated
/// independently within each head. Query and key tensors use the same routine.
pub fn apply_rope(input: &Tensor2D, num_heads: usize, position_offset: usize) -> Result<Tensor2D, TensorError> {
    if num_heads == 0 || input.cols() % num_heads != 0 {
        return Err(TensorError::InvalidShape);
    }
    let head_dim = input.cols() / num_heads;
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(TensorError::InvalidShape);
    }
    let mut output = input.clone();
    for position in 0..input.rows() {
        let absolute_position = position_offset.checked_add(position).ok_or(TensorError::InvalidShape)?;
        for head in 0..num_heads {
            let head_start = head * head_dim;
            for pair in 0..(head_dim / 2) {
                let even = head_start + pair * 2;
                let odd = even + 1;
                let exponent = (2 * pair) as f32 / head_dim as f32;
                let angle = absolute_position as f32 * ROPE_BASE.powf(-exponent);
                let (sin, cos) = angle.sin_cos();
                let x = input.get(position, even).ok_or(TensorError::InvalidShape)?;
                let y = input.get(position, odd).ok_or(TensorError::InvalidShape)?;
                output.set(position, even, x * cos - y * sin);
                output.set(position, odd, x * sin + y * cos);
            }
        }
    }
    Ok(output)
}

/// Multi-head scaled dot-product self-attention with RoPE and a causal mask.
///
/// Query, key, and value must all have shape [sequence, hidden]. Each output
/// position can attend only to itself and earlier positions.
pub fn causal_self_attention(
    query: &Tensor2D,
    key: &Tensor2D,
    value: &Tensor2D,
    num_heads: usize,
    position_offset: usize,
) -> Result<Tensor2D, TensorError> {
    if query.rows() != key.rows() || query.rows() != value.rows()
        || query.cols() != key.cols() || query.cols() != value.cols()
    {
        return Err(TensorError::ShapeMismatch {
            left: (query.rows(), query.cols()),
            right: (key.rows(), key.cols()),
        });
    }
    if num_heads == 0 || query.cols() % num_heads != 0 {
        return Err(TensorError::InvalidShape);
    }
    let head_dim = query.cols() / num_heads;
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(TensorError::InvalidShape);
    }
    let q = apply_rope(query, num_heads, position_offset)?;
    let k = apply_rope(key, num_heads, position_offset)?;
    let sequence = query.rows();
    let hidden = query.cols();
    let mut output = Tensor2D::zeros(sequence, hidden)?;
    let scale = (head_dim as f32).sqrt().recip();

    for head in 0..num_heads {
        let offset = head * head_dim;
        for row in 0..sequence {
            let mut scores = vec![f32::NEG_INFINITY; sequence];
            let mut max_score = f32::NEG_INFINITY;
            for col in 0..=row {
                let mut dot = 0.0;
                for dim in 0..head_dim {
                    dot += q.get(row, offset + dim).ok_or(TensorError::InvalidShape)?
                        * k.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                }
                scores[col] = dot * scale;
                max_score = max_score.max(scores[col]);
            }
            let mut denominator = 0.0;
            for score in scores.iter_mut().take(row + 1) {
                *score = (*score - max_score).exp();
                denominator += *score;
            }
            for col in 0..=row {
                let probability = scores[col] / denominator;
                for dim in 0..head_dim {
                    let index = offset + dim;
                    let next = output.get(row, index).ok_or(TensorError::InvalidShape)?
                        + probability * value.get(col, index).ok_or(TensorError::InvalidShape)?;
                    output.set(row, index, next);
                }
            }
        }
    }
    Ok(output)
}


/// Apply RMS normalization with a learned per-feature scale (gamma).
pub fn rms_norm_scaled(input: &Tensor2D, scale: &[f32], epsilon: f32) -> Result<Tensor2D, TensorError> {
    if scale.len() != input.cols() {
        return Err(TensorError::DataLength { expected: input.cols(), actual: scale.len() });
    }
    let normalized = input.rms_norm(epsilon)?;
    Tensor2D::from_vec(normalized.rows(), normalized.cols(),
        normalized.as_slice().iter().enumerate().map(|(i, value)| value * scale[i % input.cols()]).collect())
}

/// SwiGLU feed-forward network. Weight shapes: [hidden, intermediate],
/// [hidden, intermediate], and [intermediate, hidden].
pub fn swiglu(input: &Tensor2D, gate_weight: &Tensor2D, up_weight: &Tensor2D, down_weight: &Tensor2D) -> Result<Tensor2D, TensorError> {
    let gate = input.matmul(gate_weight)?;
    let up = input.matmul(up_weight)?;
    if gate.rows() != up.rows() || gate.cols() != up.cols() {
        return Err(TensorError::ShapeMismatch { left:(gate.rows(),gate.cols()), right:(up.rows(),up.cols()) });
    }
    if down_weight.rows() != gate.cols() {
        return Err(TensorError::ShapeMismatch { left:(gate.rows(),gate.cols()), right:(down_weight.rows(),down_weight.cols()) });
    }
    let activated = Tensor2D::from_vec(gate.rows(), gate.cols(),
        gate.as_slice().iter().zip(up.as_slice()).map(|(g,u)| {
            let silu = if *g < -80.0 { 0.0 } else { *g / (1.0 + (-g).exp()) };
            silu * u
        }).collect())?;
    activated.matmul(down_weight)
}

/// Trainable parameters for one pre-norm decoder block. Matrix orientation
/// is input features by output features.
#[derive(Clone, Debug)]
pub struct TransformerBlockWeights {
    pub attention_norm: Vec<f32>,
    pub query: Tensor2D,
    pub key: Tensor2D,
    pub value: Tensor2D,
    pub attention_output: Tensor2D,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Tensor2D,
    pub up: Tensor2D,
    pub down: Tensor2D,
    pub num_heads: usize,
}

/// Gradients for every trainable parameter in one decoder block.
#[derive(Clone, Debug)]
pub struct TransformerBlockGradients {
    pub attention_norm: Vec<f32>,
    pub query: Tensor2D,
    pub key: Tensor2D,
    pub value: Tensor2D,
    pub attention_output: Tensor2D,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Tensor2D,
    pub up: Tensor2D,
    pub down: Tensor2D,
}

fn add_gradient(left: &Tensor2D, right: &Tensor2D) -> Result<Tensor2D, TensorError> {
    left.add(right)
}

/// Per-layer inference cache. Keys are stored after RoPE; values remain unrotated.
#[derive(Clone, Debug, Default)]
pub struct AttentionKvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl AttentionKvCache {
    pub fn len(&self) -> usize { self.keys.len() }
    pub fn is_empty(&self) -> bool { self.keys.is_empty() }
    pub fn clear(&mut self) { self.keys.clear(); self.values.clear(); }
}

impl TransformerBlockWeights {
    /// Deterministic reference initializer for tests and early experiments.
    /// It is reproducible, but is not claimed to be a production initializer.
    pub fn deterministic(hidden: usize, intermediate: usize, num_heads: usize, seed: u64) -> Result<Self, TensorError> {
        if hidden == 0 || intermediate == 0 || num_heads == 0 || hidden % num_heads != 0 || (hidden / num_heads) % 2 != 0 {
            return Err(TensorError::InvalidShape);
        }
        let mut state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let mut matrix = |rows: usize, cols: usize| -> Result<Tensor2D, TensorError> {
            let limit = (2.0 / (rows + cols) as f32).sqrt();
            let capacity = rows.checked_mul(cols).ok_or(TensorError::InvalidShape)?;
            let mut data = Vec::with_capacity(capacity);
            for _ in 0..capacity {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((bits >> 40) as u32) as f32 / 16_777_216.0;
                data.push((unit * 2.0 - 1.0) * limit);
            }
            Tensor2D::from_vec(rows, cols, data)
        };
        Ok(Self {
            attention_norm: vec![1.0; hidden],
            query: matrix(hidden, hidden)?,
            key: matrix(hidden, hidden)?,
            value: matrix(hidden, hidden)?,
            attention_output: matrix(hidden, hidden)?,
            feed_forward_norm: vec![1.0; hidden],
            gate: matrix(hidden, intermediate)?,
            up: matrix(hidden, intermediate)?,
            down: matrix(intermediate, hidden)?,
            num_heads,
        })
    }

    /// One decoder block: causal attention + residual, then SwiGLU + residual.
    pub fn forward(&self, input: &Tensor2D, position_offset: usize) -> Result<Tensor2D, TensorError> {
        let hidden = input.cols();
        if self.attention_norm.len() != hidden || self.feed_forward_norm.len() != hidden
            || self.query.rows() != hidden || self.query.cols() != hidden
            || self.key.rows() != hidden || self.key.cols() != hidden
            || self.value.rows() != hidden || self.value.cols() != hidden
            || self.attention_output.rows() != hidden || self.attention_output.cols() != hidden
            || self.gate.rows() != hidden || self.up.rows() != hidden
            || self.gate.cols() != self.up.cols()
            || self.down.rows() != self.gate.cols() || self.down.cols() != hidden {
            return Err(TensorError::InvalidShape);
        }
        let normalized = rms_norm_scaled(input, &self.attention_norm, 1e-5)?;
        let q = normalized.matmul(&self.query)?;
        let k = normalized.matmul(&self.key)?;
        let v = normalized.matmul(&self.value)?;
        let attended = causal_self_attention(&q, &k, &v, self.num_heads, position_offset)?;
        let projected = attended.matmul(&self.attention_output)?;
        let residual = input.add(&projected)?;
        let normalized = rms_norm_scaled(&residual, &self.feed_forward_norm, 1e-5)?;
        let feed_forward = swiglu(&normalized, &self.gate, &self.up, &self.down)?;
        residual.add(&feed_forward)
    }

    /// Incremental one-token forward pass using a per-layer KV cache.
    /// The cache must contain exactly the preceding positions for this sequence.
    pub fn forward_cached(
        &self,
        input: &Tensor2D,
        position: usize,
        cache: &mut AttentionKvCache,
    ) -> Result<Tensor2D, TensorError> {
        let hidden = input.cols();
        if input.rows() != 1 || self.attention_norm.len() != hidden
            || self.feed_forward_norm.len() != hidden
            || self.query.rows() != hidden || self.query.cols() != hidden
            || self.key.rows() != hidden || self.key.cols() != hidden
            || self.value.rows() != hidden || self.value.cols() != hidden
            || self.attention_output.rows() != hidden || self.attention_output.cols() != hidden
            || self.gate.rows() != hidden || self.up.rows() != hidden
            || self.gate.cols() != self.up.cols()
            || self.down.rows() != self.gate.cols() || self.down.cols() != hidden
            || self.num_heads == 0 || hidden % self.num_heads != 0
            || (hidden / self.num_heads) % 2 != 0
            || cache.keys.len() != position || cache.values.len() != position {
            return Err(TensorError::InvalidShape);
        }

        let normalized = rms_norm_scaled(input, &self.attention_norm, 1e-5)?;
        let query = apply_rope(&normalized.matmul(&self.query)?, self.num_heads, position)?;
        let key = apply_rope(&normalized.matmul(&self.key)?, self.num_heads, position)?;
        let value = normalized.matmul(&self.value)?;
        let new_key = key.as_slice().to_vec();
        let new_value = value.as_slice().to_vec();

        let head_dim = hidden / self.num_heads;
        let scale = (head_dim as f32).sqrt().recip();
        let mut attended = Tensor2D::zeros(1, hidden)?;
        for head in 0..self.num_heads {
            let offset = head * head_dim;
            let mut scores = Vec::with_capacity(position + 1);
            let mut max_score = f32::NEG_INFINITY;
            for cached_key in cache.keys.iter().chain(std::iter::once(&new_key)) {
                let mut dot = 0.0_f32;
                for dim in 0..head_dim {
                    dot += query.get(0, offset + dim).ok_or(TensorError::InvalidShape)?
                        * cached_key[offset + dim];
                }
                let score = dot * scale;
                max_score = max_score.max(score);
                scores.push(score);
            }
            let denominator: f32 = scores.iter().map(|score| (*score - max_score).exp()).sum();
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(TensorError::InvalidShape);
            }
            for (cached_position, score) in scores.iter().enumerate() {
                let probability = (*score - max_score).exp() / denominator;
                let cached_value = if cached_position == position {
                    &new_value
                } else {
                    &cache.values[cached_position]
                };
                for dim in 0..head_dim {
                    let index = offset + dim;
                    let old = attended.get(0, index).ok_or(TensorError::InvalidShape)?;
                    attended.set(0, index, old + probability * cached_value[index]);
                }
            }
        }

        // Append only after attention succeeds, keeping cache state transactional.
        cache.keys.push(new_key);
        cache.values.push(new_value);
        let projected = attended.matmul(&self.attention_output)?;
        let residual = input.add(&projected)?;
        let normalized = rms_norm_scaled(&residual, &self.feed_forward_norm, 1e-5)?;
        let feed_forward = swiglu(&normalized, &self.gate, &self.up, &self.down)?;
        residual.add(&feed_forward)
    }

    /// Backpropagate through this complete pre-norm decoder block.
    ///
    /// Returns the gradient with respect to the block input and gradients for
    /// every trainable block parameter. Residual paths are accumulated explicitly.
    pub fn backward(
        &self,
        input: &Tensor2D,
        position_offset: usize,
        output_gradient: &Tensor2D,
    ) -> Result<(Tensor2D, TransformerBlockGradients), TensorError> {
        let output = self.forward(input, position_offset)?;
        if output.rows() != output_gradient.rows() || output.cols() != output_gradient.cols() {
            return Err(TensorError::ShapeMismatch {
                left: (output.rows(), output.cols()),
                right: (output_gradient.rows(), output_gradient.cols()),
            });
        }

        // Recompute forward intermediates. This trades memory for compute and
        // keeps the reference implementation simple before activation caching.
        let attention_normalized = rms_norm_scaled(input, &self.attention_norm, 1e-5)?;
        let query = attention_normalized.matmul(&self.query)?;
        let key = attention_normalized.matmul(&self.key)?;
        let value = attention_normalized.matmul(&self.value)?;
        let attended = causal_self_attention(&query, &key, &value, self.num_heads, position_offset)?;
        let projected = attended.matmul(&self.attention_output)?;
        let residual = input.add(&projected)?;
        let feed_forward_normalized = rms_norm_scaled(&residual, &self.feed_forward_norm, 1e-5)?;

        // Second residual branch: residual + SwiGLU(feed_forward_normalized).
        let (d_feed_forward_normalized, d_gate, d_up, d_down) = swiglu_backward(
            &feed_forward_normalized, &self.gate, &self.up, &self.down, output_gradient,
        )?;
        let (d_residual_from_norm, d_feed_forward_norm) = rms_norm_scaled_backward(
            &residual, &self.feed_forward_norm, 1e-5, &d_feed_forward_normalized,
        )?;
        let d_residual = add_gradient(output_gradient, &d_residual_from_norm)?;

        // First residual branch: residual = input + attention(attn_norm(input)).
        let (d_attended, d_attention_output) =
            matmul_backward(&attended, &self.attention_output, &d_residual)?;
        let (d_query, d_key, d_value) = causal_self_attention_backward(
            &query, &key, &value, self.num_heads, position_offset, &d_attended,
        )?;
        let (d_norm_from_query, d_query_weight) =
            matmul_backward(&attention_normalized, &self.query, &d_query)?;
        let (d_norm_from_key, d_key_weight) =
            matmul_backward(&attention_normalized, &self.key, &d_key)?;
        let (d_norm_from_value, d_value_weight) =
            matmul_backward(&attention_normalized, &self.value, &d_value)?;
        let d_norm_qk = add_gradient(&d_norm_from_query, &d_norm_from_key)?;
        let d_norm_qkv = add_gradient(&d_norm_qk, &d_norm_from_value)?;
        let (d_input_from_norm, d_attention_norm) = rms_norm_scaled_backward(
            input, &self.attention_norm, 1e-5, &d_norm_qkv,
        )?;
        let d_input = add_gradient(&d_residual, &d_input_from_norm)?;

        Ok((d_input, TransformerBlockGradients {
            attention_norm: d_attention_norm,
            query: d_query_weight,
            key: d_key_weight,
            value: d_value_weight,
            attention_output: d_attention_output,
            feed_forward_norm: d_feed_forward_norm,
            gate: d_gate,
            up: d_up,
            down: d_down,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_rms_scale_is_applied_per_feature() {
        let x = Tensor2D::from_vec(1, 2, vec![3.0, 4.0]).unwrap();
        let y = rms_norm_scaled(&x, &[2.0, 0.5], 1e-8).unwrap();
        let denominator = (12.5_f32 + 1e-8).sqrt();
        assert!((y.get(0, 0).unwrap() - (3.0 / denominator * 2.0)).abs() < 1e-5);
        assert!((y.get(0, 1).unwrap() - (4.0 / denominator * 0.5)).abs() < 1e-5);
    }

    #[test]
    fn swiglu_returns_hidden_width() {
        let x = Tensor2D::from_vec(2, 2, vec![1.0, -1.0, 0.5, 2.0]).unwrap();
        let gate = Tensor2D::from_vec(2, 3, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let down = Tensor2D::from_vec(3, 2, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let y = swiglu(&x, &gate, &gate, &down).unwrap();
        assert_eq!((y.rows(), y.cols()), (2, 2));
        assert!(y.as_slice().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn deterministic_block_forward_is_repeatable_and_finite() {
        let weights = TransformerBlockWeights::deterministic(8, 12, 2, 42).unwrap();
        let input = Tensor2D::from_vec(3, 8, (0..24).map(|i| i as f32 / 24.0).collect()).unwrap();
        let first = weights.forward(&input, 0).unwrap();
        let second = weights.forward(&input, 0).unwrap();
        assert_eq!(first, second);
        assert!(first.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!((first.rows(), first.cols()), (3, 8));
    }

    #[test]
    fn complete_block_backward_matches_finite_differences() {
        fn objective(weights: &TransformerBlockWeights, input: &Tensor2D, upstream: &Tensor2D) -> f32 {
            let output = weights.forward(input, 1).unwrap();
            output.as_slice().iter().zip(upstream.as_slice()).map(|(a,b)| a*b).sum()
        }
        fn numerical<F: Fn(f32) -> f32>(value: f32, f: F) -> f32 {
            let epsilon = 1e-3;
            (f(value + epsilon) - f(value - epsilon)) / (2.0 * epsilon)
        }

        let weights = TransformerBlockWeights::deterministic(4, 6, 2, 91).unwrap();
        let input_values = vec![0.2, -0.3, 0.5, 0.7, -0.1, 0.4, 0.8, -0.2];
        let input = Tensor2D::from_vec(2, 4, input_values.clone()).unwrap();
        let upstream = Tensor2D::from_vec(2, 4, vec![
            0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.1, 0.6,
        ]).unwrap();
        let (input_gradient, gradients) = weights.backward(&input, 1, &upstream).unwrap();

        let weight_value = weights.query.get(0, 0).unwrap();
        let numeric_weight = numerical(weight_value, |candidate| {
            let mut changed = weights.clone();
            changed.query.set(0, 0, candidate);
            objective(&changed, &input, &upstream)
        });
        assert!((numeric_weight - gradients.query.get(0, 0).unwrap()).abs() < 1e-3);

        let input_value = input_values[2];
        let numeric_input = numerical(input_value, |candidate| {
            let mut changed = input_values.clone();
            changed[2] = candidate;
            let changed = Tensor2D::from_vec(2, 4, changed).unwrap();
            objective(&weights, &changed, &upstream)
        });
        assert!((numeric_input - input_gradient.as_slice()[2]).abs() < 1e-3);
        assert!(input_gradient.as_slice().iter().all(|value| value.is_finite()));
        assert!(gradients.query.as_slice().iter().all(|value| value.is_finite()));
        assert!(gradients.down.as_slice().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn deterministic_initializer_rejects_invalid_head_shape() {
        assert!(matches!(TransformerBlockWeights::deterministic(7, 12, 2, 1), Err(TensorError::InvalidShape)));
    }

    #[test]
    fn rope_preserves_vector_norm() {
        let input = Tensor2D::from_vec(2, 4, vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -3.0]).unwrap();
        let output = apply_rope(&input, 2, 0).unwrap();
        for row in 0..input.rows() {
            let before: f32 = (0..input.cols()).map(|c| input.get(row,c).unwrap().powi(2)).sum();
            let after: f32 = (0..output.cols()).map(|c| output.get(row,c).unwrap().powi(2)).sum();
            assert!((before-after).abs() < 1e-4);
        }
    }

    #[test]
    fn rope_changes_with_position_offset() {
        let input = Tensor2D::from_vec(1, 4, vec![1.0, 0.0, 1.0, 0.0]).unwrap();
        let first = apply_rope(&input, 2, 0).unwrap();
        let later = apply_rope(&input, 2, 4).unwrap();
        assert_ne!(first, later);
    }

    #[test]
    fn causal_attention_is_independent_of_future_values() {
        let q = Tensor2D::from_vec(3, 4, vec![1.,0.,0.,1., 0.,1.,1.,0., 1.,1.,0.,0.]).unwrap();
        let k = q.clone();
        let v1 = Tensor2D::from_vec(3, 4, vec![1.,2.,3.,4., 5.,6.,7.,8., 9.,10.,11.,12.]).unwrap();
        let v2 = Tensor2D::from_vec(3, 4, vec![1.,2.,3.,4., 5.,6.,7.,8., -99.,-99.,-99.,-99.]).unwrap();
        let a = causal_self_attention(&q,&k,&v1,2,0).unwrap();
        let b = causal_self_attention(&q,&k,&v2,2,0).unwrap();
        for col in 0..4 {
            assert!((a.get(0,col).unwrap()-b.get(0,col).unwrap()).abs()<1e-6);
            assert!((a.get(1,col).unwrap()-b.get(1,col).unwrap()).abs()<1e-6);
        }
        assert_ne!(a.get(2,0), b.get(2,0));
    }

    #[test]
    fn attention_rejects_odd_head_dimensions() {
        let x = Tensor2D::zeros(2, 6).unwrap();
        assert!(matches!(causal_self_attention(&x,&x,&x,2,0),Err(TensorError::InvalidShape)));
    }
}
