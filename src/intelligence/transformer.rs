//! Reference Transformer primitives built on Dragon's small CPU tensor core.
use super::{Tensor2D, TensorError};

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

#[cfg(test)]
mod tests {
    use super::*;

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
