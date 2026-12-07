//! Reverse-mode derivatives for Dragon's reference Transformer operations.
//!
//! These routines are deliberately explicit and allocation-heavy: they form a
//! correctness baseline for the eventual end-to-end training path. They are not
//! yet wired into DecoderModel's training loop.

use super::{tensor::{Tensor2D, TensorError}, transformer::{apply_rope, rms_norm_scaled}};

fn transpose(input: &Tensor2D) -> Result<Tensor2D, TensorError> {
    let mut out = Tensor2D::zeros(input.cols(), input.rows())?;
    for r in 0..input.rows() {
        for c in 0..input.cols() {
            out.set(c, r, input.get(r, c).ok_or(TensorError::InvalidShape)?);
        }
    }
    Ok(out)
}

fn add_in_place(target: &mut Tensor2D, source: &Tensor2D) -> Result<(), TensorError> {
    if target.rows() != source.rows() || target.cols() != source.cols() {
        return Err(TensorError::ShapeMismatch {
            left: (target.rows(), target.cols()),
            right: (source.rows(), source.cols()),
        });
    }
    for (a, b) in target.data_mut().iter_mut().zip(source.as_slice()) {
        *a += *b;
    }
    Ok(())
}

/// Backpropagate C = A * B. Returns gradients for A and B.
pub fn matmul_backward(
    a: &Tensor2D,
    b: &Tensor2D,
    output_gradient: &Tensor2D,
) -> Result<(Tensor2D, Tensor2D), TensorError> {
    let output = a.matmul(b)?;
    if output.rows() != output_gradient.rows() || output.cols() != output_gradient.cols() {
        return Err(TensorError::ShapeMismatch {
            left: (output.rows(), output.cols()),
            right: (output_gradient.rows(), output_gradient.cols()),
        });
    }
    let da = output_gradient.matmul(&transpose(b)?)?;
    let db = matmul(&transpose(a)?, output_gradient)?;
    Ok((da, db))
}

fn matmul(a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, TensorError> {
    a.matmul(b)
}

/// Backpropagate learned-scale RMSNorm. Returns (input gradient, scale gradient).
pub fn rms_norm_scaled_backward(
    input: &Tensor2D,
    scale: &[f32],
    epsilon: f32,
    output_gradient: &Tensor2D,
) -> Result<(Tensor2D, Vec<f32>), TensorError> {
    if scale.len() != input.cols() {
        return Err(TensorError::DataLength { expected: input.cols(), actual: scale.len() });
    }
    if input.rows() != output_gradient.rows() || input.cols() != output_gradient.cols() {
        return Err(TensorError::ShapeMismatch {
            left: (input.rows(), input.cols()),
            right: (output_gradient.rows(), output_gradient.cols()),
        });
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(TensorError::InvalidEpsilon);
    }
    let mut dx = Tensor2D::zeros(input.rows(), input.cols())?;
    let mut dscale = vec![0.0_f32; input.cols()];
    let width = input.cols() as f32;
    for row in 0..input.rows() {
        let mut mean_square = 0.0;
        for col in 0..input.cols() {
            let x = input.get(row, col).ok_or(TensorError::InvalidShape)?;
            mean_square += x * x / width;
        }
        let inv_rms = (mean_square + epsilon).sqrt().recip();
        let mut projection = 0.0;
        for col in 0..input.cols() {
            let x = input.get(row, col).ok_or(TensorError::InvalidShape)?;
            let dy_gamma = output_gradient.get(row, col).ok_or(TensorError::InvalidShape)? * scale[col];
            projection += dy_gamma * x;
            dscale[col] += output_gradient.get(row, col).ok_or(TensorError::InvalidShape)? * x * inv_rms;
        }
        for col in 0..input.cols() {
            let x = input.get(row, col).ok_or(TensorError::InvalidShape)?;
            let dy_gamma = output_gradient.get(row, col).ok_or(TensorError::InvalidShape)? * scale[col];
            let value = dy_gamma * inv_rms - x * inv_rms.powi(3) * projection / width;
            dx.set(row, col, value);
        }
    }
    Ok((dx, dscale))
}

/// Backpropagate the feature-wise rotary embedding. Rotation is orthogonal,
/// so the same position-dependent rotation is applied to the incoming gradient.
pub fn rope_backward(
    output_gradient: &Tensor2D,
    num_heads: usize,
    position_offset: usize,
) -> Result<Tensor2D, TensorError> {
    if num_heads == 0 || output_gradient.cols() % num_heads != 0 {
        return Err(TensorError::InvalidShape);
    }
    let head_dim = output_gradient.cols() / num_heads;
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(TensorError::InvalidShape);
    }
    let mut dx = output_gradient.clone();
    for position in 0..output_gradient.rows() {
        let absolute = position_offset.checked_add(position).ok_or(TensorError::InvalidShape)?;
        for head in 0..num_heads {
            for pair in 0..head_dim / 2 {
                let even = head * head_dim + pair * 2;
                let odd = even + 1;
                let angle = absolute as f32 * 10_000.0_f32.powf(-(2 * pair) as f32 / head_dim as f32);
                let (sin, cos) = angle.sin_cos();
                let gx = output_gradient.get(position, even).ok_or(TensorError::InvalidShape)?;
                let gy = output_gradient.get(position, odd).ok_or(TensorError::InvalidShape)?;
                dx.set(position, even, gx * cos + gy * sin);
                dx.set(position, odd, -gx * sin + gy * cos);
            }
        }
    }
    Ok(dx)
}

/// Backpropagate SwiGLU. Returns gradients for input, gate, up, and down weights.
pub fn swiglu_backward(
    input: &Tensor2D,
    gate_weight: &Tensor2D,
    up_weight: &Tensor2D,
    down_weight: &Tensor2D,
    output_gradient: &Tensor2D,
) -> Result<(Tensor2D, Tensor2D, Tensor2D, Tensor2D), TensorError> {
    let gate = input.matmul(gate_weight)?;
    let up = input.matmul(up_weight)?;
    if gate.rows() != up.rows() || gate.cols() != up.cols()
        || down_weight.rows() != gate.cols() || down_weight.cols() != input.cols()
    {
        return Err(TensorError::InvalidShape);
    }
    let activation = Tensor2D::from_vec(gate.rows(), gate.cols(),
        gate.as_slice().iter().zip(up.as_slice()).map(|(g, u)| silu(*g) * u).collect())?;
    if output_gradient.rows() != input.rows() || output_gradient.cols() != input.cols() {
        return Err(TensorError::ShapeMismatch {
            left: (input.rows(), input.cols()),
            right: (output_gradient.rows(), output_gradient.cols()),
        });
    }
    let (d_activation, d_down) = matmul_backward(&activation, down_weight, output_gradient)?;
    let mut d_gate = Tensor2D::zeros(gate.rows(), gate.cols())?;
    let mut d_up = Tensor2D::zeros(up.rows(), up.cols())?;
    for i in 0..gate.rows() {
        for j in 0..gate.cols() {
            let g = gate.get(i, j).ok_or(TensorError::InvalidShape)?;
            let u = up.get(i, j).ok_or(TensorError::InvalidShape)?;
            let da = d_activation.get(i, j).ok_or(TensorError::InvalidShape)?;
            d_gate.set(i, j, da * u * silu_derivative(g));
            d_up.set(i, j, da * silu(g));
        }
    }
    let (dx_gate, d_gate_weight) = matmul_backward(input, gate_weight, &d_gate)?;
    let (dx_up, d_up_weight) = matmul_backward(input, up_weight, &d_up)?;
    add_in_place(&mut dx_gate.clone(), &dx_up)?;
    let mut dx = dx_gate;
    add_in_place(&mut dx, &dx_up)?;
    Ok((dx, d_gate_weight, d_up_weight, d_down))
}

fn silu(x: f32) -> f32 {
    if x < -80.0 { 0.0 } else { x / (1.0 + (-x).exp()) }
}
fn silu_derivative(x: f32) -> f32 {
    if x < -80.0 { 0.0 } else {
        let sigmoid = 1.0 / (1.0 + (-x).exp());
        sigmoid + x * sigmoid * (1.0 - sigmoid)
    }
}

/// Backpropagate causal multi-head attention including RoPE.
/// Returns gradients for the original (pre-RoPE) query, key, and value tensors.
pub fn causal_self_attention_backward(
    query: &Tensor2D,
    key: &Tensor2D,
    value: &Tensor2D,
    num_heads: usize,
    position_offset: usize,
    output_gradient: &Tensor2D,
) -> Result<(Tensor2D, Tensor2D, Tensor2D), TensorError> {
    if query.rows() != key.rows() || query.rows() != value.rows()
        || query.cols() != key.cols() || query.cols() != value.cols()
        || query.rows() != output_gradient.rows() || query.cols() != output_gradient.cols()
        || num_heads == 0 || query.cols() % num_heads != 0
    {
        return Err(TensorError::InvalidShape);
    }
    let sequence = query.rows();
    let hidden = query.cols();
    let head_dim = hidden / num_heads;
    if head_dim == 0 || head_dim % 2 != 0 { return Err(TensorError::InvalidShape); }
    let q = apply_rope(query, num_heads, position_offset)?;
    let k = apply_rope(key, num_heads, position_offset)?;
    let mut dq_rope = Tensor2D::zeros(sequence, hidden)?;
    let mut dk_rope = Tensor2D::zeros(sequence, hidden)?;
    let mut dv = Tensor2D::zeros(sequence, hidden)?;
    let scale = (head_dim as f32).sqrt().recip();

    for head in 0..num_heads {
        let offset = head * head_dim;
        for row in 0..sequence {
            let mut probabilities = vec![0.0_f32; row + 1];
            let mut max_score = f32::NEG_INFINITY;
            for col in 0..=row {
                let mut dot = 0.0;
                for dim in 0..head_dim {
                    dot += q.get(row, offset + dim).ok_or(TensorError::InvalidShape)?
                        * k.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                }
                let score = dot * scale;
                probabilities[col] = score;
                max_score = max_score.max(score);
            }
            let mut denominator = 0.0;
            for p in &mut probabilities { *p = (*p - max_score).exp(); denominator += *p; }
            for p in &mut probabilities { *p /= denominator; }

            let mut weighted_probability_gradient = 0.0;
            for col in 0..=row {
                let mut dp = 0.0;
                for dim in 0..head_dim {
                    let go = output_gradient.get(row, offset + dim).ok_or(TensorError::InvalidShape)?;
                    let v = value.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                    dp += go * v;
                    let old = dv.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                    dv.set(col, offset + dim, old + probabilities[col] * go);
                }
                weighted_probability_gradient += probabilities[col] * dp;
            }
            for col in 0..=row {
                let dp = (0..head_dim).map(|dim|
                    output_gradient.get(row, offset + dim).unwrap()
                        * value.get(col, offset + dim).unwrap()).sum::<f32>();
                let ds = probabilities[col] * (dp - weighted_probability_gradient);
                for dim in 0..head_dim {
                    let qv = q.get(row, offset + dim).ok_or(TensorError::InvalidShape)?;
                    let kv = k.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                    let old_q = dq_rope.get(row, offset + dim).ok_or(TensorError::InvalidShape)?;
                    let old_k = dk_rope.get(col, offset + dim).ok_or(TensorError::InvalidShape)?;
                    dq_rope.set(row, offset + dim, old_q + ds * kv * scale);
                    dk_rope.set(col, offset + dim, old_k + ds * qv * scale);
                }
            }
        }
    }
    Ok((
        rope_backward(&dq_rope, num_heads, position_offset)?,
        rope_backward(&dk_rope, num_heads, position_offset)?,
        dv,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_sum(x: &Tensor2D) -> f32 { x.as_slice().iter().sum() }
    fn finite_difference<F>(values: &[f32], index: usize, f: F) -> f32
    where F: Fn(&[f32]) -> f32 {
        let epsilon = 1e-3;
        let mut plus = values.to_vec();
        let mut minus = values.to_vec();
        plus[index] += epsilon;
        minus[index] -= epsilon;
        (f(&plus) - f(&minus)) / (2.0 * epsilon)
    }

    #[test]
    fn matmul_backward_matches_finite_difference() {
        let av = vec![0.2, -0.3, 0.5, 0.7];
        let bv = vec![0.4, 0.1, -0.2, 0.6];
        let a = Tensor2D::from_vec(2, 2, av.clone()).unwrap();
        let b = Tensor2D::from_vec(2, 2, bv.clone()).unwrap();
        let upstream = Tensor2D::from_vec(2, 2, vec![0.3, -0.4, 0.2, 0.1]).unwrap();
        let (da, db) = matmul_backward(&a, &b, &upstream).unwrap();
        let numeric = finite_difference(&av, 1, |v| {
            let y = Tensor2D::from_vec(2, 2, v.to_vec()).unwrap().matmul(&b).unwrap();
            y.as_slice().iter().zip(upstream.as_slice()).map(|(x,g)| x*g).sum()
        });
        assert!((numeric - da.as_slice()[1]).abs() < 2e-4);
        let numeric_b = finite_difference(&bv, 2, |v| {
            let y = a.matmul(&Tensor2D::from_vec(2, 2, v.to_vec()).unwrap()).unwrap();
            y.as_slice().iter().zip(upstream.as_slice()).map(|(x,g)| x*g).sum()
        });
        assert!((numeric_b - db.as_slice()[2]).abs() < 2e-4);
    }

    #[test]
    fn rms_norm_backward_matches_finite_difference() {
        let values = vec![0.4, -0.7, 1.2];
        let x = Tensor2D::from_vec(1, 3, values.clone()).unwrap();
        let gamma = [1.1, 0.8, 1.3];
        let upstream = Tensor2D::from_vec(1, 3, vec![0.2, -0.4, 0.7]).unwrap();
        let (dx, dg) = rms_norm_scaled_backward(&x, &gamma, 1e-5, &upstream).unwrap();
        let numeric = finite_difference(&values, 0, |v| {
            let y = rms_norm_scaled(&Tensor2D::from_vec(1, 3, v.to_vec()).unwrap(), &gamma, 1e-5).unwrap();
            y.as_slice().iter().zip(upstream.as_slice()).map(|(a,b)|a*b).sum()
        });
        assert!((numeric - dx.as_slice()[0]).abs() < 3e-4);
        let numeric_gamma = {
            let mut plus = gamma;
            let mut minus = gamma;
            plus[1] += 1e-3;
            minus[1] -= 1e-3;
            let fp = rms_norm_scaled(&x, &plus, 1e-5).unwrap().as_slice().iter().zip(upstream.as_slice()).map(|(a,b)|a*b).sum::<f32>();
            let fm = rms_norm_scaled(&x, &minus, 1e-5).unwrap().as_slice().iter().zip(upstream.as_slice()).map(|(a,b)|a*b).sum::<f32>();
            (fp-fm)/2e-3
        };
        assert!((numeric_gamma - dg[1]).abs() < 3e-4);
    }

    #[test]
    fn swiglu_backward_matches_finite_difference() {
        let xv = vec![0.2, -0.4, 0.7, 0.1];
        let x = Tensor2D::from_vec(2, 2, xv.clone()).unwrap();
        let wg = Tensor2D::from_vec(2, 2, vec![0.1, 0.3, -0.2, 0.4]).unwrap();
        let wu = Tensor2D::from_vec(2, 2, vec![0.5, -0.1, 0.2, 0.6]).unwrap();
        let wd = Tensor2D::from_vec(2, 2, vec![0.2, 0.4, -0.3, 0.1]).unwrap();
        let upstream = Tensor2D::from_vec(2, 2, vec![0.3, -0.2, 0.5, 0.1]).unwrap();
        let (dx, _, _, _) = swiglu_backward(&x, &wg, &wu, &wd, &upstream).unwrap();
        let numeric = finite_difference(&xv, 2, |v| {
            let input = Tensor2D::from_vec(2, 2, v.to_vec()).unwrap();
            let gate = input.matmul(&wg).unwrap();
            let up = input.matmul(&wu).unwrap();
            let activated = Tensor2D::from_vec(2, 2, gate.as_slice().iter().zip(up.as_slice()).map(|(g,u)|silu(*g)*u).collect()).unwrap();
            let y = activated.matmul(&wd).unwrap();
            y.as_slice().iter().zip(upstream.as_slice()).map(|(a,b)|a*b).sum()
        });
        assert!((numeric - dx.as_slice()[2]).abs() < 4e-4);
    }

    #[test]
    fn attention_backward_matches_finite_difference() {
        use super::super::transformer::causal_self_attention;
        let qv = vec![0.2, 0.1, -0.3, 0.4];
        let q = Tensor2D::from_vec(2, 2, qv.clone()).unwrap();
        let k = Tensor2D::from_vec(2, 2, vec![0.1, -0.2, 0.3, 0.5]).unwrap();
        let v = Tensor2D::from_vec(2, 2, vec![0.4, 0.2, -0.1, 0.7]).unwrap();
        let upstream = Tensor2D::from_vec(2, 2, vec![0.3, -0.4, 0.2, 0.6]).unwrap();
        let (dq, _, _) = causal_self_attention_backward(&q, &k, &v, 1, 0, &upstream).unwrap();
        let numeric = finite_difference(&qv, 0, |values| {
            let query = Tensor2D::from_vec(2, 2, values.to_vec()).unwrap();
            let y = causal_self_attention(&query, &k, &v, 1, 0).unwrap();
            y.as_slice().iter().zip(upstream.as_slice()).map(|(a,b)|a*b).sum()
        });
        assert!((numeric - dq.as_slice()[0]).abs() < 6e-4);
    }

    #[test]
    fn rope_backward_is_inverse_rotation() {
        let gradient = Tensor2D::from_vec(2, 4, vec![1.0, 2.0, -1.0, 0.5, 0.3, -0.2, 0.8, 1.1]).unwrap();
        let forward = super::super::transformer::apply_rope(&gradient, 2, 3).unwrap();
        let backward = rope_backward(&forward, 2, 3).unwrap();
        for (a,b) in backward.as_slice().iter().zip(gradient.as_slice()) {
            assert!((a-b).abs() < 2e-5);
        }
    }
}
