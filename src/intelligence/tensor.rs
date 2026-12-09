//! Dependency-free CPU tensor primitives: a transparent correctness baseline.
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum TensorError {
    InvalidShape,
    DataLength { expected: usize, actual: usize },
    ShapeMismatch { left: (usize, usize), right: (usize, usize) },
    NotSquare { rows: usize, cols: usize },
    InvalidEpsilon,
}
impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "dimensions must be non-zero and must not overflow"),
            Self::DataLength { expected, actual } => write!(f, "expected {expected} values, received {actual}"),
            Self::ShapeMismatch { left, right } => write!(f, "incompatible shapes {left:?} and {right:?}"),
            Self::NotSquare { rows, cols } => write!(f, "causal softmax requires square input, got {rows}x{cols}"),
            Self::InvalidEpsilon => write!(f, "epsilon must be finite and greater than zero"),
        }
    }
}
impl std::error::Error for TensorError {}

/// Row-major two-dimensional tensor backed by f32 values.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor2D { rows: usize, cols: usize, data: Vec<f32> }
impl Tensor2D {
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, TensorError> {
        let expected = rows.checked_mul(cols).filter(|_| rows > 0 && cols > 0).ok_or(TensorError::InvalidShape)?;
        if data.len() != expected { return Err(TensorError::DataLength { expected, actual: data.len() }); }
        Ok(Self { rows, cols, data })
    }
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, TensorError> {
        let len = rows.checked_mul(cols).filter(|_| rows > 0 && cols > 0).ok_or(TensorError::InvalidShape)?;
        Ok(Self { rows, cols, data: vec![0.0; len] })
    }
    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }
    pub fn as_slice(&self) -> &[f32] { &self.data }
    /// Mutable row-major storage for explicit optimizer and gradient operations.
    pub fn data_mut(&mut self) -> &mut [f32] { &mut self.data }
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        (row < self.rows && col < self.cols).then(|| self.data[row * self.cols + col])
    }
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> bool {
        if row >= self.rows || col >= self.cols { return false; }
        self.data[row * self.cols + col] = value; true
    }
    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        self.ensure_same_shape(other)?;
        Self::from_vec(self.rows, self.cols, self.data.iter().zip(&other.data).map(|(a,b)| a+b).collect())
    }
    /// [m,k] x [k,n] -> [m,n], using a simple cache-friendly i-k-j loop.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        if self.cols != other.rows {
            return Err(TensorError::ShapeMismatch { left:(self.rows,self.cols), right:(other.rows,other.cols) });
        }
        let mut out = Self::zeros(self.rows, other.cols)?;
        let output_width = other.cols;
        for row in 0..self.rows {
            let left_row = &self.data[row * self.cols..(row + 1) * self.cols];
            let output_row = &mut out.data[row * output_width..(row + 1) * output_width];
            for (inner, left_value) in left_row.iter().copied().enumerate() {
                let right_row = &other.data[
                    inner * output_width..(inner + 1) * output_width
                ];
                for (output, right_value) in output_row.iter_mut().zip(right_row) {
                    *output += left_value * right_value;
                }
            }
        }
        Ok(out)
    }
    /// RMS-normalize each row independently; learned scale is applied by the model layer.
    pub fn rms_norm(&self, epsilon: f32) -> Result<Self, TensorError> {
        if !epsilon.is_finite() || epsilon <= 0.0 { return Err(TensorError::InvalidEpsilon); }
        let mut out = self.clone();
        for row in 0..self.rows {
            let start=row*self.cols;
            let mean_sq=self.data[start..start+self.cols].iter().map(|v|v*v).sum::<f32>()/self.cols as f32;
            let scale=(mean_sq+epsilon).sqrt().recip();
            for value in &mut out.data[start..start+self.cols] { *value *= scale; }
        }
        Ok(out)
    }
    /// Stable softmax across each row.
    pub fn softmax_rows(&self) -> Result<Self, TensorError> {
        let mut out=self.clone();
        for row in 0..self.rows {
            let start=row*self.cols; let end=start+self.cols;
            let max=self.data[start..end].iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let mut sum=0.0;
            for i in start..end { out.data[i]=(self.data[i]-max).exp(); sum+=out.data[i]; }
            if !sum.is_finite() || sum==0.0 { return Err(TensorError::InvalidShape); }
            for v in &mut out.data[start..end] { *v/=sum; }
        }
        Ok(out)
    }
    /// Causal softmax for square attention scores; future columns are exactly zero.
    pub fn causal_softmax(&self) -> Result<Self, TensorError> {
        if self.rows!=self.cols { return Err(TensorError::NotSquare { rows:self.rows, cols:self.cols }); }
        let mut out=Self::zeros(self.rows,self.cols)?;
        for row in 0..self.rows {
            let start=row*self.cols;
            let max=self.data[start..=start+row].iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let mut sum=0.0;
            for col in 0..=row { let v=(self.data[start+col]-max).exp(); out.data[start+col]=v; sum+=v; }
            for col in 0..=row { out.data[start+col]/=sum; }
        }
        Ok(out)
    }
    fn ensure_same_shape(&self, other:&Self)->Result<(),TensorError>{
        if self.rows==other.rows && self.cols==other.cols { Ok(()) }
        else { Err(TensorError::ShapeMismatch { left:(self.rows,self.cols), right:(other.rows,other.cols) }) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn matmul_hand_calculation(){
        let a=Tensor2D::from_vec(2,3,vec![1.,2.,3.,4.,5.,6.]).unwrap();
        let b=Tensor2D::from_vec(3,2,vec![7.,8.,9.,10.,11.,12.]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().as_slice(), &[58.,64.,139.,154.]);
    }
    #[test] fn matmul_handles_single_row_and_non_square_dimensions() {
        let a = Tensor2D::from_vec(1, 3, vec![2.0, -1.0, 4.0]).unwrap();
        let b = Tensor2D::from_vec(3, 4, vec![
            1.0, 2.0, 3.0, 4.0,
            0.0, 1.0, 0.0, 1.0,
            2.0, 0.0, -1.0, 3.0,
        ]).unwrap();
        let result = a.matmul(&b).unwrap();
        assert_eq!(result.as_slice(), &[10.0, 3.0, 2.0, 19.0]);
    }
    #[test] fn matmul_rejects_bad_shapes(){
        let a=Tensor2D::zeros(2,3).unwrap(); let b=Tensor2D::zeros(2,2).unwrap();
        assert!(matches!(a.matmul(&b),Err(TensorError::ShapeMismatch{..})));
    }
    #[test] fn rms_norm_has_unit_mean_square(){
        let x=Tensor2D::from_vec(1,2,vec![3.,4.]).unwrap().rms_norm(1e-8).unwrap();
        let ms=x.as_slice().iter().map(|v|v*v).sum::<f32>()/2.;
        assert!((ms-1.).abs()<1e-5);
    }
    #[test] fn softmax_is_stable_and_normalized(){
        let x=Tensor2D::from_vec(2,3,vec![1000.,1001.,999.,-2.,-2.,-2.]).unwrap().softmax_rows().unwrap();
        for r in 0..2 { let sum=(0..3).map(|c|x.get(r,c).unwrap()).sum::<f32>(); assert!((sum-1.).abs()<1e-5); }
    }
    #[test] fn causal_softmax_masks_future(){
        let x=Tensor2D::from_vec(3,3,vec![1.,2.,3.,4.,5.,6.,7.,8.,9.]).unwrap().causal_softmax().unwrap();
        assert_eq!(x.get(0,1),Some(0.)); assert_eq!(x.get(0,2),Some(0.)); assert_eq!(x.get(1,2),Some(0.));
        for r in 0..3 { let sum=(0..=r).map(|c|x.get(r,c).unwrap()).sum::<f32>(); assert!((sum-1.).abs()<1e-5); }
    }
    #[test] fn validates_shape_and_epsilon(){
        assert!(matches!(Tensor2D::zeros(0,2),Err(TensorError::InvalidShape)));
        assert!(matches!(Tensor2D::zeros(1,2).unwrap().rms_norm(0.),Err(TensorError::InvalidEpsilon)));
    }
}
