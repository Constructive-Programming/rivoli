//! The host side of a bf16 GEMM output: the lane fold and the wrong ones a suite scores beside it.

use rivoli_core::num::bf16_to_f32;

/// A bf16 GEMM output's fold on the host: which of the wave's 32 lanes takes column `i`, and how a
/// lane folds one column in. The lanes then meet in `wave_sum`'s ladder.
#[derive(Clone, Copy)]
pub struct WaveFold {
    pub lane: fn(usize) -> usize,
    /// `(acc, x, w)` to the next `acc`.
    pub step: fn(f32, f32, f32) -> f32,
}

/// `gemm_bf16`'s fold (`crates/kernels/src/prefill_gemm.rs`): lane `i % 32`, each ascending, fused.
pub const BF16_WAVE: WaveFold = WaveFold {
    lane: |i| i % 32,
    step: |acc, x, w| x.mul_add(w, acc),
};

impl WaveFold {
    /// `x · w`, the weights already widened.
    pub fn dot(self, x: &[f32], w: &[f32]) -> f32 {
        let mut lanes = [0.0f32; 32];
        for (i, (&x, &w)) in x.iter().zip(w).enumerate() {
            let acc = &mut lanes[(self.lane)(i)];
            *acc = (self.step)(*acc, x, w);
        }
        rivoli_oracles::v4oracle::forward::wave_ladder(lanes)
    }
}

/// Values a poisoned operand cycles through.
pub const BF16_BAD: [f32; 6] = [
    f32::INFINITY,
    f32::NAN,
    -0.0,
    1e-39,
    f32::MAX,
    f32::NEG_INFINITY,
];

/// Activation rows and bf16 weight rows of `k` columns.
pub struct GemmOperands {
    pub k: usize,
    pub x: Vec<f32>,
    pub w: Vec<u16>,
}

impl GemmOperands {
    pub fn widened(&self) -> Vec<f32> {
        self.w.iter().map(|&b| bf16_to_f32(b)).collect()
    }
}

/// [`GemmOperands`] uploaded, the weights some bf16 off their allocation.
#[cfg(feature = "rocm")]
pub struct GemmOnDevice {
    k: usize,
    skip: usize,
    x: super::DeviceBuf,
    w: super::DeviceBuf,
}

#[cfg(feature = "rocm")]
impl GemmOnDevice {
    pub fn new(a: &GemmOperands, skip: usize) -> Self {
        let w = [&vec![0x7fc0; skip][..], &a.w].concat();
        Self {
            k: a.k,
            skip,
            x: super::dev(&super::f32b(&a.x)),
            w: super::dev(&super::u16b(&w)),
        }
    }

    /// One `gemm_bf16` launch: these activation rows against the first `n` weight rows.
    pub fn answer(&self, rows: std::ops::Range<usize>, n: usize) -> super::Answer {
        let (k, skip, m) = (self.k, self.skip, rows.len());
        let case = format!("gemm_bf16 rows {rows:?} n {n} k {k} skip {skip}");
        // SAFETY: the caller's rows and outputs are in the operands uploaded above.
        super::Answer::landed(case, &vec![super::STALE; m * n], |out| unsafe {
            rivoli_backend::hip::launch_gemm_bf16(
                self.x.ptr().cast::<f32>().add(rows.start * k),
                self.w.ptr().cast::<u16>().add(skip),
                out,
                m,
                n,
                k,
                rivoli_backend::NULL_STREAM,
            )
        })
    }
}
