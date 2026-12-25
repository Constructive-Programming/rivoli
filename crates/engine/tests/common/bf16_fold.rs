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
