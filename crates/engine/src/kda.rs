//! Kimi delta attention, shared by the arms that run it: three short convolutions with SiLU, the
//! forget gate and gated delta recurrence, and the head norm under a sigmoid output gate.
//!
//! The arm projects and the chain takes the projections, so how an arm builds its output gate (one
//! full matrix, or a low-rank pair) is not the chain's business. A row of the chain is the same
//! launches whichever arm runs it; several rows take the `_rows_` launchers, which are those
//! launches bit for bit.

#[cfg(feature = "rocm")]
mod device;
#[cfg(feature = "rocm")]
pub use device::{KdaProjected, KdaScratch, KdaStep, KdaWeights, advance, gated_norm};

/// The shape and constants of one arm's delta attention layers.
#[derive(Clone, Copy, Debug)]
pub struct KdaGeom {
    pub heads: usize,
    pub head_dim: usize,
    /// Taps of each short convolution, the current token's included.
    pub taps: usize,
    /// The forget gate's log-decay floor, in `-5 <= x < 0`.
    pub lower_bound: f32,
    /// The gated head norm's epsilon, added to the mean square.
    pub eps: f32,
}

impl KdaGeom {
    /// Width of each of q, k and v.
    pub const fn channels(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Bytes of a layer's recurrent state, f32 `[heads][head_dim][head_dim]`.
    pub const fn state_bytes(&self) -> usize {
        self.channels() * self.head_dim * size_of::<f32>()
    }

    /// Bytes of a layer's convolution windows, f32 `[q | k | v][channels][taps]`.
    pub const fn window_bytes(&self) -> usize {
        3 * self.channels() * self.taps * size_of::<f32>()
    }
}
