//! The linear-attention sublayer: its projections, the shared delta attention chain
//! ([`crate::kda`]) over a carried state, and the output projection.

use super::geometry::Dims;

#[cfg(feature = "rocm")]
mod device;
#[cfg(feature = "rocm")]
pub use device::{LinearRows, LinearScratch, LinearState, forward};

/// Bytes of the sublayer's scratch: per row, the stacked q, k, v and write-gate projection, the
/// two gates, one low-rank middle (the pairs run one after the other) and the chain's five tiles.
pub const fn scratch_bytes(d: &Dims) -> usize {
    let (ch, heads) = (d.linear.channels(), d.linear.heads);
    let projected = (3 * ch + heads) + 2 * ch + d.linear.head_dim;
    d.rows * (projected + 5 * ch) * size_of::<f32>()
}

/// Bytes of one layer's carry; `rollback` adds the saved copy.
pub const fn state_bytes(d: &Dims, rollback: bool) -> usize {
    (1 + rollback as usize) * (d.linear.state_bytes() + d.linear.window_bytes())
}
