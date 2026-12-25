//! The linear-attention sublayer: its projections, the shared delta attention chain
//! ([`crate::kda`]) over a carried state, and the output projection.

use super::geometry::{Dims, MAX_DRAFTS};

#[cfg(feature = "rocm")]
mod device;
#[cfg(feature = "rocm")]
pub use device::{LinearRows, LinearScratch, LinearState, forward, rollback};

/// Bytes of the sublayer's scratch: per row, the stacked q, k, v and write-gate projection, the
/// two gates, one low-rank middle (the pairs run one after the other) and the chain's five tiles.
pub const fn scratch_bytes(d: &Dims) -> usize {
    let (ch, heads) = (d.linear.channels(), d.linear.heads);
    let projected = (3 * ch + heads) + 2 * ch + d.linear.head_dim;
    d.rows * (projected + 5 * ch) * size_of::<f32>()
}

/// The rows a rollback may run again: of a verified step, not the first, which the saved carry
/// already holds, and not the last, since a step that keeps it is not cut.
const REPLAY_ROWS: usize = MAX_DRAFTS - 1;

/// Bytes of the inputs of those rows, `[REPLAY_ROWS][hidden]` f32.
const fn replay_bytes(d: &Dims) -> usize {
    REPLAY_ROWS * d.hidden * size_of::<f32>()
}

/// Bytes of one layer's carry; `rollback` adds the saved copy and the inputs to replay.
pub const fn state_bytes(d: &Dims, rollback: bool) -> usize {
    let carry = d.linear.state_bytes() + d.linear.window_bytes();
    if rollback {
        2 * carry + replay_bytes(d)
    } else {
        carry
    }
}
