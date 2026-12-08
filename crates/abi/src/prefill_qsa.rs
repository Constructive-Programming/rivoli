//! The tile-wide QSA prefill helper: ONE partial split-half RoPE launch over a whole
//! `[rows][heads][head_dim]` tile.
//!
//! `prefill_ops::RopeSplitHalfRows` batches TOKENS inside ONE head, so a QSA tile needs one
//! launch per head — 22 dispatches for an 8-row tile at the measured q16 + k2 + indexer-q4
//! widths, for a work that is one arithmetic pass. This struct instead flattens
//! `rows · heads` blocks into the grid: linear id `id` is token `id % rows` and head
//! `id / rows`, so every head of every token rides in ONE dispatch.
//!
//! The contract is bitwise, not approximate: for one `(token, head)` the rotation is
//! `rope_split_half_rows`'s body with `row = token` — the same `pow(theta, -2j/rotary_dim)`
//! in f64, the same `cos`/`sin` narrowed to f32, the same two fused multiply-adds — at
//! position `pos0 + token`. Only `[0, rotary_dim)` of each head is written, so a partial
//! rotary leaves the tail `[rotary_dim, head_dim)` untouched, and a `row_len` wider than
//! `heads · head_dim` leaves the stride gap untouched as well.
//!
//! Field order is pointers first, then the one f64, then the per-head shape and the tile's
//! extents; the size assert compiles on BOTH targets, so an ABI that laid the struct out
//! differently fails the build rather than reaching a kernel with shifted offsets.

/// `rope_split_half_tile` — `rows · heads` blocks, each rotating one `head_dim`-wide head of
/// one token over its first `rotary_dim` elements at position `pos0 + token`.
///
/// `base` is `rows · row_len` f32. Token `t`, head `h` starts at
/// `t · row_len + h · head_dim`, and the pair is `(j, j + rotary_dim/2)` within that head.
/// The launcher refuses `row_len < heads · head_dim` (the stride must reach every head),
/// `rotary_dim > head_dim` (a head has no elements past its own width), an odd
/// `rotary_dim`, `rotary_dim/2` past HIP's 1024-thread block ceiling, a negative `pos0`, and
/// a `pos0 + rows` or flat product outside `i32`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RopeSplitHalfTile {
    pub base: *mut f32,
    pub theta: f64,
    /// The per-head shape: `heads` blocks per token, each `head_dim` wide.
    pub heads: i32,
    pub head_dim: i32,
    /// The tile's shape: `rows` tokens at a `row_len` stride.
    pub rows: i32,
    pub row_len: i32,
    /// The rotation: `rotary_dim` elements of each head at position `pos0 + token`.
    pub pos0: i32,
    pub rotary_dim: i32,
}
const _: () = assert!(size_of::<RopeSplitHalfTile>() == 40);
