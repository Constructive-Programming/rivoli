//! `rope_split_half_tile`'s launcher: the safe `launch_rope_split_half_tile` wrapper the QSA
//! tile path calls, around the unsafe `rivoli_rope_split_half_tile` host half.
//!
//! The guards are `launch_rope_split_half_rows`'s with the tile's extra extents: every extent
//! positive (1001), `rotary_dim` even with `rotary_dim/2 <= 1024` (HIP's block ceiling),
//! `rotary_dim <= head_dim` (a head has only `head_dim` elements to rotate), `row_len >=
//! heads · head_dim` (the token stride must reach every head), `pos0 >= 0`, `pos0 + rows`
//! inside `i32`, and the flat `rows · row_len` and grid `rows · heads` products inside `i32`.
//!
//! The geometry tie is `rotary_dim/2` threads — the same block the rows launcher uses — and
//! one block per `(token, head)`.

use crate::hip::{ensure_hip_status, launchers};
use anyhow::Result;
use rivoli_abi::prefill_qsa::RopeSplitHalfTile;
use std::ffi::c_void;

mod host {
    //! The unsafe host half. It lives here rather than in `launch/` for the same reason
    //! `hip_prefill_ops`' does: the `launchers!` row below needs the symbol in scope, and the
    //! module keeps the file's public surface to the safe wrapper.

    use crate::module::{Geometry, Kernel, LdsBytes};
    use rivoli_abi::prefill_qsa::RopeSplitHalfTile;
    use std::ffi::c_void;

    static ROPE_SPLIT_HALF_TILE: Kernel<RopeSplitHalfTile> = Kernel::new(c"rope_split_half_tile");

    /// The tile's launch geometry: one block per `(token, head)`, `rotary_dim/2` threads and
    /// no dynamic LDS.
    fn tile_geom(blocks: u32, threads: u32) -> Geometry {
        Geometry {
            blocks,
            threads,
            lds: LdsBytes(0),
        }
    }

    /// The rows launcher's refusals plus the tile's two extents, in the rows launcher's order:
    /// every extent positive and `pos0` non-negative, then an even `rotary_dim` whose half is a
    /// legal HIP block and whose width fits the head, then [`tile_arithmetic_ready`]'s products.
    fn tile_ready(a: &RopeSplitHalfTile) -> bool {
        let extents = [a.rows, a.row_len, a.heads, a.head_dim, a.rotary_dim];
        if extents.iter().any(|&v| v <= 0) {
            return false;
        }
        if a.pos0 < 0 {
            return false;
        }
        if a.rotary_dim % 2 != 0 {
            return false;
        }
        if a.rotary_dim / 2 > 1024 {
            return false;
        }
        if a.rotary_dim > a.head_dim {
            return false;
        }
        tile_arithmetic_ready(a)
    }

    /// The tile's arithmetic, asked in `i64` so no product wraps before it is compared: the
    /// token stride reaches every head, the flat `rows · row_len` product and the grid
    /// `rows · heads` index in `i32`, and so does the position window's end.
    fn tile_arithmetic_ready(a: &RopeSplitHalfTile) -> bool {
        let (rows, heads) = (i64::from(a.rows), i64::from(a.heads));
        let (row_len, head_dim) = (i64::from(a.row_len), i64::from(a.head_dim));
        let i32_max = i64::from(i32::MAX);
        if row_len < heads * head_dim {
            return false;
        }
        if row_len * rows > i32_max {
            return false;
        }
        if rows * heads > i32_max {
            return false;
        }
        i64::from(a.pos0) + rows <= i32_max
    }

    /// # Safety
    /// `a`'s pointer satisfies [`RopeSplitHalfTile`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_rope_split_half_tile(
        a: RopeSplitHalfTile,
        stream: *mut c_void,
    ) -> i32 {
        let checked = if tile_ready(&a) {
            Ok(tile_geom(
                (a.rows * a.heads) as u32,
                (a.rotary_dim / 2) as u32,
            ))
        } else {
            Err(1001)
        };
        checked.map_or_else(
            |code| code,
            |geom| unsafe { ROPE_SPLIT_HALF_TILE.launch(geom, stream, &a) },
        )
    }
}

use host::*;

launchers! {
    /// The whole tile's partial split-half RoPE in a single dispatch: one block per
    /// `(token, head)` with `rotary_dim/2` threads.
    ///
    /// The flat block id is `token + head · rows`, so a caller hands over the tile's stride
    /// and its head width instead of launching once per head. Only `[0, rotary_dim)` of each
    /// head is written. Refusals (1001): a non-positive extent, an odd `rotary_dim`, a half
    /// past 1024 threads, `rotary_dim > head_dim`, `row_len < heads · head_dim`, a negative
    /// `pos0`, or a sum/product past `i32`.
    ///
    /// # Safety
    /// `base` spans `rows · row_len` f32 and stays live until the next
    /// [`crate::hip::device_sync`]; `stream` is null or a live stream ordering every
    /// producer.
    launch_rope_split_half_tile => rivoli_rope_split_half_tile(
        RopeSplitHalfTile { base, theta, heads: heads as i32, head_dim: head_dim as i32,
            rows: rows as i32, row_len: row_len as i32, pos0: pos0 as i32,
            rotary_dim: rotary_dim as i32 }, stream),
    "rope_split_half_tile" (
        base: *mut f32,
        theta: f64,
        heads: usize,
        head_dim: usize,
        rows: usize,
        row_len: usize,
        pos0: usize,
        rotary_dim: usize,
        stream: *mut c_void,
    );
}
