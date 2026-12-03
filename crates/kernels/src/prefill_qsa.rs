//! QSA's tile-wide partial split-half RoPE: one dispatch for a whole
//! `[rows][heads][head_dim]` tile instead of one per head.
//!
//! The block is `rotary_dim/2` threads — one rotated pair per thread — and the grid is
//! `rows · heads` blocks, so block `id` owns token `id % rows`, head `id / rows`. The pair
//! arithmetic is `prefill_ops::rope_split_half_rows`'s exactly: the same `ocml::pow` in f64,
//! the same `cos`/`sin` narrowed to f32, and the same two `fma`s, at position `pos0 + token`
//! rather than `pos0 + row`. `crates/engine/tests/kernel_qwen_prefill_qsa.rs` scores that
//! claim bitwise against the per-head rows path this replaces.
//!
//! The read-before-write barrier is carried over from the rows kernel. With exactly
//! `rotary_dim/2` threads each thread owns its own pair and no other thread touches it, so
//! the barrier orders nothing; it is kept because the two kernels are read side by side and
//! a launcher that ever widened the block would need it.

use crate::gpu::{bid, fma, ocml, tid};
use crate::prelude::reduce::sync_threads;
use rivoli_abi::prefill_qsa::RopeSplitHalfTile;

/// `rope_split_half_tile` — one block per `(token, head)`, `rotary_dim/2` threads, the
/// split-half pair read before the barrier and written after it.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rope_split_half_tile(a: RopeSplitHalfTile) {
    let id = bid() as usize;
    let rows = a.rows as usize;
    let (t, h) = (id % rows, id / rows);
    let j = tid() as usize;
    let half = a.rotary_dim as usize / 2;
    let v = a.base.wrapping_add(
        t.wrapping_mul(a.row_len as usize) + h.wrapping_mul(a.head_dim as usize),
    );
    let (x, y) = (*v.add(j), *v.add(half + j));
    sync_threads();
    let inv = ocml::pow(a.theta, -2.0 * j as f64 / a.rotary_dim as f64);
    let ang = f64::from(a.pos0 + t as i32) * inv;
    let (cs, sn) = (ocml::cos(ang) as f32, ocml::sin(ang) as f32);
    *v.add(j) = fma(x, cs, -(y * sn));
    *v.add(half + j) = fma(y, cs, x * sn);
}
