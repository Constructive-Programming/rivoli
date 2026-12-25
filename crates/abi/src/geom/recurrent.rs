//! `kernels/recurrent.hip`'s geometry: the padded reduction block both masked kernels share.

use super::F32;

/// `reduce.hpp::next_pow2` — the smallest power of two `>= width` (1 at 0), the block the
/// masked kernels pad to so `block_sum_lds`'s halving ladder drops nothing. Called by the
/// launcher for the launch AND by the kernel for its ladder, so the two cannot disagree; the
/// launchers bound `width <= 1024` (1002) before calling it.
pub const fn reduce_block(width: u32) -> u32 {
    width.next_power_of_two()
}

/// `gated_delta_recurrent_f32`'s LDS: `qn | kn | alpha | red`, each `head_dim` floats.
pub const fn gated_delta_lds_bytes(head_dim: u32) -> u32 {
    4 * head_dim * F32
}

/// `gdn_recurrent_f32`'s LDS: `qn (dk) | kn (dk) | red (block)` floats.
pub const fn gdn_lds_bytes(dk: u32, block: u32) -> u32 {
    (2 * dk + block) * F32
}

/// `rmsnorm_gate_heads_f32`'s LDS: one reduction float per thread of the padded block.
pub const fn reduce_lds_bytes(block: u32) -> u32 {
    block * F32
}

/// The most value columns one workgroup of `gated_delta_recurrent_rows_f32` holds: two waves.
pub const DELTA_ROWS_COLS: u32 = 64;

/// The widest head `gated_delta_recurrent_rows_f32` takes: two workgroups of [`DELTA_ROWS_COLS`].
///
/// A GFX11 workgroup can address 64 KiB of LDS (LLVM 20.1's `AMDGPU.td`:
/// `FeatureAddressableLocalMemorySize65536` in `FeatureGFX11`). A 128-wide head's state is all of it,
/// so with the scratch beside it a head must be cut; half of one takes 34 KiB.
pub const DELTA_ROWS_MAX_DIM: u32 = 2 * DELTA_ROWS_COLS;

/// `gated_delta_recurrent_rows_f32`'s block: the value columns of a head one workgroup owns.
pub const fn delta_rows_cols(head_dim: u32) -> u32 {
    if head_dim < DELTA_ROWS_COLS {
        head_dim
    } else {
        DELTA_ROWS_COLS
    }
}

/// `gated_delta_recurrent_rows_f32`'s LDS: the one-row kernel's scratch, then
/// `[head_dim][delta_rows_cols]` floats of state.
pub const fn gated_delta_rows_lds_bytes(head_dim: u32) -> u32 {
    gated_delta_lds_bytes(head_dim) + head_dim * delta_rows_cols(head_dim) * F32
}
const _: () = assert!(gated_delta_rows_lds_bytes(DELTA_ROWS_MAX_DIM) <= 64 * 1024);
