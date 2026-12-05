//! `kernels/linalg.hip`'s geometry: the wave-per-row GEMVs and their split-K form.

use super::{F32, ROWS_PER_BLOCK, WAVE};

/// Every GEMV's block (the C's `ROW_BLOCK` macro): `ROWS_PER_BLOCK` waves, one output row
/// each — or, split-K, all of them striding one row. Not `geom::ROW_BLOCK`, the norms' tree
/// width, which happens to be the same 256 and is free to move on its own.
pub const GEMV_BLOCK: u32 = ROWS_PER_BLOCK * WAVE;
/// The e4m3 decode table every fp8 GEMV builds in LDS (HIP: `__shared__ float lut[256]`).
pub const FP8_LUT_ENTRIES: u32 = 256;
/// The fp8 tile-scale grid's width along one axis: one e8m0 scale per `block` values, so
/// `ceil(dim / block)` columns (or rows). `block` is a runtime parameter everywhere — V4's
/// checkpoint is `[128,128]` and V4.1's is `[32,32]` — and this is the ONE spelling of the
/// grid: `gemv_fp8`'s scale-row stride, `gemv_fp8_bf16`'s, the split-K fold's and
/// `mla_absorb_fp8`'s all read it, so a second hard-coded 128 has nowhere to hide.
///
/// Measured against the V4.1 shard headers (`docs/investigations/v41-port.md` §3.4):
/// `wq_a` [1280,5120] → [40,160], `wq_b` [32768,1280] → [1024,40], `wkv` → [16,160],
/// `wo_a` [8192,4096] → [256,128], `wo_b` → [160,256], indexer `wq_b` → [128,40]. Reading
/// any of them at 128 instead gives a quarter of the scales and strides every row wrongly.
pub const fn fp8_tiles(dim: u32, block: u32) -> u32 {
    // Spelled without `div_ceil` so the function stays `const` on every toolchain that
    // compiles the device crate; `dim + block - 1` would overflow near `u32::MAX`.
    dim.div_ceil(block)
}
/// `gemv_fp8`'s dynamic LDS: the LUT only.
pub const GEMV_FP8_LDS_BYTES: u32 = FP8_LUT_ENTRIES * F32;
/// Output rows one split-K block folds for `rows` token rows — the `O` of
/// `gemv_fp8_splitk_rows::<R, O>`, so the launcher's block count and the kernel's fold both
/// read it here. The eight-row verify width folds four, because it is the one route whose
/// activation refill traffic binds (`crates/kernels/src/prelude/dot_fp8.rs`'s note on
/// `fp8_dot_strided_rows`); every narrower width keeps the C's one row per block.
pub const fn splitk_rows_per_block(rows: u32) -> u32 {
    if rows >= 8 { 4 } else { 1 }
}

/// `gemv_fp8_splitk`'s dynamic LDS for `rows` token rows, carved by the kernel in this order:
/// `lut[FP8_LUT_ENTRIES] | part[rows_per_block][rows][ROWS_PER_BLOCK]` (one partial per wave
/// per output row per token row). Saturating, because a refused `nrow` still reaches this
/// arithmetic before its refusal is read.
pub const fn gemv_fp8_splitk_lds_bytes(rows: u32) -> u32 {
    let part = splitk_rows_per_block(rows)
        .saturating_mul(rows)
        .saturating_mul(ROWS_PER_BLOCK);
    (FP8_LUT_ENTRIES + part).saturating_mul(F32)
}
// The LUT is filled one entry per thread, so a block must cover it.
const _: () = assert!(FP8_LUT_ENTRIES <= GEMV_BLOCK);

#[cfg(test)]
mod tests {
    use super::*;

    /// The V4.1 scale grids, pinned against the shapes the shard headers carry (§3.4). Each
    /// row is `(out_dim, in_dim, scale_rows, scale_cols)` at `[32,32]`.
    const V41: [(u32, u32, u32, u32); 6] = [
        (1_280, 5_120, 40, 160),    // wq_a
        (32_768, 1_280, 1_024, 40), // wq_b
        (512, 5_120, 16, 160),      // wkv
        (8_192, 4_096, 256, 128),   // wo_a
        (5_120, 8_192, 160, 256),   // wo_b
        (4_096, 1_280, 128, 40),    // indexer wq_b
    ];

    #[test]
    fn block_32_reproduces_every_v41_scale_grid() {
        for (out_dim, in_dim, rows, cols) in V41 {
            assert_eq!(fp8_tiles(out_dim, 32), rows, "rows of {out_dim}x{in_dim}");
            assert_eq!(fp8_tiles(in_dim, 32), cols, "cols of {out_dim}x{in_dim}");
        }
    }

    /// The defect this gate exists to catch: reading a V4.1 weight at V4's block. Every grid
    /// changes, and none of them coincidentally matches.
    #[test]
    fn reading_a_v41_grid_at_block_128_is_a_different_grid() {
        for (out_dim, in_dim, rows, cols) in V41 {
            let wrong = (fp8_tiles(out_dim, 128), fp8_tiles(in_dim, 128));
            assert_ne!(
                wrong,
                (rows, cols),
                "block 128 hid the {out_dim}x{in_dim} defect"
            );
        }
    }

    /// V4-0731's own grid stays what it was — the shared function is not a V4.1 special case.
    #[test]
    fn block_128_keeps_v4s_grid() {
        assert_eq!(fp8_tiles(4_096, 128), 32);
        assert_eq!(fp8_tiles(16_384, 128), 128);
        // A non-multiple still rounds up: the last tile is partial, as the reference's
        // `ceildiv` allows.
        assert_eq!(fp8_tiles(1_290, 32), 41);
    }
}
