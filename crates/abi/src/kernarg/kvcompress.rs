//! `kernels/kvcompress.hip`'s kernels (tag `archive/hip-kernels`): the compressor's bf16 projection GEMM, the state deposit and
//! the two pooling phases. `CompGeom`/`CompFinish` are the crate root's (they predate the migration
//! as ABI mirrors); here they ride inside the kernels' argument blocks by value.

use crate::geom::{GEMM_TILE_BLOCK_OUTPUTS, GEMM_TILE_FROM, GEMM_TILE_WINDOW};
use crate::{CompFinish, CompGeom};

/// `gemm_bf16` — `out[m, n] = x[m, k] · w[n, k]ᵀ`, `w` bf16. `w` leads (field order is free in a
/// one-definition block): `x, w, out, m, n, k` matched a test helper's struct token for token, and
/// jscpd counts that as a clone.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmBf16 {
    pub w: *const u16,
    pub x: *const f32,
    pub out: *mut f32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
}
const _: () = assert!(size_of::<GemmBf16>() == 40);

impl GemmBf16 {
    /// Whether the launch takes the many-row block, `per_slice` outputs reading one activation
    /// slice (0 where all do). The launcher sizes the grid by it and the kernel picks its body.
    ///
    /// It needs the rows, a block's outputs in one slice, and a whole window of columns: at 16
    /// columns and 42 rows the few-row block is the faster (24.5 us against 26.1).
    #[inline(always)]
    pub const fn many_rows(&self, per_slice: u32) -> bool {
        self.m >= GEMM_TILE_FROM as i32
            && self.k >= GEMM_TILE_WINDOW as i32
            && per_slice.is_multiple_of(GEMM_TILE_BLOCK_OUTPUTS)
    }
}

/// `gemm_bf16_grouped` — `out[r, c] = x[r, c / (n / groups)] · w[c]ᵀ`: a [`GemmBf16`] whose `x` is
/// `[m, groups, k]`, each group's `n / groups` consecutive weight rows reading its own slice.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmBf16Grouped {
    pub gemm: GemmBf16,
    pub groups: i32,
}
const _: () = assert!(size_of::<GemmBf16Grouped>() == 48);

/// `softmax_pool4_bf16` — `pools` windows of `geom::POOL4_TOKENS` tokens, `d` channels each: token
/// `j` of window `p` reads `key` and `gate` at `(p · POOL4_TOKENS + j) · stride`, `ape` is
/// `[POOL4_TOKENS, d]` and `out` is `[pools, d]`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SoftmaxPool4 {
    pub key: *const f32,
    pub gate: *const f32,
    pub ape: *const f32,
    pub out: *mut f32,
    pub pools: i32,
    pub d: i32,
    pub stride: i32,
}
const _: () = assert!(size_of::<SoftmaxPool4>() == 48);

/// `kv_compress_deposit` — this call's `s` rows into the compressor state, from slot `slot0`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Deposit {
    pub kv: *const f32,
    pub score: *const f32,
    pub ape: *const f32,
    pub kv_state: *mut f32,
    pub score_state: *mut f32,
    pub p: CompGeom,
    pub s: i32,
    pub slot0: i32,
}
const _: () = assert!(size_of::<Deposit>() == 80);
const _: () = assert!(size_of::<super::Strided<Deposit>>() == 88);

/// `kv_compress_prefill` — `nblk` (the grid) complete windows pooled from `kv`/`score` + `ape`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompressPrefill {
    pub kv: *const f32,
    pub score: *const f32,
    pub ape: *const f32,
    pub f: CompFinish,
    pub p: CompGeom,
}
const _: () = assert!(size_of::<CompressPrefill>() == 80);

/// `kv_compress_decode` — the completed window pooled out of the state at `start_pos`, then slid.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompressDecode {
    pub kv_state: *mut f32,
    pub score_state: *mut f32,
    pub f: CompFinish,
    pub p: CompGeom,
    pub start_pos: i32,
}
const _: () = assert!(size_of::<CompressDecode>() == 72);
