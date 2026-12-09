//! `kernels/moe.hip`'s and `moe_f4.hip`'s kernels: the routed-expert ranges in three weight
//! formats and the fixed-point drains they land in.
//!
//! **One block per FORMAT, not per kernel.** A launcher issues gate/up then down for one
//! expert range, and both passes read the same range, descriptors, `h` and routing weights,
//! so both kernels take the same struct and each reads the fields its pass needs. Splitting it
//! per pass would restate the shared prefix twice and let the two passes of one launch disagree
//! about the range — which no check downstream would notice.

use crate::{ExpertDesc, ExpertDescF4};

/// The absolute expert range `[e_start, e_start + e_count)` of a `[hidden, inter]` expert.
/// `hidden` is the activation width — K3's LATENT 3584 for the situ pair (`expert_in`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeSpan {
    pub hidden: i32,
    pub inter: i32,
    pub e_start: i32,
    pub e_count: i32,
}
const _: () = assert!(size_of::<MoeSpan>() == 16);

/// The buffers every format's range shares: `R` token rows of `x` (row-fastest everywhere —
/// `h[(e·R + t)·inter + j]`, `wexpert[e·R + t]`, `acc[t·hidden + o]`), the descriptor array,
/// the per-expert `h` staging, the routing weights and the fixed-point accumulator.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeRange<D> {
    pub x: *const f32,
    pub descs: *const D,
    pub h: *mut f32,
    pub wexpert: *const f32,
    pub acc: *mut u64,
    pub span: MoeSpan,
}
const _: () = assert!(size_of::<MoeRange<ExpertDesc>>() == 56);

/// The int4 range: exactly a [`MoeRange`] over the shared six-pointer descriptor.
pub type MoeI4 = MoeRange<ExpertDesc>;

/// The VQ-int3 range: a [`MoeRange`] plus the three per-projection fp16 codebooks
/// `[gate, up, down]`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeVq {
    pub range: MoeRange<ExpertDesc>,
    pub cb: [*const u16; 3],
}
const _: () = assert!(size_of::<MoeVq>() == 80);

/// DeepSeek-V4's fp4 range: `wexpert` folds into pass 1's clamped SwiGLU at `limit`; pass 2
/// reads neither.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeF4 {
    pub range: MoeRange<ExpertDescF4>,
    pub limit: f32,
}
const _: () = assert!(size_of::<MoeF4>() == 64);

/// Token rows per descriptor of a gathered fp4 range ([`MoeF4Gather`]).
pub const MOE_GATHER_ROWS: usize = 8;

/// Token rows per descriptor of the matrix-core gathered pair (`moe_*_f4_w16`): the WMMA's M.
pub const MOE_WMMA_ROWS: usize = 16;

/// Outputs per wave of the w16 pair: one 16-wide WMMA block. Wider waves lost, measured
/// 2026-12-09 (rocprofv3, 5120 × 2304 microbench): four blocks used 192 VGPRs with 41 spills
/// and ran slower, and the bound was never the activation re-reads it was meant to share —
/// pinning the activation loads to one address moved pass 1 only 17.3 → 15.4 ms, pinning the
/// weight loads 17.3 → 3.5 ms (the fix is the line-burst load in `moe_wmma.rs`). Both passes'
/// widths (`inter`, `hidden`) are `ACT_QUANT_BLOCK` multiples, so whole multiples of this.
pub const MOE_WMMA_COLS: usize = 16;

/// The w16 pair's dynamic LDS: its byte → two-bf16 fp4 decode table, 256 u32.
pub const MOE_WMMA_LDS_BYTES: u32 = 256 * 4;

/// V4's fp4 range over GATHERED tiles — the routed prefill. Descriptor `e` is one expert over
/// the `G` prompt rows `rows[e·G .. e·G + G]` (`G` is the kernel pair's tile height,
/// [`MOE_GATHER_ROWS`] or [`MOE_WMMA_ROWS`]): pass 1 reads them out of
/// `f4.range.x` (the whole prompt's activation, `hidden` apart) and pass 2 adds each into
/// `f4.range.acc` at that prompt row. `h` and `wexpert` keep the `e·G + t` layout of
/// [`MoeF4`] at `R = G`; a short tile pads with weight `0` and any valid row index.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeF4Gather {
    pub f4: MoeF4,
    pub rows: *const u32,
}
const _: () = assert!(size_of::<MoeF4Gather>() == 72);

/// Kimi-K3's fp4 range: pass 1 runs SiTU-GLU at `(b1, b2)` and reads no `wexpert`; pass 2
/// applies it to the bf16 `w2` output.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeF4Situ {
    pub range: MoeRange<ExpertDescF4>,
    pub b1: f32,
    pub b2: f32,
}
const _: () = assert!(size_of::<MoeF4Situ>() == 64);

/// `moe_acc_drain_to` — `rows` accumulator rows of `n` summed into `out` (`=`), `acc` reset.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AccDrainTo {
    pub out: *mut f32,
    pub acc: *mut u64,
    pub n: i32,
    pub rows: i32,
}
const _: () = assert!(size_of::<AccDrainTo>() == 24);

/// `moe_acc_drain` — the same, folded into the residual: `out += gain · Σ`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AccDrain {
    pub to: AccDrainTo,
    pub gain: f32,
}
const _: () = assert!(size_of::<AccDrain>() == 32);
