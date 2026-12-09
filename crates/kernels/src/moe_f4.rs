//! The OCP MXFP4 routed-expert pairs — the twins of `kernels/moe_f4.hip` at tag
//! `archive/hip-kernels`: DeepSeek-V4's (`moe_gateup_f4`/`moe_down_f4`, clamped SwiGLU, the
//! routing weight folded into pass 1) and Kimi-K3's (`moe_gateup_f4_situ`/
//! `moe_down_f4_weighted`, SiTU-GLU, the weight applied to the bf16 `w2` output). That file
//! carries the five V4 differences from the GLM pair and the four K3 substitutions; this one
//! carries what the port decided, on `moe.rs`'s skeleton.
//!
//! - **Fused sites**: none outside the prelude (`dot_nib`'s, and SiTU's ocml `tanh`).
//! - **`gu8p` is not expressible, and not needed.** The C typed the descriptor spans
//!   `address_space(1)` so their loads lower to `global_load`. Rust cannot name an address
//!   space, but copying the descriptor by value (`moe.rs`'s passes) lets rustc prove the
//!   spans' loads unclobbered and infer the same `global_load`s — census in rust-kernels.md §5
//!   (L2).

use crate::moe::{down_to, gate_up_at, nib_row, routed, shared_rows};
// `U` as in `moe.rs`. K3's kernels instantiate R = 1 only; V4's pair and Inkling's f32 pair
// (`moe_mxfp8.rs`) instantiate R = 1..=4 (V4's pair also 5, the DSpark draft block) for the k-row
// speculative verify. V4's reach their
// `R > 1` rows through `launch_moe_expert_range_f4_batch` alone: its C twin
// `launch_moe_expert_range_f4` stays R = 1, held there by the tag's 1003 and the bit-identity
// gate's row for it.
use crate::prelude::dot_nib::dot_nib_wave_rows;
use crate::prelude::dot_nib::{F4, F4_GROUP, NIBBLE_BATCHED_UNROLL as U, dot_nib_wave_r};
use crate::prelude::formats::rbf16;
use crate::prelude::rowview::{IndexedRows, Rows};
use crate::prelude::{situ_glu, swiglu_clamped};
use rivoli_abi::ExpertDescF4;
use rivoli_abi::kernarg::{MoeF4, MoeF4Gather, MoeF4Situ, MoeRange};

// The launcher refuses by the ABI crate's group, the dot strides by the prelude's.
const _: () = assert!(F4_GROUP == rivoli_abi::geom::F4_GROUP as usize);

/// Every fp4 pass-1 kernel's row mapping and dots (`moe_f4.hip::f4_gate_up_dots`) at `R` token
/// rows; `store(e·R + t, g, u)` is the value lane 0 writes — the kernels' activations.
#[inline(always)]
pub(crate) unsafe fn gateup_f4<const R: usize>(
    r: &MoeRange<ExpertDescF4>,
    store: impl Fn(usize, f32, f32) -> f32,
) {
    let x = shared_rows(r);
    gateup_f4_at::<_, R>(r, |_| x, store);
}

/// [`gateup_f4`] with expert `e` reading the rows `x_of(e)` names.
#[inline(always)]
unsafe fn gateup_f4_at<X: Rows, const R: usize>(
    r: &MoeRange<ExpertDescF4>,
    x_of: impl FnOnce(usize) -> X,
    store: impl Fn(usize, f32, f32) -> f32,
) {
    let hidden = r.span.hidden;
    let dots = |d: &ExpertDescF4, j, x: X, lane| {
        let g = nib_row::<F4>(d.gate_packed, d.gate_scale, (j, hidden));
        let u = nib_row::<F4>(d.up_packed, d.up_scale, (j, hidden));
        // One read of `x` for both rows (`dot_nib_wave_rows`' argument) from R = 3 up, where
        // the activation re-read is the bound: rocprofv3 on gfx1151, code prompt, 2026-12-08,
        // gate/up R = 4 at 99 -> 126 GB/s, R = 3 132 -> 138, R = 2 neutral (153 -> 149), and
        // R = 1 162 -> 149 (151 VGPRs against 130). Both forms are bit-identical. gfx10 keeps
        // its tuned single-row prefetch pair (`dot_nib_wave_r`'s gfx1010 note).
        if R >= 3 {
            let [g, u] = dot_nib_wave_rows::<R, 2, U, F4>(x, [g, u], lane);
            (g, u)
        } else {
            (
                dot_nib_wave_r::<R, U, F4>(x, g, lane),
                dot_nib_wave_r::<R, U, F4>(x, u, lane),
            )
        }
    };
    gate_up_at(r, x_of, dots, store);
}

/// Every fp4 pass-2 kernel at `R` token rows: the fp4 down dot, `contribution(e·R + t, dv)`
/// deciding what is added.
#[inline(always)]
pub(crate) unsafe fn down_f4<const R: usize>(
    r: &MoeRange<ExpertDescF4>,
    contribution: impl Fn(usize, f32) -> Option<f32>,
) {
    down_f4_to::<R>(r, |_, t| t, contribution);
}

/// [`down_f4`] landing expert `e`'s row `t` in accumulator row `acc_row(e, t)`.
#[inline(always)]
unsafe fn down_f4_to<const R: usize>(
    r: &MoeRange<ExpertDescF4>,
    acc_row: impl Fn(usize, usize) -> usize,
    contribution: impl Fn(usize, f32) -> Option<f32>,
) {
    let inter = r.span.inter;
    let dot = |d: &ExpertDescF4, o, h, lane| {
        dot_nib_wave_r::<R, U, F4>(
            h,
            nib_row::<F4>(d.down_packed, d.down_scale, (o, inter)),
            lane,
        )
    };
    down_to(r, acc_row, dot, contribution);
}

/// V4's pass-1 activation: `bf16(swiglu_clamped(g, u) · w)` per row, and exactly `0` where
/// `w == 0` — enforced, because the gate has no lower clamp and `NaN · 0` is not `0`.
#[inline(always)]
fn v4_act(a: &MoeF4) -> impl Fn(usize, f32, f32) -> f32 + '_ {
    move |k, g, u| {
        let sw = swiglu_clamped(g, u, a.limit);
        // SAFETY: `k = e·R + t` indexes the launcher's `wexpert` (`n_desc · R` f32).
        let w = unsafe { *a.range.wexpert.add(k) };
        if w == 0.0 { 0.0 } else { rbf16(sw * w) }
    }
}

/// V4's pass 1 at `R` token rows.
#[inline(always)]
unsafe fn moe_gateup_f4_impl<const R: usize>(a: MoeF4) {
    gateup_f4::<R>(&a.range, v4_act(&a));
}

/// V4's pass 2 at `R` token rows: `fixed(bf16(dv))` for every row — the routing weight is
/// already in `h`.
#[inline(always)]
unsafe fn moe_down_f4_impl<const R: usize>(a: MoeF4) {
    down_f4::<R>(&a.range, |_, dv| Some(rbf16(dv)));
}

/// V4's pass 1 at one token row: the shipping decode path and the C twin
/// (`launch_moe_expert_range_f4`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4(a: MoeF4) {
    moe_gateup_f4_impl::<1>(a);
}

/// V4's pass 1 at `R` token rows, `R = 2..=4` (the k-row speculative verify). Reached only
/// through `launch_moe_expert_range_f4_batch`; the C twin has no row above `R = 1`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_r2(a: MoeF4) {
    moe_gateup_f4_impl::<2>(a);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_r3(a: MoeF4) {
    moe_gateup_f4_impl::<3>(a);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_r4(a: MoeF4) {
    moe_gateup_f4_impl::<4>(a);
}

/// `R = 5`: the DSpark drafter's whole `block = 5` in one dispatch (was `r = 4` + a tail
/// `r = 1`, re-reading every tail expert's weights). V4.1-only, like `r2..=r4`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_r5(a: MoeF4) {
    moe_gateup_f4_impl::<5>(a);
}

/// K3's pass 1: `bf16(situ_glu(g, u))`, every expert in the range, no routing weight.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_situ(a: MoeF4Situ) {
    gateup_f4::<1>(&a.range, |_, g, u| rbf16(situ_glu(g, u, a.b1, a.b2)));
}

/// V4's pass 2 at one token row: the shipping decode path and the C twin.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4(a: MoeF4) {
    moe_down_f4_impl::<1>(a);
}

/// V4's pass 2 at `R` token rows, `R = 2..=4` (the k-row speculative verify).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_r2(a: MoeF4) {
    moe_down_f4_impl::<2>(a);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_r3(a: MoeF4) {
    moe_down_f4_impl::<3>(a);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_r4(a: MoeF4) {
    moe_down_f4_impl::<4>(a);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_r5(a: MoeF4) {
    moe_down_f4_impl::<5>(a);
}

/// K3's pass 2: `fixed(bf16(dv) · w)`, skipped where `w == 0` (`moe_f4.hip` argues why the
/// skip is still needed although SiTU-GLU is bounded).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_weighted(a: MoeF4Situ) {
    // `routed` multiplies `w · y` where the C wrote `y · w`: IEEE multiplication commutes, so
    // only a NaN's payload could differ, and `moe_fixed` clamps every NaN to the same bound.
    let routed = routed(a.range.wexpert);
    down_f4::<1>(&a.range, |k, dv| routed(k, rbf16(dv)));
}

/// The routed prefill's tile height: each descriptor of a gathered range is one expert over
/// [`G`] prompt rows picked by `MoeF4Gather::rows` (a short tile pads with routing weight 0).
const G: usize = rivoli_abi::kernarg::MOE_GATHER_ROWS;

/// Descriptor `e`'s [`G`] prompt-row indices.
///
/// # Safety
/// `rows` holds `n_desc · G` entries and `e < n_desc`.
#[inline(always)]
unsafe fn tile_rows(rows: *const u32, e: usize) -> [usize; G] {
    // SAFETY: the caller's obligation.
    core::array::from_fn(|t| unsafe { *rows.add(e * G + t) } as usize)
}

/// V4's pass 1 over gathered tiles: the same activation as `moe_gateup_f4_r*`, each expert
/// reading its own [`G`] prompt rows of `x` (the whole prompt's `xq`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_g8(a: MoeF4Gather) {
    let (x, stride) = (a.f4.range.x, a.f4.range.span.hidden as usize);
    let x_of = |e| IndexedRows {
        x,
        stride,
        rows: tile_rows(a.rows, e),
    };
    gateup_f4_at::<_, G>(&a.f4.range, x_of, v4_act(&a.f4));
}

/// V4's pass 2 over gathered tiles: `fixed(bf16(dv))` added to the prompt row the tile row
/// came from (`acc` is `[prompt rows, hidden]`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_g8(a: MoeF4Gather) {
    let row = |e: usize, t: usize| tile_rows(a.rows, e)[t];
    down_f4_to::<G>(&a.f4.range, row, |_, dv| Some(rbf16(dv)));
}
