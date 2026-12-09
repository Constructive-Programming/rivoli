//! V4's routed prefill pair on the matrix cores: `moe_gateup_f4_w16`/`moe_down_f4_w16`, the
//! gathered fp4 range of `moe_f4.rs` at [`T`] = 16 rows per tile, each wave `16 rows ×`
//! [`MOE_WMMA_COLS`] outputs through `v_wmma_f32_16x16x16_bf16`, one A load shared by every
//! 16-wide block.
//!
//! **Why bf16, and why the inputs are exact.** gfx1151 (RDNA 3.5) has no fp8/fp4 WMMA; bf16 and
//! fp16 run at the same rate. Every operand here is exactly a bf16: the activations are
//! `act_quant`'s fp8 values times a power-of-two scale (`fast_round_scale`), so `x` and the
//! requantized `h` keep 3 mantissa bits and an f32 exponent; an fp4 weight is an e2m1 (2 bits
//! of mantissa). The block scale (e8m0, a power of two per 32 columns) is applied after each
//! 32-wide group's two WMMAs, in f32. fp16 would lose the far exponents. So the products are
//! exact and only the summation differs from the dot kernels — which is why this pair is scored
//! against an oracle at a measured tolerance, not bit for bit
//! (`crates/engine/tests/kernel_moe_f4_w16.rs`).
//!
//! **The accumulator is not IEEE.** Measured on gfx1151, 2026-12-09
//! (`/var/cache/rivoli/scratch/wmma-probe`): it truncates — an exact small-integer sum comes
//! back low under cancellation (`-6 → c0c0000b`, 11 ulp), at worst `2^-22.06 · Σ|terms|` per
//! WMMA over 5.1M outputs. That bound, not bit identity, is what the gate holds this pair to.
//! A padded row (`h` exactly 0, weight 0) adds nothing: its sums came back 0 in every draw,
//! and anything below `2^-44` would round to 0 in `moe_fixed` — the gate's pad-guard plant
//! (2026-12-09) passes with no skip, so pass 2 has none, as `moe_down_f4_g8` has none.
//!
//! **Layouts** (measured with the same probe, 256/256 exact on non-negative inputs): lane `l`'s
//! A operand is row `l % 16`'s 16 `k` values, its B operand column `l % 16`'s; lanes 16..31
//! repeat lanes 0..15 (zeroing them breaks the result). D's element `v` of lane `l` is row
//! `2v + l / 16`, column `l % 16`.
//!
//! Not built for gfx1010 (no WMMA); the secondary object never runs a prefill.

use crate::gpu::{bid, tid};
use crate::moe::acc_add;
use crate::prelude::dot_nib::e8m0f;
use crate::prelude::formats::{e2m1f, rbf16};
use crate::prelude::moe_fixed;
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE, sync_threads};
use crate::prelude::swiglu_clamped;
use core::simd::Simd;
use rivoli_abi::ExpertDescF4;
use rivoli_abi::kernarg::{MOE_WMMA_COLS, MoeF4Gather};

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.wmma.f32.16x16x16.bf16"]
    fn wmma_bf16(a: Simd<i16, 16>, b: Simd<i16, 16>, c: Simd<f32, 8>) -> Simd<f32, 8>;
}

/// Rows per tile: the WMMA's M.
const T: usize = 16;
/// 16-wide output blocks per wave, sharing each A load: [`MOE_WMMA_COLS`] / 16.
const NB: usize = MOE_WMMA_COLS / 16;
/// The fp4 scale group, two WMMA k-steps.
const GROUP: usize = 32;

/// The block's byte → two-bf16 table: entry `b` holds `bf16(e2m1(b & 15))` in its low half and
/// `bf16(e2m1(b >> 4))` in its high half — a packed byte's two weights in `k` order, unscaled.
///
/// # Safety
/// The launch grants 1 KiB of dynamic LDS and 256 threads; every thread of the block calls it.
#[inline(always)]
unsafe fn nib_lut() -> *const u32 {
    let lut = crate::gpu::lds::<u32>();
    let b = tid();
    if b < 256 {
        let bf = |n: u32| e2m1f(n).to_bits() >> 16;
        *lut.add(b as usize) = bf(b & 15) | (bf(b >> 4) << 16);
    }
    sync_threads();
    lut
}

/// 16 consecutive fp4 weights (8 packed bytes) as the B operand, unscaled.
#[inline(always)]
unsafe fn weights(lut: *const u32, p: &[u8]) -> Simd<i16, 16> {
    let words: [u32; 8] = core::array::from_fn(|i| *lut.add(p[i] as usize));
    core::mem::transmute(words)
}

/// 16 consecutive activations as the A operand. Truncation is exact on bf16-valued input (the
/// module header's argument); pairs pack low element first, the `k` order.
#[inline(always)]
unsafe fn acts(x: *const f32) -> Simd<i16, 16> {
    let v: [u32; 16] = *x.cast();
    let words: [u32; 8] = core::array::from_fn(|i| (v[2 * i] >> 16) | (v[2 * i + 1] & 0xFFFF_0000));
    core::mem::transmute(words)
}

/// One projection's packed row and scale row for output column `j` of a `[n, k]` fp4 matrix.
#[derive(Clone, Copy)]
struct F4Col {
    w: *const u8,
    s: *const u8,
}

impl F4Col {
    #[inline(always)]
    unsafe fn at(w: *const u8, s: *const u8, j: usize, k: usize) -> Self {
        Self {
            w: w.add(j * k / 2),
            s: s.add(j * k / GROUP),
        }
    }
}

/// `D[16 × 16] = A · Bᵀ` over `k` for `N` projections sharing one A: lane `l` streams A row
/// `l % 16` from `a` and projection `p`'s column `l % 16` from `b[p]`; each group's two WMMAs
/// start from zero and land in the running sum times the scale of THIS lane's D column
/// (the column `l % 16` of the D layout, which is the lane's own B column).
#[inline(always)]
unsafe fn tile_dot<const N: usize>(src: Src, b: [F4Col; N], k: usize) -> [Simd<f32, 8>; N] {
    let mut acc = [Simd::<f32, 8>::splat(0.0); N];
    let groups = k / GROUP;
    let full = groups - groups % LINE;
    let mut g = 0;
    while g < full {
        chunk::<N, LINE>(src, &b, g, &mut acc);
        g += LINE;
    }
    while g < groups {
        chunk::<N, 1>(src, &b, g, &mut acc);
        g += 1;
    }
    acc
}

/// Groups per weight load: 8 × 16 B is one 128-byte cache line of a lane's row.
const LINE: usize = 8; // `unroll!` below names exactly 0..8

/// `G` groups from group `g0`, every weight and scale byte loaded before the first WMMA. Each
/// lane walks its own row, so a per-group 8-byte load touched 16 lines per instruction and
/// came back to each line 8 times across the compute between; with that, the lines were
/// evicted in between and refetched (plant 2026-12-09, 5120 × 2304: weight loads pinned to one
/// address took gate/up 17.3 → 3.5 ms, activation loads pinned 17.3 → 15.4 ms). One burst per
/// line fetches it once.
#[inline(always)]
unsafe fn chunk<const N: usize, const G: usize>(
    src: Src,
    b: &[F4Col; N],
    g0: usize,
    acc: &mut [Simd<f32, 8>; N],
) {
    let w: [[[u8; 16]; G]; N] =
        core::array::from_fn(|p| *b[p].w.add(g0 * GROUP / 2).cast::<[[u8; 16]; G]>());
    let s: [[u8; G]; N] = core::array::from_fn(|p| *b[p].s.add(g0).cast::<[u8; G]>());
    // Unrolled by hand: a rolled `g` loop indexes `w` dynamically, which puts it in scratch
    // (53 scratch ops measured in the first build of this chunk, 4 WMMAs in the body).
    macro_rules! unroll {
        ($($g:literal)*) => {$(
            if $g < G {
                group(src, core::array::from_fn(|p| (w[p][$g], s[p][$g])), g0 + $g, acc);
            }
        )*};
    }
    unroll!(0 1 2 3 4 5 6 7);
}

/// One 32-wide group `g` of each projection's `(16 packed weight bytes, scale byte)`: two
/// WMMAs from zero per projection, then the running sum plus the part times this lane's column
/// scale.
#[inline(always)]
unsafe fn group<const N: usize>(
    src: Src,
    ws: [([u8; 16], u8); N],
    g: usize,
    acc: &mut [Simd<f32, 8>; N],
) {
    let mut part = [Simd::<f32, 8>::splat(0.0); N];
    for h in 0..2 {
        let av = acts(src.a.add(g * GROUP + h * 16));
        for p in 0..N {
            part[p] = wmma_bf16(av, weights(src.lut, &ws[p].0[8 * h..]), part[p]);
        }
    }
    for p in 0..N {
        acc[p] += part[p] * Simd::splat(e8m0f(ws[p].1));
    }
}

/// What every group of one tile reads besides the weights: the fp4 decode table and the lane's
/// A row.
#[derive(Clone, Copy)]
struct Src {
    lut: *const u32,
    a: *const f32,
}

/// One wave's place: lane, descriptor `e` and its expert, first output `n0`, and the lane's
/// A row / B column `i = lane % 16` within each 16-wide block (also its D column).
struct Wave {
    lane: usize,
    e: usize,
    n0: usize,
    i: usize,
    d: ExpertDescF4,
    hidden: usize,
    inter: usize,
}

/// Wave `r` is outputs `n0 .. n0 + MOE_WMMA_COLS`, `n0 = MOE_WMMA_COLS · (r % blocks)`, of
/// descriptor `e_start + r / blocks`, `blocks = len / MOE_WMMA_COLS` and `len` the pass's
/// output width; `None` past the range (uniform per wave).
#[inline(always)]
unsafe fn wave(a: &MoeF4Gather, len: i32) -> Option<Wave> {
    let s = a.f4.range.span;
    let lane = tid() as usize & (WAVE - 1);
    let r = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    let blocks = len as usize / MOE_WMMA_COLS;
    if r >= s.e_count as usize * blocks {
        return None;
    }
    let e = s.e_start as usize + r / blocks;
    Some(Wave {
        lane,
        e,
        n0: MOE_WMMA_COLS * (r % blocks),
        i: lane % 16,
        // By value, for `moe.rs::down_to`'s reason (global, not flat, loads).
        d: *a.f4.range.descs.add(e),
        hidden: s.hidden as usize,
        inter: s.inter as usize,
    })
}

impl Wave {
    /// Descriptor-row index `e·16 + t` of this lane's D element `v`.
    #[inline(always)]
    fn row(&self, v: usize) -> usize {
        self.e * T + 2 * v + self.lane / 16
    }
}

/// Pass 1 at 16 gathered rows: `h[e·16 + t][j] = bf16(swiglu_clamped(g, u) · w)`, exactly 0
/// where `w == 0` (as `moe_f4.rs`'s `v4_act`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_f4_w16(a: MoeF4Gather) {
    let lut = nib_lut();
    let r = &a.f4.range;
    let Some(w) = wave(&a, r.span.inter) else {
        return;
    };
    let x = r.x.add(*a.rows.add(w.e * T + w.i) as usize * w.hidden);
    // Columns `0..NB` are gate's blocks, `NB..2·NB` up's, lane `i` of block `b` reading row
    // `n0 + 16b + i`.
    let cols: [F4Col; 2 * NB] = core::array::from_fn(|c| {
        let j = w.n0 + 16 * (c % NB) + w.i;
        match c / NB {
            0 => F4Col::at(w.d.gate_packed, w.d.gate_scale, j, w.hidden),
            _ => F4Col::at(w.d.up_packed, w.d.up_scale, j, w.hidden),
        }
    });
    let gu = tile_dot(Src { lut, a: x }, cols, w.hidden);
    for b in 0..NB {
        let j = w.n0 + 16 * b + w.i;
        for v in 0..8 {
            let k = w.row(v);
            let wt = *r.wexpert.add(k);
            let sw = swiglu_clamped(gu[b][v], gu[NB + b][v], a.f4.limit);
            *r.h.add(k * w.inter + j) = if wt == 0.0 { 0.0 } else { rbf16(sw * wt) };
        }
    }
}

/// Pass 2 at 16 gathered rows: `fixed(bf16(dv))` added to the prompt row each tile row came
/// from (a pad adds 0; module header).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_f4_w16(a: MoeF4Gather) {
    let lut = nib_lut();
    let r = &a.f4.range;
    let Some(w) = wave(&a, r.span.hidden) else {
        return;
    };
    let h = r.h.add((w.e * T + w.i) * w.inter);
    let out = |b: usize| w.n0 + 16 * b + w.i;
    let cols: [F4Col; NB] =
        core::array::from_fn(|b| F4Col::at(w.d.down_packed, w.d.down_scale, out(b), w.inter));
    let dv = tile_dot(Src { lut, a: h }, cols, w.inter);
    for (b, dv) in dv.iter().enumerate() {
        for v in 0..8 {
            let row = *a.rows.add(w.row(v)) as usize;
            acc_add(r.acc.add(row * w.hidden + out(b)), moe_fixed(rbf16(dv[v])));
        }
    }
}
