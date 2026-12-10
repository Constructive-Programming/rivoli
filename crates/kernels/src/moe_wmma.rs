//! V4's routed prefill pair on the matrix cores: `moe_gateup_f4_w16`/`moe_down_f4_w16`, the
//! gathered fp4 range of `moe_f4.rs` at [`T`] = 16 rows per tile, each wave `16 rows ×`
//! [`MOE_WMMA_COLS`] outputs through `wmma.rs`'s tile loop, one A load shared by every
//! 16-wide block.
//!
//! An fp4 weight is an e2m1 (2 bits of mantissa), exact in bf16; its block scale (e8m0, a
//! power of two per 32 columns) is applied after each 32-wide group's two WMMAs, in f32. Why
//! the activations are exact, and the accumulator's measured bound, are `wmma.rs`'s header;
//! the gate is `crates/engine/tests/kernel_moe_f4_w16.rs`.
//!
//! A padded row (`h` exactly 0, weight 0) adds nothing: its sums came back 0 in every draw,
//! and anything below `2^-44` would round to 0 in `moe_fixed` — the gate's pad-guard plant
//! (2026-12-09) passes with no skip, so pass 2 has none, as `moe_down_f4_g8` has none.

use crate::gpu::{bid, tid};
use crate::moe::acc_add;
use crate::prelude::dot_nib::e8m0f;
use crate::prelude::formats::{e2m1f, rbf16};
use crate::prelude::moe_fixed;
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE, sync_threads};
use crate::prelude::swiglu_clamped;
use crate::wmma::{GROUP, Src, T, WCol, tile_dot};
use core::simd::Simd;
use rivoli_abi::ExpertDescF4;
use rivoli_abi::kernarg::{MOE_WMMA_COLS, MoeF4Gather};

/// Groups per weight burst: 8 × 16 B is one 128-byte cache line of a lane's row (`wmma.rs`'s
/// `chunk`; 4 measured slower, 7.3 against 5.0 ms, 2026-12-09).
const LINE: usize = 8;
/// 16-wide output blocks per wave, sharing each A load: [`MOE_WMMA_COLS`] / 16.
const NB: usize = MOE_WMMA_COLS / 16;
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

/// 16 bytes (32 nibbles) per group, one e8m0 byte per group.
impl WCol for F4Col {
    type Bytes = [u8; 16];
    type Scale = u8;
    #[inline(always)]
    unsafe fn bytes<const G: usize>(self, g0: usize) -> [[u8; 16]; G] {
        *self.w.add(g0 * GROUP / 2).cast::<[[u8; 16]; G]>()
    }
    #[inline(always)]
    unsafe fn scales<const G: usize>(self, g0: usize) -> [u8; G] {
        *self.s.add(g0).cast::<[u8; G]>()
    }
    #[inline(always)]
    unsafe fn half(lut: *const u32, b: &[u8; 16], h: usize) -> Simd<i16, 16> {
        let words: [u32; 8] = core::array::from_fn(|i| *lut.add(b[8 * h + i] as usize));
        core::mem::transmute(words)
    }
    #[inline(always)]
    fn scale(s: u8) -> f32 {
        e8m0f(s)
    }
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
    let gu = tile_dot::<_, LINE, _>(Src { lut, a: x }, cols, w.hidden);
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
    let dv = tile_dot::<_, LINE, _>(Src { lut, a: h }, cols, w.inter);
    for (b, dv) in dv.iter().enumerate() {
        for v in 0..8 {
            let row = *a.rows.add(w.row(v)) as usize;
            acc_add(r.acc.add(row * w.hidden + out(b)), moe_fixed(rbf16(dv[v])));
        }
    }
}
