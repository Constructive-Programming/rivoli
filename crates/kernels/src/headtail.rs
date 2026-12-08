//! V4-Flash's head tail — the twins of `kernels/headtail.hip` at tag `archive/hip-kernels`
//! (which carries why the final norm and lm_head are NOT here, and why the gate is one wave
//! per token).
//!
//! **Fused sites, read from hipcc's gfx1151 ISA:** both strided dots of the gate are
//! `fma(x, w, acc)` (`v_fmac`); the mix is `fma(m, scale[0], base[j])` (`v_fma_f32 v6, v6,
//! s12, s20`); the blend's `acc += pre·x` is `fma(pre, x, acc)`. The two divides and the
//! `sqrt` are the correctly rounded ones hipcc expands (`v_div_scale`…`v_div_fixup`), which
//! `/` and `core::intrinsics::sqrt` lower to identically.

use crate::gpu::{bid, elementwise, fma, tid};
use crate::prelude::formats::{bf16f, rbf16};
use crate::prelude::llvm::wave_shuffle;
use crate::prelude::reduce::{WAVE, wave_sum};
use crate::prelude::rowview::for_strided;
use core::intrinsics::{exp, sqrt, unchecked_div, unchecked_rem};
use rivoli_abi::geom::ELEMENTWISE_BLOCK;
use rivoli_abi::kernarg::{Bf16Scale, EmbedBf16, EngramGate, HcHeadBlend, HcHeadGate};
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn embed_bf16_row_bcast(a: EmbedBf16) {
    let hidden = a.hidden as usize;
    elementwise(a.hidden, |i| {
        // `token >= 0` — the launcher refuses a negative one (1001).
        let v = bf16f(*a.w.add(a.token as usize * hidden + i));
        for c in 0..a.hc as usize {
            *a.x.add(c * hidden + i) = v;
        }
    });
}

/// `Σ a[i]·b[i]` over this lane's `WAVE`-strided columns of `0..n` — the C's `size_t` loop,
/// fused per term.
///
/// Unrolled 8 deep: `for_strided` calls the body in the SAME index order, so the FMA chain and
/// its bits are the C's; only the loads are hoisted ahead of it. At depth 1 the kernel issued
/// one load per dependent FMA and measured 300 µs a call on gfx1151 (2026-12-08, rocprofv3).
#[inline(always)]
unsafe fn lane_dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = 0.0f32;
    for_strided::<8>(tid() as usize, n, WAVE, |i| {
        acc = fma(*a.add(i), *b.add(i), acc)
    });
    acc
}

/// One wave per `(token, mix j)` — the C runs one wave per token and loops `j`. Every `j` is an
/// independent dot, and each wave recomputes the row's `rs` dot in the identical lane order, so
/// the bits are the C's while `hc` times as many waves are in flight (the C's `s` waves left
/// gfx1151 and the RX 5700 latency-bound: 300 and 492 µs a call, 2026-12-08). `wave_sum` leaves
/// its total on lane 0 only, which is the only lane that uses `rs`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn hc_head_collapse_gate(a: HcHeadGate) {
    let hc = a.hc as usize;
    let (t, j) = (bid() as usize / hc, bid() as usize % hc);
    if t >= a.s as usize {
        return;
    }
    let hcd = hc * a.dim as usize;
    let flat = a.h.add(t * hcd);
    let rs = 1.0 / sqrt(wave_sum(lane_dot(flat, flat, hcd)) / hcd as f32 + a.eps);
    let m = wave_sum(lane_dot(flat, a.fnw.add(j * hcd), hcd)) * rs;
    if tid() == 0 {
        let z = fma(m, *a.scale, *a.base.add(j));
        *a.pre.add(t * hc + j) = 1.0 / (1.0 + exp(-z)) + a.hc_eps;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn hc_head_collapse_blend(a: HcHeadBlend) {
    let id = bid() as usize * ELEMENTWISE_BLOCK as usize + tid() as usize;
    let (hc, dim) = (a.hc as usize, a.dim as usize);
    if id >= a.s as usize * dim {
        return;
    }
    // SAFETY: `dim > 0` — the launcher refuses `dim <= 0` (1001).
    let (t, d) = (unchecked_div(id, dim), unchecked_rem(id, dim));
    let flat = a.h.add(t * hc * dim);
    let mut acc = 0.0f32;
    for c in 0..hc {
        acc = fma(*a.pre.add(t * hc + c), *flat.add(c * dim + d), acc);
    }
    *a.y.add(id) = rbf16(acc);
}

/// One wave per `(row, hc_copy)` pair: normalised weighted dot of `h[row, c]` against
/// `kv[row, c]` using `weight[c]`, signed sqrt + sigmoid, then `h[row, c] += gate * value[row]`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn engram_gate_f32(a: EngramGate) {
    let id = bid() as usize;
    let (hc, dim) = (a.hc as usize, a.dim as usize);
    if id >= a.rows as usize * hc {
        return;
    }
    // SAFETY: `hc > 0`, `dim > 0` — checked by launcher (1001).
    let (row, c) = (unchecked_div(id, hc), unchecked_rem(id, hc));
    let h_ptr = a.h.add((row * hc + c) * dim);
    let kv_base = a.kv.add(row * (hc + 1) * dim);
    let k_ptr = kv_base.add(c * dim);
    let v_ptr = kv_base.add(hc * dim);
    let w_ptr = a.weight.add(c * dim);
    let lane = tid() as usize;
    let (mut sq_h, mut sq_k, mut dot) = (0.0f32, 0.0f32, 0.0f32);
    for_strided::<1>(lane, dim, WAVE, |i| {
        let hv = *h_ptr.add(i);
        let kv = *k_ptr.add(i);
        sq_h = fma(hv, hv, sq_h);
        sq_k = fma(kv, kv, sq_k);
        dot = fma(hv * kv, *w_ptr.add(i), dot);
    });
    let mean_h = wave_sum(sq_h) / dim as f32;
    let mean_k = wave_sum(sq_k) / dim as f32;
    let dot_sum = wave_sum(dot);
    let gate = if lane == 0 {
        let rstd = (1.0 / sqrt(mean_h + a.eps)) * (1.0 / sqrt(mean_k + a.eps));
        let z = dot_sum * rstd * (1.0 / sqrt(dim as f32));
        let mag = if z < 0.0 { -z } else { z };
        let mag = if mag > 1e-6 { mag } else { 1e-6 };
        let signed = if z < 0.0 { -sqrt(mag) } else { sqrt(mag) };
        1.0 / (1.0 + exp(-signed))
    } else {
        0.0
    };
    let gate = wave_shuffle(gate, 0);
    for_strided::<1>(lane, dim, WAVE, |i| {
        *h_ptr.add(i) = fma(gate, *v_ptr.add(i), *h_ptr.add(i));
    });
}

/// In-place double-bf16-rounded scale: `x[i] = bf16(bf16(x[i]) * scale)`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn bf16_scale_inplace_f32(a: Bf16Scale) {
    elementwise(a.n, |i| {
        let r = rbf16(*a.x.add(i));
        *a.x.add(i) = rbf16(r * a.scale);
    });
}
