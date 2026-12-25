//! The routed experts' fp8 projections straight from their `FFP8` records, and a record's decode
//! into a raw slot. No C twin: `crates/engine/tests/kernel_fp8_rans.rs` compares each with the raw
//! path bit for bit.
//!
//! Why a fused dot has the raw one's bits. `gemv_fp8_bf16_table` folds lane `l`'s dwords
//! `l, l + 32, …` in ascending order, `acc = fmuladd(scale, quad(x, w), acc)` (its unroll of 8 is a
//! schedule, not an order), and has no scalar tail at a width that is a multiple of 4. The record
//! holds the quads in that order. `e4m3_byte` equals the raw path's `e4m3f` table on the 254 finite
//! codes; it reads the two NaN codes as `±480`, so a record must hold neither.

use core::intrinsics::fmuladd;

use crate::gpu::{bid, for_usize, tid};
use crate::prelude::formats::rbf16;
use crate::prelude::reduce::{WAVE, wave_sum};
use crate::rans::{DWORD_STEP, WaveCtx, pass_block, readfirstlane, setup_wave, step_x4};
use rivoli_abi::geom::{FFP8_SCALE_TILE, FFP8_UNPACK_GROUPS, FMX8_BLOCK};
use rivoli_abi::kernarg::{Fp8RansTable, Fp8RansUnpack};

const TILE: usize = FFP8_SCALE_TILE as usize;
/// One step of a wave covers one scale tile, so every lane of it reads the same scale.
const _: () = assert!(TILE == DWORD_STEP);

/// This lane's share of `x · w_m[j]` for the pass's next row of its `M` matrices, `tiles` scale
/// tiles wide, whose scale rows start `row` tiles into `scales`.
#[inline(always)]
unsafe fn dot_row<const M: usize>(
    ctx: &mut WaveCtx,
    (x, tiles): (*const f32, usize),
    (scales, row): ([*const f32; M], usize),
) -> [f32; M] {
    let lane = ctx.lane;
    // Loaded one step ahead, so a step's decode hides their latency.
    let step = |k: usize| (step_x4(x, k * TILE, lane), scales.map(|s| *s.add(row + k)));
    let mut acc = [0.0f32; M];
    let mut ahead = step(0);
    for k in 1..=tiles {
        let (xq, s) = ahead;
        if k < tiles {
            ahead = step(k);
        }
        for (a, s) in acc.iter_mut().zip(&s) {
            *a = fmuladd(*s, ctx.dec.sum4(xq), *a);
        }
    }
    acc
}

/// `out[m][j] = bf16(x · w_m[j])` over the wave's rows `j` of the pass's `M` matrices of `cols`
/// columns (at least one tile), whose scale grids are `scales`.
#[inline(always)]
unsafe fn dot_rows<const M: usize>(
    mut ctx: WaveCtx,
    (x, cols): (*const f32, usize),
    scales: [*const f32; M],
    out: [*mut f32; M],
) {
    let tiles = cols / TILE;
    for r in 0..ctx.row_count {
        let j = readfirstlane((ctx.row_start + r) as u32) as usize;
        let acc = dot_row(&mut ctx, (x, tiles), (scales, j / TILE * tiles));
        for (a, o) in acc.iter().zip(&out) {
            let v = wave_sum(*a);
            if ctx.lane == 0 {
                *o.add(j) = rbf16(v);
            }
        }
    }
}

/// The wave's rows of the pass's `M` matrices of `cols` columns, written to `dst`: every lane
/// stores one dword a step, so a wave's store is one contiguous 128 bytes.
#[inline(always)]
unsafe fn unpack_rows<const M: usize>(mut ctx: WaveCtx, cols: usize, dst: [*mut u8; M]) {
    let start = readfirstlane(ctx.row_start as u32) as usize;
    let mut at = start * cols / 4 + ctx.lane;
    for _ in 0..ctx.row_count * (cols / TILE) {
        for d in &dst {
            *d.cast::<u32>().add(at) = ctx.dec.next_quad_bytes();
        }
        at += WAVE;
    }
}

/// Elements in one of a record's three scale grids.
#[inline(always)]
fn grid(hidden: usize, inter: usize) -> usize {
    (hidden / TILE) * (inter / TILE)
}

/// `out[t][j]` and `out[count + t][j]`: expert `t`'s gate and up rows `j` against `x[t]`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemv_fp8_rans_table_gateup(a: Fp8RansTable) {
    let (t, grp) = pass_block();
    let (hidden, inter) = (a.hidden as usize, a.inter as usize);
    let ctx = setup_wave(a.record[t], grp, (inter, false));
    let gate = ctx.scales.cast::<f32>();
    let scales = [gate, gate.add(grid(hidden, inter))];
    let out = [t, a.count as usize + t].map(|row| a.out.add(row * inter));
    dot_rows(ctx, (a.x[t], hidden), scales, out);
}

/// `out[t][o]`: expert `t`'s down row `o` against `x[t]`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemv_fp8_rans_table_down(a: Fp8RansTable) {
    let (t, grp) = pass_block();
    let (hidden, inter) = (a.hidden as usize, a.inter as usize);
    let ctx = setup_wave(a.record[t], grp, (hidden, true));
    let scale = ctx.scales.cast::<f32>().add(2 * grid(hidden, inter));
    dot_rows(ctx, (a.x[t], inter), [scale], [a.out.add(t * hidden)]);
}

/// Decode one record into a raw slot: the first `FMX8_GROUPS` workgroups gate and up, the rest
/// down, and every thread its share of the three scale grids. Nothing outside the six runs is
/// written.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn fp8_rans_unpack(a: Fp8RansUnpack) {
    let (pass, grp) = pass_block();
    let (hidden, inter) = (a.hidden as usize, a.inter as usize);
    let is_down = pass == 1;
    let rows = if is_down { hidden } else { inter };
    let ctx = setup_wave(a.record, grp, (rows, is_down));
    let [gate, gate_scale, up, up_scale, down, down_scale] =
        a.runs.map(|at| a.slot.add(at as usize));

    let (n, block) = (grid(hidden, inter), FMX8_BLOCK as usize);
    let me = bid() as usize * block + tid() as usize;
    let mut src = ctx.scales.cast::<u32>();
    for dst in &[gate_scale, up_scale, down_scale] {
        for_usize(me, n, FFP8_UNPACK_GROUPS as usize * block, |i| {
            *dst.cast::<u32>().add(i) = *src.add(i);
        });
        src = src.add(n);
    }
    if is_down {
        unpack_rows(ctx, inter, [down]);
    } else {
        unpack_rows(ctx, hidden, [gate, up]);
    }
}
