//! `gemm_fp8_bf16_w16`: the prefill form of `gemv_fp8_bf16` on the matrix cores — one wave
//! per `16 rows ×` [`FP8_WMMA_COLS`] outputs through `wmma.rs`'s tile loop, the waves ordered in
//! bands so each fp8 weight row is read once per 128 prompt rows instead of once per 4 (`gemv_fp8_bf16_r4`, the largest prefill
//! kernel: 14.7 s of a 2k-token V4.1 prefill, rocprofv3 2026-12-09).
//!
//! An e4m3 weight (subnormals included) and an `act_quant` activation are exact in bf16
//! (`wmma.rs`'s header); the block scale is applied per 32-wide group, after its two WMMAs, so a
//! `block` of 32 or more is a whole number of groups. Products are exact, the summation is not
//! the GEMV's, so the gate is an f64 oracle at the matrix core's measured bound
//! (`crates/engine/tests/kernel_gemm_fp8_w16.rs`), not bit identity.
//!
//! Same kernarg and contract as `gemv_fp8_bf16`, plus the launcher's refusals: `n_out / groups`
//! whole [`FP8_WMMA_COLS`]-wide blocks (a wave's outputs then share one activation slice),
//! `k` whole groups, `block` a power of two `>= 32`.

use crate::gpu::{bid, fp8_lut, tid};
use crate::prelude::formats::rbf16;
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE};
use crate::prelude::rowview::blk_shift;
use crate::wmma::{GROUP, Src, T, WCol, tile_dot};
use core::simd::Simd;
use rivoli_abi::kernarg::{FP8_WMMA_COLS, GemvFp8Bf16};

/// Groups per weight burst: 2 × 32 B, half a 128-byte line of each of the lane's [`NB`] rows
/// (`wmma.rs`'s `chunk`). 4 (the whole line) spilled 156 VGPRs at `NB = 4` (2026-12-10).
const LINE: usize = 2;

/// Output `j`'s fp8 row, its scale row of the `ceil(n_out/block) × ceil(k/block)` grid, and
/// `log2(block)`.
#[derive(Clone, Copy)]
struct Fp8Col {
    w: *const u8,
    s: *const f32,
    shift: u32,
}

/// 32 bytes per group; group `g`'s scale is column `32·g >> shift` of the scale row.
impl WCol for Fp8Col {
    type Bytes = [u8; 32];
    type Scale = f32;
    #[inline(always)]
    unsafe fn bytes<const G: usize>(self, g0: usize) -> [[u8; 32]; G] {
        *self.w.add(g0 * GROUP).cast::<[[u8; 32]; G]>()
    }
    #[inline(always)]
    unsafe fn scales<const G: usize>(self, g0: usize) -> [f32; G] {
        core::array::from_fn(|t| *self.s.add(((g0 + t) * GROUP) >> self.shift))
    }
    /// `fp8_lut` holds `e4m3(b)` as f32; its high half is the exact bf16.
    #[inline(always)]
    unsafe fn half(lut: *const u32, b: &[u8; 32], h: usize) -> Simd<i16, 16> {
        let at = |i: usize| *lut.add(b[16 * h + i] as usize);
        let words: [u32; 8] =
            core::array::from_fn(|i| (at(2 * i) >> 16) | (at(2 * i + 1) & 0xFFFF_0000));
        core::mem::transmute(words)
    }
    #[inline(always)]
    fn scale(s: f32) -> f32 {
        s
    }
}

/// Row tiles per band (the wave order below): one block's waves.
const BAND: usize = ROWS_PER_BLOCK;
/// 16-wide column blocks per wave: [`FP8_WMMA_COLS`] / 16.
const NB: usize = FP8_WMMA_COLS / T;

/// Wave `wid` is output block `wid % n_blocks` ([`FP8_WMMA_COLS`] outputs) of row tile
/// `wid / n_blocks`, so the waves of a block, and their neighbours, read the same 16 activation
/// rows and those stay in cache. Lane `l` reads A row `l % 16` (clamped to `m - 1` in the last
/// tile; its outputs are not stored) and, for each 16-wide block `p`, B column
/// `j = n0 + 16·p + l % 16`; D's element `v` is row `2v + l / 16` of that column.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemm_fp8_bf16_w16(a: GemvFp8Bf16) {
    let lut = fp8_lut().cast::<u32>().cast_const();
    let (m, n_out, k) = (a.m as usize, a.n_out as usize, a.k as usize);
    let n_blocks = n_out / FP8_WMMA_COLS;
    let m_tiles = m.div_ceil(T);
    let wid = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    if wid >= m_tiles * n_blocks {
        return;
    }
    // Bands of `BAND` row tiles: inside one, consecutive waves walk the row tiles of one output
    // block, so a block's 8 waves read the same weight tile, and each weight is read once per
    // band instead of once per row tile.
    let (band, w) = (wid / (BAND * n_blocks), wid % (BAND * n_blocks));
    let tall = BAND.min(m_tiles - band * BAND);
    let (mt, n0) = (band * BAND + w % tall, FP8_WMMA_COLS * (w / tall));
    let lane = tid() as usize & (WAVE - 1);
    let row = (mt * T + lane % T).min(m - 1);
    let groups = a.groups as usize;
    let shift = blk_shift(a.block) as u32;
    let cols: [Fp8Col; NB] = core::array::from_fn(|p| {
        let j = n0 + p * T + lane % T;
        Fp8Col {
            w: a.w.add(j * k),
            s: a.wscale.add((j >> shift) * k.div_ceil(1 << shift)),
            shift,
        }
    });
    let src = Src {
        lut,
        a: a.x.add((row * groups + n0 / (n_out / groups)) * k),
    };
    let acc = tile_dot::<NB, LINE, _>(src, cols, k);
    for (p, d) in acc.iter().enumerate() {
        let j = n0 + p * T + lane % T;
        for v in 0..8 {
            let r = mt * T + 2 * v + lane / T;
            if r < m {
                *a.out.add(r * n_out + j) = rbf16(d[v]);
            }
        }
    }
}
