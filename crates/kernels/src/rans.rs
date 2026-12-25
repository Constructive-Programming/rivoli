//! `rans_decode` — Wave32 11-bit 4×-ILP tiled rANS (`RAN4`) decode, one workgroup per tile.
//!
//! Each lane maintains four independent 32-bit rANS states (`s0..s3`), issuing all four LDS
//! table lookups back-to-back to hide LDS latency, updating all four states, and reading
//! renormalisation `u16` words from a per-wave 512-word (1 KiB) LDS ring buffer refilled in
//! coalesced 512-byte (`[u32; 4]`/lane) global loads.

use core::arch::amdgpu::{ballot, mbcnt_lo};
use core::intrinsics::fmuladd;

use crate::gpu::{bid, lds, tid};
use crate::moe::{acc_add, routed};
use crate::prelude::dot_mxfp8::{MXFP8_GROUP_SHIFT, load_x4, load_x16};
use crate::prelude::dot_nib::e8m0f;
use crate::prelude::formats::e4m3_byte;
use crate::prelude::reduce::{WAVE as WAVE_USIZE, sync_threads, wave_sum};
use crate::prelude::rowview::{F32x4, RowsView, quad};
use crate::prelude::{moe_fixed, situ_glu};
use rivoli_abi::geom::{
    FMX8_BITS, FMX8_BLOCK, FMX8_CDF_OFFSET_BYTES, FMX8_FREQ_OFFSET_BYTES, FMX8_GROUPS, FMX8_M,
    FMX8_STAGE_OFFSET_BYTES, FMX8_WAVE_META_BYTES, FMX8_WAVES_PER_GROUP, FMX8_WAVES_PER_PASS,
    RANS_BITS, RANS_BLOCK,
    RANS_CDF_OFFSET_BYTES, RANS_FREQ_OFFSET_BYTES, RANS_L, RANS_M, RANS_QUAD_BYTES,
    RANS_RECORD_HEADER_BYTES, RANS_STAGE_OFFSET_BYTES, RANS_STATES_PER_LANE, RANS_SYMS,
    RANS_TILE_BYTES, RANS_TILE_META_BYTES, RANS_WAVE_META_BYTES, RANS_WAVE_STAGE_U16S,
    RANS_WAVES_PER_TILE, WAVE,
};
use rivoli_abi::kernarg::{MoeF4Situ, RansDecode};

#[inline(always)]
unsafe fn scan_chunk32(s_freq: *const u16, s_cdf: *mut u16, start: usize) -> u32 {
    let mut acc = 0u32;
    let mut k = 0usize;
    while k < 32 {
        *s_cdf.add(start + k) = acc as u16;
        acc += u32::from(*s_freq.add(start + k));
        k += 1;
    }
    acc
}

#[inline(always)]
unsafe fn scan_partials(scratch: *mut u32) -> u32 {
    let mut acc = 0u32;
    let mut j = 0usize;
    while j < 8 {
        let v = *scratch.add(j);
        *scratch.add(j) = acc;
        acc += v;
        j += 1;
    }
    acc
}

#[inline(always)]
pub(crate) unsafe fn load_cdf_with(
    s_freq: *mut u16,
    s_cdf: *mut u16,
    freqs: *const u16,
    block: usize,
) {
    let t = tid() as usize;
    let mut i = t;
    while i < RANS_SYMS as usize {
        *s_freq.add(i) = *freqs.add(i);
        i += block;
    }
    sync_threads();
    let scratch = lds::<u32>();
    if t < 8 {
        *scratch.add(t) = scan_chunk32(s_freq, s_cdf, t * 32);
    }
    sync_threads();
    if t == 0 {
        *s_cdf.add(RANS_SYMS as usize) = scan_partials(scratch) as u16;
    }
    sync_threads();
    let mut j = t;
    while j < RANS_SYMS as usize {
        let off = *scratch.add(j >> 5) as u16;
        *s_cdf.add(j) = (*s_cdf.add(j)).wrapping_add(off);
        j += RANS_BLOCK as usize;
    }
    sync_threads();
}

#[inline(always)]
pub(crate) unsafe fn find_sym(s_cdf: *const u16, slot: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = RANS_SYMS as usize;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if *s_cdf.add(mid) as usize <= slot {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Cooperatively build an `m`-entry (`1 << bits`) rANS decode table in LDS from `freqs[256]`.
#[inline(always)]
pub(crate) unsafe fn build_lut_lds(
    freqs: *const u16,
    (freq_off, cdf_off): (usize, usize),
    (bits, block): (u32, usize),
) -> *const u32 {
    let m = 1usize << bits;
    let mask = (m - 1) as u32;
    let rem_shift = 8 + bits;
    let base = lds::<u8>();
    let lut = base.cast::<u32>();
    let s_freq = base.add(freq_off).cast::<u16>();
    let s_cdf = base.add(cdf_off).cast::<u16>();
    load_cdf_with(s_freq, s_cdf, freqs, block);
    let mut slot = tid() as usize;
    while slot < m {
        let sym = find_sym(s_cdf, slot);
        let f = u32::from(*s_freq.add(sym));
        let rem = (slot - *s_cdf.add(sym) as usize) as u32;
        *lut.add(slot) = (sym as u32) | ((f & mask) << 8) | (rem << rem_shift);
        slot += block;
    }
    sync_threads();
    lut
}

/// Build the 2048-entry decode table (`sym | freq << 8 | rem << 20`) in LDS from the
/// tile's frequency table. `freq` is in `1..=2048` (12 bits, fits in bits 8..20 without
/// zero-wrapping!), `rem` is in `0..2047` (11 bits, fits in bits 20..31).
#[inline(always)]
unsafe fn build_lut(a: &RansDecode, tile: usize) {
    let base = lds::<u8>();
    let lut = base.cast::<u32>();
    let s_freq = base.add(RANS_FREQ_OFFSET_BYTES as usize).cast::<u16>();
    let s_cdf = base.add(RANS_CDF_OFFSET_BYTES as usize).cast::<u16>();
    let meta = a
        .src
        .add(RANS_RECORD_HEADER_BYTES as usize + tile * RANS_TILE_META_BYTES as usize);
    load_cdf_with(s_freq, s_cdf, meta.cast::<u16>(), RANS_BLOCK as usize);
    let mut slot = tid() as usize;
    while slot < RANS_M as usize {
        let sym = find_sym(s_cdf, slot);
        let f = u32::from(*s_freq.add(sym));
        let rem = (slot - *s_cdf.add(sym) as usize) as u32;
        *lut.add(slot) = (sym as u32) | (f << 8) | (rem << 20);
        slot += RANS_BLOCK as usize;
    }
    sync_threads();
}

#[inline(always)]
fn step_state(state: u32, entry: u32) -> u32 {
    let f = (entry >> 8) & 0xFFF;
    f * (state >> RANS_BITS) + (entry >> 20)
}

/// The symbols of four decode-table entries, first in the low byte.
#[inline(always)]
fn quad_bytes(e: [u32; 4]) -> u32 {
    (e[0] & 0xFF) | ((e[1] & 0xFF) << 8) | ((e[2] & 0xFF) << 16) | ((e[3] & 0xFF) << 24)
}

#[inline(always)]
pub(crate) fn readfirstlane(v: u32) -> u32 {
    let out: u32;
    // SAFETY: `v_readfirstlane_b32` reads lane 0 of `v` into an SGPR (wave-uniform).
    unsafe {
        core::arch::asm!(
            "v_readfirstlane_b32 {out}, {v}",
            out = out(sgpr32) out,
            v = in(vgpr32) v,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Per-wave LDS double-buffered `u16` stream ring (`512` words = `2 × 512 B`).
struct WaveRing {
    sp: *const [u32; 4],
    stage: *mut u16,
    half: u32,
    head: u32,
    avail: u32,
}

impl WaveRing {
    #[inline(always)]
    unsafe fn init(sp: *const [u32; 4], stage: *mut u16, lane: usize) -> Self {
        *stage.cast::<[u32; 4]>().add(lane) = *sp.add(lane);
        Self {
            sp: sp.add(WAVE as usize),
            stage,
            half: 1,
            head: 0,
            avail: RANS_WAVE_STAGE_U16S / 2,
        }
    }

    #[inline(always)]
    unsafe fn renorm_four(&mut self, s: &mut [u32; 4], lane: usize) {
        let stage_mask = RANS_WAVE_STAGE_U16S - 1;
        let need = [s[0] < RANS_L, s[1] < RANS_L, s[2] < RANS_L, s[3] < RANS_L];
        let masks = [
            ballot(need[0]) as u32,
            ballot(need[1]) as u32,
            ballot(need[2]) as u32,
            ballot(need[3]) as u32,
        ];
        let counts = [
            masks[0].count_ones(),
            masks[1].count_ones(),
            masks[2].count_ones(),
            masks[3].count_ones(),
        ];
        let total = counts[0] + counts[1] + counts[2] + counts[3];
        if self.avail < total {
            *self
                .stage
                .cast::<[u32; 4]>()
                .add((self.half * WAVE) as usize + lane) = *self.sp.add(lane);
            self.sp = self.sp.add(WAVE as usize);
            self.half ^= 1;
            self.avail += RANS_WAVE_STAGE_U16S / 2;
        }
        let h0 = self.head;
        let h1 = h0 + counts[0];
        let h2 = h1 + counts[1];
        let h3 = h2 + counts[2];
        self.head = (h3 + counts[3]) & stage_mask;
        self.avail -= total;

        let heads = [h0, h1, h2, h3];
        let w = [
            u32::from(*self.stage.add(((heads[0] + mbcnt_lo(masks[0], 0)) & stage_mask) as usize)),
            u32::from(*self.stage.add(((heads[1] + mbcnt_lo(masks[1], 0)) & stage_mask) as usize)),
            u32::from(*self.stage.add(((heads[2] + mbcnt_lo(masks[2], 0)) & stage_mask) as usize)),
            u32::from(*self.stage.add(((heads[3] + mbcnt_lo(masks[3], 0)) & stage_mask) as usize)),
        ];
        s[0] = core::hint::select_unpredictable(need[0], (s[0] << 16) | w[0], s[0]);
        s[1] = core::hint::select_unpredictable(need[1], (s[1] << 16) | w[1], s[1]);
        s[2] = core::hint::select_unpredictable(need[2], (s[2] << 16) | w[2], s[2]);
        s[3] = core::hint::select_unpredictable(need[3], (s[3] << 16) | w[3], s[3]);
    }
}

#[inline(always)]
unsafe fn wave_dst(a: &RansDecode, tile: usize, wave: usize, lane: usize) -> *mut u32 {
    let tile_start = tile * RANS_TILE_BYTES as usize;
    let tile_len = (a.raw_len as usize - tile_start).min(RANS_TILE_BYTES as usize);
    let tile_quads = tile_len / RANS_QUAD_BYTES as usize;
    let base_q = tile_quads / RANS_WAVES_PER_TILE as usize;
    let rem_q = tile_quads % RANS_WAVES_PER_TILE as usize;
    let wave_start_q = wave * base_q + wave.min(rem_q);
    a.dst
        .cast::<u32>()
        .add(tile_start / 4 + wave_start_q * WAVE as usize + lane)
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rans_decode(a: RansDecode) {
    let tile = bid() as usize;
    build_lut(&a, tile);
    let lut = lds::<u8>().cast::<u32>();
    let base = a
        .src
        .add(RANS_RECORD_HEADER_BYTES as usize + tile * RANS_TILE_META_BYTES as usize);
    let wave = readfirstlane(tid() / WAVE) as usize;
    let lane = (tid() & (WAVE - 1)) as usize;
    let wave_meta = base.add(RANS_SYMS as usize * 2 + wave * RANS_WAVE_META_BYTES as usize);
    let states = wave_meta.cast::<u32>();
    let mut s = [
        *states.add(lane),
        *states.add(WAVE as usize + lane),
        *states.add(2 * WAVE as usize + lane),
        *states.add(3 * WAVE as usize + lane),
    ];
    let off = wave_meta
        .add((WAVE * RANS_STATES_PER_LANE * 4) as usize)
        .cast::<u32>();
    let stream_off = readfirstlane(*off) as usize;
    let n_quads = readfirstlane(*off.add(1));
    let sp = a
        .src
        .add(
            RANS_RECORD_HEADER_BYTES as usize
                + (a.n_tiles as usize) * RANS_TILE_META_BYTES as usize,
        )
        .cast::<u16>()
        .add(stream_off)
        .cast::<[u32; 4]>();
    let stage = lds::<u8>()
        .add(RANS_STAGE_OFFSET_BYTES as usize + wave * RANS_WAVE_STAGE_U16S as usize * 2)
        .cast::<u16>();
    let mut ring = WaveRing::init(sp, stage, lane);
    let mut dst = wave_dst(&a, tile, wave, lane);
    let mask_bits = RANS_M - 1;
    let mut q = 0u32;
    while q < n_quads {
        let e0 = *lut.add((s[0] & mask_bits) as usize);
        let e1 = *lut.add((s[1] & mask_bits) as usize);
        let e2 = *lut.add((s[2] & mask_bits) as usize);
        let e3 = *lut.add((s[3] & mask_bits) as usize);
        *dst = quad_bytes([e0, e1, e2, e3]);
        dst = dst.add(WAVE as usize);
        s[0] = step_state(s[0], e0);
        s[1] = step_state(s[1], e1);
        s[2] = step_state(s[2], e2);
        s[3] = step_state(s[3], e3);
        ring.renorm_four(&mut s, lane);
        q += 1;
    }
}
// ── Fused on-the-fly Wave32 11-bit 4-state-ILP rANS + MXFP8 MoE GEMV ─────────────────────

const CHUNK16_STEP: usize = WAVE_USIZE * 16;
pub(crate) const DWORD_STEP: usize = WAVE_USIZE * 4;
const FMX8_MASK: u32 = FMX8_M - 1;

/// 4-state-ILP Wave32 rANS decoder cursor backed by a per-wave LDS double-buffered ring.
pub(crate) struct WaveDecoder {
    s: [u32; 4],
    ring: WaveRing,
    lut: *const u32,
    lane: usize,
}

#[inline(always)]
fn step_fmx8(state: u32, entry: u32) -> u32 {
    let rf = (entry >> 8) & FMX8_MASK;
    let f = if rf == 0 { FMX8_M } else { rf };
    f * (state >> FMX8_BITS) + (entry >> 19)
}

impl WaveDecoder {
    #[inline(always)]
    unsafe fn load(
        pass_meta: *const u8,
        (wave_idx, wave_in_grp, lane): (usize, usize, usize),
        (lut, streams): (*const u32, *const u16),
    ) -> Self {
        let wm = pass_meta
            .add(RANS_SYMS as usize * 2 + wave_idx * FMX8_WAVE_META_BYTES as usize)
            .cast::<u32>();
        let s = [
            *wm.add(lane),
            *wm.add(WAVE_USIZE + lane),
            *wm.add(2 * WAVE_USIZE + lane),
            *wm.add(3 * WAVE_USIZE + lane),
        ];
        let stream_off = readfirstlane(*wm.add(4 * WAVE_USIZE)) as usize;
        let sp = streams.add(stream_off).cast::<[u32; 4]>();
        let stage = lds::<u8>()
            .add(FMX8_STAGE_OFFSET_BYTES as usize)
            .cast::<u16>()
            .add(wave_in_grp * RANS_WAVE_STAGE_U16S as usize);
        let ring = WaveRing::init(sp, stage, lane);
        Self { s, ring, lut, lane }
    }

    /// Decode one quad: four table entries whose low bytes are the weight bytes.
    #[inline(always)]
    unsafe fn next_entries(&mut self) -> [u32; 4] {
        let e0 = *self.lut.add((self.s[0] & FMX8_MASK) as usize);
        let e1 = *self.lut.add((self.s[1] & FMX8_MASK) as usize);
        let e2 = *self.lut.add((self.s[2] & FMX8_MASK) as usize);
        let e3 = *self.lut.add((self.s[3] & FMX8_MASK) as usize);
        self.s[0] = step_fmx8(self.s[0], e0);
        self.s[1] = step_fmx8(self.s[1], e1);
        self.s[2] = step_fmx8(self.s[2], e2);
        self.s[3] = step_fmx8(self.s[3], e3);
        self.ring.renorm_four(&mut self.s, self.lane);
        [e0, e1, e2, e3]
    }

    /// Decode 4 e4m3 weight bytes directly into 4 f32 values using 4-state ILP + LDS ring.
    #[inline(always)]
    unsafe fn next_quad_f32(&mut self) -> [f32; 4] {
        let [e0, e1, e2, e3] = self.next_entries();
        [
            e4m3_byte(e0 & 0xFF),
            e4m3_byte(e1 & 0xFF),
            e4m3_byte(e2 & 0xFF),
            e4m3_byte(e3 & 0xFF),
        ]
    }

    /// Decode 4 weight bytes as the dword they are stored in.
    #[inline(always)]
    pub(crate) unsafe fn next_quad_bytes(&mut self) -> u32 {
        quad_bytes(self.next_entries())
    }

    /// Decode one quad of e4m3 weights and dot it with 4 activation floats.
    #[inline(always)]
    pub(crate) unsafe fn sum4(&mut self, x: [f32; 4]) -> f32 {
        quad(x, self.next_quad_f32())
    }

    /// Decode 16 e4m3 weights (4 quads) and dot with 16 activation floats in `dot_mxfp8::sum16`
    /// balanced-tree order.
    #[inline(always)]
    unsafe fn sum16(&mut self, x: [F32x4; 4]) -> f32 {
        let q0 = self.sum4(x[0].0);
        let q1 = self.sum4(x[1].0);
        let q2 = self.sum4(x[2].0);
        let q3 = self.sum4(x[3].0);
        (q0 + q1) + (q2 + q3)
    }
}

/// One wave of a fused pass: its lane, the record's raw scale section, its row range, and its
/// decoder over the 11-bit table built in LDS.
pub(crate) struct WaveCtx {
    pub(crate) lane: usize,
    pub(crate) scales: *const u8,
    pub(crate) row_start: usize,
    pub(crate) row_count: usize,
    pub(crate) dec: WaveDecoder,
}

/// Lane `lane`'s activation quad of a dword step: columns `step + 4 * lane ..`.
#[inline(always)]
pub(crate) unsafe fn step_x4(x: *const f32, step: usize, lane: usize) -> [f32; 4] {
    load_x4(RowsView { x, stride: 0 }, step + lane * 4)
}

/// `(matrix, group)` of this workgroup where each matrix takes `FMX8_GROUPS` of them.
#[inline(always)]
pub(crate) fn pass_block() -> (usize, usize) {
    let (blk, groups) = (bid() as usize, FMX8_GROUPS as usize);
    (blk / groups, blk % groups)
}

/// Set up this wave of workgroup `grp` over `record`'s pass 1 (gate and up) or, with `is_down`,
/// pass 2, whose matrices have `total_rows` rows.
#[inline(always)]
pub(crate) unsafe fn setup_wave(
    record: *const u8,
    grp: usize,
    (total_rows, is_down): (usize, bool),
) -> WaveCtx {
    let wave_in_grp = tid() as usize / WAVE_USIZE;
    let lane = tid() as usize & (WAVE_USIZE - 1);
    let wave_idx = grp * FMX8_WAVES_PER_GROUP as usize + wave_in_grp;

    let hdr = record.cast::<u32>();
    let scales = record.add(*hdr.add(3) as usize);
    let pass_meta = record.add(*hdr.add(if is_down { 5 } else { 4 }) as usize);
    let streams = record.add(*hdr.add(6) as usize).cast::<u16>();

    let lut = build_lut_lds(
        pass_meta.cast::<u16>(),
        (
            FMX8_FREQ_OFFSET_BYTES as usize,
            FMX8_CDF_OFFSET_BYTES as usize,
        ),
        (FMX8_BITS, FMX8_BLOCK as usize),
    );
    let dec = WaveDecoder::load(pass_meta, (wave_idx, wave_in_grp, lane), (lut, streams));
    let total_w = FMX8_WAVES_PER_PASS as usize;
    let base = total_rows / total_w;
    let rem = total_rows % total_w;
    let row_start = wave_idx * base + wave_idx.min(rem);
    let row_count = base + usize::from(wave_idx < rem);
    WaveCtx {
        lane,
        scales,
        row_start,
        row_count,
        dec,
    }
}

/// This workgroup's expert and its wave context: `e_start + block / FMX8_GROUPS`.
#[inline(always)]
unsafe fn setup_expert(a: &MoeF4Situ, pass: (usize, bool)) -> (usize, WaveCtx) {
    let (i, grp) = pass_block();
    let e = a.range.span.e_start as usize + i;
    let record = (*a.range.descs.add(e)).gate_packed;
    (e, setup_wave(record, grp, pass))
}

/// Fused pass 1: decode interleaved `(gate, up)` weights on the fly from `FMX8` and compute
/// `situ_glu(g, u, b1, b2)` into `h[e * inter + j]`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gateup_mxfp8_rans_situ(a: MoeF4Situ) {
    let hidden = a.range.span.hidden as usize;
    let inter = a.range.span.inter as usize;
    let (e, mut ctx) = setup_expert(&a, (inter, false));
    let n_groups = hidden >> MXFP8_GROUP_SHIFT;
    let gate_scales = ctx.scales;
    let up_scales = ctx.scales.add(inter * n_groups);
    let x = RowsView {
        x: a.range.x,
        stride: hidden,
    };
    let b16 = (hidden / CHUNK16_STEP) * CHUNK16_STEP;
    let h_out = a.range.h.add(e * inter);

    let mut r = 0usize;
    while r < ctx.row_count {
        let j = ctx.row_start + r;
        let gs = gate_scales.add(j * n_groups);
        let us = up_scales.add(j * n_groups);
        let (mut acc_g, mut acc_u) = (0.0f32, 0.0f32);
        let mut step = 0usize;
        while step < b16 {
            let col = step + ctx.lane * 16;
            let xc = load_x16(x, col);
            let sg = e8m0f(*gs.add(col >> MXFP8_GROUP_SHIFT));
            let su = e8m0f(*us.add(col >> MXFP8_GROUP_SHIFT));
            acc_g = fmuladd(sg, ctx.dec.sum16(xc), acc_g);
            acc_u = fmuladd(su, ctx.dec.sum16(xc), acc_u);
            step += CHUNK16_STEP;
        }
        let mut step = b16;
        while step < hidden {
            let col = step + ctx.lane * 4;
            let xq = step_x4(x.x, step, ctx.lane);
            let sg = e8m0f(*gs.add(col >> MXFP8_GROUP_SHIFT));
            let su = e8m0f(*us.add(col >> MXFP8_GROUP_SHIFT));
            acc_g = fmuladd(sg, ctx.dec.sum4(xq), acc_g);
            acc_u = fmuladd(su, ctx.dec.sum4(xq), acc_u);
            step += DWORD_STEP;
        }
        let g = wave_sum(acc_g);
        let u = wave_sum(acc_u);
        if ctx.lane == 0 {
            *h_out.add(j) = situ_glu(g, u, a.b1, a.b2);
        }
        r += 1;
    }
}

/// Fused pass 2: decode `down` weights on the fly from `FMX8`, dot with `h[e * inter..]`,
/// apply routing weight `wexpert[e]` (skipping `w == 0`), and atomically add fixed-point
/// result into `acc[o]`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_down_mxfp8_rans_weighted(a: MoeF4Situ) {
    let hidden = a.range.span.hidden as usize;
    let inter = a.range.span.inter as usize;
    let (e, mut ctx) = setup_expert(&a, (hidden, true));
    let gu_scale_bytes = 2 * inter * (hidden >> MXFP8_GROUP_SHIFT);
    let down_scales = ctx.scales.add(gu_scale_bytes);
    let n_groups = inter >> MXFP8_GROUP_SHIFT;
    let he = RowsView {
        x: a.range.h.add(e * inter),
        stride: inter,
    };
    let contrib = routed(a.range.wexpert);
    let b16 = (inter / CHUNK16_STEP) * CHUNK16_STEP;

    let mut r = 0usize;
    while r < ctx.row_count {
        let o = ctx.row_start + r;
        let ds = down_scales.add(o * n_groups);
        let mut acc = 0.0f32;
        let mut step = 0usize;
        while step < b16 {
            let col = step + ctx.lane * 16;
            let hc = load_x16(he, col);
            let sd = e8m0f(*ds.add(col >> MXFP8_GROUP_SHIFT));
            acc = fmuladd(sd, ctx.dec.sum16(hc), acc);
            step += CHUNK16_STEP;
        }
        let mut step = b16;
        while step < inter {
            let col = step + ctx.lane * 4;
            let hq = step_x4(he.x, step, ctx.lane);
            let sd = e8m0f(*ds.add(col >> MXFP8_GROUP_SHIFT));
            acc = fmuladd(sd, ctx.dec.sum4(hq), acc);
            step += DWORD_STEP;
        }
        let dv = wave_sum(acc);
        if ctx.lane == 0
            && let Some(c) = contrib(e, dv)
        {
            acc_add(a.range.acc.add(o), moe_fixed(c));
        }
        r += 1;
    }
}
