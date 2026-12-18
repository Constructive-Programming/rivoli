//! `rans_decode` — Wave32 11-bit 4×-ILP tiled rANS (`RAN4`) decode, one workgroup per tile.
//!
//! Each lane maintains four independent 32-bit rANS states (`s0..s3`), issuing all four LDS
//! table lookups back-to-back to hide LDS latency, updating all four states, and reading
//! renormalisation `u16` words from a per-wave 512-word (1 KiB) LDS ring buffer refilled in
//! coalesced 512-byte (`[u32; 4]`/lane) global loads.

use core::arch::amdgpu::{ballot, mbcnt_lo};

use crate::gpu::{bid, lds, tid};
use crate::prelude::reduce::sync_threads;
use rivoli_abi::geom::{
    RANS_BITS, RANS_BLOCK, RANS_CDF_OFFSET_BYTES, RANS_FREQ_OFFSET_BYTES, RANS_L, RANS_M,
    RANS_QUAD_BYTES, RANS_RECORD_HEADER_BYTES, RANS_STAGE_OFFSET_BYTES, RANS_STATES_PER_LANE,
    RANS_SYMS, RANS_TILE_BYTES, RANS_TILE_META_BYTES, RANS_WAVE_META_BYTES, RANS_WAVE_STAGE_U16S,
    RANS_WAVES_PER_TILE, WAVE,
};
use rivoli_abi::kernarg::RansDecode;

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
unsafe fn load_cdf(s_freq: *mut u16, s_cdf: *mut u16, freqs: *const u16) {
    let t = tid() as usize;
    let mut i = t;
    while i < RANS_SYMS as usize {
        *s_freq.add(i) = *freqs.add(i);
        i += RANS_BLOCK as usize;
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
unsafe fn find_sym(s_cdf: *const u16, slot: usize) -> usize {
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
    load_cdf(s_freq, s_cdf, meta.cast::<u16>());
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

#[inline(always)]
fn readfirstlane(v: u32) -> u32 {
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
        *dst = (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24);
        dst = dst.add(WAVE as usize);
        s[0] = step_state(s[0], e0);
        s[1] = step_state(s[1], e1);
        s[2] = step_state(s[2], e2);
        s[3] = step_state(s[3], e3);
        ring.renorm_four(&mut s, lane);
        q += 1;
    }
}
