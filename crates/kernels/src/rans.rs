//! `rans_decode` — Wave32 12-bit tiled rANS (`RAN3`) decode, one workgroup per tile.
//!
//! Every wave owns a contiguous run of 128-byte quads and decodes with its own 32-bit state,
//! sharing one 4096-entry LDS decode table built cooperatively by the workgroup. The four byte
//! steps per quad run with uniform control flow across the wave: `ballot(state < L)` is called
//! by every lane on every step, and only the (lane-uniform) stream offset moves by the popped
//! word count.

use core::arch::amdgpu::{ballot, mbcnt_lo};

use crate::gpu::{bid, lds, tid};
use crate::prelude::reduce::sync_threads;
use rivoli_abi::geom::{
    RANS_BLOCK, RANS_CDF_OFFSET_BYTES, RANS_FREQ_OFFSET_BYTES, RANS_L, RANS_M, RANS_QUAD_BYTES,
    RANS_RECORD_HEADER_BYTES, RANS_SYMS, RANS_TILE_BYTES, RANS_TILE_META_BYTES,
    RANS_WAVE_META_BYTES, RANS_WAVES_PER_TILE, WAVE,
};
use rivoli_abi::kernarg::RansDecode;

#[inline(always)]
unsafe fn load_cdf(s_freq: *mut u16, s_cdf: *mut u16, freqs: *const u16) {
    let mut i = tid() as usize;
    while i < RANS_SYMS as usize {
        *s_freq.add(i) = *freqs.add(i);
        i += RANS_BLOCK as usize;
    }
    sync_threads();
    if tid() == 0 {
        let mut acc = 0u32;
        let mut k = 0usize;
        while k < RANS_SYMS as usize {
            *s_cdf.add(k) = acc as u16;
            acc += u32::from(*s_freq.add(k));
            k += 1;
        }
        *s_cdf.add(RANS_SYMS as usize) = acc as u16;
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

/// Build the 4096-entry decode table (`sym | freq << 8 | (slot - cdf) << 20`) in LDS from the
/// tile's frequency table.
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
        *lut.add(slot) = (sym as u32) | ((f & (RANS_M - 1)) << 8) | (rem << 20);
        slot += RANS_BLOCK as usize;
    }
    sync_threads();
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rans_decode(a: RansDecode) {
    let tile = bid() as usize;
    build_lut(&a, tile);
    let lut = lds::<u8>().cast::<u32>();
    let base = a
        .src
        .add(RANS_RECORD_HEADER_BYTES as usize + tile * RANS_TILE_META_BYTES as usize);
    let wave = tid() as usize / WAVE as usize;
    let lane = tid() as usize % WAVE as usize;
    let wave_meta = base.add(RANS_SYMS as usize * 2 + wave * RANS_WAVE_META_BYTES as usize);
    let states = wave_meta.cast::<u32>();
    let mut state = *states.add(lane);
    let off = wave_meta.add(WAVE as usize * 4).cast::<u32>();
    let stream_off = *off as usize;
    let n_quads = *off.add(1) as usize;
    let streams = a
        .src
        .add(
            RANS_RECORD_HEADER_BYTES as usize
                + (a.n_tiles as usize) * RANS_TILE_META_BYTES as usize,
        )
        .cast::<u16>();
    let mut wp = stream_off;
    let tile_start = tile * RANS_TILE_BYTES as usize;
    let tile_len = (a.raw_len as usize - tile_start).min(RANS_TILE_BYTES as usize);
    let tile_quads = tile_len / RANS_QUAD_BYTES as usize;
    let base_q = tile_quads / RANS_WAVES_PER_TILE as usize;
    let rem_q = tile_quads % RANS_WAVES_PER_TILE as usize;
    let wave_start_q = wave * base_q + wave.min(rem_q);
    let dst = a
        .dst
        .cast::<u32>()
        .add(tile_start / 4 + wave_start_q * WAVE as usize);
    let mask_bits = RANS_M - 1;
    let mut q = 0usize;
    while q < n_quads {
        let mut word = 0u32;
        let mut b = 0u32;
        while b < 4 {
            let entry = *lut.add((state & mask_bits) as usize);
            word |= (entry & 0xFF) << (b * 8);
            let rf = (entry >> 8) & mask_bits;
            let f = if rf == 0 { RANS_M } else { rf };
            state = f * (state >> 12) + (entry >> 20);
            let need = state < RANS_L;
            let mask = ballot(need) as u32;
            if need {
                let rank = mbcnt_lo(mask, 0) as usize;
                state = (state << 16) | u32::from(*streams.add(wp + rank));
            }
            wp += mask.count_ones() as usize;
            b += 1;
        }
        *dst.add(q * WAVE as usize + lane) = word;
        q += 1;
    }
}
