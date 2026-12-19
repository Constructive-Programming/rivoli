//! Wave32 11-bit 4-state-ILP fused rANS codec (`FMX8`) for MXFP8 routed-expert blocks.
//!
//! Scales (`gate_scale`, `up_scale`, `down_scale`) are stored raw so every wave indexes its
//! row's ue8m0 scale directly. Weights (`gate`+`up` interleaved for pass 1, `down` for pass 2)
//! are partitioned across `FMX8_WAVES_PER_PASS = 128` independent waves (`32` workgroups ×
//! `4` waves/WG), encoded in exact `dot_mxfp8` consumption order (16-byte chunks then 4-byte
//! dwords) with 4 independent rANS states per lane so each step yields one `u32` weight quad.

use crate::quant::{mxfp8_expert_bytes, mxfp8_groups, mxfp8_slot_offsets};
use crate::rans::{
    FreqTable, RansSpec, build_lut_for, cdf_of_for, check_record_magic, encode_sym_for, le_u32,
    normalize_freqs_for, parallel_map, partition_range, push_aligned_stream,
};

const FMX8_SPEC: RansSpec = RansSpec { bits: FMX8_BITS };
use anyhow::{Context, Result, ensure};

/// Probability precision: `M = 2^11 = 2048` (9.2 KiB LDS -> 7 WGs/CU on `gfx1151`).
pub const FMX8_BITS: u32 = 11;
/// Frequency total.
pub const FMX8_M: u32 = 1 << FMX8_BITS;
/// Renormalisation lower bound (`1 << 16`, 16-bit stream words).
pub const FMX8_L: u32 = 1 << 16;
/// Record header magic (`b"FMX8"` little-endian).
pub const FMX8_MAGIC: u32 = 0x3858_4D46;
/// Workgroups per expert per pass.
pub const FMX8_GROUPS: usize = 32;
/// Waves per workgroup.
pub const FMX8_WAVES_PER_GROUP: usize = 4;
/// Total independent waves per pass per expert (`128`).
pub const FMX8_WAVES_PER_PASS: usize = FMX8_GROUPS * FMX8_WAVES_PER_GROUP;
/// Independent rANS states per lane (`4` -> one `u32` quad per step).
pub const FMX8_STATES_PER_LANE: usize = 4;
/// Fixed record header bytes (8 `u32` fields).
pub const FMX8_HEADER_BYTES: usize = 32;
/// Per-wave metadata bytes: `4 * 32 * 4` init states + `4` stream_off.
pub const FMX8_WAVE_META_BYTES: usize = FMX8_STATES_PER_LANE * LANES * 4 + 4;
/// Per-pass metadata bytes: `freqs[256]` (`512` B) + `128 * 516` wave metas.
pub const FMX8_PASS_META_BYTES: usize = 512 + FMX8_WAVES_PER_PASS * FMX8_WAVE_META_BYTES;

const LANES: usize = 32;
const CHUNK16_STEP: usize = LANES * 16;
const DWORD_STEP: usize = LANES * 4;
/// Tail padding in `u16` words so a wave's last 512-byte prefetch stays in bounds.
const STREAM_TAIL_PAD_U16S: usize = 256;

type QuadStep = [[u8; 4]; LANES];
type WaveStates = [[u32; LANES]; FMX8_STATES_PER_LANE];

/// Row partition `(start, count)` for wave `w` of `FMX8_WAVES_PER_PASS` over `total_rows`.
#[inline]
pub fn wave_row_range(total_rows: usize, w: usize) -> (usize, usize) {
    partition_range(total_rows, FMX8_WAVES_PER_PASS, w)
}

struct WaveEncoded {
    init_states: WaveStates,
    stream: Vec<u16>,
}

struct PassEncoded {
    freqs: [u16; 256],
    waves: Vec<WaveEncoded>,
}

fn visit_chunk16_steps(b16: usize, n_mats: usize, f: &mut impl FnMut(usize, [usize; LANES])) {
    let mut step = 0usize;
    while step < b16 {
        for m in 0..n_mats {
            for q in 0..4 {
                f(m, std::array::from_fn(|lane| step + lane * 16 + q * 4));
            }
        }
        step += CHUNK16_STEP;
    }
}

/// Visit every `(matrix_idx, lane_cols)` quad step of a `dim`-column row in `dot_mxfp8` order:
/// 16-byte chunks first (4 quads per matrix), then 4-byte dwords (1 quad per matrix).
fn visit_row_steps(dim: usize, n_mats: usize, mut f: impl FnMut(usize, [usize; LANES])) {
    let b16 = (dim / CHUNK16_STEP) * CHUNK16_STEP;
    visit_chunk16_steps(b16, n_mats, &mut f);
    let mut step = b16;
    while step < dim {
        for m in 0..n_mats {
            f(m, std::array::from_fn(|lane| step + lane * 4));
        }
        step += DWORD_STEP;
    }
}

fn collect_rows_quads(mats: &[&[u8]], dim: usize, out: &mut Vec<QuadStep>) {
    visit_row_steps(dim, mats.len(), |m, cols| {
        let row = mats[m];
        let step_q = std::array::from_fn(|lane| {
            let c = cols[lane];
            [row[c], row[c + 1], row[c + 2], row[c + 3]]
        });
        out.push(step_q);
    });
}

fn scatter_rows_quads(mats: &mut [&mut [u8]], dim: usize, quads: &[QuadStep], cursor: &mut usize) {
    visit_row_steps(dim, mats.len(), |m, cols| {
        let step_q = &quads[*cursor];
        *cursor += 1;
        let row = &mut mats[m];
        for (lane, bytes) in step_q.iter().enumerate() {
            let c = cols[lane];
            row[c..c + 4].copy_from_slice(bytes);
        }
    });
}

fn encode_wave_quads(quads: &[QuadStep], table: &FreqTable) -> WaveEncoded {
    let mut states = [[FMX8_L; LANES]; FMX8_STATES_PER_LANE];
    let mut stream: Vec<u16> = Vec::with_capacity(quads.len() * LANES * 2);
    for q in quads.iter().rev() {
        for (st, st_lanes) in states.iter_mut().enumerate().rev() {
            for (lane, state) in st_lanes.iter_mut().enumerate().rev() {
                encode_sym_for(state, q[lane][st], (table, FMX8_SPEC), &mut stream);
            }
        }
    }
    stream.reverse();
    WaveEncoded {
        init_states: states,
        stream,
    }
}

fn encode_pass(
    slices: &[&[u8]],
    total_rows: usize,
    build_wave: impl Fn(usize, usize) -> Vec<QuadStep> + Sync,
) -> Result<PassEncoded> {
    let freqs = normalize_freqs_for(slices, FMX8_SPEC);
    let table = FreqTable {
        freqs,
        cdf: cdf_of_for(&freqs, FMX8_SPEC)?,
    };
    let waves = parallel_map(FMX8_WAVES_PER_PASS, |w| {
        let (s, c) = wave_row_range(total_rows, w);
        Ok(encode_wave_quads(&build_wave(s, c), &table))
    })?;
    Ok(PassEncoded { freqs, waves })
}

/// Encode one raw `.mxfp8` expert block (`expert_in`, `moe_inter`) into a fused `FMX8` record.
///
/// Requires `expert_in` and `moe_inter` to be nonzero multiples of `128` (`DWORD_STEP`).
pub fn encode_mxfp8_expert(raw: &[u8], expert_in: usize, moe_inter: usize) -> Result<Vec<u8>> {
    ensure!(
        expert_in > 0 && moe_inter > 0,
        "FMX8 requires nonzero dims ({expert_in}, {moe_inter})"
    );
    ensure!(
        expert_in.is_multiple_of(DWORD_STEP) && moe_inter.is_multiple_of(DWORD_STEP),
        "FMX8 requires dims ({expert_in}, {moe_inter}) to be multiples of {DWORD_STEP}"
    );
    let expected = mxfp8_expert_bytes(expert_in, moe_inter);
    ensure!(
        raw.len() == expected,
        "FMX8 raw expert length {} != expected {expected}",
        raw.len()
    );
    let off = mxfp8_slot_offsets(expert_in, moe_inter);
    let gp = moe_inter * expert_in;
    let gs = moe_inter * mxfp8_groups(expert_in);
    let dp = expert_in * moe_inter;
    let ds = expert_in * mxfp8_groups(moe_inter);
    let gate_w = &raw[off[0]..off[0] + gp];
    let gate_s = &raw[off[1]..off[1] + gs];
    let up_w = &raw[off[2]..off[2] + gp];
    let up_s = &raw[off[3]..off[3] + gs];
    let down_w = &raw[off[4]..off[4] + dp];
    let down_s = &raw[off[5]..off[5] + ds];

    let gu = encode_pass(&[gate_w, up_w], moe_inter, |row_start, row_count| {
        let mut quads = Vec::with_capacity(row_count * (expert_in / DWORD_STEP) * 2);
        for j in row_start..row_start + row_count {
            let g_row = &gate_w[j * expert_in..(j + 1) * expert_in];
            let u_row = &up_w[j * expert_in..(j + 1) * expert_in];
            collect_rows_quads(&[g_row, u_row], expert_in, &mut quads);
        }
        quads
    })?;
    let dn = encode_pass(&[down_w], expert_in, |row_start, row_count| {
        let mut quads = Vec::with_capacity(row_count * (moe_inter / DWORD_STEP));
        for o in row_start..row_start + row_count {
            let d_row = &down_w[o * moe_inter..(o + 1) * moe_inter];
            collect_rows_quads(&[d_row], moe_inter, &mut quads);
        }
        quads
    })?;

    serialize_fmx8((expert_in, moe_inter), [gate_s, up_s, down_s], gu, dn)
}

fn serialize_fmx8(
    (expert_in, moe_inter): (usize, usize),
    scales: [&[u8]; 3],
    gu: PassEncoded,
    dn: PassEncoded,
) -> Result<Vec<u8>> {
    let [gate_s, up_s, down_s] = scales;
    let scales_off = FMX8_HEADER_BYTES;
    let scales_len = gate_s.len() + up_s.len() + down_s.len();
    let scales_pad = (4 - (scales_len % 4)) % 4;
    let gu_meta_off = scales_off + scales_len + scales_pad;
    let dn_meta_off = gu_meta_off + FMX8_PASS_META_BYTES;
    let stream_raw = dn_meta_off + FMX8_PASS_META_BYTES;
    let stream_pre_pad = (16 - (stream_raw % 16)) % 16;
    let stream_off = stream_raw + stream_pre_pad;

    let mut stream: Vec<u16> = Vec::new();
    let gu_offs = gu
        .waves
        .iter()
        .map(|w| push_aligned_stream(&mut stream, &w.stream))
        .collect::<Result<Vec<_>>>()?;
    let dn_offs = dn
        .waves
        .iter()
        .map(|w| push_aligned_stream(&mut stream, &w.stream))
        .collect::<Result<Vec<_>>>()?;
    stream.resize(stream.len() + STREAM_TAIL_PAD_U16S, 0);
    let stream_pad = (16 - ((stream.len() * 2) % 16)) % 16;
    let mut out = Vec::with_capacity(stream_off + stream.len() * 2 + stream_pad);
    let hdr = [
        FMX8_MAGIC,
        u32::try_from(expert_in).context("expert_in exceeds u32")?,
        u32::try_from(moe_inter).context("moe_inter exceeds u32")?,
        u32::try_from(scales_off).context("scales_off exceeds u32")?,
        u32::try_from(gu_meta_off).context("gu_meta_off exceeds u32")?,
        u32::try_from(dn_meta_off).context("dn_meta_off exceeds u32")?,
        u32::try_from(stream_off).context("stream_off exceeds u32")?,
        0u32,
    ];
    for h in hdr {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out.extend_from_slice(gate_s);
    out.extend_from_slice(up_s);
    out.extend_from_slice(down_s);
    out.resize(out.len() + scales_pad, 0);
    write_pass_meta(&mut out, &gu, &gu_offs);
    write_pass_meta(&mut out, &dn, &dn_offs);
    out.resize(out.len() + stream_pre_pad, 0);
    for w in &stream {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.resize(out.len() + stream_pad, 0);
    Ok(out)
}

fn write_pass_meta(out: &mut Vec<u8>, pass: &PassEncoded, offs: &[u32]) {
    for f in pass.freqs {
        out.extend_from_slice(&f.to_le_bytes());
    }
    for (w, &off) in pass.waves.iter().zip(offs) {
        for st_lanes in &w.init_states {
            for s in st_lanes {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out.extend_from_slice(&off.to_le_bytes());
    }
}

fn renorm_lanes(st_lanes: &mut [u32; LANES], stream: &[u8], wp: &mut usize) -> Result<()> {
    let words = stream.len() / 2;
    for state in st_lanes.iter_mut() {
        if *state < FMX8_L {
            ensure!(*wp < words, "FMX8 stream underflow at word {}", *wp);
            let w16 = u16::from_le_bytes([stream[*wp * 2], stream[*wp * 2 + 1]]);
            *state = (*state << 16) | u32::from(w16);
            *wp += 1;
        }
    }
    Ok(())
}

fn decode_quad_step(
    lut: &[u32],
    states: &mut WaveStates,
    stream: &[u8],
    wp: &mut usize,
) -> Result<QuadStep> {
    let mask = FMX8_M - 1;
    let mut out = [[0u8; 4]; LANES];
    for (st, st_lanes) in states.iter_mut().enumerate() {
        for (lane, state) in st_lanes.iter_mut().enumerate() {
            let entry = lut[(*state & mask) as usize];
            out[lane][st] = (entry & 0xFF) as u8;
            let rf = (entry >> 8) & mask;
            let f = if rf == 0 { FMX8_M } else { rf };
            *state = f * (*state >> FMX8_BITS) + (entry >> 19);
        }
        renorm_lanes(st_lanes, stream, wp)?;
    }
    Ok(out)
}

fn parse_wave_meta(wm: &[u8], words: usize) -> Result<(WaveStates, usize)> {
    let mut states = [[0u32; LANES]; FMX8_STATES_PER_LANE];
    for (st, st_lanes) in states.iter_mut().enumerate() {
        for (lane, slot) in st_lanes.iter_mut().enumerate() {
            let s = le_u32(wm, (st * LANES + lane) * 4)?;
            ensure!(s >= FMX8_L, "FMX8 init state {s} < {FMX8_L}");
            *slot = s;
        }
    }
    let wp = usize::try_from(le_u32(wm, FMX8_STATES_PER_LANE * LANES * 4)?)
        .context("FMX8 stream_off exceeds usize")?;
    ensure!(wp <= words, "FMX8 stream_off {wp} past {words} words");
    Ok((states, wp))
}

fn check_final_states(w: usize, states: &WaveStates) -> Result<()> {
    for (st, st_lanes) in states.iter().enumerate() {
        for (lane, &s) in st_lanes.iter().enumerate() {
            ensure!(
                s == FMX8_L,
                "FMX8 wave {w} st {st} lane {lane}: final state {s} != {FMX8_L}"
            );
        }
    }
    Ok(())
}

fn decode_pass_waves(
    (meta, stream): (&[u8], &[u8]),
    (total_rows, quads_per_row): (usize, usize),
    mut scatter: impl FnMut(usize, usize, &[QuadStep]),
) -> Result<()> {
    let lut = build_lut_for(meta, FMX8_SPEC)?;
    for w in 0..FMX8_WAVES_PER_PASS {
        let wm = &meta[512 + w * FMX8_WAVE_META_BYTES..512 + (w + 1) * FMX8_WAVE_META_BYTES];
        let (mut states, mut wp) = parse_wave_meta(wm, stream.len() / 2)?;
        let (row_start, row_count) = wave_row_range(total_rows, w);
        let mut quads = Vec::with_capacity(row_count * quads_per_row);
        for _ in 0..row_count * quads_per_row {
            quads.push(decode_quad_step(&lut, &mut states, stream, &mut wp)?);
        }
        check_final_states(w, &states)?;
        scatter(row_start, row_count, &quads);
    }
    Ok(())
}

/// Decode an `FMX8` record back into a raw `.mxfp8` expert block (CPU reference + verification).
pub fn decode_mxfp8_expert_into(record: &[u8], dst: &mut [u8]) -> Result<()> {
    check_record_magic(record, FMX8_HEADER_BYTES, FMX8_MAGIC)?;
    let expert_in = usize::try_from(le_u32(record, 4)?)?;
    let moe_inter = usize::try_from(le_u32(record, 8)?)?;
    let scales_off = usize::try_from(le_u32(record, 12)?)?;
    let gu_meta_off = usize::try_from(le_u32(record, 16)?)?;
    let dn_meta_off = usize::try_from(le_u32(record, 20)?)?;
    let stream_off = usize::try_from(le_u32(record, 24)?)?;
    ensure!(le_u32(record, 28)? == 0, "FMX8 reserved header must be 0");
    ensure!(
        dst.len() == mxfp8_expert_bytes(expert_in, moe_inter),
        "FMX8 dst len {} != expected {}",
        dst.len(),
        mxfp8_expert_bytes(expert_in, moe_inter)
    );
    ensure!(
        stream_off <= record.len()
            && gu_meta_off + FMX8_PASS_META_BYTES <= record.len()
            && dn_meta_off + FMX8_PASS_META_BYTES <= record.len(),
        "FMX8 section offsets out of bounds"
    );

    let off = mxfp8_slot_offsets(expert_in, moe_inter);
    let gs = moe_inter * mxfp8_groups(expert_in);
    let dp = expert_in * moe_inter;
    let ds = expert_in * mxfp8_groups(moe_inter);
    let scales_len = gs + gs + ds;
    ensure!(
        scales_off + scales_len <= record.len(),
        "FMX8 scales section out of bounds"
    );
    dst[off[1]..off[1] + gs].copy_from_slice(&record[scales_off..scales_off + gs]);
    dst[off[3]..off[3] + gs].copy_from_slice(&record[scales_off + gs..scales_off + 2 * gs]);
    dst[off[5]..off[5] + ds].copy_from_slice(&record[scales_off + 2 * gs..scales_off + scales_len]);

    let stream = &record[stream_off..];
    let gu_meta = &record[gu_meta_off..gu_meta_off + FMX8_PASS_META_BYTES];
    decode_pass_waves(
        (gu_meta, stream),
        (moe_inter, (expert_in / DWORD_STEP) * 2),
        |row_start, row_count, quads| {
            let mut cur = 0usize;
            for j in row_start..row_start + row_count {
                let (first, second) = dst.split_at_mut(off[2]);
                let g_row = &mut first[off[0] + j * expert_in..off[0] + (j + 1) * expert_in];
                let u_row = &mut second[j * expert_in..(j + 1) * expert_in];
                scatter_rows_quads(&mut [g_row, u_row], expert_in, quads, &mut cur);
            }
        },
    )?;

    let dn_meta = &record[dn_meta_off..dn_meta_off + FMX8_PASS_META_BYTES];
    let down_w = &mut dst[off[4]..off[4] + dp];
    decode_pass_waves(
        (dn_meta, stream),
        (expert_in, moe_inter / DWORD_STEP),
        |row_start, row_count, quads| {
            let mut cur = 0usize;
            for o in row_start..row_start + row_count {
                let d_row = &mut down_w[o * moe_inter..(o + 1) * moe_inter];
                scatter_rows_quads(&mut [d_row], moe_inter, quads, &mut cur);
            }
        },
    )?;
    Ok(())
}

/// A synthetic MXFP8 expert block for the codec tests: LCG bytes masked to the low six bits,
/// so the rANS stage has something to compress.
#[cfg(test)]
pub(crate) fn test_expert(expert_in: usize, moe_inter: usize) -> Vec<u8> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..mxfp8_expert_bytes(expert_in, moe_inter))
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 56) as u8) & 0x3F
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn fmx8_round_trips_small_expert_bit_exact() {
        let (expert_in, moe_inter) = (1024, 512);
        let raw = test_expert(expert_in, moe_inter);
        let raw_len = raw.len();
        let enc = encode_mxfp8_expert(&raw, expert_in, moe_inter).unwrap();
        assert!(
            enc.len() < raw.len(),
            "expected compression: {} vs {}",
            enc.len(),
            raw.len()
        );
        let mut dec = vec![0u8; raw_len];
        decode_mxfp8_expert_into(&enc, &mut dec).unwrap();
        assert_eq!(dec, raw);
    }
}
