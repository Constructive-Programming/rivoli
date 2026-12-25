//! The core of the fused 11-bit 4-state rANS records (`FMX8`, `FFP8`): a routed expert's two
//! passes, each cut into [`WAVES_PER_PASS`] independent waves, with the scales stored raw.
//!
//! A record is: eight `u32` header words (magic, dims, four section offsets, a zero), the three
//! scale runs in gate, up, down order padded to 4 bytes, the gate+up pass metadata, the down pass
//! metadata, and from the next 16-byte boundary the shared `u16` stream with its tail padding.
//! A codec is a [`Fused`]: its magic, its raw slot and the order its dot reads a row in.

use crate::rans::{
    FreqTable, RansSpec, build_lut_for, cdf_of_for, check_record_magic, encode_sym_for, le_u32,
    normalize_freqs_for, parallel_map, partition_range, push_aligned_stream,
};
use anyhow::{Context, Result, bail, ensure};

const SPEC: RansSpec = RansSpec { bits: 11 };
const M: u32 = SPEC.m();
/// Renormalisation lower bound (`1 << 16`, 16-bit stream words).
const L: u32 = 1 << 16;
pub(crate) const HEADER_BYTES: usize = 32;
const WAVES_PER_PASS: usize = 128;
const STATES_PER_LANE: usize = 4;
const LANES: usize = 32;
const FREQS_BYTES: usize = 512;
/// Per-wave metadata: `4 * 32 * 4` init states + `4` stream offset.
const WAVE_META_BYTES: usize = STATES_PER_LANE * LANES * 4 + 4;
const PASS_META_BYTES: usize = FREQS_BYTES + WAVES_PER_PASS * WAVE_META_BYTES;
const CHUNK16_STEP: usize = LANES * 16;
const DWORD_STEP: usize = LANES * 4;
/// Tail padding in `u16` words so a wave's last 512-byte prefetch stays in bounds.
const STREAM_TAIL_PAD_U16S: usize = 256;
/// Largest dim a header may claim: keeps every size computed from it far from overflow.
const MAX_DIM: usize = 1 << 20;

type QuadStep = [[u8; 4]; LANES];
type WaveStates = [[u32; LANES]; STATES_PER_LANE];

/// Row partition `(start, count)` for wave `w` of the 128 waves of a pass over `total_rows`.
#[inline]
pub fn wave_row_range(total_rows: usize, w: usize) -> (usize, usize) {
    partition_range(total_rows, WAVES_PER_PASS, w)
}

/// The raw slot a record decodes to.
pub(crate) struct Slot {
    pub(crate) bytes: usize,
    /// `[gate, gate scale, up, up scale, down, down scale]`, gate's weights below up's.
    pub(crate) off: [usize; 6],
    /// Bytes of the gate, up and down scale runs.
    pub(crate) scale_len: [usize; 3],
}

/// One fused codec.
pub(crate) struct Fused {
    pub(crate) name: &'static str,
    pub(crate) magic: u32,
    /// Whether a row is read as 16-byte chunks first (four quads a matrix) or dwords only.
    pub(crate) chunked: bool,
    pub(crate) slot: fn(usize, usize) -> Slot,
    /// Weight bytes the codec's decoders do not reproduce; a matrix holding one is refused.
    pub(crate) refused: &'static [u8],
}

/// Where each section of a record starts.
struct Sections {
    gu_meta: usize,
    dn_meta: usize,
    stream: usize,
}

impl Sections {
    fn of(slot: &Slot) -> Self {
        let scales: usize = slot.scale_len.iter().sum();
        let gu_meta = HEADER_BYTES + scales.next_multiple_of(4);
        let dn_meta = gu_meta + PASS_META_BYTES;
        Self {
            gu_meta,
            dn_meta,
            stream: (dn_meta + PASS_META_BYTES).next_multiple_of(16),
        }
    }

    /// Header words 3..8.
    fn header_words(&self) -> [usize; 5] {
        [HEADER_BYTES, self.gu_meta, self.dn_meta, self.stream, 0]
    }
}

/// One pass: `rows` rows of `row_len` bytes, the `mats` matrices' quads interleaved per step.
#[derive(Clone, Copy)]
struct Pass {
    rows: usize,
    row_len: usize,
    mats: usize,
    chunked: bool,
}

impl Pass {
    fn quads_per_row(self) -> usize {
        self.row_len / DWORD_STEP * self.mats
    }

    /// Visit every `(matrix_idx, lane_cols)` quad step of a row in the dot's consumption order:
    /// 16-byte chunks first when chunked (4 quads per matrix), then dwords (1 quad per matrix).
    fn visit_row_steps(self, mut f: impl FnMut(usize, [usize; LANES])) {
        let b16 = if self.chunked {
            (self.row_len / CHUNK16_STEP) * CHUNK16_STEP
        } else {
            0
        };
        visit_chunk16_steps(b16, self.mats, &mut f);
        let mut step = b16;
        while step < self.row_len {
            for m in 0..self.mats {
                f(m, std::array::from_fn(|lane| step + lane * 4));
            }
            step += DWORD_STEP;
        }
    }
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

struct WaveEncoded {
    init_states: WaveStates,
    stream: Vec<u16>,
}

struct PassEncoded {
    freqs: [u16; 256],
    waves: Vec<WaveEncoded>,
}

/// The quads of rows `start..start + count` of the pass's matrices `mats`.
fn collect_quads(mats: &[&[u8]], pass: Pass, (start, count): (usize, usize)) -> Vec<QuadStep> {
    let mut out = Vec::with_capacity(count * pass.quads_per_row());
    for r in start..start + count {
        pass.visit_row_steps(|m, cols| {
            let row = &mats[m][r * pass.row_len..(r + 1) * pass.row_len];
            out.push(std::array::from_fn(|lane| {
                let c = cols[lane];
                [row[c], row[c + 1], row[c + 2], row[c + 3]]
            }));
        });
    }
    out
}

fn encode_wave_quads(quads: &[QuadStep], table: &FreqTable) -> WaveEncoded {
    let mut states = [[L; LANES]; STATES_PER_LANE];
    let mut stream: Vec<u16> = Vec::with_capacity(quads.len() * LANES * 2);
    for q in quads.iter().rev() {
        for (st, st_lanes) in states.iter_mut().enumerate().rev() {
            for (lane, state) in st_lanes.iter_mut().enumerate().rev() {
                encode_sym_for(state, q[lane][st], (table, SPEC), &mut stream);
            }
        }
    }
    stream.reverse();
    WaveEncoded {
        init_states: states,
        stream,
    }
}

fn encode_pass(codec: &Fused, mats: &[&[u8]], pass: Pass) -> Result<PassEncoded> {
    let freqs = normalize_freqs_for(mats, SPEC);
    // A byte has a nonzero frequency exactly when the matrices hold it.
    if let Some(&byte) = codec.refused.iter().find(|&&b| freqs[usize::from(b)] != 0) {
        bail!("{} cannot carry weight byte {byte:#04x}", codec.name);
    }
    let table = FreqTable {
        freqs,
        cdf: cdf_of_for(&freqs, SPEC)?,
    };
    let waves = parallel_map(WAVES_PER_PASS, |w| {
        let quads = collect_quads(mats, pass, wave_row_range(pass.rows, w));
        Ok(encode_wave_quads(&quads, &table))
    })?;
    Ok(PassEncoded { freqs, waves })
}

/// The expert's two passes over the slot's matrices: gate+up, then down.
fn passes(codec: &Fused, (expert_in, moe_inter): (usize, usize)) -> [Pass; 2] {
    let chunked = codec.chunked;
    [
        Pass {
            rows: moe_inter,
            row_len: expert_in,
            mats: 2,
            chunked,
        },
        Pass {
            rows: expert_in,
            row_len: moe_inter,
            mats: 1,
            chunked,
        },
    ]
}

fn check_dims(codec: &Fused, (expert_in, moe_inter): (usize, usize)) -> Result<()> {
    let ok = |d: usize| d > 0 && d <= MAX_DIM && d.is_multiple_of(DWORD_STEP);
    ensure!(
        ok(expert_in) && ok(moe_inter),
        "{} requires dims ({expert_in}, {moe_inter}) to be nonzero multiples of {DWORD_STEP} \
         no larger than {MAX_DIM}",
        codec.name
    );
    Ok(())
}

/// Every byte of the slot outside its six runs must be zero: the record does not carry it.
fn check_padding(codec: &Fused, raw: &[u8], (slot, weight): (&Slot, usize)) -> Result<()> {
    let [gs, us, ds] = slot.scale_len;
    let lens = [weight, gs, weight, us, weight, ds];
    let mut runs: [(usize, usize); 6] = std::array::from_fn(|i| (slot.off[i], lens[i]));
    runs.sort_unstable();
    let mut at = 0;
    for (start, len) in runs.into_iter().chain([(slot.bytes, 0)]) {
        ensure!(
            raw[at..start].iter().all(|&b| b == 0),
            "{} raw slot has nonzero padding in {at}..{start}",
            codec.name
        );
        at = start + len;
    }
    Ok(())
}

/// Encode one raw expert slot of dims `(expert_in, moe_inter)` into the codec's record.
pub(crate) fn encode(codec: &Fused, raw: &[u8], dims: (usize, usize)) -> Result<Vec<u8>> {
    check_dims(codec, dims)?;
    let slot = (codec.slot)(dims.0, dims.1);
    ensure!(
        raw.len() == slot.bytes,
        "{} raw expert length {} != expected {}",
        codec.name,
        raw.len(),
        slot.bytes
    );
    let weight = dims.0 * dims.1;
    check_padding(codec, raw, (&slot, weight))?;
    let mat = |i: usize| &raw[slot.off[i]..slot.off[i] + weight];
    let [gu_pass, dn_pass] = passes(codec, dims);
    let gu = encode_pass(codec, &[mat(0), mat(2)], gu_pass)?;
    let dn = encode_pass(codec, &[mat(4)], dn_pass)?;
    serialize(codec, dims, (raw, &slot), [gu, dn])
}

fn serialize(
    codec: &Fused,
    (expert_in, moe_inter): (usize, usize),
    (raw, slot): (&[u8], &Slot),
    passes: [PassEncoded; 2],
) -> Result<Vec<u8>> {
    let sections = Sections::of(slot);
    let mut stream: Vec<u16> = Vec::new();
    let offs = passes
        .iter()
        .flat_map(|p| &p.waves)
        .map(|w| push_aligned_stream(&mut stream, &w.stream))
        .collect::<Result<Vec<_>>>()?;
    stream.resize(stream.len() + STREAM_TAIL_PAD_U16S, 0);
    let total = sections.stream + (stream.len() * 2).next_multiple_of(16);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&codec.magic.to_le_bytes());
    for h in [expert_in, moe_inter]
        .into_iter()
        .chain(sections.header_words())
    {
        let word = u32::try_from(h).context("rANS header word exceeds u32")?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    for (i, &len) in slot.scale_len.iter().enumerate() {
        let at = slot.off[2 * i + 1];
        out.extend_from_slice(&raw[at..at + len]);
    }
    out.resize(sections.gu_meta, 0);
    for (pass, offs) in passes.iter().zip(offs.chunks(WAVES_PER_PASS)) {
        write_pass_meta(&mut out, pass, offs);
    }
    out.resize(sections.stream, 0);
    for w in &stream {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.resize(total, 0);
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
        if *state < L {
            ensure!(*wp < words, "rANS stream underflow at word {}", *wp);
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
    let mask = M - 1;
    let mut out = [[0u8; 4]; LANES];
    for (st, st_lanes) in states.iter_mut().enumerate() {
        for (lane, state) in st_lanes.iter_mut().enumerate() {
            let entry = lut[(*state & mask) as usize];
            out[lane][st] = (entry & 0xFF) as u8;
            let rf = (entry >> 8) & mask;
            let f = if rf == 0 { M } else { rf };
            *state = f * (*state >> SPEC.bits) + (entry >> (8 + SPEC.bits));
        }
        renorm_lanes(st_lanes, stream, wp)?;
    }
    Ok(out)
}

fn parse_wave_meta(wm: &[u8], words: usize) -> Result<(WaveStates, usize)> {
    let mut states = [[0u32; LANES]; STATES_PER_LANE];
    for (st, st_lanes) in states.iter_mut().enumerate() {
        for (lane, slot) in st_lanes.iter_mut().enumerate() {
            let s = le_u32(wm, (st * LANES + lane) * 4)?;
            ensure!(s >= L, "rANS init state {s} < {L}");
            *slot = s;
        }
    }
    let wp = usize::try_from(le_u32(wm, STATES_PER_LANE * LANES * 4)?)
        .context("rANS stream_off exceeds usize")?;
    ensure!(wp <= words, "rANS stream_off {wp} past {words} words");
    Ok((states, wp))
}

/// Decode one wave's `n` quads; returns them and the stream word the wave ended at.
fn decode_wave(
    lut: &[u32],
    (wm, stream): (&[u8], &[u8]),
    n: usize,
) -> Result<(Vec<QuadStep>, usize)> {
    let (mut states, mut wp) = parse_wave_meta(wm, stream.len() / 2)?;
    let mut quads = Vec::with_capacity(n);
    for _ in 0..n {
        quads.push(decode_quad_step(lut, &mut states, stream, &mut wp)?);
    }
    ensure!(
        states == [[L; LANES]; STATES_PER_LANE],
        "rANS final states differ from {L}"
    );
    Ok((quads, wp))
}

/// Decode a pass, handing `scatter` each quad with its `(row, matrix, lane_cols)`; returns the
/// highest stream word any of its waves ended at.
fn decode_pass(
    (meta, stream): (&[u8], &[u8]),
    pass: Pass,
    mut scatter: impl FnMut(&QuadStep, (usize, usize), [usize; LANES]),
) -> Result<usize> {
    let lut = build_lut_for(meta, SPEC)?;
    let mut end = 0;
    for (w, wm) in meta[FREQS_BYTES..]
        .chunks_exact(WAVE_META_BYTES)
        .enumerate()
    {
        let (start, count) = wave_row_range(pass.rows, w);
        let (quads, wp) = decode_wave(&lut, (wm, stream), count * pass.quads_per_row())
            .with_context(|| format!("wave {w}"))?;
        end = end.max(wp);
        let mut next = quads.iter();
        for r in start..start + count {
            pass.visit_row_steps(|m, cols| {
                if let Some(quad) = next.next() {
                    scatter(quad, (r, m), cols);
                }
            });
        }
    }
    Ok(end)
}

fn put_quad(row: &mut [u8], quad: &QuadStep, cols: [usize; LANES]) {
    for (bytes, c) in quad.iter().zip(cols) {
        row[c..c + 4].copy_from_slice(bytes);
    }
}

/// The record's dims and slot, every header word checked against them.
fn parse_header(codec: &Fused, record: &[u8]) -> Result<((usize, usize), Slot, Sections)> {
    check_record_magic(record, HEADER_BYTES, codec.magic)?;
    let word = |i: usize| -> Result<usize> { Ok(usize::try_from(le_u32(record, 4 * i)?)?) };
    let dims = (word(1)?, word(2)?);
    check_dims(codec, dims)?;
    let slot = (codec.slot)(dims.0, dims.1);
    let sections = Sections::of(&slot);
    for (i, want) in sections.header_words().into_iter().enumerate() {
        let got = word(3 + i)?;
        ensure!(
            got == want,
            "{} header word {} is {got}, expected {want}",
            codec.name,
            3 + i
        );
    }
    ensure!(
        record.len() >= sections.stream,
        "{} record {} bytes shorter than its {} bytes of header, scales and metadata",
        codec.name,
        record.len(),
        sections.stream
    );
    Ok((dims, slot, sections))
}

/// Decode a record back into its raw slot (CPU reference and verification); `dst`'s padding
/// comes out zero.
pub(crate) fn decode(codec: &Fused, record: &[u8], dst: &mut [u8]) -> Result<()> {
    let (dims, slot, sections) = parse_header(codec, record)?;
    ensure!(
        dst.len() == slot.bytes,
        "{} dst len {} != expected {}",
        codec.name,
        dst.len(),
        slot.bytes
    );
    dst.fill(0);
    let mut at = HEADER_BYTES;
    for (i, &len) in slot.scale_len.iter().enumerate() {
        let to = slot.off[2 * i + 1];
        dst[to..to + len].copy_from_slice(&record[at..at + len]);
        at += len;
    }
    let stream = &record[sections.stream..];
    let weight = dims.0 * dims.1;
    let [gu_pass, dn_pass] = passes(codec, dims);
    let gu_meta = &record[sections.gu_meta..sections.dn_meta];
    let gu_end = decode_pass((gu_meta, stream), gu_pass, |quad, (r, m), cols| {
        let row = slot.off[2 * m] + r * gu_pass.row_len;
        put_quad(&mut dst[row..row + gu_pass.row_len], quad, cols);
    })?;
    let dn_meta = &record[sections.dn_meta..sections.dn_meta + PASS_META_BYTES];
    let down = &mut dst[slot.off[4]..slot.off[4] + weight];
    let dn_end = decode_pass((dn_meta, stream), dn_pass, |quad, (r, _), cols| {
        let row = r * dn_pass.row_len;
        put_quad(&mut down[row..row + dn_pass.row_len], quad, cols);
    })?;
    let want =
        sections.stream + ((gu_end.max(dn_end) + STREAM_TAIL_PAD_U16S) * 2).next_multiple_of(16);
    ensure!(
        record.len() == want,
        "{} record is {} bytes, its stream ends at {want}",
        codec.name,
        record.len()
    );
    Ok(())
}
