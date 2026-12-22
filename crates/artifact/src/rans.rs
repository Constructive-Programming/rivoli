//! Wave32 11-bit 4×-ILP tiled rANS (`RAN4`) for lossless routed-expert blocks.
//!
//! The record is self-describing: a 16-byte header, one [`RANS_TILE_META_BYTES`] metadata
//! block per [`RANS_TILE_BYTES`] tile, then the shared little-endian `u16` stream. Each tile
//! is split across [`RANS_WAVES_PER_TILE`] waves of 32 lanes; each lane maintains four
//! independent 32-bit rANS states (`K = 4`) decoding four bytes in parallel per quad through
//! one 128-byte coalesced store. The CPU decoder below is the byte-exact reference for the GPU
//! kernel.

use anyhow::{Context, Result, ensure};
/// Bits of the probability scale (`M = 2048`).
pub const RANS_BITS: u32 = 11;
/// Total frequency scale.
pub const RANS_M: u32 = 1 << RANS_BITS;
/// Lower bound of an rANS state.
pub const RANS_L: u32 = 1 << 16;
/// Independent rANS states per lane.
pub const RANS_STATES_PER_LANE: usize = 4;
/// Uncompressed bytes per tile.
pub const RANS_TILE_BYTES: usize = 256 * 1024;
/// Waves (groups of 32 lanes) per tile.
pub const RANS_WAVES_PER_TILE: u32 = 4;
/// Bytes per quad: 4 bytes × 32 lanes.
pub const RANS_QUAD_BYTES: usize = 128;
/// Tiles in a record of `raw_len` uncompressed bytes: the count the encoder writes and every
/// decoder, CPU or GPU, must be handed.
pub const fn rans_tile_count(raw_len: usize) -> usize {
    raw_len.div_ceil(RANS_TILE_BYTES)
}
/// Little-endian `b"RAN4"`.
pub const RANS_RECORD_MAGIC: u32 = 0x5241_4E34;
/// Fixed record header bytes.
pub const RANS_RECORD_HEADER_BYTES: usize = 16;
/// `freqs: [u16; 256]` plus `WAVES` wave headers (`4*32*u32` init states + `stream_off` + `n_quads`).
pub const RANS_TILE_META_BYTES: usize = 512 + WAVES * WAVE_META_BYTES;

const WAVES: usize = RANS_WAVES_PER_TILE as usize;
const LANES: usize = 32;
const STATES: usize = RANS_STATES_PER_LANE;
const WAVE_STATES_BYTES: usize = STATES * LANES * 4;
const WAVE_META_BYTES: usize = WAVE_STATES_BYTES + 8;
const FREQS_BYTES: usize = 512;
const MASK_BITS: u32 = RANS_M - 1;
/// Align every wave's stream start to 8 `u16` words (16 bytes) for `global_load_b128`.
pub(crate) const STREAM_ALIGN_U16S: usize = 8;

/// Pad `stream` to `STREAM_ALIGN_U16S` (`16` bytes), record the aligned word offset, and
/// append `wave_stream`. Shared by `RAN4` and `FMX8` so both satisfy `global_load_b128`.
pub(crate) fn push_aligned_stream(stream: &mut Vec<u16>, wave_stream: &[u16]) -> Result<u32> {
    let rem = stream.len() % STREAM_ALIGN_U16S;
    if rem != 0 {
        stream.resize(stream.len() + (STREAM_ALIGN_U16S - rem), 0);
    }
    let off = u32::try_from(stream.len()).context("rANS stream exceeds u32 words")?;
    stream.extend_from_slice(wave_stream);
    Ok(off)
}

struct WaveEncoded {
    init_states: [[u32; LANES]; STATES],
    n_quads: u32,
    stream: Vec<u16>,
}

struct TileEncoded {
    freqs: [u16; 256],
    waves: [WaveEncoded; WAVES],
}

struct WaveMeta {
    init_states: [[u32; LANES]; STATES],
    stream_off: u32,
    n_quads: u32,
}

struct TileMeta {
    freqs: [u16; 256],
    waves: [WaveMeta; WAVES],
}

/// Encode one block with Wave32 11-bit tiled rANS.
///
/// Tiles encode in parallel across cores and assemble in tile order, so the output is
/// deterministic. Refuses empty or non-128-byte-multiple input.
pub fn encode_block(raw: &[u8]) -> Result<Vec<u8>> {
    ensure!(!raw.is_empty(), "rANS block is empty");
    ensure!(
        raw.len().is_multiple_of(RANS_QUAD_BYTES),
        "rANS raw length {} is not a multiple of {RANS_QUAD_BYTES}",
        raw.len()
    );
    let raw_len = u32::try_from(raw.len()).context("rANS raw length exceeds u32")?;
    let n_tiles = rans_tile_count(raw.len());
    let n_tiles_u32 = u32::try_from(n_tiles).context("rANS tile count exceeds u32")?;
    let tiles = encode_tiles(raw, n_tiles)?;
    let mut metas = Vec::with_capacity(n_tiles);
    let mut stream: Vec<u16> = Vec::new();
    for tile in tiles {
        let mut wave_metas = Vec::with_capacity(WAVES);
        for wave in tile.waves {
            let stream_off = push_aligned_stream(&mut stream, &wave.stream)?;
            wave_metas.push(WaveMeta {
                init_states: wave.init_states,
                stream_off,
                n_quads: wave.n_quads,
            });
        }
        let waves: [WaveMeta; WAVES] = wave_metas
            .try_into()
            .map_err(|_| anyhow::anyhow!("rANS wave metadata count mismatch"))?;
        metas.push(TileMeta {
            freqs: tile.freqs,
            waves,
        });
    }
    serialize_record(
        RecordDims {
            raw_len,
            n_tiles: n_tiles_u32,
        },
        &metas,
        &stream,
    )
}

fn write_tile_meta(out: &mut Vec<u8>, meta: &TileMeta) {
    for f in meta.freqs {
        out.extend_from_slice(&f.to_le_bytes());
    }
    for wave in &meta.waves {
        for lane_states in &wave.init_states {
            for s in *lane_states {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out.extend_from_slice(&wave.stream_off.to_le_bytes());
        out.extend_from_slice(&wave.n_quads.to_le_bytes());
    }
}

struct RecordDims {
    raw_len: u32,
    n_tiles: u32,
}

fn serialize_record(dims: RecordDims, metas: &[TileMeta], stream: &[u16]) -> Result<Vec<u8>> {
    let RecordDims { raw_len, n_tiles } = dims;
    let meta_bytes = metas
        .len()
        .checked_mul(RANS_TILE_META_BYTES)
        .context("rANS metadata size overflow")?;
    let stream_bytes = stream
        .len()
        .checked_mul(2)
        .context("rANS stream size overflow")?;
    // 1024-byte tail slack (512 u16s = 2 prefetch chunks) lets the GPU kernel double-buffer
    // coalesced 512 B (`[u32; 4]`/lane) prefetches without bounds checks on the final wave.
    let pad = usize::from(!stream.len().is_multiple_of(2)) * 2 + 1024;
    let total = RANS_RECORD_HEADER_BYTES
        .checked_add(meta_bytes)
        .and_then(|v| v.checked_add(stream_bytes))
        .and_then(|v| v.checked_add(pad))
        .context("rANS record size overflow")?;
    let mut out = Vec::with_capacity(total);
    for hdr in [RANS_RECORD_MAGIC, raw_len, n_tiles, 0u32] {
        out.extend_from_slice(&hdr.to_le_bytes());
    }
    for meta in metas {
        write_tile_meta(&mut out, meta);
    }
    for word in stream {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.resize(total, 0u8);
    Ok(out)
}

fn run_worker<T>(
    count: usize,
    next: &std::sync::atomic::AtomicUsize,
    work: &(impl Fn(usize) -> Result<T> + Sync),
) -> Result<Vec<(usize, T)>> {
    let mut local = Vec::new();
    loop {
        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if idx >= count {
            return Ok(local);
        }
        local.push((idx, work(idx)?));
    }
}

fn collect_indexed<T>(count: usize, batches: Vec<Vec<(usize, T)>>) -> Result<Vec<T>> {
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for (idx, item) in batches.into_iter().flatten() {
        if let Some(slot) = slots.get_mut(idx) {
            *slot = Some(item);
        }
    }
    slots
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| slot.with_context(|| format!("rANS item {idx} missing after encode")))
        .collect()
}

/// Run `work(idx)` over `0..count` across available CPU cores in deterministic index order.
pub(crate) fn parallel_map<T: Send>(
    count: usize,
    work: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, count.max(1));
    if threads == 1 {
        return (0..count).map(work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut batches = Vec::with_capacity(threads);
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..threads)
            .map(|_| scope.spawn(|| run_worker(count, &next, &work)))
            .collect();
        for h in handles {
            let part = h
                .join()
                .map_err(|_| anyhow::anyhow!("rANS parallel worker panicked"))??;
            batches.push(part);
        }
        Ok(())
    })?;
    collect_indexed(count, batches)
}

fn encode_tiles(raw: &[u8], n_tiles: usize) -> Result<Vec<TileEncoded>> {
    parallel_map(n_tiles, |t| encode_tile(raw, t))
}

pub(crate) struct FreqTable {
    pub(crate) freqs: [u16; 256],
    pub(crate) cdf: [u32; 256],
}

fn encode_tile(raw: &[u8], tile: usize) -> Result<TileEncoded> {
    let start = tile * RANS_TILE_BYTES;
    let end = (start + RANS_TILE_BYTES).min(raw.len());
    let bytes = &raw[start..end];
    let freqs = normalize_freqs(bytes);
    let table = FreqTable {
        freqs,
        cdf: cdf_of(&freqs)?,
    };
    let tile_quads = bytes.len() / RANS_QUAD_BYTES;
    let mut waves = Vec::with_capacity(WAVES);
    for w in 0..WAVES {
        let (wave_start_q, n_quads) = wave_partition(tile_quads, w);
        waves.push(encode_wave(bytes, (wave_start_q, n_quads), &table)?);
    }
    let waves: [WaveEncoded; WAVES] = waves
        .try_into()
        .map_err(|_| anyhow::anyhow!("rANS wave count mismatch"))?;
    Ok(TileEncoded { freqs, waves })
}

pub(crate) fn partition_range(total: usize, parts: usize, idx: usize) -> (usize, usize) {
    let base = total / parts;
    let rem = total % parts;
    let start = idx * base + idx.min(rem);
    let count = base + usize::from(idx < rem);
    (start, count)
}

fn wave_partition(tile_quads: usize, wave: usize) -> (usize, usize) {
    partition_range(tile_quads, WAVES, wave)
}

/// Bit-width / frequency-total configuration for a rANS codec (`RAN4` or `FMX8`, both 11-bit).
#[derive(Clone, Copy)]
pub(crate) struct RansSpec {
    pub(crate) bits: u32,
}

impl RansSpec {
    pub(crate) const fn m(self) -> u32 {
        1 << self.bits
    }
}

/// Scale byte counts across `slices` to exact `spec.m()` with every present symbol >= 1.
pub(crate) fn normalize_freqs_for(slices: &[&[u8]], spec: RansSpec) -> [u16; 256] {
    let m = spec.m();
    let mut counts = [0u64; 256];
    let mut total = 0u64;
    for s in slices {
        total += s.len() as u64;
        for &b in *s {
            counts[usize::from(b)] += 1;
        }
    }
    let present: Vec<usize> = (0..256).filter(|&s| counts[s] > 0).collect();
    let mut freqs = [0u16; 256];
    if let [only] = present[..] {
        freqs[only] = m as u16;
        return freqs;
    }
    let budget = u64::from(m) - present.len() as u64;
    let mut extra_total = 0u64;
    let mut remainders = Vec::with_capacity(present.len());
    for &s in &present {
        let scaled = counts[s] * budget;
        let extra = scaled / total;
        freqs[s] = (1 + extra) as u16;
        extra_total += extra;
        remainders.push((scaled % total, s));
    }
    remainders.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let leftover = (budget - extra_total) as usize;
    for &(_, s) in remainders.iter().take(leftover) {
        freqs[s] += 1;
    }
    freqs
}

/// Scale byte counts to exact `RANS_M` with every present symbol at least 1.
const RAN4_SPEC: RansSpec = RansSpec { bits: RANS_BITS };

fn normalize_freqs(bytes: &[u8]) -> [u16; 256] {
    normalize_freqs_for(&[bytes], RAN4_SPEC)
}

/// Cumulative frequency table summing to `spec.m()`.
pub(crate) fn cdf_of_for(freqs: &[u16; 256], spec: RansSpec) -> Result<[u32; 256]> {
    let m = spec.m();
    let mut cdf = [0u32; 256];
    let mut acc = 0u32;
    for (s, &f) in freqs.iter().enumerate() {
        cdf[s] = acc;
        acc = acc
            .checked_add(u32::from(f))
            .context("frequency sum overflow")?;
    }
    ensure!(acc == m, "frequencies sum to {acc}, expected {m}");
    Ok(cdf)
}

fn cdf_of(freqs: &[u16; 256]) -> Result<[u32; 256]> {
    cdf_of_for(freqs, RAN4_SPEC)
}

/// Single-symbol rANS encode step at `spec` precision.
pub(crate) fn encode_sym_for(
    state: &mut u32,
    sym: u8,
    (table, spec): (&FreqTable, RansSpec),
    stack: &mut Vec<u16>,
) {
    let s = usize::from(sym);
    let f = u32::from(table.freqs[s]);
    debug_assert_ne!(f, 0, "normalized frequency for a present symbol");
    let mut x = *state;
    let x_max = (u64::from(RANS_L >> spec.bits) << 16) * u64::from(f);
    if u64::from(x) >= x_max {
        stack.push((x & 0xFFFF) as u16);
        x >>= 16;
    }
    *state = (x / f) * spec.m() + table.cdf[s] + (x % f);
}

fn encode_lane(state: &mut u32, sym: u8, table: &FreqTable, stack: &mut Vec<u16>) {
    encode_sym_for(state, sym, (table, RAN4_SPEC), stack);
}

fn encode_wave(
    tile: &[u8],
    (wave_start_q, n_quads): (usize, usize),
    table: &FreqTable,
) -> Result<WaveEncoded> {
    let mut states = [[RANS_L; LANES]; STATES];
    let mut stack: Vec<u16> = Vec::with_capacity(n_quads * RANS_QUAD_BYTES);
    for q in (0..n_quads).rev() {
        let quad = (wave_start_q + q) * RANS_QUAD_BYTES;
        for k in (0..STATES).rev() {
            for lane in (0..LANES).rev() {
                let sym = tile[quad + lane * STATES + k];
                encode_lane(&mut states[k][lane], sym, table, &mut stack);
            }
        }
    }
    stack.reverse();
    let n_quads = u32::try_from(n_quads).context("wave quad count exceeds u32")?;
    Ok(WaveEncoded {
        init_states: states,
        n_quads,
        stream: stack,
    })
}

struct Stream<'a> {
    bytes: &'a [u8],
    words: usize,
}

struct RecordLayout<'a> {
    raw_len: usize,
    n_tiles: usize,
    stream: Stream<'a>,
}

pub(crate) fn check_record_magic(record: &[u8], min_len: usize, want_magic: u32) -> Result<()> {
    ensure!(
        record.len() >= min_len && record.len().is_multiple_of(4),
        "rANS record length {} is invalid",
        record.len()
    );
    let magic = le_u32(record, 0)?;
    ensure!(
        magic == want_magic,
        "bad rANS record magic {magic:#010x}, expected {want_magic:#010x}"
    );
    Ok(())
}

fn parse_record_header<'a>(record: &'a [u8], dst_len: usize) -> Result<RecordLayout<'a>> {
    check_record_magic(record, RANS_RECORD_HEADER_BYTES, RANS_RECORD_MAGIC)?;
    let raw_len = usize::try_from(le_u32(record, 4)?).context("rANS raw_len exceeds usize")?;
    ensure!(
        raw_len == dst_len && raw_len > 0 && raw_len.is_multiple_of(RANS_QUAD_BYTES),
        "rANS raw_len {raw_len} incompatible with destination {dst_len}"
    );
    let n_tiles = usize::try_from(le_u32(record, 8)?).context("rANS n_tiles exceeds usize")?;
    ensure!(le_u32(record, 12)? == 0, "rANS header reserved must be 0");
    let want_tiles = rans_tile_count(raw_len);
    ensure!(
        n_tiles == want_tiles,
        "rANS n_tiles {n_tiles} != {want_tiles}"
    );
    let stream_start = n_tiles
        .checked_mul(RANS_TILE_META_BYTES)
        .and_then(|v| RANS_RECORD_HEADER_BYTES.checked_add(v))
        .context("rANS metadata offset overflow")?;
    ensure!(
        record.len() >= stream_start,
        "rANS record {} bytes shorter than header+metadata {stream_start}",
        record.len()
    );
    let bytes = &record[stream_start..];
    Ok(RecordLayout {
        raw_len,
        n_tiles,
        stream: Stream {
            bytes,
            words: bytes.len() / 2,
        },
    })
}

struct WaveCursor {
    states: [[u32; LANES]; STATES],
    wp: usize,
    wave_start_q: usize,
    n_quads: usize,
}

fn parse_wave_cursor(
    wm: &[u8],
    tile_quads: usize,
    w: usize,
    stream_words: usize,
) -> Result<WaveCursor> {
    let mut states = [[0u32; LANES]; STATES];
    for (k, lane_states) in states.iter_mut().enumerate() {
        for (lane, state) in lane_states.iter_mut().enumerate() {
            *state = le_u32(wm, (k * LANES + lane) * 4)?;
            ensure!(
                *state >= RANS_L,
                "state {k} lane {lane}: init state {state} < {RANS_L}"
            );
        }
    }
    let wp =
        usize::try_from(le_u32(wm, WAVE_STATES_BYTES)?).context("rANS stream_off exceeds usize")?;
    ensure!(
        wp <= stream_words,
        "stream_off {wp} past {stream_words} words"
    );
    let n_quads = usize::try_from(le_u32(wm, WAVE_STATES_BYTES + 4)?)
        .context("rANS n_quads exceeds usize")?;
    let (wave_start_q, expected_q) = wave_partition(tile_quads, w);
    ensure!(
        n_quads == expected_q,
        "n_quads {n_quads} != expected {expected_q}"
    );
    Ok(WaveCursor {
        states,
        wp,
        wave_start_q,
        n_quads,
    })
}

/// Decode one record into `dst`. Validates the header, metadata and every wave's final state.
pub fn decode_block_into(record: &[u8], dst: &mut [u8]) -> Result<()> {
    let layout = parse_record_header(record, dst.len())?;
    for t in 0..layout.n_tiles {
        let meta_at = RANS_RECORD_HEADER_BYTES + t * RANS_TILE_META_BYTES;
        let meta = &record[meta_at..meta_at + RANS_TILE_META_BYTES];
        let tile_start = t * RANS_TILE_BYTES;
        let tile_len = (layout.raw_len - tile_start).min(RANS_TILE_BYTES);
        let tile_quads = tile_len / RANS_QUAD_BYTES;
        let lut = build_lut(meta)?;
        let tile = &mut dst[tile_start..tile_start + tile_len];
        for w in 0..WAVES {
            let wm =
                &meta[FREQS_BYTES + w * WAVE_META_BYTES..FREQS_BYTES + (w + 1) * WAVE_META_BYTES];
            let cursor = parse_wave_cursor(wm, tile_quads, w, layout.stream.words)
                .with_context(|| format!("tile {t} wave {w}"))?;
            decode_wave(&lut, cursor, &layout.stream, tile)
                .with_context(|| format!("tile {t} wave {w}"))?;
        }
    }
    Ok(())
}

/// Build a packed rANS decode LUT of length `spec.m()`.
pub(crate) fn build_lut_for(meta: &[u8], spec: RansSpec) -> Result<Vec<u32>> {
    let m = spec.m() as usize;
    let mask = (m - 1) as u32;
    let rem_shift = 8 + spec.bits;
    let mut lut = vec![0u32; m];
    let mut slot = 0usize;
    for sym in 0..256 {
        let freq = usize::from(u16::from_le_bytes([meta[sym * 2], meta[sym * 2 + 1]]));
        ensure!(
            slot + freq <= m,
            "rANS frequencies exceed {m} at symbol {sym}"
        );
        for offset in 0..freq {
            lut[slot + offset] =
                (sym as u32) | (((freq as u32) & mask) << 8) | ((offset as u32) << rem_shift);
        }
        slot += freq;
    }
    ensure!(slot == m, "rANS frequencies sum to {slot}, expected {m}");
    Ok(lut)
}

fn build_lut(meta: &[u8]) -> Result<Vec<u32>> {
    build_lut_for(meta, RAN4_SPEC)
}

fn decode_byte_step(
    lut: &[u32],
    states: &mut [u32; LANES],
    words: &mut [u32; LANES],
    b: usize,
) -> u32 {
    let mut mask = 0u32;
    for (lane, slot) in states.iter_mut().enumerate() {
        let state = *slot;
        let entry = lut[(state & MASK_BITS) as usize];
        words[lane] |= (entry & 0xFF) << (b * 8);
        let raw_freq = (entry >> 8) & MASK_BITS;
        let freq = if raw_freq == 0 { RANS_M } else { raw_freq };
        let next = freq
            .wrapping_mul(state >> RANS_BITS)
            .wrapping_add(entry >> (8 + RANS_BITS));
        *slot = next;
        mask |= u32::from(next < RANS_L) << lane;
    }
    mask
}

fn renorm_wave(
    states: &mut [u32; LANES],
    mask: u32,
    stream: &Stream<'_>,
    wp: &mut usize,
) -> Result<()> {
    let need = mask.count_ones() as usize;
    ensure!(
        wp.checked_add(need).is_some_and(|end| end <= stream.words),
        "rANS stream overrun: need {need} words at {}, stream has {}",
        *wp,
        stream.words
    );
    let mut rank = 0usize;
    for (lane, state) in states.iter_mut().enumerate() {
        if (mask >> lane) & 1 != 0 {
            let at = (*wp + rank) * 2;
            let word = u32::from(u16::from_le_bytes([stream.bytes[at], stream.bytes[at + 1]]));
            *state = (*state << 16) | word;
            rank += 1;
        }
    }
    *wp += need;
    Ok(())
}

fn decode_wave(
    lut: &[u32],
    mut cur: WaveCursor,
    stream: &Stream<'_>,
    tile: &mut [u8],
) -> Result<()> {
    for q in 0..cur.n_quads {
        let mut words = [0u32; LANES];
        for k in 0..STATES {
            let mask = decode_byte_step(lut, &mut cur.states[k], &mut words, k);
            renorm_wave(&mut cur.states[k], mask, stream, &mut cur.wp)?;
        }
        let base = (cur.wave_start_q + q) * RANS_QUAD_BYTES;
        for (lane, word) in words.iter().enumerate() {
            let at = base + lane * STATES;
            tile[at..at + STATES].copy_from_slice(&word.to_le_bytes());
        }
    }
    ensure!(
        cur.states == [[RANS_L; LANES]; STATES],
        "rANS final states differ from [[RANS_L; {LANES}]; {STATES}]"
    );
    ensure!(
        cur.wp <= stream.words,
        "rANS stream pointer {} past {} words",
        cur.wp,
        stream.words
    );
    Ok(())
}

pub(crate) fn le_u32(bytes: &[u8], at: usize) -> Result<u32> {
    let slice = bytes
        .get(at..at + 4)
        .with_context(|| format!("rANS record truncated at byte {at}"))?;
    let arr: [u8; 4] = slice.try_into()?;
    Ok(u32::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    // Round trips and tamper refusals over synthetic bytes; a firing unwrap/expect IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn round_trip(raw: &[u8]) -> Vec<u8> {
        let record = encode_block(raw).unwrap();
        let mut out = vec![0u8; raw.len()];
        decode_block_into(&record, &mut out).unwrap();
        assert_eq!(out, raw);
        record
    }

    fn xorshift(mut x: u32, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect()
    }

    fn patterned(len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i % 37 + i / 509) % 251) as u8).collect()
    }

    #[test]
    fn patterned_data_round_trips_and_is_compressed() {
        let raw = patterned(64 * 1024);
        let record = round_trip(&raw);
        assert!(record.len() < raw.len(), "rANS record did not shrink");
    }

    #[test]
    fn single_symbol_tiles_use_freq_m_and_round_trip() {
        for len in [RANS_QUAD_BYTES, RANS_TILE_BYTES] {
            let raw = vec![0u8; len];
            let record = round_trip(&raw);
            assert_eq!(le_u32(&record, 0).unwrap(), RANS_RECORD_MAGIC);
            let freqs = &record[RANS_RECORD_HEADER_BYTES..RANS_RECORD_HEADER_BYTES + 512];
            let freq0 = u16::from_le_bytes([freqs[0], freqs[1]]);
            assert_eq!(freq0, RANS_M as u16);
            let sum: u32 = freqs
                .chunks_exact(2)
                .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
                .sum();
            assert_eq!(sum, RANS_M);
        }
    }

    #[test]
    fn two_symbol_data_round_trips() {
        let raw: Vec<u8> = (0..RANS_QUAD_BYTES * 16)
            .map(|i| if i % 3 == 0 { 0xAA } else { 0x55 })
            .collect();
        round_trip(&raw);
    }

    #[test]
    fn uniform_random_data_round_trips() {
        let raw = xorshift(0x1234_5678, 32 * 1024);
        round_trip(&raw);
    }

    #[test]
    fn small_and_non_tile_multiple_blocks_round_trip() {
        round_trip(&patterned(RANS_QUAD_BYTES));
        round_trip(&patterned(300 * RANS_QUAD_BYTES));
    }

    #[test]
    fn multi_tile_and_real_scale_blocks_round_trip() {
        round_trip(&patterned(600 * 1024));
        round_trip(&xorshift(0xDEAD_BEEF, 2 * RANS_TILE_BYTES + 512));
    }

    #[test]
    fn bad_magic_is_refused() {
        let raw = patterned(4 * 1024);
        let mut record = encode_block(&raw).unwrap();
        record[0] ^= 0xFF;
        let mut out = vec![0u8; raw.len()];
        assert!(decode_block_into(&record, &mut out).is_err());
    }

    #[test]
    fn wrong_destination_length_is_refused() {
        let raw = patterned(4 * 1024);
        let record = encode_block(&raw).unwrap();
        let mut short = vec![0u8; raw.len() - RANS_QUAD_BYTES];
        assert!(decode_block_into(&record, &mut short).is_err());
        let mut long = vec![0u8; raw.len() + RANS_QUAD_BYTES];
        assert!(decode_block_into(&record, &mut long).is_err());
    }

    #[test]
    fn corrupted_frequency_sum_is_refused() {
        let raw = patterned(4 * 1024);
        let mut record = encode_block(&raw).unwrap();
        let mut freq0 = u16::from_le_bytes([
            record[RANS_RECORD_HEADER_BYTES],
            record[RANS_RECORD_HEADER_BYTES + 1],
        ]);
        freq0 = freq0.wrapping_add(1);
        record[RANS_RECORD_HEADER_BYTES..RANS_RECORD_HEADER_BYTES + 2]
            .copy_from_slice(&freq0.to_le_bytes());
        assert!(decode_block_into(&record, &mut vec![0u8; raw.len()]).is_err());
    }

    #[test]
    fn flipped_and_truncated_records_are_refused() {
        let raw = patterned(16 * 1024);
        let record = encode_block(&raw).unwrap();
        let stream_start = RANS_RECORD_HEADER_BYTES + RANS_TILE_META_BYTES;
        assert!(record.len() > stream_start + 2);
        let mut out = vec![0u8; raw.len()];
        for at in [stream_start, record.len() - 1028] {
            let mut flipped = record.clone();
            flipped[at] ^= 0x01;
            assert!(decode_block_into(&flipped, &mut out).is_err(), "flip@{at}");
        }
        for cut in [
            RANS_RECORD_HEADER_BYTES / 2,
            RANS_RECORD_HEADER_BYTES + 8,
            record.len() / 2,
            record.len() - 1028,
        ] {
            assert!(
                decode_block_into(&record[..cut], &mut out).is_err(),
                "cut@{cut}"
            );
        }
    }

    #[test]
    fn non_quad_multiple_input_is_refused() {
        assert!(encode_block(&[]).is_err());
        assert!(encode_block(&[0u8; 129]).is_err());
        let raw = patterned(512);
        let mut record = encode_block(&raw).unwrap();
        record[4..8].copy_from_slice(&100u32.to_le_bytes());
        let mut out = vec![0u8; 100];
        assert!(decode_block_into(&record, &mut out).is_err());
    }
}
