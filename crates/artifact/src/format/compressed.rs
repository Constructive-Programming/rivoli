//! ExpertHeader v2/v3: an indexed block container where every routed or shared expert block is
//! stored raw (`FLAG_RAW`) or compressed — chunked zstd (`FLAG_ZSTD`) in v2, Wave32 rANS
//! (`FLAG_RANS`) in v3.
//!
//! The index table starts at byte 40 — right after the fixed 40-byte [`ExpertHeader`] — and
//! holds one 16-byte [`IndexEntry`] per block (`0..total_blocks`). Data begins at
//! [`data_start`], aligned up to [`VQ_ALIGN`] so every record is an O_DIRECT-aligned target.

use anyhow::{Context, Result, bail, ensure};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;

use super::header::{EXPERT_HEADER_BYTES, ExpertHeader};
use super::set::ExpertReadSpec;
use crate::quant::{ExpertBlocks, VQ_ALIGN};
use crate::rans::{self, RANS_RECORD_HEADER_BYTES};
use crate::rans_mxfp8::{self, FMX8_HEADER_BYTES};
use crate::zstd;

/// Bytes per index entry: `offset: u64`, `disk_len: u32`, `flags: u32`, little-endian.
pub const INDEX_ENTRY_BYTES: usize = 16;
/// Block is stored verbatim (`disk_len == expert_bytes`).
pub const FLAG_RAW: u32 = 0;
/// Block is a chunked-zstd record (`disk_len >= chunks * 4 && disk_len < expert_bytes`).
pub const FLAG_ZSTD: u32 = 1;
/// Block is a Wave32 rANS record (`disk_len >= 16 && disk_len < expert_bytes`, 4-byte padded).
pub const FLAG_RANS: u32 = 2;
/// Block is a fused MXFP8 Wave32 rANS record (`FMX8`, `disk_len >= 32 && disk_len < expert_bytes`).
pub const FLAG_RANS_MXFP8: u32 = 3;

/// Compression codec a layer file's compressed blocks use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerCodec {
    /// Chunked zstd (v2), with the layer's chunks-per-block count.
    Zstd(u8),
    /// Wave32 12-bit tiled rANS (v3).
    Rans,
    /// Fused MXFP8 Wave32 11-bit 4-state rANS (v4, zero-scratch GPU GEMV).
    RansMxfp8,
}

/// How one block's on-disk bytes decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockCodec {
    Raw,
    Zstd(u8),
    Rans,
    RansMxfp8,
}

impl BlockCodec {
    pub fn is_compressed(self) -> bool {
        !matches!(self, Self::Raw)
    }

    pub fn is_zstd(self) -> bool {
        matches!(self, Self::Zstd(_))
    }

    pub fn is_rans(self) -> bool {
        matches!(self, Self::Rans)
    }

    pub fn is_rans_mxfp8(self) -> bool {
        matches!(self, Self::RansMxfp8)
    }

    /// Chunks per block for [`Self::Zstd`], `0` for every other codec.
    pub fn zstd_chunks(self) -> u8 {
        match self {
            Self::Zstd(k) => k,
            Self::Raw | Self::Rans | Self::RansMxfp8 => 0,
        }
    }
}

/// One block's location and encoding in a v2 layer file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub offset: u64,
    pub disk_len: u32,
    pub flags: u32,
}

impl IndexEntry {
    fn new(offset: u64, disk_len: u32, flags: u32) -> Self {
        Self {
            offset,
            disk_len,
            flags,
        }
    }
}

/// A validated index table plus the codec shared by every compressed block.
#[derive(Debug)]
pub struct LayerIndex {
    pub codec: LayerCodec,
    pub entries: Vec<IndexEntry>,
}

/// The dimensions an index table is validated against.
#[derive(Clone, Copy)]
pub struct IndexDims {
    pub total_blocks: usize,
    pub expert_bytes: usize,
    pub stride: usize,
    pub codec: LayerCodec,
    pub file_len: u64,
}

/// Round `len` up to the next multiple of `VQ_ALIGN`, checked.
fn align_up(len: u64) -> Result<u64> {
    let pad = VQ_ALIGN as u64 - 1;
    len.checked_add(pad)
        .map(|v| v - (v % VQ_ALIGN as u64))
        .context("aligned size overflow")
}

/// First data block offset: `(40 + total_blocks * 16)` aligned up to `VQ_ALIGN`.
pub fn data_start(total_blocks: usize) -> Result<usize> {
    let table = total_blocks
        .checked_mul(INDEX_ENTRY_BYTES)
        .context("index table size overflow")?;
    let end = EXPERT_HEADER_BYTES
        .checked_add(table)
        .context("header + index size overflow")?;
    let aligned = align_up(end as u64)?;
    usize::try_from(aligned).context("data_start exceeds usize")
}

/// Validate one 16-byte raw index row against `dims` and `prev_end`, returning the entry and
/// its aligned end offset.
fn check_entry_flags(i: usize, flags: u32, disk_len: usize, dims: IndexDims) -> Result<()> {
    match (flags, dims.codec) {
        (FLAG_RAW, _) => ensure!(
            disk_len == dims.expert_bytes,
            "block {i}: raw disk_len {disk_len} != expert bytes {}",
            dims.expert_bytes
        ),
        (FLAG_ZSTD, LayerCodec::Zstd(chunks)) => {
            let k = usize::from(chunks);
            ensure!(
                disk_len >= k * 4 && disk_len < dims.expert_bytes,
                "block {i}: zstd disk_len {disk_len} outside {}..{}",
                k * 4,
                dims.expert_bytes
            );
        }
        (FLAG_RANS, LayerCodec::Rans) => {
            ensure!(
                disk_len >= RANS_RECORD_HEADER_BYTES
                    && disk_len < dims.expert_bytes
                    && disk_len.is_multiple_of(4),
                "block {i}: invalid rANS disk_len {disk_len} (expert bytes {})",
                dims.expert_bytes
            );
        }
        (FLAG_RANS_MXFP8, LayerCodec::RansMxfp8) => {
            ensure!(
                disk_len >= FMX8_HEADER_BYTES
                    && disk_len < dims.expert_bytes
                    && disk_len.is_multiple_of(4),
                "block {i}: invalid FMX8 disk_len {disk_len} (expert bytes {})",
                dims.expert_bytes
            );
        }
        (FLAG_ZSTD | FLAG_RANS | FLAG_RANS_MXFP8, other) => {
            anyhow::bail!("block {i}: flag {flags} is illegal under {other:?} codec")
        }
        (other, _) => anyhow::bail!("block {i}: unknown flags {other}"),
    }
    Ok(())
}

fn parse_and_check_entry(
    i: usize,
    b: &[u8],
    dims: IndexDims,
    prev_end: u64,
) -> Result<(IndexEntry, u64)> {
    let offset = u64::from_le_bytes(b[0..8].try_into()?);
    let disk_len = u32::from_le_bytes(b[8..12].try_into()?);
    let flags = u32::from_le_bytes(b[12..16].try_into()?);
    ensure!(
        offset.is_multiple_of(VQ_ALIGN as u64),
        "block {i}: offset {offset} is not {VQ_ALIGN}-aligned"
    );
    ensure!(
        offset >= prev_end,
        "block {i}: offset {offset} overlaps or precedes previous end {prev_end}"
    );
    let disk_len_usize = usize::try_from(disk_len).context("block disk_len exceeds usize")?;
    ensure!(
        disk_len_usize >= 1 && disk_len_usize <= dims.stride,
        "block {i}: disk_len {disk_len_usize} outside 1..={}",
        dims.stride
    );
    check_entry_flags(i, flags, disk_len_usize, dims)?;
    let aligned_end = offset
        .checked_add(align_up(disk_len as u64)?)
        .context("block aligned end overflow")?;
    ensure!(
        aligned_end <= dims.file_len,
        "block {i}: aligned end {aligned_end} exceeds file length {}",
        dims.file_len
    );
    Ok((IndexEntry::new(offset, disk_len, flags), aligned_end))
}

/// Read the index table from `file` (seeking to offset 40) and validate every entry with
/// checked arithmetic: aligned, non-overlapping, ascending offsets; `1 <= disk_len <= stride`;
/// raw entries exactly `expert_bytes`; compressed entries legal for `dims.codec` and smaller
/// than `expert_bytes`; and every aligned record end inside `file_len`.
pub fn read_and_validate_index(file: &mut std::fs::File, dims: IndexDims) -> Result<LayerIndex> {
    if let LayerCodec::Zstd(chunks) = dims.codec {
        let k = usize::from(chunks);
        ensure!(chunks >= 1, "v2 index requires chunks >= 1");
        ensure!(
            k <= dims.expert_bytes,
            "v2 chunks_per_block {k} exceeds expert bytes {}",
            dims.expert_bytes
        );
    }
    ensure!(dims.stride > 0, "expert stride is 0");
    ensure!(
        dims.expert_bytes <= dims.stride,
        "expert bytes {} > stride {}",
        dims.expert_bytes,
        dims.stride
    );
    let start = data_start(dims.total_blocks)?;
    ensure!(
        dims.file_len >= start as u64,
        "v2 file is {} bytes, shorter than data_start {start}",
        dims.file_len
    );
    let table_bytes = dims
        .total_blocks
        .checked_mul(INDEX_ENTRY_BYTES)
        .context("index table size overflow")?;
    let mut raw = vec![0u8; table_bytes];
    file.seek(SeekFrom::Start(EXPERT_HEADER_BYTES as u64))
        .context("seek to v2 index table")?;
    file.read_exact(&mut raw).context("read v2 index table")?;
    let mut entries = Vec::with_capacity(dims.total_blocks);
    let mut prev_end = start as u64;
    for i in 0..dims.total_blocks {
        let row = &raw[i * INDEX_ENTRY_BYTES..(i + 1) * INDEX_ENTRY_BYTES];
        let (entry, end) = parse_and_check_entry(i, row, dims, prev_end)?;
        prev_end = end;
        entries.push(entry);
    }
    Ok(LayerIndex {
        codec: dims.codec,
        entries,
    })
}

/// Totals reported by [`write_compressed_expert_layer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressedLayerStats {
    /// Sum of every block's uncompressed `expert_bytes`.
    pub raw_bytes: u64,
    /// Sum of every block's on-disk payload (`disk_len`, excluding alignment padding).
    pub disk_bytes: u64,
    pub compressed_blocks: usize,
    pub raw_blocks: usize,
}

/// Parameters for [`write_compressed_expert_layer`], bundled so the destination, header,
/// block geometry, and zstd level stay one unit.
#[derive(Clone, Copy)]
pub struct CompressedLayerSpec<'a> {
    pub path: &'a str,
    pub header: ExpertHeader,
    pub geometry: ExpertBlocks,
    pub level: i32,
}

impl<'a> CompressedLayerSpec<'a> {
    pub fn default_level(path: &'a str, header: ExpertHeader, geometry: ExpertBlocks) -> Self {
        Self {
            path,
            header,
            geometry,
            level: zstd::DEFAULT_LEVEL,
        }
    }
}

fn write_header_and_index(
    f: &mut std::fs::File,
    part: &str,
    header: &ExpertHeader,
    entries: &[IndexEntry],
) -> Result<()> {
    f.seek(SeekFrom::Start(0))
        .with_context(|| format!("seek {part} to write index"))?;
    f.write_all(&header.to_bytes())
        .with_context(|| format!("write {part} header"))?;
    for e in entries {
        let mut row = [0u8; INDEX_ENTRY_BYTES];
        row[0..8].copy_from_slice(&e.offset.to_le_bytes());
        row[8..12].copy_from_slice(&e.disk_len.to_le_bytes());
        row[12..16].copy_from_slice(&e.flags.to_le_bytes());
        f.write_all(&row)
            .with_context(|| format!("write {part} index"))?;
    }
    Ok(())
}

/// Write one v2 (chunked-zstd) or v3 (Wave32 rANS) layer file from `spec`, atomically via
/// `<path>.<pid>.part` + rename.
///
/// `fill` receives each block index and a buffer of `geometry.bytes` bytes that it MUST fill
/// completely. Each block is compressed on its own with [`zstd::compress_chunks`] (v2) or
/// [`rans::encode_block`] (v3); if the compressed record is not smaller than raw or does not
/// fit `stride`, the block is stored raw (`FLAG_RAW`) instead. Only one block's raw +
/// compressed buffers are live at a time.
pub fn write_compressed_expert_layer(
    spec: CompressedLayerSpec<'_>,
    fill: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
) -> Result<CompressedLayerStats> {
    let CompressedLayerSpec {
        path,
        header,
        geometry,
        level: _,
    } = spec;
    let codec = match header.version {
        ExpertHeader::VERSION_V2 => {
            let chunks = header.chunks_per_block()?;
            ensure!(
                usize::from(chunks) <= geometry.bytes && geometry.bytes <= geometry.stride,
                "invalid v2 geometry: chunks={chunks}, bytes={}, stride={}",
                geometry.bytes,
                geometry.stride
            );
            LayerCodec::Zstd(chunks)
        }
        ExpertHeader::VERSION_V3 | ExpertHeader::VERSION_V4 => {
            ensure!(
                header.reserved == 0,
                "v{} header reserved {:#x} must be zero",
                header.version,
                header.reserved
            );
            ensure!(
                geometry.bytes <= geometry.stride,
                "expert bytes {} > stride {}",
                geometry.bytes,
                geometry.stride
            );
            if header.version == ExpertHeader::VERSION_V3 {
                LayerCodec::Rans
            } else {
                LayerCodec::RansMxfp8
            }
        }
        other => {
            bail!(
                "write_compressed_expert_layer requires a v2, v3, or v4 header, got version {other}"
            )
        }
    };
    ensure!(geometry.stride > 0, "expert stride is 0");
    let start = data_start(geometry.count)?;
    let part = format!("{path}.{}.part", std::process::id());
    let mut f = std::fs::File::create(&part).with_context(|| format!("create {part}"))?;
    f.write_all(&vec![0u8; start])
        .with_context(|| format!("write {part} header space"))?;
    let mut writer = BlockWriter {
        f: &mut f,
        part: &part,
        spec,
        codec,
        offset: start as u64,
    };
    let (entries, stats) = writer.write_all(fill)?;
    write_header_and_index(&mut f, &part, &header, &entries)?;
    drop(f);
    std::fs::rename(&part, path).with_context(|| format!("rename {part} -> {path}"))?;
    Ok(stats)
}

/// Write one v3 Wave32 rANS layer file atomically. The header MUST be a v3 header; the shared
/// block writer dispatches on version.
pub fn write_rans_expert_layer(
    spec: CompressedLayerSpec<'_>,
    fill: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
) -> Result<CompressedLayerStats> {
    ensure!(
        spec.header.version == ExpertHeader::VERSION_V3,
        "write_rans_expert_layer requires a v3 header, got version {}",
        spec.header.version
    );
    write_compressed_expert_layer(spec, fill)
}

fn compress_block(
    raw: &[u8],
    header: &ExpertHeader,
    codec: LayerCodec,
    level: i32,
) -> Result<Option<Vec<u8>>> {
    match codec {
        LayerCodec::Zstd(chunks) => Ok(Some(zstd::compress_chunks(raw, chunks, level)?)),
        LayerCodec::Rans => {
            if raw.is_empty() || !raw.len().is_multiple_of(rans::RANS_QUAD_BYTES) {
                return Ok(None);
            }
            Ok(Some(rans::encode_block(raw)?))
        }
        LayerCodec::RansMxfp8 => Ok(Some(rans_mxfp8::encode_mxfp8_expert(
            raw,
            header.expert_in as usize,
            header.moe_inter as usize,
        )?)),
    }
}

fn codec_flag(codec: LayerCodec) -> u32 {
    match codec {
        LayerCodec::Zstd(_) => FLAG_ZSTD,
        LayerCodec::Rans => FLAG_RANS,
        LayerCodec::RansMxfp8 => FLAG_RANS_MXFP8,
    }
}

struct BlockWriter<'a> {
    f: &'a mut std::fs::File,
    part: &'a str,
    spec: CompressedLayerSpec<'a>,
    codec: LayerCodec,
    offset: u64,
}

impl BlockWriter<'_> {
    fn write_all(
        &mut self,
        fill: impl Fn(usize, &mut [u8]) -> Result<()> + Sync,
    ) -> Result<(Vec<IndexEntry>, CompressedLayerStats)> {
        let geometry = self.spec.geometry;
        let zeros = [0u8; VQ_ALIGN];
        let mut entries = Vec::with_capacity(geometry.count);
        let mut raw_buf = vec![0u8; geometry.bytes];
        let mut stats = CompressedLayerStats {
            raw_bytes: 0,
            disk_bytes: 0,
            compressed_blocks: 0,
            raw_blocks: 0,
        };
        for i in 0..geometry.count {
            fill(i, &mut raw_buf)?;
            let compressed =
                compress_block(&raw_buf, &self.spec.header, self.codec, self.spec.level)?;
            let (flags, payload): (u32, &[u8]) = match &compressed {
                Some(c) if c.len() < geometry.bytes && c.len() <= geometry.stride => {
                    stats.compressed_blocks += 1;
                    (codec_flag(self.codec), c.as_slice())
                }
                _ => {
                    stats.raw_blocks += 1;
                    (FLAG_RAW, &raw_buf)
                }
            };
            let disk_len = u32::try_from(payload.len()).context("block payload exceeds u32")?;
            entries.push(IndexEntry::new(self.offset, disk_len, flags));
            let pad = align_up(payload.len() as u64)? as usize - payload.len();
            self.f
                .write_all(payload)
                .with_context(|| format!("write {} block {i}", self.part))?;
            self.f
                .write_all(&zeros[..pad])
                .with_context(|| format!("write {} block {i} padding", self.part))?;
            self.offset = self
                .offset
                .checked_add(payload.len() as u64 + pad as u64)
                .context("record offset overflow")?;
            stats.raw_bytes += geometry.bytes as u64;
            stats.disk_bytes += payload.len() as u64;
        }
        Ok((entries, stats))
    }
}

/// Buffered aligned read of one block through an O_DIRECT file handle, decoding zstd or rANS
/// records into `dst`. `spec.raw_len` must equal `dst.len()`.
pub(crate) fn read_block_into(
    file: &std::fs::File,
    spec: ExpertReadSpec,
    dst: &mut [u8],
) -> Result<()> {
    ensure!(
        spec.raw_len == dst.len(),
        "destination {} bytes != block raw length {}",
        dst.len(),
        spec.raw_len
    );
    ensure!(spec.disk_len >= 1, "block disk_len is 0");
    let on_disk = align_up(spec.disk_len as u64)?;
    let on_disk_usize = usize::try_from(on_disk).context("aligned block read exceeds usize")?;
    let total = on_disk_usize
        .checked_add(VQ_ALIGN)
        .context("aligned read buffer overflow")?;
    let mut raw = vec![0u8; total];
    let off = raw.as_ptr().align_offset(VQ_ALIGN);
    ensure!(off != usize::MAX, "cannot align read buffer to {VQ_ALIGN}");
    let buf = &mut raw[off..off + on_disk_usize];
    file.read_exact_at(buf, spec.begin as u64)
        .with_context(|| format!("read block at offset {}", spec.begin))?;
    match spec.codec {
        BlockCodec::Raw => {
            ensure!(
                spec.raw_len <= spec.disk_len,
                "raw block useful length {} > disk_len {}",
                spec.raw_len,
                spec.disk_len
            );
            dst.copy_from_slice(&buf[..spec.raw_len]);
            Ok(())
        }
        BlockCodec::Zstd(chunks) => {
            zstd::decompress_chunks_into(&buf[..spec.disk_len], chunks, dst)
        }
        BlockCodec::Rans => rans::decode_block_into(&buf[..spec.disk_len], dst),
        BlockCodec::RansMxfp8 => rans_mxfp8::decode_mxfp8_expert_into(&buf[..spec.disk_len], dst),
    }
}

#[cfg(test)]
mod tests {
    // The subject is the on-disk v2 container: writer, index validation and tamper refusals.
    // Fixtures are tiny synthetic blocks on disk. A firing unwrap/expect here IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::super::fixtures::tmpdir;
    use super::super::header::{F4_MAGIC, LayerDims};
    use super::*;

    const BYTES: usize = 400;
    const STRIDE: usize = VQ_ALIGN;
    const CHUNKS: u8 = 4;

    fn test_dims(count: usize) -> LayerDims {
        LayerDims {
            layer: 0,
            n_experts: count,
            expert_in: 16,
            moe_inter: 16,
            stride: STRIDE,
        }
    }

    fn header_v2(count: usize) -> ExpertHeader {
        ExpertHeader::new_v2(F4_MAGIC, test_dims(count), CHUNKS).unwrap()
    }

    fn geometry(count: usize) -> ExpertBlocks {
        ExpertBlocks {
            stride: STRIDE,
            bytes: BYTES,
            count,
        }
    }

    /// Block 0 and 2 are compressible repeats; block 1 is a pseudo-random sequence that zstd
    /// cannot shrink below `BYTES`, so the writer must fall back to raw.
    fn fill(e: usize, slot: &mut [u8]) -> Result<()> {
        match e {
            1 => {
                let mut x = 0x9E37_79B9u32;
                for b in slot.iter_mut() {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *b = (x >> 24) as u8;
                }
            }
            _ => {
                for (i, b) in slot.iter_mut().enumerate() {
                    *b = (i % 37 + e * 11) as u8;
                }
            }
        }
        Ok(())
    }

    fn parse_entry(bytes: &[u8], i: usize) -> IndexEntry {
        let b = &bytes[40 + i * INDEX_ENTRY_BYTES..40 + (i + 1) * INDEX_ENTRY_BYTES];
        IndexEntry {
            offset: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            disk_len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(b[12..16].try_into().unwrap()),
        }
    }

    fn dims(total: usize, file_len: u64) -> IndexDims {
        IndexDims {
            total_blocks: total,
            expert_bytes: BYTES,
            stride: STRIDE,
            codec: LayerCodec::Zstd(CHUNKS),
            file_len,
        }
    }

    #[test]
    fn data_start_matches_the_frozen_examples() {
        for (blocks, want) in [(128, 4096), (256, 8192), (384, 8192), (896, 16384)] {
            assert_eq!(data_start(blocks).unwrap(), want, "blocks {blocks}");
        }
    }

    fn write_test_layer(
        path: &str,
        header: ExpertHeader,
        geom: ExpertBlocks,
    ) -> Result<CompressedLayerStats> {
        write_compressed_expert_layer(
            CompressedLayerSpec {
                path,
                header,
                geometry: geom,
                level: zstd::DEFAULT_LEVEL,
            },
            fill,
        )
    }

    #[test]
    fn the_writer_round_trips_and_falls_back_to_raw_for_incompressible_blocks() {
        let dir = tmpdir("compressed_roundtrip");
        let path = format!("{dir}/L00.f4");
        let stats = write_test_layer(&path, header_v2(3), geometry(3)).unwrap();
        assert_eq!(stats.compressed_blocks, 2);
        assert_eq!(stats.raw_blocks, 1);
        assert_eq!(stats.raw_bytes, (3 * BYTES) as u64);
        assert!(stats.disk_bytes < stats.raw_bytes);

        let bytes = std::fs::read(&path).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let idx = read_and_validate_index(&mut f, dims(3, bytes.len() as u64)).unwrap();
        assert_eq!(idx.codec, LayerCodec::Zstd(CHUNKS));
        let flags: Vec<u32> = idx.entries.iter().map(|e| e.flags).collect();
        assert_eq!(flags, vec![FLAG_ZSTD, FLAG_RAW, FLAG_ZSTD]);
        assert_eq!(idx.entries[1].disk_len as usize, BYTES);
        assert!(
            idx.entries
                .iter()
                .all(|e| (e.offset as usize).is_multiple_of(VQ_ALIGN))
        );

        for (e, entry) in idx.entries.iter().enumerate() {
            let mut want = vec![0u8; BYTES];
            fill(e, &mut want).unwrap();
            let spec = ExpertReadSpec {
                fd: 0,
                begin: entry.offset as usize,
                disk_len: entry.disk_len as usize,
                raw_len: BYTES,
                codec: if entry.flags == FLAG_ZSTD {
                    BlockCodec::Zstd(CHUNKS)
                } else {
                    BlockCodec::Raw
                },
            };
            let mut got = vec![0u8; BYTES];
            let reader = std::fs::File::open(&path).unwrap();
            read_block_into(&reader, spec, &mut got).unwrap();
            assert_eq!(got, want, "block {e}");
        }
    }

    type Mutation = Box<dyn Fn(&mut Vec<u8>)>;

    fn index_mutations() -> Vec<(&'static str, Mutation)> {
        let e1 = 40 + INDEX_ENTRY_BYTES;
        let put_u64 =
            |b: &mut Vec<u8>, at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        let put_u32 =
            |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        vec![
            (
                "duplicate-offset",
                Box::new(move |b| put_u64(b, e1, parse_entry(b, 0).offset)),
            ),
            (
                "overlap",
                Box::new(move |b| put_u64(b, e1, parse_entry(b, 0).offset + 8)),
            ),
            (
                "unaligned",
                Box::new(move |b| put_u64(b, e1, parse_entry(b, 1).offset + 1)),
            ),
            (
                "disk_len-gt-stride",
                Box::new(move |b| put_u32(b, e1 + 8, (STRIDE + 1) as u32)),
            ),
            ("unknown-flags", Box::new(move |b| put_u32(b, e1 + 12, 7))),
            (
                "rans-under-zstd",
                Box::new(move |b| put_u32(b, e1 + 12, FLAG_RANS)),
            ),
            (
                "raw-short",
                Box::new(move |b| put_u32(b, e1 + 8, (BYTES - 1) as u32)),
            ),
            (
                "zstd-not-smaller",
                Box::new(move |b| put_u32(b, 48, BYTES as u32)),
            ),
            ("zstd-short-table", Box::new(move |b| put_u32(b, 48, 3))),
        ]
    }

    #[test]
    fn malformed_indices_are_all_refused() {
        let dir = tmpdir("compressed_index_bad");
        let path = format!("{dir}/L00.f4");
        write_test_layer(&path, header_v2(3), geometry(3)).unwrap();
        let good = std::fs::read(&path).unwrap();
        let check = |name: &str, bytes: &[u8]| check_index_bytes(&dir, name, bytes, dims);
        assert!(check("good", &good).is_ok());
        for (name, mutate) in index_mutations() {
            let mut b = good.clone();
            mutate(&mut b);
            assert!(
                check(name, &b).is_err(),
                "{name} accepted a malformed index"
            );
        }
        let bad_dims = [
            dims(3, (good.len() - VQ_ALIGN) as u64),
            IndexDims {
                expert_bytes: 100,
                codec: LayerCodec::Zstd(255),
                ..dims(3, good.len() as u64)
            },
            dims(3, 40),
        ];
        for bad in bad_dims {
            let mut f = std::fs::File::open(&path).unwrap();
            assert!(read_and_validate_index(&mut f, bad).is_err());
        }
    }

    #[test]
    fn the_writer_refuses_bad_headers_and_geometry() {
        let dir = tmpdir("compressed_writer_bad");
        let path = format!("{dir}/L00.f4");
        let v1 = ExpertHeader::new(F4_MAGIC, test_dims(1));
        let too_many_chunks = ExpertHeader::new_v2(F4_MAGIC, test_dims(1), 0xFF).unwrap();
        let small = ExpertBlocks {
            stride: STRIDE,
            bytes: 100,
            count: 1,
        };
        for (hdr, geom) in [(v1, geometry(1)), (too_many_chunks, small)] {
            assert!(write_test_layer(&path, hdr, geom).is_err());
        }
        assert!(!std::path::Path::new(&path).exists());
    }

    const V3_BYTES: usize = 64 * 1024;

    fn v3_header(count: usize) -> ExpertHeader {
        ExpertHeader::new_v3(
            F4_MAGIC,
            LayerDims {
                stride: V3_BYTES,
                ..test_dims(count)
            },
        )
    }

    fn check_index_bytes(
        dir: &str,
        name: &str,
        bytes: &[u8],
        mk: fn(usize, u64) -> IndexDims,
    ) -> Result<LayerIndex> {
        let p = format!("{dir}/{name}");
        std::fs::write(&p, bytes).unwrap();
        let mut f = std::fs::File::open(&p).unwrap();
        read_and_validate_index(&mut f, mk(3, bytes.len() as u64))
    }

    fn v3_dims(total: usize, file_len: u64) -> IndexDims {
        IndexDims {
            total_blocks: total,
            expert_bytes: V3_BYTES,
            stride: V3_BYTES,
            codec: LayerCodec::Rans,
            file_len,
        }
    }

    #[test]
    fn v3_writer_and_index_round_trip_and_refuse_bad_entries() {
        let dir = tmpdir("compressed_v3");
        let path = format!("{dir}/L00.f4");
        let geometry = ExpertBlocks {
            stride: V3_BYTES,
            bytes: V3_BYTES,
            count: 3,
        };
        let stats = write_rans_expert_layer(
            CompressedLayerSpec::default_level(&path, v3_header(3), geometry),
            fill,
        )
        .unwrap();
        assert_eq!((stats.compressed_blocks, stats.raw_blocks), (2, 1));
        let good = std::fs::read(&path).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let idx = read_and_validate_index(&mut f, v3_dims(3, good.len() as u64)).unwrap();
        assert_eq!(idx.codec, LayerCodec::Rans);
        let flags: Vec<u32> = idx.entries.iter().map(|e| e.flags).collect();
        assert_eq!(flags, vec![FLAG_RANS, FLAG_RAW, FLAG_RANS]);
        assert!(idx.entries[0].disk_len.is_multiple_of(4));
        let check = |name: &str, bytes: &[u8]| check_index_bytes(&dir, name, bytes, v3_dims);
        let mut wrong = good.clone();
        wrong[52..56].copy_from_slice(&FLAG_ZSTD.to_le_bytes());
        assert!(check("wrong-flag", &wrong).is_err());
        let mut odd = good.clone();
        let old = u32::from_le_bytes(odd[48..52].try_into().unwrap());
        odd[48..52].copy_from_slice(&(old + 1).to_le_bytes());
        assert!(check("odd-len", &odd).is_err());
        let v2 = ExpertHeader::new_v2(F4_MAGIC, test_dims(3), CHUNKS).unwrap();
        let bad = CompressedLayerSpec {
            path: &path,
            header: v2,
            geometry,
            level: zstd::DEFAULT_LEVEL,
        };
        assert!(write_rans_expert_layer(bad, fill).is_err());
    }
}
