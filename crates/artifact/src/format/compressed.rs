//! ExpertHeader v2/v3/v4: an indexed block container where every routed or shared expert block
//! is stored raw (`FLAG_RAW`) or compressed — chunked zstd (`FLAG_ZSTD`) in v2, Wave32 rANS
//! (`FLAG_RANS`) in v3, fused MXFP8 rANS (`FLAG_RANS_MXFP8`) in v4, fused FP8 rANS (`FLAG_RANS_FP8`) in v6.
//!
//! The index table starts at byte 40 — right after the fixed 40-byte [`ExpertHeader`] — and
//! holds one 16-byte [`IndexEntry`] per block (`0..total_blocks`). Data begins at
//! [`data_start`], aligned up to [`VQ_ALIGN`] so every record is an O_DIRECT-aligned target.

use anyhow::{Context, Result, bail, ensure};
use std::io::{Read, Seek, SeekFrom, Write};

use super::header::{EXPERT_HEADER_BYTES, ExpertHeader};
use super::regions::DiskSpan;
use crate::quant::{ExpertBlocks, VQ_ALIGN};
use crate::rans::{self, RANS_RECORD_HEADER_BYTES};
use crate::rans_fp8::{self, FFP8_HEADER_BYTES};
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
/// Block is a rANS-head record (v5): a `RAN4` record of the block's first `head` raw bytes, then
/// the remaining raw bytes stored verbatim — see [`BlockCodec::RansHead`].
pub const FLAG_RANS_HEAD: u32 = 4;
/// Block is a fused FP8 Wave32 rANS record (`FFP8`, `disk_len >= 32 && disk_len < expert_bytes`).
pub const FLAG_RANS_FP8: u32 = 5;

/// Compression codec a layer file's compressed blocks use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerCodec {
    /// Chunked zstd (v2), with the layer's chunks-per-block count.
    Zstd(u8),
    /// Wave32 11-bit 4×-ILP tiled rANS (`RAN4`, v3).
    Rans,
    /// Fused MXFP8 Wave32 11-bit 4-state rANS (v4, zero-scratch GPU GEMV).
    RansMxfp8,
    /// rANS head + raw tail (v5): the first `head` raw bytes of every block as one `RAN4` record,
    /// the rest verbatim after it.
    RansHead(u32),
    /// Fused FP8 Wave32 11-bit 4-state rANS (v6), one `FFP8` record per block.
    RansFp8,
}

impl LayerCodec {
    /// The index flag a block compressed with this codec carries.
    fn flag(self) -> u32 {
        match self {
            Self::Zstd(_) => FLAG_ZSTD,
            Self::Rans => FLAG_RANS,
            Self::RansMxfp8 => FLAG_RANS_MXFP8,
            Self::RansHead(_) => FLAG_RANS_HEAD,
            Self::RansFp8 => FLAG_RANS_FP8,
        }
    }

    /// The decode of a block compressed with this codec.
    fn block(self) -> BlockCodec {
        match self {
            Self::Zstd(k) => BlockCodec::Zstd(k),
            Self::Rans => BlockCodec::Rans,
            Self::RansMxfp8 => BlockCodec::RansMxfp8,
            Self::RansHead(h) => BlockCodec::RansHead(h),
            Self::RansFp8 => BlockCodec::RansFp8,
        }
    }
}

/// How one block's on-disk bytes decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockCodec {
    Raw,
    Zstd(u8),
    Rans,
    RansMxfp8,
    /// The block's first `head` raw bytes as one `RAN4` record, then its remaining
    /// `raw_len - head` bytes verbatim — so the record's length is `disk_len` minus that tail, and
    /// nothing else needs storing. A V4.1 expert's e8m0 scale run is its head (12.6% under rANS)
    /// and its e2m1 weights the tail (97% of raw under any order-0 coder, so kept as they are):
    /// one contiguous read per expert, decoded on the GPU from the bounce arena.
    RansHead(u32),
    RansFp8,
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

    pub fn is_rans_fp8(self) -> bool {
        matches!(self, Self::RansFp8)
    }

    /// Whether the record is one fused rANS expert, which a pool keeps whole and its kernels
    /// decode as they multiply.
    pub fn is_fused_rans(self) -> bool {
        self.is_rans_mxfp8() || self.is_rans_fp8()
    }

    /// Whether a block's decode runs on the GPU straight out of the read's bounce window, which
    /// must then be HIP-pinned.
    pub fn gpu_decodes_from_bounce(self) -> bool {
        matches!(self, Self::Rans | Self::RansHead(_))
    }

    /// Decode one block's on-disk `record` into `dst`, which is the block's raw length. A raw
    /// record lands as it is.
    pub fn decode_into(self, record: &[u8], dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Raw => {
                let src = record.get(..dst.len()).with_context(|| {
                    format!("raw block of {} bytes has only {}", dst.len(), record.len())
                })?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::Zstd(chunks) => zstd::decompress_chunks_into(record, chunks, dst),
            Self::Rans => rans::decode_block_into(record, dst),
            Self::RansMxfp8 => rans_mxfp8::decode_mxfp8_expert_into(record, dst),
            Self::RansFp8 => rans_fp8::decode_fp8_expert_into(record, dst),
            Self::RansHead(head) => {
                let (rec, tail) =
                    record.split_at(rans_head_record_len(record.len(), dst.len(), head)?);
                let (head_dst, tail_dst) = dst.split_at_mut(head as usize);
                rans::decode_block_into(rec, head_dst)?;
                tail_dst.copy_from_slice(tail);
                Ok(())
            }
        }
    }

    /// Chunks per block for [`Self::Zstd`], `0` for every other codec.
    pub fn zstd_chunks(self) -> u8 {
        match self {
            Self::Zstd(k) => k,
            Self::Raw | Self::Rans | Self::RansMxfp8 | Self::RansHead(_) | Self::RansFp8 => 0,
        }
    }
}

/// The `RAN4` record's length inside a rANS-head block of `disk_len` bytes that decodes to
/// `raw_len`, whose first `head` raw bytes are the record's: what the verbatim tail leaves. The
/// one statement of that cut, so the CPU decode, the GPU transfer and the index check cannot
/// make it at different places.
pub fn rans_head_record_len(disk_len: usize, raw_len: usize, head: u32) -> Result<usize> {
    let tail = raw_len.checked_sub(head as usize);
    tail.and_then(|t| disk_len.checked_sub(t))
        .filter(|&r| r >= RANS_RECORD_HEADER_BYTES && r.is_multiple_of(4))
        .with_context(|| {
            format!(
                "a rANS-head block of {disk_len} bytes cannot hold a record of head {head} and \
                 the tail of a {raw_len}-byte block"
            )
        })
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

    /// How this block decodes in a layer whose compressed blocks use `layer`: the one map
    /// from index flags to codecs, refusing a flag that is unknown or illegal under `layer`.
    pub fn codec(self, layer: LayerCodec) -> Result<BlockCodec> {
        match self.flags {
            FLAG_RAW => Ok(BlockCodec::Raw),
            f if f == layer.flag() => Ok(layer.block()),
            FLAG_ZSTD | FLAG_RANS | FLAG_RANS_MXFP8 | FLAG_RANS_FP8 => {
                bail!("flag {} is illegal under {layer:?} codec", self.flags)
            }
            other => bail!("unknown flags {other}"),
        }
    }
}

/// A validated index table plus the codec shared by every compressed block.
#[derive(Debug)]
pub struct LayerIndex {
    pub codec: LayerCodec,
    pub entries: Vec<IndexEntry>,
}

impl LayerIndex {
    /// Block `block`'s on-disk span: its record, decoding to `raw_len` bytes by its codec.
    pub fn span(&self, block: usize, raw_len: usize) -> Result<DiskSpan> {
        let e = *self
            .entries
            .get(block)
            .with_context(|| format!("block {block} not in index"))?;
        Ok(DiskSpan {
            begin: usize::try_from(e.offset).context("block offset exceeds usize")?,
            len: e.disk_len as usize,
            raw_len,
            codec: e
                .codec(self.codec)
                .with_context(|| format!("block {block}"))?,
        })
    }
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

/// Validate one block's `disk_len` against its codec's legal range under `dims`.
fn check_entry_len(i: usize, e: IndexEntry, dims: IndexDims) -> Result<()> {
    let disk_len = e.disk_len as usize;
    let bytes = dims.expert_bytes;
    match e.codec(dims.codec).with_context(|| format!("block {i}"))? {
        BlockCodec::Raw => ensure!(
            disk_len == bytes,
            "block {i}: raw disk_len {disk_len} != expert bytes {bytes}"
        ),
        BlockCodec::Zstd(chunks) => {
            let k = usize::from(chunks);
            ensure!(
                disk_len >= k * 4 && disk_len < bytes,
                "block {i}: zstd disk_len {disk_len} outside {}..{bytes}",
                k * 4
            );
        }
        BlockCodec::RansHead(head) => {
            rans_head_record_len(disk_len, bytes, head).with_context(|| format!("block {i}"))?;
            ensure!(
                disk_len < bytes,
                "block {i}: rANS-head disk_len {disk_len} does not shrink {bytes}"
            );
        }
        c @ (BlockCodec::Rans | BlockCodec::RansMxfp8 | BlockCodec::RansFp8) => {
            let floor = match c {
                BlockCodec::RansMxfp8 => FMX8_HEADER_BYTES,
                BlockCodec::RansFp8 => FFP8_HEADER_BYTES,
                _ => RANS_RECORD_HEADER_BYTES,
            };
            ensure!(
                disk_len >= floor && disk_len < bytes && disk_len.is_multiple_of(4),
                "block {i}: invalid {c:?} disk_len {disk_len} (expert bytes {bytes})"
            );
        }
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
    let entry = IndexEntry::new(offset, disk_len, flags);
    check_entry_len(i, entry, dims)?;
    let aligned_end = offset
        .checked_add(align_up(disk_len as u64)?)
        .context("block aligned end overflow")?;
    ensure!(
        aligned_end <= dims.file_len,
        "block {i}: aligned end {aligned_end} exceeds file length {}",
        dims.file_len
    );
    Ok((entry, aligned_end))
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

impl std::fmt::Display for CompressedLayerStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pct = match self.raw_bytes {
            0 => 0.0,
            raw => 100.0 * self.disk_bytes as f64 / raw as f64,
        };
        write!(
            f,
            "raw {} bytes, disk {} bytes ({pct:.1}%), {} compressed / {} raw blocks",
            self.raw_bytes, self.disk_bytes, self.compressed_blocks, self.raw_blocks
        )
    }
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

/// Write one indexed layer file (v2 chunked-zstd to v6 fused FP8 rANS) from
/// `spec`, atomically via `<path>.<pid>.part` + rename.
///
/// `fill` receives each block index and a buffer of `geometry.bytes` bytes that it MUST fill
/// completely. Each block is compressed on its own with [`zstd::compress_chunks`] (v2) or
/// the header's codec; if the compressed record is not smaller than raw or does not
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
    let codec = header.layer_codec()?.with_context(|| {
        format!(
            "write_compressed_expert_layer requires an indexed (v2 to v6) header, got version {}",
            header.version
        )
    })?;
    match codec {
        LayerCodec::Zstd(chunks) => ensure!(
            usize::from(chunks) <= geometry.bytes,
            "invalid v2 geometry: chunks={chunks}, bytes={}",
            geometry.bytes
        ),
        LayerCodec::RansHead(_) => {}
        LayerCodec::Rans | LayerCodec::RansMxfp8 | LayerCodec::RansFp8 => ensure!(
            header.reserved == 0,
            "v{} header reserved {:#x} must be zero",
            header.version,
            header.reserved
        ),
    }
    ensure!(
        geometry.bytes <= geometry.stride,
        "expert bytes {} > stride {}",
        geometry.bytes,
        geometry.stride
    );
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

/// One whole expert as a fused codec's record, at the header's dims.
fn fused_record(
    encode: fn(&[u8], usize, usize) -> Result<Vec<u8>>,
    raw: &[u8],
    header: &ExpertHeader,
) -> Result<Option<Vec<u8>>> {
    let (expert_in, moe_inter) = (header.expert_in as usize, header.moe_inter as usize);
    encode(raw, expert_in, moe_inter).map(Some)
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
        LayerCodec::RansMxfp8 => fused_record(rans_mxfp8::encode_mxfp8_expert, raw, header),
        LayerCodec::RansFp8 => fused_record(rans_fp8::encode_fp8_expert, raw, header),
        LayerCodec::RansHead(head) => {
            let (head, tail) = raw.split_at(head as usize);
            let mut record = rans::encode_block(head)?;
            record.extend_from_slice(tail);
            Ok(Some(record))
        }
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
                    (self.codec.flag(), c.as_slice())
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

#[cfg(test)]
mod tests;
