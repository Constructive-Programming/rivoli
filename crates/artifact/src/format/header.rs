//! The routed-expert layer file's 40-byte header, and the [`RoutedFmt`] that says which
//! container is being read.
//!
//! Between the writer ([`super::layer`]) and the reader ([`super::set`]) because both must
//! agree on it and neither owns it: the header is written from the same [`LayerDims`] the
//! reader later confronts the file with. That pairing is the entire defence against a
//! transposed `(expert_in, moe_inter)`, which keeps the byte count and so passes every
//! length check ever written.

use anyhow::{Context, Result, bail, ensure};

use super::compressed::LayerCodec;
use super::meta::FormatMeta;
use crate::quant::{
    f4_expert_bytes, f4_expert_stride, i4_expert_bytes, i4_expert_stride, mxfp8_expert_bytes,
    mxfp8_expert_stride, nvfp4_expert_bytes, nvfp4_expert_stride, vq_expert_bytes,
    vq_expert_stride,
};

// ── .vq3 / .i4 / .f4 / .mxfp8 expert files (streamed routed experts + resident shared) ──

/// Per-file header for a routed-expert layer file. Little-endian, 40 bytes, at the start
/// of the file. Self-describing: a dim/version mismatch or truncation fails loud on open.
///
/// **The dims are here because nothing else catches a transposition.** An expert's three
/// projections are `(moe_inter, expert_in) · 2 + (expert_in, moe_inter)`, so swapping the two
/// widths gives a file of EXACTLY the same size that passes every length check and streams
/// the wrong bytes. Which formats carry one, and why `.i4` does not, is
/// [`RoutedFmt::magic`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExpertHeader {
    /// [`VQ3_MAGIC`], [`F4_MAGIC`] or [`MXFP8_MAGIC`] — which format's blocks follow.
    pub magic: [u8; 4],
    pub version: u32,
    pub layer: u32,
    /// ROUTED experts. `.vq3` holds `n_experts + 1` blocks (the last is the shared
    /// expert); `.f4` and `.mxfp8` hold exactly `n_experts`, because V4's shared expert is
    /// fp8 e4m3 (not FP4) and Inkling-2-Small has none at all (see
    /// `quant::v4_expert_base`, and `RoutedFmt::has_shared`).
    pub n_experts: u32,
    pub expert_in: u32,
    pub moe_inter: u32,
    pub stride: u64, // per-expert O_DIRECT-aligned block stride
    pub reserved: u64,
}

pub const VQ3_MAGIC: [u8; 4] = *b"VQ3\0";
pub const F4_MAGIC: [u8; 4] = *b"FP4\0";
/// One e4m3 byte per weight under ue8m0 block scales — Inkling-2-Small's native routed
/// format ([`crate::quant::mxfp8`]). Distinct from [`F4_MAGIC`] although both spend one
/// scale byte per 32 weights: the packed span is twice as long, so the two files differ in
/// LENGTH too and the magic is the check that says which one this is.
pub const MXFP8_MAGIC: [u8; 4] = *b"MX8\0";
/// Inkling 2 Mini's vendor NVFP4 blocks, stored verbatim ([`crate::quant::nvfp4`]): e2m1 codes
/// under e4m3 scales per 16 plus a factor tail. Its own magic because an `.f4` block of the same
/// dims differs only in its scale grid (one byte per 32, not per 16) and its missing tail.
pub const NVFP4_MAGIC: [u8; 4] = *b"NV4\0";
/// Block-128 FP8 experts in a snapshot's slot layout (a v6 copy).
pub const FP8_MAGIC: [u8; 4] = *b"FP8\0";
pub const EXPERT_HEADER_BYTES: usize = 40;

impl ExpertHeader {
    /// Version 1: fixed-stride blocks, `reserved == 0`.
    pub const VERSION_V1: u32 = FormatMeta::VERSION;
    /// Version 2: indexed blocks, each raw or chunked-zstd, `reserved` carries chunk count.
    pub const VERSION_V2: u32 = 2;
    /// Version 3: indexed blocks, each raw or Wave32 rANS (`FLAG_RANS`), `reserved == 0`.
    pub const VERSION_V3: u32 = 3;
    /// Version 4: indexed MXFP8 blocks, each raw or fused Wave32 rANS (`FLAG_RANS_MXFP8`),
    /// `reserved == 0`.
    pub const VERSION_V4: u32 = 4;
    /// Version 5: indexed `.f4` blocks in an upstream SNAPSHOT's slot layout (scale run first),
    /// each raw or a rANS-head record (`FLAG_RANS_HEAD`); `reserved` is the head's raw length, a
    /// nonzero multiple of the O_DIRECT block inside the stride. Opened only beside the snapshot
    /// it was made from (`ExpertSet::open_copy`), which supplies the slot layout.
    pub const VERSION_V5: u32 = 5;
    /// Version 6: indexed `.fp8` blocks in an upstream snapshot's slot layout, each a fused FP8
    /// Wave32 rANS record (`FLAG_RANS_FP8`); `reserved == 0`. Opened only beside its snapshot,
    /// like v5.
    pub const VERSION_V6: u32 = 6;

    /// A header for one layer file. `stride` is the value the WRITER indexes blocks with,
    /// passed in rather than re-derived here: re-deriving would let the header disagree
    /// with the file it describes and still look self-consistent.
    pub fn new(magic: [u8; 4], d: LayerDims) -> Self {
        let (layer, n_experts) = (d.layer, d.n_experts);
        let (expert_in, moe_inter, stride) = (d.expert_in, d.moe_inter, d.stride);
        Self {
            magic,
            version: FormatMeta::VERSION,
            layer: layer as u32,
            n_experts: n_experts as u32,
            expert_in: expert_in as u32,
            moe_inter: moe_inter as u32,
            stride: stride as u64,
            reserved: 0,
        }
    }

    /// A version-2 header for `chunks` chunks per expert block (stored in `reserved`'s low
    /// byte; upper 56 bits must stay zero). Refuses a zero chunk count.
    pub fn new_v2(magic: [u8; 4], d: LayerDims, chunks: u8) -> Result<Self> {
        ensure!(chunks >= 1, "chunked-zstd header requires chunks >= 1");
        let mut h = Self::new(magic, d);
        h.version = Self::VERSION_V2;
        h.reserved = u64::from(chunks);
        Ok(h)
    }

    /// A version-3 header for a Wave32 rANS layer file; `reserved` is zero.
    pub fn new_v3(magic: [u8; 4], d: LayerDims) -> Self {
        let mut h = Self::new(magic, d);
        h.version = Self::VERSION_V3;
        h.reserved = 0;
        h
    }

    /// A version-4 header for a fused MXFP8 Wave32 rANS layer file; `reserved` is zero.
    pub fn new_v4(magic: [u8; 4], d: LayerDims) -> Self {
        let mut h = Self::new(magic, d);
        h.version = Self::VERSION_V4;
        h.reserved = 0;
        h
    }

    /// A version-5 header for a rANS-head copy whose first `head` raw bytes are rANS-coded.
    pub fn new_v5(magic: [u8; 4], d: LayerDims, head: u32) -> Self {
        let mut h = Self::new(magic, d);
        h.version = Self::VERSION_V5;
        h.reserved = u64::from(head);
        h
    }

    /// A version-6 header for a fused FP8 Wave32 rANS copy; `reserved` is zero.
    pub fn new_v6(magic: [u8; 4], d: LayerDims) -> Self {
        let mut h = Self::new(magic, d);
        h.version = Self::VERSION_V6;
        h
    }

    /// Chunks per expert block: `0` for versions 1 and 3 to 6; for version 2 validates the reserved
    /// encoding (`reserved >> 8 == 0`, low byte >= 1) and returns the low byte.
    pub fn chunks_per_block(&self) -> Result<u8> {
        match self.version {
            Self::VERSION_V1
            | Self::VERSION_V3
            | Self::VERSION_V4
            | Self::VERSION_V5
            | Self::VERSION_V6 => Ok(0),
            Self::VERSION_V2 => {
                ensure!(
                    self.reserved >> 8 == 0,
                    "v2 header reserved {:#x} has nonzero upper bits",
                    self.reserved
                );
                let chunks = (self.reserved & 0xFF) as u8;
                ensure!(chunks >= 1, "v2 header chunks_per_block is 0");
                Ok(chunks)
            }
            other => bail!("unsupported expert header version {other}"),
        }
    }

    /// The codec an indexed (v2 to v6) layer file's compressed blocks use; `None` for a v1
    /// file, whose blocks sit at a fixed stride.
    pub fn layer_codec(&self) -> Result<Option<LayerCodec>> {
        Ok(match self.version {
            Self::VERSION_V1 => None,
            Self::VERSION_V2 => Some(LayerCodec::Zstd(self.chunks_per_block()?)),
            Self::VERSION_V3 => Some(LayerCodec::Rans),
            Self::VERSION_V4 => Some(LayerCodec::RansMxfp8),
            Self::VERSION_V5 => Some(LayerCodec::RansHead(
                u32::try_from(self.reserved).context("v5 head exceeds u32")?,
            )),
            Self::VERSION_V6 => Some(LayerCodec::RansFp8),
            other => bail!("unsupported expert header version {other}"),
        })
    }

    /// Serialize to the 40-byte on-disk header.
    pub fn to_bytes(&self) -> [u8; EXPERT_HEADER_BYTES] {
        let mut b = [0u8; EXPERT_HEADER_BYTES];
        b[0..4].copy_from_slice(&self.magic);
        b[4..8].copy_from_slice(&self.version.to_le_bytes());
        b[8..12].copy_from_slice(&self.layer.to_le_bytes());
        b[12..16].copy_from_slice(&self.n_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.expert_in.to_le_bytes());
        b[20..24].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[24..32].copy_from_slice(&self.stride.to_le_bytes());
        b[32..40].copy_from_slice(&self.reserved.to_le_bytes());
        b
    }

    /// Parse and validate a layer file's header against the format the CALLER is reading
    /// for.
    ///
    /// The magic is a parameter rather than a constant because it is the only thing that
    /// separates a `.vq3` from an `.f4` up front, and the two differ in BLOCK COUNT as well
    /// as in content: reading one as the other addresses a whole expert stride past the end,
    /// or stops one short. It is the discriminant the length check alone cannot be.
    ///
    /// `fmt` rather than a `(magic, extension)` pair, so the two cannot be mismatched by a
    /// caller. A headerless format simply has no magic to check ([`RoutedFmt::magic`]).
    /// Takes the array, not a slice: the length check this used to carry became a
    /// compile-time truth once both callers switched to `[u8; EXPERT_HEADER_BYTES]` (the
    /// 40-byte read below, and `to_bytes()` in the tests). A guard that cannot fire is
    /// worse than none, so the type carries the length instead.
    pub fn from_bytes(b: &[u8; EXPERT_HEADER_BYTES], fmt: RoutedFmt) -> Result<Self> {
        let h = Self {
            magic: b[0..4].try_into()?,
            version: u32::from_le_bytes(b[4..8].try_into()?),
            layer: u32::from_le_bytes(b[8..12].try_into()?),
            n_experts: u32::from_le_bytes(b[12..16].try_into()?),
            expert_in: u32::from_le_bytes(b[16..20].try_into()?),
            moe_inter: u32::from_le_bytes(b[20..24].try_into()?),
            stride: u64::from_le_bytes(b[24..32].try_into()?),
            reserved: u64::from_le_bytes(b[32..40].try_into()?),
        };
        if let Some(want) = fmt.magic() {
            ensure!(
                h.magic == want,
                "expected .{} magic {want:?}, file has {:?}",
                fmt.ext(),
                h.magic
            );
        }
        h.check_version(fmt)?;
        Ok(h)
    }

    /// The version-specific half of [`Self::from_bytes`]: a known version, its `reserved` encoding,
    /// and the formats that may carry it.
    fn check_version(&self, fmt: RoutedFmt) -> Result<()> {
        match self.version {
            Self::VERSION_V1 => {}
            Self::VERSION_V2 => {
                ensure!(
                    fmt.magic().is_some(),
                    ".i4 is headerless and cannot carry a v2 header"
                );
                self.chunks_per_block()?;
            }
            Self::VERSION_V3 => {
                ensure!(
                    fmt.magic().is_some(),
                    ".i4 is headerless and cannot carry a v3 header"
                );
                ensure!(
                    self.reserved == 0,
                    "v3 header reserved {:#x} must be zero",
                    self.reserved
                );
            }
            Self::VERSION_V4 => self.check_fused(fmt, RoutedFmt::MxFp8, "MXFP8")?,
            Self::VERSION_V6 => self.check_fused(fmt, RoutedFmt::Fp8, "FP8")?,
            Self::VERSION_V5 => {
                let head = self.reserved;
                ensure!(
                    fmt == RoutedFmt::F4
                        && head > 0
                        && head.is_multiple_of(crate::quant::VQ_ALIGN as u64)
                        && head < self.stride,
                    "v5 rANS-head header needs an .f4 file and a nonzero block-aligned head inside \
                     the {}-byte stride; got .{} with head {head}",
                    self.stride,
                    fmt.ext()
                );
            }
            other => bail!(
                ".{} version {other} is not one of {}..={}",
                fmt.ext(),
                Self::VERSION_V1,
                Self::VERSION_V6
            ),
        }
        Ok(())
    }

    /// A fused-codec header (v4, v6): its one format, and nothing in `reserved`.
    fn check_fused(&self, fmt: RoutedFmt, only: RoutedFmt, codec: &str) -> Result<()> {
        let v = self.version;
        ensure!(
            fmt == only,
            ".{} cannot carry a v{v} fused-{codec} header",
            fmt.ext()
        );
        ensure!(
            self.reserved == 0,
            "v{v} header reserved {:#x} must be zero",
            self.reserved
        );
        Ok(())
    }
}

/// Which container a routed-expert set is opened as.
///
/// A `bool` (`i4: true/false`) while there were two, and the bool could not have carried
/// the property that actually separates the third: **`.f4` holds `n_experts` blocks and NO
/// shared one.** V4's shared expert is `F8_E4M3` at 128×128, not FP4 (see
/// [`crate::quant::v4_expert_base`]), so it cannot share a file with FP4 blocks —
/// it rides `resident.safetensors` instead. Verified against the shipped artifact:
/// `L00.f4` is `4096 + 256 × 13369344 = 3422556160` bytes exactly, so the `n_experts + 1`
/// this replaced demanded 13.37 MB that is not in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedFmt {
    Vq3,
    I4,
    F4,
    /// Inkling-2-Small's MXFP8 blocks: one e4m3 byte per weight, one ue8m0 byte per 32 along
    /// the input dim. Like [`Self::F4`] it carries `n_experts` blocks and NO shared one —
    /// Small ships `n_shared_experts 0`, so there is no block to place.
    MxFp8,
    /// Inkling 2 Mini's vendor NVFP4 blocks for layers 0–19, verbatim ([`crate::quant::nvfp4`]):
    /// `n_experts` blocks, no shared one, a 16-byte factor tail after each block's down scales.
    Nvfp4,
    /// FP8 e4m3 weights with one F32 inverse scale per 128x128 tile, as an upstream FP8
    /// checkpoint ships a gated MLP. Read from a snapshot in place ([`super::expert::FP8_NAMING`];
    /// the slot is `super::expert::fp8_slot`), or from the v6 copy of one. No shared block.
    Fp8,
}

impl RoutedFmt {
    /// The per-layer file's extension. Public because it is also how a routed FORMAT
    /// names itself in a log line or an error — `RoutedPool` reports its tier with it.
    pub fn ext(self) -> &'static str {
        match self {
            RoutedFmt::Vq3 => "vq3",
            RoutedFmt::I4 => "i4",
            RoutedFmt::F4 => "f4",
            RoutedFmt::MxFp8 => "mxfp8",
            RoutedFmt::Nvfp4 => "nvfp4",
            RoutedFmt::Fp8 => "fp8",
        }
    }

    /// The group-scale span this format's expert rows are quantized in, which both of an
    /// expert's input widths must divide (`schema::ensure_group_aligned`).
    ///
    /// Here rather than as a `(usize, &str)` pair at the check: the size checked and the
    /// constant named in the refusal were two arguments nothing tied together (2026-11-20).
    pub(crate) fn group(self) -> usize {
        self.named_group().0
    }

    /// The constant [`Self::group`] reads, as the refusal quotes it.
    pub(crate) fn group_name(self) -> &'static str {
        self.named_group().1
    }

    /// [`Self::group`] and [`Self::group_name`] from one token per format.
    fn named_group(self) -> (usize, &'static str) {
        macro_rules! named {
            ($c:ident) => {
                (crate::quant::$c, stringify!($c))
            };
        }
        match self {
            RoutedFmt::Vq3 => named!(VQ_GROUP),
            RoutedFmt::I4 => named!(I4_GROUP),
            RoutedFmt::F4 => named!(F4_GROUP),
            RoutedFmt::MxFp8 => named!(MXFP8_GROUP),
            RoutedFmt::Nvfp4 => named!(NVFP4_GROUP),
            RoutedFmt::Fp8 => named!(FP8_BLOCK),
        }
    }

    /// The magic the file's header must carry, or `None` for the headerless `.i4`.
    /// `.i4` gets away without one only because it is a twin of a `.vq3` that was already
    /// validated against the same dims; `.vq3` and `.f4` are standalone and carry one.
    pub fn magic(self) -> Option<[u8; 4]> {
        match self {
            RoutedFmt::Vq3 => Some(VQ3_MAGIC),
            RoutedFmt::I4 => None,
            RoutedFmt::Fp8 => Some(FP8_MAGIC),
            RoutedFmt::F4 => Some(F4_MAGIC),
            RoutedFmt::MxFp8 => Some(MXFP8_MAGIC),
            RoutedFmt::Nvfp4 => Some(NVFP4_MAGIC),
        }
    }

    /// Byte offset of block 0. Derived from [`Self::magic`] rather than tabulated beside
    /// it: "has a header" and "reserves an aligned block for it" are the same fact.
    pub(super) fn hbytes(self) -> usize {
        match self.magic() {
            Some(_) => crate::quant::VQ_ALIGN,
            None => 0,
        }
    }

    /// Whether a shared-expert block follows the `n_experts` routed ones.
    ///
    /// **The one definition of that fact.** [`super::set::ExpertSet::open_routed`] sizes the file with it and
    /// [`super::set::ExpertSet::shared_block`] refuses without it, so a format cannot be sized for a
    /// shared block it does not have, or refuse to hand back one it does. Before `.f4` this
    /// lived only as a hard-coded `n_experts + 1` inside the length check — which is
    /// exactly the pair the old `from_bytes` error told S3 to relax together.
    pub(super) fn has_shared(self) -> bool {
        match self {
            RoutedFmt::Vq3 | RoutedFmt::I4 => true,
            // `.f4` and `.mxfp8` both hold `n_experts` blocks and stop: V4's shared expert is
            // fp8 e4m3 at full width, and Small ships `n_shared_experts 0` outright.
            RoutedFmt::F4 | RoutedFmt::MxFp8 | RoutedFmt::Nvfp4 | RoutedFmt::Fp8 => false,
        }
    }

    /// Blocks in one layer file: the routed experts, plus the shared one where the format
    /// has one.
    pub fn total_blocks(self, n_experts: usize) -> usize {
        n_experts + usize::from(self.has_shared())
    }

    /// The six byte offsets of this format's projections inside one expert block, in
    /// descriptor field order. Beside [`Self::geometry`] because the block SIZE and the
    /// layout INSIDE it are one fact about a format — and because **no downstream check can
    /// catch them being paired wrongly.** `.f4` and `.i4` tile a block identically for 25% of
    /// all `i_dim` (`ceil(i/32) == 4·ceil(i/128)`, i.e. `i mod 128 ∈ {0} ∪ {97..127}`), both
    /// models' dimensions included; `quant::f4_slot_offsets` has the arithmetic. Derived here,
    /// so the pairing is unrepresentable rather than merely warned about.
    pub(super) fn slot_offsets(self, expert_in: usize, moe_inter: usize) -> [usize; 6] {
        use crate::quant::{
            f4_slot_offsets, i4_slot_offsets, mxfp8_slot_offsets, nvfp4_slot_offsets,
            vq_slot_offsets,
        };
        match self {
            RoutedFmt::Vq3 => vq_slot_offsets(expert_in, moe_inter),
            RoutedFmt::I4 => i4_slot_offsets(expert_in, moe_inter),
            RoutedFmt::F4 => f4_slot_offsets(expert_in, moe_inter),
            RoutedFmt::MxFp8 => mxfp8_slot_offsets(expert_in, moe_inter),
            RoutedFmt::Nvfp4 => nvfp4_slot_offsets(expert_in, moe_inter),
            RoutedFmt::Fp8 => super::expert::fp8_slot(expert_in, moe_inter).1,
        }
    }

    /// `(per-expert O_DIRECT-aligned stride, useful bytes in one block)`.
    pub fn geometry(self, expert_in: usize, moe_inter: usize) -> (usize, usize) {
        match self {
            RoutedFmt::Vq3 => (
                vq_expert_stride(expert_in, moe_inter),
                vq_expert_bytes(expert_in, moe_inter),
            ),
            RoutedFmt::I4 => (
                i4_expert_stride(expert_in, moe_inter),
                i4_expert_bytes(expert_in, moe_inter),
            ),
            RoutedFmt::F4 => (
                f4_expert_stride(expert_in, moe_inter),
                f4_expert_bytes(expert_in, moe_inter),
            ),
            RoutedFmt::MxFp8 => (
                mxfp8_expert_stride(expert_in, moe_inter),
                mxfp8_expert_bytes(expert_in, moe_inter),
            ),
            RoutedFmt::Nvfp4 => (
                nvfp4_expert_stride(expert_in, moe_inter),
                nvfp4_expert_bytes(expert_in, moe_inter),
            ),
            RoutedFmt::Fp8 => {
                let (stride, proj) = super::expert::fp8_slot(expert_in, moe_inter);
                // Up's weights end the slot; the block padding after the scales is not useful.
                let scales = 3 * proj[1];
                (stride, scales + 3 * expert_in * moe_inter)
            }
        }
    }
}

/// The dims one layer file is confronted with at open — the CALLER's, not the file's own.
///
/// Grouped because the length check and the header check have to be made against the same five
/// numbers. A transposed `(expert_in, moe_inter)` keeps the byte count, so the header is the
/// only thing that can catch it — and a header checked against different dims than the length
/// was would catch nothing.
/// The five dimensions a layer file's header and its reader must agree on — ONE struct
/// consumed by both `ExpertHeader::new` and the reader's expectation, so the writer and
/// the checker cannot hold different lists (they were two copies until jscpd matched the
/// pair, 2026-08-15).
#[derive(Clone, Copy)]
pub struct LayerDims {
    pub layer: usize,
    pub n_experts: usize,
    pub expert_in: usize,
    pub moe_inter: usize,
    pub stride: usize,
}

#[cfg(test)]
mod tests {
    // The subject is a 40-byte round trip and the magic that separates two formats of
    // identical shape, so the fixtures are built in memory and nothing here touches a file.
    // Crate-wide `unwrap`/`expect` are `deny`; a firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// The GLM-shaped layer dims both header tests use; stride is the one axis that
    /// differs per format, so it is the one parameter.
    fn dims_6144x2048(stride: usize) -> LayerDims {
        LayerDims {
            layer: 7,
            n_experts: 256,
            expert_in: 6144,
            moe_inter: 2048,
            stride,
        }
    }

    /// **The MXFP8 header's own round trip, and the magic as the ONLY discriminator against
    /// its two one-byte-scale siblings.** An `.f4` and an `.mxfp8` taken as each other put
    /// every projection but the first at the wrong address; a `.vq3` block is 15 MB against a
    /// 32.8 MB MXFP8 one. Each pairing below is a WELL-FORMED header of the other format, so a
    /// refusal is the magic and not a header that stopped parsing.
    #[test]
    fn mxfp8_header_roundtrips_and_is_refused_as_any_other_format() {
        let stride = mxfp8_expert_stride(4608, 2304);
        let h = ExpertHeader::new(
            MXFP8_MAGIC,
            LayerDims {
                layer: 47,
                n_experts: 384,
                expert_in: 4608,
                moe_inter: 2304,
                stride,
            },
        );
        let back = ExpertHeader::from_bytes(&h.to_bytes(), RoutedFmt::MxFp8).unwrap();
        assert_eq!(
            (back.magic, back.layer, back.n_experts, back.stride),
            (MXFP8_MAGIC, 47, 384, stride as u64)
        );
        for other in [RoutedFmt::Vq3, RoutedFmt::F4] {
            assert!(
                ExpertHeader::from_bytes(&h.to_bytes(), other).is_err(),
                "a {other:?} reader accepted .mxfp8 magic"
            );
        }
        let f4 = ExpertHeader::new(F4_MAGIC, dims_6144x2048(f4_expert_stride(6144, 2048)));
        assert!(ExpertHeader::from_bytes(&f4.to_bytes(), RoutedFmt::MxFp8).is_err());
        // And a corrupt magic inside an otherwise valid MXFP8 header is refused at its own
        // reader, so the refusal above is not merely "the other formats are wrong".
        let mut bad = h.to_bytes();
        bad[0] = b'X';
        assert!(ExpertHeader::from_bytes(&bad, RoutedFmt::MxFp8).is_err());
    }

    /// **g2's magic half: an `.nvfp4` file is refused by every other reader and accepts none of
    /// theirs.** An `.f4` block of the same dims differs from an NVFP4 one only in its scale grid
    /// and tail, so a length can coincide and the magic is the check. Each pairing is a
    /// well-formed header of the other format; the correct pairing still parses.
    #[test]
    fn nvfp4_header_is_refused_by_and_refuses_every_other_format() {
        let nv = ExpertHeader::new(NVFP4_MAGIC, dims_6144x2048(nvfp4_expert_stride(6144, 2048)));
        assert_eq!(
            ExpertHeader::from_bytes(&nv.to_bytes(), RoutedFmt::Nvfp4)
                .unwrap()
                .magic,
            NVFP4_MAGIC
        );
        for other in [RoutedFmt::Vq3, RoutedFmt::F4, RoutedFmt::MxFp8] {
            assert!(
                ExpertHeader::from_bytes(&nv.to_bytes(), other).is_err(),
                "a {other:?} reader accepted .nvfp4 magic"
            );
        }
        for magic in [F4_MAGIC, MXFP8_MAGIC, VQ3_MAGIC] {
            let h = ExpertHeader::new(magic, dims_6144x2048(nvfp4_expert_stride(6144, 2048)));
            assert!(ExpertHeader::from_bytes(&h.to_bytes(), RoutedFmt::Nvfp4).is_err());
        }
    }

    #[test]
    fn vq3_header_roundtrips() {
        let h = ExpertHeader::new(VQ3_MAGIC, dims_6144x2048(vq_expert_stride(6144, 2048)));
        let back = ExpertHeader::from_bytes(&h.to_bytes(), RoutedFmt::Vq3).unwrap();
        assert_eq!(back.magic, VQ3_MAGIC);
        assert_eq!(back.layer, 7);
        assert_eq!(back.n_experts, 256);
        assert_eq!(back.expert_in, 6144);
        assert_eq!(back.moe_inter, 2048);
        assert_eq!(back.stride, vq_expert_stride(6144, 2048) as u64);
        // a corrupt magic must fail
        let mut bad = h.to_bytes();
        bad[0] = b'X';
        assert!(ExpertHeader::from_bytes(&bad, RoutedFmt::Vq3).is_err());
        // …and so must a WELL-FORMED header of the other format. This is the check the
        // length test cannot make: a `.vq3` and an `.f4` of the same nominal dims differ
        // in block count, so accepting either magic addresses past the last expert.
        assert!(ExpertHeader::from_bytes(&h.to_bytes(), RoutedFmt::F4).is_err());
        let f4 = ExpertHeader::new(F4_MAGIC, dims_6144x2048(f4_expert_stride(6144, 2048)));
        assert!(ExpertHeader::from_bytes(&f4.to_bytes(), RoutedFmt::Vq3).is_err());
        // Bidirectional: the correct pairing still parses, so the two refusals above are
        // the magic and not a header that stopped round-tripping.
        assert_eq!(
            ExpertHeader::from_bytes(&f4.to_bytes(), RoutedFmt::F4)
                .unwrap()
                .magic,
            F4_MAGIC
        );
    }

    /// Version 2 carries `chunks_per_block` in the low byte of `reserved`; every malformed
    /// version/reserved combination is refused at parse as well as by `chunks_per_block`.
    #[test]
    fn v2_headers_roundtrip_and_refuse_bad_version_or_reserved() {
        let dims = dims_6144x2048(f4_expert_stride(6144, 2048));
        let v1 = ExpertHeader::new(F4_MAGIC, dims);
        assert_eq!(v1.chunks_per_block().unwrap(), 0);
        let v2 = ExpertHeader::new_v2(F4_MAGIC, dims, 16).unwrap();
        assert_eq!(v2.version, ExpertHeader::VERSION_V2);
        assert_eq!(v2.reserved, 16);
        let back = ExpertHeader::from_bytes(&v2.to_bytes(), RoutedFmt::F4).unwrap();
        assert_eq!(back.chunks_per_block().unwrap(), 16);

        assert!(ExpertHeader::new_v2(F4_MAGIC, dims, 0).is_err());
        let mut bytes = v2.to_bytes();
        bytes[32..40].copy_from_slice(&(1u64 << 8 | 16).to_le_bytes());
        assert!(ExpertHeader::from_bytes(&bytes, RoutedFmt::F4).is_err());
        bytes[32..40].copy_from_slice(&0u64.to_le_bytes());
        assert!(ExpertHeader::from_bytes(&bytes, RoutedFmt::F4).is_err());
        let mut bytes = v2.to_bytes();
        bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert!(ExpertHeader::from_bytes(&bytes, RoutedFmt::F4).is_err());
        // Headerless `.i4` can never be v2, and a magic mismatch still fails.
        assert!(ExpertHeader::from_bytes(&v2.to_bytes(), RoutedFmt::I4).is_err());
        assert!(ExpertHeader::from_bytes(&v2.to_bytes(), RoutedFmt::MxFp8).is_err());
        let mut bad = v2;
        bad.reserved = 1u64 << 8;
        assert!(bad.chunks_per_block().is_err());
        bad.version = 9;
        assert!(bad.chunks_per_block().is_err());
    }

    #[test]
    fn v3_headers_roundtrip_and_refuse_bad_reserved_or_headerless() {
        let dims = dims_6144x2048(mxfp8_expert_stride(4608, 2304));
        let v3 = ExpertHeader::new_v3(MXFP8_MAGIC, dims);
        assert_eq!(v3.version, ExpertHeader::VERSION_V3);
        assert_eq!(v3.reserved, 0);
        let back = ExpertHeader::from_bytes(&v3.to_bytes(), RoutedFmt::MxFp8).unwrap();
        assert_eq!(back.version, ExpertHeader::VERSION_V3);
        assert_eq!(back.chunks_per_block().unwrap(), 0);
        assert!(ExpertHeader::from_bytes(&v3.to_bytes(), RoutedFmt::I4).is_err());
        let mut bytes = v3.to_bytes();
        bytes[32..40].copy_from_slice(&1u64.to_le_bytes());
        assert!(ExpertHeader::from_bytes(&bytes, RoutedFmt::MxFp8).is_err());
    }
}
