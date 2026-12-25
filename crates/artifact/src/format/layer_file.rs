//! One routed layer file opened for the expert stream: the O_DIRECT fd, where its blocks
//! live (a fixed v1 stride or a validated index), and the [`ReadRegion`] each block
//! is read as.

use anyhow::{Context, Result, ensure};
use std::os::fd::AsRawFd;

use super::compressed::{self, IndexDims, LayerCodec, LayerIndex};
use super::header::{EXPERT_HEADER_BYTES, ExpertHeader, LayerDims, RoutedFmt};
use super::regions::{DiskSpan, ReadRegion};

/// One layer file opened O_DIRECT, and where its blocks live in it.
pub(super) struct LayerFile {
    file: std::fs::File,
    layout: LayerLayout,
    stride: usize,
    expert_bytes: usize,
}

/// Where one layer file's blocks live: fixed v1 stride, or a validated index table.
enum LayerLayout {
    Fixed { hbytes: usize },
    Indexed(LayerIndex),
}

impl LayerFile {
    /// Block `block`'s read (`0..n_experts` routed, `n_experts` shared): `expert_bytes` raw
    /// bytes at slot offset 0, stored verbatim or as the index's compressed record.
    pub(super) fn region(&self, block: usize) -> Result<ReadRegion> {
        let span = match &self.layout {
            LayerLayout::Fixed { hbytes } => {
                DiskSpan::raw(hbytes + block * self.stride, self.expert_bytes)
            }
            LayerLayout::Indexed(index) => index.span(block, self.expert_bytes)?,
        };
        Ok(ReadRegion {
            fd: self.file.as_raw_fd(),
            span,
            slot_off: 0,
        })
    }

    /// The codec this file's compressed blocks use; `None` for a v1 file.
    pub(super) fn codec(&self) -> Option<LayerCodec> {
        match &self.layout {
            LayerLayout::Fixed { .. } => None,
            LayerLayout::Indexed(i) => Some(i.codec),
        }
    }

    /// The first block an indexed file stores verbatim.
    pub(super) fn raw_block(&self) -> Option<usize> {
        match &self.layout {
            LayerLayout::Fixed { .. } => None,
            LayerLayout::Indexed(i) => i
                .entries
                .iter()
                .position(|e| e.flags == compressed::FLAG_RAW),
        }
    }

    /// Whether this file holds at least one compressed (zstd or rANS) block.
    pub(super) fn any_compressed(&self) -> bool {
        match &self.layout {
            LayerLayout::Fixed { .. } => false,
            LayerLayout::Indexed(i) => i.entries.iter().any(|e| e.flags != compressed::FLAG_RAW),
        }
    }
}

/// The facts one layer file is confronted with while it is opened.
struct LayerOpen<'a> {
    path: &'a str,
    fmt: RoutedFmt,
    want: LayerDims,
    len: u64,
    expert_bytes: usize,
    opening: Opening,
}

/// What a layer file is opened as.
#[derive(Clone, Copy)]
enum Opening {
    /// A routed set in its format's own block geometry; a snapshot's copy is refused.
    Routed,
    /// A v5 or v6 copy of a snapshot, required, whose blocks are each `expert_bytes` long — its snapshot's
    /// slot image.
    Copy { expert_bytes: usize },
}

/// Open one layer file O_DIRECT and confront it with `want`: its 40-byte header where the
/// format carries one ([`RoutedFmt::magic`]), its exact length for v1, or its validated index
/// table for v2 and up.
///
/// A v5 or v6 copy file is refused here: it holds a SNAPSHOT's slot layout, which `fmt`'s
/// offsets do not describe, so opened as `fmt` it would stream every projection from the wrong
/// place and fail no other check. [`open_copy_layer`] is its only opener.
pub(super) fn open_layer(dir: &str, fmt: RoutedFmt, want: LayerDims) -> Result<LayerFile> {
    open_any(dir, fmt, want, Opening::Routed)
}

/// Open one v5 or v6 copy file, whose blocks are each `expert_bytes` long — its snapshot's slot
/// image — whatever `fmt`'s own block geometry says. Any other version is refused.
pub(super) fn open_copy_layer(
    dir: &str,
    fmt: RoutedFmt,
    want: LayerDims,
    expert_bytes: usize,
) -> Result<LayerFile> {
    open_any(dir, fmt, want, Opening::Copy { expert_bytes })
}

fn open_any(dir: &str, fmt: RoutedFmt, want: LayerDims, opening: Opening) -> Result<LayerFile> {
    let expert_bytes = match opening {
        Opening::Routed => fmt.geometry(want.expert_in, want.moe_inter).1,
        Opening::Copy { expert_bytes } => expert_bytes,
    };
    let (layer, ext) = (want.layer, fmt.ext());
    let path = format!("{dir}/L{layer:02}.{ext}");
    let file = open_direct(&path).with_context(|| format!("open {path}"))?;
    let at = LayerOpen {
        path: &path,
        fmt,
        want,
        len: file.metadata()?.len(),
        expert_bytes,
        opening,
    };
    let layout = if fmt.magic().is_none() {
        at.fixed(0)?
    } else {
        at.headed()?
    };
    Ok(LayerFile {
        file,
        layout,
        stride: want.stride,
        expert_bytes,
    })
}

impl LayerOpen<'_> {
    /// Routed blocks, plus the shared one only where the format has one. Both terms come from
    /// `fmt`, so the block count and `shared_block`'s refusal cannot disagree.
    fn total_blocks(&self) -> usize {
        self.fmt.total_blocks(self.want.n_experts)
    }

    /// A v1 file: blocks at a fixed stride after `hbytes`, so its length is exact.
    fn fixed(&self, hbytes: usize) -> Result<LayerLayout> {
        let bytes = hbytes as u64 + self.total_blocks() as u64 * self.want.stride as u64;
        let (path, len) = (self.path, self.len);
        ensure!(len == bytes, "{path}: {len} bytes, expected {bytes}");
        Ok(LayerLayout::Fixed { hbytes })
    }

    /// A headed file's layout, from its header's version: fixed for v1, else the index table.
    fn headed(&self) -> Result<LayerLayout> {
        let path = self.path;
        // Header via a separate BUFFERED fd — the O_DIRECT one belongs to the streamer, and 40
        // bytes at offset 0 is neither length- nor buffer-aligned.
        //
        // Read EXACTLY the header. This was `std::fs::read(path)`, which pulls the WHOLE layer
        // file through the page cache to look at 40 bytes of it. **Measured on the GLM arm
        // 2026-08-05** (`tests/artifact.rs::artifact_reads_back` over
        // `/var/db/rivoli/glm52-vq3-full`, 76 `.vq3` layers, medians): `std::fs::read` 180.1 s
        // and 298.49 GB from the block device, a 40-byte pread 0.038 s and 0.48 MB — startup on
        // EVERY run, amortized against nothing.
        let mut hf =
            std::fs::File::open(path).with_context(|| format!("open {path} for its header"))?;
        let mut raw = [0u8; EXPERT_HEADER_BYTES];
        std::io::Read::read_exact(&mut hf, &mut raw)
            .with_context(|| format!("read {path} header"))?;
        let h = ExpertHeader::from_bytes(&raw, self.fmt)?;
        check_header_dims(path, &h, self.want)?;
        let codec = h.layer_codec()?;
        let is_copy = matches!(codec, Some(LayerCodec::RansHead(_) | LayerCodec::RansFp8));
        ensure!(
            is_copy == matches!(self.opening, Opening::Copy { .. }),
            "{path}: {}",
            if is_copy {
                "a snapshot's copy (v5 or v6); open it beside its snapshot with ExpertSet::open_copy"
            } else {
                "not a snapshot's copy (v5 or v6)"
            }
        );
        let Some(codec) = codec else {
            return self.fixed(self.fmt.hbytes());
        };
        let index = compressed::read_and_validate_index(
            &mut hf,
            IndexDims {
                total_blocks: self.total_blocks(),
                expert_bytes: self.expert_bytes,
                stride: self.want.stride,
                codec,
                file_len: self.len,
            },
        )?;
        Ok(LayerLayout::Indexed(index))
    }
}

/// Confront a parsed header with the dims the set is being opened against.
fn check_header_dims(path: &str, h: &ExpertHeader, want: LayerDims) -> Result<()> {
    let LayerDims {
        layer,
        n_experts,
        expert_in,
        moe_inter,
        stride,
    } = want;
    // `stride` is checked too, and it was not before. The converter writes the value it
    // INDEXED BLOCKS WITH (`ExpertHeader::new`'s doc says why it is passed rather than
    // re-derived) while `RoutedFmt::geometry` re-derives it here — so without this conjunct
    // the header's one non-redundant field had no reader, and a writer whose stride disagreed
    // with this build's would pass every check on a file of the right total length.
    ensure!(
        h.layer as usize == layer
            && h.n_experts as usize == n_experts
            && h.expert_in as usize == expert_in
            && h.moe_inter as usize == moe_inter
            && h.stride as usize == stride,
        // `expert_in (hidden_size)` rather than bare `expert_in`: whoever reads this
        // is holding a config.json and an artifact, and `expert_in` is a name that
        // appears in neither. For GLM and V4 the value IS `hidden_size`; on K3 it
        // is `routed_expert_hidden_size`, which is why both are named.
        "{path}: header (layer {} experts {} expert_in {} moe_inter {} stride {}) \
         disagrees with config (layer {layer} experts {n_experts} \
         expert_in [hidden_size / routed_expert_hidden_size] {expert_in} \
         moe_inter [moe_intermediate_size] {moe_inter} stride {stride})",
        h.layer,
        h.n_experts,
        h.expert_in,
        h.moe_inter,
        h.stride
    );
    Ok(())
}

/// Open a file O_DIRECT (page-cache-bypassing NVMe DMA).
pub(super) fn open_direct(path: &str) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    Ok(std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)?)
}
