//! A compressed COPY of an upstream snapshot's routed experts: one layer file per layer, each
//! expert one contiguous record, so a miss is ONE read where the snapshot costs two, of fewer
//! bytes. Which record follows from the snapshot's format:
//!
//! * FP4 (D6 arm C): v5, the expert's scale head as a `RAN4` record, then its weight tail verbatim
//!   ([`BlockCodec::RansHead`](super::compressed::BlockCodec::RansHead)); 5.1% fewer bytes over
//!   V4.1's 40 layers (273,950,822,400 B against the snapshot's 288,777,830,400,
//!   `pack_snapshot --size-only`, 2026-12-19).
//! * FP8: v6, the whole expert as one fused `FFP8` record
//!   ([`BlockCodec::RansFp8`](super::compressed::BlockCodec::RansFp8)), which a pool keeps
//!   compressed. A pool of fused records cannot mix, so a layer holding a raw block is refused.
//!
//! Admitted by D5 because it is a bit-exact function of the pinned checkpoint, and held to D5's
//! two conditions here: the copy carries the `REVISION` of the snapshot it was made from and
//! [`ExpertSet::open_copy`] refuses any other, and the writer's `--verify` compares every expert
//! against the snapshot before the copy is used. Its slot layout is the snapshot's, taken from the
//! snapshot set at open rather than stored, so a copy cannot be read against a layout it was not
//! written from.

use anyhow::{Context, Result, ensure};

use super::compressed::{
    CompressedLayerSpec, CompressedLayerStats, LayerCodec, data_start,
    write_compressed_expert_layer,
};
use super::header::{ExpertHeader, F4_MAGIC, FP8_MAGIC, LayerDims, RoutedFmt};
use super::layer_file::open_copy_layer;
use super::regions::ALIGN;
use super::set::{Blocks, ExpertSet, SetDims};
use crate::quant::ExpertBlocks;
use crate::rans_fp8::encode_fp8_expert;

/// The file both trees name their checkpoint revision in.
const REVISION: &str = "REVISION";

/// Why `open_copy` refuses a copy of another revision; `tests/smoke-v41.sh` quotes it.
const COPY_OF_ANOTHER_REVISION: &str = "a copy of another revision streams another model's experts";

/// `dir`'s checkpoint revision, trimmed.
fn revision(dir: &str) -> Result<String> {
    let path = format!("{dir}/{REVISION}");
    let rev = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
    Ok(rev.trim().to_owned())
}

/// Refuse to write a copy of `snapshot_dir` into `out_dir` unless `out_dir` is absent or empty,
/// or already holds a copy of the same revision. A copy's ONE `REVISION` vouches for every layer
/// file beside it, so layers written from two revisions into one directory would open as one copy.
pub fn check_copy_target(snapshot_dir: &str, out_dir: &str) -> Result<()> {
    let want = revision(snapshot_dir)?;
    let Ok(mut entries) = std::fs::read_dir(out_dir) else {
        return Ok(());
    };
    match revision(out_dir) {
        Ok(have) => ensure!(
            have == want,
            "{out_dir} holds a copy of revision {have}, the snapshot is {want}: write into an \
             empty directory"
        ),
        Err(_) => ensure!(
            entries.next().is_none(),
            "{out_dir} is not empty and records no revision (an interrupted copy?): write into \
             an empty directory"
        ),
    }
    Ok(())
}

/// Record `snapshot_dir`'s revision as the copy's. Written after the layer files, so an
/// interrupted write leaves a directory [`ExpertSet::open_copy`] refuses.
pub fn stamp_revision(snapshot_dir: &str, out_dir: &str) -> Result<()> {
    let to = format!("{out_dir}/{REVISION}");
    std::fs::write(&to, revision(snapshot_dir)? + "\n").with_context(|| format!("write {to}"))
}

/// One layer's copy file as the snapshot set dictates it: its dims, its codec, and blocks that
/// each decode to one whole slot image.
struct LayerPlan {
    dims: LayerDims,
    codec: LayerCodec,
}

impl LayerPlan {
    fn new(snap: &ExpertSet, d: SetDims, layer: usize) -> Result<Self> {
        let dims = LayerDims {
            layer,
            n_experts: d.n_experts,
            expert_in: d.expert_in,
            moe_inter: d.moe_inter,
            stride: snap.expert_slot(),
        };
        let codec = match snap.fmt() {
            RoutedFmt::F4 => LayerCodec::RansHead(
                u32::try_from(snap.scale_head()?).context("scale head exceeds u32")?,
            ),
            RoutedFmt::Fp8 => {
                ensure_fp8_slot(snap, dims)?;
                LayerCodec::RansFp8
            }
            other => anyhow::bail!(
                "a snapshot's copy holds .f4 or .fp8 experts, not .{}",
                other.ext()
            ),
        };
        Ok(Self { dims, codec })
    }

    fn header(&self) -> ExpertHeader {
        match self.codec {
            LayerCodec::RansHead(head) => ExpertHeader::new_v5(F4_MAGIC, self.dims, head),
            _ => ExpertHeader::new_v6(FP8_MAGIC, self.dims),
        }
    }

    fn blocks(&self) -> ExpertBlocks {
        ExpertBlocks {
            stride: self.dims.stride,
            bytes: self.dims.stride,
            count: self.dims.n_experts,
        }
    }

    /// Expert `expert`'s record length, as the writer would store it.
    fn record_len(&self, snap: &ExpertSet, expert: usize) -> Result<usize> {
        let LayerDims {
            layer,
            expert_in,
            moe_inter,
            stride,
            ..
        } = self.dims;
        if let LayerCodec::RansHead(head) = self.codec {
            let head = head as usize;
            return Ok(snap.head_record(layer, expert, head)?.len() + stride - head);
        }
        let mut raw = vec![0u8; stride];
        snap.read_expert_into(layer, expert, &mut raw)?;
        // The writer stores a record no smaller than the slot as the slot.
        Ok(encode_fp8_expert(&raw, expert_in, moe_inter)?
            .len()
            .min(stride))
    }
}

/// The `FFP8` codec reads a slot at its own offsets, so the snapshot's must be those.
fn ensure_fp8_slot(snap: &ExpertSet, d: LayerDims) -> Result<()> {
    let want = (
        RoutedFmt::Fp8.geometry(d.expert_in, d.moe_inter).0,
        RoutedFmt::Fp8.slot_offsets(d.expert_in, d.moe_inter),
    );
    let have = (snap.expert_slot(), snap.slot_offsets());
    ensure!(
        have == want,
        "the snapshot's expert slot {have:?} is not the FP8 codec's {want:?}"
    );
    Ok(())
}

/// Write `layer`'s copy file into `out_dir` from the snapshot set, atomically (the shared
/// writer's `.part` + rename). Each block is the expert's whole slot image, so the record is
/// exactly what the pool slot will hold after the decode.
pub fn write_copy_layer(
    out_dir: &str,
    snap: &ExpertSet,
    d: SetDims,
    layer: usize,
) -> Result<CompressedLayerStats> {
    let plan = LayerPlan::new(snap, d, layer)?;
    let path = format!("{out_dir}/L{layer:02}.{}", snap.fmt().ext());
    let spec = CompressedLayerSpec::default_level(&path, plan.header(), plan.blocks());
    write_compressed_expert_layer(spec, |e, buf| snap.read_expert_into(layer, e, buf))
        .with_context(|| format!("write {path}"))
}

/// `layer`'s copy file's exact size, without writing it: the index, then every expert's record,
/// each padded to the O_DIRECT block — the shared writer's layout. An FP4 record needs only the
/// expert's head (a full projection reads V4.1's 17 GB of scales, not its 281 GB of weights); an
/// FP8 record is the whole expert encoded.
pub fn copy_layer_bytes(snap: &ExpertSet, d: SetDims, layer: usize) -> Result<u64> {
    let plan = LayerPlan::new(snap, d, layer)?;
    let records = crate::rans::parallel_map(d.n_experts, |e| {
        Ok(plan.record_len(snap, e)?.next_multiple_of(ALIGN) as u64)
    })?;
    Ok(data_start(d.n_experts)? as u64 + records.iter().sum::<u64>())
}

impl ExpertSet {
    /// Open the compressed copy in `dir` of the snapshot set `snap` (opened from `snapshot_dir`
    /// over `d`), refusing a copy of another revision, a layer file that is missing or of another
    /// codec than the snapshot's format needs, and a raw block in a fused (v6) layer.
    pub fn open_copy(dir: &str, snapshot_dir: &str, snap: &ExpertSet, d: SetDims) -> Result<Self> {
        ensure!(
            snap.is_snapshot(),
            "a copy is opened against the snapshot set it was made from"
        );
        let (want, have) = (revision(snapshot_dir)?, revision(dir)?);
        ensure!(
            want == have,
            "{dir} is a copy of revision {have}, the snapshot at {snapshot_dir} is {want}: rebuild \
             the copy (pack_snapshot) — {COPY_OF_ANOTHER_REVISION}"
        );
        let mut layers = Vec::new();
        for layer in d.layers()? {
            let plan = LayerPlan::new(snap, d, layer)?;
            let file = open_copy_layer(dir, snap.fmt(), plan.dims, plan.dims.stride)?;
            ensure!(
                file.codec() == Some(plan.codec),
                "{dir} layer {layer}: codec {:?}, the snapshot needs {:?}",
                file.codec(),
                plan.codec
            );
            if let (LayerCodec::RansFp8, Some(e)) = (plan.codec, file.raw_block()) {
                anyhow::bail!(
                    "{dir} layer {layer}: expert {e} is stored raw, and a pool of fused records \
                     cannot hold a raw slot"
                );
            }
            layers.push(file);
        }
        let blocks = Blocks::Copy {
            fmt: snap.fmt(),
            layers,
            stride: snap.expert_slot(),
            proj: snap.slot_offsets(),
        };
        Ok(Self::from_blocks(d, blocks))
    }
}

#[cfg(test)]
mod tests;
