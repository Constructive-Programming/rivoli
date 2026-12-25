//! A rANS-head COPY of an upstream snapshot's routed experts (D6 arm C): one v5 layer file per
//! layer, each expert one contiguous record — its scale head as a `RAN4` record, then its weight
//! tail verbatim ([`BlockCodec::RansHead`](super::compressed::BlockCodec::RansHead)) — so a miss
//! is ONE read where the snapshot costs two, of 5.1% fewer bytes over V4.1's 40 layers
//! (273,950,822,400 B against the snapshot's 288,777,830,400, `pack_snapshot --size-only`,
//! 2026-12-19).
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
use super::header::{ExpertHeader, F4_MAGIC, LayerDims, RoutedFmt};
use super::layer_file::open_copy_layer;
use super::regions::ALIGN;
use super::set::{Blocks, ExpertSet, SetDims};
use crate::quant::ExpertBlocks;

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

/// One layer's copy file as the snapshot set dictates it: its dims, its head, and blocks that are
/// each one whole slot image.
struct LayerPlan {
    dims: LayerDims,
    head: u32,
}

impl LayerPlan {
    fn new(snap: &ExpertSet, d: SetDims, layer: usize) -> Result<Self> {
        ensure!(
            snap.fmt() == RoutedFmt::F4,
            "a rANS-head copy holds .f4 experts, not .{}",
            snap.fmt().ext()
        );
        let head = u32::try_from(snap.scale_head()?).context("scale head exceeds u32")?;
        let dims = LayerDims {
            layer,
            n_experts: d.n_experts,
            expert_in: d.expert_in,
            moe_inter: d.moe_inter,
            stride: snap.expert_slot(),
        };
        Ok(Self { dims, head })
    }

    fn header(&self) -> ExpertHeader {
        ExpertHeader::new_v5(F4_MAGIC, self.dims, self.head)
    }

    fn blocks(&self) -> ExpertBlocks {
        ExpertBlocks {
            stride: self.dims.stride,
            bytes: self.dims.stride,
            count: self.dims.n_experts,
        }
    }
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
    let path = format!("{out_dir}/L{layer:02}.{}", RoutedFmt::F4.ext());
    let spec = CompressedLayerSpec::default_level(&path, plan.header(), plan.blocks());
    write_compressed_expert_layer(spec, |e, buf| snap.read_expert_into(layer, e, buf))
        .with_context(|| format!("write {path}"))
}

/// `layer`'s copy file's exact size, without writing it: the index, then every expert's head
/// record plus its tail, each padded to the O_DIRECT block — the shared writer's layout. Reads
/// only the heads, so a full projection costs the 17 GB of scales, not the 281 GB of weights.
pub fn copy_layer_bytes(snap: &ExpertSet, d: SetDims, layer: usize) -> Result<u64> {
    let plan = LayerPlan::new(snap, d, layer)?;
    let head = plan.head as usize;
    let tail = plan.dims.stride - head;
    let records = crate::rans::parallel_map(d.n_experts, |e| {
        Ok((snap.head_record(layer, e, head)?.len() + tail).next_multiple_of(ALIGN) as u64)
    })?;
    Ok(data_start(d.n_experts)? as u64 + records.iter().sum::<u64>())
}

impl ExpertSet {
    /// Open the rANS-head copy in `dir` of the snapshot set `snap` (opened from `snapshot_dir`
    /// over `d`), refusing a copy of another revision, a layer file that is missing or not v5, and
    /// a head that is not the snapshot's.
    pub fn open_copy(dir: &str, snapshot_dir: &str, snap: &ExpertSet, d: SetDims) -> Result<Self> {
        ensure!(
            snap.is_snapshot(),
            "a rANS-head copy is opened against the snapshot set it was made from"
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
            let file = open_copy_layer(dir, plan.dims, plan.dims.stride)?;
            let want = LayerCodec::RansHead(plan.head);
            ensure!(
                file.codec() == Some(want),
                "{dir} layer {layer}: codec {:?}, the snapshot's head needs {want:?}",
                file.codec()
            );
            layers.push(file);
        }
        let blocks = Blocks::Copy {
            layers,
            stride: snap.expert_slot(),
            proj: snap.slot_offsets(),
        };
        Ok(Self::from_blocks(d, blocks))
    }
}

#[cfg(test)]
mod tests;
