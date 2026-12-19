//! An upstream snapshot expert's SCALE HEAD: the slot bytes before its first weight matrix,
//! which in DeepSeek-V4.1's layout are its three e8m0 scale grids and nothing else.
//!
//! The 1214 snapshot stores an expert as two runs, scales then weights
//! (`standard-formats.md` §3.2), and the slot layout [`ExpertSet::open_snapshot`] derives keeps
//! that order: the scale run at slot offset 0 (1,105,920 B, already a whole number of O_DIRECT
//! blocks) and the weight run at the next block boundary. The head is that boundary. It is the
//! part that compresses — rANS takes it to 12.59% over all 15,744 experts in the snapshot,
//! against 97.1% for the e2m1 weights (D6 step 1) — so both compressed arms of D6 cut the
//! expert there: arm B holds every head rANS-coded in RAM and reads only the tail on a miss
//! ([`pack_heads`]), arm C stores head and tail as one record on disk ([`super::copy`]).
//!
//! The snapshot's 15,744 are 40 decoder layers × 384 = 15,360, which the routed pool streams
//! and `--scales-in-ram` packs, plus 3 MTP blocks × 128 = 384, which the DSpark drafter keeps
//! resident and nothing here touches.

use anyhow::{Context, Result, ensure};

use super::regions::{ALIGN, ReadRegion, read_regions_into};
use super::set::ExpertSet;
use crate::rans;

/// Record starts in a [`PackedHeads`] buffer sit on this boundary: the alignment every device
/// placement here gets (`DeviceTier::place`), and more than the 4-byte granularity a `RAN4`
/// record is written in. The padding costs under 256 B a record, ~3.9 MB over V4.1's 15,360.
pub const HEAD_RECORD_ALIGN: usize = 256;

impl ExpertSet {
    /// The scale head's length: the slot offset of the expert's first weight matrix.
    ///
    /// Refused unless every scale offset lies before it, every weight offset at or after it, and
    /// every region falls wholly on one side — the precondition both arms spend, since each moves
    /// the regions before the head somewhere else and must not take a weight byte with them.
    pub fn scale_head(&self) -> Result<usize> {
        let p = self.slot_offsets();
        let head = p[0].min(p[2]).min(p[4]);
        let scales_first = [p[1], p[3], p[5]].into_iter().all(|s| s < head);
        let layers = self.layers();
        let regions = self.read_regions(layers.start, 0)?;
        let one_side = regions.iter().all(|r| {
            let end = r.slot_off + r.span.raw_len;
            end <= head || r.slot_off >= head
        });
        ensure!(
            head > 0 && head.is_multiple_of(ALIGN) && scales_first && one_side,
            "slot offsets {p:?} do not put the three scale grids in a block-aligned head before \
             the weights (regions {regions:?})"
        );
        Ok(head)
    }

    /// Expert `(layer, expert)`'s head as one `RAN4` record: the head regions read into a zeroed
    /// `head`-byte slot prefix (any padding after the scale run stays zero, as it does in a pool
    /// slot's image) and encoded whole.
    pub fn head_record(&self, layer: usize, expert: usize, head: usize) -> Result<Vec<u8>> {
        let (heads, _) = split_at_head(&self.read_regions(layer, expert)?, head);
        let mut raw = vec![0u8; head];
        read_regions_into(&heads, &mut raw, &mut Vec::new())?;
        rans::encode_block(&raw).with_context(|| format!("rANS head of ({layer},{expert})"))
    }
}

/// One expert's regions split at `head`: those inside it, and those at or after it — the
/// reads a miss still issues when the head is held elsewhere.
pub fn split_at_head(regions: &[ReadRegion], head: usize) -> (Vec<ReadRegion>, Vec<ReadRegion>) {
    regions.iter().partition(|r| r.slot_off < head)
}

/// Every expert's scale head, rANS-coded into one buffer: arm B's host region.
#[derive(Debug)]
pub struct PackedHeads {
    /// The records back to back, each starting on [`HEAD_RECORD_ALIGN`].
    pub bytes: Vec<u8>,
    /// Each expert's record as `(offset, len)` in `bytes`, layer-major from the set's first
    /// layer — the routed table's own row order.
    pub at: Vec<(usize, usize)>,
    /// Raw bytes every record decodes to.
    pub head: usize,
}

/// Read and rANS-encode every expert's head, in parallel across the cores.
///
/// The probe that priced this (D6 step 1) encoded the 15,744 heads in 21.2 s on one thread and
/// read the 17.4 GB they come from in most of the rest of a 94.9 s wall. In parallel the encode
/// all but disappears: `pack_snapshot --size-only`, which encodes every head the same way,
/// covered V4.1's 15,360 in 3.7 s wall on 32 cores with the scales page-cached (2026-12-19), so
/// a cold load pays the reads. They are the set's own `pread`s, one worker per core, so they
/// keep the NVMe queue deep.
pub fn pack_heads(set: &ExpertSet) -> Result<PackedHeads> {
    let head = set.scale_head()?;
    let layers = set.layers();
    let n = set.n_experts();
    let records = rans::parallel_map(layers.len() * n, |row| {
        set.head_record(layers.start + row / n, row % n, head)
    })?;
    let mut bytes = Vec::new();
    let mut at = Vec::with_capacity(records.len());
    for r in records {
        let off = bytes.len().next_multiple_of(HEAD_RECORD_ALIGN);
        bytes.resize(off, 0);
        bytes.extend_from_slice(&r);
        at.push((off, r.len()));
    }
    Ok(PackedHeads { bytes, at, head })
}

#[cfg(test)]
mod tests;
