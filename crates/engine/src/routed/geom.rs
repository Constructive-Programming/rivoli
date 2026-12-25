//! The routed set's STATIC geometry: the pool key packing, the six projection offsets
//! resolved to device addresses, and the per-`(layer,expert)` O_DIRECT read-region table.
//!
//! Split out of `routed.rs` when that file crossed the 800-line soft cap
//! (`crates/cli/build.rs`); the cut is by cohesion, not by size. Nothing here holds
//! residency state or mutates: every value is fixed at `open()` from the artifact and
//! read-only for the rest of the run, which is exactly the half of the pool that has no
//! interaction with eviction, relocation or the fetch ring. The comments carrying the
//! measurements that justified each choice travel with their code.

use crate::device::VmmBuf;
use crate::fetch::asyncfetch::RamDecode;
use crate::fetch::stream::{ALIGN, slot_span};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::scale_head::{PackedHeads, split_at_head};
use rivoli_artifact::format::{BlockCodec, ExpertSet, ReadRegion, RoutedFmt, check_slot_fit};
use rivoli_core::residency::{Bytes, FetchShape};

/// One projection's two addresses inside an expert's pool slot.
///
/// **Both are `*const u8` and that is the point.** This carried a `*const u16` `scales`
/// while there were two formats, which was already a half-truth (`.i4`'s scales are f32,
/// "reinterpreted at the launch site") and becomes a wrong one at `.f4`, whose e8m0
/// scales are ONE byte. A slot is six byte addresses; what they mean is the descriptor's
/// business, said once at the descriptor type.
#[derive(Clone, Copy)]
pub struct ProjSlot {
    pub packed: *const u8,
    pub scale: *const u8,
}

/// One expert's three projections resolved to device addresses — what a launch
/// descriptor is built from. Field order is slot order everywhere in this engine:
/// gate, up, down.
#[derive(Clone, Copy)]
pub struct ExpertSlot {
    pub gate: ProjSlot,
    pub up: ProjSlot,
    pub down: ProjSlot,
}

/// Resolve one projection's two pointers at slot-relative offsets `(poff, soff)` from an
/// expert-block base — the single builder shared by resident shared experts and the
/// streamed routed ones.
///
/// # Safety
/// Both offsets must lie within the expert block at `base`.
#[inline]
unsafe fn proj_at(base: *const u8, poff: usize, soff: usize) -> ProjSlot {
    // SAFETY: forwarded from this function's own contract.
    unsafe {
        ProjSlot {
            packed: base.add(poff),
            scale: base.add(soff),
        }
    }
}

/// Resolve all six offsets against one block base.
///
/// # Safety
/// Every offset in `off` must lie within the expert block at `base`.
#[inline]
pub unsafe fn slot_at(base: *const u8, off: &[usize; 6]) -> ExpertSlot {
    // SAFETY: forwarded from this function's own contract.
    unsafe {
        ExpertSlot {
            gate: proj_at(base, off[0], off[1]),
            up: proj_at(base, off[2], off[3]),
            down: proj_at(base, off[4], off[5]),
        }
    }
}

/// Pack `(layer, expert)` into the pool key. Both must fit in 16 bits — GLM is
/// ≤92 layers × 256 routed experts, comfortably under 2^16.
pub fn expert_key(layer: usize, expert: usize) -> u32 {
    debug_assert!(
        layer < (1 << 16) && expert < (1 << 16),
        "layer {layer}/expert {expert} exceed the 16-bit pool key packing"
    );
    ((layer as u32) << 16) | expert as u32
}

/// What one resident pool slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolKind {
    /// Raw (or CPU-decoded zstd) experts, `stride` bytes each.
    Raw,
    /// Every block is rANS and the records are smaller than the raw slot: the pool stores
    /// compressed records and decodes into a per-layer scratch slot on demand.
    Rans,
    /// Every block is one fused rANS record (`FMX8` or `FFP8`) and the records are smaller than
    /// the raw slot: the pool stores compressed records with ZERO decode scratch VMM and the fused
    /// MoE kernel consumes them straight from the slot.
    Fused,
}

/// What a pool slot holds, and the bytes it occupies, from the table. A set whose every block
/// is rANS (or every block a fused rANS record) with records smaller than the raw slot keeps them
/// compressed in a slot sized to the largest aligned record; any other set holds raw experts at
/// `stride`.
fn pool_kind(table: &[ReadRegion], stride: usize) -> (PoolKind, usize) {
    let max_disk = table
        .iter()
        .map(|r| r.span.window().nbytes)
        .max()
        .unwrap_or(stride);
    let all = |f: fn(BlockCodec) -> bool| table.iter().all(|r| f(r.span.codec));
    match (all(BlockCodec::is_rans), all(BlockCodec::is_fused_rans)) {
        (true, _) if max_disk < stride => (PoolKind::Rans, max_disk),
        (_, true) if max_disk < stride => (PoolKind::Fused, max_disk),
        _ => (PoolKind::Raw, stride),
    }
}

/// The routed set's geometry: the projection offsets, which format decodes it, the slot
/// stride, and the per-`(layer,expert)` read table. ONE per pool — the arena still has two
/// ends (that is 2Q's shape), but both ends hold this same layout, so compaction is always a
/// same-size move and no check has to keep two copies agreeing.
pub struct RoutedGeom {
    pub(super) off: [usize; 6],
    pub(super) fmt: RoutedFmt,
    pub(super) stride: usize,
    /// Bytes one resident pool slot occupies: `stride` for a raw pool, or the largest
    /// compressed record's aligned superset for a compressed one ([`PoolKind`]).
    pool_stride: usize,
    kind: PoolKind,
    /// `per_expert` regions per `(layer - first_layer) * n_experts + expert`, flattened.
    table: Vec<ReadRegion>,
    per_expert: usize,
    /// The row basis of `table`, kept WITH the table rather than beside it in
    /// [`RoutedPool`](super::RoutedPool): `(layer - first_layer) * n_experts + expert`
    /// indexed with a `first_layer` from somewhere else reads a different layer's expert
    /// and fails no check. [`RoutedGeom::regions`] is the only reader, so there is no second
    /// copy to disagree — which is why the pool has no guard comparing bases, and why it
    /// should not grow one.
    first_layer: usize,
    n_experts: usize,
    /// `--scales-in-ram`: every expert's scale head, which `table` then leaves out.
    ram: Option<RamHeads>,
}

/// D6 arm B's host half: each expert's scale head as one `RAN4` record in a device-visible
/// buffer, in `table`'s row order, decoded into `[0, head)` of its slot on every miss.
struct RamHeads {
    buf: VmmBuf,
    at: Vec<(usize, usize)>,
    head: usize,
}

impl RoutedGeom {
    /// Tabulate one set's read regions, taking EVERYTHING from the set: the format, the six
    /// projection offsets, the slot stride, the layer range and the expert count.
    ///
    /// **One argument, and that is the design.** This took `fmt` and `off` and a `layers`
    /// range, with an `ensure!` that the offsets were ascending and inside the stride.
    /// That guard was written, and then asked what would have to be true for it to fire:
    /// nothing realistic. Every routed block is padded up to `VQ_ALIGN`, so `.vq3`'s
    /// layout on an `.f4` slot (9,961,472 against a 13,369,344 stride) sits comfortably
    /// inside it and passes — and `.f4` and `.i4` tile identically for 25% of all
    /// `i_dim`, both models' dimensions included, so the pairing that actually costs
    /// correctness is invisible to any check at all. A guard that cannot fire is worse
    /// than none; the fix is that the set knows its own format, so there is nothing left
    /// to pair wrongly.
    pub fn new(src: &ExpertSet) -> Result<Self> {
        Self::build(src, None)
    }

    /// [`Self::new`] with every expert's scale head held in RAM (`--scales-in-ram`): the table
    /// keeps only the regions past `packed.head`, and [`Self::ram_decode`] names the rest.
    pub fn with_ram_heads(src: &ExpertSet, packed: PackedHeads) -> Result<Self> {
        let PackedHeads { bytes, at, head } = packed;
        let mut buf = VmmBuf::new(bytes.len())?;
        buf.write_at(0, &bytes)?;
        Self::build(src, Some(RamHeads { buf, at, head }))
    }

    fn build(src: &ExpertSet, ram: Option<RamHeads>) -> Result<Self> {
        let layers = src.layers();
        let n_experts = src.n_experts();
        let first_layer = layers.start;
        let rows = layers.len() * n_experts;
        let mut table = Vec::with_capacity(rows * src.regions_per_expert());
        for l in layers {
            for e in 0..n_experts {
                let regions = src.read_regions(l, e)?;
                table.extend(match &ram {
                    Some(h) => split_at_head(&regions, h.head).1,
                    None => regions,
                });
            }
        }
        ensure!(!table.is_empty(), "an empty routed set");
        // Uniform by construction (a snapshot refuses an expert laid out unlike the first, and
        // `scale_head` puts each of its regions wholly on one side), re-asserted where the row
        // arithmetic below spends it.
        ensure!(
            table.len().is_multiple_of(rows),
            "{} read regions do not split evenly over {rows} experts",
            table.len()
        );
        let per_expert = table.len() / rows;
        if let Some(h) = &ram {
            // The RAM decode writes `[0, head)` of every slot, which the table no longer reads:
            // the head must be this set's own, or the slot keeps bytes neither path wrote.
            let want = src.scale_head()?;
            ensure!(
                h.at.len() == rows && h.head == want,
                "{} RAM scale records of {} B for {rows} experts whose scale head is {want} B",
                h.at.len(),
                h.head,
            );
        }
        let stride = src.expert_slot();
        let (kind, pool_stride) = pool_kind(&table, stride);
        let me = Self {
            off: src.slot_offsets(),
            fmt: src.fmt(),
            stride,
            pool_stride,
            kind,
            table,
            per_expert,
            first_layer,
            n_experts,
            ram,
        };
        me.check_reads_fit_their_slots()?;
        Ok(me)
    }

    /// Regions per expert — how many reads (and staging slots) one miss costs.
    pub(super) fn per_expert(&self) -> usize {
        self.per_expert
    }

    /// The longest single read, which sizes a bounce slot.
    pub(super) fn max_read(&self) -> usize {
        self.table.iter().map(|r| r.span.len).max().unwrap_or(0)
    }

    /// Whether any block is chunked zstd, which the CPU decodes out of the bounce arena.
    pub(super) fn any_zstd(&self) -> bool {
        self.table.iter().any(|r| r.span.codec.is_zstd())
    }

    /// **Every region must land inside one slot, and every compressed record must start
    /// block-aligned, fit a pool slot as its aligned superset, and shrink.**
    ///
    /// Every expert is checked, not expert 0 as a representative: a set's layout is uniform
    /// today (a layer file's one region sits at offset 0 with the expert's raw length, and
    /// `ExpertSet::open_snapshot` refuses an expert whose lengths or offsets differ from the
    /// first), but the device copies this licenses are unchecked, so the fact they rest on is
    /// proven here rather than borrowed from another crate. The record conditions likewise
    /// re-assert what an indexed file's open already validated (`parse_and_check_entry`: an
    /// aligned offset, `disk_len <= stride`, `disk_len < expert_bytes`), at the boundary that
    /// spends them. ≤ 38,000 rows, well under a millisecond at open.
    fn check_reads_fit_their_slots(&self) -> Result<()> {
        let fmt = self.fmt.ext();
        ensure!(
            self.stride.is_multiple_of(ALIGN),
            "routed .{fmt} slot stride {} is not a multiple of the {ALIGN}-byte O_DIRECT block",
            self.stride,
        );
        for (row, regions) in self.table.chunks(self.per_expert).enumerate() {
            let (layer, expert) = (
                self.first_layer + row / self.n_experts,
                row % self.n_experts,
            );
            check_slot_fit(regions, self.stride)
                .with_context(|| format!("routed .{fmt} slot of ({layer},{expert})"))?;
            for r in regions.iter().filter(|r| r.span.codec.is_compressed()) {
                self.check_record(r)
                    .with_context(|| format!("routed .{fmt} block ({layer},{expert})"))?;
            }
        }
        Ok(())
    }

    /// One compressed record: block-aligned, its aligned superset inside a pool slot from the
    /// region's slot offset (the extent a kept record's copy writes), and smaller than the
    /// block it decodes to.
    fn check_record(&self, r: &ReadRegion) -> Result<()> {
        let (span, w) = (r.span, r.span.window());
        ensure!(
            w.sub == 0 && r.slot_off + w.nbytes <= self.pool_stride && span.len < span.raw_len,
            "compressed record at {} needs {} disk bytes of {} raw, against a {}-byte pool \
             slot: it must start on the {ALIGN}-byte block, fit the slot, and shrink",
            span.begin,
            w.nbytes,
            span.raw_len,
            self.pool_stride,
        );
        Ok(())
    }

    /// `(layer, expert)`'s RAM scale record and its decode into the slot at `slot`, or `None`
    /// when the table already reads the whole expert.
    pub(super) fn ram_decode(
        &self,
        layer: usize,
        expert: usize,
        slot: *mut u8,
    ) -> Result<Option<RamDecode>> {
        Ok(self
            .ram_entry(layer, expert)?
            .map(|(h, off, len)| RamDecode {
                // SAFETY: `off + len` lies inside the packed buffer `pack_heads` wrote these from.
                record: unsafe { h.buf.ptr().add(off) },
                len,
                dst: slot,
                raw_len: h.head,
            }))
    }

    /// `(layer, expert)`'s RAM scale record as host bytes, and the head it decodes to, or
    /// `None` when the table already reads the whole expert.
    #[cfg(feature = "corruption-probe")]
    pub(super) fn ram_record(&self, layer: usize, expert: usize) -> Result<Option<(&[u8], usize)>> {
        Ok(self.ram_entry(layer, expert)?.map(|(h, off, len)| {
            // SAFETY: `off + len` lies inside the packed buffer `pack_heads` wrote, which the
            // geometry owns and nothing writes after the pool opens.
            let record = unsafe { std::slice::from_raw_parts(h.buf.host().add(off), len) };
            (record, h.head)
        }))
    }

    /// The RAM heads and `(layer, expert)`'s `(offset, length)` in their pack.
    fn ram_entry(&self, layer: usize, expert: usize) -> Result<Option<(&RamHeads, usize, usize)>> {
        let Some(h) = &self.ram else {
            return Ok(None);
        };
        let row = self.row(layer)? * self.n_experts + expert;
        let &(off, len) =
            h.at.get(row)
                .context("unreachable: `row` bounds the index")?;
        Ok(Some((h, off, len)))
    }

    /// What this pool's fetch path costs, for [`FetchShape::charge`]: its reads per expert, one
    /// bounce slot per read (the widest aligned read), and the device bytes the RAM scale heads
    /// occupy, 0 without them.
    pub fn fetch_shape(&self, max_batch: usize) -> FetchShape {
        let ram_heads = self.ram.as_ref().map_or(0, |h| h.buf.mapped());
        FetchShape {
            reads_per_expert: self.per_expert(),
            max_batch,
            slot_span: Bytes(slot_span(self.max_read()) as u64),
            ram_resident: Bytes(ram_heads as u64),
        }
    }

    /// Whether the table leaves every expert's scale head to [`Self::ram_decode`].
    pub(super) fn holds_ram_heads(&self) -> bool {
        self.ram.is_some()
    }

    /// The applied line D6's gate requires of every arm, once at pool open: the source mode,
    /// the reads and mean bytes one miss costs from disk and from RAM, and the fetch ring.
    pub(super) fn log_reads(&self, ring: usize) {
        let experts = self.total_experts() as f64;
        let disk: usize = self.table.iter().map(|r| r.span.window().nbytes).sum();
        let ram: usize = self
            .ram
            .iter()
            .flat_map(|h| &h.at)
            .map(|&(_, len)| len)
            .sum();
        let codec = |f: fn(&BlockCodec) -> bool| self.table.iter().any(|r| f(&r.span.codec));
        let mode = if self.ram.is_some() {
            "scales-in-ram"
        } else if codec(|c| matches!(c, BlockCodec::RansHead(_))) {
            "rans-head-copy"
        } else if codec(|c| c.is_compressed()) {
            "compressed"
        } else {
            "raw"
        };
        tracing::info!(
            "expert source applied: {mode}: {} read(s)/miss, {:.0} B/miss from disk, {:.0} B/miss \
             from RAM; ring {ring}",
            self.per_expert,
            disk as f64 / experts,
            ram as f64 / experts,
        );
    }

    /// Bytes one resident pool slot occupies — see [`PoolKind`].
    pub(super) fn pool_stride(&self) -> usize {
        self.pool_stride
    }

    /// What a resident pool slot holds.
    pub(super) fn kind(&self) -> PoolKind {
        self.kind
    }

    /// The cold-read regions for `(layer, expert)`, by ABSOLUTE layer id.
    ///
    /// The `layer - first_layer` subtraction lives here, with the table it indexes:
    /// indexing the table with its own basis removes the disagreement instead of
    /// checking for it.
    pub(super) fn regions(&self, layer: usize, expert: usize) -> Result<&[ReadRegion]> {
        let i = (self.row(layer)? * self.n_experts + expert) * self.per_expert;
        self.table
            .get(i..i + self.per_expert)
            .context("unreachable: `row` bounds both indices")
    }

    /// `layer`'s row in [`Self::table`], both ends checked.
    ///
    /// **`expert` is bounded here too, and a `table.get()` alone would not do it.** The
    /// index is `row * n_experts + expert`, so on any row but the LAST an
    /// `expert >= n_experts` lands inside the table on a later layer's row and comes back
    /// `Ok` with that layer's fd and offset — a silently wrong cold read, not an error.
    /// Concretely on a 3-layer fixture, `(0, 256)` would return layer 1 expert 0.
    /// `ExpertSet::read_regions` bounds `expert`, but that ran at table-BUILD time; nothing
    /// re-checked it at lookup.
    ///
    /// Split out from [`Self::regions`] so [`RoutedPool::submit`](super::RoutedPool::submit)
    /// can run it BEFORE it mutates anything — see the range check at the top of `submit`
    /// for why that ordering is not a style preference.
    fn row(&self, layer: usize) -> Result<usize> {
        let rows = self.rows();
        let row = layer.checked_sub(self.first_layer).filter(|&r| r < rows);
        row.with_context(|| {
            format!(
                "layer {layer} is outside a .{} set over {rows} layers from layer {}",
                self.fmt.ext(),
                self.first_layer,
            )
        })
    }

    /// Is `(layer, expert)` addressable? The pre-flight half of [`Self::regions`].
    pub(super) fn addressable(&self, layer: usize, expert: usize) -> Result<()> {
        self.row(layer)?;
        ensure!(
            expert < self.n_experts,
            "expert {expert} >= {} in a .{} set",
            self.n_experts,
            self.fmt.ext(),
        );
        Ok(())
    }

    /// How many layer rows the table holds — the row basis [`Self::row`] bounds against.
    fn rows(&self) -> usize {
        self.table.len() / (self.n_experts * self.per_expert)
    }

    /// The stored layer ids this set covers, in table order.
    ///
    /// The population walk's outer axis: the set's own range, never a config's, so a walk
    /// over it cannot address a layer the table has no row for. Read-only, like everything
    /// else here — the preload places slots, it does not move rows.
    pub(super) fn layer_range(&self) -> std::ops::Range<usize> {
        self.first_layer..self.first_layer + self.rows()
    }

    /// Routed experts per layer — the population walk's inner axis.
    pub(super) fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// Every `(layer, expert)` this set can hold, `rows · n_experts` — the population a
    /// preload must place to call itself complete.
    pub(super) fn total_experts(&self) -> usize {
        self.table.len() / self.per_expert
    }
}

#[cfg(test)]
mod tests;
