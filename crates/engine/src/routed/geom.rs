//! The routed set's STATIC geometry: the pool key packing, the six projection offsets
//! resolved to device addresses, and the per-`(layer,expert)` O_DIRECT read-spec table.
//!
//! Split out of `routed.rs` when that file crossed the 800-line soft cap
//! (`crates/cli/build.rs`); the cut is by cohesion, not by size. Nothing here holds
//! residency state or mutates: every value is fixed at `open()` from the artifact and
//! read-only for the rest of the run, which is exactly the half of the pool that has no
//! interaction with eviction, relocation or the fetch ring. The comments carrying the
//! measurements that justified each choice travel with their code.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{ExpertReadSpec, ExpertSet, RoutedFmt};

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

/// The routed set's geometry: the projection offsets, which format decodes it, the slot
/// stride, and the per-`(layer,expert)` O_DIRECT read-spec table. ONE per pool — the
/// arena still has two ends (that is 2Q's shape), but both ends hold this same layout,
/// so compaction is always a same-size move and no check has to keep two copies agreeing.
#[derive(Clone)]
pub struct RoutedGeom {
    pub(super) off: [usize; 6],
    pub(super) fmt: RoutedFmt,
    pub(super) stride: usize,
    /// Bytes one resident pool slot occupies: `stride` for raw/zstd pools, or the largest
    /// compressed disk superset when every block is rANS and it is smaller than `stride`.
    pub(super) pool_stride: usize,
    /// Every block is rANS and `pool_stride < stride`, so the pool stores compressed records
    /// and decodes into a per-layer scratch slot on demand.
    pub(super) compressed_pool: bool,
    /// Every block is fused MXFP8 rANS (`FMX8`) and `pool_stride < stride`, so the pool stores
    /// compressed records directly in RAM with ZERO decode scratch VMM and the fused MoE kernel
    /// consumes them straight from the slot.
    pub(super) fused_mxfp8_pool: bool,
    /// Read spec per `(layer - first_layer) * n_experts + expert`.
    table: Vec<ExpertReadSpec>,
    /// The row basis of `table`, kept WITH the table rather than beside it in
    /// [`RoutedPool`](super::RoutedPool): `(layer - first_layer) * n_experts + expert`
    /// indexed with a `first_layer` from somewhere else reads a different layer's expert
    /// and fails no check. [`RoutedGeom::spec`] is the only reader, so there is no second
    /// copy to disagree — which is why the pool has no guard comparing bases, and why it
    /// should not grow one.
    first_layer: usize,
    n_experts: usize,
}

impl RoutedGeom {
    /// Tabulate one set's read specs, taking EVERYTHING from the set: the format, the six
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
        let layers = src.layers();
        let n_experts = src.n_experts();
        let first_layer = layers.start;
        let mut table = Vec::with_capacity(layers.len() * n_experts);
        for l in layers {
            for e in 0..n_experts {
                table.push(src.read_spec(l, e)?);
            }
        }
        let stride = src.expert_slot();
        const A: usize = crate::fetch::stream::ALIGN;
        let max_disk = table
            .iter()
            .map(|e| e.disk_len.next_multiple_of(A))
            .max()
            .unwrap_or(stride);
        let all_rans = !table.is_empty() && table.iter().all(|e| e.codec.is_rans());
        let all_fused = !table.is_empty() && table.iter().all(|e| e.codec.is_rans_mxfp8());
        let (compressed_pool, fused_mxfp8_pool, pool_stride) = if all_rans && max_disk < stride {
            (true, false, max_disk)
        } else if all_fused && max_disk < stride {
            (false, true, max_disk)
        } else {
            (false, false, stride)
        };
        let me = Self {
            off: src.slot_offsets(),
            fmt: src.fmt(),
            stride,
            pool_stride,
            compressed_pool,
            fused_mxfp8_pool,
            table,
            first_layer,
            n_experts,
        };
        me.check_reads_fit_their_slots()?;
        Ok(me)
    }

    /// **Every read must start block-aligned, its aligned disk superset must fit one slot,
    /// its uncompressed output must fit the slot, and compressed records must shrink.**
    ///
    /// Scans every table entry (≤ 38,000, well under a millisecond at open): v2 indexed
    /// layers carry per-block offsets and lengths, so the affine v1 argument no longer covers
    /// them.
    fn check_reads_fit_their_slots(&self) -> Result<()> {
        const A: usize = crate::fetch::stream::ALIGN;
        ensure!(
            self.stride.is_multiple_of(A),
            "routed .{} slot stride {} is not a multiple of the {A}-byte O_DIRECT block",
            self.fmt.ext(),
            self.stride,
        );
        for (i, entry) in self.table.iter().enumerate() {
            let (layer, expert) = (self.first_layer + i / self.n_experts, i % self.n_experts);
            ensure!(
                entry.begin.is_multiple_of(A),
                "routed .{fmt} block ({layer},{expert}) starts at {} (not a multiple of {A})",
                entry.begin,
                fmt = self.fmt.ext(),
            );
            let superset = entry.disk_len.next_multiple_of(A);
            ensure!(
                superset <= self.pool_stride,
                "routed .{fmt} block ({layer},{expert}) needs {superset} disk bytes but a slot is {}",
                self.pool_stride,
                fmt = self.fmt.ext(),
            );
            ensure!(
                entry.raw_len <= self.stride,
                "routed .{fmt} block ({layer},{expert}) outputs {} bytes but a slot is {}",
                entry.raw_len,
                self.stride,
                fmt = self.fmt.ext(),
            );
            if entry.is_compressed() {
                ensure!(
                    entry.disk_len < entry.raw_len,
                    "routed .{fmt} compressed block ({layer},{expert}) disk_len {} >= raw_len {}",
                    entry.disk_len,
                    entry.raw_len,
                    fmt = self.fmt.ext(),
                );
            }
        }
        Ok(())
    }

    /// Bytes one resident pool slot occupies — see [`Self::pool_stride`].
    pub(super) fn pool_stride(&self) -> usize {
        self.pool_stride
    }

    /// Does this geometry store compressed records in the pool and decode on demand?
    pub(super) fn compressed_pool(&self) -> bool {
        self.compressed_pool
    }

    /// Does this geometry store fused `FMX8` records in the pool for zero-scratch GPU GEMV?
    pub(super) fn fused_mxfp8_pool(&self) -> bool {
        self.fused_mxfp8_pool
    }

    /// The cold-read spec for `(layer, expert)`, by ABSOLUTE layer id.
    ///
    /// The `layer - first_layer` subtraction lives here, with the table it indexes:
    /// indexing the table with its own basis removes the disagreement instead of
    /// checking for it.
    pub(super) fn spec(&self, layer: usize, expert: usize) -> Result<ExpertReadSpec> {
        self.row(layer)?;
        self.table
            .get(self.row(layer)? * self.n_experts + expert)
            .copied()
            .context("unreachable: `row` bounds both indices")
    }

    /// `layer`'s row in [`Self::table`], both ends checked.
    ///
    /// **`expert` is bounded here too, and a `table.get()` alone would not do it.** The
    /// index is `row * n_experts + expert`, so on any row but the LAST an
    /// `expert >= n_experts` lands inside the table on a later layer's row and comes back
    /// `Ok` with that layer's fd and offset — a silently wrong cold read, not an error.
    /// Concretely on a 3-layer fixture, `(0, 256)` would return layer 1 expert 0.
    /// `ExpertSet::read_spec` bounds `expert`, but that ran at table-BUILD time; nothing
    /// re-checked it at lookup.
    ///
    /// Split out from [`Self::spec`] so [`RoutedPool::submit`](super::RoutedPool::submit)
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

    /// Is `(layer, expert)` addressable? The pre-flight half of [`Self::spec`].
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
        self.table.len() / self.n_experts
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
        self.table.len()
    }
}
