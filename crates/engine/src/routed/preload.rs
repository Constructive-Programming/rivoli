//! Preload a routed set at startup: all of it where it fits the pool, so decode runs with zero
//! misses, or as much as fits ([`RoutedPool::preload_fitting`]).
//!
//! [`RoutedPool::submit`](super::RoutedPool::submit) fills the pool the way a cache wants
//! to be filled — on demand, one layer's picks at a time. That is the right shape for the
//! streaming arm and the wrong one for a set the placement already pinned in full: on
//! Inkling 2 Mini MXFP8 at 64 GiB every one of the 3072 experts (23.5 GiB) is resident by
//! decision, so every expert no prefill layer touched would be a cold miss on the demand
//! path — NVMe latency plus a bounce copy, spent before the same bytes are read again as
//! hits. [`RoutedPool::preload_all`] spends that once, at startup, in parallel, and hands
//! decode a pool that is 100% resident.
//!
//! **P4: this moves bytes, never text.** The slot each expert lands in, and the offset
//! within it, are exactly what the miss path would have produced (`geom.regions` for the
//! source, `arena` placement for the destination), so a preloaded run and a lazily-filled
//! one decode bit-identical ids — which is why the P4 arm's pinned side may now see
//! `first_misses == 0` while still agreeing with its streamed side.
//!
//! Three rules this module exists to keep:
//!
//! 1. **All or nothing, unless the caller asks for a prefix.** A partial preload would admit keys
//!    into the policy before the run's own first access and so change which keys 2Q's admission
//!    order evicts later —
//!    a bytes/token change on the STREAMING arm, bought by an optimization for the
//!    resident one. `preload_all` returns `Ok(0)` unless the whole set fits.
//!    [`RoutedPool::preload_fitting`] is the prefix: a warm start for an arm that wants its first
//!    tokens served from memory, whose experts are evicted like any other once decode misses.
//! 2. **`--trace` keeps its cold misses.** The capture exists to record the demand path,
//!    and the `trace`-feature poison fill exists to make a read-before-write loud; a
//!    preload would empty both. A capturing run skips the preload entirely.
//! 3. **A preload is not a miss.** `hits`/`misses` count DEMAND accesses, and every
//!    benchmark, every p4 arm and the seam's `DecodeStats` read them as such. Placement
//!    goes through `alloc` (policy + arena), never through `submit`, so both counters
//!    stay 0.

use super::{RoutedGeom, RoutedPool, expert_key};
use crate::pool_slot::PoolKind;
use anyhow::{Context, Result, bail, ensure};
use rivoli_artifact::format::{ReadRegion, read_regions_into};
use std::time::Instant;

/// How many `pread`s run at once.
///
/// One blocking `pread` occupies one device queue slot, so this is a queue depth. The
/// measured array delivers 6.69 GB/s at P≥4 and 2.53 GB/s at depth 1 (`fetch::stream`'s
/// module docs, measured on this box), so four is where the NVMe stops being the limit.
const PRELOAD_THREADS: usize = 4;

/// One expert's preload read: its regions and its slot, resolved on the main thread so the
/// workers share nothing mutable.
///
/// `dst` is a `usize` rather than a `*mut u8` for one reason: a raw pointer is not `Send`,
/// and the whole point is to hand disjoint slots to several threads. The cast back happens
/// at the single place that dereferences it ([`read_slot`]), under its SAFETY argument.
struct SlotRead<'a> {
    regions: &'a [ReadRegion],
    /// This expert's slot base in the pool's HOST mapping.
    dst: usize,
    /// Store the compressed record itself (compressed-in-RAM pool) instead of decoding.
    keep_compressed: bool,
}

impl RoutedPool {
    /// Place and fill EVERY expert this set holds, so the first demand access is a hit.
    ///
    /// Returns the number of experts preloaded, and `0` when there is nothing to do or it
    /// would not apply: an empty set, a set that does not fit the budget, or `--trace`
    /// capturing (this module's rule 2). Callers gate on the placement's own answer
    /// (`pinned == total`) and this is the byte-level restatement of it — the placement's
    /// number is a partition decision, the budget check here is what the arena will
    /// actually honour.
    pub fn preload_all(&mut self) -> Result<usize> {
        let total = self.geom.total_experts();
        if total == 0 || self.preload_bypassed() {
            return Ok(0);
        }
        // The precondition of the whole-set claim: with
        // `total · stride` inside the budget the policy's `evict_until_fits` cannot find a
        // victim (every policy sheds only while `resident + incoming > budget`) and the
        // arena's gap cannot close, so the whole set is placed with zero evictions and
        // zero relocations. Under it, `place_all`'s population check is unreachable — and
        // it is still there, because that is the claim this function is trusted on.
        if !self.holds_all() {
            return Ok(0);
        }
        let population: Vec<(usize, usize)> = all_experts(&self.geom).collect();
        self.preload(&population)
    }

    /// Does the budget hold every expert of the set?
    pub fn holds_all(&self) -> bool {
        let every = self.geom.total_experts();
        every.saturating_mul(self.geom.pool_stride()) <= self.arena.budget()
    }

    /// Place and fill as many experts as the budget holds, in table order, whole set or not.
    /// Returns how many; `0` under the runs [`Self::preload_all`] also leaves cold.
    pub fn preload_fitting(&mut self) -> Result<usize> {
        if self.preload_bypassed() {
            return Ok(0);
        }
        let fit = self.arena.budget() / self.geom.pool_stride();
        let population: Vec<(usize, usize)> = all_experts(&self.geom).take(fit).collect();
        self.preload(&population)
    }

    /// Place and fill `population`, which the budget holds.
    fn preload(&mut self, population: &[(usize, usize)]) -> Result<usize> {
        let started = Instant::now();
        let (n, total) = (population.len(), self.geom.total_experts());
        self.place_all(population)?;
        // The population check, and it runs BEFORE a byte is written: a key evicted during
        // placement would have handed its slot to a later key, so filling the read list
        // first would write one expert's bytes into another's slot.
        ensure!(
            self.slot_of.len() == n,
            "routed pool preload placed {} of {n} experts under a budget that holds \
             them all — a key was evicted, so the byte accounting disagrees with the policy",
            self.slot_of.len(),
        );
        // A preload is placement, not a demand access: `hits`/`misses` are what the p4 arms
        // and every benchmark read as the run's cache behaviour, and this path must leave
        // them alone. Unreachable by construction (nothing here calls `submit`), asserted
        // because that is the claim the counters are trusted on.
        debug_assert_eq!(
            self.hits + self.misses,
            0,
            "a preload is not a demand access"
        );
        // `alloc` can leave null-stream work in flight: the `trace` FEATURE's poison fill of
        // every slot it places, and a relocation copy if one ever happens here (the budget
        // precondition above says none does). The fill below is a CPU-driven DMA write that
        // stream does not order, so a fill or copy still in flight would land on top of the real
        // bytes. One join for the whole set, where `admit_misses` joins once per batch.
        rivoli_backend::device_sync()?;
        let reads = self.read_list(population)?;
        fill_slots(&reads, self.geom.pool_stride())?;
        self.mark_all_loaded();
        let secs = started.elapsed().as_secs_f64().max(1e-6);
        let gib = (n as f64 * self.geom.pool_stride() as f64) / (1u64 << 30) as f64;
        tracing::info!(
            "routed pool preload: {n} of {total} routed experts loaded in {secs:.2} s ({:.1} GiB/s)",
            gib / secs,
        );
        Ok(n)
    }

    /// Place every expert in the policy and the arena, before a single byte is read.
    ///
    /// All on the calling thread, so `slot_of`/`key_at` are complete and every slot's
    /// address is FINAL before a worker touches one — which is what lets the fill hand out
    /// disjoint slices and share no mutable state at all.
    ///
    /// `begin_batch` after every key, not once: `pinned` is what stops an eviction from
    /// taking a key the batch still has to resolve, and a preload has no batch. Clearing it
    /// per key holds the set at one entry instead of 3072 and leaves it EMPTY, which is the
    /// state a fresh pool is in and the one `submit`'s own `begin_batch` produces. It cannot
    /// cost a placement: the precondition proved no eviction is possible, and the population
    /// check at the call site is what would say so if that ever stopped being true.
    fn place_all(&mut self, population: &[(usize, usize)]) -> Result<()> {
        for &(layer, expert) in population {
            self.alloc(expert_key(layer, expert))?;
            self.policy.begin_batch();
        }
        Ok(())
    }

    /// Runs on which the whole-set preload must not run: under `--trace`, and under
    /// `--scales-in-ram`, whose table is not a whole expert (and whose pool, holding the whole
    /// set, would have no misses for the RAM heads to save).
    fn preload_bypassed(&self) -> bool {
        self.trace.is_some() || self.geom.holds_ram_heads()
    }

    /// The per-expert read list, in population order: each expert's regions and its slot's
    /// HOST mapping.
    fn read_list(&self, population: &[(usize, usize)]) -> Result<Vec<SlotRead<'_>>> {
        let mut reads = Vec::with_capacity(population.len());
        for &(layer, expert) in population {
            let (hot, idx) = self.slot(expert_key(layer, expert)).with_context(|| {
                format!("preload: (layer {layer}, expert {expert}) has no slot")
            })?;
            reads.push(SlotRead {
                regions: self.geom.regions(layer, expert)?,
                dst: self.host_ptr(hot, idx) as usize,
                keep_compressed: self.geom.kind() != PoolKind::Raw,
            });
        }
        Ok(reads)
    }

    /// Mark every placed key loaded — the `is_loaded` sweep the first `submit` needs
    /// (without it every preloaded expert would report `READ-BEFORE-WRITE` on its first
    /// hit).
    ///
    /// Swept from `slot_of` rather than re-walked: the keys that have a slot ARE the
    /// population the check above just counted, so there is no second traversal that could
    /// disagree with it about what was placed.
    fn mark_all_loaded(&mut self) {
        let keys: Vec<u32> = self.slot_of.keys().copied().collect();
        for k in keys {
            self.mark_loaded(k);
        }
    }
}

/// Every `(layer, expert)` this set holds, in table order.
///
/// Collected by the caller rather than iterated in place: placement needs `&mut self`
/// while the geometry is what it is walking, and one small `Vec` buys both loops the same
/// order without a borrow dance.
fn all_experts(geom: &RoutedGeom) -> impl Iterator<Item = (usize, usize)> + '_ {
    geom.layer_range()
        .flat_map(move |layer| (0..geom.n_experts()).map(move |expert| (layer, expert)))
}

/// Fill every slot from its file, on [`PRELOAD_THREADS`] threads.
///
/// **Straight into the pool slot where a region allows it, with no bounce arena and no
/// device stream traffic.** The streamer's bounce hop exists for the DEMAND path, where it
/// buys 12.4 GB/s against 5.66 GB/s of DMA into VMM pages (measured 2026-07-30,
/// `fetch::stream`'s module docs) on every miss of a run. A preload pays it once: 23.5 GiB
/// at the direct rate is ~4 s of startup against ~2 s of reads plus a second copy, and it
/// buys the fill its whole design — one thread per disjoint slot, nothing to synchronise.
/// A rivoli layer file's one aligned region is read that way ([`read_regions_into`]'s
/// direct case). An upstream snapshot's regions start off a block boundary, so their aligned
/// supersets would overlap each other's slot bytes: each goes through the worker's own
/// staging buffer and only its useful window is copied. That copy's cost is UNMEASURED; the
/// rate the log prints is measured, not this comment's arithmetic.
///
/// Coherence needs no fence of its own. The direct case's bytes are written by the kernel's
/// DMA engine, the staged case's by CPU stores; for both the argument is the one
/// `VmmBuf::ptr_mut` records for the io_uring DMA fill: the reading kernel's dispatch packet
/// carries a system-scope acquire that invalidates the GPU caches, and here the preload
/// additionally precedes every launch that could have cached anything in this VMM.
fn fill_slots(reads: &[SlotRead<'_>], slot_len: usize) -> Result<()> {
    let per_thread = reads.len().div_ceil(PRELOAD_THREADS).max(1);
    std::thread::scope(|scope| {
        // Every worker is spawned BEFORE the first join: joining as we go would serialize
        // the fill back to one outstanding read, which is the 2.53 GB/s arm.
        let mut workers = Vec::with_capacity(PRELOAD_THREADS);
        for part in reads.chunks(per_thread) {
            workers.push(scope.spawn(move || {
                let mut staging = Vec::new();
                part.iter()
                    .try_for_each(|r| read_slot(r, slot_len, &mut staging))
            }));
        }
        for w in workers {
            match w.join() {
                Ok(done) => done?,
                Err(_) => bail!("routed pool preload: a fill worker panicked"),
            }
        }
        Ok(())
    })
}

/// Read one expert's regions into its `slot_len`-byte slot: decoded where the region is a
/// compressed block the pool holds raw, kept as stored where the pool holds compressed
/// records ([`DiskSpan::as_stored`](rivoli_artifact::format::DiskSpan::as_stored)).
fn read_slot(r: &SlotRead<'_>, slot_len: usize, staging: &mut Vec<u8>) -> Result<()> {
    // SAFETY: `r.dst` is one slot's host base in the pool VMM and owns `slot_len` writable
    // bytes; the read list gives every slot exactly one owner, so no other thread (and no
    // device work — the preload runs before the first launch) touches it. The regions' fds
    // belong to the `ExpertSet` the geometry was tabulated from, which outlives the pool.
    let slot = unsafe { std::slice::from_raw_parts_mut(r.dst as *mut u8, slot_len) };
    let stored: Vec<ReadRegion>;
    let regions = if r.keep_compressed {
        stored = r
            .regions
            .iter()
            .map(|g| ReadRegion {
                span: g.span.as_stored(),
                ..*g
            })
            .collect();
        &stored
    } else {
        r.regions
    };
    read_regions_into(regions, slot, staging).context("routed pool preload")
}
