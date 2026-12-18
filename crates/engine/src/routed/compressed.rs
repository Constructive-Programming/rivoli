//! Compressed-in-RAM routed pool: every expert block is a Wave32 rANS (`RAN3`) record
//! smaller than the raw slot, so the arena stores compressed bytes and each layer decodes
//! its selected experts into a per-layer scratch slot on demand.
//!
//! The pool's slots hold `pool_stride` bytes (the largest aligned `disk_len`) instead of
//! the raw `stride`, which fits more experts in the same `--max-mem`. Each `submit`
//! decodes hits from their resident compressed slot and every miss from the fetch bounce
//! into the same scratch, returning a ticket that gates the consumer on the decode:
//! hits signal on the scratch stream, misses on the reaper's fetch stream.

use super::{
    MAX_BATCH, PoolCfg, ResolvedBatch, RoutedGeom, RoutedPool, Selection, expert_key, slot_at,
};
use crate::device::VmmBuf;
use crate::fetch::asyncfetch::{ReadSpec, Ticket};
use crate::fetch::stream::ALIGN;
use anyhow::{Context, Result, ensure};
use rivoli_backend::Stream;

/// Per-layer uncompressed decode destination plus the dedicated HIP stream that decodes
/// resident compressed hits before the consumer launches.
pub(super) struct CompressedScratch {
    #[allow(dead_code)] // RAII owner of the scratch VMM; addressed via `base`
    buf: VmmBuf,
    base: *mut u8,
    raw_stride: usize,
    stream: Stream,
}

impl CompressedScratch {
    pub(super) fn new(max_batch: usize, raw_stride: usize) -> Result<Self> {
        let bytes = max_batch * raw_stride;
        let mut buf = VmmBuf::new(bytes)?;
        let base = buf.ptr_mut();
        Ok(Self {
            buf,
            base,
            raw_stride,
            stream: Stream::new()?,
        })
    }

    pub(super) fn slot_ptr(&self, idx: usize) -> *mut u8 {
        // SAFETY: callers pass a selection index < `max_batch`, and the VMM holds
        // `max_batch * raw_stride` bytes.
        unsafe { self.base.add(idx * self.raw_stride) }
    }

    /// Enqueue GPU rANS decode of one resident compressed hit into scratch slot `scratch_idx`.
    /// `flush_hits` retires all enqueued hit decodes before `submit` returns `Ticket::RESIDENT`,
    /// so consumers treat decoded hits as ready resident weights without cross-timeline waits.
    pub(super) fn decode_hit(
        &mut self,
        comp_src: *const u8,
        scratch_idx: usize,
        raw_len: usize,
    ) -> Result<Ticket> {
        let n_tiles = raw_len.div_ceil(rivoli_artifact::rans::RANS_TILE_BYTES);
        // SAFETY: `comp_src` is the resident compressed slot; `slot_ptr` owns `raw_len`
        // bytes in the scratch VMM; `flush_hits` completes before `submit` returns.
        unsafe {
            rivoli_backend::launch_rans_decode(
                comp_src,
                self.slot_ptr(scratch_idx),
                raw_len,
                n_tiles,
                self.stream.raw(),
            )
        }?;
        Ok(Ticket::RESIDENT)
    }

    pub(super) fn flush_hits(&self) -> Result<()> {
        rivoli_backend::block_on(rivoli_backend::stream_signal(self.stream.raw())?);
        Ok(())
    }
}

/// The pool allocation plan: the arena budget after carving compressed decode scratch, the
/// slot stride the arena packs by, and the scratch itself when the geometry qualifies.
pub(super) struct PoolLayout {
    pub(super) arena_budget: usize,
    pub(super) pool_stride: usize,
    pub(super) scratch: Option<CompressedScratch>,
}

impl PoolLayout {
    pub(super) fn new(geom: &RoutedGeom, budget: usize, max_batch: usize) -> Result<Self> {
        let pool_stride = geom.pool_stride();
        if geom.compressed_pool() {
            let scratch_bytes = max_batch * geom.stride;
            ensure!(
                budget >= scratch_bytes + max_batch * pool_stride,
                "routed pool budget {:.2} GiB cannot hold one batch of {max_batch} experts \
                 plus its {:.2} GiB decode scratch — raise --max-mem",
                budget as f64 / (1u64 << 30) as f64,
                scratch_bytes as f64 / (1u64 << 30) as f64,
            );
            let arena_budget = (budget - scratch_bytes) & !(ALIGN - 1);
            return Ok(Self {
                arena_budget,
                pool_stride,
                scratch: Some(CompressedScratch::new(max_batch, geom.stride)?),
            });
        }
        // A pool that cannot hold ONE BATCH cannot make progress: every key in a batch
        // is pinned, so `evict_until_fits` finds nothing to reclaim, `alloc_step`
        // returns `NeedFree` and `alloc` bails with "arena NeedFree after policy
        // eviction — byte-accounting bug". That message accuses the arena of a defect
        // the user's `--max-mem` caused. Refused here instead, at startup, with both
        // numbers.
        //
        // **`max_batch`, not `top_k`, and the two genuinely differ.** GLM submits the
        // UNION of `MAXROW` rows' picks, so its batch is `top_k · MAXROW + n_shared`.
        // Sizing this from `top_k` alone left GLM budgets between 8 and 16 slots
        // passing startup and failing mid-run with the arena message — the exact case
        // this check was added to replace. `top_k` still sizes the io_uring ring, which
        // is a per-layer demand count.
        let one_batch = max_batch * pool_stride;
        ensure!(
            budget >= one_batch,
            "routed pool budget {:.2} GiB cannot hold one batch of {} experts \
             ({:.2} GiB) — raise --max-mem",
            budget as f64 / (1u64 << 30) as f64,
            max_batch,
            one_batch as f64 / (1u64 << 30) as f64,
        );
        Ok(Self {
            arena_budget: budget,
            pool_stride,
            scratch: None,
        })
    }

    pub(super) fn log(&self, cfg: &PoolCfg<'_>, geom: &RoutedGeom) {
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        let slots = self.arena_budget / self.pool_stride;
        let arena_gib = gib(self.arena_budget);
        if self.scratch.is_some() || geom.fused_mxfp8_pool() {
            let (tag, sc_gib) = if self.scratch.is_some() {
                ("compressed-in-ram", gib(cfg.max_batch * geom.stride))
            } else {
                ("fused-rans-in-ram", 0.0)
            };
            tracing::info!(
                "routed pool [{} {} {tag}]: {arena_gib:.1} GiB arena + {sc_gib:.2} GiB scratch \
                 (~{slots} slots, {}B/slot vs {}B raw)",
                cfg.policy,
                geom.fmt.ext(),
                self.pool_stride,
                geom.stride,
            );
        } else {
            tracing::info!(
                "routed pool [{} {}]: {arena_gib:.1} GiB budget (~{slots} slots, {}B/slot)",
                cfg.policy,
                geom.fmt.ext(),
                self.pool_stride,
            );
        }
    }
}

impl RoutedPool {
    /// Resolve each key's final slot and hand this batch's cold reads to the reaper.
    ///
    /// Compressed-in-RAM pools decode hits into their scratch slot and send misses'
    /// compressed records through the fetch ring (which caches them in the pool slot and
    /// decodes into scratch), while raw pools resolve resident slots directly.
    pub(super) fn resolve(
        &mut self,
        sel: Selection<'_>,
        is_hit: &[bool; MAX_BATCH],
        out: &mut ResolvedBatch,
    ) -> Result<()> {
        ensure!(
            self.scratch.is_none() || sel.experts.len() <= self.max_batch,
            "submit: {} experts exceeds pool max_batch {} on a compressed-in-RAM pool",
            sel.experts.len(),
            self.max_batch
        );
        let mut reads: Vec<ReadSpec> = Vec::new();
        let mut miss_sel: Vec<usize> = Vec::new();
        out.tickets.resize(sel.experts.len(), Ticket::RESIDENT);
        for (i, &e) in sel.experts.iter().enumerate() {
            let (base, decode_dst, host_ptr, spec) =
                self.resolve_one((sel.layer, i, e), is_hit[i], &mut out.tickets[i])?;
            // SAFETY: address arithmetic into the resolved slot; offsets derive from one
            // `RoutedFmt`, and bytes land when `out.tickets[i]` resolves.
            out.slots.push(unsafe { slot_at(base, &self.geom.off) });
            if !is_hit[i] {
                reads.push(ReadSpec {
                    fd: spec.fd,
                    begin: spec.begin,
                    len: spec.disk_len,
                    raw_len: spec.raw_len,
                    codec: spec.codec,
                    dst: host_ptr,
                    decode_dst,
                    fold: sel.fold,
                });
                miss_sel.push(i);
            }
        }
        for &i in &miss_sel {
            self.pending_loaded
                .push(expert_key(sel.layer, sel.experts[i]));
        }
        if let Some(scratch) = self.scratch.as_ref()
            && miss_sel.len() < sel.experts.len()
        {
            scratch.flush_hits()?;
        }
        let miss_tickets = self.fetch.submit(reads)?;
        for (k, &i) in miss_sel.iter().enumerate() {
            out.tickets[i] = miss_tickets[k];
        }
        Ok(())
    }

    fn resolve_one(
        &mut self,
        (layer, i, e): (usize, usize, usize),
        hit: bool,
        ticket: &mut Ticket,
    ) -> Result<(
        *const u8,
        *mut u8,
        *mut u8,
        rivoli_artifact::format::ExpertReadSpec,
    )> {
        let (hot, idx) = self
            .slot(expert_key(layer, e))
            .context("expert not resident after alloc (batch exceeds pool — raise --max-mem)")?;
        let spec = self.geom.spec(layer, e)?;
        let (dev_ptr, host_ptr) = (self.ptr(hot, idx), self.host_ptr(hot, idx));
        let Some(scratch) = self.scratch.as_mut() else {
            return Ok((dev_ptr as *const u8, std::ptr::null_mut(), host_ptr, spec));
        };
        let sc_ptr = scratch.slot_ptr(i);
        if hit {
            *ticket = scratch.decode_hit(dev_ptr, i, spec.raw_len)?;
        }
        Ok((sc_ptr as *const u8, sc_ptr, host_ptr, spec))
    }
}
