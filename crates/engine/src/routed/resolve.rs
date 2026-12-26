//! Resolving one batch once its keys are admitted: each key's slot becomes the descriptor the
//! consumer launches from, and each miss becomes the cold reads the reaper queues.

use super::{MAX_BATCH, ResolvedBatch, RoutedPool, Selection, expert_key, slot_at};
use crate::fetch::asyncfetch::{FetchFolds, ReadSpec, Ticket};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::ReadRegion;

/// One cold expert in a batch: its index in the selection, and its first read, whose ticket
/// gates the whole expert because its tickets publish together (`asyncfetch::GroupGate`).
struct Miss {
    sel: usize,
    first_read: usize,
}

/// Where one key's descriptor and cold reads point.
struct SlotTargets {
    /// The device base its descriptor is built from: the pool slot, or on a compressed-in-RAM
    /// pool the decode scratch slot.
    base: *const u8,
    /// The host address of its pool slot, which a miss's cold reads target.
    host: *mut u8,
    /// Where a miss's kept record decodes to; null on a pool that holds raw experts.
    decode_dst: *mut u8,
}

impl SlotTargets {
    /// The cold read of region `r` of this slot's expert, as read `group` of the batch.
    fn read(&self, r: &ReadRegion, group: usize, fold: FetchFolds) -> ReadSpec {
        ReadSpec {
            fd: r.fd,
            span: r.span,
            // SAFETY: address arithmetic inside the slot `host` heads: `check_slot_fit` (at
            // `RoutedGeom::new`) holds every region inside one slot.
            dst: unsafe { self.host.add(r.slot_off) },
            group,
            decode_dst: self.decode_dst,
            fold,
            ram: None,
        }
    }
}

impl RoutedPool {
    /// Resolve each key's final slot and hand this batch's cold reads to the reaper, which
    /// queues+submits (all reads start at once) and signals a miss's tickets once all its
    /// regions' copies are queued.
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
        let mut misses: Vec<Miss> = Vec::new();
        // A resident expert's data is already there, so it carries the RESIDENT ticket
        // (value 0, satisfied on arrival) — unless a compressed hit's decode replaces it.
        // Every expert therefore has a ticket and the caller has one code path — there is no
        // residency bool for anyone to branch on. An expert read ahead is a hit whose bytes may
        // still be on their way: it carries its read's ticket.
        let keys = sel.experts.iter().map(|&e| expert_key(sel.layer, e));
        let on_hand = keys.map(|k| self.ahead.ticket(k).unwrap_or(Ticket::RESIDENT));
        out.tickets.extend(on_hand);
        for (i, &e) in sel.experts.iter().enumerate() {
            let hit_ticket = is_hit[i].then_some(&mut out.tickets[i]);
            let t = self.resolve_one(&sel, i, hit_ticket)?;
            // SAFETY: address arithmetic into the resolved slot. The offsets are inside it by
            // construction: `ExpertSet::open_routed` derives stride and offsets from ONE
            // `RoutedFmt`, `open_snapshot` both from one expert's runs, and `check_slot_fit`
            // holds every region inside the stride. The bytes land when `out.tickets[i]`
            // resolves.
            out.slots.push(unsafe { slot_at(t.base, &self.geom.off) });
            if is_hit[i] {
                continue;
            }
            let group = misses.len();
            misses.push(Miss {
                sel: i,
                first_read: reads.len(),
            });
            let regions = self.geom.regions(sel.layer, e)?;
            reads.extend(regions.iter().map(|r| t.read(r, group, sel.fold)));
            // `--scales-in-ram`: the expert's scale head rides its first read, decoded from RAM
            // while the weight run streams.
            reads[misses[group].first_read].ram = self.geom.ram_decode(sel.layer, e, t.host)?;
        }
        // Queue this batch's misses to be marked loaded at the next layer.
        for m in &misses {
            self.pending_loaded
                .push(expert_key(sel.layer, sel.experts[m.sel]));
        }
        if let Some(scratch) = self.scratch.as_ref()
            && misses.len() < sel.experts.len()
        {
            scratch.flush_hits()?;
        }
        let miss_tickets = self.fetch.submit(reads)?;
        for m in &misses {
            out.tickets[m.sel] = miss_tickets[m.first_read];
        }
        Ok(())
    }

    /// Selection entry `i`'s slot targets. `hit` is a hit's ticket, `None` for a miss: a hit on
    /// a compressed-in-RAM pool enqueues its decode into scratch here, and its ticket becomes
    /// that decode's.
    fn resolve_one(
        &mut self,
        sel: &Selection<'_>,
        i: usize,
        hit: Option<&mut Ticket>,
    ) -> Result<SlotTargets> {
        let (layer, e) = (sel.layer, sel.experts[i]);
        let (hot, idx) = self
            .slot(expert_key(layer, e))
            .context("expert not resident after alloc (batch exceeds pool — raise --max-mem)")?;
        let (dev_ptr, host) = (self.ptr(hot, idx), self.host_ptr(hot, idx));
        let Some(scratch) = self.scratch.as_mut() else {
            return Ok(SlotTargets {
                base: dev_ptr as *const u8,
                host,
                decode_dst: std::ptr::null_mut(),
            });
        };
        let sc_ptr = scratch.slot_ptr(i);
        if let Some(ticket) = hit {
            // A compressed pool's block is one layer-file region (snapshots are never
            // compressed), so its first region's raw length is the expert's.
            let raw_len = self.geom.regions(layer, e)?[0].span.raw_len;
            *ticket = scratch.decode_hit(dev_ptr, i, raw_len)?;
        }
        Ok(SlotTargets {
            base: sc_ptr as *const u8,
            host,
            decode_dst: sc_ptr,
        })
    }
}
