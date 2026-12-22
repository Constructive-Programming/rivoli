//! `--divergence-folds ex`: every routed expert's slot hashed ALONE at each use, so a change in
//! a RESIDENT expert's bytes names the expert, its slot and the pass — which `se` (one fold over
//! the union) cannot.
//!
//! An expert's bytes are a constant of the model, so its hash must be the same at every use in
//! a run, whichever slot holds it and however often it is evicted and read again. The fold is
//! over the whole slot stride, gaps between regions and tail included, which a miss never
//! writes: constancy also needs those to agree across slots. `se` (the same whole-slot fold)
//! matched across arms on 8513 decode rows, 1480 of them with different slots (window 12,
//! 2026-12-21), so they do in practice, and the CPU check reports nonzero gaps on their own.
//!
//! The first use sets the reference; a later use whose hash differs is a CHANGE, checked at the
//! end of its layer (the slot still holds the key) once per key:
//!
//! | refold | cpu | regions vs disk | gaps vs zero | reading |
//! |---|---|---|---|---|
//! | = use | = use | differ | | the weights in memory changed after the reference use |
//! | = use | = use | equal | differ | bytes outside the weights changed, or the slot's gaps never started zero |
//! | = use | = use | equal | equal | the REFERENCE was wrong: compare first-use hashes across runs (`excheck`) |
//! | = first | = first | equal | | memory is right now: that use's GPU read saw other bytes |
//! | ≠ cpu | | | | the GPU and the CPU see different bytes in one slot |
//!
//! Taken where `se` is (after the layer's lanes retired), on one-launch layers only, at the same
//! device cost as `se`, plus a host round trip per MoE layer (the drain) that no other fold
//! adds: a divergence that stops under `ex` is not evidence of its absence. Written beside the
//! log as `<path>.ex`.

use super::Probe;
use super::moe::MoeRecord;
use super::slab::FoldSlab;
use crate::routed::RoutedPool;
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// How many CHANGE events get the refold and the CPU check. Each costs a device sync, a read of
/// one slot through its host mapping and a read of the expert from disk (~2 x 18.8 MB at V4.1's
/// stride). An unmeasured budget: enough to see whether the events share one mechanism.
const CHECKS: usize = 8;

/// One expert use awaiting its drained hash.
#[derive(Clone, Copy)]
struct Use {
    layer: usize,
    expert: usize,
    slot: (bool, usize),
    /// Its ticket was not resident: on a raw pool, this use is the expert's landing.
    landed: bool,
}

pub(super) struct ExLog {
    /// One accumulator per union member of the layer in flight; word 0 again for a CHANGE's
    /// refold, once the layer's words are drained.
    slab: FoldSlab,
    /// The layer in flight's uses, in fold order.
    uses: Vec<Use>,
    /// Each `(layer, expert)`'s hash at its first use in the run.
    first: HashMap<(usize, usize), u64>,
    /// Keys already checked: a key whose reference was wrong changes at every use.
    checked: HashSet<(usize, usize)>,
    recs: String,
}

impl ExLog {
    /// For unions of at most `width` experts.
    pub(super) fn new(width: usize) -> Result<Self> {
        Ok(Self {
            slab: FoldSlab::new(width)?,
            uses: Vec::with_capacity(width),
            first: HashMap::new(),
            checked: HashSet::new(),
            recs: String::new(),
        })
    }

    pub(super) fn write(&self, path: &str) -> Result<()> {
        let head = "# rivoli-divergence-ex pos layer expert hot idx hash use\n\
                    # use: land (its ticket was a miss) or hit. CHANGE lines: a use whose hash \
                    differs from the expert's first; crates/engine/src/probe/experts.rs reads them\n";
        std::fs::write(path, format!("{head}{}", self.recs))
            .with_context(|| format!("write {path}"))
    }

    /// A CHANGE's evidence: the device refold and the CPU check, once per key and for the first
    /// [`CHECKS`] keys. The device is idle (the drain synced). A failed check is reported in the
    /// line, never raised: an error here would end the run before the log is written, at the one
    /// event the log exists for.
    fn check(&mut self, pool: &RoutedPool, u: Use) -> String {
        if self.checked.len() == CHECKS || !self.checked.insert((u.layer, u.expert)) {
            return String::new();
        }
        let mut refold = || -> Result<String> {
            // SAFETY: one live u64; the device is idle, so the slot's writers retired, and the
            // key still holds the slot (nothing was submitted since its use).
            unsafe { pool.fold_expert(u.slot, self.slab.word(0)?, 0)? };
            let word = self
                .slab
                .drain()?
                .first()
                .copied()
                .context("empty refold")?;
            Ok(format!(
                " refold={word:016x} {}",
                pool.cpu_check(u.layer, u.expert, u.slot)?
            ))
        };
        refold().unwrap_or_else(|e| format!(" check failed: {e:#}"))
    }
}

impl Probe {
    /// Fold each of `r.union`'s slots alone, when `ex` is armed.
    ///
    /// # Safety
    /// Every writer of the union's slots has retired.
    pub(super) unsafe fn fold_experts(
        &mut self,
        layer: usize,
        pool: &RoutedPool,
        r: &MoeRecord<'_>,
    ) -> Result<()> {
        let Some(ex) = self.ex.as_mut() else {
            return Ok(());
        };
        ensure!(
            ex.uses.is_empty() && r.union.len() == r.tickets.len(),
            "ex probe at layer {layer}: {} undrained uses, {} experts, {} tickets",
            ex.uses.len(),
            r.union.len(),
            r.tickets.len(),
        );
        for (j, (&expert, t)) in r.union.iter().zip(r.tickets).enumerate() {
            let slot = pool.resident_slot(layer, expert).with_context(|| {
                format!("ex probe: (layer {layer}, expert {expert}) has no slot")
            })?;
            // SAFETY: `word` bounds `j` to the slab; the slot's writers retired (contract).
            unsafe { pool.fold_expert(slot, ex.slab.word(j)?, 0)? };
            ex.uses.push(Use {
                layer,
                expert,
                slot,
                landed: !t.is_resident(),
            });
        }
        Ok(())
    }

    /// Drain `ex`'s folds for the layer just ended at `pos` and check every CHANGE. Call at the
    /// end of the layer, with the device idle and nothing submitted since the folds.
    pub fn drain_experts(&mut self, pos: usize, pool: &RoutedPool) -> Result<()> {
        let Some(ex) = self.ex.as_mut() else {
            return Ok(());
        };
        if ex.uses.is_empty() {
            return Ok(());
        }
        let words = ex.slab.drain()?;
        for (u, &word) in std::mem::take(&mut ex.uses).into_iter().zip(&words) {
            let kind = if u.landed { "land" } else { "hit" };
            let (hot, idx) = u.slot;
            writeln!(
                ex.recs,
                "{pos} {} {} {} {idx} {word:016x} {kind}",
                u.layer, u.expert, hot as u8
            )?;
            let first = *ex.first.entry((u.layer, u.expert)).or_insert(word);
            if first != word {
                let checked = ex.check(pool, u);
                writeln!(
                    ex.recs,
                    "# CHANGE pos={pos} layer={} expert={} slot={:?} first={first:016x} \
                     use={word:016x}{checked}",
                    u.layer, u.expert, u.slot
                )?;
            }
        }
        Ok(())
    }
}
