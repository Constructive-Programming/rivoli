//! Prompt-prefix reuse across requests: a served conversation re-sends the same system
//! prompt, tool schemas and history every turn, and re-prefilling them is the whole wait.
//! Measured 2026-12-09: an agent harness's `Hi` was a 7831-token prompt and sat ~5.5 min in
//! prefill (~24 tok/s) before its first token.
//!
//! **Why the state that must be saved is small.** Every compressed cache (the shared KV
//! regions and the indexer keys) is addressed by position — block `b` is written at
//! `pos / ratio` and a query only reads blocks that closed at or before its own position — so
//! truncating the sequence truncates them for free. What is NOT addressed by position is the
//! rolling state: each layer's `window`-row ring (a later row at `q` overwrites position
//! `q - window`), each compressor's pooling carry, and the DSpark drafter's three rings.
//! [`PromptSnap`] is exactly those, a few MB of host copies.
//!
//! **Where the snapshot is taken: at the prompt's end, with the token it decodes to.** A fresh
//! request therefore runs exactly as it did before reuse existed (one whole-prompt prefill),
//! and an exact retry or regenerate (the same prompt again) restores the snapshot and reuses
//! its saved greedy token instead of re-running any row. An earlier draft snapshotted at
//! `n - 1` so a retry would re-run the last row, but splitting the prompt that way moved the
//! fresh path's ids off plain greedy at position 2 on `tests/dspark-lossless.sh`'s prose
//! prompt (2026-12-09): a row prefilled and the same row run as a decode step are not the
//! same bits, so the fresh path must not pay that to make retries cheaper.
//!
//! **The three starts ([`plan`])**: continue from the live state when the history is a
//! prefix of the new prompt (the previous reply round-tripped into the new history); restore
//! the snapshot when the common prefix reaches it (the reply did not round-trip — a tool call
//! re-rendered, reasoning dropped); otherwise prefill from scratch.
//!
//! **Across restarts ([`crate::prompt_store`]).** With a store attached, every new snapshot
//! is also packed with the position-addressed rows it depends on ([`super::persist`]) and
//! handed to the store, and a request that cannot continue asks the store for a longer
//! stored prefix than the in-memory snapshot offers. A stored state is imported onto a reset
//! engine as the snapshot, so it then takes the ordinary restore path: one restore code path,
//! whichever memory the state came from.

use super::compress::CompSnapshot;
use super::dspark::DsparkDrafter;
use super::engine::V41Engine;
use crate::prompt_store::PromptStore;
use crate::v4::decode::GreedyArm;
use anyhow::{Result, ensure};

/// The engine's resume state.
#[derive(Default)]
pub struct Resume {
    /// True only inside a verify block: the compressors keep per-row carry snapshots for
    /// [`V41Engine::rollback_after_row`]. Any other multi-row step (a resumed prompt's suffix)
    /// would pay a D2H per row per compressor for a rollback that never comes.
    pub(super) snap_rows: bool,
    /// The rolling state at the end of the last prompt, for the next request to resume from.
    pub(super) prompt: Option<PromptSnap>,
    /// Where snapshots outlive the process, when the run was given one.
    pub(super) store: Option<Box<dyn PromptStore>>,
}

/// The rolling state after the first `pos` tokens of the last prompt, and the greedy token
/// its last row decoded to.
pub struct PromptSnap {
    pub(super) pos: usize,
    pub(super) next: u32,
    /// Each layer's ring prefix of `cache`, `window · head_dim` f32.
    pub(super) rings: Vec<Vec<u8>>,
    /// Each layer's compressor carry (`None` on a layer without a compressor).
    pub(super) comps: Vec<Option<CompSnapshot>>,
    pub(super) drafter: Vec<Vec<u8>>,
}

/// Where a request's prefill starts, and from what state.
#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    /// Reset everything and prefill from position 0.
    Fresh,
    /// The live state already holds this many leading prompt tokens.
    Continue(usize),
    /// Put the snapshot (taken at this position) back first.
    Restore(usize),
}

/// Decide where `prompt` can start, given the ids the live state holds (`history`) and the
/// snapshot's position. Continuing needs at least one prompt row left to run (the first
/// generated token is the last row's argmax); a restore may consume the whole prompt, because
/// the snapshot carries that token.
pub fn plan(history: &[u32], prompt: &[u32], snap: Option<usize>) -> Start {
    let common = history
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    // Continuing needs the whole live history inside the prompt, and a row past it.
    let extends = common == history.len() && common < prompt.len();
    if common > 0 && extends {
        return Start::Continue(common);
    }
    match snap {
        Some(s) if s > 0 && s <= common => Start::Restore(s),
        _ => Start::Fresh,
    }
}

impl V41Engine<'_> {
    /// Keep snapshots in `store` as well as in memory.
    pub(crate) fn set_prompt_store(&mut self, store: Box<dyn PromptStore>) {
        self.resume.store = Some(store);
    }

    /// Ask the store for a stored prefix of `prompt` longer than `floor` tokens and import
    /// it. `None` leaves the engine untouched (no store, or nothing longer stored); otherwise
    /// the start to take: `Restore` on success, `Fresh` when a state was found but could not
    /// be imported, because the reset before the import has already dropped the live state.
    fn restore_stored(
        &mut self,
        drafter: &mut DsparkDrafter,
        prompt: &[u32],
        floor: usize,
    ) -> Result<Option<Start>> {
        let Some(store) = self.resume.store.as_mut() else {
            return Ok(None);
        };
        let Some((n, blob)) = store.fetch(prompt, floor) else {
            return Ok(None);
        };
        self.reset()?;
        drafter.reset()?;
        self.resume.prompt = None;
        match self.import_prompt_state(&blob, (&prompt[..n], drafter.ring_count())) {
            Ok(()) => {
                tracing::info!("prompt store: restored {n} of {} tokens", prompt.len());
                Ok(Some(Start::Restore(n)))
            }
            Err(e) => {
                tracing::warn!("prompt store: refused a {n}-token state: {e:#}");
                self.reset()?;
                self.history.clear();
                self.resume.prompt = None;
                Ok(Some(Start::Fresh))
            }
        }
    }

    /// Hand the snapshot just taken after `ids` to the store, when there is one.
    fn store_prompt_snap(&mut self, ids: &[u32]) -> Result<()> {
        if self.resume.store.is_none() {
            return Ok(());
        }
        let blob = self.export_prompt_state()?;
        if let Some(store) = self.resume.store.as_mut() {
            store.put(ids, blob);
        }
        Ok(())
    }

    /// Capture the rolling state at `pos` (the live state must hold exactly `pos` tokens) and
    /// the greedy token its last row decoded to.
    fn save_prompt_snap(
        &mut self,
        (pos, next): (usize, u32),
        drafter: &DsparkDrafter,
    ) -> Result<()> {
        ensure!(
            self.history.len() == pos,
            "snapshot at {pos} of a {}-token state",
            self.history.len()
        );
        let ring_bytes = self.geom.window * self.geom.head_dim * size_of::<f32>();
        let mut rings = Vec::with_capacity(self.layers.len());
        let mut comps = Vec::with_capacity(self.layers.len());
        for st in &self.layers {
            let mut ring = Vec::with_capacity(ring_bytes);
            st.cache.copy_out_prefix(&mut ring, ring_bytes)?;
            rings.push(ring);
            comps.push(st.comp.as_ref().map(|c| c.snapshot()).transpose()?);
        }
        let drafter = drafter.save_rings()?;
        self.resume.prompt = Some(PromptSnap {
            pos,
            next,
            rings,
            comps,
            drafter,
        });
        Ok(())
    }

    /// Put the snapshot back and truncate the history to it; returns its saved token.
    fn restore_prompt_snap(&mut self, drafter: &mut DsparkDrafter) -> Result<u32> {
        let snap = self
            .resume
            .prompt
            .take()
            .ok_or_else(|| anyhow::anyhow!("no prompt snapshot to restore"))?;
        for ((st, ring), comp) in self.layers.iter_mut().zip(&snap.rings).zip(&snap.comps) {
            st.cache.copy_in_at(0, ring)?;
            if let (Some(c), Some(s)) = (st.comp.as_mut(), comp) {
                c.restore(s)?;
            }
        }
        drafter.load_rings(&snap.drafter)?;
        self.history.truncate(snap.pos);
        let next = snap.next;
        self.resume.prompt = Some(snap);
        Ok(next)
    }

    /// Run `ids` at `pos` and commit their captured hiddens to the drafter's rings.
    fn forward_committed(
        &mut self,
        drafter: &mut DsparkDrafter,
        ids: &[u32],
        pos: usize,
    ) -> Result<()> {
        self.forward(ids, pos)?;
        drafter.commit_window(&self.dspark_hidden, pos, ids.len())
    }
}

/// Bring the target and the drafter to the state after all of `prompt`, reusing whatever
/// [`plan`] allows. Returns the start used and the first generated token (the last prompt
/// row's greedy argmax).
///
/// The caller drops the reusable state on an error: a forward that failed part-way leaves
/// rings and carries that match no history.
pub fn prefill(
    eng: &mut V41Engine<'_>,
    drafter: &mut DsparkDrafter,
    prompt: &[u32],
) -> Result<(Start, u32)> {
    ensure!(!prompt.is_empty(), "empty prompt");
    let mut start = plan(
        &eng.history,
        prompt,
        eng.resume.prompt.as_ref().map(|s| s.pos),
    );
    let floor = match start {
        Start::Continue(_) => None,
        Start::Restore(s) => Some(s),
        Start::Fresh => Some(0),
    };
    if let Some(floor) = floor
        && let Some(stored) = eng.restore_stored(drafter, prompt, floor)?
    {
        start = stored;
    }
    let (from, saved) = match start {
        Start::Fresh => {
            eng.reset()?;
            drafter.reset()?;
            eng.resume.prompt = None;
            (0, None)
        }
        Start::Continue(p) => (p, None),
        Start::Restore(p) => (p, Some(eng.restore_prompt_snap(drafter)?)),
    };
    let n = prompt.len();
    let next = match saved {
        Some(next) if from == n => next,
        _ => {
            eng.forward_committed(drafter, &prompt[from..], from)?;
            let next = eng.argmax()?;
            eng.save_prompt_snap((n, next), drafter)?;
            eng.store_prompt_snap(prompt)?;
            next
        }
    };
    Ok((start, next))
}

#[cfg(test)]
mod tests {
    use super::{Start, plan};

    #[test]
    fn an_empty_state_prefills_fresh() {
        assert_eq!(plan(&[], &[1, 2, 3], None), Start::Fresh);
    }

    #[test]
    fn a_history_that_prefixes_the_prompt_continues() {
        // Turn 2 = turn 1's prompt + the reply the state already decoded + a new message.
        assert_eq!(
            plan(&[1, 2, 3], &[1, 2, 3, 4, 5], Some(2)),
            Start::Continue(3)
        );
    }

    #[test]
    fn a_reply_that_did_not_round_trip_restores_the_snapshot() {
        // The state decoded 9 after the prompt [1, 2, 3]; the new history re-rendered it as 8.
        assert_eq!(
            plan(&[1, 2, 3, 9], &[1, 2, 3, 8, 5], Some(3)),
            Start::Restore(3)
        );
    }

    #[test]
    fn an_exact_retry_restores_the_whole_prompt() {
        // History holds the prompt plus a reply; the same prompt again restores the snapshot
        // at its end and reuses the saved token.
        assert_eq!(plan(&[1, 2, 3, 7], &[1, 2, 3], Some(3)), Start::Restore(3));
    }

    #[test]
    fn a_state_holding_exactly_the_prompt_cannot_continue_without_a_row_to_run() {
        // A reply that stopped on its first token leaves history == prompt.
        assert_eq!(plan(&[1, 2, 3], &[1, 2, 3], Some(3)), Start::Restore(3));
        assert_eq!(plan(&[1, 2, 3], &[1, 2, 3], None), Start::Fresh);
    }

    #[test]
    fn a_prefix_shorter_than_the_snapshot_starts_fresh() {
        assert_eq!(plan(&[1, 2, 3, 9], &[1, 2, 6], Some(3)), Start::Fresh);
        assert_eq!(plan(&[1, 2, 3], &[4, 2, 3], Some(3)), Start::Fresh);
    }

    #[test]
    fn a_snapshot_at_zero_is_never_restored() {
        assert_eq!(plan(&[1, 9], &[1, 8], Some(0)), Start::Fresh);
    }
}
