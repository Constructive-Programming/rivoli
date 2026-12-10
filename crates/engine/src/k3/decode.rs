//! The K3 decode loop: token-sequential prefill, device argmax, greedy generation.
//!
//! **The prefill and the decode are the SAME path here** — one token per `forward`, because
//! the KDA recurrence makes every token depend on the previous one and this tree has no
//! chunked KDA kernel (`crate::k3`'s declared deviation). That identity is load-bearing
//! twice: `--trace`'s token-major recovery is exact on this arm, and the anchor gate's
//! state-carry test can compare a carried decode against a replayed prefix knowing the two
//! run identical launch sequences.

use super::engine::K3Engine;
use crate::seam::{Fetched, prefill_tokens};
use anyhow::Result;

impl K3Engine<'_> {
    /// Greedy argmax over the logit buffer, or the offloaded head's when `head_tail` launched
    /// the norm and projection on the secondary device — [`crate::greedy::HeadOut::argmax`]
    /// owns both paths, the join and the refusal of a non-finite winner.
    fn argmax(&mut self) -> Result<u32> {
        let offloaded = self.pin.secondary_head.as_mut();
        self.head.argmax(&mut self.prof, offloaded)
    }
}

// Teacher-forced scoring keeps this arm's flush-BEFORE-forward `step`; the scored row is
// [`K3Engine::logits`], guard included. Unexercised on a device until a K3 checkpoint lands.
crate::greedy::greedy_arm!(K3Engine<'_> {
    /// Token-sequential: the recurrence's order, and the same launch sequence `step` makes.
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset()?;
        prefill_tokens("k3", prompt, progress, |t, p| self.forward(t, p))?;
        self.argmax()
    }
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        format!(
            " (token-sequential — the recurrence's order) | {} expert reads",
            f0.misses - self.misses0
        )
    }
    /// Flush the PREVIOUS step's trace records before this forward buffers more — the first
    /// step flushes the prefill's, which token-sequential prefill makes well-formed (the
    /// legality row's `--trace` cell rests on that ordering).
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.pin.routed.flush_trace()?;
        self.forward(cur, pos)?;
        self.argmax()
    }
});
