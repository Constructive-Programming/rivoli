//! The step a drafting arm runs in place of the one-token step.

use super::{Speculator, Unread};
use crate::greedy::{Advanced, GreedyArm, Offer};
use anyhow::Result;

/// An arm that drafts with a layer of its own checkpoint and verifies in one pass.
pub(crate) trait Drafts: GreedyArm {
    /// The most drafts one step makes.
    const DRAFTS: usize;

    fn speculator(&mut self) -> Result<&mut Speculator>;

    /// Drop what the draft layer read from position `at` on: drafts of the last step.
    fn forget_drafts(&mut self, at: usize) -> Result<()>;

    /// Have the draft layer read `unread` and draft `depth` tokens after it.
    fn draft(&mut self, unread: Unread, depth: usize) -> Result<Vec<u32>>;

    /// Run `toks` at `pos..` through the model and pick after EVERY row: a non-finite row ends the
    /// request even behind a wrong draft. Each row's bits are those of a one-token pass.
    fn verify(&mut self, toks: &[u32], pos: usize) -> Result<Vec<u32>>;

    /// Take all but the first `kept` of the `rows` rows just verified at `pos..` out of every
    /// history.
    fn keep(&mut self, kept: usize, pos: usize, rows: usize) -> Result<()>;
}

/// Draft `depth` tokens one after another. `one(next, at)` runs the draft layer over the tokens
/// `next`, which follow the rows from `at` on, and picks the token after them.
pub(crate) fn chain(
    depth: usize,
    (mut next, mut at): Unread,
    mut one: impl FnMut(&[u32], usize) -> Result<u32>,
) -> Result<Vec<u32>> {
    let mut drafts = Vec::with_capacity(depth);
    for _ in 0..depth {
        let tok = one(&next, at)?;
        at += next.len();
        drafts.push(tok);
        next = vec![tok];
    }
    Ok(drafts)
}

/// One speculative step from `cur` at `pos`: draft, verify in one pass, keep the longest prefix of
/// drafts the model itself picks, and return its pick after them.
pub(crate) fn step<E: Drafts>(e: &mut E, cur: u32, pos: usize, out: Offer<'_, '_>) -> Advanced {
    let room = (e.max_ctx() - pos - 1).min(out.emit.remaining().saturating_sub(1));
    let unread = e.speculator()?.unread(cur, pos);
    e.forget_drafts(unread.1)?;
    let drafts = e.draft(unread, E::DRAFTS.min(room))?;
    let mut toks = vec![cur];
    toks.extend_from_slice(&drafts);
    let picks = e.verify(&toks, pos)?;
    let kept = e.speculator()?.judge(&drafts, &picks);
    e.keep(kept + 1, pos, toks.len())?;
    for &tok in &drafts[..kept] {
        if !out.emit.offer(tok, out.sink) {
            return Ok(None);
        }
    }
    Ok(Some((pos + kept + 1, picks[kept])))
}
