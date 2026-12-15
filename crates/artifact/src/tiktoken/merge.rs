//! Byte-pair merging of one pre-tokenized piece: the **leftmost lowest-rank** adjacent pair merges
//! until none is in the vocabulary — tiktoken's `_byte_pair_merge` rule, tie-break included.
//!
//! **A heap over a linked list, because an uncapped vocabulary makes pieces unbounded.** The
//! single-digit family has NO encode caps (`tokenization_qwen4.py:170-174`), and its D3a rows
//! include one-piece runs of 400,001 and 420,001 characters, where finding each merge by a linear
//! scan is ~10¹¹ comparisons.
//!
//! **The equivalence to the scan.** The heap holds `(rank, start)` for every live pair, plus stale
//! entries. A popped entry is acted on only if its rank is still `pair[start]`, i.e. it describes
//! the current pair at a live part. Every live pair has an entry (each change pushes one), so a
//! popped live entry is ≤ every live pair in `(rank, start)` order: the lowest rank, and among
//! equals the smallest start — exactly the scan's strict-`<` left-to-right choice. Merging at
//! `start` changes only the pair at `start` and the one before it, which are the two re-ranked;
//! the absorbed part's pair is cleared so its stale entries can never match.
//!
//! **What holds it.** In CI: the D3a ids (`tests/qwen4_moe_tokenizer.rs`) and the exhaustive
//! comparison against a reference scan in `tiktoken/tests.rs`. Inkling 2's first-party cases reach
//! this merge on only two short pieces; K3's goldens hold it only when that gate is armed.

use anyhow::{Context, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// One piece's merge state. Parts are named by their start offset and linked through `next` and
/// `prev`; a merge at `s` absorbs the part after `s` into it.
pub(super) struct Merge<'a> {
    piece: &'a [u8],
    ranks: &'a HashMap<Vec<u8>, u32>,
    /// `next[s]`: where the part starting at `s` ends (`piece.len()` for the last).
    next: Vec<usize>,
    /// `prev[s]`: start of the part before `s`. Unread for `s == 0`, which is always the first
    /// part, since a merge removes the RIGHT part of its pair.
    prev: Vec<usize>,
    /// `pair[s]`: rank of the part at `s` merged with its successor; `None` when that is not a
    /// token, when there is no successor, or when `s` was merged away.
    pair: Vec<Option<u32>>,
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

impl<'a> Merge<'a> {
    /// Every byte its own part, every adjacent pair ranked.
    pub(super) fn new(piece: &'a [u8], ranks: &'a HashMap<Vec<u8>, u32>) -> Self {
        let n = piece.len();
        let mut merge = Self {
            piece,
            ranks,
            next: (1..=n).collect(),
            prev: (0..n).map(|s| s.saturating_sub(1)).collect(),
            pair: vec![None; n],
            heap: BinaryHeap::with_capacity(n),
        };
        for s in 0..n {
            merge.rerank(s);
        }
        merge
    }

    /// Merge to completion, then append each surviving part's rank.
    pub(super) fn run_into(mut self, out: &mut Vec<u32>) -> Result<()> {
        while let Some(Reverse((rank, s))) = self.heap.pop() {
            if self.pair[s] == Some(rank) {
                self.merge_at(s);
            }
        }
        let mut s = 0;
        while s < self.piece.len() {
            let part = &self.piece[s..self.next[s]];
            let &rank = self.ranks.get(part).with_context(|| {
                format!(
                    "no rank for {part:?} — every part is a merged pair or a lone byte, and all \
                     256 bytes are checked present at load, so this is unreachable"
                )
            })?;
            out.push(rank);
            s = self.next[s];
        }
        Ok(())
    }

    /// Absorb the part after `s` into it, and re-rank the two pairs that changed.
    fn merge_at(&mut self, s: usize) {
        let gone = self.next[s];
        self.next[s] = self.next[gone];
        if let Some(p) = self.prev.get_mut(self.next[s]) {
            *p = s;
        }
        // Invalidates every heap entry still naming the absorbed part.
        self.pair[gone] = None;
        self.rerank(s);
        if s > 0 {
            self.rerank(self.prev[s]);
        }
    }

    /// Recompute `pair[s]` and push it when it is a token.
    fn rerank(&mut self, s: usize) {
        // `next` has `piece.len()` entries, so the successor's end is absent exactly when the part
        // at `s` is the last one.
        let end = self.next.get(self.next[s]).copied();
        let rank = end.and_then(|e| self.ranks.get(&self.piece[s..e]).copied());
        self.pair[s] = rank;
        if let Some(rank) = rank {
            self.heap.push(Reverse((rank, s)));
        }
    }
}
