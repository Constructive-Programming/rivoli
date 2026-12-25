//! The pooled-block index of sparse attention: every `group` consecutive tokens share one key, a
//! query attends the `budget` best-scoring complete blocks it can see, and the unfinished block
//! behind it is always attended and never scored.
//!
//! What a key is made of (pooling, norm, rotary) belongs to the model and enters as the closure
//! [`device::BlockIndex::append_rows`] runs on each closed block, or
//! [`device::BlockIndex::append_tile`] on each run of them. The rule and the byte counts are plain
//! arithmetic, so they are ungated; [`device`] holds the buffers and the launches.

use anyhow::{Result, ensure};

rocm_mods!(device);

/// Which tokens a query may attend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRule {
    /// Tokens per block.
    pub group: usize,
    /// Blocks selected per query.
    pub budget: usize,
    pub max_ctx: usize,
}

impl BlockRule {
    /// Complete blocks among the first `visible` tokens.
    pub const fn complete(self, visible: usize) -> usize {
        visible / self.group
    }

    /// Whether the budget covers every complete block of the first `visible` tokens.
    pub const fn is_dense(self, visible: usize) -> bool {
        self.complete(visible) <= self.budget
    }

    /// The most tokens one query attends, which is also the longest prefix that is always dense.
    pub const fn max_tokens(self) -> usize {
        self.budget * self.group + self.group - 1
    }

    /// Validate `pos` and return `(visible, complete blocks)`: a query sees itself.
    pub(crate) fn extent(self, pos: usize) -> Result<(usize, usize)> {
        ensure!(
            pos < self.max_ctx,
            "block select: pos {pos} >= max_ctx {}",
            self.max_ctx
        );
        Ok((pos + 1, self.complete(pos + 1)))
    }

    /// Expand ascending block ids into the tokens the query at `pos` attends: every token of
    /// every selected block, then the unscored tail. A duplicate, descending or incomplete id is
    /// refused rather than silently reordered.
    pub fn expand(
        self,
        pos: usize,
        blocks: impl IntoIterator<Item = u32>,
    ) -> Result<TokenSelection> {
        let (visible, n_complete) = self.extent(pos)?;
        let mut tokens = Vec::with_capacity(self.max_tokens());
        let mut prev: Option<usize> = None;
        for b in blocks {
            let b = b as usize;
            ensure!(
                b < n_complete,
                "block select: block {b} is not complete at pos {pos} ({n_complete} complete)"
            );
            ensure!(
                prev.is_none_or(|p| p < b),
                "block select: block ids must be strictly ascending at pos {pos}, got {prev:?} \
                 then {b}"
            );
            prev = Some(b);
            let base = b * self.group;
            tokens.extend(base..base + self.group);
        }
        tokens.extend(n_complete * self.group..visible);
        Ok(TokenSelection {
            tokens,
            is_dense: self.is_dense(visible),
        })
    }
}

/// Selected token indices for one query row, strictly ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSelection {
    /// Absolute token positions attended by this query, strictly ascending.
    pub tokens: Vec<usize>,
    /// True if every causally visible token `0..visible` was selected (dense regime).
    pub is_dense: bool,
}

/// Blocks of raw rows the index keeps: a block that closes on a row
/// [`device::BlockIndex::truncate`] then drops is pooled again from here.
pub(crate) const RAW_BLOCKS: usize = 2;

/// How a tile of rows meets the block boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "rocm"), allow(dead_code))] // its one caller is the device index
pub(crate) struct TileSplit {
    /// Leading rows that continue the block the earlier rows left open.
    pub head: usize,
    /// Blocks that lie whole in the rows after them.
    pub blocks: usize,
    /// The first of the rows past `head` that the raw ring must hold: they belong to the last
    /// complete block or to the open one, which a truncation of up to one block can reopen.
    pub keep: usize,
}

#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) const fn split_tile(group: usize, len: usize, rows: usize) -> TileSplit {
    let open = (group - len % group) % group;
    let head = if open < rows { open } else { rows };
    let last = ((len + rows) / group).saturating_sub(1) * group;
    let keep = last.saturating_sub(len);
    TileSplit {
        head,
        blocks: (rows - head) / group,
        keep: if keep > head { keep } else { head },
    }
}

/// The extents of one layer's index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockIndexShape {
    pub rule: BlockRule,
    pub heads: usize,
    /// Width of one head's query and of a block's one key.
    pub head_dim: usize,
    /// Width of the raw row a token leaves for the pooling.
    pub raw_width: usize,
    /// The most query rows one launch scores.
    pub tile_rows: usize,
}

impl BlockIndexShape {
    /// Block keys a layer holds: at least one, so no buffer is empty.
    pub(crate) const fn key_slots(self) -> usize {
        match self.rule.complete(self.rule.max_ctx) {
            0 => 1,
            n => n,
        }
    }

    pub(crate) const fn raw_floats(self) -> usize {
        RAW_BLOCKS * self.rule.group * self.raw_width
    }

    /// Device bytes of one [`device::BlockIndex`]: the raw ring and the keys, f32.
    pub const fn bytes(self) -> usize {
        (self.raw_floats() + self.key_slots() * self.head_dim) * size_of::<f32>()
    }

    /// Bytes of a tile's score matrix, f32. It holds nothing between calls, so layers may share
    /// one.
    pub const fn score_bytes(self) -> usize {
        self.tile_rows * self.key_slots() * size_of::<f32>()
    }

    /// Bytes of a tile's head weights, f32 `[tile_rows][heads]`.
    pub const fn weight_bytes(self) -> usize {
        self.tile_rows * self.heads * size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tile split of a short run, against a replay that keeps each row's position: each
    /// block pools its own rows, and the ring still holds what a truncation can reopen.
    #[test]
    fn a_tile_pools_every_block_once_and_keeps_what_may_reopen() {
        const GROUP: usize = 4;
        for (len, rows) in (0..9).flat_map(|len| (1..14).map(move |rows| (len, rows))) {
            let s = split_tile(GROUP, len, rows);
            let mut ring = [usize::MAX; RAW_BLOCKS * GROUP];
            (0..len).for_each(|p| ring[p % ring.len()] = p);
            let mut keep = |r: std::ops::Range<usize>| {
                r.for_each(|r| ring[(len + r) % (RAW_BLOCKS * GROUP)] = len + r);
                ring
            };
            let held = |ring: &[usize], from: usize, to: usize| {
                (from..to).all(|p| ring[p % ring.len()] == p)
            };
            let after_head = keep(0..s.head);
            let first = (len + s.head).div_ceil(GROUP);
            if s.head > 0 && (len + s.head).is_multiple_of(GROUP) {
                assert!(held(&after_head, len / GROUP * GROUP, len + s.head));
            }
            if s.blocks > 0 {
                assert_eq!(first * GROUP, len + s.head, "whole blocks start on one");
            }
            let end = len + rows;
            let pooled = if s.blocks > 0 {
                first + s.blocks
            } else {
                (len + s.head) / GROUP
            };
            assert_eq!(pooled, end / GROUP, "{len}+{rows}");
            let ring = keep(s.keep..rows);
            for cut in end.saturating_sub(GROUP)..=end {
                assert!(
                    held(&ring, cut / GROUP * GROUP, cut),
                    "{len}+{rows} cut to {cut}"
                );
            }
        }
    }
}
