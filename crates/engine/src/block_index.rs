//! The pooled-block index of sparse attention: every `group` consecutive tokens share one key, a
//! query attends the `budget` best-scoring complete blocks it can see, and the unfinished block
//! behind it is always attended and never scored.
//!
//! What a key is made of (pooling, norm, rotary) belongs to the model and enters as the closure
//! [`device::BlockIndex::append_rows`] runs on each closed block. The rule and the byte count
//! are plain arithmetic, so they are ungated; [`device`] holds the buffers and the launches.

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

/// The extents of one layer's index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockIndexShape {
    pub rule: BlockRule,
    pub heads: usize,
    /// Width of one head's query and of a block's one key.
    pub head_dim: usize,
    /// Width of the raw row a token leaves for the pooling.
    pub raw_width: usize,
    /// The weight of every head in a block's score; positive.
    pub score_scale: f32,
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

    /// Device bytes of one [`device::BlockIndex`]: the raw ring, the keys, the head weights and
    /// the score matrix, all f32.
    pub const fn bytes(self) -> usize {
        let (keys, tile) = (self.key_slots(), self.tile_rows);
        (self.raw_floats() + keys * self.head_dim + tile * self.heads + tile * keys)
            * size_of::<f32>()
    }
}
