//! One layer's device index: the raw ring, the pooled keys, and block scoring and ranking.

use super::{BlockIndexShape, RAW_BLOCKS, split_tile};
use crate::device::DeviceBuf;
use anyhow::{Result, ensure};
use rivoli_backend::abi::ScoreDims;
use rivoli_backend::hip::{
    ScoreBufs, launch_index_score_blocks_f32, launch_index_topk_rows, memcpy_dtod_async,
};
use std::ffi::c_void;

/// One layer's pooled-block index on the device.
pub(crate) struct BlockIndex {
    shape: BlockIndexShape,
    /// The raw rows of the last [`RAW_BLOCKS`] blocks, a ring.
    raw: DeviceBuf,
    /// `[blocks][head_dim]`.
    pub(crate) keys: DeviceBuf,
    len: usize,
}

/// What a scoring launch reads and writes beside the queries and the keys.
#[derive(Clone, Copy)]
pub(crate) struct Scoring {
    /// `[rows][heads]`: what each query multiplies each head's score by.
    pub weights: *const f32,
    /// [`BlockIndexShape::score_bytes`] of room; the row stride is the launch's block count.
    pub scores: *mut f32,
}

/// Blocks that closed together, their raw rows evenly spaced and their keys back to back.
pub(crate) struct ClosedRun {
    /// `blocks · group` rows of `raw_width`, `stride` f32 apart.
    pub raw: *const f32,
    pub stride: usize,
    pub blocks: usize,
    /// `[blocks][head_dim]`.
    pub keys: *mut f32,
}

/// A block whose last token just arrived: where its raw rows are and where its key goes.
pub(crate) struct ClosedBlock {
    pub id: usize,
    /// `[group][raw_width]`.
    pub raw: *const f32,
    /// `[head_dim]`.
    pub key: *mut f32,
}

/// Raw rows already on the device, in position order.
pub(crate) struct RawRows {
    pub src: *const f32,
    /// f32 from one row to the next; the first `raw_width` of each are the raw row.
    pub stride: usize,
    pub rows: usize,
    pub stream: *mut c_void,
}

/// The operands of one device block selection.
pub struct BlockSelect {
    pub pos: usize,
    pub q: *const f32,
    pub blocks: *mut u32,
    pub stream: *mut c_void,
}

/// The operands of one tile's batched block selection: `rows` consecutive queries starting at
/// `first.pos`, each `heads · head_dim` contiguous f32 of `first.q`, with `rows · budget` u32 of
/// room at `first.blocks`.
///
/// The tile IS a row's operands plus a height, so there is no second pointer triple to keep in
/// step with the single-query one.
pub struct TileSelect {
    pub first: BlockSelect,
    pub rows: usize,
}

impl BlockIndex {
    pub(crate) fn new(shape: BlockIndexShape) -> Result<Self> {
        let floats = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        Ok(Self {
            shape,
            raw: floats(shape.raw_floats())?,
            keys: floats(shape.key_slots() * shape.head_dim)?,
            len: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn reset(&mut self) {
        self.len = 0;
    }

    /// Drop the rows from `len` on. The raw rows of the block `len` leaves open must still be in
    /// the ring, so at most one block's rows can go.
    pub(crate) fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.len && self.len - len <= self.shape.rule.group,
            "block index: cannot drop rows {len}..{}",
            self.len
        );
        self.len = len;
        Ok(())
    }

    /// Byte offset of position `pos`'s raw row in the ring.
    fn raw_at(&self, pos: usize) -> usize {
        pos % (RAW_BLOCKS * self.shape.rule.group) * self.shape.raw_width * size_of::<f32>()
    }

    /// Count the row just written, and name the block it closed.
    fn advance(&mut self) -> Option<ClosedBlock> {
        let group = self.shape.rule.group;
        self.len += 1;
        if !self.len.is_multiple_of(group) {
            return None;
        }
        let id = self.len / group - 1;
        Some(ClosedBlock {
            id,
            raw: self
                .raw
                .ptr()
                .wrapping_add(self.raw_at(id * group))
                .cast(),
            key: self.key_at(id),
        })
    }

    /// Where block `id`'s key goes.
    fn key_at(&mut self, id: usize) -> *mut f32 {
        let key = self.keys.ptr_mut().cast::<f32>();
        key.wrapping_add(id * self.shape.head_dim)
    }

    /// Room for `rows`'s rows, each at least a raw row wide.
    fn check_rows(&self, rows: &RawRows) -> Result<()> {
        let (stride, width) = (rows.stride, self.shape.raw_width);
        self.check_room(rows.rows)?;
        ensure!(
            stride >= width,
            "block index: row stride {stride} < raw width {width}"
        );
        Ok(())
    }

    /// Copy row `r` of `rows` to the ring slot of position `pos`.
    ///
    /// # Safety
    /// `r < rows.rows`, and `rows` keeps [`Self::append_rows`]'s contract.
    unsafe fn keep_row(&mut self, rows: &RawRows, r: usize, pos: usize) -> Result<()> {
        let slot = self.raw_at(pos);
        // SAFETY: source row `r` lies inside `rows * stride`, `slot` inside the ring.
        unsafe {
            memcpy_dtod_async(
                self.raw.ptr_mut().add(slot),
                rows.src.add(r * rows.stride).cast::<u8>(),
                self.shape.raw_width * size_of::<f32>(),
                rows.stream,
            )
        }
    }

    /// Room for `rows` more rows.
    fn check_room(&self, rows: usize) -> Result<()> {
        let max_ctx = self.shape.rule.max_ctx;
        ensure!(
            rows > 0 && self.len + rows <= max_ctx,
            "block index: {rows} rows do not fit after {} of {max_ctx}",
            self.len
        );
        Ok(())
    }

    /// Append one raw row from the host, joined; returns the block it closed, for the caller to
    /// pool.
    pub(crate) fn append_host_row(&mut self, raw: &[u8]) -> Result<Option<ClosedBlock>> {
        self.check_room(1)?;
        let want = self.shape.raw_width * size_of::<f32>();
        ensure!(
            raw.len() == want,
            "block index: raw row {} B != {want} B",
            raw.len()
        );
        self.raw.copy_in_at(self.raw_at(self.len), raw)?;
        Ok(self.advance())
    }

    /// Append device rows, running `pool` on each block as it closes: `pool` must launch the
    /// block's key from its raw rows on `rows.stream`, which orders it before the copy that
    /// reuses the ring slot. Returns the block ids that closed, `None` when none did.
    ///
    /// # Safety
    /// `src` holds `rows` live rows of `stride` f32, and `stream` is null or a live HIP stream.
    pub(crate) unsafe fn append_rows(
        &mut self,
        rows: RawRows,
        mut pool: impl FnMut(ClosedBlock) -> Result<()>,
    ) -> Result<Option<std::ops::Range<usize>>> {
        self.check_rows(&rows)?;
        let first = self.shape.rule.complete(self.len);
        for r in 0..rows.rows {
            // SAFETY: the caller's contract.
            unsafe { self.keep_row(&rows, r, self.len)? };
            if let Some(block) = self.advance() {
                pool(block)?;
            }
        }
        let end = self.shape.rule.complete(self.len);
        Ok((first < end).then_some(first..end))
    }

    /// [`Self::append_rows`] with at most two calls of `pool`: one for the block the earlier rows
    /// left open, pooled from the ring, and one for every block that lies whole in `rows`, pooled
    /// where it is. Only the rows a later append or [`Self::truncate`] can need are kept.
    ///
    /// # Safety
    /// [`Self::append_rows`]'s.
    pub(crate) unsafe fn append_tile(
        &mut self,
        rows: RawRows,
        mut pool: impl FnMut(ClosedRun) -> Result<()>,
    ) -> Result<()> {
        self.check_rows(&rows)?;
        let (group, len) = (self.shape.rule.group, self.len);
        let end = len + rows.rows;
        let split = split_tile(group, len, rows.rows);
        for r in 0..split.head {
            // SAFETY: the caller's contract.
            unsafe { self.keep_row(&rows, r, len + r)? };
        }
        if split.head > 0 && (len + split.head).is_multiple_of(group) {
            let id = len / group;
            let raw = self.raw_at(id * group);
            pool(ClosedRun {
                raw: self.raw.ptr().wrapping_add(raw).cast(),
                stride: self.shape.raw_width,
                blocks: 1,
                keys: self.key_at(id),
            })?;
        }
        if split.blocks > 0 {
            pool(ClosedRun {
                raw: rows.src.wrapping_add(split.head * rows.stride),
                stride: rows.stride,
                blocks: split.blocks,
                keys: self.key_at((len + split.head) / group),
            })?;
        }
        for r in split.keep..rows.rows {
            // SAFETY: the caller's contract.
            unsafe { self.keep_row(&rows, r, len + r)? };
        }
        self.len = end;
        Ok(())
    }

    /// Score `rows` queries against blocks `0..n_blocks` in one launch: row `r`'s scores land at
    /// `r · n_blocks` of `on.scores`.
    ///
    /// # Safety
    /// `q` is `rows · heads · head_dim` live f32 and `on` has its fields' sizes, all ordered on
    /// `stream`; `stream` is null or a live HIP stream.
    pub(crate) unsafe fn score(
        &self,
        (q, on): (*const f32, Scoring),
        (rows, n_blocks): (usize, usize),
        stream: *mut c_void,
    ) -> Result<()> {
        let bufs = ScoreBufs {
            q,
            kv: self.keys.ptr().cast(),
            w: on.weights,
            score: on.scores,
        };
        let dims = ScoreDims {
            s: rows,
            n_comp: n_blocks,
            heads: self.shape.heads,
            hd: self.shape.head_dim,
        };
        unsafe { launch_index_score_blocks_f32(bufs, dims, stream) }
    }

    /// The null-stream refusal the ranking entry points share: the score launch runs on `stream`
    /// and the top-k on the null stream, so a non-null `stream` would race them.
    pub(crate) fn null_stream(stream: *mut c_void) -> Result<()> {
        ensure!(
            stream.is_null(),
            "block select: the top-k launches on the null stream; pass NULL_STREAM"
        );
        Ok(())
    }

    /// Score `rows` queries in ONE launch, then select each row's blocks with the DEVICE top-k
    /// and write the ascending block ids into `blocks` (`rows · budget` u32), returning each
    /// row's count.
    ///
    /// One launch has one block count, so every row is scored against the TILE's complete
    /// blocks, the last row's. The extra scores belong to blocks the row cannot see; they are
    /// never selected, because row `r`'s top-k reads only its own complete-block prefix of the
    /// score row.
    ///
    /// No D2H and no join: the caller batches the copies.
    ///
    /// # Safety
    /// `q` is `rows · heads · head_dim` live f32 ordered on `stream`; `blocks` is writable for
    /// `rows · budget` u32; `on` has its fields' sizes; `stream` must be `NULL_STREAM`.
    pub(crate) unsafe fn select_tile(&self, args: TileSelect, on: Scoring) -> Result<Vec<usize>> {
        let TileSelect { first, rows } = args;
        let BlockSelect {
            pos: pos0,
            q,
            blocks,
            stream,
        } = first;
        let (rule, tile_rows) = (self.shape.rule, self.shape.tile_rows);
        Self::null_stream(stream)?;
        ensure!(
            (1..=tile_rows).contains(&rows),
            "block select: rows {rows} outside 1..={tile_rows}"
        );
        ensure!(
            pos0 + rows <= self.len,
            "block select: tile {pos0}..{} exceeds cached len {}",
            pos0 + rows,
            self.len
        );
        let n_blocks = rule.complete(pos0 + rows);
        if n_blocks == 0 {
            return Ok(vec![0; rows]);
        }
        unsafe {
            self.score((q, on), (rows, n_blocks), stream)?;
            let scores = on.scores.cast_const();
            let (group, budget) = (rule.group, rule.budget);
            launch_index_topk_rows(scores, blocks, pos0 + 1, rows, n_blocks, group, budget)?;
        }
        let count = |r| rule.budget.min(rule.complete(pos0 + r + 1));
        Ok((0..rows).map(count).collect())
    }
}
