//! The device-resident QSA indexer half: block-key ingest, block scoring, and the device
//! block selection, under `rocm`.
//!
//! Split out of `indexer.rs` 2026-12-01 under the 1200-line cap — the same cohesion split
//! `qsa.rs` made for its device path (`qsa/device.rs`) — when the tile scorer's one-launch
//! selection took the parent over the ceiling. The public path is unchanged: the parent
//! declares this module and re-exports its four types, so
//! `crate::qwen::indexer::DeviceIndexerLayer` and `crate::qwen::indexer::TileSelect` resolve
//! exactly as before. The host oracle and the rotary schedules stay in the parent.

use super::{
    AppendSpan, DeviceRopeSpan, IndexerGeom, RopeSchedule, TokenSelection, check_contiguous_append,
    select_tokens_for_query,
};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::qwen::qsa::QSA_TILE_ROWS_MAX;
use anyhow::{Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::abi::ScoreDims;
use rivoli_backend::hip::{
    ScoreBufs, device_sync, launch_index_pool_norm_f32, launch_index_score_blocks_f32,
    launch_index_topk, launch_index_topk_rows, launch_rope_split_half, memcpy_dtod_async,
};

/// Blocks of raw keys the indexer keeps.
pub(super) const PENDING_BLOCKS: usize = 2;

/// Device-resident QSA indexer state for one QSA layer (under `rocm`), reusing
/// `launch_index_pool_norm_f32`, `launch_rope_split_half`, and `launch_index_score_blocks_f32`.
pub struct DeviceIndexerLayer {
    geom: IndexerGeom,
    /// The raw keys of the last [`PENDING_BLOCKS`] blocks, a ring: a block that closes on a row
    /// [`Self::truncate`] then drops is pooled again from here.
    pending_raw: DeviceBuf,
    block_keys: DeviceBuf,
    /// The score matrix, `QSA_TILE_ROWS_MAX * max_blocks` f32 with row stride `n_comp` (the
    /// call's complete-block count). Tile-sized, not row-sized: the single-query path is the
    /// same launch with `s = 1`, so there is one score buffer and one weight table to keep in
    /// step rather than two of each.
    scores_dev: DeviceBuf,
    /// `QSA_TILE_ROWS_MAX` copies of the `n_heads` score scale: the scorer indexes `w` by
    /// `query · heads + head`, and replicating it HERE, once, is what keeps a tile's scoring
    /// to one launch instead of a per-tile D2D copy.
    uniform_w: DeviceBuf,
    scores_host: Vec<u8>,
    yarn_stage: Vec<u8>,
    len: usize,
}

/// The operands of one batch indexer-key ingest.
pub struct IndexKeyRows {
    pub pos0: usize,
    pub rows: usize,
    pub k_rows: *const f32,
    pub k_row_stride: usize,
    pub k_norm_one_plus_w: *const f32,
    pub stream: *mut std::ffi::c_void,
}

/// The operands of one device block selection.
pub struct BlockSelect {
    pub pos: usize,
    pub q_roped: *const f32,
    pub blocks: *mut u32,
    pub stream: *mut std::ffi::c_void,
}

/// The operands of one tile's batched block selection: `rows` consecutive queries starting at
/// `first.pos`, each `n_heads · head_dim` f32 at `q_roped + r · q_width`, with `rows ·
/// block_topk` u32 of room at `first.blocks`.
///
/// The tile IS a row's operands plus a height — the first row's [`BlockSelect`], with its
/// `blocks` slab widened to the whole tile — so there is no second pointer triple to keep in
/// step with the single-query one.
pub struct TileSelect {
    pub first: BlockSelect,
    pub rows: usize,
}

/// One `index_score_blocks_f32` call's extents: `(query rows, complete blocks)`.
///
/// A bare tuple, not a two-field struct: rustfmt expands a struct literal wider than 18
/// columns at EVERY site, and the single-query path's launch then became a five-line block
/// repeated three times — the duplication gate's exact complaint.
type ScoreSpan = (usize, usize);

impl DeviceIndexerLayer {
    /// Allocate per-layer device buffers sized for `geom`.
    pub fn new(geom: IndexerGeom) -> Result<Self> {
        let hd = geom.head_dim;
        let max_blocks = geom.max_blocks().max(1);
        let tile = QSA_TILE_ROWS_MAX;
        let mut uniform_w = DeviceBuf::new(tile * geom.n_heads * size_of::<f32>())?;
        uniform_w.copy_in_at(
            0,
            as_le_bytes(&vec![geom.score_scale(); tile * geom.n_heads]),
        )?;
        Ok(Self {
            geom,
            pending_raw: DeviceBuf::new(
                PENDING_BLOCKS * geom.compress_ratio * hd * size_of::<f32>(),
            )?,
            block_keys: DeviceBuf::new(max_blocks * hd * size_of::<f32>())?,
            uniform_w,
            scores_dev: DeviceBuf::new(tile * max_blocks * size_of::<f32>())?,
            scores_host: Vec::new(),
            yarn_stage: Vec::new(),
            len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Drop the rows from `len` on. The raw keys of the block `len` leaves open must still be in the
    /// ring, so at most one block's rows can go.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.len && self.len - len <= self.geom.compress_ratio,
            "QSA device indexer: cannot drop rows {len}..{}",
            self.len
        );
        self.len = len;
        Ok(())
    }

    /// Byte offset of position `pos`'s raw key in the ring.
    fn pending_at(&self, pos: usize) -> usize {
        pos % (PENDING_BLOCKS * self.geom.compress_ratio) * self.geom.head_dim * size_of::<f32>()
    }

    /// Mean-pool + zero-centred RMSNorm `pending_raw` into `block_keys[blk]`.
    ///
    /// # Safety
    /// `k_norm_one_plus_w` is a live device pointer to `head_dim` f32 holding `1 + w_k`, and the
    /// pending rows are already copied on `stream`.
    unsafe fn pool_block(
        &mut self,
        blk: usize,
        k_norm_one_plus_w: *const f32,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        let dst_ptr = unsafe { self.block_keys.ptr_mut().cast::<f32>().add(blk * hd) };
        let src = self.pending_at(blk * ratio);
        unsafe {
            launch_index_pool_norm_f32(
                self.pending_raw.ptr().add(src).cast(),
                k_norm_one_plus_w,
                1,
                ratio,
                hd,
                self.geom.norm_eps,
                dst_ptr,
                stream,
            )
        }
    }

    /// Ingest one raw indexer key row (`head_dim * 4` bytes) at `pos == self.len`. When the
    /// token completes a `compress_ratio`-token block, runs `launch_index_pool_norm_f32` and
    /// partial split-half RoPE at the block's first token position into `block_keys[blk]`.
    ///
    /// # Safety
    /// `k_norm_one_plus_w` must be a live device pointer to `head_dim` f32 holding `1 + w_k`.
    /// `stream` is null or a live HIP stream.
    pub unsafe fn ingest_key_row(
        &mut self,
        pos: usize,
        raw_key_bytes: &[u8],
        k_norm_and_stream: (*const f32, *mut std::ffi::c_void),
    ) -> Result<bool> {
        let (k_norm_one_plus_w, stream) = k_norm_and_stream;
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        let row_bytes = hd * size_of::<f32>();
        check_contiguous_append(
            "QSA device indexer",
            AppendSpan::at(self.geom.rope, pos, 1, self.len),
        )?;
        ensure!(
            raw_key_bytes.len() == row_bytes,
            "QSA device indexer: raw key row {} B != {row_bytes} B",
            raw_key_bytes.len()
        );
        self.pending_raw
            .copy_in_at(self.pending_at(pos), raw_key_bytes)?;
        self.len += 1;
        if !self.len.is_multiple_of(ratio) {
            return Ok(false);
        }
        let blk = (self.len / ratio) - 1;
        let start_tok = blk * ratio;
        unsafe { self.pool_block(blk, k_norm_one_plus_w, stream)? };
        device_sync()?;
        unsafe {
            self.geom.rope.apply_device_heads_at(
                &mut self.block_keys,
                DeviceRopeSpan {
                    base_off_bytes: blk * row_bytes,
                    heads: 1,
                    head_dim: hd,
                    pos: start_tok,
                },
                &mut self.yarn_stage,
            )?;
        }
        Ok(true)
    }

    /// Append `rows` raw indexer key rows that already live on device, in position order.
    ///
    /// `k_rows` points at `rows` consecutive device rows of `k_row_stride` f32 each; the first
    /// `head_dim` floats of each row are the raw key. Rows are copied into the pending block
    /// buffer in order and every block the tile completes is pooled and RoPE'd at its start
    /// position — the same work `rows` sequential [`Self::ingest_key_row`] calls do, with the
    /// per-row D2H and the per-block join removed.
    ///
    /// Returns the half-open range of block ids this tile completed, `None` when none closed.
    ///
    /// # Safety
    /// `k_rows` is `rows * k_row_stride` live f32 on the device; `k_norm_one_plus_w` is a live
    /// device pointer to `head_dim` f32 holding `1 + w_k`; `stream` must be `NULL_STREAM`, because
    /// the block-key RoPE launcher runs on the null stream and this function orders the pool
    /// launches against it by stream order rather than by a join.
    pub unsafe fn ingest_key_rows(
        &mut self,
        args: IndexKeyRows,
    ) -> Result<Option<core::ops::Range<usize>>> {
        let IndexKeyRows {
            pos0,
            rows,
            k_rows,
            k_row_stride,
            k_norm_one_plus_w,
            stream,
        } = args;
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        let row_bytes = hd * size_of::<f32>();
        ensure!(
            stream.is_null(),
            "QSA device indexer: block-key RoPE launches on the null stream; pass NULL_STREAM"
        );
        ensure!(rows > 0, "QSA indexer: rows must be positive");
        ensure!(
            k_row_stride >= hd,
            "QSA device indexer: key row stride {k_row_stride} < head_dim {hd}"
        );
        check_contiguous_append(
            "QSA device indexer",
            AppendSpan::at(self.geom.rope, pos0, rows, self.len),
        )?;
        let mut first = usize::MAX;
        for r in 0..rows {
            let pos = pos0 + r;
            let slot = self.pending_at(pos);
            // SAFETY: source row `r` lies inside `rows * k_row_stride`, `slot` inside the ring.
            unsafe {
                memcpy_dtod_async(
                    self.pending_raw.ptr_mut().add(slot),
                    k_rows.add(r * k_row_stride).cast::<u8>(),
                    row_bytes,
                    stream,
                )?;
            }
            self.len += 1;
            if !self.len.is_multiple_of(ratio) {
                continue;
            }
            let blk = (self.len / ratio) - 1;
            if first == usize::MAX {
                first = blk;
            }
            // SAFETY: the pending row is fully copied on `stream` before this launch, and the
            // next row's copy is enqueued after it, so the buffer is never overwritten early.
            unsafe { self.pool_block(blk, k_norm_one_plus_w, stream)? };
        }
        if first == usize::MAX {
            return Ok(None);
        }
        let end = self.len / ratio;
        self.rope_completed_blocks(first, end)?;
        Ok(Some(first..end))
    }

    /// Apply the block-key RoPE to blocks `first..end` after their pool launches.
    ///
    /// `Default` rotates each block on device asynchronously. `Yarn` is a host transform: one
    /// join and ONE round trip for the whole range, instead of `end - first` round trips. The
    /// arithmetic per block is [`RopeSchedule::apply_heads_in_place`]'s, unchanged.
    fn rope_completed_blocks(&mut self, first: usize, end: usize) -> Result<()> {
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        let row_bytes = hd * size_of::<f32>();
        match self.geom.rope {
            RopeSchedule::Default {
                rotary_dim, theta, ..
            } => {
                for blk in first..end {
                    let at = blk * hd;
                    let pos = blk * ratio;
                    let ptr = unsafe { self.block_keys.ptr_mut().cast::<f32>().add(at) };
                    unsafe { launch_rope_split_half(ptr, 1, hd, rotary_dim, pos, theta)? };
                }
                Ok(())
            }
            RopeSchedule::Yarn { .. } => {
                device_sync()?;
                let base = first * row_bytes;
                let bytes = (end - first) * row_bytes;
                unsafe {
                    DeviceBuf::copy_out_raw(
                        self.block_keys.ptr().add(base),
                        bytes,
                        &mut self.yarn_stage,
                    )?;
                }
                let mut rows = read_f32(&self.yarn_stage);
                for blk in first..end {
                    let at = (blk - first) * hd;
                    self.geom
                        .rope
                        .apply_heads_in_place(&mut rows[at..at + hd], hd, blk * ratio)?;
                }
                self.block_keys.copy_in_at(base, as_le_bytes(&rows))
            }
        }
    }

    /// Shared cached-length guard for the single-query device selection entry points.
    fn check_cached(&self, pos: usize) -> Result<()> {
        ensure!(
            pos < self.len,
            "QSA device select: pos {pos} >= cached len {}",
            self.len
        );
        Ok(())
    }

    /// The null-stream refusal both selection entry points share: the score launch runs on
    /// `stream` and `index_topk` on the null stream, so a non-null `stream` would race them.
    fn null_stream(stream: *mut std::ffi::c_void, who: &str) -> Result<()> {
        ensure!(
            stream.is_null(),
            "QSA device {who}: `index_topk` launches on the null stream; pass NULL_STREAM"
        );
        Ok(())
    }

    /// One `index_score_blocks_f32` launch into the tile-sized `scores_dev`: row `r`'s scores
    /// at `r · span.1`. `s = 1` is the single-query path, so the callers differ only in the
    /// span they pass.
    ///
    /// # Safety
    /// `q` is `span.0 · n_heads · head_dim` live f32 ordered on `stream`; `stream` is null or
    /// a live HIP stream.
    unsafe fn score_rows(
        &mut self,
        q: *const f32,
        span: ScoreSpan,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let (s, n_comp) = span;
        unsafe {
            launch_index_score_blocks_f32(
                ScoreBufs {
                    q,
                    kv: self.block_keys.ptr().cast(),
                    w: self.uniform_w.ptr().cast(),
                    score: self.scores_dev.ptr_mut().cast(),
                },
                ScoreDims {
                    s,
                    n_comp,
                    heads: self.geom.n_heads,
                    hd: self.geom.head_dim,
                },
                stream,
            )
        }
    }

    /// Rank one score row into `blocks` with the DEVICE top-k: `min(block_topk, n_complete)`
    /// ascending block ids, [`crate::v4::select::scored_rows`]' set. Returns the count; a row
    /// with no complete block writes nothing.
    ///
    /// # Safety
    /// `scores` is `n_complete` live f32 ordered on the null stream; `blocks` is writable for
    /// `min(block_topk, n_complete)` u32.
    unsafe fn topk_row(
        &self,
        scores: *const f32,
        n_complete: usize,
        blocks: *mut u32,
    ) -> Result<usize> {
        let k = self.geom.block_topk.min(n_complete);
        if k == 0 {
            return Ok(0);
        }
        unsafe { launch_index_topk(scores, n_complete, k, blocks)? };
        Ok(k)
    }

    /// Score one RoPE'd query and select its blocks with the DEVICE top-k, writing the ascending
    /// block ids into `blocks` (at least `min(block_topk, n_complete)` u32) and returning that
    /// count. No D2H and no join: the caller batches the copies.
    ///
    /// The selection is [`crate::v4::select::scored_rows`]' set: top `block_topk` by score with
    /// ties toward the lower block id, emitted ascending. `launch_index_topk` implements exactly
    /// that (its canonical zero maps `-0.0` to the same key as `+0.0`); indexer scores are
    /// `sum(ReLU(dot) * w)` with `w > 0`, so a `-0.0` score cannot arise and the two orders
    /// agree on every reachable input.
    ///
    /// # Safety
    /// `q_roped` is `n_heads * head_dim` live f32 normed and rotated at `pos`, ordered on
    /// `stream`; `blocks` is writable for `min(block_topk, n_complete)` u32.
    pub unsafe fn select_blocks_for_query(&mut self, args: BlockSelect) -> Result<usize> {
        let BlockSelect {
            pos,
            q_roped,
            blocks,
            stream,
        } = args;
        Self::null_stream(stream, "select")?;
        self.check_cached(pos)?;
        let n_complete = self.geom.complete_blocks(pos + 1);
        if n_complete == 0 {
            return Ok(0);
        }
        unsafe { self.score_rows(q_roped, (1, n_complete), stream)? };
        let scores = self.scores_dev.ptr().cast::<f32>();
        unsafe { self.topk_row(scores, n_complete, blocks) }
    }

    /// Score `rows` RoPE'd queries in ONE launch, then select each row's blocks with the DEVICE
    /// top-k and write the ascending block ids into `blocks` (`rows · block_topk` u32),
    /// returning each row's count.
    ///
    /// One launch has one `n_comp`, so every row is scored against the TILE's complete-block
    /// count — the last row's, `complete_blocks(pos0 + rows)`. The extra scores belong to
    /// blocks the row cannot see; they are never selected, because row `r`'s top-k reads only
    /// its own `0..complete_blocks(pos0 + r + 1)` prefix of the score row. Each row's selection
    /// is therefore exactly [`Self::select_blocks_for_query`]'s, ties included.
    ///
    /// No D2H and no join: the caller batches the copies, as with the per-row path.
    ///
    /// # Safety
    /// `q_roped` is `rows · n_heads · head_dim` live f32 normed and rotated at `pos0 + r`,
    /// ordered on `stream`; `blocks` is writable for `rows · block_topk` u32; `stream` must be
    /// `NULL_STREAM` (both the score and the top-k launches run on the null stream).
    pub unsafe fn select_blocks_for_tile(&mut self, args: TileSelect) -> Result<Vec<usize>> {
        let TileSelect { first, rows } = args;
        let BlockSelect {
            pos: pos0,
            q_roped,
            blocks,
            stream,
        } = first;
        Self::null_stream(stream, "tile select")?;
        ensure!(
            (1..=QSA_TILE_ROWS_MAX).contains(&rows),
            "QSA device tile select: rows {rows} outside 1..={QSA_TILE_ROWS_MAX}"
        );
        ensure!(
            pos0 + rows <= self.len,
            "QSA device tile select: tile {pos0}..{} exceeds cached len {}",
            pos0 + rows,
            self.len
        );
        let n_comp = self.geom.complete_blocks(pos0 + rows);
        if n_comp == 0 {
            return Ok(vec![0; rows]);
        }
        unsafe { self.score_rows(q_roped, (rows, n_comp), stream)? };
        unsafe {
            launch_index_topk_rows(
                self.scores_dev.ptr().cast(),
                blocks,
                pos0 + 1,
                rows,
                n_comp,
                self.geom.compress_ratio,
                self.geom.block_topk,
            )?;
        }
        Ok((0..rows)
            .map(|r| {
                self.geom
                    .block_topk
                    .min(self.geom.complete_blocks(pos0 + r + 1))
            })
            .collect())
    }

    /// Score one RoPE'd query `[n_heads][head_dim]` at `pos` on device via
    /// `launch_index_score_blocks_f32`, then rank blocks with [`select_tokens_for_query`].
    ///
    /// # Safety
    /// `q_roped` must be a live device pointer to `n_heads * head_dim` f32 already normed and
    /// rotated at `pos`, ordered on `stream`.
    pub unsafe fn select_for_query(
        &mut self,
        pos: usize,
        q_roped: *const f32,
        stream: *mut std::ffi::c_void,
    ) -> Result<TokenSelection> {
        self.check_cached(pos)?;
        let visible = pos + 1;
        if self.geom.is_dense(visible) {
            return select_tokens_for_query(self.geom, pos, &[]);
        }
        let n_complete = self.geom.complete_blocks(visible);
        unsafe { self.score_rows(q_roped, (1, n_complete), stream)? };
        device_sync()?;
        self.scores_dev
            .copy_out_prefix(&mut self.scores_host, n_complete * size_of::<f32>())?;
        let scores = read_f32(&self.scores_host);
        select_tokens_for_query(self.geom, pos, &scores)
    }
}
