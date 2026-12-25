//! Sparse attention over a pass of consecutive rows: one latent row cached per token, a block
//! index over pooled keys, and the attend over the blocks each row selects.
//!
//! The reference expands every cached latent into 64 heads of K and V. Here a head's query goes
//! into the latent space instead (`q · K_h`), attends the latents themselves, and the result goes
//! out through `V_h`: the same sums in another order. The roundings to bf16 that lie on K and V in
//! the reference then have no place to go; the query's, the latents' and the heads' are kept.

use super::geometry::{Dims, SparseGeom, SparseSizes};
use super::project::project;
use super::weights::SparsePin;
use crate::block_index::device::{BlockIndex, BlockSelect, ClosedRun, RawRows, Scoring, TileSelect};
use crate::device::DeviceBuf;
use crate::moe_table::arith::w8a8_quantise;
use anyhow::{Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    LatentSelected, LayerNorm, RowNorm, SelectedBlocks,
     launch_index_append, launch_latent_selected_attend,
    launch_layernorm_rows_bf16, launch_rmsnorm_batch, launch_softmax_pool4_bf16, memcpy_dtod_async,
};
use project::{project_fp8, project_heads, weight_rows};
use std::ops::Range;

mod project;

/// `nn.LayerNorm`'s epsilon in the reference's indexer, a literal there and not in the config.
const KEY_NORM_EPS: f32 = 1e-6;

/// What [`launch_softmax_pool4_bf16`] pools.
const POOL: usize = 4;

/// One layer's cache: a latent row per token, and the block index over them.
pub struct SparseState {
    /// bf16 `[max_ctx][kv_rank]`.
    latents: DeviceBuf,
    index: BlockIndex,
}

impl SparseState {
    pub fn new(d: &Dims) -> Result<Self> {
        let g = &d.sparse;
        ensure!(
            g.index.rule.group == POOL && g.index.raw_width == 2 * g.index.head_dim,
            "a block index of {} tokens whose rows are {} wide",
            g.index.rule.group,
            g.index.raw_width
        );
        Ok(Self {
            latents: DeviceBuf::new(g.latent_bytes())?,
            index: BlockIndex::new(g.index)?,
        })
    }

    /// Tokens cached.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn reset(&mut self) {
        self.index.reset();
    }

    /// Drop the rows from `len` on, at most one block's.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        self.index.truncate(len)
    }

    /// The bf16 latents, a row per token, and the f32 keys, a row per complete block.
    pub fn caches(&self) -> [&DeviceBuf; 2] {
        [&self.latents, &self.index.keys]
    }
}

/// The buffers of a pass. They hold nothing from one layer to the next, except that
/// [`Self::selected`] stays readable until the next [`forward`].
pub struct SparseScratch {
    /// `[rows][hidden]`, the quantised input.
    xq: DeviceBuf,
    /// `[rows][q_rank]`: normed, then quantised a tile at a time.
    q: DeviceBuf,
    /// `[rows][kv_rank]`.
    latent: DeviceBuf,
    /// `[rows][key | gate]`.
    raw: DeviceBuf,
    /// u32 `[rows][budget]`.
    blocks: DeviceBuf,
    // One tile's.
    /// `[heads of the index][head_dim]` a row.
    index_q: DeviceBuf,
    weights: DeviceBuf,
    scores: DeviceBuf,
    /// `[channels]` a row: the queries, then the attended values.
    heads: DeviceBuf,
    /// `[heads][kv_rank]` a row: the queries in the latent space.
    absorbed: DeviceBuf,
    attended: DeviceBuf,
}

impl SparseScratch {
    pub fn new(d: &Dims) -> Result<Self> {
        let SparseSizes {
            xq,
            q,
            latent,
            raw,
            blocks,
            index_q,
            weights,
            scores,
            heads,
            absorbed,
            attended,
        } = d.sparse.scratch(d.hidden, d.rows);
        Ok(Self {
            xq: DeviceBuf::new(xq)?,
            q: DeviceBuf::new(q)?,
            latent: DeviceBuf::new(latent)?,
            raw: DeviceBuf::new(raw)?,
            blocks: DeviceBuf::new(blocks)?,
            index_q: DeviceBuf::new(index_q)?,
            weights: DeviceBuf::new(weights)?,
            scores: DeviceBuf::new(scores)?,
            heads: DeviceBuf::new(heads)?,
            absorbed: DeviceBuf::new(absorbed)?,
            attended: DeviceBuf::new(attended)?,
        })
    }

    /// The last pass's selected blocks, u32 `[rows][budget]`. The row at position `p` has
    /// `min(budget, (p + 1) / group)` ids, ascending; the rest of it is not written.
    pub fn selected(&self) -> &DeviceBuf {
        &self.blocks
    }
}

/// Rows `pos0 .. pos0 + rows` of the sequence.
#[derive(Clone, Copy)]
pub struct SparseStep {
    /// The normed input, f32 `[rows][hidden]`. Not written.
    pub x: *const f32,
    pub pos0: usize,
    pub rows: usize,
    /// f32 `[rows][hidden]`.
    pub out: *mut f32,
    /// For a step of one row that follows row `r` of the last [`forward`], on this scratch:
    /// `Some(r)` attends the blocks that row selected instead of scoring the index again.
    pub reuse: Option<usize>,
}

/// Append the step's rows to `state` and attend for each of them.
///
/// # Safety
/// `pin` holds a layer's placements at `d`'s widths, `step`'s buffers are live device memory of the
/// sizes its fields name and do not alias, `state` and `sc` were made for `d`, and the producer of
/// `step.x` is ordered on the null stream, where every launch here runs.
pub unsafe fn forward(
    pin: &SparsePin,
    d: &Dims,
    (state, sc): (&mut SparseState, &mut SparseScratch),
    step: SparseStep,
) -> Result<()> {
    let SparseStep { pos0, rows, .. } = step;
    ensure!(
        (1..=d.rows).contains(&rows),
        "{rows} rows in a sparse attention pass of {}",
        d.rows
    );
    ensure!(
        pos0 == state.len(),
        "sparse attention at position {pos0} after {} cached rows",
        state.len()
    );
    let mut pass = Pass {
        pin,
        d,
        g: &d.sparse,
        state,
        sc,
        step,
    };
    // SAFETY: the caller's contract, and the checks above keep every row inside the buffers.
    unsafe {
        // First: it is what refuses rows past the context, before the latents are written.
        pass.index_rows()?;
        pass.cache_rows()?;
        if let Some(row) = pass.reusable()? {
            pass.copy_blocks(row)?;
            return pass.attend(0..1);
        }
        let tile = d.sparse.index.tile_rows;
        for first in (0..rows).step_by(tile) {
            let rows = first..rows.min(first + tile);
            pass.select(rows.clone())?;
            pass.attend(rows)?;
        }
    }
    Ok(())
}

/// [`forward`]'s operands, checked.
struct Pass<'a> {
    pin: &'a SparsePin,
    d: &'a Dims,
    g: &'a SparseGeom,
    state: &'a mut SparseState,
    sc: &'a mut SparseScratch,
    step: SparseStep,
}

impl Pass<'_> {
    /// Each row's index key and pooling gate, and the keys of the blocks the rows close.
    ///
    /// # Safety
    /// [`forward`]'s.
    unsafe fn index_rows(&mut self) -> Result<()> {
        let (pin, rows, width) = (&self.pin.index, self.step.rows, self.g.index.raw_width);
        let hd = self.g.index.head_dim;
        let raw = self.sc.raw.ptr_mut().cast::<f32>();
        let [w, b] = pin.norm;
        let row = RowNorm {
            x: raw,
            w,
            y: raw,
            n: hd as i32,
            eps: KEY_NORM_EPS,
        };
        // SAFETY: `raw` holds the pass's rows; the caller's contract for the rest.
        unsafe {
            project(self.step.x.cast(), weight_rows(pin.kgw, 0..width), raw.cast(), rows)?;
            launch_layernorm_rows_bf16(LayerNorm { row, b }, rows, width, NULL_STREAM)?;
            let rows = RawRows {
                src: raw,
                stride: width,
                rows,
                stream: NULL_STREAM,
            };
            self.state.index.append_tile(rows, |run| {
                let ClosedRun {
                    raw,
                    stride,
                    blocks,
                    keys,
                } = run;
                let gate = raw.add(hd);
                launch_softmax_pool4_bf16(
                    raw, gate, pin.place, keys, blocks, hd, stride, NULL_STREAM,
                )
            })
        }
    }

    /// The low-rank queries, left in `q`, and the latents, appended to the cache.
    ///
    /// # Safety
    /// [`forward`]'s.
    unsafe fn cache_rows(&mut self) -> Result<()> {
        let (pin, SparseStep { x, pos0, rows, .. }) = (self.pin, self.step);
        let xq = self.sc.xq.ptr_mut();
        let (q, latent) = (self.sc.q.ptr_mut().cast(), self.sc.latent.ptr_mut().cast());
        let rank = self.g.kv_rank;
        // SAFETY: the buffers hold the pass's rows, and the cache every row up to `max_ctx`.
        unsafe {
            memcpy_dtod_async(xq, x.cast(), rows * self.d.hidden * size_of::<f32>(), NULL_STREAM)?;
            w8a8_quantise(xq.cast(), (rows, self.d.hidden), pin.q_a.block, NULL_STREAM)?;
            for (w, norm, out) in [(pin.q_a, pin.q_norm, q), (pin.kv_a, pin.kv_norm, latent)] {
                project_fp8(xq.cast(), w, rows, out)?;
                launch_rmsnorm_batch(out, norm, rows, w.o_dim, self.d.norm_eps, NULL_STREAM)?;
            }
            let cache = self.state.latents.ptr_mut().cast::<u16>().add(pos0 * rank);
            launch_index_append(latent, cache, 0, rows * rank)
        }
    }

    /// The row whose blocks this step attends, if it asked for one's. A step that closes a block
    /// selects its own: it sees one complete block more than the row before it.
    fn reusable(&self) -> Result<Option<usize>> {
        let Some(row) = self.step.reuse else {
            return Ok(None);
        };
        ensure!(
            self.step.rows == 1 && row < self.d.rows,
            "{} rows cannot attend the blocks of row {row}",
            self.step.rows
        );
        let closes = self.state.len().is_multiple_of(self.g.index.rule.group);
        Ok((!closes).then_some(row))
    }

    /// Row `row`'s selected blocks to row 0.
    ///
    /// # Safety
    /// `row` is one of the last pass's.
    unsafe fn copy_blocks(&mut self, row: usize) -> Result<()> {
        if row == 0 {
            return Ok(());
        }
        let bytes = self.g.index.rule.budget * size_of::<u32>();
        let (to, from) = (self.row_blocks(0).cast(), self.row_blocks(row).cast());
        // SAFETY: two rows of one buffer, apart because `row > 0`.
        unsafe { memcpy_dtod_async(to, from, bytes, NULL_STREAM) }
    }

    /// One tile's queries into the index, and the blocks each selects.
    ///
    /// # Safety
    /// [`forward`]'s, after [`Self::index_rows`] and [`Self::cache_rows`].
    unsafe fn select(&mut self, tile: Range<usize>) -> Result<()> {
        let (pin, g, rows) = (&self.pin.index, self.g, tile.len());
        let learned = g.index.raw_width..g.index.raw_width + g.index.heads;
        let weights = self.sc.weights.ptr_mut().cast::<f32>();
        let q = self.sc.index_q.ptr_mut().cast::<f32>();
        let first = tile.start;
        // SAFETY: row `first` of buffers that hold the whole pass, and tile buffers.
        unsafe {
            let x = self.step.x.add(first * self.d.hidden);
            project(x.cast(), weight_rows(pin.kgw, learned), weights.cast(), rows)?;
            let normed = self.sc.q.ptr().cast::<f32>().add(first * g.q_rank);
            project(normed.cast(), pin.q, q.cast(), rows)?;
            let first = BlockSelect {
                pos: self.step.pos0 + first,
                q,
                blocks: self.row_blocks(first),
                stream: NULL_STREAM,
            };
            let on = Scoring {
                weights,
                scores: self.sc.scores.ptr_mut().cast(),
            };
            self.state.index.select_tile(TileSelect { first, rows }, on)?;
        }
        Ok(())
    }

    /// One tile attended over the selected blocks and the open one.
    ///
    /// # Safety
    /// [`forward`]'s, after [`Self::select`] of the same tile.
    unsafe fn attend(&mut self, tile: Range<usize>) -> Result<()> {
        let (pin, g, rows) = (self.pin, self.g, tile.len());
        let heads = self.sc.heads.ptr_mut().cast::<f32>();
        let absorbed = self.sc.absorbed.ptr_mut().cast::<f32>();
        let attended = self.sc.attended.ptr_mut().cast::<f32>();
        let sel = SelectedBlocks {
            blocks: self.row_blocks(tile.start),
            pos0: (self.step.pos0 + tile.start) as i32,
            ratio: g.index.rule.group as i32,
            block_topk: g.index.rule.budget as i32,
        };
        let over = LatentSelected {
            out: attended,
            q: absorbed,
            latents: self.state.latents.ptr().cast(),
            sel,
            h: g.heads as i32,
            d: g.kv_rank as i32,
            scale: g.scale(),
        };
        // SAFETY: row `tile.start` of buffers that hold the whole pass, and tile buffers.
        unsafe {
            let q = self.sc.q.ptr_mut().cast::<f32>().add(tile.start * g.q_rank);
            w8a8_quantise(q, (rows, g.q_rank), pin.q_b.block, NULL_STREAM)?;
            project_fp8(q, pin.q_b, rows, heads)?;
            project_heads(heads, pin.absorb, (rows, g.heads), absorbed)?;
            launch_latent_selected_attend(over, rows, NULL_STREAM)?;
            project_heads(attended, pin.value, (rows, g.heads), heads)?;
            w8a8_quantise(heads, (rows, g.channels()), pin.out.block, NULL_STREAM)?;
            let out = self.step.out.add(tile.start * self.d.hidden);
            project_fp8(heads, pin.out, rows, out)
        }
    }

    /// Where row `r`'s selected blocks lie.
    fn row_blocks(&mut self, r: usize) -> *mut u32 {
        let blocks = self.sc.blocks.ptr_mut().cast::<u32>();
        blocks.wrapping_add(r * self.g.index.rule.budget)
    }
}
