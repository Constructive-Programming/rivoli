//! The routed experts over a whole prompt, grouped by expert.
//!
//! **Why prefill needs its own shape.** The per-chunk path ([`MoeState::forward`]'s batched
//! arm) runs `MOE_BATCH_ROWS` rows at a time and launches the union of their picks, so an
//! expert's weights are re-read for every chunk that touches it — about once per prompt row
//! it serves (4 rows × top-6 picks spread over ~24 distinct experts). Measured 2026-12-09:
//! a 7608-token V4.1 prompt took 320 s, ~3.9 ms per layer per 4-row chunk, the bound being
//! ~451 MB of expert weights read per chunk. Here each layer's rows are grouped by the expert
//! they routed to and every expert runs over its own rows in tiles of
//! [`G`] (`MOE_WMMA_ROWS`, the matrix-core pair) — one weight read per 16 rows that expert
//! serves.
//!
//! **The loop.** Experts go in pool batches (`pool.max_batch()` at a time, so `submit` never
//! exceeds its slots): each batch is fetched once and then stays resident while every row
//! chunk of [`GROUP_CHUNK_ROWS`] runs its tiles against it, and the next batch's reads run
//! under that compute (`routed/ahead.rs`). Measured 2026-12-09 (7608-token V4.1 prefill, four
//! witnessed arms): 163.1 s → 148.3–150.3 s, fetch wait 19.0 → 1.5 s, greedy ids identical. The accumulator holds one chunk's
//! rows (`[chunk, dim]` u64, ~16 MB) rather than the prompt's, and its drain adds into the
//! sublayer output and zeroes it for the next chunk. The adds are integer atomics, so a row's
//! sum over the experts of one batch is independent of tile order.
//!
//! **Not bit-identical to the chunk path, and neither path is to itself across pools.** The
//! chunk path drains residents and misses as two partial sums, so its bits already depend on
//! which experts happened to be resident; here one batch's experts drain together. Each row's
//! between-pass quantize and fixed-point add are the batch kernel's; its dots are the matrix
//! cores', exact products in another summation order (`moe_wmma.rs`).

use super::{MoeIo, MoeState};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::fetch::asyncfetch::Ticket;
use crate::routed::{ResolvedBatch, RoutedPool, Selection};
use anyhow::Result;
use rivoli_backend::abi::MOE_WMMA_ROWS as G;
use rivoli_backend::gpustream::stream_signal;
use rivoli_backend::{
    ExpertDescF4, NULL_STREAM, block_on, device_sync, launch_moe_acc_drain,
    launch_moe_expert_range_f4_gather,
};

/// Rows at or above this take the grouped path. Below it a layer has too few rows per expert
/// to fill a tile (`m · top_k / n_experts` rows each: ~1 at 64 rows on V4.1's 384/6), and
/// the chunk path's verify-sized launches are what is tuned for it.
pub(crate) const GROUPED_MIN_ROWS: usize = 64;

/// Prompt rows one accumulator pass covers: `[GROUP_CHUNK_ROWS, dim]` u64 of accumulator, and
/// the tile tables are bounded by it (see [`GroupBufs::new`]). Longer chunks fill more experts'
/// tiles per weight read: 512 → 2048 took a 2039-token V4.1 prefill 75.7 → 58.8 s (2026-12-09,
/// w16 pair, one witnessed arm each).
const GROUP_CHUNK_ROWS: usize = 2048;

/// The grouped path's device scratch and host staging, allocated on first use (a decode-only
/// run never pays for it).
pub(crate) struct GroupBufs {
    acc: DeviceBuf,
    h: DeviceBuf,
    descs: DeviceBuf,
    wexpert: DeviceBuf,
    rows: DeviceBuf,
    max_desc: usize,
    /// Per expert id: `(row, routing weight)` of every row that picked it, rows ascending.
    picks: Vec<Vec<(u32, f32)>>,
    descs_host: Vec<ExpertDescF4>,
    w_host: Vec<f32>,
    rows_host: Vec<u32>,
    /// The batch being fetched while the resolved one computes ([`MoeState::grouped_layer`]).
    next: ResolvedBatch,
}

impl GroupBufs {
    /// One (batch, chunk) launch carries at most `Σ ceil(n_e / G)` tiles over the batch's
    /// experts, and `Σ n_e <= chunk · top_k` (each row picks `top_k` experts in all), so
    /// `chunk · top_k / G + batch` descriptors bound it.
    fn new(d: &super::MoeDims, batch: usize) -> Result<Self> {
        let max_desc = GROUP_CHUNK_ROWS * d.top_k / G + batch;
        let tile_rows = max_desc * G;
        let mut acc = DeviceBuf::new(GROUP_CHUNK_ROWS * d.dim * size_of::<u64>())?;
        // SAFETY: just allocated at this size; the drain re-zeroes it after every use.
        unsafe {
            rivoli_backend::fill_u32(
                acc.ptr_mut(),
                0,
                GROUP_CHUNK_ROWS * d.dim * size_of::<u64>(),
            )?;
        }
        Ok(Self {
            acc,
            h: DeviceBuf::new(tile_rows * d.inter * size_of::<f32>())?,
            descs: DeviceBuf::new(max_desc * size_of::<ExpertDescF4>())?,
            wexpert: DeviceBuf::new(tile_rows * size_of::<f32>())?,
            rows: DeviceBuf::new(tile_rows * size_of::<u32>())?,
            max_desc,
            picks: vec![Vec::new(); d.n_experts],
            descs_host: Vec::with_capacity(max_desc),
            w_host: Vec::with_capacity(tile_rows),
            rows_host: Vec::with_capacity(tile_rows),
            next: ResolvedBatch::default(),
        })
    }

    /// Stage the tiles of `rows ∈ [c0, c1)` for the batch's experts (`slots[i]` resolved for
    /// `batch[i]`); returns the descriptor count. Rows are stored chunk-relative.
    fn stage(
        &mut self,
        batch: &[usize],
        slots: &[crate::routed::ExpertSlot],
        (c0, c1): (u32, u32),
    ) -> usize {
        self.descs_host.clear();
        self.w_host.clear();
        self.rows_host.clear();
        for (&e, slot) in batch.iter().zip(slots) {
            let picks = &self.picks[e];
            let lo = picks.partition_point(|&(r, _)| r < c0);
            let hi = picks.partition_point(|&(r, _)| r < c1);
            for tile in picks[lo..hi].chunks(G) {
                self.descs_host.push(crate::secondary_moe::desc_of(slot));
                for t in 0..G {
                    // A short tile pads with weight 0 at its first row: pass 1 then stores an
                    // exact 0 there, and pass 2 adds 0 to a row that exists.
                    let (r, w) = tile.get(t).copied().unwrap_or((tile[0].0, 0.0));
                    self.rows_host.push(r - c0);
                    self.w_host.push(w);
                }
            }
        }
        self.descs_host.len()
    }

    fn upload(&mut self) -> Result<()> {
        self.descs.copy_in_at(0, as_le_bytes(&self.descs_host))?;
        self.wexpert.copy_in_at(0, as_le_bytes(&self.w_host))?;
        self.rows.copy_in_at(0, as_le_bytes(&self.rows_host))
    }
}

impl MoeState {
    /// `MoE.forward` over a prompt-sized `io.m`, grouped by expert (module header).
    pub(super) fn forward_grouped(&mut self, pool: &mut RoutedPool, io: &MoeIo<'_>) -> Result<()> {
        let d = self.dims;
        self.gate(&d, io)?;
        let mut g = match self.group.take() {
            Some(g) => g,
            None => GroupBufs::new(&d, pool.max_batch().max(1))?,
        };
        let res = self.grouped_layer(pool, io, &mut g);
        self.group = Some(g);
        res
    }

    fn grouped_layer(
        &mut self,
        pool: &mut RoutedPool,
        io: &MoeIo<'_>,
        g: &mut GroupBufs,
    ) -> Result<()> {
        let d = self.dims;
        self.route_rows(&mut g.picks, pool, io)?;
        // JOIN 1: `xq` (the gate's quantize) landed before any stream reads it.
        device_sync()?;
        self.shared_expert(&d, io, io.m)?;
        let experts: Vec<usize> = (0..d.n_experts)
            .filter(|&e| !g.picks[e].is_empty())
            .collect();
        let cap = pool.max_batch().max(1);
        let batches: Vec<&[usize]> = experts.chunks(cap).collect();
        let (cs, ahead) = (self.compute_stream.raw(), pool.holds_two(cap));
        // Batch `i + 1`'s reads run under batch `i`'s compute (`routed/ahead.rs`): submitted
        // with batch `i` held, after which batch `i`'s slots are resolved again. Without room
        // for two batches, each is submitted only once the previous one has computed.
        for (i, batch) in batches.iter().enumerate() {
            if i == 0 || !ahead {
                let out = &mut self.resolved;
                submit(pool, (io.layer, batch, &[]), &self.choice, out)?;
                self.fetch_wait += join(pool, &self.resolved.tickets, cs)?;
            }
            let next = batches.get(i + 1).filter(|_| ahead);
            if let Some(next) = next {
                submit(pool, (io.layer, next, batch), &self.choice, &mut g.next)?;
                pool.reslot(io.layer, batch, &mut self.resolved.slots)?;
            }
            for c0 in (0..io.m).step_by(GROUP_CHUNK_ROWS) {
                let rows = (c0, (c0 + GROUP_CHUNK_ROWS).min(io.m));
                self.run_chunk(io, g, (batch, rows))?;
            }
            if next.is_some() {
                std::mem::swap(&mut self.resolved, &mut g.next);
                self.fetch_wait += join(pool, &self.resolved.tickets, cs)?;
            }
        }
        Ok(())
    }

    /// Route every row on the host and file it under each expert it picked.
    fn route_rows(
        &mut self,
        picks: &mut [Vec<(u32, f32)>],
        pool: &mut RoutedPool,
        io: &MoeIo<'_>,
    ) -> Result<()> {
        let d = self.dims;
        picks.iter_mut().for_each(Vec::clear);
        for t in 0..io.m {
            self.select_row(io, t)?;
            pool.record_candidates(&self.choice);
            self.weigh_row(&d, io.layer, 0)?;
            for &e in &self.sel {
                picks[e].push((t as u32, self.wexpert_rows[e]));
            }
        }
        Ok(())
    }

    /// The fetched batch's tiles over prompt rows `[c0, c1)`, then their drain into `sub`.
    fn run_chunk(
        &mut self,
        io: &MoeIo<'_>,
        g: &mut GroupBufs,
        (batch, (c0, c1)): (&[usize], (usize, usize)),
    ) -> Result<()> {
        let n_desc = g.stage(batch, &self.resolved.slots, (c0 as u32, c1 as u32));
        if n_desc == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            n_desc <= g.max_desc,
            "{n_desc} tiles over a {}-tile table",
            g.max_desc
        );
        // The previous chunk's launch has retired (joined below), so the tables are free.
        g.upload()?;
        let (d, cs) = (self.dims, self.compute_stream.raw());
        // SAFETY: `xq` holds `m · dim` f32 and the chunk's rows are `< c1 - c0`; the tables
        // hold `n_desc` descriptors and `n_desc · G` weights and rows; `h` and `acc` are sized
        // by `GroupBufs::new` for `max_desc` and the chunk.
        unsafe {
            launch_moe_expert_range_f4_gather(
                io.xq.add(c0 * d.dim),
                d.dim,
                d.inter,
                0,
                n_desc,
                n_desc,
                g.descs.ptr().cast(),
                g.wexpert.ptr().cast(),
                d.limit,
                g.h.ptr_mut().cast(),
                g.acc.ptr_mut().cast(),
                g.rows.ptr().cast(),
                G,
                cs,
            )?;
        }
        // JOIN 2: the tiles (and the shared expert's `=` into `sub`) retired before the drain
        // adds onto `sub` and zeroes `acc`. Not charged to `fetch_wait`: the join contains the
        // tiles' compute, which that bucket exists to exclude.
        block_on(stream_signal(cs)?);
        device_sync()?;
        g.drain_into(io.sub, (c0, c1), d.dim)
    }
}

/// Submit `batch` of `layer` with `hold` pinned (`routed/ahead.rs`), resolved into `out`.
fn submit(
    pool: &mut RoutedPool,
    (layer, batch, hold): (usize, &[usize], &[usize]),
    choice: &[f32],
    out: &mut ResolvedBatch,
) -> Result<()> {
    let sel = Selection {
        layer,
        experts: batch,
        fold: crate::fetch::asyncfetch::FetchFolds::OFF,
    };
    pool.submit_holding((sel, hold), choice, out)
}

/// Join a batch's reads on the host and return the stall, which the caller charges to
/// `fetch_wait` and not to the tiles: the compute stream holds nothing else here (the
/// previous chunk was joined, the shared expert runs on its own stream).
fn join(
    pool: &RoutedPool,
    tickets: &[Ticket],
    cs: *mut std::ffi::c_void,
) -> Result<std::time::Duration> {
    for &t in tickets {
        pool.wait_on(t, cs)?;
    }
    let t = std::time::Instant::now();
    block_on(stream_signal(cs)?);
    Ok(t.elapsed())
}

impl GroupBufs {
    /// Add the chunk's accumulator onto `sub` rows `[c0, c1)` and zero it for the next chunk.
    fn drain_into(&mut self, sub: *mut f32, (c0, c1): (usize, usize), dim: usize) -> Result<()> {
        let n = (c1 - c0) * dim;
        // SAFETY: `sub` rows `[c0, c1)` are `dim` f32 each; `acc` holds that many u64; every
        // stream that accumulated has been joined by the caller.
        unsafe {
            launch_moe_acc_drain(
                sub.add(c0 * dim),
                self.acc.ptr_mut().cast(),
                n,
                1,
                1.0,
                NULL_STREAM,
            )
        }
    }
}
