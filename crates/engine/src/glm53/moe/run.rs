//! The launches of the feed-forward half, over `n` consecutive rows.
//!
//! **Fetch under compute.** The router's logits come back through a tap, so the shared expert runs
//! while the host picks experts and submits their reads. The picks that are resident run next, while
//! the missing ones load; those run behind their tickets. A step whose picks fit one table launch
//! puts the missing ones on a stream of their own, so the wait starts at once and not after the
//! resident ones. A tile runs expert by expert in pool batches, and where the pool has room for
//! two, the next batch loads while this one computes.
//!
//! **The sum does not see residency.** Every pick's output goes to its rank slot and one fold adds
//! them in rank order, so a row's bits are the same whatever the pool held.
//!
//! **Raw slots or records.** Over a packed copy the pool's slots hold compressed records
//! ([`Held::Records`]). A table launch multiplies straight from them; a tile's kernel reads raw
//! matrices, so each expert's record is first unpacked into the one scratch slot. The schedule and
//! the bits are the same.
//!
//! **Before the router.** [`MoeScratch::score`] and [`MoeScratch::read_ahead`] are the first half of
//! a pass over rows that only stand for its input. They start reads and publish nothing.
//!
//! **Why no slot is evicted under a launch.** The launches that read a pool slot are the table's,
//! a tile's over a raw slot, and the unpack of a record, which stands for all the launches of its
//! tile. The pool overwrites a slot only for a submit, and at every submit here all earlier
//! launches that read an evictable slot have retired:
//! - the first submit of a pass, and the reads ahead of it, follow [`RouterTap::wait`]. The tap's signal is on the null
//!   stream behind the previous pass's fold, and that fold waited for the missing picks' stream;
//! - a later batch of a tile is submitted either after a join of the whole device, or while the
//!   current batch is held. A held expert may still MOVE. Its reads have landed by then (joined),
//!   the launches that already read its old slot are on the null stream, where the move is queued
//!   behind them, and the launches still to come take the new slot from `reslot`.
//!
//! **Why the unpack slot is never stale or torn.** Only a tile uses it, and the unpack, its
//! expert's launches and the next expert's unpack are all on the null stream in that order. The
//! missing picks' stream never touches it, and no submit writes it: it is scratch, not a pool slot.

use super::{Held, MLP_ROWS, MoeExtents, Routes, TABLE_PICKS, place};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::glm53::geometry::{Dims, FP8_BLOCK};
use crate::glm53::pin::{expert_mlp, expert_record};
use crate::glm53::weights::MoePin;
use crate::moe_shared::SharedMlp;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::moe_table::decode::{RankFold, RouterTap, TableExpert, TableRun, TapShape};
use crate::moe_table::tile::ExpertTile;
use crate::moe_table::{ExpertRows, group_by_expert};
use crate::resident::{Fp8Mlp, Shape, bproj_rows};
use crate::routed::{ExpertSlot, MAX_BATCH, ResolvedBatch, RoutedPool, slot_at};
use crate::v4::engine::Fp8Bf16Gemv;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::quant::ExpertArith;
use rivoli_backend::gpustream::{HipStream, Timeline, stream_signal};
use rivoli_backend::hip::{
    FP8_TABLE_MAX, PinnedHostBuf, device_sync, launch_moe_scatter_rows, memcpy_dtod_async,
};
use rivoli_backend::{NULL_STREAM, block_on};
use rivoli_core::routing::extend_union;

const _: () = assert!(TABLE_PICKS <= MAX_BATCH && 2 * TABLE_PICKS <= FP8_TABLE_MAX);

/// The rows of one pass: `x`, `[n][hidden]`, is only read; `out`, `[n][hidden]`, only written.
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *const f32,
    pub n: usize,
    pub out: *mut f32,
}

/// The missing picks' stream, and the counter the null stream waits on for them.
struct MissLane {
    stream: HipStream,
    done: Timeline,
    ticket: u64,
}

/// The buffers of the feed-forward half, one set for every layer.
pub struct MoeScratch {
    d: Dims,
    arith: ExpertArith,
    xq: DeviceBuf,
    logits: DeviceBuf,
    shared: DeviceBuf,
    ranks: DeviceBuf,
    gathered: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
    table_inner: DeviceBuf,
    down: DeviceBuf,
    /// Over a pool of records, the raw slot a tile's expert is unpacked into; `None` over raw slots.
    unpacked: Option<DeviceBuf>,
    tap: RouterTap,
    /// `(row, rank)` u32 pairs the movers read, rewritten once per pass after the tap has landed.
    pairs: PinnedHostBuf,
    miss: MissLane,
    routes: Routes,
    groups: Vec<ExpertRows>,
    now: ResolvedBatch,
    /// The batch that loads while `now` computes.
    next: ResolvedBatch,
}

/// The pool a layer's experts come from.
struct Source<'a> {
    pool: &'a mut RoutedPool,
    layer: usize,
}

/// One pool batch of a tile: its experts, and each one's run of the pinned pairs.
#[derive(Clone, Copy)]
struct Batch<'a> {
    experts: &'a [usize],
    pairs: &'a [std::ops::Range<usize>],
}

impl MoeScratch {
    /// The buffers over a pool whose slots hold `held`.
    pub fn new(d: &Dims, held: Held) -> Result<Self> {
        let e = MoeExtents::new(d, held);
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let picks = d.rows * d.moe.top_k;
        Ok(Self {
            d: *d,
            arith: ExpertArith::AmaxClamped {
                limit: d.swiglu_limit,
            },
            xq: f32s(e.xq)?,
            logits: f32s(e.logits)?,
            shared: f32s(e.shared)?,
            ranks: f32s(e.ranks)?,
            gathered: f32s(e.gathered)?,
            gate: f32s(e.inner)?,
            up: f32s(e.inner)?,
            table_inner: f32s(e.table_inner)?,
            down: f32s(e.down)?,
            unpacked: match held {
                Held::Raw => None,
                Held::Records => Some(f32s(e.unpacked)?),
            },
            tap: RouterTap::new(TapShape {
                logits: e.logits,
                // One row for every layer: a pass publishes after its tap has landed, when the
                // fold that read the last weights has retired.
                layers: 1,
                weights: picks,
            })?,
            pairs: PinnedHostBuf::new(picks * size_of::<[u32; 2]>())?,
            miss: MissLane {
                stream: HipStream::miss()?,
                done: Timeline::new()?,
                ticket: 0,
            },
            routes: Routes::new(d.moe),
            groups: vec![Vec::new(); d.moe.experts],
            now: ResolvedBatch::default(),
            next: ResolvedBatch::default(),
        })
    }

    /// Device bytes held, what [`MoeExtents::bytes`] computes.
    pub fn device_bytes(&self) -> usize {
        let rows = [&self.xq, &self.logits, &self.shared, &self.ranks];
        let tiles = [&self.gathered, &self.gate, &self.up, &self.table_inner];
        let all = rows.into_iter().chain(tiles).chain([&self.down]);
        let all = all.chain(&self.unpacked);
        all.map(DeviceBuf::len).sum()
    }

    /// A dense layer's mlp.
    ///
    /// # Safety
    /// `rows` names live device memory of its shapes, `out` apart from `x`, and `w` is resident,
    /// all until the null stream has run this.
    pub unsafe fn dense(&mut self, w: Fp8Mlp, rows: Rows) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe {
            self.quantise(rows)?;
            self.mlp(w, rows.n, rows.out)
        }
    }

    /// The routed mixture of `layer`: the shared expert plus every row's picks.
    ///
    /// # Safety
    /// [`Self::dense`]'s for `rows` and `pin`; `pool` holds this model's experts, and only this
    /// function launches on its slots.
    ///
    /// A pool that does not hold what the scratch was built for is refused.
    pub unsafe fn forward(
        &mut self,
        (pin, layer): (&MoePin, usize),
        pool: &mut RoutedPool,
        rows: Rows,
    ) -> Result<()> {
        ensure!(
            pool.is_fused_rans() == self.unpacked.is_some(),
            "the pool and the scratch disagree on whether a slot holds a record"
        );
        let n = rows.n;
        let mut src = Source { pool, layer };
        // SAFETY: the caller's contract, and buffers of `d.rows >= n` rows (`quantise` checks). The
        // router reads `x` itself; what the experts read is a copy.
        unsafe {
            self.quantise(rows)?;
            self.score(pin, rows)?;
            let shared = self.shared.ptr_mut().cast();
            self.mlp(pin.shared, n, shared)?;
        }
        self.route(&pin.bias, &mut src, n)?;
        let weights = self.tap.publish(0, &self.routes.weights);
        let mut union = Vec::with_capacity(TABLE_PICKS);
        if self.routes.experts.len() <= TABLE_PICKS {
            extend_union(&mut union, self.routes.experts.iter().copied());
        }
        // SAFETY: as above; `ranks` is whichever buffer now holds every pick at its rank.
        unsafe {
            let one_table = (1..=src.pool.max_batch()).contains(&union.len());
            let ranks = match (one_table, &self.unpacked) {
                (false, _) => self.tile(&mut src)?,
                (true, None) => self.table((&mut src, &union), expert_mlp)?,
                (true, Some(_)) => self.table((&mut src, &union), expert_record)?,
            };
            let fold = RankFold {
                shared: self.shared.ptr().cast(),
                ranks,
                weights,
                out: rows.out,
            };
            fold.launch(n, (self.d.hidden, self.d.moe.top_k))
        }
    }

    /// Queue the router over `rows.x` and the copy of its logits to the host.
    ///
    /// # Safety
    /// `rows.x` heads `rows.n <= d.rows` live rows and the router is resident, until the null
    /// stream has run this; the logits before have been read.
    pub unsafe fn score(&mut self, pin: &MoePin, rows: Rows) -> Result<()> {
        let logits = self.logits.ptr_mut();
        let read = rows.n * self.d.moe.experts * size_of::<f32>();
        // SAFETY: the caller's contract; `logits` holds `d.rows` rows.
        unsafe {
            bproj_rows(rows.x.cast(), pin.router, logits, rows.n)?;
            self.tap.fetch(logits.cast_const(), read)
        }
    }

    /// Start reads for the experts that lead the `n` rows last [scored](Self::score) and are not
    /// resident.
    pub fn read_ahead(
        &mut self,
        (pin, layer): (&MoePin, usize),
        pool: &mut RoutedPool,
        n: usize,
    ) -> Result<()> {
        let row = self.d.moe.experts * size_of::<f32>();
        let mut guess = Vec::with_capacity(TABLE_PICKS);
        for logits in self.tap.wait()?.chunks_exact(row).take(n) {
            extend_union(&mut guess, self.routes.lead(logits, &pin.bias)?);
        }
        pool.read_ahead(layer, &guess)
    }

    /// `xq`, the rows every fp8 matrix reads: a copy of `x`, rounded to bf16 and quantised.
    ///
    /// # Safety
    /// [`Self::dense`]'s.
    unsafe fn quantise(&mut self, rows: Rows) -> Result<()> {
        let (n, hidden) = (rows.n, self.d.hidden);
        ensure!(
            (1..=self.d.rows).contains(&n),
            "a pass of {n} rows outside 1..={}",
            self.d.rows
        );
        let buf = self.xq.ptr_mut();
        let copy = DeviceRows {
            buf,
            shape: Shape {
                i_dim: hidden,
                nrow: n,
            },
            block: FP8_BLOCK,
            stream: NULL_STREAM,
        };
        // SAFETY: `xq` holds `d.rows >= n` rows; `x` is the caller's.
        unsafe {
            memcpy_dtod_async(
                buf,
                rows.x.cast(),
                n * hidden * size_of::<f32>(),
                NULL_STREAM,
            )?;
            expert_quantise(self.arith, copy)
        }
    }

    /// A resident mlp over the first `n` rows of `xq`.
    ///
    /// # Safety
    /// `w` is resident and `out` holds `n` live rows, until the null stream has run this.
    unsafe fn mlp(&mut self, w: Fp8Mlp, n: usize, out: *mut f32) -> Result<()> {
        let hidden = self.d.hidden;
        ensure!(
            MLP_ROWS.min(n) * w.gate.o_dim * size_of::<f32>() <= self.gate.len(),
            "an mlp {} wide over the scratch's width",
            w.gate.o_dim
        );
        for t in (0..n).step_by(MLP_ROWS) {
            let x = self.xq.ptr().cast::<f32>().wrapping_add(t * hidden);
            let call = SharedMlp {
                from_xq: Fp8Bf16Gemv::on_null(x, (MLP_ROWS.min(n - t), hidden), FP8_BLOCK),
                inter: w.gate.o_dim,
                arith: self.arith,
                g: self.gate.ptr_mut().cast(),
                u: self.up.ptr_mut().cast(),
                out: out.wrapping_add(t * hidden),
            };
            // SAFETY: rows `t..` of `xq` and `out`; `gate` and `up` hold `MLP_ROWS` of the wider
            // inner width, and one stream orders their reuse.
            unsafe { call.run(w)? };
        }
        Ok(())
    }

    /// Wait for the router and route every row.
    fn route(&mut self, bias: &[f32], src: &mut Source<'_>, n: usize) -> Result<()> {
        let row = self.d.moe.experts * size_of::<f32>();
        self.routes.clear();
        for logits in self.tap.wait()?.chunks_exact(row).take(n) {
            self.routes
                .push(logits, bias)
                .with_context(|| format!("layer {}", src.layer))?;
            src.pool.record_candidates(self.routes.choice());
        }
        Ok(())
    }

    /// Write `pairs` from pair `at` on and return where the device reads them.
    fn publish_pairs(&mut self, at: usize, pairs: &[(u32, u32)]) -> *const u32 {
        let at = at * size_of::<[u32; 2]>();
        let bytes = as_le_bytes(pairs);
        self.pairs.as_mut_slice()[at..][..bytes.len()].copy_from_slice(bytes);
        self.pairs.ptr().wrapping_add(at).cast()
    }

    /// Every pick as one of two table launches: the resident ones on the null stream at once, the
    /// missing ones on their own stream behind their tickets. `read` is a slot as its launches take
    /// it, between `hidden` and `inter`. Returns the picks at their ranks.
    ///
    /// # Safety
    /// `xq` is quantised and has landed; no launch still reads a slot the submit may evict (module
    /// header).
    unsafe fn table<E: TableExpert>(
        &mut self,
        (src, union): (&mut Source<'_>, &[usize]),
        read: fn(ExpertSlot, usize, usize) -> E,
    ) -> Result<*const f32> {
        let (hidden, top_k) = (self.d.hidden, self.d.moe.top_k);
        let batch = (src.layer, union, &[][..]);
        src.pool.submit_batch(batch, self.routes.choice(), &mut self.now)?;
        let picks = &self.routes.experts;
        let at: Vec<usize> = (picks.iter())
            .filter_map(|e| union.iter().position(|u| u == e))
            .collect();
        let resident = |&i: &usize| self.now.tickets[at[i]].is_resident();
        let (hits, misses): (Vec<usize>, Vec<usize>) = (0..at.len()).partition(resident);
        let x = |i: usize| (self.xq.ptr().cast::<f32>()).wrapping_add(i / top_k * hidden);
        let inter = self.d.moe.inter;
        let expert = |&i: &usize| (read(self.now.slots[at[i]], hidden, inter), x(i));
        let [on_hand, late] = [&hits, &misses].map(|s| s.iter().map(expert).collect::<Vec<_>>());
        let n_hits = hits.len();
        // SAFETY: the picks are at most `TABLE_PICKS`, so both runs lie in the two buffers and
        // apart; every missing pick's ticket is waited on before its launch.
        unsafe {
            self.table_run(&on_hand, 0, NULL_STREAM)?;
            if misses.is_empty() {
                // Launch order is rank order.
                return Ok(self.down.ptr().cast());
            }
            for &t in self.now.tickets.iter().filter(|t| !t.is_resident()) {
                src.pool.wait_on(t, self.miss.stream.raw())?;
            }
            self.table_run(&late, n_hits, self.miss.stream.raw())?;
            self.join_misses()?;
            let order = hits.iter().chain(&misses);
            let pairs: Vec<_> = order.map(|&i| place(i, top_k)).collect();
            let at = self.publish_pairs(0, &pairs);
            let (down, ranks) = (self.down.ptr().cast(), self.ranks.ptr_mut().cast());
            launch_moe_scatter_rows(down, ranks, at, pairs.len(), hidden, top_k, NULL_STREAM)?;
        }
        Ok(self.ranks.ptr().cast())
    }

    /// `experts` as one table launch on `stream`, writing rows `at..` of the table's buffers.
    ///
    /// # Safety
    /// [`TableRun::launch`]'s, with `at + experts.len() <= TABLE_PICKS`.
    unsafe fn table_run<E: TableExpert>(
        &mut self,
        experts: &[(E, *const f32)],
        at: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let row = size_of::<f32>();
        let run = TableRun {
            experts,
            gate_up: (self.table_inner.ptr_mut()).wrapping_add(2 * at * self.d.moe.inter * row),
            down: (self.down.ptr_mut()).wrapping_add(at * self.d.hidden * row),
            stream,
        };
        // SAFETY: the caller's contract.
        unsafe { run.launch(self.arith) }
    }

    /// Hold the null stream until the missing picks' launches have run.
    fn join_misses(&mut self) -> Result<()> {
        let m = &mut self.miss;
        m.ticket += 1;
        m.done.signal(m.stream.raw(), m.ticket)?;
        m.done.wait(NULL_STREAM, m.ticket)
    }

    /// Every pick expert by expert, in pool batches. Returns the picks at their ranks.
    ///
    /// # Safety
    /// [`Self::table`]'s.
    unsafe fn tile(&mut self, src: &mut Source<'_>) -> Result<*const f32> {
        let ids = self.routes.experts.iter().map(|&e| e as i32);
        group_by_expert(ids, self.d.moe.top_k, &mut self.groups)?;
        let (experts, pairs) = self.publish_groups();
        let size = src.pool.max_batch().max(1);
        let ahead = src.pool.holds_two(size);
        let batches: Vec<Batch<'_>> = (experts.chunks(size).zip(pairs.chunks(size)))
            .map(|(experts, pairs)| Batch { experts, pairs })
            .collect();
        for (i, batch) in batches.iter().enumerate() {
            let next = batches.get(i + 1);
            if i == 0 || !ahead {
                let batch = (src.layer, batch.experts, &[][..]);
                src.pool.submit_batch(batch, self.routes.choice(), &mut self.now)?;
            }
            // SAFETY: this function's contract, and `now` is `batch`.
            unsafe { self.batch(src, *batch, next.filter(|_| ahead))? };
            if next.is_some() {
                // The next submit may evict this batch.
                device_sync()?;
            }
        }
        Ok(self.ranks.ptr().cast())
    }

    /// Pin every group's pairs back to back: the experts picked, and each one's run of pairs.
    fn publish_groups(&mut self) -> (Vec<usize>, Vec<std::ops::Range<usize>>) {
        let groups = std::mem::take(&mut self.groups);
        let (mut at, mut out) = (0, (Vec::new(), Vec::new()));
        for (e, pairs) in groups.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            self.publish_pairs(at, pairs);
            out.0.push(e);
            out.1.push(at..at + pairs.len());
            at += pairs.len();
        }
        self.groups = groups;
        out
    }

    /// Submit the batch after `now`, which has landed first: the pool may move a resident expert,
    /// and must not move one whose read is still in flight.
    fn fetch_ahead(
        &mut self,
        src: &mut Source<'_>,
        (next, now): (&[usize], &[usize]),
    ) -> Result<()> {
        let lane = self.miss.stream.raw();
        for &t in &self.now.tickets {
            src.pool.wait_on(t, lane)?;
        }
        block_on(stream_signal(lane)?);
        let batch = (src.layer, next, now);
        src.pool.submit_batch(batch, self.routes.choice(), &mut self.next)?;
        src.pool.reslot(src.layer, now, &mut self.now.slots)
    }

    /// Compute `batch`, which is `now` resolved, and load `next`, which is `now` on return: the
    /// resident experts first, then the submit of `next`, then the missing ones.
    ///
    /// # Safety
    /// [`Self::table`]'s, and the null stream has run every launch of the batches before.
    unsafe fn batch(
        &mut self,
        src: &mut Source<'_>,
        batch: Batch<'_>,
        next: Option<&Batch<'_>>,
    ) -> Result<()> {
        // SAFETY: the resident experts' slots are theirs until the next submit, which holds them;
        // the missing ones wait for their tickets, at the slots they last moved to.
        unsafe {
            self.experts(src, batch, true)?;
            let Some(next) = next else {
                return self.experts(src, batch, false);
            };
            self.fetch_ahead(src, (next.experts, batch.experts))?;
            self.experts(src, batch, false)?;
        }
        std::mem::swap(&mut self.now, &mut self.next);
        Ok(())
    }

    /// The experts of `batch` that were resident when it was submitted, or the ones that were not.
    ///
    /// # Safety
    /// `now` is `batch` resolved, and its slots stay until the null stream has run this.
    unsafe fn experts(&mut self, src: &Source<'_>, batch: Batch<'_>, resident: bool) -> Result<()> {
        for (i, pairs) in batch.pairs.iter().enumerate() {
            let ticket = self.now.tickets[i];
            if ticket.is_resident() != resident {
                continue;
            }
            src.pool.wait_on(ticket, NULL_STREAM)?;
            // SAFETY: the caller's contract; the ticket's wait is queued.
            let w = unsafe { self.raw(self.now.slots[i])? };
            for at in pairs.clone().step_by(MLP_ROWS) {
                // SAFETY: the caller's contract; at most `MLP_ROWS` pairs from `at`.
                unsafe { self.expert(w, at, MLP_ROWS.min(pairs.end - at))? };
            }
        }
        Ok(())
    }

    /// The expert in `slot` as the matrices a tile reads: the slot's own, or its record unpacked
    /// into the scratch slot, where it stays until the next call.
    ///
    /// # Safety
    /// `slot` stays until the null stream has run this, behind its bytes' landing.
    unsafe fn raw(&mut self, slot: ExpertSlot) -> Result<Fp8Mlp> {
        let (hidden, inter) = (self.d.hidden, self.d.moe.inter);
        let Some(to) = &mut self.unpacked else {
            return Ok(expert_mlp(slot, hidden, inter));
        };
        let (to, runs) = (to.ptr_mut(), RoutedFmt::Fp8.slot_offsets(hidden, inter));
        // SAFETY: the scratch slot is a raw slot of this format, so every run lies inside it.
        unsafe {
            expert_record(slot, hidden, inter).unpack(to, runs)?;
            Ok(expert_mlp(slot_at(to, &runs), hidden, inter))
        }
    }

    /// One expert over the `n` pairs from `at`, each output to its rank slot.
    ///
    /// # Safety
    /// `w` stays until the null stream has run this, and `n <= MLP_ROWS`.
    unsafe fn expert(&mut self, w: Fp8Mlp, at: usize, n: usize) -> Result<()> {
        let tile = ExpertTile {
            x: self.xq.ptr().cast(),
            pairs: self.pairs.ptr().cast::<u32>().wrapping_add(2 * at),
            sel_x: self.gathered.ptr_mut().cast(),
            gate: self.gate.ptr_mut().cast(),
            up: self.up.ptr_mut().cast(),
            down: self.down.ptr_mut().cast(),
            ranks: self.ranks.ptr_mut().cast(),
            hidden: self.d.hidden,
            top_k: self.d.moe.top_k,
        };
        // SAFETY: every buffer holds `MLP_ROWS` rows of its width, and the null stream orders
        // their reuse.
        unsafe {
            tile.gather(n)?;
            tile.run(self.arith, w, n)
        }
    }
}
