//! The routed-MoE machinery both `.f4` arms run: router, streamed experts, shared expert.
//!
//! V4 and V4.1 differ in four numbers (384/6 against 256/6, `moe_inter` 2304 against 2048,
//! fp8 block 32 against 128) and in whether a hash-router branch exists — and in nothing
//! else on this path. The launch sequence, the ticket protocol, the launch-order staging and
//! the accumulator drain are one algorithm, so they live here once and each arm supplies a
//! [`MoeIo`]: its gate weight's dtype, its bias (and optional hash row), its shared expert
//! and the three buffers the per-token loop reads and writes.
//!
//! **Why this module exists at all.** Writing the second copy is what `build.rs`'s
//! duplication gate refused; the alternative it forces — a shared body with per-arm inputs —
//! is also the one that keeps a fix to the ticket protocol from landing in one arm only.

use crate::device::{DeviceBuf, as_le_bytes};
use crate::resident::Fp8Mlp;
use crate::routed::{ResolvedBatch, RoutedPool, Selection};
use crate::secondary_moe::{SecondaryMoETier, TierDispatch, TierKernel, TierWeights};
use crate::v4::engine::Fp8Bf16Gemv;
use anyhow::{Result, ensure};
use rivoli_backend::gpustream::{HipStream, stream_signal};
use rivoli_backend::{
    ExpertDescF4, NULL_STREAM, block_on, device_sync, launch_act_quant_f8,
    launch_act_quant_f8_prefix, launch_gemv_f32, launch_moe_acc_drain, launch_moe_expert_range_f4,
    launch_moe_expert_range_f4_batch, launch_swiglu_clamped_bf16,
};
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScratch, route_into};

mod prefill;

/// The routed-expert accumulator's rows: one per producer stream (compute, miss) plus the
/// optional second device's.
pub(crate) const MOE_ACC_ROWS: usize = crate::secondary_moe::MOE_ACC_ROWS;

/// The widest token-row batch one routed-expert launch takes:
/// [`launch_moe_expert_range_f4_batch`]'s `nrow` ceiling. It is also the multiplier the
/// per-launch scratch (`moe_h`, `wexpert`, `descs`, and each producer block of `moe_acc`)
/// is sized by, so a full chunk never reallocates.
///
/// **6 was measured and lost (2026-12-08).** A DSpark verify is `cur` + up to 5 drafts, so at 4
/// its rows 4..6 run as a second chunk with its own miss wave. An `R = 6` pair
/// (`/var/cache/rivoli/scratch/resume-ab/r6-one-wave.patch`, oracle bit-identical, red-proofed)
/// made that one wave, and decode got 1-2% SLOWER at 256 tokens, ids unchanged (code
/// 7.77/7.82 vs 7.88/7.88 tok/s, default 10.01/9.86 vs 10.04/10.25): an m = 6 layer averages
/// ~1 miss, so the second wave seldom waited on a read, and the 6-row forward cost 7.65 ms
/// against 7.12 for 4 + 2. Do not size the POOL batch from this either: see `RoutedPool::new`'s
/// ring.
pub(crate) const MOE_BATCH_ROWS: usize = 4;

/// The widest expert union one batched dispatch carries: `top_k` picks on each of
/// [`MOE_BATCH_ROWS`] rows, capped by the table (a deduplicated union cannot exceed it).
fn max_experts(d: &MoeDims) -> usize {
    (d.top_k * MOE_BATCH_ROWS).min(d.n_experts)
}

/// The numbers one arm's MoE loop needs that are not per-call.
#[derive(Clone, Copy)]
pub(crate) struct MoeDims {
    pub dim: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub limit: f32,
    pub route_scale: f32,
    pub max_m: usize,
    pub rows: usize,
    /// The arm's fp8 activation block: 128 on V4, 32 on V4.1.
    pub fp8_block: usize,
}

/// The router's weight pointer (`[n_routed_experts, dim]` f32 on both V4 and V4.1).
#[derive(Clone, Copy)]
pub(crate) enum GateWeight {
    F32(*const f32),
}

impl GateWeight {
    /// `nrow` router rows (`1` or `2`): `out = x · wᵀ`.
    ///
    /// # Safety
    /// `x` holds `nrow · d.dim` f32, `out` holds `nrow · d.n_experts` f32, and the weight is a
    /// resident f32 placement; `d.dim % 4 == 0`; none aliases another and all outlive `NULL_STREAM`.
    unsafe fn rows(self, (x, out): (*const f32, *mut f32), d: &MoeDims, nrow: usize) -> Result<()> {
        let GateWeight::F32(w) = self;
        // SAFETY: forwarded verbatim from this function's own contract.
        unsafe { launch_gemv_f32(x, w, d.n_experts, d.dim, nrow, out, NULL_STREAM) }
    }
}

/// The three per-token scratch pointers the routed path reads and writes. Bundled so the
/// caller can hand a borrow of its pin and a mutable borrow of its pool in the same call.
#[derive(Clone, Copy)]
pub(crate) struct MoeBufs {
    pub xw: *const f32,
    pub xq: *mut f32,
    pub sub: *mut f32,
}

impl MoeBufs {
    /// Bind the engine's three scratch buffers — the only place their pointers are taken.
    pub(crate) fn of(xw: &DeviceBuf, xq: &mut DeviceBuf, sub: &mut DeviceBuf) -> Self {
        Self {
            xw: xw.ptr().cast(),
            xq: xq.ptr_mut().cast(),
            sub: sub.ptr_mut().cast(),
        }
    }
}

/// This layer's router inputs: the gate dtype, the selection bias, the hash table (null when
/// the layer scores) and the resident shared expert.
#[derive(Clone, Copy)]
pub(crate) struct MoeArm {
    pub gate: GateWeight,
    pub bias: *const f32,
    /// The hash layer's `tid2eid` row base for this token, or null when the layer scores.
    pub hash: *const u32,
    pub shared: Fp8Mlp,
}

/// One call's per-layer inputs.
#[derive(Clone, Copy)]
pub(crate) struct MoeIo<'a> {
    pub layer: usize,
    pub gate: GateWeight,
    pub bias: *const f32,
    pub hash: *const u32,
    pub tokens: &'a [u32],
    pub shared: Fp8Mlp,
    pub xw: *const f32,
    pub xq: *mut f32,
    pub sub: *mut f32,
    pub m: usize,
}

impl<'a> MoeIo<'a> {
    /// One layer's inputs: the arm's router and shared expert, over the engine's scratch.
    pub(crate) fn new(layer: usize, tokens: &'a [u32], bufs: MoeBufs, arm: MoeArm) -> Self {
        Self {
            layer,
            gate: arm.gate,
            bias: arm.bias,
            hash: arm.hash,
            tokens,
            shared: arm.shared,
            xw: bufs.xw,
            xq: bufs.xq,
            sub: bufs.sub,
            m: tokens.len(),
        }
    }
}

/// The `(first row, resident count, row count)` a range launch needs, bundled for the
/// arity gate.
#[derive(Clone, Copy)]
struct RangeArgs {
    t0: usize,
    n_res: usize,
    nrow: usize,
}

/// One descriptor range's operands.
#[derive(Clone, Copy)]
struct RangeCall<'a> {
    d: &'a MoeDims,
    x: *const f32,
    e_start: usize,
    e_count: usize,
    n_desc: usize,
    nrow: usize,
    acc: *mut u64,
    stream: *mut std::ffi::c_void,
}

/// One row's share of the per-layer loop: which row, how many the shared expert takes, and
/// the optional second device's tier.
struct RowCall<'a> {
    t: usize,
    shared_rows: Option<usize>,
    sec: Option<&'a mut SecondaryMoETier>,
}

/// One row's shared inputs: the pool it draws experts from, this call's io, and the arm's
/// numbers. Bundled so every per-row helper takes the same three and no more.
struct RowScope<'a, 'b> {
    pool: &'a mut RoutedPool,
    io: &'b MoeIo<'b>,
    d: &'b MoeDims,
}

/// One batched chunk of the per-layer row loop: its first row, its row count, and the
/// rows the shared expert takes when it rides along (only the first chunk's).
#[derive(Clone, Copy)]
struct BatchChunk {
    t0: usize,
    r: usize,
    shared_rows: Option<usize>,
}

/// Everything the routed path owns between tokens.
pub(crate) struct MoeState {
    /// The arm's numbers, resolved once at construction.
    pub(crate) dims: MoeDims,
    pub gate_logits: DeviceBuf,
    pub gl_host: Vec<u8>,
    pub scores: Vec<f32>,
    pub choice: Vec<f32>,
    /// `n_experts` zeros, for a hash layer's bias-free routing call.
    pub zero_bias: Vec<f32>,
    pub sel: Vec<usize>,
    pub pri_sel: Vec<usize>,
    /// The batched path's deduplicated union of a chunk's picks, in first-seen order — and
    /// the single-row path's copy of `pri_sel`, so one stage reads one list.
    pub union_sel: Vec<usize>,
    /// Membership test for [`Self::union_sel`], one flag per expert id.
    pub seen: Vec<bool>,
    /// Per-row routing weights over ABSOLUTE expert ids: row `t`'s weight for expert `e` is
    /// `wexpert_rows[t * n_experts + e]`. Row 0 is also the single-row path's.
    pub wexpert_rows: Vec<f32>,
    pub wexpert_launch: Vec<f32>,
    pub wexpert: DeviceBuf,
    pub descs_host: Vec<ExpertDescF4>,
    pub descs: DeviceBuf,
    pub resolved: ResolvedBatch,
    pub moe_acc: DeviceBuf,
    pub moe_h: DeviceBuf,
    pub sh_g: DeviceBuf,
    pub sh_u: DeviceBuf,
    pub compute_stream: HipStream,
    pub miss_stream: HipStream,
    pub shared_stream: HipStream,
    /// Host time JOIN 2 spent on the miss stream after the compute stream retired, since the
    /// last [`Phases::shift_to_fetch_wait`](crate::telemetry::Phases::shift_to_fetch_wait).
    pub fetch_wait: std::time::Duration,
    /// The grouped prefill path's scratch, built the first time a layer takes it.
    group: Option<prefill::GroupBufs>,
}

impl MoeState {
    pub(crate) fn new(d: MoeDims) -> Result<Self> {
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let max_experts = max_experts(&d);
        Ok(Self {
            dims: d,
            gate_logits: f32s(d.max_m * d.n_experts)?,
            gl_host: Vec::new(),
            scores: vec![0.0; d.n_experts],
            choice: vec![0.0; d.n_experts],
            zero_bias: vec![0.0; d.n_experts],
            sel: Vec::with_capacity(d.top_k),
            pri_sel: Vec::with_capacity(d.top_k),
            union_sel: Vec::with_capacity(max_experts),
            seen: vec![false; d.n_experts],
            wexpert_rows: vec![0.0; MOE_BATCH_ROWS * d.n_experts],
            wexpert_launch: vec![0.0; max_experts * MOE_BATCH_ROWS],
            wexpert: f32s(max_experts * MOE_BATCH_ROWS)?,
            descs_host: vec![ExpertDescF4::null(); max_experts],
            descs: DeviceBuf::new(max_experts * size_of::<ExpertDescF4>())?,
            resolved: ResolvedBatch::default(),
            moe_acc: DeviceBuf::new(MOE_ACC_ROWS * MOE_BATCH_ROWS * d.dim * size_of::<u64>())?,
            moe_h: f32s(max_experts * MOE_BATCH_ROWS * d.inter)?,
            sh_g: f32s(d.max_m * d.inter)?,
            sh_u: f32s(d.max_m * d.inter)?,
            compute_stream: HipStream::compute()?,
            miss_stream: HipStream::miss()?,
            shared_stream: HipStream::shared()?,
            fetch_wait: std::time::Duration::ZERO,
            group: None,
        })
    }

    /// Clear the accumulator. `hipMalloc` does not zero it, and the drain resets it only as
    /// it converts — so the FIRST use's garbage would add to layer 0's first token.
    pub(crate) fn reset(&mut self, dim: usize) -> Result<()> {
        // SAFETY: the first `MOE_ACC_ROWS * dim` u64 of `moe_acc` were allocated in `new`;
        // nothing is in flight between sequences. The batched path zeroes its own blocks
        // before every launch, so only the single-row path's lanes need this.
        unsafe {
            rivoli_backend::fill_u32(
                self.moe_acc.ptr_mut(),
                0,
                MOE_ACC_ROWS * dim * size_of::<u64>(),
            )
        }
    }

    /// `MoE.forward` over `io.m` rows.
    ///
    /// The router and the shared expert run ONCE over all `io.m` rows. The routed experts
    /// run either per row — decode, or any call with a second-device tier — or in chunks of
    /// up to [`MOE_BATCH_ROWS`] rows that share one read of each expert's weights, which is
    /// the speculative verify's shape. A one-row tail takes the single-row launch unchanged.
    pub(crate) fn forward(
        &mut self,
        pool: &mut RoutedPool,
        io: &MoeIo<'_>,
        sec: Option<&mut SecondaryMoETier>,
    ) -> Result<()> {
        if io.m >= prefill::GROUPED_MIN_ROWS && sec.is_none() {
            return self.forward_grouped(pool, io);
        }
        let d = self.dims;
        self.gate(&d, io)?;
        let mut sec = sec;
        if io.m == 1 || sec.is_some() {
            for t in 0..io.m {
                let mut scope = RowScope {
                    pool: &mut *pool,
                    io,
                    d: &d,
                };
                self.route_row(&mut scope, t)?;
                let shared_rows = (t == 0).then_some(io.m);
                let row = RowCall {
                    t,
                    shared_rows,
                    sec: sec.as_deref_mut(),
                };
                self.routed_experts(&mut scope, row)?;
            }
            return Ok(());
        }
        for t0 in (0..io.m).step_by(MOE_BATCH_ROWS) {
            let r = (io.m - t0).min(MOE_BATCH_ROWS);
            let mut scope = RowScope {
                d: &d,
                io,
                pool: &mut *pool,
            };
            if r == 1 {
                self.route_row(&mut scope, t0)?;
                let row = RowCall {
                    t: t0,
                    shared_rows: None,
                    sec: None,
                };
                self.routed_experts(&mut scope, row)?;
            } else {
                let chunk = BatchChunk {
                    t0,
                    r,
                    shared_rows: (t0 == 0).then_some(io.m),
                };
                self.routed_batch(&mut scope, chunk)?;
            }
        }
        Ok(())
    }

    /// The router GEMV and the activation quantization the experts (not the router) see.
    fn gate(&mut self, d: &MoeDims, io: &MoeIo<'_>) -> Result<()> {
        let (dim, n_experts) = (d.dim, d.n_experts);
        let logits = self.gate_logits.ptr_mut().cast::<f32>();
        let x = io.xw;
        let xq = io.xq;
        // SAFETY: `x`/`xq` are `m * dim`; `gate_logits` is `max_m * n_experts`; the gate
        // weight is a resident placement. Every launch is on the null stream.
        unsafe {
            let mut t = 0usize;
            while t < io.m {
                // 8 rows per weight read through a prefill; a verify's 2..=4 rows stay at
                // `R <= 2` (`gemv_f32_r8`'s note).
                let r = if io.m - t >= 8 { 8 } else { (io.m - t).min(2) };
                // The router reads the UNQUANTIZED activation.
                io.gate
                    .rows((x.add(t * dim), logits.add(t * n_experts)), d, r)?;
                t += r;
            }
            launch_act_quant_f8_prefix(x, xq, io.m, dim, dim, d.fp8_block, NULL_STREAM)?;
        }
        // The one blocking D2H on the per-layer path: routing is host math, and this is also
        // the join that proves attention and the gate retired before the expert streams read.
        self.gate_logits
            .copy_out_prefix(&mut self.gl_host, io.m * n_experts * size_of::<f32>())
    }

    /// One row's router step: the gate, then its weights in `wexpert_rows` row 0.
    fn route_row(&mut self, scope: &mut RowScope<'_, '_>, t: usize) -> Result<()> {
        self.select_row(scope.io, t)?;
        scope.pool.record_candidates(&self.choice);
        self.weigh_row(scope.d, scope.io.layer, 0)
    }

    /// `Gate.forward` for one row, on the host: fills [`Self::sel`].
    fn select_row(&mut self, io: &MoeIo<'_>, t: usize) -> Result<()> {
        let (k, n) = (self.dims.top_k, self.dims.n_experts);
        let logits = &self.gl_host[t * n * 4..(t + 1) * n * 4];
        // SAFETY: the caller's `bias` is `n_experts` f32 and `hash`, when non-null, is the
        // `top_k` row its pin range-checked at load.
        let bias = unsafe { std::slice::from_raw_parts(io.bias, n) };
        let hash = !io.hash.is_null();
        let policy = RoutePolicy {
            scoring: Scoring::SqrtSoftplus,
            top_k: k,
        };
        let scratch = RouteScratch {
            sel: &mut self.sel,
            choice: &mut self.choice,
            scores: &mut self.scores,
        };
        route_into(logits, bias, policy, scratch);
        if hash {
            let tok = io.tokens.get(t).copied().unwrap_or(0) as usize;
            // SAFETY: a hash layer's `tid2eid` was range-checked into a `[tokens, top_k]`
            // table at load, and `tok` is a real token of this step.
            let picks = unsafe { std::slice::from_raw_parts(io.hash.add(tok * k), k) };
            self.sel.clear();
            self.sel.extend(picks.iter().map(|&e| e as usize));
        }
        Ok(())
    }

    /// Renormalise the picked scores into `wexpert_rows` row `slot`, then scale.
    fn weigh_row(&mut self, d: &MoeDims, layer: usize, slot: usize) -> Result<()> {
        let sum: f32 = self.sel.iter().map(|&e| self.scores[e]).sum();
        ensure!(
            sum > 0.0 && sum.is_finite(),
            "layer {layer}: routing weights sum to {sum}"
        );
        let scale = d.route_scale / sum;
        let base = slot * d.n_experts;
        self.wexpert_rows[base..base + d.n_experts].fill(0.0);
        for &e in &self.sel {
            self.wexpert_rows[base + e] = self.scores[e] * scale;
        }
        Ok(())
    }

    /// The routed experts for one row, accumulated onto the sublayer buffer's row `t`.
    fn routed_experts(&mut self, scope: &mut RowScope<'_, '_>, row: RowCall<'_>) -> Result<()> {
        let RowCall {
            t,
            shared_rows,
            mut sec,
        } = row;
        let (d, io) = (scope.d, scope.io);
        self.pri_sel.clear();
        self.pri_sel.extend_from_slice(&self.sel);
        if let Some(sec) = sec.as_deref_mut() {
            self.split_secondary(scope, t, sec)?;
        }
        self.union_sel.clear();
        self.union_sel.extend_from_slice(&self.pri_sel);
        let n_res = self.dispatch(scope.pool, io.layer, d.rows)?;
        // JOIN 1: the `xq` the experts read, and the descriptor/weight tables, landed on the
        // null stream; the expert streams are non-blocking.
        device_sync()?;
        if let Some(rows) = shared_rows {
            self.shared_expert(d, io, rows)?;
        }
        let args = RangeArgs {
            t0: t,
            n_res,
            nrow: d.rows,
        };
        self.launch_ranges(scope, args)?;
        if let Some(sec) = sec {
            // SAFETY: `moe_acc` holds `MOE_ACC_ROWS * MOE_BATCH_ROWS * dim` u64 on the
            // primary, so the secondary's row 2 is inside it.
            unsafe { sec.merge_into(self.moe_acc.ptr_mut().cast::<u64>())? };
        }
        // SAFETY: `sub` row `t` is `dim` f32; `moe_acc` holds at least `MOE_ACC_ROWS * dim`
        // u64 and every contributing stream drained in `launch_ranges`.
        unsafe {
            launch_moe_acc_drain(
                io.sub.add(t * d.dim),
                self.moe_acc.ptr_mut().cast::<u64>(),
                d.dim,
                MOE_ACC_ROWS,
                1.0,
                NULL_STREAM,
            )
        }
    }

    /// One batched chunk of rows: route them all, then dispatch their deduplicated union in
    /// sub-batches of `<= d.top_k` experts so `pool.submit` never exceeds the pool's batch
    /// slots or staging arena, while still running every expert at `nrow = chunk.r`.
    fn routed_batch(&mut self, scope: &mut RowScope<'_, '_>, chunk: BatchChunk) -> Result<()> {
        self.batch_route(scope, chunk)?;
        let cap = scope.pool.max_batch().max(1);
        let all = std::mem::take(&mut self.union_sel);
        let mut first = true;
        for sub in all.chunks(cap) {
            self.union_sel.clear();
            self.union_sel.extend_from_slice(sub);
            let n_res = self.dispatch(scope.pool, scope.io.layer, chunk.r)?;
            let sub_chunk = BatchChunk {
                shared_rows: if first { chunk.shared_rows } else { None },
                ..chunk
            };
            first = false;
            self.batch_launch(scope, sub_chunk, n_res)?;
        }
        self.union_sel = all;
        Ok(())
    }
    /// Route every row of a chunk, unioning the picks and keeping each row's weights.
    fn batch_route(&mut self, scope: &mut RowScope<'_, '_>, chunk: BatchChunk) -> Result<()> {
        self.union_sel.clear();
        self.seen.fill(false);
        for row in 0..chunk.r {
            self.select_row(scope.io, chunk.t0 + row)?;
            scope.pool.record_candidates(&self.choice);
            self.weigh_row(scope.d, scope.io.layer, row)?;
            for &e in &self.sel {
                if !self.seen[e] {
                    self.seen[e] = true;
                    self.union_sel.push(e);
                }
            }
        }
        Ok(())
    }

    /// One chunk's expert dispatch: zero both producer blocks, join the router's
    /// quantization, launch the union's ranges at `nrow = r`, then drain each row.
    fn batch_launch(
        &mut self,
        scope: &mut RowScope<'_, '_>,
        chunk: BatchChunk,
        n_res: usize,
    ) -> Result<()> {
        let (d, io) = (scope.d, scope.io);
        let acc = self.moe_acc.ptr_mut().cast::<u64>();
        // SAFETY: `moe_acc` holds `MOE_ACC_ROWS * MOE_BATCH_ROWS * dim` u64, and the two
        // producer blocks this chunk uses are `2 * r` of them (`2 * 4 <= 3 * 4`).
        unsafe {
            rivoli_backend::fill_u32(acc.cast(), 0, 2 * chunk.r * d.dim * size_of::<u64>())?;
        }
        // JOIN 1: the `xq` the experts read, and the tables above, landed on the null stream.
        device_sync()?;
        if let Some(rows) = chunk.shared_rows {
            self.shared_expert(d, io, rows)?;
        }
        let args = RangeArgs {
            t0: chunk.t0,
            n_res,
            nrow: chunk.r,
        };
        self.launch_ranges(scope, args)?;
        self.drain_rows(io, chunk)
    }

    /// Drain each row's compute and miss blocks onto `io.sub`'s row — two `nrow = 1` drains
    /// per row, because the blocks are `r` rows apart rather than `MOE_ACC_ROWS` lanes.
    fn drain_rows(&mut self, io: &MoeIo<'_>, chunk: BatchChunk) -> Result<()> {
        let d = self.dims;
        let acc = self.moe_acc.ptr_mut().cast::<u64>();
        // SAFETY: the miss block starts `r` rows into `moe_acc`, which holds
        // `MOE_ACC_ROWS * MOE_BATCH_ROWS` of them.
        let acc_miss = unsafe { acc.add(chunk.r * d.dim) };
        for t in 0..chunk.r {
            // SAFETY: `sub` row `t0 + t` is `dim` f32; both blocks hold `r * dim` u64 and
            // every contributing stream drained in `launch_ranges`.
            unsafe {
                let out = io.sub.add((chunk.t0 + t) * d.dim);
                launch_moe_acc_drain(out, acc.add(t * d.dim), d.dim, 1, 1.0, NULL_STREAM)?;
                launch_moe_acc_drain(out, acc_miss.add(t * d.dim), d.dim, 1, 1.0, NULL_STREAM)?;
            }
        }
        Ok(())
    }

    /// Hand the second device's experts to its tier and keep the rest for the pool.
    fn split_secondary(
        &mut self,
        scope: &RowScope<'_, '_>,
        t: usize,
        sec: &mut SecondaryMoETier,
    ) -> Result<()> {
        let (d, io) = (scope.d, scope.io);
        self.pri_sel.clear();
        for &expert in &self.sel {
            if !sec.contains(io.layer, expert) {
                self.pri_sel.push(expert);
            }
        }
        // SAFETY: `xq` holds `max_m * dim` f32 and `t < m <= max_m`.
        let x = unsafe { io.xq.add(t * d.dim) };
        sec.enqueue(
            TierDispatch::new(
                io.layer,
                &self.sel,
                TierWeights::Absolute(&self.wexpert_rows[..d.n_experts]),
                x,
            ),
            TierKernel::F4Swiglu { limit: d.limit },
        )?;
        Ok(())
    }

    /// Submit the staged union, then pack its descriptors and per-row weights in LAUNCH
    /// order — residents first, misses after. Returns the resident count.
    fn dispatch(&mut self, pool: &mut RoutedPool, layer: usize, rows: usize) -> Result<usize> {
        {
            let (out, choice, sel) = (&mut self.resolved, &self.choice, &self.union_sel);
            pool.submit(
                Selection {
                    layer,
                    experts: sel,
                    fold: crate::fetch::asyncfetch::FetchFolds::OFF,
                },
                choice,
                out,
            )?;
        }
        let n_res = self.stage(rows);
        let n = self.union_sel.len();
        self.descs
            .copy_in_at(0, as_le_bytes(&self.descs_host[..n]))?;
        self.wexpert
            .copy_in_at(0, as_le_bytes(&self.wexpert_launch[..n * rows]))?;
        Ok(n_res)
    }

    /// Descriptors and weights in LAUNCH order — residents first, misses after.
    ///
    /// Descriptor `c`'s weight for row `t` lands at `wexpert_launch[c * rows + t]`, the
    /// `nrow`-major layout both `.f4` range launchers read (`0.0` where the row did not pick
    /// that expert, which is how the union passes with no mask).
    fn stage(&mut self, rows: usize) -> usize {
        let n = self.union_sel.len();
        let ne = self.dims.n_experts;
        self.descs_host.fill(ExpertDescF4::null());
        let (mut c, mut n_res) = (0, 0);
        for resident in [true, false] {
            for i in 0..n {
                if self.resolved.tickets[i].is_resident() != resident {
                    continue;
                }
                self.descs_host[c] = crate::secondary_moe::desc_of(&self.resolved.slots[i]);
                for t in 0..rows {
                    self.wexpert_launch[c * rows + t] =
                        self.wexpert_rows[t * ne + self.union_sel[i]];
                }
                c += 1;
                if resident {
                    n_res += 1;
                }
            }
        }
        n_res
    }

    /// Residents as one range, each miss alone on the miss stream.
    fn launch_ranges(&mut self, scope: &RowScope<'_, '_>, args: RangeArgs) -> Result<()> {
        let (d, io) = (scope.d, scope.io);
        let (cs, ms) = (self.compute_stream.raw(), self.miss_stream.raw());
        let acc = self.moe_acc.ptr_mut().cast::<u64>();
        // SAFETY: the miss block starts `nrow` rows into `moe_acc`, which holds
        // `MOE_ACC_ROWS * MOE_BATCH_ROWS` of them.
        let acc_miss = unsafe { acc.add(args.nrow * d.dim) };
        let n = self.union_sel.len();
        for i in 0..n {
            if self.resolved.tickets[i].is_resident() {
                scope.pool.wait_on(self.resolved.tickets[i], cs)?;
            }
        }
        // SAFETY: `xq` holds `max_m * dim` f32 and `args.t0 + args.nrow <= m <= max_m`.
        let x = unsafe { io.xq.add(args.t0 * d.dim) };
        if args.n_res > 0 {
            // SAFETY: every descriptor in `[0, n_res)` had its wait enqueued above.
            unsafe {
                self.expert_range(RangeCall {
                    d,
                    x,
                    e_start: 0,
                    e_count: args.n_res,
                    n_desc: n,
                    nrow: args.nrow,
                    acc,
                    stream: cs,
                })?;
            }
        }
        for (j, i) in (0..n)
            .filter(|&i| !self.resolved.tickets[i].is_resident())
            .enumerate()
        {
            scope.pool.wait_on(self.resolved.tickets[i], ms)?;
            // SAFETY: as above; the miss block belongs to the miss stream.
            unsafe {
                self.expert_range(RangeCall {
                    d,
                    x,
                    e_start: args.n_res + j,
                    e_count: 1,
                    n_desc: n,
                    nrow: args.nrow,
                    acc: acc_miss,
                    stream: ms,
                })?;
            }
        }
        // JOIN 2: every stream that accumulated has completed — compute first, so what the
        // miss stream still owes after it is the exposed NVMe wait (plus the misses' own
        // kernels: 0.23 s of a 9.3 s decode, rocprofv3 2026-12-08, so an upper bound).
        block_on(stream_signal(cs)?);
        let t = std::time::Instant::now();
        block_on(stream_signal(ms)?);
        self.fetch_wait += t.elapsed();
        device_sync()?;
        Ok(())
    }

    /// Enqueue one descriptor range; the row count picks the launcher.
    ///
    /// # Safety
    /// Every pointer must outlive `call.stream`'s completion, and every expert in the range
    /// must already have its wait enqueued on that stream.
    unsafe fn expert_range(&self, call: RangeCall<'_>) -> Result<()> {
        if call.nrow > call.d.rows {
            // SAFETY: forwarded from this function's contract.
            unsafe { self.range_batch(call) }
        } else {
            // SAFETY: forwarded from this function's contract.
            unsafe { self.range_single(call) }
        }
    }

    /// The single-row range launch the decode path has always run.
    ///
    /// # Safety
    /// [`Self::expert_range`]'s contract, at `nrow = d.rows`.
    unsafe fn range_single(&self, call: RangeCall<'_>) -> Result<()> {
        let d = call.d;
        // SAFETY: forwarded from this function's contract.
        unsafe {
            launch_moe_expert_range_f4(
                call.x,
                d.dim,
                d.inter,
                call.e_start,
                call.e_count,
                call.n_desc,
                self.descs.ptr().cast::<ExpertDescF4>(),
                self.wexpert.ptr().cast::<f32>(),
                d.limit,
                self.moe_h.ptr() as *mut f32,
                call.acc,
                call.nrow,
                call.stream,
            )
        }
    }

    /// The R = 2..=4 range launch: one read of each expert's weights for `nrow` rows.
    ///
    /// # Safety
    /// [`Self::expert_range`]'s contract, with `x` `nrow * dim`, `h` `n_desc * nrow * inter`,
    /// `wexpert` `n_desc * nrow`, and `acc` `nrow * dim` u64.
    unsafe fn range_batch(&self, call: RangeCall<'_>) -> Result<()> {
        let (dim, inter, limit) = (call.d.dim, call.d.inter, call.d.limit);
        let (e_start, e_count, n_desc, nrow) = (call.e_start, call.e_count, call.n_desc, call.nrow);
        let (x, acc, stream) = (call.x, call.acc, call.stream);
        let (descs, wexpert, h) = (
            self.descs.ptr().cast::<ExpertDescF4>(),
            self.wexpert.ptr().cast::<f32>(),
            self.moe_h.ptr() as *mut f32,
        );
        // SAFETY: forwarded from this function's contract.
        unsafe {
            launch_moe_expert_range_f4_batch(
                x, dim, inter, e_start, e_count, n_desc, descs, wexpert, limit, h, acc, nrow,
                stream,
            )
        }
    }

    /// The resident fp8 shared expert, batched over all rows, on its own stream.
    fn shared_expert(&mut self, d: &MoeDims, io: &MoeIo<'_>, m: usize) -> Result<()> {
        let stream = self.shared_stream.raw();
        let g = self.sh_g.ptr_mut().cast::<f32>();
        let u = self.sh_u.ptr_mut().cast::<f32>();
        let from_xq = Fp8Bf16Gemv {
            x: io.xq,
            m,
            k: d.dim,
            block: d.fp8_block,
            stream,
        };
        // SAFETY: `xq` holds `m * dim` fp8-quantized f32; both weights are resident; `g`/`u`
        // are `max_m * inter`; one stream orders the chain.
        unsafe {
            for (w, dst) in [(io.shared.gate, g), (io.shared.up, u)] {
                from_xq.proj(w, d.inter, dst)?;
            }
            launch_swiglu_clamped_bf16(g, u, m * d.inter, d.limit, g, stream)?;
            if d.fp8_block == crate::v4::geometry::FP8_BLOCK {
                launch_act_quant_f8(g, m, d.inter, stream)?;
            } else {
                launch_act_quant_f8_prefix(g, g, m, d.inter, d.inter, d.fp8_block, stream)?;
            }
            Fp8Bf16Gemv {
                x: g,
                m,
                k: d.inter,
                block: d.fp8_block,
                stream,
            }
            .proj(io.shared.down, d.dim, io.sub)?;
        }
        Ok(())
    }
}
