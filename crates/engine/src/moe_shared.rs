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
use rivoli_backend::gpustream::HipStream;
use rivoli_backend::{
    ExpertDescF4, NULL_STREAM, device_sync, launch_act_quant_f8, launch_act_quant_f8_prefix,
    launch_gemv_bf16, launch_gemv_f32, launch_moe_acc_drain, launch_moe_expert_range_f4,
    launch_swiglu_clamped_bf16,
};
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScratch, route_into};

/// The routed-expert accumulator's rows: one per producer stream (compute, miss) plus the
/// optional second device's.
pub(crate) const MOE_ACC_ROWS: usize = crate::secondary_moe::MOE_ACC_ROWS;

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

/// The router's weight dtype. V4's `ffn.gate.weight` is f32 in its pin; V4.1's is bf16.
#[derive(Clone, Copy)]
pub(crate) enum GateWeight {
    F32(*const f32),
    Bf16(*const u16),
}

impl GateWeight {
    /// One router row: `out = x · wᵀ`, at the dtype this arm's checkpoint stores.
    ///
    /// # Safety
    /// `x` holds `d.dim` f32, `out` holds `d.n_experts` f32, and the weight is a resident
    /// placement of this variant's dtype; none aliases another and all outlive the null
    /// stream.
    unsafe fn row(self, x: *const f32, d: &MoeDims, out: *mut f32) -> Result<()> {
        let (n, k) = (d.n_experts, d.dim);
        // SAFETY: forwarded verbatim from this function's own contract.
        unsafe {
            match self {
                GateWeight::F32(w) => launch_gemv_f32(x, w, n, k, 1, out, NULL_STREAM),
                GateWeight::Bf16(w) => launch_gemv_bf16(x, w, n, k, 1, out, NULL_STREAM),
            }
        }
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

/// The `(row, resident count)` a range launch needs, bundled for the arity gate.
#[derive(Clone, Copy)]
struct RangeArgs {
    t: usize,
    n_res: usize,
}

/// One descriptor range's operands.
#[derive(Clone, Copy)]
struct RangeCall<'a> {
    d: &'a MoeDims,
    x: *const f32,
    e_start: usize,
    e_count: usize,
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
    pub wexpert_host: Vec<f32>,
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
}

impl MoeState {
    pub(crate) fn new(d: MoeDims) -> Result<Self> {
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        Ok(Self {
            dims: d,
            gate_logits: f32s(d.max_m * d.n_experts)?,
            gl_host: Vec::new(),
            scores: vec![0.0; d.n_experts],
            choice: vec![0.0; d.n_experts],
            zero_bias: vec![0.0; d.n_experts],
            sel: Vec::with_capacity(d.top_k),
            pri_sel: Vec::with_capacity(d.top_k),
            wexpert_host: vec![0.0; d.n_experts],
            wexpert_launch: vec![0.0; d.n_experts],
            wexpert: f32s(d.n_experts)?,
            descs_host: vec![ExpertDescF4::null(); d.n_experts],
            descs: DeviceBuf::new(d.n_experts * size_of::<ExpertDescF4>())?,
            resolved: ResolvedBatch::default(),
            moe_acc: DeviceBuf::new(MOE_ACC_ROWS * d.dim * size_of::<u64>())?,
            moe_h: f32s(d.n_experts * d.inter)?,
            sh_g: f32s(d.max_m * d.inter)?,
            sh_u: f32s(d.max_m * d.inter)?,
            compute_stream: HipStream::compute()?,
            miss_stream: HipStream::miss()?,
            shared_stream: HipStream::shared()?,
        })
    }

    /// Clear the accumulator. `hipMalloc` does not zero it, and the drain resets it only as
    /// it converts — so the FIRST use's garbage would add to layer 0's first token.
    pub(crate) fn reset(&mut self, dim: usize) -> Result<()> {
        // SAFETY: `moe_acc` is `MOE_ACC_ROWS * dim` u64, allocated in `new`; nothing is in
        // flight between sequences.
        unsafe {
            rivoli_backend::fill_u32(
                self.moe_acc.ptr_mut(),
                0,
                MOE_ACC_ROWS * dim * size_of::<u64>(),
            )
        }
    }

    /// `MoE.forward` over `io.m` rows.
    pub(crate) fn forward(
        &mut self,
        pool: &mut RoutedPool,
        io: &MoeIo<'_>,
        sec: Option<&mut SecondaryMoETier>,
    ) -> Result<()> {
        let d = self.dims;
        self.gate(&d, io)?;
        let mut sec = sec;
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
            for t in 0..io.m {
                // The router reads the UNQUANTIZED activation.
                io.gate.row(x.add(t * dim), d, logits.add(t * n_experts))?;
            }
            launch_act_quant_f8_prefix(x, xq, io.m, dim, dim, d.fp8_block, NULL_STREAM)?;
        }
        // The one blocking D2H on the per-layer path: routing is host math, and this is also
        // the join that proves attention and the gate retired before the expert streams read.
        self.gate_logits
            .copy_out_prefix(&mut self.gl_host, io.m * n_experts * size_of::<f32>())
    }

    /// `Gate.forward` for one row, on the host.
    fn route_row(&mut self, scope: &mut RowScope<'_, '_>, t: usize) -> Result<()> {
        let (d, io) = (scope.d, scope.io);
        let (k, n) = (d.top_k, d.n_experts);
        let logits = &self.gl_host[t * n * 4..(t + 1) * n * 4];
        // SAFETY: the caller's `bias` is `n_experts` f32 and `hash`, when non-null, is the
        // `top_k` row its pin range-checked at load.
        let bias = unsafe { std::slice::from_raw_parts(io.bias, n) };
        let hash = !io.hash.is_null();
        route_into(
            logits,
            bias,
            RoutePolicy {
                top_k: k,
                scoring: Scoring::SqrtSoftplus,
            },
            RouteScratch {
                scores: &mut self.scores,
                choice: &mut self.choice,
                sel: &mut self.sel,
            },
        );
        if hash {
            let tok = io.tokens.get(t).copied().unwrap_or(0) as usize;
            // SAFETY: a hash layer's `tid2eid` was range-checked into a `[tokens, top_k]`
            // table at load, and `tok` is a real token of this step.
            let picks = unsafe { std::slice::from_raw_parts(io.hash.add(tok * k), k) };
            self.sel.clear();
            self.sel.extend(picks.iter().map(|&e| e as usize));
        }
        scope.pool.record_candidates(&self.choice);
        self.weigh_row(d, io.layer)
    }

    /// Renormalise the picked scores, then scale.
    fn weigh_row(&mut self, d: &MoeDims, layer: usize) -> Result<()> {
        let sum: f32 = self.sel.iter().map(|&e| self.scores[e]).sum();
        ensure!(
            sum > 0.0 && sum.is_finite(),
            "layer {layer}: routing weights sum to {sum}"
        );
        let scale = d.route_scale / sum;
        self.wexpert_host.fill(0.0);
        for &e in &self.sel {
            self.wexpert_host[e] = self.scores[e] * scale;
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
        {
            let (out, choice, sel) = (&mut self.resolved, &self.choice, &self.pri_sel);
            scope.pool.submit(
                Selection {
                    layer: io.layer,
                    experts: sel,
                    fold: crate::fetch::asyncfetch::FetchFolds::OFF,
                },
                choice,
                out,
            )?;
        }
        let n_res = self.stage_launch_order();
        self.descs.copy_in_at(0, as_le_bytes(&self.descs_host))?;
        self.wexpert
            .copy_in_at(0, as_le_bytes(&self.wexpert_launch))?;
        // JOIN 1: the `xq` the experts read was produced on the null stream, and the expert
        // streams are non-blocking.
        device_sync()?;
        if let Some(rows) = shared_rows {
            self.shared_expert(d, io, rows)?;
        }
        self.launch_ranges(scope, RangeArgs { t, n_res })?;
        if let Some(sec) = sec {
            // SAFETY: `moe_acc` is `MOE_ACC_ROWS * dim` u64 on the primary.
            unsafe { sec.merge_into(self.moe_acc.ptr_mut().cast::<u64>())? };
        }
        // SAFETY: `sub` row `t` is `dim` f32; `moe_acc` is `MOE_ACC_ROWS * dim` u64 and every
        // contributing stream drained in `launch_ranges`.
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
                TierWeights::Absolute(&self.wexpert_host),
                x,
            ),
            TierKernel::F4Swiglu { limit: d.limit },
        )?;
        Ok(())
    }

    /// Descriptors and weights in LAUNCH order — residents first, misses after.
    fn stage_launch_order(&mut self) -> usize {
        self.descs_host.fill(ExpertDescF4::null());
        let (res, miss): (Vec<usize>, Vec<usize>) =
            (0..self.pri_sel.len()).partition(|&i| self.resolved.tickets[i].is_resident());
        for (c, i) in res.iter().chain(miss.iter()).enumerate() {
            self.descs_host[c] = crate::secondary_moe::desc_of(&self.resolved.slots[*i]);
            self.wexpert_launch[c] = self.wexpert_host[self.pri_sel[*i]];
        }
        res.len()
    }

    /// Residents as one range, each miss alone on the miss stream.
    fn launch_ranges(&mut self, scope: &RowScope<'_, '_>, args: RangeArgs) -> Result<()> {
        let (d, io) = (scope.d, scope.io);
        let (cs, ms) = (self.compute_stream.raw(), self.miss_stream.raw());
        let acc = self.moe_acc.ptr_mut().cast::<u64>();
        // SAFETY: row 1 of the accumulator is in bounds.
        let acc_miss = unsafe { acc.add(d.dim) };
        for i in 0..self.pri_sel.len() {
            if self.resolved.tickets[i].is_resident() {
                scope.pool.wait_on(self.resolved.tickets[i], cs)?;
            }
        }
        // SAFETY: `xq` holds `max_m * dim` f32 and `args.t < m <= max_m`.
        let x = unsafe { io.xq.add(args.t * d.dim) };
        if args.n_res > 0 {
            // SAFETY: every descriptor in `[0, n_res)` had its wait enqueued above.
            unsafe {
                self.expert_range(RangeCall {
                    d,
                    x,
                    e_start: 0,
                    e_count: args.n_res,
                    acc,
                    stream: cs,
                })?;
            }
        }
        for (j, i) in (0..self.pri_sel.len())
            .filter(|&i| !self.resolved.tickets[i].is_resident())
            .enumerate()
        {
            scope.pool.wait_on(self.resolved.tickets[i], ms)?;
            // SAFETY: as above; row 1 belongs to the miss stream.
            unsafe {
                self.expert_range(RangeCall {
                    d,
                    x,
                    e_start: args.n_res + j,
                    e_count: 1,
                    acc: acc_miss,
                    stream: ms,
                })?;
            }
        }
        // JOIN 2: every stream that accumulated has completed.
        device_sync()?;
        Ok(())
    }

    /// Enqueue one descriptor range.
    ///
    /// # Safety
    /// Every pointer must outlive `call.stream`'s completion, and every expert in the range
    /// must already have its wait enqueued on that stream.
    unsafe fn expert_range(&self, call: RangeCall<'_>) -> Result<()> {
        let d = call.d;
        // SAFETY: forwarded from this function's contract.
        unsafe {
            launch_moe_expert_range_f4(
                call.x,
                d.dim,
                d.inter,
                call.e_start,
                call.e_count,
                d.n_experts,
                self.descs.ptr().cast::<ExpertDescF4>(),
                self.wexpert.ptr().cast::<f32>(),
                d.limit,
                self.moe_h.ptr() as *mut f32,
                call.acc,
                d.rows,
                call.stream,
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
                stream,
            }
            .proj(io.shared.down, d.dim, io.sub)?;
        }
        Ok(())
    }
}
