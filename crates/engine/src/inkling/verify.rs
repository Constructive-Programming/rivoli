//! The k-row speculative-verify forward: `k ≤ 4` tokens fed at positions `pos0 .. pos0 + k` from
//! the CURRENT cached state, every row's logits BIT-IDENTICAL to the serial step at its position
//! — the owner's gate (2026-12-03), made true by construction rather than by tolerance.
//!
//! **What crosses positions, and why the rows-inner order is exact.** Of everything a position's
//! forward touches, only the linear KV cache and the four short-convolution windows of each cache
//! layer outlive it (`docs/investigations/inkling-drafting.md`, D1). Both are per CACHE layer, and
//! each [`Visit`] of the schedule names exactly one cache layer, once per position
//! (`geometry::visits_are_the_schedule_and_name_each_cache_layer_once`). So walking the schedule
//! visit-major with the rows inner — every visit runs for rows `0..k` before the next — lands row
//! `r`'s KV append and window advance at each cache layer after row `r−1`'s, exactly where `k`
//! serial steps would put them.
//!
//! **What is per position, and the slots.** The state that survives across the visits of ONE
//! position is `x`, `block_bank` (with the host `n_bank`), `pre_loop_x`/`pre_loop_bank`,
//! `prev_pass_x`/`prev_pass_bank` (with the host `prev_len`) and `msg_buf` — `msg_buf` because a
//! looped layer's attention half reads messages 0–2 and its MLP half message 3, and the k-row MLP
//! half runs after every row's attention half. Every other `InklingScratch` field is written and
//! consumed inside one layer half of one row (`xn*`, `q`, `k`, `v`, `attn`, `gate`, `branch`,
//! `res_out`, `stacked`, `rel_*`, `bias`, `sink`, `dyn_w`, `gate_*`, `xn_*_tmp`, `router_logits`,
//! `moe_*`, `logits`, `pick`; `res_bias`/`res_sink` are constants), and the routed scratch's
//! accumulator is drained — and reset — inside the dispatch. A row's slot holds its own seven
//! buffers, and `RowState::swap` exchanges them with the live scratch fields by handle, so the
//! serial per-row code runs unchanged on whichever row is swapped in. None of the seven carries
//! anything INTO a position (each is written before it is read within the position), so a slot
//! needs no initialisation and a swap left half-done by an error leaves only same-sized buffers.
//!
//! **No KV rollback, and the reads that prove it.** A verify writes K/V at `pos0 .. pos0 + k` of
//! every cache layer; a rejected suffix leaves those slots stale. Every reader of the cache is
//! `forward::attend_gqa`, which reads `[pos + 1 − n, pos]` — never past its own position — and
//! every position's attend is preceded, in the same `attend_row` and on the same stream, by
//! `kv_paths`'s `launch_kv_scatter` at that position. So the next step at position `q` overwrites
//! slot `q` before anything reads it, and slots above `q` are read only after their own scatter.
//! The windows have no such property (each step's sconv reads the window the previous step left),
//! so they get [`InklingEngine::snapshot_windows`]/[`InklingEngine::restore_windows`] — a
//! [`WindowSnap`] that only a snapshot can produce, so a restore without one does not compile.

use super::decode::{LayerIn, LayerStep, LoopCtx, joined};
use super::engine::{InklingEngine, InklingScratch, PICK_BYTES, sconv_states};
use super::forward::{
    AttnCall, AttnRows, Shape, attend_row, attn_output, attn_project, copy_dev, p, pc, proj_rows,
};
use super::geometry::{F32, ScratchSizes, Slot, Visit};
use super::moe_mxfp8::{MoeRows, Stage, stage_pool};
use super::pin::DenseWeight;
use super::verify_tally::{Arm, MAX_ROWS, VerifyRows, check_span};
use crate::device::DeviceBuf;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::RoutedFmt;
use rivoli_backend::{
    GEMV_SPLITK_MIN_IDIM, NULL_STREAM, launch_argmax, launch_logit_softcap, launch_rmsnorm_single,
};

/// Which k-row forward to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyPath {
    /// The five fp8 attention projections, the routed MoE (one union range) and the lm_head read
    /// their weights once for all `k` rows; everything else runs per row with the single-row
    /// kernels, in row order.
    Batched,
    /// Every visit as `k` single-row visits — no amortization, the state machinery alone.
    PerRow,
}

impl From<VerifyPath> for Arm {
    fn from(path: VerifyPath) -> Self {
        match path {
            VerifyPath::Batched => Arm::Batched,
            VerifyPath::PerRow => Arm::PerRow,
        }
    }
}

/// One row's per-position state — the seven buffers the module header names.
struct RowState {
    x: DeviceBuf,
    block_bank: DeviceBuf,
    pre_loop_x: DeviceBuf,
    pre_loop_bank: DeviceBuf,
    prev_pass_x: DeviceBuf,
    prev_pass_bank: DeviceBuf,
    msg_buf: DeviceBuf,
}

impl RowState {
    /// The same sizes the scratch allocates (`InklingScratch::new`), from the same author.
    fn new(s: &ScratchSizes) -> Result<Self> {
        let (h, bank) = (|| DeviceBuf::new(s.residual), || DeviceBuf::new(s.bank));
        Ok(Self {
            x: h()?,
            block_bank: bank()?,
            pre_loop_x: h()?,
            pre_loop_bank: bank()?,
            prev_pass_x: h()?,
            prev_pass_bank: bank()?,
            msg_buf: DeviceBuf::new(4 * s.residual)?,
        })
    }

    /// Exchange this row's buffers with the live scratch's, by handle — an involution, so the
    /// second call puts both back.
    fn swap(&mut self, sc: &mut InklingScratch) {
        std::mem::swap(&mut self.x, &mut sc.x);
        std::mem::swap(&mut self.block_bank, &mut sc.block_bank);
        std::mem::swap(&mut self.pre_loop_x, &mut sc.pre_loop_x);
        std::mem::swap(&mut self.pre_loop_bank, &mut sc.pre_loop_bank);
        std::mem::swap(&mut self.prev_pass_x, &mut sc.prev_pass_x);
        std::mem::swap(&mut self.prev_pass_bank, &mut sc.prev_pass_bank);
        std::mem::swap(&mut self.msg_buf, &mut sc.msg_buf);
    }
}

/// One row's routing, saved between its router readback and the union dispatch.
#[derive(Default)]
struct RowRoute {
    sel: Vec<usize>,
    /// `scores[sel[j]] · scale` — the product the serial staging writes, computed the same way.
    w: Vec<f32>,
}

impl RowRoute {
    /// This row's weight on expert `e`: exactly `0` when it did not route there, which the range
    /// kernel skips.
    fn weight_of(&self, e: usize) -> f32 {
        self.sel
            .iter()
            .position(|&s| s == e)
            .map_or(0.0, |j| self.w[j])
    }
}

/// The k-row batch buffers, `[MAX_ROWS][width]` each from its own allocation, addressed by the
/// pointers taken when they were allocated (a `DeviceBuf`'s device address never moves).
/// `hipMalloc` bases are 256-aligned and every activation width is a multiple of 4 f32 —
/// `Verifier::verify` checks it before a batched step — so every row sits at the 16-byte
/// alignment `launch_gemv_bf16`'s per-row identity needs. The logit rows (200058 wide) are not
/// 16-aligned past row 0, which only the lm_head GEMV's OUTPUT and the two scalar kernels after it
/// (`logit_softcap`, `argmax`) see.
#[derive(Clone, Copy)]
struct Batch {
    xq: *mut f32,
    xk: *mut f32,
    xv: *mut f32,
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    attn: *mut f32,
    gate: *mut f32,
    out: *mut f32,
    xn: *mut f32,
    moe: *mut f32,
    logits: *mut f32,
    pick: *mut f32,
}

impl Batch {
    /// Allocate every row buffer into `owned` and keep its address.
    fn new(s: &ScratchSizes, owned: &mut Vec<DeviceBuf>) -> Result<Self> {
        let mut rows = |w: usize| -> Result<*mut f32> {
            let buf = DeviceBuf::new(MAX_ROWS * w)?;
            let ptr = p(&buf);
            owned.push(buf);
            Ok(ptr)
        };
        Ok(Self {
            xq: rows(s.residual)?,
            xk: rows(s.residual)?,
            xv: rows(s.residual)?,
            q: rows(s.qd)?,
            k: rows(s.kv_vec)?,
            v: rows(s.kv_vec)?,
            attn: rows(s.qd)?,
            gate: rows(s.qd)?,
            out: rows(s.residual)?,
            xn: rows(s.residual)?,
            moe: rows(s.residual)?,
            logits: rows(s.logits)?,
            pick: rows(PICK_BYTES)?,
        })
    }
}

/// One row's attention front: its window and τ, its three normed inputs, and its messages.
#[derive(Clone, Copy)]
struct Front {
    n: usize,
    tau: Option<f32>,
    inputs: [*const f32; 3],
    msg: Option<*const f32>,
}

/// Every cache layer's four windows, copied aside — produced only by
/// [`InklingEngine::snapshot_windows`], which is what makes a restore without one uncompilable.
#[must_use = "a snapshot exists to be restored"]
pub struct WindowSnap(Vec<[DeviceBuf; 4]>);

/// The snapshot's buffers when they hold nothing — allocated once, reused every step:
/// `n_cache · (2·sconv_kv + 2·sconv_h)` bytes of `ScratchSizes`, 3,833,856 B on Mini.
pub struct WindowSet(Vec<[DeviceBuf; 4]>);

impl WindowSnap {
    /// Release the buffers for the next snapshot.
    pub fn into_set(self) -> WindowSet {
        WindowSet(self.0)
    }
}

/// The window rollback.
impl InklingEngine<'_> {
    /// The snapshot buffers: one `[k, v, post-attn, post-mlp]` set per cache layer, the same
    /// geometry the live windows were allocated from.
    pub fn window_set(&self) -> Result<WindowSet> {
        let s = ScratchSizes::of(self.cfg, self.n_ctx);
        Ok(WindowSet(sconv_states(s.n_cache, (s.sconv_kv, s.sconv_h))?))
    }

    /// Copy every cache layer's four windows into `set`. It consumes `set`, so a failed copy is
    /// joined before `set`'s buffers drop with the copies possibly still in flight.
    pub fn snapshot_windows(&mut self, set: WindowSet) -> Result<WindowSnap> {
        joined(self.copy_windows(&set.0, &self.sc.sconv))?;
        Ok(WindowSnap(set.0))
    }

    /// Copy `snap` back over every cache layer's four windows.
    pub fn restore_windows(&mut self, snap: &WindowSnap) -> Result<()> {
        self.copy_windows(&self.sc.sconv, &snap.0)
    }

    fn copy_windows(&self, dst: &[[DeviceBuf; 4]], src: &[[DeviceBuf; 4]]) -> Result<()> {
        let s = ScratchSizes::of(self.cfg, self.n_ctx);
        let lens = [s.sconv_kv, s.sconv_kv, s.sconv_h, s.sconv_h].map(|b| b / F32);
        for (d, s) in dst.iter().zip(src) {
            for j in 0..4 {
                // SAFETY: both sides were allocated from the same `ScratchSizes` widths, are
                // distinct buffers, and the copy is ordered on the null stream.
                unsafe { copy_dev(p(&d[j]), pc(&s[j]), lens[j])? };
            }
        }
        Ok(())
    }
}

/// The k-row verify over one engine: the row slots, the batch buffers, and the host routing
/// workspace, allocated when the probe arms it. NOT charged to the pin's floor — on Mini the
/// batch's logit rows alone are `MAX_ROWS · logits` = 3,200,928 B; an instrument's scratch beside
/// a multi-GiB placement.
// ponytail: uncharged to `ScratchSizes`; charge it there when the verify leaves the probe.
pub struct Verifier<'e, 'a> {
    eng: &'e mut InklingEngine<'a>,
    rows: Vec<RowState>,
    batch: Batch,
    /// Owns every buffer `batch` points into.
    _owned: Vec<DeviceBuf>,
    routes: Vec<RowRoute>,
    union: Vec<usize>,
    host: Vec<u8>,
    /// The last verify's row count, so a logit read cannot name a row it did not write.
    last_k: usize,
}

impl<'e, 'a> Verifier<'e, 'a> {
    pub fn new(eng: &'e mut InklingEngine<'a>) -> Result<Self> {
        let s = ScratchSizes::of(eng.cfg, eng.n_ctx);
        let mut owned = Vec::new();
        let batch = Batch::new(&s, &mut owned)?;
        Ok(Self {
            rows: (0..MAX_ROWS)
                .map(|_| RowState::new(&s))
                .collect::<Result<_>>()?,
            batch,
            _owned: owned,
            routes: (0..MAX_ROWS).map(|_| RowRoute::default()).collect(),
            union: Vec::with_capacity(MAX_ROWS * eng.cfg.num_experts_per_tok),
            host: Vec::with_capacity(s.logits),
            last_k: 0,
            eng,
        })
    }

    /// The engine, for the serial steps around a verify.
    pub fn engine(&mut self) -> &mut InklingEngine<'a> {
        self.eng
    }

    /// Feed `tokens[r]` at `pos0 + r` from the current cached state and return each row's argmax.
    /// The KV cache and the windows advance exactly as `k` serial steps would; roll the windows
    /// back with a [`WindowSnap`] taken before. This method's own checks (row count, span,
    /// [`Self::batchable`]) refuse before its first launch; an error from inside the forward is
    /// joined before it returns.
    pub fn verify(&mut self, tokens: &[u32], pos0: usize, path: VerifyPath) -> Result<Vec<u32>> {
        let k = VerifyRows::try_from(tokens.len())?;
        check_span(k, pos0, self.eng.n_ctx)?;
        if path == VerifyPath::Batched {
            self.batchable(k)?;
        }
        self.last_k = 0;
        // The verify writes none of `sc.logits`, so `logits()` must not hand back a stale row.
        self.eng.sampled = false;
        let block = self.eng.cfg.n_layers_per_attn_res_block;
        let mut ctx: Vec<LoopCtx> = (0..k.get())
            .map(|r| LoopCtx::new(pos0 + r, block))
            .collect();
        joined(self.forward(tokens, &mut ctx, path))
    }

    /// Row `r`'s post-softcap logits from the last verify, read back to the host.
    pub fn logits(&mut self, r: usize) -> Result<Vec<f32>> {
        let vocab = self.eng.cfg.unpadded_vocab_size;
        ensure!(r < self.last_k, "row {r} of a {}-row verify", self.last_k);
        // SAFETY: the logit rows hold `MAX_ROWS · vocab` f32 and `r < last_k ≤ MAX_ROWS`; the
        // copy is a blocking null-stream D2H after the verify's own join.
        unsafe {
            DeviceBuf::copy_out_raw(
                self.batch.logits.add(r * vocab).cast(),
                vocab * F32,
                &mut self.host,
            )?
        };
        rivoli_core::num::f32s_le(&self.host).context("logit readback is not whole f32s")
    }

    /// The batched step's preconditions, refused before any state advances:
    /// - `.f4` routed experts — the only MoE range with a k-row instantiation;
    /// - a pool batch sized for `k` rows (`--verify-probe K` sizes it at open);
    /// - no fp8 projection that `launch_gemv_fp8` would run split-K at `k > 2` (it refuses there);
    /// - every batched activation width a multiple of 4 f32, so each row of a `[k][width]` buffer
    ///   keeps serial decode's 16-byte alignment (`launch_gemv_bf16`'s per-row contract).
    fn batchable(&self, k: VerifyRows) -> Result<()> {
        let (eng, k) = (&*self.eng, k.get());
        ensure!(
            eng.pin.routed_fmt() == Some(RoutedFmt::F4),
            "the batched verify needs .f4 routed experts (the only k-row MoE range)"
        );
        let pool_rows = eng.moe8.as_ref().map_or(1, |m| m.rows);
        ensure!(
            k <= pool_rows,
            "a {k}-row verify against a pool batch sized for {pool_rows} rows"
        );
        let splitk = eng.pin.layers.iter().any(|l| {
            [&l.q, &l.k, &l.v, &l.attn_gate, &l.o].iter().any(|w| {
                matches!(w, DenseWeight::Fp8(_)) && w.i_dim() >= GEMV_SPLITK_MIN_IDIM as usize
            })
        });
        ensure!(
            k <= 2 || !splitk,
            "a {k}-row verify reaches an fp8 projection launch_gemv_fp8 runs split-K (≤ 2 rows)"
        );
        let cfg = eng.cfg;
        let widths = [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim];
        ensure!(
            widths.iter().all(|w| w % 4 == 0),
            "batched activation widths {widths:?} must be multiples of 4 f32"
        );
        Ok(())
    }

    /// Run `f` with row `r`'s slot swapped into the live scratch, then swap it back.
    fn with_row<T>(
        &mut self,
        r: usize,
        f: impl FnOnce(&mut InklingEngine<'a>) -> Result<T>,
    ) -> Result<T> {
        self.rows[r].swap(&mut self.eng.sc);
        let res = f(self.eng);
        self.rows[r].swap(&mut self.eng.sc);
        res
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        ctx: &mut [LoopCtx],
        path: VerifyPath,
    ) -> Result<Vec<u32>> {
        for (r, (&tok, c)) in tokens.iter().zip(ctx.iter()).enumerate() {
            self.with_row(r, |e| e.embed(tok, c.pos))?;
        }
        for i in 0..self.eng.visits.len() {
            let v = self.eng.visits[i];
            match (path, v.layer()) {
                (VerifyPath::Batched, Some(slot)) => self.layer_rows(v, slot, ctx)?,
                _ => {
                    for (r, c) in ctx.iter_mut().enumerate() {
                        self.with_row(r, |e| e.visit(v, c))?;
                    }
                }
            }
        }
        self.tail_rows(ctx, path)
    }

    /// The final query, norm, lm_head, softcap and argmax of every row, then ONE readback of the
    /// `k` picks — the verify's join.
    fn tail_rows(&mut self, ctx: &[LoopCtx], path: VerifyPath) -> Result<Vec<u32>> {
        let k = ctx.len();
        let cfg = self.eng.cfg;
        let (hidden, vocab) = (cfg.hidden_size, cfg.unpadded_vocab_size);
        let (b, norm) = (self.batch, self.eng.pin.globals.final_norm);
        for (r, c) in ctx.iter().enumerate() {
            let xn = b.xn.wrapping_add(r * hidden);
            self.with_row(r, |e| {
                e.final_query(c.n_bank)?;
                let eps = cfg.rms_norm_eps as f32;
                // SAFETY: `res_out` is the final query's `hidden` row; row `r` of `xn` is `hidden`.
                unsafe { launch_rmsnorm_single(pc(&e.sc.res_out), norm, hidden, eps, xn) }
            })?;
        }
        let head = &self.eng.pin.globals.lm_head;
        let one = Shape {
            i_dim: hidden,
            nrow: 1,
        };
        // SAFETY: `xn` holds `k` rows of `hidden`, `logits` `k` rows of `vocab`; `proj_rows`
        // checks the width agreement.
        unsafe {
            match path {
                VerifyPath::Batched => proj_rows(b.xn, head, b.logits, Shape { nrow: k, ..one })?,
                VerifyPath::PerRow => {
                    for r in 0..k {
                        proj_rows(b.xn.add(r * hidden), head, b.logits.add(r * vocab), one)?;
                    }
                }
            }
            for r in 0..k {
                let row = b.logits.add(r * vocab);
                let cap = cfg.final_logit_softcapping as f32;
                launch_logit_softcap(row, vocab, 1.0, cap, NULL_STREAM)?;
                let pick = b.pick.add(r * PICK_BYTES / F32);
                launch_argmax(row, vocab, pick as *mut i32, pick.add(1))?;
            }
            // SAFETY: `pick` holds `MAX_ROWS ≥ k` picks; the blocking D2H joins the null stream.
            DeviceBuf::copy_out_raw(b.pick.cast(), k * PICK_BYTES, &mut self.host)?;
        }
        self.last_k = k;
        Ok(self
            .host
            .chunks_exact(PICK_BYTES)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// The batched layer (stage 2): the per-row fronts, the heavy readers once for all rows, the
/// per-row backs — each per-row piece the serial code's own, on the row swapped in.
impl<'a> Verifier<'_, 'a> {
    fn layer_rows(&mut self, v: Visit, slot: Slot, ctx: &mut [LoopCtx]) -> Result<()> {
        let steps: Vec<LayerStep> = ctx.iter().map(|c| self.eng.step_at(slot, c.pos)).collect();
        let fronts = ctx
            .iter()
            .zip(&steps)
            .enumerate()
            .map(|(r, (c, &s))| self.front(v, s, (r, c)))
            .collect::<Result<Vec<Front>>>()?;
        // The batched projections read row `r` at `inputs₀ + r·hidden`: every row of one visit
        // takes the same T11 branch, so its inputs are the same buffers one row down.
        let hidden = self.eng.cfg.hidden_size;
        for (r, f) in fronts.iter().enumerate() {
            ensure!(
                (0..3).all(|w| f.inputs[w] == fronts[0].inputs[w].wrapping_add(r * hidden)),
                "row {r}'s attention inputs are not row {r} of the batch"
            );
        }
        self.attn_rows(&steps, ctx, &fronts)?;
        self.mlp_rows(&steps, ctx, &fronts)
    }

    /// Row `r`'s serial attention front into row `r` of the input batch: its messages on a looped
    /// visit, the block query, the gates and the norms (T11).
    fn front(&mut self, v: Visit, s: LayerStep, (r, c): (usize, &LoopCtx)) -> Result<Front> {
        let dst = [self.batch.xq, self.batch.xk, self.batch.xv]
            .map(|base| base.wrapping_add(r * self.eng.cfg.hidden_size));
        self.with_row(r, |e| {
            let msg = match v {
                Visit::Looped { i, .. } => Some(e.messages(i, c)?),
                Visit::Plain { .. } | Visit::SavePreLoop | Visit::PassStart { .. } => None,
            };
            let input = LayerIn::of(c, msg);
            let (n, tau, inputs) = e.attn_norms(s, input, dst)?;
            Ok(Front {
                n,
                tau,
                inputs,
                msg,
            })
        })
    }

    /// The q/k/v projections once, each row's attend, the gate and o projections once, then each
    /// row's post-attention convolution and residual (T7) on its own state.
    fn attn_rows(
        &mut self,
        steps: &[LayerStep],
        ctx: &mut [LoopCtx],
        fronts: &[Front],
    ) -> Result<()> {
        let (b, hidden, layer) = (self.batch, self.eng.cfg.hidden_size, steps[0].layer);
        let rows = AttnRows {
            nrow: ctx.len(),
            inputs: fronts[0].inputs,
            q: b.q,
            k: b.k,
            v: b.v,
            attn: b.attn,
            gate: b.gate,
            out: b.out,
        };
        let eng = &mut *self.eng;
        // SAFETY: every batch buffer holds `MAX_ROWS ≥ k` rows of its width; the pin is live.
        unsafe { attn_project(&eng.pin.layers[layer], &rows, hidden)? };
        for (r, (&step, f)) in steps.iter().zip(fronts).enumerate() {
            let dims = eng.layer_dims(step, f.tau);
            let call = AttnCall {
                step,
                n: f.n,
                tau: f.tau,
                inputs: f.inputs,
                out: b.out.wrapping_add(r * hidden),
            };
            let io = eng.layer_call(layer, &call, &dims);
            // SAFETY: row `r`'s q/k/v were projected above; its attn row is writable.
            unsafe { attend_row(&io, rows.row(r, &dims.attn))? };
        }
        let dims = eng.layer_dims(steps[0], None);
        // SAFETY: as `attn_project`; `attn` now holds every row's attention output.
        unsafe { attn_output(&eng.pin.layers[layer], &rows, &dims.attn, hidden)? };
        for (r, (c, &s)) in ctx.iter_mut().zip(steps).enumerate() {
            let br = b.out.wrapping_add(r * hidden);
            self.with_row(r, |e| e.attn_back(s, c, br))?;
        }
        Ok(())
    }

    /// Each row's MLP front and router, ONE union MoE dispatch, each row's MLP back.
    fn mlp_rows(&mut self, steps: &[LayerStep], ctx: &[LoopCtx], fronts: &[Front]) -> Result<()> {
        let (b, hidden) = (self.batch, self.eng.cfg.hidden_size);
        for (r, (c, f)) in ctx.iter().zip(fronts).enumerate() {
            let xn = b.xn.wrapping_add(r * hidden);
            let input = LayerIn::of(c, f.msg);
            let s = steps[r];
            let scale = self.with_row(r, |e| e.mlp_front(s, input, xn))?;
            self.save_route(r, scale);
        }
        self.moe_union(steps[0].layer, ctx.len())?;
        for (r, &s) in steps.iter().enumerate() {
            let moe = b.moe.wrapping_add(r * hidden);
            self.with_row(r, |e| e.mlp_back(s, moe))?;
        }
        Ok(())
    }

    fn save_route(&mut self, r: usize, scale: f32) {
        let (sel, scores) = (&self.eng.route_sel, &self.eng.route_scores);
        let rr = &mut self.routes[r];
        rr.sel.clear();
        rr.sel.extend_from_slice(sel);
        rr.w.clear();
        rr.w.extend(sel.iter().map(|&e| scores[e] * scale));
    }

    /// ONE range over the union of the `k` rows' picks at `nrow = k`, each row's weight `0` on the
    /// experts it did not pick; per-token accumulators, drained at `k · hidden` per lane.
    fn moe_union(&mut self, layer: usize, k: usize) -> Result<()> {
        self.union.clear();
        for rr in &self.routes[..k] {
            rr.sel.iter().for_each(|&e| push_unique(&mut self.union, e));
        }
        let (routes, union, eng) = (&self.routes[..k], &self.union, &mut *self.eng);
        let st = Stage {
            layer,
            experts: union,
            choice: &eng.route_choice,
            rows: k,
            weight: |i: usize, t: usize| routes[t].weight_of(union[i]),
        };
        let n_res = stage_pool((&mut eng.moe8, &mut eng.pin), st)?;
        let rows = MoeRows {
            x: self.batch.xn,
            out: self.batch.moe,
            rows: k,
        };
        eng.dispatch_moe8(n_res, rows)
    }
}

/// Append `e` unless `v` already holds it — the union keeps each expert's first appearance.
fn push_unique(v: &mut Vec<usize>, e: usize) {
    if !v.contains(&e) {
        v.push(e);
    }
}
