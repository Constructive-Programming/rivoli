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
//! `attention::attend_gqa`, which reads `[pos + 1 − n, pos]` — never past its own position — and
//! every position's attend is preceded, in the same `attend_row` and on the same stream, by
//! `kv_paths`'s `launch_kv_scatter` at that position. So the next step at position `q` overwrites
//! slot `q` before anything reads it, and slots above `q` are read only after their own scatter.
//! The windows have no such property (each step's sconv reads the window the previous step left),
//! so they get [`InklingEngine::snapshot_windows`]/[`InklingEngine::restore_windows`] — a
//! [`WindowSnap`] that only a snapshot can produce, so a restore without one does not compile.

use super::attention::{AttnBufs, SmallRows};
use super::decode::{LoopCtx, joined};
use super::engine::{InklingEngine, InklingScratch, PICK_BYTES, sconv_states};
use super::forward::{Shape, copy_dev, p, pc, proj_rows};
use super::geometry::{F32, ScratchSizes};
use super::passes::GateBufs;
use super::pin::{DenseWeight, InklingLayerPin, LayerSconv};
use super::verify_layer::RowRoute;
use super::verify_tally::{Arm, MAX_ROWS, VerifyRows, check_span};
use crate::device::DeviceBuf;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_backend::{
    GEMV_SPLITK_MIN_IDIM, NULL_STREAM, launch_argmax, launch_logit_softcap, launch_rmsnorm_single,
};

/// Which k-row forward to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyPath {
    /// Every weight reader runs once for all `k` rows: the five fp8 attention projections, the
    /// small bf16 projections (router, MessageGates, rel states, sink, sconv taps), the rel-logit
    /// GEMM, the routed MoE (one union range) and the lm_head. Everything else — the block
    /// queries, norms, elementwise kernels and every cache-crossing write — runs per row with the
    /// single-row kernels, in row order (`verify_layer.rs`).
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

/// The k-row batch buffers, `[MAX_ROWS][width]` each from its own allocation, addressed by the
/// pointers taken when they were allocated (a `DeviceBuf`'s device address never moves).
/// `hipMalloc` bases are 256-aligned and every activation width is a multiple of 4 f32 —
/// `Verifier::verify` checks it before a batched step — so every row sits at the 16-byte
/// alignment `launch_gemv_bf16`'s per-row identity needs. The logit rows (200058 wide) are not
/// 16-aligned past row 0, which only the lm_head GEMV's OUTPUT and the two scalar kernels after it
/// (`logit_softcap`, `argmax`) see.
#[derive(Clone, Copy)]
pub(super) struct Batch {
    pub xq: *mut f32,
    pub xk: *mut f32,
    pub xv: *mut f32,
    /// The attention sub-block's rows, small projections included.
    pub attn: AttnBufs,
    /// The block queries (`3·hidden` per row) and the MessageGates' outputs (q/k/v; the MLP's
    /// reuses `tmp[0]`) and scratch.
    pub res: *mut f32,
    pub tmp: [*mut f32; 3],
    pub gates: GateBufs,
    pub xn: *mut f32,
    /// The router's logits, `n_routed_experts` per row.
    pub router: *mut f32,
    pub moe: *mut f32,
    pub logits: *mut f32,
    pub pick: *mut f32,
    /// The activation row width every `[k][hidden]` buffer is laid out at.
    pub hidden: usize,
}

impl Batch {
    /// Row `r` of a `[k][hidden]` buffer.
    pub fn row(&self, base: *mut f32, r: usize) -> *mut f32 {
        base.wrapping_add(r * self.hidden)
    }

    /// Row `r` of the block queries, `3·hidden` per row (a full layer's three).
    pub fn res_row(&self, r: usize) -> *mut f32 {
        self.res.wrapping_add(r * 3 * self.hidden)
    }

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
            attn: AttnBufs {
                q: rows(s.qd)?,
                k: rows(s.kv_vec)?,
                v: rows(s.kv_vec)?,
                attn: rows(s.qd)?,
                gate: rows(s.qd)?,
                out: rows(s.residual)?,
                small: SmallRows {
                    states: rows(s.rel_states)?,
                    sink: rows(s.sink)?,
                    dyn_k: rows(s.dyn_taps)?,
                    dyn_v: rows(s.dyn_taps)?,
                    logits: rows(s.rel_logits)?,
                },
            },
            res: rows(3 * s.residual)?,
            tmp: [rows(s.residual)?, rows(s.residual)?, rows(s.residual)?],
            gates: GateBufs {
                cat: rows(2 * s.residual)?,
                low: rows(s.gate_low)?,
                f: rows(s.residual)?,
                g: rows(s.residual)?,
            },
            xn: rows(s.residual)?,
            router: rows(s.router)?,
            moe: rows(s.residual)?,
            logits: rows(s.logits)?,
            pick: rows(PICK_BYTES)?,
            hidden: s.residual / F32,
        })
    }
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
    pub(super) eng: &'e mut InklingEngine<'a>,
    rows: Vec<RowState>,
    pub(super) batch: Batch,
    /// Owns every buffer `batch` points into.
    _owned: Vec<DeviceBuf>,
    pub(super) routes: Vec<RowRoute>,
    pub(super) union: Vec<usize>,
    pub(super) host: Vec<u8>,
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
    ///   keeps serial decode's 16-byte alignment (`launch_gemv_bf16`'s per-row contract);
    /// - every layer's small projections producing exactly the row stride their consumers read
    ///   (`row_strides`).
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
        // hidden (q/k/v/gate, rel, sink, taps, router, lm_head) and q (o_proj) — every input a
        // batched GEMV reads by rows; the gates' 2·hidden and rank are checked per layer below.
        let widths = [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim];
        ensure!(
            widths.iter().all(|w| w.is_multiple_of(4)),
            "batched activation widths {widths:?} must be multiples of 4 f32"
        );
        eng.pin
            .layers
            .iter()
            .enumerate()
            .try_for_each(|(l, lp)| row_strides(lp, cfg).with_context(|| format!("layer {l}")))
    }

    /// Run `f` with row `r`'s slot swapped into the live scratch, then swap it back.
    pub(super) fn with_row<T>(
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

/// One layer's batched small projections against the row stride each consumer assumes — the
/// output rows land at `r·stride` and the next kernel reads them there, so a placed weight whose
/// `o_dim` disagreed would shift every row past the first. The MessageGate rank is read off the
/// placed tensors, as `message_gate_rows` reads it, and must keep its `[k][rank]` rows aligned.
fn row_strides(lp: &InklingLayerPin, cfg: &InklingTextConfig) -> Result<()> {
    let (heads, hidden) = (cfg.num_attention_heads, cfg.hidden_size);
    let taps = cfg.num_key_value_heads * cfg.sconv_kernel_size;
    let mut want = vec![
        ("rel_linear", lp.rel_linear.o_dim, heads * cfg.d_rel),
        ("sink", lp.sink.o_dim, heads),
        ("router", lp.router.o_dim, cfg.n_routed_experts),
    ];
    if let LayerSconv::Dynamic { k_proj, v_proj, .. } = lp.sconv {
        want.extend([
            ("k taps", k_proj.o_dim, taps),
            ("v taps", v_proj.o_dim, taps),
        ]);
    }
    for g in lp.message_gates.iter().flatten() {
        let rank = g.forget.i_dim;
        ensure!(
            rank.is_multiple_of(4),
            "MessageGate rank {rank} is not a multiple of 4 f32"
        );
        want.extend([
            ("gate down", g.down.o_dim, rank),
            ("gate gain rank", g.gain.i_dim, rank),
            ("gate forget", g.forget.o_dim, hidden),
            ("gate gain", g.gain.o_dim, hidden),
        ]);
    }
    for (name, got, stride) in want {
        ensure!(
            got == stride,
            "{name} projects {got} per row; its consumer reads rows of {stride}"
        );
    }
    Ok(())
}
