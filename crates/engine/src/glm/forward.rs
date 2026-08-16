//! The GLM forward pass: the pass/span vocabulary, the layer loop, and the tail.
//! Ported from `old:src/gpu.rs`'s layer loop under the M4 narrowings — dense attention
//! only, one routed format, no MTP. The sublayers live in their own modules
//! (`attn.rs`, `mlp.rs`); this file owns the ORDER: embed → layers → tail, and the
//! two joins every layer pays.

use super::MAXROW;
use super::engine::GlmEngine;
use super::mtp::Draft;
use crate::glm::pin::LayerMlp;
use anyhow::{Result, ensure};
use rivoli_backend::{
    NULL_STREAM, device_sync, launch_embed_i8_row, launch_flag_nonfinite, launch_gemv_f32,
    launch_gemv_i8, launch_rmsnorm_single,
};

/// One pass's slice of the model. `x_off` applies to `x` ONLY — every other scratch
/// buffer is `MAXROW` rows starting at 0. `tail` runs the final norm → lm_head on the
/// LAST `tail` rows; 0 skips it, which is what makes layer-major prefill affordable
/// (logits are 620 KB per row at this vocab and only the prompt's final row is read).
#[derive(Clone)]
pub(super) struct Span {
    pub layers: std::ops::Range<usize>,
    pub x_off: usize,
    pub tail: usize,
    /// Whether this is the main model's pass or the draft head's. See [`Draft`] for the three
    /// things it decides that `layers` cannot say.
    ///
    /// **`old:` carried this as a separate parameter and documented `layers` as "ignored under
    /// `Draft::Head`".** A field the caller must fill and the callee must ignore is a field
    /// that can disagree with itself, so here the head's range is REAL — [`Span::head`] sets
    /// `n_layers..n_layers + 1`, the loop runs it like any other range, and there is nothing
    /// to ignore.
    pub draft: Draft,
}

impl Span {
    /// The decode shape: the whole model at row 0, logits for every row of the pass.
    pub(super) fn whole(n_layers: usize, tail: usize) -> Self {
        Self {
            layers: 0..n_layers,
            x_off: 0,
            tail,
            draft: Draft::No,
        }
    }

    /// The draft shape: the MTP head alone, which is pinned at layer `n_layers`.
    ///
    /// `x_off` is where in the MAIN model's residual stream this pass's hidden states live —
    /// under layer-major prefill that is wherever the token sits in the prompt-wide `x`. The
    /// head's OWN residual is `MAXROW` rows and always starts at 0, which is why nothing else
    /// in the pass carries an offset.
    pub(super) fn head(n_layers: usize, x_off: usize, tail: usize) -> Self {
        Self {
            layers: n_layers..n_layers + 1,
            x_off,
            tail,
            draft: Draft::Head,
        }
    }
}

/// The passes a layer-major prefill runs, in order: `(layer, first row, rows, tail)`.
///
/// Split out so the ordering contract is testable without a GPU, because every part of
/// it is load-bearing: layers must ascend (layer L reads what L−1 wrote), rows must
/// ascend within a layer (row `r` attends over the KV rows the passes before it
/// appended), every `(layer, row)` appears exactly once, and the tail fires on the LAST
/// row of the LAST layer and nowhere else.
pub(super) fn layer_major_schedule(
    n: usize,
    n_layers: usize,
    width: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..n_layers).flat_map(move |l| {
        (0..n).step_by(width).map(move |lo| {
            let rows = (lo + width).min(n) - lo;
            let last = l + 1 == n_layers && lo + rows == n;
            (l, lo, rows, usize::from(last))
        })
    })
}

/// One pass's row geometry, threaded through every phase.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    pub pos: usize,
    pub nrow: usize,
}

/// This pass's residual-row pointer — `x` offset to the pass's first row. Copy, so the
/// phases can hold it across `&mut self` calls without borrowing `self.x`.
#[derive(Clone, Copy)]
pub(super) struct ResidualBase(pub *mut f32);

/// A row-wise rmsnorm's operands: `dst[r] = rmsnorm(src[r], w)`.
#[derive(Clone, Copy)]
pub(super) struct RowNorm {
    pub src: *const f32,
    pub w: *const f32,
    pub dst: *mut f32,
}

impl GlmEngine<'_> {
    /// One decode step: `token` at `pos`, whole model, logits for the row.
    pub(super) async fn forward(&mut self, token: u32, pos: usize) -> Result<()> {
        let span = Span::whole(self.cfg.n_layers, 1);
        self.forward_inner(&[token], pos, span).await
    }

    /// Prefill LAYER-MAJOR: every prompt token through layer L before any token reaches
    /// layer L+1. Same arithmetic in a different order — token-major re-fetches layer
    /// L's experts per token (154.75 reads/token measured over a 769-token prompt);
    /// layer-major reads each `(layer, expert)` once (24.02/token, the compulsory
    /// floor). Legality rests on one property: layer L for all tokens needs only layer
    /// L−1 for all tokens — row `r` attends over `pos + r + 1` KV rows, and every row
    /// below it appended its KV in an earlier (or the same) rows. The differing row
    /// count IS the causal mask.
    pub(super) async fn prefill_layer_major(&mut self, ids: &[u32]) -> Result<()> {
        let n_layers = self.cfg.n_layers;
        for (l, lo, rows, tail) in layer_major_schedule(ids.len(), n_layers, MAXROW) {
            let span = Span {
                layers: l..l + 1,
                x_off: lo,
                tail,
                draft: Draft::No,
            };
            self.forward_inner(&ids[lo..lo + rows], lo, span).await?;
        }
        // The head's KV over the prompt, layer-major for the same reason the model was: the
        // MTP head is a full MoE layer and streams its 8 picks like any other, so walking it
        // token by token would add ~8 reads/token back onto a prefill that just spent the
        // whole change getting down to 24.
        //
        // Element `i` is `(h_i, emb(t_{i+1}))` AT POSITION `i+1`, so the prompt supplies every
        // element but the last — hence `ids[1..]` read against `x` rows `0..`. This runs
        // BEFORE the row-0 normalisation below, because it reads the prompt-wide residual
        // stream in the layout layer-major prefill left it in.
        if self.speculating() && ids.len() >= 2 {
            for (c, chunk) in ids[1..].chunks(MAXROW).enumerate() {
                let lo = c * MAXROW;
                self.mtp_fill(chunk, lo + 1, lo).await?;
            }
        }
        // Normalise the residual stream back to the shape every other caller assumes:
        // row 0 holds the LIVE hidden state (a layer-major prefill left it in row n-1).
        // ponytail: 24 KB round-tripped through the host, once per prefill, rather than
        // a device-to-device copy primitive for this one call. The end-of-layer
        // `device_sync` inside the last pass already retired every writer.
        let row = self.cfg.hidden * 4;
        let mut last = Vec::with_capacity(row);
        // SAFETY: `x` holds `x_rows * hidden` f32 and every pass above bounded
        // `ids.len()` by `x_rows`; the sync closing the last pass retired its writer.
        unsafe {
            let src = self.x.ptr().add((ids.len() - 1) * row);
            crate::device::DeviceBuf::copy_out_raw(src, row, &mut last)?;
        }
        self.x.copy_in_at(0, &last)?;
        Ok(())
    }

    /// The pass over `span`. `tokens[r]` sits at position `pos + r`; every device
    /// buffer is row-minor so batched kernels take a row count and the rest launch `R`
    /// times at an offset — `tokens.len() == 1` reproduces the unbatched pass exactly.
    pub(super) async fn forward_inner(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: Span,
    ) -> Result<()> {
        let nrow = tokens.len();
        let rows = Rows { pos, nrow };
        self.check_bounds(rows, &span)?;
        // The head's entry runs FIRST and ends by swapping its own residual buffer into `x`:
        // the last read of the main model's hidden state is the hnorm inside it, so every
        // pointer taken after this line addresses the head's stream at row 0.
        if span.draft == Draft::Head {
            self.head_entry(tokens, span.x_off)?;
        }
        // A head pass is always at row 0 — `head_entry` already read the main model's state at
        // the real offset, and swapped in a MAXROW-wide buffer that has no other rows.
        let x_off = match span.draft {
            Draft::No => span.x_off,
            Draft::Head => 0,
        };
        // SAFETY: bounded by `check_bounds`' x_off ensure; a head pass uses offset 0 into a
        // MAXROW buffer.
        let xp =
            ResidualBase(unsafe { (self.x.ptr_mut() as *mut f32).add(x_off * self.cfg.hidden) });
        // Embedding row → x, ONLY when this pass starts at layer 0: under layer-major
        // prefill a row visits `forward_inner` once per layer, and re-embedding would
        // overwrite the residual stream with the token it started from. Never on a head
        // pass — `eh_proj`'s output IS its residual-stream input.
        if span.layers.start == 0 && span.draft == Draft::No {
            self.embed_rows(tokens, xp)?;
        }
        let out = self.run_span(&span, rows, xp).await;
        // Give the main model its residual stream back, OUTSIDE any success guard: the swap is
        // bookkeeping the head owes whether or not the pass produced logits, and leaving `x`
        // swapped after an error would hand the next caller the head's buffer.
        if span.draft == Draft::Head
            && let Some(m) = &mut self.mtp
        {
            std::mem::swap(&mut self.x, &mut m.x);
        }
        out
    }

    /// The layers of `span`, then its tail. Split out of [`Self::forward_inner`] so the
    /// residual-stream swap above can wrap it without a guard type or an early return.
    async fn run_span(&mut self, span: &Span, rows: Rows, xp: ResidualBase) -> Result<()> {
        for l in span.layers.clone() {
            self.run_layer(l, rows, xp).await?;
        }
        if span.tail > 0 {
            self.tail(span, rows, xp)?;
        }
        Ok(())
    }

    /// The MTP head's entry: `mtp_x[r] <- eh_proj · [enorm(emb(tokens[r])) ‖ hnorm(x[x_off+r])]`,
    /// then swap `mtp_x` into `x`.
    ///
    /// **The embedding half is FIRST and the hidden-state half second.** This is the
    /// DeepSeek-V3 convention the checkpoint inherits and it is documented NOWHERE in the
    /// artifact, so it was measured: this order drafts at 53.5% acceptance, the swapped one at
    /// 0.0% over 63 drafts (reference engine, 2026-07-31). A 0% arm is what makes 53.5%
    /// readable as "the head works" rather than "the metric is loose". Do not reorder without
    /// re-running that pair.
    fn head_entry(&mut self, tokens: &[u32], x_off: usize) -> Result<()> {
        let (cfg, emb) = (self.cfg, self.pin.embed);
        let eps = cfg.rms_norm_eps as f32;
        let Some(w) = self.pin.mtp else {
            anyhow::bail!(
                "the MTP head's weights are not placed, but a draft pass reached the forward. \
                 `GlmPin::build` places them exactly when `Speculate::Mtp` was asked for."
            )
        };
        // SAFETY: bounded by `check_bounds`' `x_off + nrow <= x_rows`.
        let hp = unsafe { (self.x.ptr() as *const f32).add(x_off * cfg.hidden) };
        let Some(m) = &mut self.mtp else {
            anyhow::bail!("a draft pass reached the forward on an engine with no MTP state")
        };
        let catp = m.cat.ptr_mut() as *mut f32;
        let dst = m.x.ptr_mut() as *mut f32;
        // SAFETY: `cat` is MAXROW·2·hidden f32 scratch and `m.x` MAXROW·hidden; `hp` is the
        // hidden state the previous forward left resident (row r for element pos+r); eh_proj
        // is [hidden, 2·hidden] f32. Every offset is < nrow <= MAXROW.
        unsafe {
            // Per row rather than batched: `cat`'s row stride (2·hidden) differs from the
            // hnorm SOURCE's (hidden), which a single-stride rmsnorm cannot express. Four
            // launches on the one layer the head runs — the eh_proj gemv below IS batched, and
            // that is where the bytes are.
            for (r, &t) in tokens.iter().enumerate() {
                let cr = catp.add(r * 2 * cfg.hidden);
                launch_embed_i8_row(emb.packed, emb.scale, t as usize, cfg.hidden, cr)?;
                launch_rmsnorm_single(cr, w.enorm, cfg.hidden, eps, cr)?; // in place
                let hr = hp.add(r * cfg.hidden);
                launch_rmsnorm_single(hr, w.hnorm, cfg.hidden, eps, cr.add(cfg.hidden))?;
            }
            launch_gemv_f32(
                catp,
                w.eh_proj,
                cfg.hidden,
                2 * cfg.hidden,
                tokens.len(),
                dst,
                NULL_STREAM,
            )?;
        }
        std::mem::swap(&mut self.x, &mut m.x);
        Ok(())
    }

    /// The pass's refusals, each before the fault it prevents: the row bound before the
    /// scratch is indexed, the max_ctx bound before a KV row is written out of the
    /// slabs, the `x` bound BEFORE the offset pointer is formed (`.add()` past the end
    /// of an allocation is UB even when nothing dereferences it).
    fn check_bounds(&self, rows: Rows, span: &Span) -> Result<()> {
        ensure!(
            (1..=MAXROW).contains(&rows.nrow),
            "forward: {} token rows, but the engine's scratch is allocated for {MAXROW}",
            rows.nrow
        );
        ensure!(
            rows.pos + rows.nrow <= self.max_ctx,
            "pos {} + {} rows exceeds engine capacity max_ctx={}",
            rows.pos,
            rows.nrow,
            self.max_ctx
        );
        ensure!(
            span.x_off + rows.nrow <= self.x_rows,
            "forward: residual rows {}..{} but `x` holds {}",
            span.x_off,
            span.x_off + rows.nrow,
            self.x_rows
        );
        ensure!(
            span.tail <= rows.nrow,
            "forward: tail over {} rows of a {}-row pass",
            span.tail,
            rows.nrow
        );
        Ok(())
    }

    /// One embedding row per token into the pass's residual rows.
    fn embed_rows(&mut self, tokens: &[u32], xp: ResidualBase) -> Result<()> {
        let (emb, hidden) = (self.pin.embed, self.cfg.hidden);
        for (r, &t) in tokens.iter().enumerate() {
            // SAFETY: embed resident; xp is this pass's rows, r < nrow.
            unsafe {
                launch_embed_i8_row(
                    emb.packed,
                    emb.scale,
                    t as usize,
                    hidden,
                    xp.0.add(r * hidden),
                )?;
            }
        }
        Ok(())
    }

    /// One layer: attention, the MLP sublayer, the end-of-layer join, and the
    /// non-finite probe. The join protects the reused descs/wexpert/moe_out buffers
    /// before the next layer overwrites them, and surfaces faults.
    async fn run_layer(&mut self, l: usize, rows: Rows, xp: ResidualBase) -> Result<()> {
        self.attention(l, rows, xp)?;
        match &self.pin.layers[l].mlp {
            LayerMlp::Dense(m) => {
                let m = *m; // Copy — ends the &pin borrow
                self.dense_sublayer(m, rows, xp)?;
            }
            LayerMlp::Moe { .. } => self.moe_sublayer(l, rows, xp).await?,
        }
        device_sync()?;
        // Localise a non-finite residual to the earliest (pos, layer) that produced
        // one. `atomicCAS(flag, 0, tag)` keeps the FIRST; tag 0 is reserved for
        // "clean" so the tag is offset by 1. One tiny kernel per layer, no sync.
        // SAFETY: xp nrow·hidden live f32; the flag is 4 bytes inside argmax_dev.
        unsafe {
            launch_flag_nonfinite(
                xp.0,
                rows.nrow * self.cfg.hidden,
                1 + (rows.pos as u32) * 256 + l as u32,
                self.argmax_dev.ptr_mut().add(MAXROW * 8) as *mut u32,
            )?;
        }
        Ok(())
    }

    /// Row-wise rmsnorm: `dst[r] = rmsnorm(src[r], w)` for `r < nrow`. One launch per
    /// row rather than one batched launch, deliberately: rmsnorm is a microsecond
    /// kernel over ≤6144 floats, so the ~2 extra enqueues on a ~5 ms layer are not
    /// worth a second stride argument in the kernel.
    ///
    /// # Safety
    /// `src`/`dst` valid for `nrow * hidden` device f32, `w` a resident norm weight of
    /// `hidden` f32, all live until the next `device_sync`.
    pub(super) unsafe fn norm_rows(&self, n: RowNorm, nrow: usize) -> Result<()> {
        let (d, eps) = (self.cfg.hidden, self.cfg.rms_norm_eps as f32);
        for r in 0..nrow {
            // SAFETY: forwarded from this function's contract; r < nrow keeps both
            // `.add(r * d)` inside the caller's allocations.
            unsafe { launch_rmsnorm_single(n.src.add(r * d), n.w, d, eps, n.dst.add(r * d))? };
        }
        Ok(())
    }

    /// The tail: final norm → lm_head over the LAST `tail` rows, logits landing in rows
    /// `0..tail` — a prefill's closing pass takes 1 and puts the prompt's final row in
    /// row 0, which is where `argmax` already looks. lm_head is the single largest read
    /// in the pass, so the GEMV is batched.
    fn tail(&mut self, span: &Span, rows: Rows, xp: ResidualBase) -> Result<()> {
        let (hidden, head, tail) = (self.cfg.hidden, self.pin.lm_head, span.tail);
        let xnp = self.xn.ptr_mut() as *mut f32;
        // `shared_head.norm` for the MTP head, `model.norm` for the main model. `lm_head`
        // itself is SHARED between them — the checkpoint ships no `shared_head.head.weight`,
        // which is also why a draft's logits are directly comparable to the model's.
        //
        // Falls back to `final_norm` rather than bailing if the head's weights are somehow
        // absent, because a head pass cannot reach here without `head_entry` having already
        // refused: that is a `Draft::Head` invariant, not a case to handle twice.
        let norm = match (span.draft, self.pin.mtp) {
            (Draft::Head, Some(m)) => m.shared_norm,
            _ => self.pin.final_norm,
        };
        // SAFETY: final_norm/lm_head resident; xn/logits device scratch; `tail <= nrow`
        // (checked at entry) keeps the offset inside the rows this pass owns.
        unsafe {
            let last = xp.0.add((rows.nrow - tail) * hidden);
            self.norm_rows(
                RowNorm {
                    src: last,
                    w: norm,
                    dst: xnp,
                },
                tail,
            )?;
            launch_gemv_i8(
                xnp,
                head.packed,
                head.scale,
                head.o_dim,
                head.i_dim,
                tail,
                self.logits.ptr_mut() as *mut f32,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod schedule_tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

    use super::layer_major_schedule;

    /// The whole ordering contract in one walk: layers ascend, rows ascend within a
    /// layer, every (layer, row) appears once, and the tail fires exactly on the last
    /// row of the last layer.
    #[test]
    fn the_layer_major_schedule_covers_every_row_of_every_layer_once_in_order() {
        let (n, n_layers, width) = (7, 3, 2);
        let mut seen = std::collections::HashSet::new();
        let mut tails = 0;
        let mut last: Option<(usize, usize)> = None;
        for (l, lo, rows, tail) in layer_major_schedule(n, n_layers, width) {
            assert!(rows >= 1 && rows <= width);
            if let Some((pl, plo)) = last {
                assert!(l > pl || (l == pl && lo > plo), "passes must ascend");
            }
            last = Some((l, lo));
            for r in lo..lo + rows {
                assert!(seen.insert((l, r)), "(layer {l}, row {r}) visited twice");
            }
            if tail > 0 {
                tails += 1;
                assert_eq!(
                    (l, lo + rows),
                    (n_layers - 1, n),
                    "tail must be the last pass"
                );
            }
        }
        assert_eq!(seen.len(), n * n_layers, "every (layer, row) exactly once");
        assert_eq!(tails, 1, "exactly one tail");
    }

    /// A prompt shorter than a pass is one pass per layer.
    #[test]
    fn a_prompt_shorter_than_a_pass_is_one_pass_per_layer() {
        let passes: Vec<_> = layer_major_schedule(1, 3, 2).collect();
        assert_eq!(passes, vec![(0, 0, 1, 0), (1, 0, 1, 0), (2, 0, 1, 1)]);
    }
}
