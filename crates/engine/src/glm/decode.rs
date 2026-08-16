//! The decode loop: device argmax and greedy generation. Ported from
//! `old:src/gpu.rs::{argmax_rows, generate}` — greedy only at M4 (MTP deferred past
//! parity; the `Rows` dimension the verify pass rides is designed in everywhere else,
//! so nothing is foreclosed).

use super::MAXROW;
use super::engine::{ARGMAX_BYTES, GlmEngine};
use super::forward::Span;
use super::mtp::Draft1;
use anyhow::{Result, bail, ensure};
use rivoli_backend::launch_argmax;
// The request and result shapes live at the seam, not here: neither names anything
// GLM-shaped, and `Engine::generate` must be able to name both in a build where this
// module does not exist at all.
use crate::seam::{DecodeStats, Emit, GenSpec};

impl GlmEngine<'_> {
    /// Greedy argmax over each of the pass's `n` logit rows — reduced ON DEVICE, so
    /// only [`ARGMAX_BYTES`] come back per pass however many rows it carried. The
    /// kernel reproduces the host fold exactly (strict `>`: ties keep the lowest
    /// index, NaN never wins), returning `logits[best]` so the finiteness bail is the
    /// same `!value.is_finite()` check.
    pub(super) fn argmax_rows(&mut self, n: usize) -> Result<[u32; MAXROW]> {
        debug_assert!((1..=MAXROW).contains(&n));
        for r in 0..n {
            // SAFETY: logits is MAXROW·vocab device f32 (written + joined); argmax_dev
            // owns ARGMAX_BYTES, and r < n ≤ MAXROW keeps both slots in bounds.
            unsafe {
                launch_argmax(
                    (self.logits.ptr() as *const f32).add(r * self.cfg.vocab),
                    self.cfg.vocab,
                    self.argmax_dev.ptr_mut().add(r * 8) as *mut i32,
                    self.argmax_dev.ptr_mut().add(r * 8 + 4) as *mut f32,
                )?;
            }
        }
        // The one blocking call the whole tail phase hides behind: this D2H drains the
        // final rmsnorm, lm_head AND argmax.
        self.argmax_dev.copy_out_into(&mut self.argmax_host)?;
        debug_assert_eq!(
            self.argmax_host.len(),
            ARGMAX_BYTES,
            "argmax result must be MAXROW*[idx | val] + a nonfinite tag"
        );
        let word = |o: usize| {
            let b = &self.argmax_host[o..o + 4];
            [b[0], b[1], b[2], b[3]]
        };
        let mut out = [0u32; MAXROW];
        for (r, o) in out.iter_mut().enumerate().take(n) {
            let idx = i32::from_le_bytes(word(r * 8));
            let val = f32::from_le_bytes(word(r * 8 + 4));
            if !val.is_finite() {
                // The tag rode the same D2H, so this costs nothing and turns
                // "somewhere in 78 layers x every position" into a coordinate.
                let tag = u32::from_le_bytes(word(MAXROW * 8));
                let where_ = if tag == 0 {
                    "no layer residual was non-finite — the fault is AFTER the last \
                     layer (final rmsnorm, lm_head or argmax itself), not in the \
                     MoE/attention stack"
                        .to_string()
                } else {
                    format!(
                        "first non-finite residual at pos={} layer={}",
                        (tag - 1) / 256,
                        (tag - 1) % 256
                    )
                };
                bail!("logits are non-finite (NaN/Inf in the GPU forward pass), row {r}: {where_}");
            }
            debug_assert!(idx >= 0, "argmax returned negative index {idx}");
            *o = idx as u32;
        }
        Ok(out)
    }

    /// Row 0's argmax — the next token on the sequential path.
    fn argmax(&mut self) -> Result<u32> {
        Ok(self.argmax_rows(1)?[0])
    }

    /// The prompt through the model (layer-major when possible), returning the decode
    /// start position. The prefill's OWN cost is reported here, before `generate`
    /// rebases the counters — those exist precisely to EXCLUDE the prefill from the
    /// decode stats, so without this line the phase doing 6.4x the reads would never
    /// report one of them; `reads/token` is the comparable figure across prompt
    /// lengths.
    async fn prefill(&mut self, prompt: &[u32]) -> Result<usize> {
        let wall = std::time::Instant::now();
        let mut pos = 0;
        if self.layer_major_prefill {
            self.prefill_layer_major(prompt).await?;
            pos = prompt.len();
        } else {
            for &tok in prompt {
                self.forward(tok, pos).await?;
                // The head's KV alongside the model's, since a draft attends over it from
                // position 1 and no pass would otherwise write those rows. Element `i` is
                // `(h_i, emb(t_{i+1}))` AT POSITION `i+1`, so the prompt supplies every
                // element but the last, whose successor has not been sampled yet — and
                // token-major leaves `h_i` in `x` row 0, which is the `x_off` below.
                //
                // Unreachable in practice: this branch runs only under `--trace`, and
                // `--mtp --trace` is refused at the CLI (a draft's routed picks would land in
                // the capture as if they were a real layer's). Written anyway, because
                // `prefill` is not the place to encode a refusal that lives elsewhere.
                if self.speculating()
                    && let Some(&next) = prompt.get(pos + 1)
                {
                    self.mtp_fill(&[next], pos + 1, 0).await?;
                }
                pos += 1;
            }
        }
        let (h, m) = (self.hits(), self.misses());
        tracing::info!(
            "PREFILL: {} tokens in {:.1} s ({}) | {m} expert reads, {:.2}/token | {h} \
             hits, {:.1}%",
            prompt.len(),
            wall.elapsed().as_secs_f64(),
            match self.layer_major_prefill {
                true => "layer-major",
                false => "token-major",
            },
            m as f64 / prompt.len() as f64,
            100.0 * h as f64 / (h + m).max(1) as f64,
        );
        Ok(pos)
    }

    /// Greedy-decode up to `spec.ngen` tokens continuing `spec.prompt`, stopping on any
    /// `spec.eos`. `on_tok` is called with each token the moment it lands, BEFORE the
    /// next forward; return false to stop early — server mode streams from it and
    /// returns false when the client hangs up, otherwise a closed connection would keep
    /// the sole-tenant GPU busy for the rest of the budget.
    ///
    /// The decode is ONE async flow: prefill (warm-up) then the token loop, driven by a
    /// single current-thread runtime — `forward` awaits the expert stream inline, so
    /// there is no per-layer block_on. The token loop is serial by data dependency
    /// (T+1 needs T's argmax), except where a draft breaks that dependency — see
    /// [`GlmEngine::step`] for the three shapes a speculating iteration can take.
    pub fn generate(
        &mut self,
        spec: GenSpec<'_>,
        on_tok: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, DecodeStats)> {
        ensure!(!spec.prompt.is_empty(), "empty prompt");
        // The emission protocol — which tokens are output, and when the run may continue —
        // is [`Emit`]'s, shared with every other arm. What stays here is this loop's own
        // shape: one `block_on` around the whole flow, because `forward` awaits the expert
        // stream inline and a per-layer `block_on` is what that avoids.
        let mut emit = Emit::new(&spec);
        let (hit0, miss0, decode_wall) = rivoli_backend::block_on(async {
            let mut pos = self.prefill(spec.prompt).await?;
            // Stats describe steady-state DECODE, not the cold prefill.
            let (hit0, miss0) = (self.hits(), self.misses());
            let decode_wall = std::time::Instant::now();
            // `cur` is the token AT `pos`, decided but not yet fed through the model; `x`
            // row 0 holds h_{pos-1} and, when speculating, the head's KV is filled through
            // row pos-1 so `draft` is its prediction for pos+1 made from that same h.
            let mut cur = self.argmax()?;
            let mut draft = match self.speculating() {
                true => Some(self.mtp_draft(&[cur], pos).await?),
                false => None,
            };
            while emit.offer(cur, on_tok) {
                let here = Step {
                    cur,
                    pos,
                    draft,
                    stop: false,
                };
                let next = self.step(here, &mut emit, &mut *on_tok).await?;
                // Bound trace loss to one iteration: `Drop` on the sink is not a guarantee
                // when a run is killed, and a trace costs a sole-tenant GPU tens of minutes.
                self.flush_trace()?;
                (cur, pos, draft) = (next.cur, next.pos, next.draft);
                if next.stop {
                    break;
                }
            }
            Ok::<_, anyhow::Error>((hit0, miss0, decode_wall.elapsed()))
        })?;
        let (ids, stats) = emit.finish(decode_wall, self.hits() - hit0, self.misses() - miss0);
        self.report_mtp(ids.len(), stats.decode_s);
        Ok((ids, stats))
    }

    /// ONE decode iteration, in whichever of the three shapes this step qualifies for.
    ///
    /// **No draft** — `--mtp` off. One row, one token; the sequential loop.
    ///
    /// **Gated out** — a draft exists but the head is not confident enough for a verify pass to
    /// pay for itself, so run one row and take one token. The draft is already computed and is
    /// SCORED anyway: a plain pass yields the same `t1` the verify pass would have, so the
    /// histogram stays honest for free. Output is unaffected either way — both paths are
    /// exact, and the gate moves only which of them pays for the second row.
    ///
    /// **The verify pass** — two rows, the real token at `pos` and the draft at `pos + 1`,
    /// through one read of every weight. Row 0's logits give the TRUE token at pos+1; row 1's
    /// give the true token at pos+2 — but only if the draft it was computed from was right,
    /// which is exactly what comparing row 0's answer to the draft tests.
    ///
    /// **Rejecting is not advancing `pos`.** Row 1's KV at pos+1 stays where it is and the next
    /// pass overwrites it: `append_kv` writes by position and `attend` reads `0..nr`, so there
    /// is nothing to compact. What is NOT rolled back is the expert pool — the rejected row's
    /// fetched bytes stay cached, which is the favourable direction.
    async fn step(
        &mut self,
        s: Step,
        emit: &mut Emit<'_>,
        on_tok: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Step> {
        let (cur, pos) = (s.cur, s.pos);
        let Some(d) = s.draft else {
            self.forward(cur, pos).await?;
            return Ok(Step {
                cur: self.argmax()?,
                pos: pos + 1,
                draft: None,
                ..s
            });
        };
        let min_conf = match &self.mtp {
            Some(m) => m.min_conf,
            None => anyhow::bail!("a draft exists but the engine carries no MTP state"),
        };
        if d.conf < min_conf {
            self.forward(cur, pos).await?;
            let t1 = self.argmax()?;
            self.score_draft(d.tok == t1, d.conf);
            // The same call the reject path makes: the head's KV must stay hole-free, and `x`
            // row 0 holds h_pos for it to consume.
            let draft = self.mtp_draft(&[t1], pos + 1).await?;
            return Ok(Step {
                cur: t1,
                pos: pos + 1,
                draft: Some(draft),
                ..s
            });
        }
        let span = Span::whole(self.cfg.n_layers, 2);
        self.forward_inner(&[cur, d.tok], pos, span).await?;
        let rows = self.argmax_rows(2)?;
        let (t1, t2) = (rows[0], rows[1]);
        let ok = d.tok == t1;
        if let Some(m) = &mut self.mtp {
            m.verify += 1;
        }
        self.score_draft(ok, d.conf);
        // The head's element at pos+1 — needed whether or not the draft held: on a reject it
        // IS the next draft, and on an accept it is the KV row that pos+2's draft will attend
        // over. Batched with pos+2's element on an accept, since both inputs are now known
        // (rows 0 and 1 of `x` are h_pos and h_{pos+1}).
        let draft = Some(match ok {
            false => self.mtp_draft(&[t1], pos + 1).await?,
            true => self.mtp_draft(&[t1, t2], pos + 1).await?,
        });
        if !ok {
            return Ok(Step {
                cur: t1,
                pos: pos + 1,
                draft,
                ..s
            });
        }
        // pos+1's KV was computed from the right token, so keep it and take pos+2's token for
        // free. `emit` owns the budget and the stop tokens, so a second emission inside one
        // iteration cannot overrun `ngen` — but it CAN end the run, which is what `stop` says.
        Ok(Step {
            cur: t2,
            pos: pos + 2,
            draft,
            stop: !emit.offer(t1, on_tok),
        })
    }
}

/// One iteration's carried state: the token decided but not yet fed, its position, the head's
/// prediction for the position after it, and whether the run ended mid-iteration.
///
/// A struct rather than a tuple because a speculative iteration returns FOUR things and three
/// of them are `u32`/`usize` — `(cur, pos)` swapped would compile, and a `..s` update in the
/// three arms below is how each says "this shape changes only these fields".
#[derive(Clone, Copy)]
struct Step {
    cur: u32,
    pos: usize,
    draft: Option<Draft1>,
    /// Set only by the accept arm, which is the one shape that emits a token from INSIDE the
    /// iteration and can therefore hit the budget or a stop token before the loop's own
    /// `offer` runs again.
    stop: bool,
}
