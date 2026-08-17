//! The decode loop: device argmax, greedy generation, and — since M12 — the three shapes a
//! speculating iteration can take. Ported from `old:src/gpu.rs::{argmax_rows, generate}` and
//! its three-arm token loop.
//!
//! Greedy either way: the verify pass DECIDES, so a draft only changes which pass pays for the
//! second row, never which token comes out. The head's own machinery is `mtp.rs`.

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
    /// next MODEL forward; return false to stop early — server mode streams from it and
    /// returns false when the client hangs up, otherwise a closed connection would keep
    /// the sole-tenant GPU busy for the rest of the budget.
    ///
    /// **"Before the next model forward" is exact, and under `--mtp` it is not "immediately".**
    /// An ACCEPTED speculative pass resolves two positions at once, and the head's draft for
    /// the position after them is taken inside the same `step` — so the earlier of the two
    /// tokens reaches `on_tok` one head pass later than it was decided. That is the reference
    /// engine's ordering, kept because the draft's inputs (`x` rows 0 and 1) are live only
    /// until the next pass overwrites them. The cost is that a client which hung up mid-accept
    /// is noticed one draft late; the alternative is re-running the head to recover the state.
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
        let (hit0, miss0, dsa0, decode_wall) = rivoli_backend::block_on(async {
            let mut pos = self.prefill(spec.prompt).await?;
            // Stats describe steady-state DECODE, not the cold prefill.
            let (hit0, miss0) = (self.hits(), self.misses());
            // Same reason as hit0/miss0 one line up: what this CALL selected, not what the
            // process has selected since it started. A served engine answers many requests.
            let dsa0 = self.dsa_mark();
            let decode_wall = std::time::Instant::now();
            // `cur` is the token AT `pos`, decided but not yet fed through the model; `x`
            // row 0 holds h_{pos-1} and, when speculating, the head's KV is filled through
            // row pos-1 so `draft` is its prediction for pos+1 made from that same h.
            let mut cur = self.argmax()?;
            let mut draft = match self.speculating() {
                true => self.next_draft(&[cur], pos).await?,
                false => None,
            };
            while emit.offer(cur, on_tok) {
                let next = self.step(Step::at(cur, pos, draft)).await?;
                // Bound trace loss to one iteration: `Drop` on the sink is not a guarantee
                // when a run is killed, and a trace costs a sole-tenant GPU tens of minutes.
                self.flush_trace()?;
                (cur, pos, draft) = (next.cur, next.pos, next.draft);
                // An ACCEPTED draft produced two tokens, and the earlier of them is offered
                // HERE rather than inside `step` — the emission protocol has one author and it
                // is this loop. Ordering is the whole point: `extra` sits at `pos`, `cur` at
                // `pos + 1`, so it must reach `emit` before the next iteration's `offer`.
                if let Some(t) = next.extra
                    && !emit.offer(t, on_tok)
                {
                    break;
                }
            }
            Ok::<_, anyhow::Error>((hit0, miss0, dsa0, decode_wall.elapsed()))
        })?;
        let (ids, stats) = emit.finish(decode_wall, self.hits() - hit0, self.misses() - miss0);
        self.report_mtp(ids.len(), stats.decode_s);
        self.report_dsa(dsa0);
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
    ///
    /// **This takes no emitter and no sink.** An accepted pass produces a second token, and it
    /// comes back as [`Step::extra`] for the loop to offer: "is this token output, and may the
    /// run continue" is `Emit`'s question and `generate`'s to ask, and threading the emitter
    /// down here would give it a second asker.
    async fn step(&mut self, s: Step) -> Result<Step> {
        let (cur, pos) = (s.cur, s.pos);
        let Some(d) = s.draft else {
            self.forward(cur, pos).await?;
            return Ok(Step::at(self.argmax()?, pos + 1, None));
        };
        // `d` came out of `mtp_draft`, which refuses on an engine with no MTP state, so
        // `is_some_and` cannot silently gate everything out here.
        if self.mtp.as_ref().is_some_and(|m| d.conf < m.head.min_conf) {
            self.forward(cur, pos).await?;
            let t1 = self.argmax()?;
            self.score_draft(d.tok == t1, d.conf);
            // The same call the reject path makes: the head's KV must stay hole-free, and `x`
            // row 0 holds h_pos for it to consume.
            let draft = self.next_draft(&[t1], pos + 1).await?;
            return Ok(Step::at(t1, pos + 1, draft));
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
        let draft = match ok {
            false => self.next_draft(&[t1], pos + 1).await?,
            true => self.next_draft(&[t1, t2], pos + 1).await?,
        };
        if !ok {
            return Ok(Step::at(t1, pos + 1, draft));
        }
        // pos+1's KV was computed from the right token, so keep it and take pos+2's token for
        // free. `t1` rides back as `extra` for `generate` to offer; `t2` becomes `cur` and is
        // offered by the next iteration's own `offer`, so the two land in position order.
        Ok(Step {
            cur: t2,
            pos: pos + 2,
            draft,
            extra: Some(t1),
        })
    }

    /// The head's next element(s) — or `None` when the KV slabs have no room for them.
    ///
    /// **The ceiling check belongs HERE and not at `mtp_draft`, because a draft that does not
    /// fit is not an error.** It is the ordinary end of a run: the head writes KV rows
    /// `pos..pos + toks.len()`, and the accept arm's two-row form therefore needs ONE MORE row
    /// than the verify pass that produced it — so a run whose `--ctx` is exactly
    /// `prompt + ngen`, which is the value the CLI's own refusal message teaches a user to
    /// compute, hits `pos + 2 > max_ctx` on its final accepted step. `old:src/gpu.rs:3261` has
    /// the identical unguarded call; found by review here (2026-08-17) rather than in
    /// production, because `old:` had no door that admitted the exact-fit case.
    ///
    /// Returning `None` rather than shortening to one row is the honest answer: at that point
    /// the loop has at most one token left in it, the draft could never be spent, and dropping
    /// it leaves no hole — the two-row form exists to fill the position an ACCEPT skips over,
    /// and there is no next accept to skip one.
    async fn next_draft(&mut self, toks: &[u32], pos: usize) -> Result<Option<Draft1>> {
        match pos + toks.len() <= self.max_ctx {
            true => Ok(Some(self.mtp_draft(toks, pos).await?)),
            false => Ok(None),
        }
    }
}

/// One iteration's carried state: the token decided but not yet fed, its position, and the
/// head's prediction for the position after it — plus, on an accepted draft, the EARLIER of
/// the two tokens the pass produced.
///
/// A struct rather than a tuple because three of the four are `u32`/`usize` and `(cur, pos)`
/// swapped would compile.
#[derive(Clone, Copy)]
struct Step {
    cur: u32,
    pos: usize,
    draft: Option<Draft1>,
    /// A token that belongs at `pos - 1`, i.e. BEFORE `cur`. `Some` only on the accept arm,
    /// which is the one shape that resolves two positions in one pass. The loop offers it and
    /// then offers `cur` on its next turn, which is what keeps emission in position order.
    extra: Option<u32>,
}

impl Step {
    /// The ordinary shape: one token at one position, nothing held over.
    fn at(cur: u32, pos: usize, draft: Option<Draft1>) -> Self {
        Self {
            cur,
            pos,
            draft,
            extra: None,
        }
    }
}
