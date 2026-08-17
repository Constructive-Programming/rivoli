//! Speculative decode's own state and instrumentation: the head's scratch, the draft pass,
//! the confidence gate's evidence, and the epilogue that reports all three.
//!
//! Ported from `old:src/gpu.rs::{mtp_fill, mtp_draft, score_draft, top1_prob, mtp_bin}` and the
//! `mtp_*` fields of `GpuEngine`. The head's LAYER work is not here — it is an ordinary MoE
//! layer and runs through `forward.rs`/`attn.rs`/`mlp.rs` like every other, which is the
//! design (`MtpPin`'s doc has the argument). What is here is the part that is NOT a layer: the
//! entry projection, the draft's confidence, and the histogram that says whether the gate is
//! reading a real signal.
//!
//! **[`MtpState`] is `Option`-gated at [`crate::glm::engine::GlmEngine::mtp`]**, so a run that
//! did not ask to speculate allocates none of these buffers and accumulates none of these
//! counters. (The free functions beside it — `top1_prob`, `mtp_bin` — are pure and are not
//! gated by anything; an earlier draft of this paragraph said "everything in this file", which
//! was not true of them.) That gating is why [`crate::seam::Speculate`] is a startup input and not a
//! per-request one.
//!
//! That is CONSISTENT with P6 rather than an instance of it, and the distinction matters
//! because P6 has an invariant attached (INV-8). P6 says `partition()` has no architecture
//! parameter — the pin is a function of free memory. `--mtp` does not change that rule: it
//! lengthens the ORDERED UNIT LIST (the head's 256 experts append at the tail, layer-major)
//! and raises the FLOOR by one layer of resident weights plus a KV slab. Both are inputs the
//! partition already takes. What it does mean for a user is that `--mtp` can push a
//! `--max-mem` that worked yesterday below the floor, and the pin then REFUSES with the
//! arithmetic rather than degrading — which is P6 working, not P6 broken.

use super::MAXROW;
use super::engine::GlmEngine;
use super::forward::Span;
use super::pin::MtpPin;
use crate::device::DeviceBuf;
use anyhow::{Result, ensure};
use rivoli_artifact::glm_config::ModelConfig;

/// Confidence bins the accept rate is bucketed into: `[0,.2) [.2,.4) … [.8,1]`.
///
/// Five, not more: the question the histogram answers is "does the head's own top-1
/// probability SEPARATE accepted drafts from rejected ones well enough to gate on", and with a
/// few hundred drafts in a bench run finer bins have single-digit counts that read as noise.
pub(super) const MTP_BINS: usize = 5;

/// Which bin a draft's confidence falls in. `min(MTP_BINS - 1)` because a top-1 probability of
/// exactly 1.0 would otherwise index past the end.
pub(super) fn mtp_bin(conf: f32) -> usize {
    ((conf * MTP_BINS as f32) as usize).min(MTP_BINS - 1)
}

/// `softmax(logits)[argmax]` from a raw f32 logit vector — the draft head's confidence in its
/// own pick, and the only free signal a speculate-or-not gate could read.
///
/// **This CAN return NaN, and the caller must check.** `max` ignores NaN (that is true of
/// `f32::max` and `f64::max` alike), so a row with a finite maximum and a NaN anywhere else
/// folds to a finite `max`, then one `exp(NaN - max)` term makes `sum` NaN and `1.0 / sum`
/// NaN. `conf < min_conf` on NaN is FALSE, i.e. "confident enough, speculate" — a poisoned
/// draft promoted to a high-confidence one, and `mtp_bin(NaN)` filing it in bin 0.
///
/// `argmax_rows` does NOT rule that out. It bails on `!logits[best].is_finite()`, which is the
/// MAXIMUM element and says nothing about the other 154,879. (An earlier version of this
/// comment claimed it did; review 2026-08-17 measured the claim against `decode.rs` and it was
/// false — the repo's most common finding, a comment asserting a check nothing performs.) The
/// real guard is [`GlmEngine::mtp_draft`]'s `ensure!` on the value this returns.
///
/// The f64 accumulator is here for the ordinary reason and not for NaN: `exp` of a shifted
/// logit underflows f32 sooner.
pub(super) fn top1_prob(bytes: &[u8]) -> f32 {
    let l = |c: &[u8]| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let max = bytes
        .chunks_exact(4)
        .map(l)
        .fold(f64::NEG_INFINITY, f64::max);
    // Shifted so the largest term is exp(0)=1; the sum is then >= 1 and 1/sum is the top-1
    // probability without ever forming the full softmax.
    let sum: f64 = bytes.chunks_exact(4).map(|c| (l(c) - max).exp()).sum();
    (1.0 / sum) as f32
}

/// One draft: the token the head predicted for the next position, and how sure it was.
#[derive(Clone, Copy)]
pub(super) struct Draft1 {
    pub tok: u32,
    pub conf: f32,
}

/// Everything a speculating run owns that a sequential one does not.
///
/// One struct behind one `Option` rather than nine `Option`-less fields on `GlmEngine`: the
/// buffers are the expensive half (a `2·MAXROW·hidden` f32 concat plus the head's own residual
/// stream) and the counters are the half that must not silently accumulate on a run that never
/// speculated — a histogram with entries on a `--mtp`-off run is a bug this shape cannot have.
pub(super) struct MtpState {
    /// `[MAXROW][2·hidden]` — the `[enorm(emb) ‖ hnorm(h)]` concatenation `eh_proj` consumes.
    pub(super) cat: DeviceBuf,
    /// `[MAXROW][hidden]` — the head's OWN residual stream, swapped with the engine's `x` for
    /// the duration of a head pass so every sublayer addresses row 0 as usual.
    pub(super) x: DeviceBuf,
    /// Draft-logit D2H staging (`nrow · vocab` f32 as bytes).
    pub(super) logits_host: Vec<u8>,
    /// The head's placed weights AND the gate threshold they were placed with — one value,
    /// copied off the pin at construction, so nothing downstream has to ask two questions to
    /// find out whether this run speculates. See [`MtpPin`].
    pub(super) head: MtpPin,
    /// Drafts produced, and drafts that matched the main model's next argmax. Every iteration
    /// scores exactly one draft — gated out or not — so `seen` IS the pass count and
    /// `generated / seen` is the measured speedup over a sequential loop.
    pub(super) seen: u64,
    pub(super) hit: u64,
    /// Drafts the gate actually spent a two-row verify pass on. `seen - verify` ran one row.
    pub(super) verify: u64,
    /// `(drafts, accepted)` per confidence bin — the evidence that the gate reads a real
    /// signal. A FLAT column of accept rates means it does not, and no threshold helps.
    pub(super) bins: [(u64, u64); MTP_BINS],
    /// Wall spent in `mtp_draft`, and passes counted — `d` in the speculative cost model. A
    /// pre-draft gate could only ever save this much, so if it is ~1% it is not worth building.
    ///
    /// **Not behind a feature, and here is the argument** (CLAUDE.md: "instruments go behind a
    /// feature AND a flag"). That rule exists because an instrument CHANGES the thing it
    /// measures — `--pred-probe` puts a blocking D2H on the per-layer path, so a tok/s from a
    /// probe build means nothing. This is two monotonic clock reads per draft on a pass that
    /// costs hundreds of milliseconds, on a path that already ends in a blocking D2H. It also
    /// is not optional evidence: `d` is one of the two numbers the economics gate is decided
    /// on, so a build that could not report it could not answer the question `--mtp` exists to
    /// ask.
    pub(super) draft_ns: u128,
    pub(super) draft_n: u64,
}

impl MtpState {
    /// Allocate the head's scratch beside the weights the pin placed.
    ///
    /// `head.min_conf` outside `[0, 1]` is NOT rejected here, and that is a placement decision
    /// rather than an omission: `main::parse_conf` is the one authority on it, because it runs
    /// before the pin places nine gigabytes and this runs after. A library caller that passes
    /// 2.0 gets a gate that never opens, which the epilogue reports as `0/N speculated` — a
    /// visibly inert feature, not a wrong answer.
    pub(super) fn new(cfg: &ModelConfig, head: MtpPin) -> Result<Self> {
        Ok(Self {
            cat: DeviceBuf::new(MAXROW * 2 * cfg.hidden * 4)?,
            x: DeviceBuf::new(MAXROW * cfg.hidden * 4)?,
            logits_host: Vec::with_capacity(MAXROW * cfg.vocab * 4),
            head,
            seen: 0,
            hit: 0,
            verify: 0,
            bins: [(0, 0); MTP_BINS],
            draft_ns: 0,
            draft_n: 0,
        })
    }
}

impl GlmEngine<'_> {
    /// Does this engine speculate? False when `--mtp` was not asked for.
    pub(super) fn speculating(&self) -> bool {
        self.mtp.is_some()
    }

    /// Fill the MTP head's KV over `tokens` without asking it for a draft.
    ///
    /// [`GlmEngine::mtp_draft`] is this same pass plus the tail; skipping the tail is what
    /// makes it affordable across a whole prompt, since the head's logits cost 620 KB a row and
    /// the prefill reads none of them. `x_off` is where in the prompt-wide residual stream this
    /// chunk's hidden states live.
    pub(super) async fn mtp_fill(
        &mut self,
        tokens: &[u32],
        pos: usize,
        x_off: usize,
    ) -> Result<()> {
        let span = Span::head(self.cfg.n_layers, x_off, 0);
        self.forward_inner(tokens, pos, span).await
    }

    /// The MTP head over `tokens.len()` rows. Row `r` is the head element at `pos + r`: it
    /// consumes `(x[r], emb(tokens[r]))` — `x[r]` being row `r` of the last main-model forward
    /// — and predicts the token at `pos + r + 1`.
    ///
    /// `x` is restored on the way out, so a draft is invisible to the main residual stream.
    /// What it DOES mutate is the head's own KV slab (correctly — that is the head's context)
    /// and the routed-expert pool (its 8 picks are admitted like any other layer's, which is
    /// also why a rejected draft is not wasted: the bytes it fetched stay cached).
    ///
    /// The head's KV must be filled at EVERY position, not just the ones we want a draft for.
    /// Accepting a draft advances `pos` by two, and the element it skipped would otherwise
    /// leave a row of uninitialised device memory inside the window the next draft attends
    /// over. That is what the multi-row form is for: on an accepted pass both the filler
    /// element and the real next draft ride one pass.
    ///
    /// Returns the LAST row's draft — the only one anyone asks for.
    pub(super) async fn mtp_draft(&mut self, tokens: &[u32], pos: usize) -> Result<Draft1> {
        let last = tokens.len() - 1;
        // `d` in the cost model. Spans the whole draft INCLUDING its argmax D2H, because that
        // sync is on the critical path exactly as much as the kernels are — a pre-draft gate
        // would skip both or neither.
        let t0 = std::time::Instant::now();
        let span = Span::head(self.cfg.n_layers, 0, tokens.len());
        self.forward_inner(tokens, pos, span).await?;
        // BEFORE `top1_prob`: this is what bails on a non-finite row, and it is the only thing
        // standing between a poisoned logit row and a confidence the gate would read as high.
        let tok = self.argmax_rows(tokens.len())?[last];
        let vocab = self.cfg.vocab * 4;
        let want = tokens.len() * vocab;
        // Disjoint fields of `self`, which is why this reads as one borrow of each: the D2H
        // target is the MTP state's staging buffer and the source is the engine's logits.
        let Some(m) = &mut self.mtp else {
            anyhow::bail!("mtp_draft on an engine that is not speculating")
        };
        // Only the rows this pass produced — the tail wrote `tokens.len()` of them, and
        // draining all of `MAXROW` would copy 620 KB of the previous pass back per draft.
        // `argmax_rows` already synced on its D2H, so this read needs no further join.
        self.logits.copy_out_prefix(&mut m.logits_host, want)?;
        let conf = top1_prob(&m.logits_host[last * vocab..want]);
        // THE NaN GUARD, and the only one: see [`top1_prob`]. `argmax_rows` above cleared the
        // row's maximum, not its other 154,879 elements, and a non-finite confidence would
        // open the gate rather than close it — `NaN < min_conf` is false. A non-finite logit
        // anywhere in a draft row means the forward is broken, so this fails the run the same
        // way `argmax_rows` does rather than quietly declining to speculate.
        ensure!(
            conf.is_finite(),
            "the MTP head's draft confidence is {conf} — a non-finite logit in the head's row \
             that `argmax_rows` did not see, because it checks only the maximum element"
        );
        m.draft_ns += t0.elapsed().as_nanos();
        m.draft_n += 1;
        Ok(Draft1 { tok, conf })
    }

    /// Score a draft against the token the model actually produced.
    ///
    /// Called on BOTH paths, which is the point: a gated-out step runs a plain pass that
    /// produces the very same `t1` a verify pass would have, so it still learns whether the
    /// draft WOULD have been accepted. The gate therefore never goes blind to the bins it stops
    /// speculating on, and no explore/exploit tempering is needed. A gate placed BEFORE the
    /// draft could not do this — it would never compute the draft to compare.
    pub(super) fn score_draft(&mut self, ok: bool, conf: f32) {
        if let Some(m) = &mut self.mtp {
            m.seen += 1;
            m.hit += u64::from(ok);
            let b = &mut m.bins[mtp_bin(conf)];
            (b.0, b.1) = (b.0 + 1, b.1 + u64::from(ok));
        }
    }

    /// The speculative epilogue: what the head did, what the gate did with it, and what it
    /// cost. Silent on a run that never drafted.
    ///
    /// `generated` is the token count, which is not the pass count — that difference IS the
    /// measurement. Every iteration scores exactly one draft, so `seen` is the number of passes
    /// and `generated / seen` is the speedup over a sequential loop with everything else held
    /// equal. It is NOT `1 + accept_rate`: a gated-out pass emits one token however good its
    /// draft looked.
    pub(super) fn report_mtp(&self, generated: usize, decode_s: f64) {
        let Some(m) = &self.mtp else { return };
        if m.seen == 0 {
            return;
        }
        tracing::info!(
            "MTP: {}/{} drafts accepted ({:.1}%) — {:.3} tokens/pass over {} passes",
            m.hit,
            m.seen,
            100.0 * m.hit as f64 / m.seen as f64,
            generated as f64 / m.seen as f64,
            m.seen,
        );
        tracing::info!(
            "  MTP gate: {}/{} drafts speculated ({:.0}%) at min_conf {}",
            m.verify,
            m.seen,
            100.0 * m.verify as f64 / m.seen as f64,
            m.head.min_conf,
        );
        // Bucketed by the draft's own confidence: does it separate well enough to gate on?
        //
        // The reference engine's history is the reason this line exists rather than a single
        // accept rate. Its first cost estimate applied the union factor to fetch only and gave
        // c ~ 1.08, i.e. an ~8% break-even the worst bin cleared — so gating looked pointless.
        // The MEASURED verify pass costs c = 1.53, break-even ~53%, and only the top bins clear
        // it. The histogram is what sized the gate; an all-zero column here is a red gate, not
        // a quiet one.
        let hist: Vec<String> = m
            .bins
            .iter()
            .enumerate()
            .map(|(i, &(n, ok))| {
                let lo = i as f64 / MTP_BINS as f64;
                match n {
                    0 => format!("p{lo:.1}+: -"),
                    _ => format!("p{lo:.1}+: {:.0}%(n={n})", 100.0 * ok as f64 / n as f64),
                }
            })
            .collect();
        tracing::info!("  MTP accept by draft confidence: {}", hist.join(" "));
        if m.draft_n > 0 {
            let draft_ms = m.draft_ns as f64 / 1e6;
            let wall_ms = decode_s * 1e3;
            tracing::info!(
                "  MTP draft cost: {:.1} ms/draft over {} drafts = {:.1}% of decode wall \
                 ({:.1} ms/pass) — this is `d`",
                draft_ms / m.draft_n as f64,
                m.draft_n,
                100.0 * draft_ms / wall_ms.max(1e-9),
                wall_ms / m.seen as f64,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

    use super::{MTP_BINS, mtp_bin, top1_prob};

    fn logits(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A uniform row over `n` logits has top-1 probability `1/n`, exactly — the one closed
    /// form this function has, and the one that would catch a missing shift or a wrong sum.
    #[test]
    fn a_uniform_logit_row_has_top1_probability_one_over_n() {
        for n in [2usize, 4, 1000] {
            let p = top1_prob(&logits(&vec![0.3f32; n]));
            assert!(
                (f64::from(p) - 1.0 / n as f64).abs() < 1e-6,
                "n={n}: {p} != 1/{n}"
            );
        }
    }

    /// A dominant logit saturates to 1.0, and the shift is what keeps it from overflowing:
    /// unshifted, `exp(800)` is `inf` and the ratio is NaN.
    #[test]
    fn a_dominant_logit_saturates_to_one_without_overflowing() {
        let p = top1_prob(&logits(&[800.0, 0.0, -3.0]));
        assert!((1.0 - p).abs() < 1e-6, "{p}");
    }

    /// A NaN anywhere in the row makes the confidence NON-FINITE, which is the property
    /// `mtp_draft`'s `ensure!` rests on. The row's MAXIMUM is finite here on purpose: that is
    /// exactly the case `argmax_rows` waves through, so this test is what says the second
    /// guard is not redundant with the first.
    #[test]
    fn a_nan_away_from_the_maximum_makes_the_confidence_non_finite() {
        let row = logits(&[5.0, f32::NAN, 1.0]);
        let p = top1_prob(&row);
        assert!(!p.is_finite(), "expected a non-finite confidence, got {p}");
        // And the reason it matters: the gate's test is `conf < min_conf`, and a NaN is
        // UNORDERED against any threshold — so that test is false and the gate OPENS on a
        // poisoned draft. Spelled as `partial_cmp` returning None rather than as `!(p < 0.8)`,
        // which clippy rejects on precisely the grounds this assertion is about.
        assert_eq!(
            p.partial_cmp(&0.8),
            None,
            "a NaN must be unordered against the gate's threshold"
        );
    }

    /// The bin index is total over `[0, 1]` — including the closed top end, which is the one
    /// value a bare `(conf * BINS) as usize` indexes past.
    #[test]
    fn every_confidence_in_the_closed_unit_interval_lands_in_a_bin() {
        for i in 0..=100 {
            let b = mtp_bin(i as f32 / 100.0);
            assert!(b < MTP_BINS, "conf {i}/100 -> bin {b}");
        }
        assert_eq!(mtp_bin(1.0), MTP_BINS - 1);
        assert_eq!(mtp_bin(0.0), 0);
        // The gate's own threshold: 0.8 must land in the TOP bin, or the histogram column the
        // gate is read off is not the column the gate acts on.
        assert_eq!(mtp_bin(0.8), MTP_BINS - 1);
    }
}
