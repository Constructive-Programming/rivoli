//! The V4.1 decode loop: device argmax, greedy generation, and the DSpark speculative path.
//!
//! The protocol is the seam's — `Emit` owns "is this token output?" and the phase profile —
//! and the plain loop itself is [`crate::greedy::decode`], over this arm's buffers: one
//! whole-prompt prefill, then one row per step. The FP4 expert kernel is `R = 1`-only, so
//! there is no verify block to batch and `--mtp` is refused upstream by the legality table.
//!
//! [`dspark_decode`] is the exception the other arms do not have: the 3-layer DSpark drafter
//! proposes a block on the secondary GPU and ONE `k + 1`-row target pass verifies it. `R = 1`
//! still holds — `forward_verify` serialises the rows through the same single-row layer loop
//! — so the speculative arm buys target passes, not a batched kernel.

use super::dspark::DsparkDrafter;
use super::engine::V41Engine;
use super::resume::Start;
use crate::device::DeviceBuf;
use crate::greedy::{Advanced, Emit, GreedyArm, Offer};
use crate::resident::Bf16Weight;
use crate::seam::{Decoded, Fetched, GenSpec, TokenSink};
use anyhow::{Result, bail, ensure};
use rivoli_backend::{
    NULL_STREAM, launch_gemv_bf16, launch_gemv_bf16_r4, launch_row_topk16_f32, launch_vadd,
};
use rivoli_core::num::bf16_to_f32;
use std::mem::size_of;

/// Candidate width of `launch_row_topk16_f32` (`rivoli_abi::geom::TOPK16`).
const TOP_K: usize = 16;

impl V41Engine<'_> {
    /// Turn on the per-layer hidden capture the drafter seeds from. Off by default, so a
    /// stock decode pays nothing for it: `pre_layer` tests the flag before any readback.
    fn set_dspark_capture(&mut self, on: bool) {
        self.dspark_capture = on;
    }
}

/// What one draft step needs from the loop's own state: the token the block is drafted from,
/// the position the block starts at, and the noise embedding (constant for the whole run).
struct DraftStep<'a> {
    seed: u32,
    pos: usize,
    max_rows: usize,
    min_conf: f32,
    /// `None` when `pos` was already committed into the drafter's window KV rings during the
    /// target verify step's layer-39 overlap.
    main_hidden: Option<&'a [f32]>,
    noise_embed: &'a [f32],
}

/// Top-1 softmax probability over a descending top-16 logit slice (`v[0]` is the winner).
///
/// Reusing the shipped `row_topk16_f32` kernel keeps the D2H at 128 bytes per row instead of
/// reading back `vocab` logits, and the tail outside the top-16 is negligible whenever the
/// top token has high confidence (the regime that clears a gating threshold). Returns `0.0`
/// if `v` is empty or `v[0]` is non-finite so a degenerate row is always gated out.
fn topk_confidence(vals: &[f32]) -> f32 {
    let Some(&top) = vals.first() else {
        return 0.0;
    };
    if !top.is_finite() {
        return 0.0;
    }
    let denom: f32 = vals
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (v - top).exp())
        .sum();
    if denom > 0.0 && denom.is_finite() {
        1.0 / denom
    } else {
        0.0
    }
}

/// The primary-side scratch one draft needs: the block's normed hidden rows, their target-head
/// logits, the per-row Markov bias bounce, and the 16-entry top-k reduction buffers.
///
/// Allocated once per decode and reused every step — a draft that allocated per token would
/// put `hipMalloc`s on the hot path, which is the rule this engine's constructors exist to keep.
struct DsparkProbe {
    hidden: DeviceBuf,
    hidden_bytes: Vec<u8>,
    logits: DeviceBuf,
    topk_vals: DeviceBuf,
    topk_idx: DeviceBuf,
    vals_host: Vec<u8>,
    idx_host: Vec<u8>,
    seed_embed: Vec<f32>,
    seed_bytes: Vec<u8>,
}

impl DsparkProbe {
    fn new(dim: usize, vocab: usize, block: usize) -> Result<Self> {
        let topk_bytes = TOP_K * size_of::<f32>();
        Ok(Self {
            hidden: DeviceBuf::new(block * dim * size_of::<f32>())?,
            hidden_bytes: Vec::with_capacity(block * dim * size_of::<f32>()),
            logits: DeviceBuf::new(block * vocab * size_of::<f32>())?,
            topk_vals: DeviceBuf::new(topk_bytes)?,
            topk_idx: DeviceBuf::new(topk_bytes)?,
            vals_host: Vec::with_capacity(topk_bytes),
            idx_host: Vec::with_capacity(topk_bytes),
            seed_embed: Vec::with_capacity(dim),
            seed_bytes: Vec::with_capacity(dim * size_of::<u16>()),
        })
    }
    /// Add a pre-fetched Markov bias to `row_ptr`, reduce to top-16 on GPU, and return
    /// `(winner_id, top1_confidence)`.
    fn score_row(
        &mut self,
        row_ptr: *mut f32,
        bias_ptr: *const f32,
        vocab: usize,
    ) -> Result<(u32, f32)> {
        let vals_ptr = self.topk_vals.ptr_mut().cast::<f32>();
        let idx_ptr = self.topk_idx.ptr_mut().cast::<i32>();
        // SAFETY: `row_ptr` and `bias_ptr` are `vocab` f32 on primary GPU; `topk_*` hold `TOP_K`.
        unsafe {
            launch_vadd(row_ptr, bias_ptr, vocab)?;
            launch_row_topk16_f32(row_ptr, vals_ptr, idx_ptr, 1, vocab, NULL_STREAM)?;
        }
        let topk_bytes = TOP_K * size_of::<f32>();
        self.topk_vals
            .copy_out_prefix(&mut self.vals_host, topk_bytes)?;
        self.topk_idx.copy_out_prefix(&mut self.idx_host, 4)?;
        let idx = i32::from_le_bytes([
            self.idx_host[0],
            self.idx_host[1],
            self.idx_host[2],
            self.idx_host[3],
        ]);
        ensure!(idx >= 0, "DSpark top-16 left a padding argmax");
        let mut vals = [0.0f32; TOP_K];
        for (slot, chunk) in vals.iter_mut().zip(self.vals_host.chunks_exact(4)) {
            *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok((idx as u32, topk_confidence(&vals)))
    }

    /// Project `rows` hidden vectors through the primary `lm_head` using vectorized `r4` batches
    /// (one weight read per 4 rows instead of scalar `gemm_bf16`'s one read per row).
    fn project_head_range(
        &mut self,
        head: *const u16,
        (row0, rows): (usize, usize),
        (vocab, dim): (usize, usize),
    ) -> Result<()> {
        let (x0, y0) = (
            self.hidden.ptr().cast::<f32>(),
            self.logits.ptr_mut().cast::<f32>(),
        );
        let mut done = 0usize;
        // SAFETY: `row0 + rows <= block`; `hidden`/`logits` hold `block` rows; `dim % 4 == 0`.
        unsafe {
            while done + 4 <= rows {
                let (x, y) = (x0.add((row0 + done) * dim), y0.add((row0 + done) * vocab));
                launch_gemv_bf16_r4(x, head, vocab, dim, y, NULL_STREAM)?;
                done += 4;
            }
            if done < rows {
                let (x, y) = (x0.add((row0 + done) * dim), y0.add((row0 + done) * vocab));
                launch_gemv_bf16(x, head, vocab, dim, rows - done, y, NULL_STREAM)?;
            }
        }
        Ok(())
    }

    /// One block's draft tokens, truncated at the first row whose top-1 confidence falls below
    /// `step.min_conf` so low-confidence drafts never enter `verify_block` or trigger NVMe misses.
    ///
    /// Overlaps row 0's `markov_bias` on the secondary GPU with the primary GPU's `lm_head`
    /// projection (launched asynchronously on the primary null stream first).
    fn draft(
        &mut self,
        eng: &V41Engine<'_>,
        drafter: &mut DsparkDrafter,
        step: DraftStep<'_>,
    ) -> Result<Vec<u32>> {
        let (dim, vocab, block) = (
            eng.cfg.hidden_size,
            eng.cfg.vocab_size,
            drafter.block_size(),
        );
        let limit = block.min(step.max_rows);
        if limit == 0 {
            return Ok(Vec::new());
        }
        embed_row_into(
            &eng.pin.embed,
            step.seed,
            &mut self.seed_bytes,
            &mut self.seed_embed,
        )?;
        drafter.draft_hidden_bytes(
            (step.main_hidden, step.pos),
            (&self.seed_embed, step.noise_embed),
            &mut self.hidden_bytes,
        )?;
        self.hidden
            .copy_in_at(0, &self.hidden_bytes[..limit * dim * size_of::<f32>()])?;
        // Project at most 4 rows first (one `r4` read of the 1.32 GB `lm_head`); only project
        // row 4+ if rows 0..4 all clear `min_conf`, saving a second 1.32 GB read on >90% of steps.
        let first = limit.min(4);
        self.project_head_range(eng.pin.head.packed, (0, first), (vocab, dim))?;
        let logits = self.logits.ptr_mut().cast::<f32>();
        let mut out = Vec::with_capacity(limit);
        for row in 0..limit {
            if row == first {
                self.project_head_range(eng.pin.head.packed, (first, limit - first), (vocab, dim))?;
            }
            let prev_tok = if row == 0 { step.seed } else { out[row - 1] };
            let bias_ptr = drafter.launch_markov_bias_primary(prev_tok)?;
            // SAFETY: `row < limit <= block`, so `row * vocab` is inside `self.logits`.
            let row_ptr = unsafe { logits.add(row * vocab) };
            let (tok, conf) = self.score_row(row_ptr, bias_ptr, vocab)?;
            if step.min_conf > 0.0 && conf < step.min_conf {
                break;
            }
            out.push(tok);
        }
        Ok(out)
    }
}

/// Row `tok` of a bf16 embedding placement, widened to f32 into caller-reused buffers.
fn embed_row_into(w: &Bf16Weight, tok: u32, bytes: &mut Vec<u8>, out: &mut Vec<f32>) -> Result<()> {
    ensure!(
        (tok as usize) < w.o_dim,
        "embedding row {tok} is outside the {} the artifact holds",
        w.o_dim
    );
    let width = w.i_dim;
    // SAFETY: `packed` is the `[o_dim, i_dim]` placement, the row is bounds-checked above, and
    // the readback blocks on the null stream, so no kernel is in flight over the row.
    unsafe {
        DeviceBuf::copy_out_raw(
            w.packed.add(tok as usize * width).cast(),
            width * size_of::<u16>(),
            bytes,
        )?;
    }
    out.clear();
    out.extend(
        bytes
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
    );
    Ok(())
}

/// Row `tok` of a bf16 embedding placement, widened to f32.
fn embed_row(w: &Bf16Weight, tok: u32) -> Result<Vec<f32>> {
    let mut bytes = Vec::with_capacity(w.i_dim * size_of::<u16>());
    let mut out = Vec::with_capacity(w.i_dim);
    embed_row_into(w, tok, &mut bytes, &mut out)?;
    Ok(out)
}

/// Offer the accepted draft tokens in order. False means the run is over — a stop token, a
/// closed sink, or the budget.
fn emit_drafts(emit: &mut Emit<'_>, draft: &[u32], sink: TokenSink<'_>) -> bool {
    draft.iter().all(|&tok| emit.offer(tok, sink))
}

/// One target verify pass over `[cur, draft...]`, with the exact-greedy rollback: the number
/// of draft tokens the target reproduced, and the token after them.
///
/// On a rejection (`hit < draft.len()`), each compressor's pooling carry is restored to its
/// state immediately after row `hit` (`cur` plus the `hit` accepted drafts), and the target
/// ring slots the rejected rows overwrote get back the positions they evicted
/// ([`V41Engine::rollback_after_row`]).
fn verify_block(
    eng: &mut V41Engine<'_>,
    drafter: &mut DsparkDrafter,
    draft: &[u32],
    (cur, pos): (u32, usize),
) -> Result<(usize, u32)> {
    let hist_len = eng.history.len();
    // Overlap committing ALL `1 + draft.len()` captured hiddens into RX 5700's window KV
    // rings while primary GPU finishes layer 39 + target `lm_head`. A rejected row's slot
    // `(pos + t) % window` held position `pos + t - window`, which later drafts still attend,
    // so both rings are rolled back below.
    let m = draft.len() + 1;
    let (hit, next) = eng.forward_verify_greedy((cur, pos), draft, |hiddens| {
        drafter.commit_window(hiddens, pos, m)
    })?;
    eng.pin.routed.flush_trace()?;
    if hit < draft.len() {
        eng.rollback_after_row(hit, (pos, m))?;
        drafter.rollback_window((pos, m), hit)?;
    }
    eng.truncate_history(hist_len + hit + 1);
    Ok((hit, next))
}

/// The DSpark [`GreedyArm`]: the target's own prefill plus the drafter's, then one
/// draft-and-verify block per [`GreedyArm::advance`].
struct Dspark<'e, 'a> {
    eng: &'e mut V41Engine<'a>,
    drafter: &'e mut DsparkDrafter,
    min_conf: f32,
    probe: DsparkProbe,
    noise_embed: Vec<f32>,
    /// Where the last prefill started ([`super::resume::prefill`]), and the counters it
    /// started from: a continued or restored prompt does not reset them.
    start: Option<(Start, u64, crate::telemetry::Phases)>,
    /// Draft rows over the run: confirmed by the target, proposed, and cut by `min_conf`.
    accepted: usize,
    drafted: usize,
    gated: usize,
}

impl GreedyArm for Dspark<'_, '_> {
    fn max_ctx(&self) -> usize {
        self.eng.max_ctx()
    }
    /// Whatever [`super::resume::prefill`] can reuse of the last request's state, then the
    /// rest of the prompt through the target and into the drafter's rings.
    fn prefill(&mut self, prompt: &[u32], _progress: bool) -> Result<u32> {
        let (misses, ph0) = (self.eng.fetched().misses, self.eng.phases());
        let (start, first) = super::resume::prefill(self.eng, self.drafter, prompt)?;
        self.start = Some((start, misses, ph0));
        Ok(first)
    }
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        let Some((start, misses, ph0)) = &self.start else {
            return String::new();
        };
        let ph = self.eng.phases().since(ph0);
        let s = |ns: u64| ns as f64 * 1e-9;
        format!(
            " | {} expert reads | start {start:?} | attend {:.1} s, ffn {:.1} s, fetch wait \
             {:.1} s, head {:.1} s",
            f0.misses - misses,
            s(ph.attend_ns),
            s(ph.ffn_ns),
            s(ph.fetch_wait_ns),
            s(ph.head_ns),
        )
    }
    fn step(&mut self, _cur: u32, _pos: usize) -> Result<u32> {
        bail!("the DSpark arm advances by draft-and-verify blocks, never by one plain step")
    }
    fn advance(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Advanced {
        // The budget clamps the block: a verify row past the last token is a position spent
        // for nothing, and `--ctx` is a hard ceiling on positions as well as on output.
        let k_max = self.drafter.block_size().min(out.emit.remaining());
        // `pos - 1` was already committed into the drafter's window KV rings by `prefill` (step 0)
        // or by the previous verify pass's overlapped `commit_window` at layer 39.
        let step = DraftStep {
            seed: cur,
            pos: pos - 1,
            max_rows: k_max,
            min_conf: self.min_conf,
            main_hidden: None,
            noise_embed: &self.noise_embed,
        };
        let draft = self.probe.draft(self.eng, self.drafter, step)?;
        let (hit, next) = verify_block(self.eng, self.drafter, &draft, (cur, pos))?;
        self.accepted += hit;
        self.drafted += draft.len();
        self.gated += k_max - draft.len();
        Ok(emit_drafts(out.emit, &draft[..hit], out.sink).then_some((pos + hit + 1, next)))
    }
    fn decode_done(&self) {
        let (accepted, drafted, gated) = (self.accepted, self.drafted, self.gated);
        let pct = 100.0 * accepted as f64 / drafted.max(1) as f64;
        let min_conf = self.min_conf;
        tracing::info!(
            "DSPARK: accepted {accepted}/{drafted} drafts ({pct:.1}%) | gated {gated} \
             (min_conf={min_conf:.2})"
        );
    }
    fn fetched(&self) -> Fetched {
        self.eng.fetched()
    }
    fn phases(&self) -> crate::telemetry::Phases {
        self.eng.prof
    }
    /// Unreached: `--ppl` scores V4.1 through the plain arm, never through DSpark.
    #[cfg(feature = "teacher-forcing")]
    fn logit_row(&mut self) -> Result<Vec<f32>> {
        GreedyArm::logit_row(self.eng)
    }
}

/// Lossless DSpark speculative decode: prefill the target, then alternate the 3-layer drafter
/// on the secondary GPU with ONE `k + 1`-row target verify pass, emitting only the tokens the
/// target's own argmax confirms.
///
/// **Lossless by construction.** Every emitted draft token is one the target reproduced at
/// that position; the first disagreement ends the block, the target's own token becomes the
/// next `cur`, and the caches roll back to exactly that prefix. The ids are therefore the ones
/// the plain greedy loop would have produced, at a fraction of its target passes.
pub(crate) fn dspark_decode(
    eng: &mut V41Engine<'_>,
    (drafter, min_conf): (&mut DsparkDrafter, f32),
    spec: GenSpec<'_>,
    sink: TokenSink<'_>,
) -> Result<Decoded> {
    eng.set_dspark_capture(true);
    let probe = DsparkProbe::new(
        eng.cfg.hidden_size,
        eng.cfg.vocab_size,
        drafter.block_size(),
    )?;
    let noise_embed = embed_row(&eng.pin.embed, drafter.noise_token_id())?;
    let mut arm = Dspark {
        eng,
        drafter,
        min_conf,
        probe,
        noise_embed,
        start: None,
        accepted: 0,
        drafted: 0,
        gated: 0,
    };
    let res = crate::greedy::decode(&mut arm, &spec, sink);
    if res.is_err() {
        // A failed decode leaves rings that match no history; never resume from them.
        arm.eng.history.clear();
        arm.eng.resume.prompt = None;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::topk_confidence;

    #[test]
    fn topk_confidence_ranks_peaked_over_flat_and_rejects_nonfinite() {
        let peaked = [10.0f32, 0.0, 0.0, 0.0];
        let flat = [2.0f32, 2.0, 2.0, 2.0];
        assert!(topk_confidence(&peaked) > 0.999);
        assert!((topk_confidence(&flat) - 0.25).abs() < 1e-6);
        assert_eq!(topk_confidence(&[]), 0.0);
        assert_eq!(topk_confidence(&[f32::NAN, 1.0]), 0.0);
        assert_eq!(topk_confidence(&[f32::INFINITY, 1.0]), 0.0);
        // Padding `-inf` slots are ignored cleanly.
        let padded = [3.0f32, 3.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
        assert!((topk_confidence(&padded) - 0.5).abs() < 1e-6);
    }
}
