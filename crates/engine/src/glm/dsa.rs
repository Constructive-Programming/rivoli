//! DSA row selection: the trained-in lightning indexer, on device, per token row.
//!
//! Ported from `old:src/gpu.rs::dsa_select_layer` (M13) minus three things, all named because an
//! unstated omission in a port is indistinguishable from an oversight: MISA's head router and
//! `--stale-sel`, both of which return with their own flags, and the reference's per-layer HIP
//! EVENT BRACKET with its `scored_nt`-gated mid-layer `device_sync`.
//!
//! Dropping the bracket is sound — every launch here is on `NULL_STREAM`, so the attend that
//! consumes a selection is already ordered behind it, and the reference's own comment prices that
//! join at −2.5 ms/token with cross-run comparability as its only surviving reason. What it costs
//! is TELEMETRY: `ProfileSummary::idx_gpu_ms` and `idx_layers_per_tok` have no writer in this
//! tree, so `telemetry::report_indexer` cannot fire, and that function's doc still says it is
//! silent only when the indexer never scored. **That doc is now wrong and the fix is not this
//! milestone's**: `ProfileSummary` belongs to the measurement spine (M10). Reported rather than
//! edited across the track boundary; `report_dsa` below is what this arm reports instead, and it
//! is counts rather than nanoseconds. What a selection IS: for each
//! token row, score every cached position with the indexer's own small query/key heads and keep
//! the top `index_topk` — so the attend reads `index_topk` rows instead of `pos + 1`.
//!
//! **Three things about the shape, each of which is load-bearing.**
//!
//! *It cannot be hoisted out of the layer.* The indexer's query comes off the mid-attention
//! q-LoRA residual, so unlike a dense or streaming row set (which is a pure function of
//! position and is computed once per pass) this runs inside the attention sublayer, after the
//! projections and before the attend.
//!
//! *There is a DENSE FAST PATH at `nt <= index_topk`, and it is not an optimization.* Selecting
//! `topk` of `nt <= topk` rows is the whole prefix, so the exact computation and the selected
//! one are the same thing — which is why `dsa ≡ dense` byte-identically below 2048 tokens, and
//! why a gate that only ever runs short is measuring the dense path. `tests/smoke-glm.sh` says
//! so at its cell.
//!
//! *Selection is PER ROW.* A two-row verify pass has rows one position apart, so the lower row can still be dense while the upper has just crossed the
//! threshold — they cannot share a row set. The reference engine hit a panic here and fixed it
//! by batching selection per row rather than per pass; this is that form, so `--mtp --attn dsa`
//! works the day it lands rather than after a second retrofit.

use super::MAXROW;
use super::engine::GlmEngine;
use super::pin::IndexerPin;
use crate::device::DeviceBuf;
use crate::indexer::K_NORM_EPS;
use anyhow::{Context, Result};
use rivoli_artifact::glm_config::ModelConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemv_f32, launch_gemv_fp8, launch_index_append, launch_index_score,
    launch_index_topk, launch_layernorm, launch_rope_interleave,
};

/// One token row's attend row set: `(rows, nr)`. A null pointer is the attend kernel's DENSE
/// fast path over `nr` positions — which is what the sub-threshold rows and the MTP head both
/// take — and a non-null one points at `nr` ascending u32 indices.
///
/// A type alias and not a struct because this is exactly the pair `launch_attend` takes, in that
/// order, and naming it is about the ARRAY below being readable rather than about the pair.
pub(super) type RowSet = (*const u32, usize);

/// Device state for row selection. Absent (`None` on the engine) in a dense run, which is what
/// makes "a dense run allocates no key cache" structural rather than a claim.
pub(super) struct DeviceIndexer {
    /// Per MODEL layer: `Some(slab)` for a full layer that scores its own selection, `None` for
    /// a shared layer that reuses the nearest preceding full layer's. Length `n_layers` — NOT
    /// `n_pin`, so the MTP head at index `n_layers` is off the end and `get()` returns `None`,
    /// which is how the caller learns to route it dense.
    slab_of: Vec<Option<usize>>,
    /// Per full layer, the bf16 indexer key cache (`max_ctx * index_head_dim` u16).
    kc: Vec<DeviceBuf>,
    k: DeviceBuf,      // index_head_dim f32 — one key, pre-cache
    q: DeviceBuf,      // index_n_heads * index_head_dim f32
    w: DeviceBuf,      // index_n_heads f32 — the per-head gate
    scores: DeviceBuf, // max_ctx f32 — one score per cached position
    /// The selections: `slots` slots of `index_topk` u32, written in place by `index_topk` and
    /// read by `attend` — and read AGAIN by every shared layer that reuses the slot, which is
    /// why they have to survive the pass that produced them.
    sel: DeviceBuf,
    /// What the most recent full layer selected, per slot, so a shared layer can reuse it:
    /// `dense[s]` means the whole causal prefix (null rows) over `nr[s]` positions.
    ///
    /// Per SLOT and not per layer because a verify pass's two rows sit one position apart, so
    /// one can be dense while the other selects.
    nr: Vec<usize>,
    dense: Vec<bool>,
    /// Is a slot an absolute POSITION, or a row index within the current pass? See [`slot_of`],
    /// which is the rule and carries the argument for it.
    by_pos: bool,
    /// Row-selections that actually SCORED, and rows that took the dense fast path instead.
    ///
    /// **This is the anti-vacuity instrument for every `dsa` gate, and it exists because
    /// without it they all pass on a run that never selected.** The fast path at
    /// `nt <= index_topk` is exact and is taken silently, so a `--attn dsa` run shorter than
    /// 2048 tokens computes precisely the dense arithmetic and any `dsa == dense` comparison is
    /// green for free. That is the recorded trap (`docs/investigations/feature-wave.md`); a
    /// counter the smoke can assert non-zero is what turns it from a trap into a cell.
    ///
    /// Two `u64` increments per row on a path that already launches five kernels, so this is not
    /// an instrument in CLAUDE.md's sense — it changes nothing it measures, and it is the
    /// evidence the gate is decided on rather than optional telemetry.
    ///
    /// **Cumulative over the ENGINE, reported as a per-`generate` DELTA.** They were first read
    /// raw, which is correct for `--bench` (one `generate` per process) and wrong for `serve`: a
    /// request whose every row took the fast path would print the previous request's `scored`, so
    /// the run that computed the dense arithmetic exactly would be reported as having selected —
    /// the misreading these counters exist to prevent, inverted. `hits`/`misses` already take a
    /// delta at the top of `generate` for the same reason; [`DeviceIndexer::mark`] is this one's.
    scored: u64,
    fast: u64,
}

impl DeviceIndexer {
    /// Allocate the key caches and scratch. `full` is `cfg.indexer_layout()`'s per-layer
    /// full/shared table, already validated by it.
    pub(super) fn new(
        cfg: &ModelConfig,
        max_ctx: usize,
        full: &[bool],
        by_pos: bool,
    ) -> Result<Self> {
        let (nh, hd, topk) = (cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk);
        // A slab per FULL layer only. `scan` rather than `enumerate().filter()` because the
        // slab index must be the running count of full layers, not the layer id.
        let mut n_slabs = 0usize;
        let slab_of: Vec<Option<usize>> = full
            .iter()
            .map(|&f| {
                f.then(|| {
                    n_slabs += 1;
                    n_slabs - 1
                })
            })
            .collect();
        let mut kc = Vec::with_capacity(n_slabs);
        for _ in 0..n_slabs {
            kc.push(DeviceBuf::new(max_ctx * hd * 2)?); // bf16 key
        }
        let slots = match by_pos {
            true => max_ctx,
            false => MAXROW,
        };
        tracing::info!(
            "DSA state: {n_slabs} key caches ({:.1} MB), {slots} selection slots x {topk} rows \
             ({:.1} MB){}",
            (n_slabs * max_ctx * hd * 2) as f64 / 1e6,
            (slots * topk * 4) as f64 / 1e6,
            match by_pos {
                true => " — slots are POSITIONS (layer-major prefill)",
                false => " — slots are pass rows",
            }
        );
        let f = |n: usize| DeviceBuf::new(n * 4);
        Ok(Self {
            slab_of,
            kc,
            k: f(hd)?,
            q: f(nh * hd)?,
            w: f(nh)?,
            scores: f(max_ctx)?,
            sel: DeviceBuf::new(slots * topk * 4)?,
            nr: vec![0; slots],
            dense: vec![true; slots],
            by_pos,
            scored: 0,
            fast: 0,
        })
    }
}

impl DeviceIndexer {
    /// The counter pair as of now — the baseline a `generate` subtracts to report its own work.
    pub(super) fn mark(&self) -> (u64, u64) {
        (self.scored, self.fast)
    }
}

impl GlmEngine<'_> {
    /// This engine's selection counters, for a caller that wants a baseline. `None` in a dense
    /// run, which is also the answer `report_dsa` gives.
    pub(super) fn dsa_mark(&self) -> Option<(u64, u64)> {
        self.dsa.as_ref().map(DeviceIndexer::mark)
    }

    /// Does this run select rows? False in a dense run, where `attend` takes the null fast path
    /// over the whole prefix.
    pub(super) fn selecting(&self) -> bool {
        self.dsa.is_some()
    }

    /// The row set each of this pass's rows attends over, for layer `l`.
    ///
    /// `xn` is the layer input (post input_layernorm) and `q_lora` the NORMALIZED q-LoRA
    /// residual — the same buffer the model's own `q_b` reads, which is what the reference's
    /// indexer reads too. Both are row-minor `MAXROW`-row scratch produced by phase 1.
    pub(super) fn select_rows(
        &mut self,
        l: usize,
        rows: super::forward::Rows,
        xn: *const f32,
        q_lora: *const f32,
    ) -> Result<[RowSet; MAXROW]> {
        // The MTP head attends DENSE over its own KV slab. The checkpoint ships no indexer for
        // it, and asking for its slab is what panicked the reference engine on default flags
        // before 2026-08-01 — `--attn auto` chose dsa on any artifact with indexer weights and
        // speculation then asked layer 78 to select. Here the head is simply past the end of
        // `slab_of`, and this branch is the one that names why.
        if l >= self.cfg.n_layers {
            return Ok(std::array::from_fn(|r| {
                (std::ptr::null(), rows.pos + r + 1)
            }));
        }
        let by_pos = match &self.dsa {
            Some(d) => d.by_pos,
            None => anyhow::bail!("select_rows on a dense run — the caller must check `selecting`"),
        };
        // Bound as a closure over a plain `bool` BEFORE `self.dsa` is borrowed: which slot a row
        // owns is the ENGINE's decision (it owns the prefill schedule) and the state it indexes
        // is the indexer's. The rule itself is [`slot_of`], which is a free function so the
        // property it has to satisfy is testable without a device.
        let slot_of = move |r: usize| slot_of(by_pos, rows.pos, r);
        let ip = self.pin.layers[l].indexer;
        let Some(d) = &mut self.dsa else {
            anyhow::bail!("select_rows without device indexer state")
        };
        let Some(slab) = *d.slab_of.get(l).with_context(|| {
            format!(
                "row selection asked for layer {l}, but the indexer has slabs for the model's \
                 layers only"
            )
        })?
        else {
            // SHARED layer: reuse each row's own last full-layer selection verbatim — the
            // slot's, which is this token's however the passes were sliced.
            let base = d.sel.ptr() as *const u32;
            let topk = self.cfg.index_topk;
            let mut out = [(std::ptr::null(), 0usize); MAXROW];
            // `take(nrow)` and not `from_fn` over all MAXROW: a slot is an absolute position
            // under layer-major, so row 1 of a one-row pass at the last context position would
            // index one past the slot table.
            for (r, o) in out.iter_mut().enumerate().take(rows.nrow) {
                let s = slot_of(r);
                *o = match d.dense[s] {
                    true => (std::ptr::null(), d.nr[s]),
                    // SAFETY: `sel` holds `slots` slots of `topk` u32 and the caller's
                    // `pos + nrow <= max_ctx` bounds every slot this pass touches.
                    false => (unsafe { base.add(s * topk) }, d.nr[s]),
                };
            }
            return Ok(out);
        };
        let ip = ip.with_context(|| format!("full layer {l} has no resident indexer weights"))?;
        self.score_layer(slab, rows, Operands { xn, q_lora, ip }, slot_of)
    }

    /// Score and select for every row of one pass over one FULL layer.
    ///
    /// Split from [`Self::select_rows`], which is the dispatch (head / shared / full); this is
    /// the arithmetic. The split also keeps both under the arity gate.
    fn score_layer(
        &mut self,
        slab: usize,
        rows: super::forward::Rows,
        op: Operands,
        slot_of: impl Fn(usize) -> usize,
    ) -> Result<[RowSet; MAXROW]> {
        let cfg = self.cfg;
        let (nh, hd, topk) = (cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk);
        let (rope, theta) = (cfg.qk_rope_head_dim, cfg.rope_theta());
        // 1/sqrt over the two fan-ins the scorer reduces along: heads for the gate, head_dim
        // for the dot product. Both are the reference's.
        let (wscale, dscale) = (1.0 / (nh as f32).sqrt(), 1.0 / (hd as f32).sqrt());
        let Some(d) = &mut self.dsa else {
            anyhow::bail!("score_layer without device indexer state")
        };
        let kcp = d.kc[slab].ptr_mut() as *mut u16;
        let (kp, iqp, iwp) = (
            d.k.ptr_mut() as *mut f32,
            d.q.ptr_mut() as *mut f32,
            d.w.ptr_mut() as *mut f32,
        );
        let scp = d.scores.ptr_mut() as *mut f32;
        let sel_base = d.sel.ptr_mut() as *mut u32;
        let ip = op.ip;
        let mut out = [(std::ptr::null(), 0usize); MAXROW];
        for (r, slot) in out.iter_mut().take(rows.nrow).enumerate() {
            let s = slot_of(r);
            let pos = rows.pos + r;
            let nt = pos + 1;
            // SAFETY: xn/q_lora are row-minor MAXROW-row scratch and r < nrow <= MAXROW.
            let (xnr, qr) = unsafe {
                (
                    op.xn.add(r * cfg.hidden),
                    op.q_lora.add(r * cfg.q_lora_rank),
                )
            };
            // KEY, every token, whether or not this row selects: `wk·xn` → LayerNorm(k_norm) →
            // RoPE over the first `rope` dims → append. Running it unconditionally is what makes
            // the cache complete when the run crosses the threshold — skip it below `topk` and
            // every later score reads positions that were never written.
            //
            // `k_norm` is a LAYERNORM with a BIAS and its own eps, unlike every RMSNorm in this
            // model. Substituting the model's norm still decodes and only shows up as worse
            // selection, which is why `IndexerPin` says so at the weights too.
            //
            // SAFETY: indexer weights resident; kp/kcp live device buffers; every launch's input
            // is produced by a prior launch on the same (null) stream, so program order holds.
            unsafe {
                launch_gemv_fp8(
                    xnr,
                    ip.wk.packed,
                    ip.wk.scale,
                    ip.wk.o_dim,
                    ip.wk.i_dim,
                    ip.wk.block,
                    1,
                    kp,
                )?;
                launch_layernorm(kp, ip.k_norm_w, ip.k_norm_b, hd, K_NORM_EPS, kp)?;
                launch_rope_interleave(kp, 1, rope, rope, pos, theta)?;
                launch_index_append(kp, kcp, pos, hd)?;
            }
            // THE DENSE FAST PATH. `topk` of `nt <= topk` positions is every position, so
            // selecting here would compute the same row set the null pointer already means —
            // and the null pointer is cheaper AND exact. This is why `dsa ≡ dense` is a
            // byte-identity claim below `index_topk` rather than an approximation.
            if nt <= topk {
                d.fast += 1;
                d.dense[s] = true;
                d.nr[s] = nt;
                *slot = (std::ptr::null(), nt);
                continue;
            }
            // `min` and not `topk`, even though the guard above makes them equal: it matches
            // `rivoli_index_topk`'s own clamp of `k` to `nt`, so this line survives a change to
            // the guard rather than silently over-reporting the attend's row count.
            let nr = topk.min(nt);
            // QUERY heads (`wq_b·q_lora`, roped per head) and the per-head GATE
            // (`weights_proj·xn`), then score every cached position and pick the top-k — both
            // on device, no D2H anywhere on this path. The selection is consumed by `attend` on
            // the same stream, so program order is the whole synchronisation requirement.
            //
            // SAFETY: as above; iqp is nh·hd f32 and iwp nh f32 of live scratch.
            unsafe {
                launch_gemv_fp8(
                    qr,
                    ip.wq_b.packed,
                    ip.wq_b.scale,
                    ip.wq_b.o_dim,
                    ip.wq_b.i_dim,
                    ip.wq_b.block,
                    1,
                    iqp,
                )?;
                // Per head: stride hd, roped segment `rope` — the indexer's heads are roped
                // like the model's, over the same leading dims.
                launch_rope_interleave(iqp, nh, hd, rope, pos, theta)?;
                // weights_proj is f32 [n_heads, hidden] — a plain f32 GEMV, not the fp8 path.
                launch_gemv_f32(xnr, ip.weights_proj, nh, cfg.hidden, 1, iwp, NULL_STREAM)?;
            }
            // SAFETY: iqp/iwp/kcp hold this row's just-written query, gate and the slab's `nt`
            // cached keys; scp is max_ctx f32 and the kernel writes `nt`. A null `heads` pointer
            // is the all-heads path (MISA's routed subset is the only caller that passes one).
            unsafe {
                launch_index_score(
                    iqp,
                    iwp,
                    kcp as *const u16,
                    std::ptr::null(),
                    nt,
                    nh,
                    nh,
                    hd,
                    wscale,
                    dscale,
                    scp,
                )?;
            }
            // SAFETY: `scp` holds `nt` scores from the launch above on the same stream; this
            // slot's slice is `topk` u32 at element `s * topk`, and the kernel writes exactly
            // `min(topk, nt)` of them — which the dense guard makes exactly `topk`.
            let rowp = unsafe { sel_base.add(s * topk) };
            unsafe { launch_index_topk(scp as *const f32, nt, topk, rowp)? };
            d.scored += 1;
            d.dense[s] = false;
            d.nr[s] = nr;
            *slot = (rowp as *const u32, nr);
        }
        Ok(out)
    }
}

impl GlmEngine<'_> {
    /// The selection epilogue: did this run actually select, and how much of it did. Silent on a
    /// dense run.
    ///
    /// `scored == 0` with `fast > 0` is the vacuous case a gate must be able to see — every row
    /// stayed under `index_topk`, so the run decoded the dense arithmetic exactly and a
    /// `dsa == dense` comparison proved only that the fast path is the dense path. Reported as
    /// its own sentence rather than left to arithmetic on two numbers.
    pub(super) fn report_dsa(&self, since: Option<(u64, u64)>) {
        let Some(d) = &self.dsa else { return };
        // The DELTA over this call, not the engine's life — see the counters' own doc.
        let (s0, f0) = since.unwrap_or((0, 0));
        let (scored, fast) = (d.scored - s0, d.fast - f0);
        let total = scored + fast;
        if total == 0 {
            return;
        }
        tracing::info!(
            "DSA: {} row-selections scored, {} took the dense fast path ({:.1}% scored) — \
             index_topk {}",
            scored,
            fast,
            100.0 * scored as f64 / total as f64,
            self.cfg.index_topk,
        );
        if scored == 0 {
            tracing::info!(
                "  DSA SELECTED NOTHING: every row was at or below index_topk ({}), so this run \
                 computed the DENSE arithmetic exactly. Any dsa-vs-dense comparison over it is \
                 vacuous — it compared the dense path with itself.",
                self.cfg.index_topk,
            );
        }
    }
}

/// Which selection slot row `r` of a pass at `pos` owns.
///
/// **The whole correctness argument of the shared-layer path, in one line, so it can be tested.**
/// A shared layer reuses the nearest preceding FULL layer's selection for the same token — so the
/// slot a full layer writes has to be the slot the shared layer above it reads, and it has to
/// still be there when that read happens.
///
/// `by_pos` (layer-major prefill) makes a slot the absolute POSITION. That is forced by the
/// schedule: layer-major runs layer L for row-chunk 0, then chunk 1, then layer L+1 for chunk 0
/// again. Keyed by row index, chunk 1 overwrites chunk 0's selection before the shared layer ever
/// reads it — every prompt token past the first `MAXROW` would attend over another token's rows.
/// Keyed by position, each row keeps its own.
///
/// `!by_pos` makes it the row index, which costs `MAXROW` slots instead of `max_ctx` — 33 MB at
/// `--ctx 4096, index_topk 2048` — and is correct because a token-major pass runs EVERY layer for
/// the same rows before advancing.
pub(super) fn slot_of(by_pos: bool, pos: usize, r: usize) -> usize {
    match by_pos {
        true => pos + r,
        false => r,
    }
}

/// What one layer's scoring reads: the layer input, the normalized q-LoRA residual, and the
/// layer's own indexer weights. Bundled so [`GlmEngine::score_layer`] stays inside the arity
/// gate, and because all three are "the inputs phase 1 left for the scorer".
#[derive(Clone, Copy)]
struct Operands {
    xn: *const f32,
    q_lora: *const f32,
    ip: IndexerPin,
}

#[cfg(test)]
mod slot_tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

    use super::super::MAXROW;
    use super::super::forward::layer_major_schedule;
    use super::slot_of;
    use std::collections::HashMap;

    /// GLM-5.2's own shape: layer 0 full, then a full layer roughly every fourth. Only the
    /// full/shared PATTERN matters here, not the exact layout.
    fn table(n_layers: usize) -> Vec<bool> {
        (0..n_layers).map(|l| l % 4 == 0).collect()
    }

    /// THE PROPERTY, walked over the real layer-major schedule: every shared layer reads the
    /// selection the nearest preceding FULL layer wrote FOR THAT SAME TOKEN.
    ///
    /// Simulated by storing the (layer, position) that last wrote each slot and asserting the
    /// reader finds its own position. That is what makes this test able to fail: a scheme that
    /// merely "finds something in the slot" passes on the wrong token's rows, which is exactly
    /// the defect a row-keyed slot produces and which no output check would localise (a selection
    /// from a neighbouring token still decodes, just worse).
    #[test]
    fn a_shared_layer_reads_the_selection_written_for_its_own_token() {
        let (n, n_layers) = (7usize, 12usize);
        let full = table(n_layers);
        // slot -> (layer that wrote it, the position it was written FOR)
        let mut slot: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut reads = 0usize;
        for (l, lo, nrow, _) in layer_major_schedule(n, n_layers, MAXROW) {
            for r in 0..nrow {
                let s = slot_of(true, lo, r);
                let pos = lo + r;
                match full[l] {
                    true => {
                        slot.insert(s, (l, pos));
                    }
                    false => {
                        let (wl, wpos) = *slot.get(&s).unwrap_or_else(|| {
                            panic!("shared layer {l} row {pos}: slot {s} empty")
                        });
                        assert_eq!(
                            wpos, pos,
                            "shared layer {l} at position {pos} read slot {s}, which was written \
                             by layer {wl} for position {wpos} — a DIFFERENT token's rows"
                        );
                        assert!(
                            wl < l,
                            "the writer must be a preceding layer, got {wl} >= {l}"
                        );
                        reads += 1;
                    }
                }
            }
        }
        // Anti-vacuity: the walk must actually have exercised shared layers.
        assert_eq!(
            reads,
            n * full.iter().filter(|&&f| !f).count(),
            "every shared layer x row must have been read"
        );
    }

    /// AND THE OTHER HALF: keying by ROW INDEX under the same schedule collides, which is why
    /// `by_pos` exists. Without this the test above would pass for a `slot_of` that ignored
    /// `by_pos` entirely.
    #[test]
    fn keying_by_row_index_under_layer_major_reads_another_tokens_selection() {
        let (n, n_layers) = (7usize, 12usize);
        let full = table(n_layers);
        let mut slot: HashMap<usize, usize> = HashMap::new(); // slot -> position written for
        let mut wrong = 0usize;
        for (l, lo, nrow, _) in layer_major_schedule(n, n_layers, MAXROW) {
            for r in 0..nrow {
                let s = slot_of(false, lo, r); // the DEFECT: row index under layer-major
                let pos = lo + r;
                match full[l] {
                    true => {
                        slot.insert(s, pos);
                    }
                    false => {
                        if slot.get(&s) != Some(&pos) {
                            wrong += 1;
                        }
                    }
                }
            }
        }
        assert!(
            wrong > 0,
            "row-keyed slots must mis-serve at least one shared-layer read under layer-major \
             prefill — if they never do, `by_pos` is buying nothing and should go"
        );
    }

    /// A token-major pass (`by_pos == false`) is the case row-keying is FOR: one pass carries
    /// every layer for the same rows, so the slot is just the row and `MAXROW` of them suffice.
    #[test]
    fn token_major_slots_are_row_indices_and_fit_in_maxrow() {
        for pos in [0usize, 1, 4095] {
            for r in 0..MAXROW {
                assert_eq!(slot_of(false, pos, r), r);
                assert!(slot_of(false, pos, r) < MAXROW);
            }
        }
    }
}
