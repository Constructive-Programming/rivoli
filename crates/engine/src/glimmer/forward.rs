//! Muse Glimmer's forward pass: the layer-major prefill, the decode step, and the logit
//! tail. Ported from `old:src/glimmer_gpu.rs`.
//!
//! Everything here consumes [`GlimmerPin::layer`](super::pin::GlimmerPin::layer)'s contract
//! and the launcher family. Nothing here decides residency: `layer(l)` returns the same shape
//! whether the budget pinned that layer or streamed it, and the write-after-read fence that
//! makes streaming safe lives inside it.
//!
//! **The layer body itself is [`super::layer::LayerWork`]**, not code in this file. It is the
//! one launch chain both devices run — the primary here, the secondary card's suffix in
//! `super::tail` — and this file is what drives it: which layers, in which order, over which
//! rows, with the phase stamps around it.
//!
//! # This loop runs entirely on the NULL stream, and that is a decision
//!
//! `old:tests/glimmer_stream_order.rs` measures what a null stream costs a consumer whose
//! producer is on a real one: 99.9% of a 2M-element operand read stale. The conclusion it
//! draws is **not** "never pass null" — it is that every launch touching one buffer must be on
//! ONE stream, and that a compute stream at two call sites inside an otherwise null-stream
//! layer is the same bug inverted. **Five of the launchers this chain drives take no stream
//! parameter at all** — `rmsnorm_single`, `rope_split_half`, `vadd`, `argmax` and
//! `gemv_fp8` — so a "compute stream" loop would be exactly that inversion: a real stream at
//! the launches that accept one and the legacy default at the five that cannot.
//!
//! So the whole chain is null, uniformly, and the legacy stream's own ordering carries the
//! dependencies. **The cost is that nothing overlaps**, and the change is not "pass a stream
//! here", it is giving those five launchers one first. Until then a stream argument in this
//! file would be decoration that reads as a guarantee.
//!
//! > `old:` carried this argument with SIX launchers named, two of them wrong —
//! > `rope_interleave` is the INTERLEAVED convention, the one this model must never use, and
//! > writing it into the inventory put a forbidden kernel on the next milestone's to-do list.
//! > The decision is unaffected; a closure gets inherited together with its justification, so
//! > the corrected list is the one that travels.
//!
//! > **COUNT CORRECTED 2026-08-16 (M11), by review, and it is the same failure again one
//! > milestone later.** `--fp8` added `launch_gemv_fp8` to this chain — the fifth launcher
//! > with no stream parameter — and the diff that added it wrote the correct LOCAL claim on
//! > `proj` while leaving this inventory saying "four". An inventory a reader is sent to for
//! > the decision has to be re-counted by whoever adds a launcher; census re-derived from
//! > `hip_linalg.rs` on this date, all thirteen launchers this file drives.

use super::engine::GlimmerEngine;
use super::geometry::PREFILL_CHUNK;
use super::layer::{ActBufs, At, Handles, LayerWork, act_bufs};
use super::spec::Anchor;
use super::tail::Chunk;
use crate::greedy::{Advanced, LogitTail, Offer, launch_pick, logit_tail, read_f32s, read_pick};
use crate::seam::Fetched;
use anyhow::{Context, Result, bail, ensure};
use rivoli_backend::{
    NULL_STREAM, device_sync, launch_embed_bf16_row_bcast, launch_rmsnorm_weightless_batch,
};

impl GlimmerEngine<'_> {
    /// This engine's activation buffers for one layer body, with `x` as the residual row.
    fn act_bufs(&self, x: *mut f32, l: usize) -> ActBufs {
        act_bufs!(
            self,
            x,
            self.kc[l].ptr() as *mut f32,
            self.vc[l].ptr() as *mut f32
        )
    }

    /// One decoder layer on the primary.
    ///
    /// # The pin invariant this body relies on, stated as what actually holds
    ///
    /// The twelve device handles in `h` are resolved from the pin ONCE and then held across
    /// every launch of the body. The pin's own doc names that as the hazard its fence does NOT
    /// cover: the fence syncs kernels already enqueued, and cannot see a caller that captures
    /// layer `l`'s pointers, calls `layer(l + 1)`, and only then launches.
    ///
    /// **The invariant is the CALLER's, and that is the thing to preserve: no `pin.layer`
    /// request may be issued between resolving `h` and the last launch that reads it.** This
    /// function makes no pin calls at all, so nothing it does can violate the rule — which
    /// means reading the rule here and checking only this body proves nothing.
    /// [`Self::prefill_chunk`] resolves `h` once and then runs up to [`PREFILL_CHUNK`] layer
    /// bodies from it; [`Self::hidden_state`] resolves it per layer. A prefetch of `l + 1`
    /// from inside `prefill_chunk`'s inner loop would satisfy every word of a rule stated
    /// about `layer` and break the real one — position-dependent wrong text, no compile error,
    /// no fence to catch it. The `Handles` resolution is the only thing keeping that
    /// unreachable today.
    fn layer(&mut self, x: *mut f32, h: &Handles, at: At) -> Result<()> {
        use crate::telemetry::Phase;
        let w = LayerWork::of(self.cfg, self.n_ctx, at)?;
        let b = self.act_bufs(x, at.layer);
        // Phase stamps: LAUNCH time only on this arm — the whole chain is null-stream
        // with no per-layer join (see the module header), so execution drains at
        // `sample`'s `device_sync` and lands in `head`. The split is still worth its
        // two stamps: launch cost is real host time, and the moment this loop gains a
        // per-layer join the buckets are already standing where it will land.
        let t = std::time::Instant::now();
        w.attend_block(&b, h, at.pos)?;
        let t = self.prof.lap(Phase::Attend, t);
        let r = w.ffn_block(&b, h);
        self.prof.lap(Phase::Ffn, t);
        r
    }

    /// Look `token` up in the embedding matrix and leave the NORMED row in `dst`.
    ///
    /// `dst` rather than `self.x`, because the prefill writes one row of `xs` per position and
    /// runs no layers here.
    ///
    /// **The embedding is normed, by the weightless form** — and it cannot be folded into the
    /// matrix, because the drafter shares that matrix unnormed. A port that folds it is
    /// correct until the drafter lands.
    fn embed(&mut self, token: u32, dst: *mut f32) -> Result<()> {
        // **Cleared HERE, not only set in `sample`.** A forward that errors mid-layer leaves
        // the previous position's logits in the buffer, and a caller that logs the error and
        // reads `logits()` would get a plausible vector for the wrong position. Clearing at
        // the start of every forward makes the accessor's answer "the last COMPLETED sample
        // or nothing".
        self.sampled = false;
        self.embed_row(token, dst)
    }

    /// The row half of [`Self::embed`], with no `sampled` bookkeeping — shared with the
    /// speculative verify, whose rows must be the same normed embedding the decode loop's are.
    ///
    /// `&self`, so the verify can call it while its drafter state is mutably borrowed: the two
    /// are different fields of the engine.
    pub(super) fn embed_row(&self, token: u32, dst: *mut f32) -> Result<()> {
        ensure!(
            (token as usize) < self.cfg.vocab,
            "token {token} is past this model's vocabulary of {}",
            self.cfg.vocab
        );
        let hidden = self.cfg.hidden;
        // SAFETY: `embed` is `[vocab, hidden]` bf16 in the pin and `token < vocab`; `dst` is
        // `hidden` writable f32, the caller's obligation.
        unsafe {
            launch_embed_bf16_row_bcast(
                self.pin.embed.packed,
                token as usize,
                hidden,
                1,
                dst,
                NULL_STREAM,
            )?;
            launch_rmsnorm_weightless_batch(dst, 1, hidden, self.eps_pre, 1.0, NULL_STREAM)
        }
    }

    /// One token at `pos`, every layer the PRIMARY owns — and then the secondary card's
    /// suffix plus its head, if this run offloaded one.
    pub(super) fn hidden_state(&mut self, token: u32, pos: usize) -> Result<()> {
        let x = self.x.ptr() as *mut f32;
        self.embed(token, x)?;
        let cfg = self.cfg;
        for l in 0..self.pin.primary_layers() {
            // The pin request is where a STREAMED layer pays its synchronous 967.942 MB
            // host memcpy (a pinned layer returns immediately) — this arm's real
            // fetch-wait, and the number P6's partition trades against.
            let t = std::time::Instant::now();
            let h = Handles::of(self.pin.layer(l)?);
            self.prof.lap(crate::telemetry::Phase::FetchWait, t);
            self.layer(x, &h, At { layer: l, pos })?;
        }
        if let Some(tail) = &mut self.tail {
            // **One peer copy in and one 8-byte pick out per token**, whatever the suffix
            // length. The span covers the tail's whole drain — its own `sample_row` D2H is
            // this token's only join on that device — so it lands in the bucket that already
            // means "everything still in flight".
            let t = std::time::Instant::now();
            tail.decode(cfg, pos, x as *const f32)?;
            self.prof.lap(crate::telemetry::Phase::Head, t);
            self.sampled = true;
        }
        Ok(())
    }

    /// **The prompt, LAYER-MAJOR: every token through layer `l` before any token reaches
    /// `l+1`.**
    ///
    /// Identical arithmetic to running the tokens one at a time — the same launches with the
    /// same arguments, only reordered, so the logits are bit-for-bit what a token-major loop
    /// produced.
    ///
    /// **What it buys is the residency, and that is the whole point.** `pin.layer(l)` is
    /// called ONCE per layer per chunk instead of once per layer per token, so a streamed
    /// layer is fetched once for the whole chunk rather than once for every position — and a
    /// streamed Glimmer layer is a synchronous **967.942 MB** host memcpy. At a 2048-token
    /// prompt with 39 layers streaming that is the difference between ~77 TB of memcpy and
    /// ~38 GB.
    ///
    /// **It does NOT batch the math.** Every projection is still a GEMM at `m = 1` and the
    /// attend is still `tq = 1`, which is why the rings stay at their clamped window and the
    /// launcher's `ring_cap >= win + tq - 1` union hazard is not reachable from here. Batching
    /// the math is a further step: it needs a rows dimension on the centered norm and a
    /// per-row position on the rope, and it changes the arithmetic — so it belongs to whoever
    /// can re-measure the gates.
    // ponytail: reorder only; batch the math when someone can price the kernel changes.
    fn prefill(&mut self, tokens: &[u32], enabled: bool) -> Result<()> {
        ensure!(!tokens.is_empty(), "an empty prompt has nothing to prefill");
        let progress =
            crate::seam::PrefillProgress::new("glimmer", tokens.len(), PREFILL_CHUNK, enabled);
        for (c, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            self.prefill_chunk(chunk, c * PREFILL_CHUNK)?;
            progress.done(c * PREFILL_CHUNK + chunk.len());
        }
        Ok(())
    }

    /// One chunk of the prompt, layer-major: embed every position, then walk the layers.
    ///
    /// Split out of [`Self::prefill`] so the chunk loop and the layer-major walk are one
    /// statement each — CodeScene read the three-deep nest as Bumpy Road Ahead, and it is
    /// right that the two nests answer different questions: the outer one is a MEMORY bound
    /// ([`PREFILL_CHUNK`], the residual-stream trade) and this one is the residency reorder.
    ///
    /// `base` is the absolute position of `chunk[0]`. Every chunk runs EVERY layer before the
    /// next chunk starts, so layer `l`'s KV cache already holds every position below `base`
    /// when this chunk's attends run — which is what makes the chunk size free to choose.
    fn prefill_chunk(&mut self, chunk: &[u32], base: usize) -> Result<()> {
        let (xs, hidden) = (self.xs.ptr() as *mut f32, self.cfg.hidden);
        for (i, &tok) in chunk.iter().enumerate() {
            // SAFETY: `xs` is `PREFILL_CHUNK · hidden` f32 and `i < chunk.len() <= CHUNK`.
            self.embed(tok, unsafe { xs.add(i * hidden) })?;
        }
        let cfg = self.cfg;
        for l in 0..self.pin.primary_layers() {
            // **ONE pin request per layer per chunk** — the saving, and also what keeps the
            // captured-pointer rule satisfied: no other layer is requested between this
            // capture and the launches that read it.
            let h = Handles::of(self.pin.layer(l)?);
            for i in 0..chunk.len() {
                // SAFETY: as above.
                let at = At {
                    layer: l,
                    pos: base + i,
                };
                self.layer(unsafe { xs.add(i * hidden) }, &h, at)?;
            }
            // **The drafter's context is captured HERE, per chunk, while the rows are live.**
            // The residual stream after layer `l` is the reference's `hidden_states[l + 1]`,
            // and the encoder concatenates exactly the layers the drafter's config names.
            if let Some(slot) = self.capture_slot(l) {
                self.spec
                    .as_mut()
                    .context("a capture slot without a drafter")?
                    .capture_rows(xs as *const f32, chunk.len(), slot)?;
            }
        }
        // One ingest per chunk, in `block_size` slices — the drafter's cache now ends at
        // `base + chunk.len()`, so the first draft after the prompt sees the whole prefix.
        if let Some(spec) = self.spec.as_mut() {
            spec.ingest_capture(chunk.len(), base)?;
        }
        if let Some(tail) = &mut self.tail {
            // The chunk's rows cross in ONE peer copy — the same reorder that makes a streamed
            // layer's fetch once-per-chunk also makes the tail's transfer once-per-chunk.
            tail.prefill(
                cfg,
                Chunk {
                    base,
                    rows: chunk.len(),
                },
                xs as *const f32,
            )?;
        }
        Ok(())
    }

    /// Prefill `prompt` and sample the token that follows it.
    pub(super) fn prefill_and_sample(&mut self, prompt: &[u32], enabled: bool) -> Result<u32> {
        self.prefill(prompt, enabled)?;
        // The head reads the last position, which is the last row of the last chunk.
        let last = (prompt.len() - 1) % PREFILL_CHUNK;
        if let Some(tail) = &mut self.tail {
            // The last row is ALREADY on the secondary card — the tail's own `xs` — so this is
            // the head chain with no transfer at all.
            tail.sample_row(last)?;
            self.sampled = true;
            return tail.token();
        }
        // SAFETY: `xs` holds `PREFILL_CHUNK` rows of `hidden` f32 and `last` is inside it.
        let x = unsafe { (self.xs.ptr() as *const f32).add(last * self.cfg.hidden) };
        self.sample(x)
    }

    /// The hidden state `hidden_state` left, for the decode path's sampler.
    pub(super) fn sample_x(&mut self) -> Result<u32> {
        if let Some(tail) = &self.tail {
            return tail.token();
        }
        self.sample(self.x.ptr() as *const f32)
    }

    /// The logit path: final norm, head, softcap, argmax.
    ///
    /// **The final norm is the PLAIN form** (`x·rsqrt(mean(x²)+eps)·w`), not the centered one
    /// the four per-layer norms take. Two launchers rather than one with a flag, and the
    /// reason is that the wrong substitution here is silent in one direction: a centered
    /// norm's weight is initialised to zeros, so `plain(centered_weight)` multiplies the
    /// residual stream by ≈0 and crashes into garbage, while `centered(plain_weight)` scales
    /// by ≈2 and stays fluent.
    ///
    /// **The softcap cannot move the argmax below it**, so this function's return value is the
    /// same with or without it. It is here because every probability depends on it — and that
    /// is why a greedy gate cannot be this path's evidence.
    fn sample(&mut self, x: *const f32) -> Result<u32> {
        // Head bucket: on this arm the `device_sync` below is the ONLY per-token join,
        // so this span drains the entire layer stack's execution, not just the head
        // chain — stated on `telemetry::ProfileSummary`'s field table.
        let t = std::time::Instant::now();
        let (hidden, vocab) = (self.cfg.hidden, self.cfg.vocab);
        // **The absence is the type's job.** An offloaded run deliberately did not place
        // either tensor here, so reaching this function would read a slab that was never
        // allocated; the guard turns that into the message naming the real cause.
        let (Some(norm), Some(head)) = (self.pin.final_norm, self.pin.head) else {
            bail!(
                "the primary's head path ran with `lm_head` on the secondary GPU — that run's \
                 tail owns the final norm and the logits"
            );
        };
        // The head stays bf16 in BOTH artifact formats — requantizing a tensor read once per
        // token is a quality question `--fp8` deliberately does not take up.
        let tail = LogitTail {
            norm_w: norm,
            head,
            hidden,
            vocab,
            eps: self.eps_pre,
            mult: self.cfg.output_multiplier as f32,
            cap: self.cfg.final_logit_softcapping as f32,
        };
        // SAFETY: `x` is the `hidden` f32 the layer loop left; `norm` is `hidden` f32 in the
        // pin; `logits` is `vocab` writable f32; `pick` is 8 bytes taking one i32 then one
        // f32.
        unsafe {
            let logits = self.logits.ptr() as *mut f32;
            logit_tail(x, self.xn.ptr() as *mut f32, logits, &tail)?;
            launch_pick(
                self.logits.ptr() as *const f32,
                vocab,
                self.pick.ptr() as *mut u8,
            )?;
        }
        device_sync()?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        self.sampled = true;
        read_pick(&self.pick, &mut Vec::new(), self.cfg.vocab)
    }

    /// The logit vector the last sample produced — post-softcap, `vocab` long.
    ///
    /// **The only way to see this model's logit path at all.** `output_multiplier` and
    /// `final_logit_softcapping` are argmax-invariant by construction, so a greedy gate, a
    /// teacher-forced argmax check and a byte-identical-output comparison are all blind to
    /// their being wrong or absent; every probability, NLL and confidence value is wrong
    /// regardless.
    ///
    /// **On an offloaded run this reads the SECONDARY card's buffer**, after the pick readback
    /// that already joined that device — the same bytes, the same post-softcap values, one
    /// device over.
    ///
    /// **Not an instrument in the sense `CLAUDE.md` puts behind a feature and a flag.** Those
    /// are gated because they perturb what they measure. This is a D2H of a buffer that
    /// already exists, after the `device_sync` `sample` already performs, and nothing on the
    /// decode path calls it.
    pub fn logits(&self) -> Result<Vec<f32>> {
        if let Some(tail) = &self.tail {
            return tail.logits();
        }
        // `DeviceBuf::new` is a bare `hipMalloc` with no zero-fill, so before the first
        // `sample` this buffer is whatever the allocator handed back. Returning that is worse
        // than useless for the one thing this accessor exists for — a garbage-but-plausible
        // logit vector is exactly what a probability-space check is meant to catch.
        ensure!(
            self.sampled,
            "no logits yet: `sample` has not run on this engine, so this buffer holds \
             whatever `hipMalloc` returned"
        );
        read_f32s(&self.logits, self.cfg.vocab)
    }

    /// The branch buffer as the last completed layer left it — its post-FFN norm output,
    /// `hidden` long, before the residual add.
    ///
    /// **This is the only window onto an INTERMEDIATE, and it exists for one defect.** The two
    /// epsilons are 1e-5 and 1e-8, assigned by position, and a transposition is invisible to
    /// every whole-chain gate — measured, on a synthetic fixture AND on Muse Glimmer's own
    /// weights. The reason is the residual add: the branch enters a stream that dominates it,
    /// so by the logits the difference is ~5e-6. One layer upstream it is 41.8-56.6x
    /// (`old:tests/glimmer_norm.rs`, on the reference's own captures), and that is where this
    /// reads.
    ///
    /// **Which layer's branch it holds is the CALLER's arrangement** — the engine keeps one
    /// branch buffer and every layer overwrites it, so reading a particular layer means
    /// running a model truncated to end there. That is also why this needs no layer argument.
    /// On an offloaded run it holds the LAST TAIL layer's branch, which is the last completed
    /// layer — the same question answered one device over.
    pub fn branch(&self) -> Result<Vec<f32>> {
        if let Some(tail) = &self.tail {
            return tail.branch();
        }
        ensure!(
            self.sampled,
            "no branch yet: no forward has completed on this engine"
        );
        read_f32s(&self.br, self.cfg.hidden)
    }
}

// **The greedy loop is `crate::greedy`'s; this is Glimmer's arm of it** — the layer-major
// prefill, the one-token step, and the `--mtp` iteration that replaces that step. Synchronous,
// where GLM's is an async flow: GLM's `forward` awaits the expert stream inline, so its loop runs
// under `block_on`; a Glimmer layer's fill is a host memcpy that has completed by the time the
// pin returns, so an async wrapper here would be a runtime with no suspension point. When the
// fill goes async (see `pin::Slot::fill`'s upgrade path) this arm leaves the shared loop for
// GLM's shape.
//
// The decode joins the device on every error path, which matters most here: `GlimmerEngine`
// has no `Drop` and its field order frees the weight slab (`pin`, first) before the activation
// buffers whose free would implicitly join.
//
// Teacher forcing scores [`GlimmerEngine::logits`]: post-softcap, the model's real
// distribution, and read after the `device_sync` that `sample` already pays. Its position 0
// goes through `prefill_and_sample`, unlike GLM's `score`, which moved onto `forward`
// (2026-08-16) because GLM is the arm the TF-alignment gate pairs against a pinned reference;
// this arm has no such comparison, and `prefill_and_sample` is where its slot placement
// happens; if a Glimmer reference pairing ever lands, move position 0 onto `hidden_state`/
// `sample_x` first. Counters rebase after it — the first forward is where every streamed layer
// pays its 967.942 MB slot fill, so reading them before it would put the whole warm-up into the
// `.nll` header's `hit_pct` while `--bench` excluded it (review, 2026-08-16).
crate::greedy::greedy_arm!(GlimmerEngine<'_> {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.prefill_and_sample(prompt, progress)
    }
    /// Layer-slot hits and fills: the seam's `hits`/`misses` at this arm's own granularity —
    /// see `DecodeStats` for why the counts are not comparable across arms.
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        let (pinned, streamed) = self.residency();
        format!(
            " (layer-major) | {pinned} layers pinned, {streamed} streamed | {} slot fills, {} hits",
            f0.misses, f0.hits
        )
    }
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.hidden_state(cur, pos)?;
        self.sample_x()
    }
    /// **`--mtp` replaces the single-token step, it does not wrap it.** One speculative step
    /// does what one autoregressive iteration does — offer `cur`, advance one position — plus
    /// whatever drafts the target verified beyond it.
    fn advance(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Advanced {
        match self.spec {
            Some(_) => self.spec_step(Anchor { tok: cur, pos }, out.emit, out.sink),
            None => Ok(Some((pos + 1, self.step(cur, pos)?))),
        }
    }
    fn decode_done(&self) {
        if let Some(state) = &self.spec {
            state.report();
        }
    }
});
