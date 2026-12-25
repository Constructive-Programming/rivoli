//! Greedy decoding, shared by every synchronous arm: the request's admission, the argmax
//! kernel's result word and the refusal that judges it, and the loop itself.
//!
//! **The pick.** Every arm's head ends in `launch_argmax`; before [`Pick`] each decoded the 8
//! bytes itself, and one (Inkling) never looked at the value at all, so a NaN blow-up there
//! silently decoded token 0.
//!
//! **The loop.** [`decode`] and [`score`] are the one copy of reset → prefill → PREFILL line →
//! counter rebase → [`Emit`] loop → stats, and of the teacher-forced walk;
//! an arm supplies a [`GreedyArm`] — its prefill, its step, its counters. GLM is the exception:
//! its forward is async around a streamed pool, so its loop runs under `block_on` in
//! `glm/decode.rs` and borrows only the admission and the pick from here.
//!
//! The pure half ([`Pick`], [`GenSpec::admit`]) is ungated so the deviceless arm runs its
//! tests; everything that names a device is gated.

use crate::seam::GenSpec;
use anyhow::{Result, bail, ensure};

impl<'a> GenSpec<'a> {
    /// A request without `--progress`: the library caller's and the tests' form.
    pub fn new(prompt: &'a [u32], ngen: usize, eos: &'a [u32]) -> Self {
        Self {
            prompt,
            ngen,
            eos,
            progress: false,
        }
    }

    /// The door every arm's decode passes: a non-empty prompt, and room in the KV cache for
    /// the prompt plus the WHOLE budget. The budget, not the tokens a run happens to emit before
    /// EOS, because the alternative is a refusal from `forward` minutes into a decode where a
    /// request that cannot fit is known at the door. (`serve` clamps its budget to
    /// `max_ctx - prompt - 1` before it asks, so it never meets this.) `checked_add`: a wrapped
    /// sum would satisfy the bound and then write past the end of a KV cache.
    pub fn admit(&self, max_ctx: usize) -> Result<()> {
        let (prompt, ngen) = (self.prompt.len(), self.ngen);
        ensure!(prompt > 0, "empty prompt");
        ensure!(
            prompt.checked_add(ngen).is_some_and(|n| n <= max_ctx),
            "a {prompt}-token prompt plus {ngen} new does not fit the {max_ctx} positions this \
             engine's KV cache holds"
        );
        Ok(())
    }
}

/// Bytes the argmax kernel writes per row: an `i32` index at +0, the `f32` winning logit at +4.
pub const PICK_BYTES: usize = 8;

/// One argmax result, exactly as the kernel wrote it. The fields are private so the only way to
/// a token is [`Pick::token`], refusal included.
#[derive(Clone, Copy, Debug)]
pub struct Pick {
    idx: i32,
    val: f32,
}

impl Pick {
    /// The first [`PICK_BYTES`] of a readback. Little-endian because that is the device's
    /// layout; `from_ne_bytes` reads the same bytes on this x86 host but would not say so.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let Some(w) = bytes.get(..PICK_BYTES) else {
            bail!(
                "the argmax readback was {} bytes, expected {PICK_BYTES}",
                bytes.len()
            );
        };
        let word = |o: usize| [w[o], w[o + 1], w[o + 2], w[o + 3]];
        Ok(Self {
            idx: i32::from_le_bytes(word(0)),
            val: f32::from_le_bytes(word(4)),
        })
    }

    /// The raw index, unjudged — for a bit-parity comparison, never as a token.
    pub fn idx(self) -> i32 {
        self.idx
    }

    /// The winning logit — what a caller reads first when it owns a better fault coordinate
    /// than [`Self::token`]'s message (GLM's non-finite tag).
    pub fn val(self) -> f32 {
        self.val
    }

    /// The token, refusing a non-finite winner and an index outside `[0, vocab)`.
    ///
    /// **The VALUE is the fault detector, and the index is not.** `argmax_reduce` initialises
    /// its index to 0 and only ever assigns a candidate index, so an all-NaN row returns index
    /// 0 with no complaint; the winning logit is the only place the blow-up is visible. `old:`
    /// read `ensure!(idx >= 0, "argmax found no finite logit")` for one commit — a branch that
    /// cannot be taken carrying the message of one that matters — and so deleted the ONLY
    /// post-final-layer fault detector, one launch after `logit_softcap` deliberately passes
    /// non-finite values through to preserve it. The range check covers the other way a
    /// plausible token appears from nowhere: a kernel or buffer fault writing past the
    /// vocabulary.
    pub fn token(self, vocab: usize) -> Result<u32> {
        let Self { idx, val } = self;
        ensure!(
            val.is_finite(),
            "the head produced a non-finite winning logit ({val}) at token index {idx} — the \
             forward pass left NaN or Inf, and an argmax over those picks index 0 silently"
        );
        match u32::try_from(idx) {
            Ok(tok) if (tok as usize) < vocab => Ok(tok),
            _ => bail!("argmax returned index {idx}, outside the vocabulary of {vocab}"),
        }
    }
}

/// A device buffer the host can read a prefix of — the primary's [`crate::device::DeviceBuf`]
/// and the secondary's [`crate::secondary::SecondaryBuf`] alike.
#[cfg(feature = "rocm")]
pub(crate) trait Readback {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()>;
}

#[cfg(feature = "rocm")]
impl Readback for crate::device::DeviceBuf {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()> {
        crate::device::DeviceBuf::copy_out_prefix(self, out, len)
    }
}

#[cfg(feature = "rocm")]
impl Readback for crate::secondary::SecondaryBuf {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()> {
        crate::secondary::SecondaryBuf::copy_out_prefix(self, out, len)
    }
}

/// The first `n` f32 of a device buffer, on the host. The `copy_out_prefix` length and the
/// decode width are one fact written once: a pair that disagreed would return a shorter vector
/// rather than an error.
#[cfg(feature = "rocm")]
pub(crate) fn read_f32s(b: &impl Readback, n: usize) -> Result<Vec<f32>> {
    let mut raw = Vec::new();
    b.copy_out_prefix(&mut raw, n * 4)?;
    rivoli_core::num::f32s_le(&raw).ok_or_else(|| anyhow::anyhow!("a ragged f32 readback"))
}

/// Launch the argmax kernel over one `vocab`-f32 row, writing one [`Pick`] at `pick`.
///
/// # Safety
/// `row` holds `vocab` live f32 and `pick` [`PICK_BYTES`] writable, 4-aligned bytes, both on
/// the current device and live until the next join.
#[cfg(feature = "rocm")]
pub(crate) unsafe fn launch_pick(row: *const f32, vocab: usize, pick: *mut u8) -> Result<()> {
    // SAFETY: the caller's contract; the f32 slot is offset by exactly the i32's width.
    unsafe { rivoli_backend::launch_argmax(row, vocab, pick.cast(), pick.add(4).cast()) }
}

/// [`launch_pick`] over `rows` consecutive `vocab`-f32 rows, one [`Pick`] per row at a
/// [`PICK_BYTES`] stride — the batched heads (GLM's rows, Glimmer's speculative verify,
/// Inkling's k-row verify).
///
/// # Safety
/// `logits` holds `rows · vocab` live f32 and `picks` `rows · PICK_BYTES` writable bytes.
#[cfg(feature = "rocm")]
pub(crate) unsafe fn launch_picks(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    picks: *mut u8,
) -> Result<()> {
    for r in 0..rows {
        // SAFETY: row `r < rows` of both, per the caller's contract.
        unsafe { launch_pick(logits.add(r * vocab), vocab, picks.add(r * PICK_BYTES))? };
    }
    Ok(())
}

/// The tokens of a readback of consecutive [`Pick`]s, each judged by [`Pick::token`].
pub fn tokens(host: &[u8], vocab: usize) -> Result<Vec<u32>> {
    host.chunks_exact(PICK_BYTES)
        .map(|c| Pick::decode(c)?.token(vocab))
        .collect()
}

/// D2H the one [`Pick`] at the start of `buf` and judge it. The copy is a blocking null-stream
/// `hipMemcpy`, so it is itself a join of every null-stream launch before it; a caller that
/// owns a stronger join (`device_sync`) makes it first.
#[cfg(feature = "rocm")]
pub(crate) fn read_pick(buf: &impl Readback, host: &mut Vec<u8>, vocab: usize) -> Result<u32> {
    buf.copy_out_prefix(host, PICK_BYTES)?;
    Pick::decode(host)?.token(vocab)
}

/// A synchronous arm's head output: the `vocab`-f32 logit row the head writes, and the
/// [`Pick`] slot its argmax reduces that row into, with the host bytes the blocking D2H fills.
#[cfg(feature = "rocm")]
pub(crate) struct HeadOut {
    pub(crate) logits: crate::device::DeviceBuf,
    vocab: usize,
    pick: crate::device::DeviceBuf,
    host: Vec<u8>,
}

#[cfg(feature = "rocm")]
impl HeadOut {
    pub(crate) fn new(vocab: usize) -> Result<Self> {
        Self::with_rows(vocab, 1)
    }

    /// Room for `rows` logit rows and their picks: a head that verifies drafts.
    pub(crate) fn with_rows(vocab: usize, rows: usize) -> Result<Self> {
        Ok(Self {
            logits: crate::device::DeviceBuf::new(rows * vocab * size_of::<f32>())?,
            vocab,
            pick: crate::device::DeviceBuf::new(rows * PICK_BYTES)?,
            host: Vec::new(),
        })
    }

    /// The token each of the first `rows` logit rows, `width` ids wide, picks. The readback is the
    /// join, lapped as `Head`.
    pub(crate) fn picks(
        &mut self,
        prof: &mut crate::telemetry::Phases,
        (rows, width): (usize, usize),
    ) -> Result<Vec<u32>> {
        let t = std::time::Instant::now();
        let bytes = rows * PICK_BYTES;
        ensure!(
            bytes <= self.pick.len() && width <= self.vocab,
            "{rows} picks of {width} ids do not fit the head"
        );
        // SAFETY: `logits` and `pick` hold `rows` rows, as just checked for `pick`.
        unsafe { launch_picks(self.logits.ptr().cast(), rows, width, self.pick.ptr_mut())? };
        self.pick.copy_out_prefix(&mut self.host, bytes)?;
        prof.lap(crate::telemetry::Phase::Head, t);
        tokens(&self.host, width)
    }

    /// The logit row on the host — what teacher forcing scores.
    pub(crate) fn read_logits(&self) -> Result<Vec<f32>> {
        read_f32s(&self.logits, self.vocab)
    }

    /// [`launch_pick`] over a `vocab`-f32 `row`, `device_sync`, [`read_pick`] — the arms (K3,
    /// V4, V4.1, Qwen) whose head join is a full device sync rather than the D2H alone. No `Head`
    /// lap: V4.1's verify rows call it inside a match that laps once around all of them.
    ///
    /// # Safety
    /// `row` holds `vocab` live f32 on the current device.
    pub(crate) unsafe fn argmax_row(&mut self, row: *const f32) -> Result<u32> {
        // SAFETY: the caller's contract; `pick` holds `PICK_BYTES`.
        unsafe { launch_pick(row, self.vocab, self.pick.ptr_mut())? };
        rivoli_backend::device_sync()?;
        read_pick(&self.pick, &mut self.host, self.vocab)
    }

    /// The per-token pick: the offloaded head's when the arm placed one on the secondary GPU
    /// (its own blocking D2H is the join), else [`Self::argmax_row`] over [`Self::logits`] —
    /// judged by [`Pick::token`] and lapped as `Head`. The sync is nominally redundant while
    /// everything rides the null stream, and exactly the redundancy that stops being redundant
    /// when the tail moves onto one — the join someone forgets is the recorded failure mode, so
    /// it is owned here.
    pub(crate) fn argmax(
        &mut self,
        prof: &mut crate::telemetry::Phases,
        offloaded: Option<&mut crate::secondary::SecondaryHead>,
    ) -> Result<u32> {
        let t = std::time::Instant::now();
        let tok = match offloaded {
            Some(head) => head.argmax()?.token(self.vocab)?,
            // SAFETY: `logits` holds `vocab` f32.
            None => unsafe { self.argmax_row(self.logits.ptr().cast())? },
        };
        prof.lap(crate::telemetry::Phase::Head, t);
        Ok(tok)
    }
}

/// The single-row logit tail's weights and dims: the final (PLAIN) RMSNorm, the bf16 lm_head,
/// and the softcap `cap · tanh(mult · x / cap)`. `mult` is the pre-cap logit multiplier —
/// Glimmer's `output_multiplier`, 1.0 on Inkling.
#[cfg(feature = "rocm")]
#[derive(Clone, Copy)]
pub struct LogitTail {
    pub norm_w: *const f32,
    pub head: crate::resident::Bf16Weight,
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub mult: f32,
    pub cap: f32,
}

/// Final RMSNorm into `xn`, the lm_head into `logits`, the softcap in place — the row
/// [`launch_pick`] then reduces.
///
/// The head is a `launch_gemv_bf16` at `nrow = 1`, and must stay one: that is the launch the
/// secondary head's `use_gemv_bf16` path mirrors, so an offloaded head is bit-identical to this
/// one only while both reduce a single row through the same kernel.
///
/// # Safety
/// `x`/`xn` are `hidden` live f32, `logits` is `vocab` live f32, `norm_w` is `hidden` f32,
/// `head.packed` is `vocab·hidden` live bf16; all outlive the null-stream launches.
#[cfg(feature = "rocm")]
pub unsafe fn logit_tail(
    x: *const f32,
    xn: *mut f32,
    logits: *mut f32,
    t: &LogitTail,
) -> Result<()> {
    use rivoli_backend::{NULL_STREAM, launch_logit_softcap, launch_rmsnorm_single};
    // SAFETY: the caller's contract; `xn` is `hidden` f32 for the norm's one row.
    unsafe { launch_rmsnorm_single(x, t.norm_w, t.hidden, t.eps, xn) }?;
    let head = crate::resident::ProjWeight::Bf16(t.head);
    // SAFETY: the caller's contract; `gemv` checks the `i_dim` agreement.
    let row = crate::resident::Shape {
        i_dim: t.hidden,
        nrow: 1,
    };
    unsafe { head.gemv(xn, logits, row) }?;
    // SAFETY: `logits` is `vocab` live f32; the softcap is in place.
    unsafe { launch_logit_softcap(logits, t.vocab, t.mult, t.cap, NULL_STREAM) }
}

/// The token-emission protocol every decode loop shares — **one author for "is this token
/// output?", "may the run continue?" and "what did the run measure?".**
///
/// The synchronous arms share one loop ([`decode`]); GLM's async flow around a streamed
/// pool keeps its own, and the protocol around both must not be reimplemented per arm.
///
/// **`old:` has the receipt.** Its Glimmer driver pushed the stop token and then tested for
/// it, so an EOS-terminated run rendered the marker into the printed completion and reported
/// one token more than it produced — two decode drivers in one binary disagreeing about
/// whether the terminator is output, which a golden comparison inherits silently. That is a
/// second-authority bug, and the fix is one authority rather than a second careful copy.
/// `build.rs`'s duplication gate reported the second copy the moment this arm landed, which
/// is the gate arriving at the same conclusion.
///
/// `#[cfg(feature = "rocm")]` because its only consumers are the arms, which are: a
/// backendless build has no loop to run this protocol for.
#[cfg(feature = "rocm")]
pub(crate) struct Emit<'a> {
    eos: &'a [u32],
    ngen: usize,
    ids: Vec<u32>,
}

#[cfg(feature = "rocm")]
impl<'a> Emit<'a> {
    pub(crate) fn new(spec: &GenSpec<'a>) -> Self {
        Self {
            eos: spec.eos,
            ngen: spec.ngen,
            ids: Vec::with_capacity(spec.ngen),
        }
    }

    /// Offer the token decided at the current position. **False means stop.**
    ///
    /// A stop token ends the run WITHOUT being pushed or handed to `sink` — it is not part of
    /// the output. `sink` sees every emitted token before the next forward starts: `serve`
    /// streams from it and returns false when the client hangs up, otherwise a closed
    /// connection would keep the sole-tenant GPU busy for the rest of the budget.
    pub(crate) fn offer(&mut self, tok: u32, sink: &mut dyn FnMut(u32) -> bool) -> bool {
        // The zero-budget check lives HERE, at the protocol's one author: the push-then-check
        // shape below emits one token at ngen 0, and a library caller can land on it.
        if self.ngen == 0 || self.eos.contains(&tok) {
            return false;
        }
        self.ids.push(tok);
        // `sink` is called before the budget is consulted, exactly as the two hand-written
        // loops did: the caller is told about the token it just got even when it is the last.
        sink(tok) && self.ids.len() < self.ngen
    }

    /// The budget a speculative step clamps its verify block against.
    pub(crate) fn remaining(&self) -> usize {
        self.ngen.saturating_sub(self.ids.len())
    }

    /// Close the run: the ids, the stats over `decode`, and the phase profile — built and
    /// REPORTED here, at the protocol's one author, so no arm can ship a decode whose
    /// buckets were silently never printed.
    ///
    /// The elapsed time is the ARM's, not a clock this owns, and that is deliberate: stats
    /// describe steady-state decode and must EXCLUDE the cold prefill, so the instant they
    /// start from is a point inside the arm's own flow (GLM's is inside its `block_on`).
    /// `phases` is rebased by the arm for the same reason, with `Phases::since`, exactly
    /// as `hits`/`misses` arrive as deltas.
    pub(crate) fn finish(
        self,
        decode: std::time::Duration,
        fetched: crate::seam::Fetched,
        phases: &crate::telemetry::Phases,
    ) -> crate::seam::Decoded {
        let crate::seam::Fetched { hits, misses } = fetched;
        let decode_s = decode.as_secs_f64();
        let stats = crate::seam::DecodeStats {
            decode_s,
            tok_s: self.ids.len() as f64 / decode_s.max(1e-9),
            hits,
            misses,
        };
        tracing::info!(
            "DECODE: {} tokens in {:.1} s = {:.2} tok/s | {} hits / {} misses",
            self.ids.len(),
            stats.decode_s,
            stats.tok_s,
            stats.hits,
            stats.misses,
        );
        let hit_pct = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
        let profile =
            crate::telemetry::ProfileSummary::from_decode(phases, decode, self.ids.len(), hit_pct);
        profile.report();
        crate::seam::Decoded {
            ids: self.ids,
            stats,
            profile,
        }
    }
}

/// One decode-loop iteration's result: the next `(pos, cur)`, or `None` when the iteration
/// itself already ended the run.
#[cfg(feature = "rocm")]
pub(crate) type Advanced = Result<Option<(usize, u32)>>;

/// The emission side of one decode iteration — what a step that may emit more than one token
/// offers its accepted drafts to.
#[cfg(feature = "rocm")]
pub(crate) struct Offer<'r, 'a> {
    pub emit: &'r mut Emit<'a>,
    pub sink: crate::seam::TokenSink<'r>,
}

/// What the shared loop needs from an arm. Each method is one arm's own spelling of a step the
/// loop sequences; the sequencing, the emission protocol and the counter rebase are not the
/// arm's to vary. An engine implements it through [`greedy_arm`], which supplies the members
/// every engine spells alike.
#[cfg(feature = "rocm")]
pub(crate) trait GreedyArm {
    /// The KV ceiling the engine allocated — [`GenSpec::admit`]'s bound.
    fn max_ctx(&self) -> usize;
    /// Reset per-request state, feed the prompt, and return the token the last position
    /// predicts. The first pick is the PREFILL's: its head join counts toward the prefill's wall,
    /// not the decode's. `progress` is the request's `--progress` ([`GenSpec::progress`]): the
    /// arm reports its prefill through `seam::PrefillProgress` at its own natural unit.
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32>;
    /// The arm-specific tail of the PREFILL line, given the counters as the prefill left them.
    fn prefill_note(&self, f0: crate::seam::Fetched, tokens: usize) -> String;
    /// Feed `cur` at `pos` and decide the next token — one autoregressive step, the unit the
    /// decode loop and the teacher-forced walk are both built from.
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32>;
    /// A step that may emit more than one token (Glimmer's and Qwen's `--mtp`), or `None` when the
    /// run does not draft.
    fn speculate(&mut self, _cur: u32, _pos: usize, _out: Offer<'_, '_>) -> Option<Advanced> {
        None
    }
    /// One decode-loop iteration: [`Self::speculate`], or [`Self::step`] and one position.
    /// Overridden only by an arm that always drafts (V4.1's DSpark); `None` means an accepted draft
    /// already ended the run, the stop `offer` would have returned one iteration later.
    fn advance(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Advanced {
        match self.speculate(cur, pos, out) {
            Some(advanced) => advanced,
            None => Ok(Some((pos + 1, self.step(cur, pos)?))),
        }
    }
    /// Teacher forcing's position 0: the prefill's by default. An arm whose prefill and step
    /// launch different kernels (Qwen's layer-major chunks) scores through its step instead.
    #[cfg(feature = "teacher-forcing")]
    fn score_first(&mut self, tok: u32) -> Result<u32> {
        self.prefill(&[tok], false)
    }
    /// After a successful decode, before it returns — an arm's own run summary line.
    fn decode_done(&self) {}
    fn fetched(&self) -> crate::seam::Fetched;
    fn phases(&self) -> crate::telemetry::Phases;
    /// The logit row the last pick reduced, on the host — what teacher forcing scores.
    #[cfg(feature = "teacher-forcing")]
    fn logit_row(&mut self) -> Result<Vec<f32>>;
}

/// Implement [`GreedyArm`] for an engine: the arm-specific members are passed in, and the rest
/// is what every engine spells alike — over its inherent `max_ctx()`, `fetched()` and
/// `logits()` and its `prof` field — together with the inherent `decode`/`score` entry points
/// the seam and the anchor tests call.
#[cfg(feature = "rocm")]
macro_rules! greedy_arm {
    ($t:ty { $($members:tt)* }) => {
        impl $t {
            /// Prefill, then greedy-decode — [`crate::greedy::decode`] over this arm.
            pub fn decode(
                &mut self,
                spec: crate::seam::GenSpec<'_>,
                sink: crate::seam::TokenSink<'_>,
            ) -> anyhow::Result<crate::seam::Decoded> {
                crate::greedy::decode(self, &spec, sink)
            }

            /// Teacher-forced scoring — [`crate::greedy::score`] over this arm.
            #[cfg(feature = "teacher-forcing")]
            pub fn score(&mut self, ids: &[u32]) -> anyhow::Result<crate::seam::Scored> {
                crate::greedy::score(self, ids)
            }
        }

        impl crate::greedy::GreedyArm for $t {
            fn max_ctx(&self) -> usize {
                self.max_ctx()
            }
            fn fetched(&self) -> crate::seam::Fetched {
                self.fetched()
            }
            fn phases(&self) -> crate::telemetry::Phases {
                self.prof
            }
            #[cfg(feature = "teacher-forcing")]
            fn logit_row(&mut self) -> anyhow::Result<Vec<f32>> {
                self.logits()
            }
            $($members)*
        }
    };
}
#[cfg(feature = "rocm")]
pub(crate) use greedy_arm;

/// Join the device on ANY error before the caller can drop buffers whose kernels may still be
/// in flight. The engines have no `Drop`, and pin-first field order frees the weight slab
/// before the activation buffers whose free would implicitly join — so an error returned
/// mid-layer would otherwise unmap a slab with that layer's kernels still reading it.
#[cfg(feature = "rocm")]
pub(crate) fn joined<T>(res: Result<T>) -> Result<T> {
    res.inspect_err(|_| drop(rivoli_backend::device_sync()))
}

/// Teacher-forced scoring over `ids`: the SAME `prefill`/`step` calls the decode loop makes, so
/// the scored path cannot diverge from the decoded one (the fidelity argument lives on
/// `score::walk`), plus one read-only D2H of the logit row per position. Counters rebase AFTER
/// position 0, whose fill is warm-up exactly as in [`decode`].
#[cfg(all(feature = "rocm", feature = "teacher-forcing"))]
pub(crate) fn score<A: GreedyArm + ?Sized>(
    arm: &mut A,
    ids: &[u32],
) -> Result<crate::seam::Scored> {
    crate::score::admit(ids, arm.max_ctx())?;
    joined((|| {
        let mut own = arm.score_first(ids[0])?;
        let f0 = arm.fetched();
        let tally = crate::score::walk(ids, |next| {
            let (row, at) = (arm.logit_row()?, own);
            if let Some((t, pos)) = next {
                own = arm.step(t, pos)?;
            }
            Ok((row, at))
        })?;
        tally.into_scored(arm.fetched().since(f0))
    })())
}

/// Prefill, then greedy-decode up to `spec.ngen` tokens, stopping on any `spec.eos`. `sink`
/// sees each token the moment it lands, BEFORE the next forward, and may stop the run by
/// returning false — server mode returns false when the client hangs up, or a closed
/// connection would keep the sole-tenant GPU busy for the rest of the budget. [`Emit`] owns
/// that protocol. Every error path joins the
/// device ([`joined`]).
#[cfg(feature = "rocm")]
pub(crate) fn decode<A: GreedyArm + ?Sized>(
    arm: &mut A,
    spec: &GenSpec<'_>,
    sink: crate::seam::TokenSink<'_>,
) -> Result<crate::seam::Decoded> {
    spec.admit(arm.max_ctx())?;
    let out = joined((|| {
        let n = spec.prompt.len();
        let wall = std::time::Instant::now();
        let mut cur = arm.prefill(spec.prompt, spec.progress)?;
        // The prefill's OWN cost, reported before the counters rebase — they exist to EXCLUDE
        // the prefill from the decode stats, so without this line its reads would go unreported.
        let f0 = arm.fetched();
        let secs = wall.elapsed().as_secs_f64();
        tracing::info!(
            "PREFILL: {n} tokens in {secs:.1} s{}",
            arm.prefill_note(f0, n)
        );
        let decode_wall = std::time::Instant::now();
        let prof0 = arm.phases();
        let mut emit = Emit::new(spec);
        // `cur` is the token AT `pos`, decided but not yet fed through the model.
        let mut pos = n;
        while emit.offer(cur, sink) {
            let out = Offer {
                emit: &mut emit,
                sink: &mut *sink,
            };
            let Some(next) = arm.advance(cur, pos, out)? else {
                break;
            };
            (pos, cur) = next;
        }
        let ph = arm.phases().since(&prof0);
        Ok(emit.finish(decode_wall.elapsed(), arm.fetched().since(f0), &ph))
    })())?;
    arm.decode_done();
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom
    use super::*;

    fn bytes(idx: i32, val: f32) -> Vec<u8> {
        [idx.to_le_bytes(), val.to_le_bytes()].concat()
    }

    fn token(idx: i32, val: f32, vocab: usize) -> Result<u32> {
        Pick::decode(&bytes(idx, val))?.token(vocab)
    }

    #[test]
    fn a_finite_in_range_pick_is_its_token() {
        assert_eq!(token(7, -3.5, 8).unwrap(), 7);
        assert_eq!(
            token(0, f32::MIN_POSITIVE / 2.0, 1).unwrap(),
            0,
            "denormal is finite"
        );
        // A longer buffer (GLM's MAXROW rows + tag) decodes its first row.
        let mut long = bytes(3, 1.0);
        long.extend_from_slice(&bytes(5, 2.0));
        assert_eq!(Pick::decode(&long).unwrap().token(8).unwrap(), 3);
    }

    /// The Inkling defect: an all-NaN row comes back as index 0, a real token. The value is
    /// the only witness, so each non-finite class must be refused at index 0.
    #[test]
    fn a_non_finite_winner_is_refused_even_at_index_zero() {
        for val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = token(0, val, 8).expect_err("non-finite winner accepted");
            assert!(e.to_string().contains("non-finite winning logit"), "{e}");
        }
    }

    #[test]
    fn an_index_outside_the_vocabulary_is_refused() {
        for idx in [-1, 8, i32::MAX] {
            let e = token(idx, 1.0, 8).expect_err("out-of-range index accepted");
            assert!(e.to_string().contains("outside the vocabulary"), "{e}");
        }
    }

    #[test]
    fn admission_wants_a_prompt_and_room_for_the_whole_budget() {
        let spec = |prompt: &'static [u32], ngen| GenSpec::new(prompt, ngen, &[]);
        assert!(spec(&[1, 2], 2).admit(4).is_ok(), "exactly full fits");
        let e = spec(&[1, 2], 3).admit(4).expect_err("one past the cache");
        assert!(
            e.to_string().contains("does not fit the 4 positions"),
            "{e}"
        );
        let e = spec(&[], 1).admit(4).expect_err("empty prompt admitted");
        assert!(e.to_string().contains("empty prompt"), "{e}");
        assert!(
            spec(&[1], usize::MAX).admit(usize::MAX).is_err(),
            "wrapped sum admitted"
        );
    }

    #[test]
    fn a_short_readback_is_refused() {
        let e = Pick::decode(&[0; 7]).expect_err("short readback decoded");
        assert!(e.to_string().contains("7 bytes"), "{e}");
    }
}
