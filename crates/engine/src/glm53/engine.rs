//! The forward pass: the embedding into the residual streams, the layers, the streams' mean and
//! the head.
//!
//! A pass is 1 to `Dims::rows` consecutive tokens. A decode step is a pass of one, a prompt is cut
//! into passes of `Dims::rows`, and nothing else tells the two apart.

use super::geometry::Dims;
use super::linear::{self, LinearRows, LinearScratch, LinearState};
use super::moe::{Held, MoeExtents};
use super::moe::run::{MoeScratch, Rows};
use super::pin::{Pin, PinSpec};
use super::sparse::{self, SparseScratch, SparseState, SparseStep};
use super::weights::{AttnPin, FfnPin, LayerPin, Residual};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::greedy::{Advanced, HeadOut, Offer, greedy_arm};
use crate::resident::PinCfg;
use crate::seam::{Fetched, PrefillProgress};
use crate::telemetry::{Phase, Phases};
use crate::v4::forward::{Embed, Hc, HcGeom, HcOut, SubNorm, hc_pre, join_layer};
use anyhow::{Context as _, Result, bail, ensure};
use rivoli_artifact::glm53_config::Glm53TextConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemv_bf16, launch_rmsnorm_batch, rivoli_hc_blend_only,
};
use std::time::Instant;

mod ahead;
mod draft;
pub use draft::DRAFTS;
use draft::Drafter;

/// The most tokens of a prompt one pass carries.
pub const PASS_ROWS: usize = 2048;

/// One layer's attention state, of its pin's kind.
enum AttnState {
    Linear(LinearState),
    Sparse(SparseState),
}

impl AttnState {
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::Linear(s) => s.reset(),
            Self::Sparse(s) => {
                s.reset();
                Ok(())
            }
        }
    }
}

/// The rows one sublayer call takes, and what a sparse one attends.
#[derive(Clone, Copy)]
struct Span {
    pos0: usize,
    n: usize,
    /// [`SparseStep::reuse`].
    reuse: Option<usize>,
}

/// The two attention kinds' buffers and the feed-forward half's.
struct Sublayers {
    linear: LinearScratch,
    sparse: SparseScratch,
    moe: MoeScratch,
}

/// The residual streams and the sandwich around a sublayer.
struct Streams {
    /// `[rows][streams][hidden]` twice: a sublayer reads one and writes the other.
    h: [DeviceBuf; 2],
    /// Which of `h` is current.
    cur: usize,
    /// `[rows][hidden]`, a sublayer's input; the head's row after the last layer.
    x: DeviceBuf,
    /// `[rows][hidden]`, a sublayer's output.
    sub: DeviceBuf,
    /// `[rows][streams]`.
    post: DeviceBuf,
    /// `[rows][streams][streams]`.
    comb: DeviceBuf,
    /// `[rows][streams]` of `1 / streams`: the weights of the mean.
    even: DeviceBuf,
}

/// [`Streams`]' sizes in f32, in its fields' order with one of `h`.
const fn stream_floats(d: &Dims) -> [usize; 6] {
    let (row, s) = (d.rows * d.hidden, d.streams);
    [row * s, row, row, d.rows * s, d.rows * s * s, d.rows * s]
}

impl Streams {
    fn new(d: &Dims) -> Result<Self> {
        let buf = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let [h, x, sub, post, comb, even] = stream_floats(d);
        let weights = vec![1.0 / d.streams as f32; even];
        let mut even = buf(even)?;
        even.copy_in_at(0, as_le_bytes(&weights))?;
        Ok(Self {
            h: [buf(h)?, buf(h)?],
            cur: 0,
            x: buf(x)?,
            sub: buf(sub)?,
            post: buf(post)?,
            comb: buf(comb)?,
            even,
        })
    }

    fn sandwich(&mut self, geom: HcGeom) -> Hc {
        Hc {
            post: self.post.ptr_mut().cast(),
            comb: self.comb.ptr_mut().cast(),
            sub: self.sub.ptr_mut().cast(),
            geom,
        }
    }

    /// The streams mixed down to `x` and normed: a sublayer's input.
    fn collapse(&mut self, geom: HcGeom, n: usize, w: SubNorm) -> Result<()> {
        let x = self.x.ptr_mut().cast();
        let out = HcOut::of(x, self.post.ptr_mut().cast(), self.comb.ptr_mut().cast());
        // SAFETY: `n <= rows` rows of the buffers' own shapes, and the pin's resident weights.
        unsafe {
            hc_pre(geom.mix(self.h[self.cur].ptr().cast(), w.w, (n, out)))?;
            launch_rmsnorm_batch(x, w.norm, n, geom.dim, geom.eps, NULL_STREAM)
        }
    }

    /// The streams of `n` rows from `row` on, averaged into `x`'s first rows.
    fn mean(&mut self, (row, n): (usize, usize), geom: HcGeom) -> Result<()> {
        let (even, x) = (self.even.ptr().cast(), self.x.ptr_mut().cast());
        let h = self.h[self.cur].ptr().cast::<f32>();
        // SAFETY: the rows are the pass's; `x` and `even` hold as many, and `x` is no part of `h`.
        let rc = unsafe {
            let h = h.add(row * geom.hc * geom.dim);
            rivoli_hc_blend_only((h, even, x), (n, geom.hc, geom.dim), NULL_STREAM)
        };
        ensure!(rc == 0, "the streams' mean failed with status {rc}");
        Ok(())
    }
}

/// What the hyper-connection of a layer's attention or feed-forward half reads.
fn sub_norm(layer: &LayerPin, ffn: bool) -> Result<SubNorm> {
    let Residual::Streams(mix) = &layer.residual else {
        bail!("the layer has no residual streams");
    };
    Ok(SubNorm {
        w: mix[usize::from(ffn)],
        norm: layer.norm[usize::from(ffn)],
    })
}

/// Bytes of one `[hidden]` row.
const fn stream_row(d: &Dims) -> usize {
    d.hidden * size_of::<f32>()
}

/// Device bytes an engine allocates beside the weights, the pool and `Dims::state_bytes`.
pub fn scratch_bytes(d: &Dims, held: Held) -> usize {
    let [h, x, sub, post, comb, even] = stream_floats(d);
    let own = (2 * h + x + sub + post + comb + even + (1 + d.drafts) * d.vocab) * size_of::<f32>();
    let sparse = d.sparse.scratch(d.hidden, d.rows).total();
    own + draft::hidden_bytes(d)
        + linear::scratch_bytes(d)
        + sparse
        + MoeExtents::new(d, held).bytes()
}

/// A loaded model and one sequence.
pub struct Glm53Engine {
    pin: Pin,
    d: Dims,
    /// Every held layer's, the draft layer's last.
    attn: Vec<AttnState>,
    parts: Sublayers,
    streams: Streams,
    head: HeadOut,
    /// Tokens the state holds.
    seen: usize,
    /// Of a run under `--mtp`.
    drafter: Option<Drafter>,
    prof: Phases,
}

impl Glm53Engine {
    /// Open the snapshot at `dir` for sequences of at most `max_ctx` tokens; `drafts` of them a
    /// step come from the draft layer, 0 for a run that does not load it.
    pub fn open(
        dir: &str,
        cfg: &Glm53TextConfig,
        pin: PinCfg<'_>,
        (max_ctx, drafts): (usize, usize),
    ) -> Result<Self> {
        let mut d = Dims::new(cfg, max_ctx, PASS_ROWS.min(max_ctx))?;
        if drafts > 0 {
            d = d.drafting(drafts)?;
        }
        let held = Held::of(pin.expert_source);
        let spec = PinSpec {
            cfg,
            dims: &d,
            submit_rows: 1 + d.drafts,
            scratch: scratch_bytes(&d, held),
        };
        let pin = Pin::open(dir, spec, pin)?;
        let attn = (0..d.held_layers())
            .map(|l| {
                Ok(match pin.layer(l)?.attn {
                    AttnPin::Linear(_) => {
                        AttnState::Linear(LinearState::new(&d, d.drafts > 0)?)
                    },
                    AttnPin::Sparse(_) => AttnState::Sparse(SparseState::new(&d)?),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            attn,
            parts: Sublayers {
                linear: LinearScratch::new(&d)?,
                sparse: SparseScratch::new(&d)?,
                moe: MoeScratch::new(&d, held)?,
            },
            streams: Streams::new(&d)?,
            head: HeadOut::with_rows(d.vocab, 1 + d.drafts)?,
            seen: 0,
            drafter: Drafter::new(&d)?,
            prof: Phases::default(),
            pin,
            d,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.d.sparse.index.rule.max_ctx
    }

    fn fetched(&self) -> Fetched {
        self.pin.fetched()
    }

    #[cfg(feature = "teacher-forcing")]
    fn logits(&self) -> Result<Vec<f32>> {
        self.head.read_logits()
    }

    /// Forget the sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.seen = 0;
        if let Some(drafter) = &mut self.drafter {
            drafter.reset();
        }
        self.attn.iter_mut().try_for_each(AttnState::reset)
    }

    fn geom(&self) -> HcGeom {
        let d = &self.d;
        HcGeom::of(
            (d.hidden, d.streams, d.norm_eps),
            (d.sinkhorn_iters, d.sinkhorn_eps),
        )
    }

    /// Run `ids` through every layer, after the tokens already seen.
    fn pass(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(
            (1..=self.d.rows).contains(&ids.len()) && self.seen + ids.len() <= self.max_ctx(),
            "a pass of {} tokens after {}, for passes of {} and a context of {}",
            ids.len(),
            self.seen,
            self.d.rows,
            self.max_ctx()
        );
        self.streams.cur = 0;
        let to = self.streams.h[0].ptr_mut().cast();
        let embed = Embed::new(
            self.pin.embed.packed,
            (self.d.hidden, self.d.streams),
            self.d.vocab,
        );
        // SAFETY: `h[0]` holds `rows >= ids.len()` rows of every stream.
        unsafe { embed.run(ids, to) }?;
        let n = ids.len();
        self.guess(0, n)?;
        for l in 0..self.d.layers {
            self.halves(|e, ffn| match ffn {
                false => {
                    e.read_ahead(l, n)?;
                    e.sublayer(l, n, false)
                }
                true => {
                    e.sublayer(l, n, true)?;
                    e.guess(l + 1, n)
                }
            })?;
        }
        self.seen += n;
        Ok(())
    }

    /// [`Self::pass`] for a decode step, which must follow on what the state holds.
    fn pass_at(&mut self, ids: &[u32], pos: usize) -> Result<()> {
        ensure!(pos == self.seen, "a step at {pos} after {} tokens", self.seen);
        self.pass(ids)
    }

    /// A layer: `half` for its attention, then for its feed-forward, and the layer's join.
    fn halves(&mut self, mut half: impl FnMut(&mut Self, bool) -> Result<()>) -> Result<()> {
        for ffn in [false, true] {
            let t = Instant::now();
            half(self, ffn)?;
            self.prof.lap_sublayer(ffn, t);
        }
        join_layer(&mut self.prof)
    }

    /// One half of layer `l` inside its hyper-connection.
    fn sublayer(&mut self, l: usize, n: usize, ffn: bool) -> Result<()> {
        let geom = self.geom();
        let w = sub_norm(self.pin.layer(l)?, ffn).with_context(|| format!("layer {l}"))?;
        self.streams.collapse(geom, n, w)?;
        let span = Span {
            pos0: self.seen,
            n,
            reuse: None,
        };
        self.run_half(l, ffn, span)?;
        let hc = self.streams.sandwich(geom);
        let s = &mut self.streams;
        s.cur = hc.expand(&mut s.h, s.cur, n)?;
        Ok(())
    }

    /// Layer `l`'s attention or feed-forward over the normed rows in `x`, into `sub`.
    fn run_half(&mut self, l: usize, ffn: bool, span: Span) -> Result<()> {
        let rows = Rows {
            x: self.streams.x.ptr().cast(),
            n: span.n,
            out: self.streams.sub.ptr_mut().cast(),
        };
        match ffn {
            true => self.feed_forward(l, rows),
            false => self.attend(l, span, rows),
        }
    }

    fn attend(&mut self, l: usize, span: Span, rows: Rows) -> Result<()> {
        let (Span { pos0, reuse, .. }, Rows { x, n, out }) = (span, rows);
        let LayerPin { attn, .. } = self.pin.layer(l)?;
        let parts = &mut self.parts;
        // SAFETY: `x` and `out` are the pass's own two buffers, the pin is resident and every
        // launch is on the null stream.
        match (attn, &mut self.attn[l]) {
            (AttnPin::Linear(pin), AttnState::Linear(state)) => unsafe {
                linear::forward(pin, state, &mut parts.linear, LinearRows { x, n, out })
            },
            (AttnPin::Sparse(pin), AttnState::Sparse(state)) => unsafe {
                let step = SparseStep {
                    x,
                    pos0,
                    rows: n,
                    out,
                    reuse,
                };
                sparse::forward(pin, &self.d, (state, &mut parts.sparse), step)
            },
            _ => bail!("layer {l}'s state is not its attention's"),
        }
    }

    fn feed_forward(&mut self, l: usize, rows: Rows) -> Result<()> {
        let (layer, pool) = self.pin.layer_and_pool(l)?;
        let moe = &mut self.parts.moe;
        // SAFETY: as `attend`; the pool is this pin's and nothing else launches on its slots.
        match &layer.ffn {
            FfnPin::Dense(w) => unsafe { moe.dense(*w, rows) },
            FfnPin::Moe(pin) => unsafe { moe.forward((pin, l), pool, rows) },
        }
    }

    /// The model's output for `n` rows of the last pass from `row` on, normed, left in `x`.
    fn hidden_rows(&mut self, row: usize, n: usize) -> Result<()> {
        let geom = self.geom();
        self.streams.mean((row, n), geom)?;
        let (x, norm) = (self.streams.x.ptr_mut().cast(), self.pin.final_norm);
        // SAFETY: `x` holds the rows just written, and the norm is resident.
        unsafe { launch_rmsnorm_batch(x, norm, n, geom.dim, geom.eps, NULL_STREAM) }
    }

    /// The logits of `n` normed rows at `x`, each with the bits of a launch of its own.
    fn head_rows(&mut self, x: *const f32, n: usize) -> Result<()> {
        ensure!(n <= 1 + self.d.drafts, "{n} rows for a head of {}", 1 + self.d.drafts);
        let (d, head, logits) = (&self.d, self.pin.head, self.head.logits.ptr_mut().cast());
        // SAFETY: `x` heads a buffer that holds the rows, 16-byte aligned as every device buffer
        // is, `logits` has room for them, and the weights are resident.
        unsafe { launch_gemv_bf16(x, head.packed, d.vocab, d.hidden, n, logits, NULL_STREAM) }
    }

    /// The greedy pick after the last pass's row `row`; its logits stay readable.
    fn pick(&mut self, row: usize) -> Result<u32> {
        let t = Instant::now();
        self.hidden_rows(row, 1)?;
        self.head_rows(self.streams.x.ptr().cast(), 1)?;
        self.prof.lap(Phase::Head, t);
        self.head.argmax(&mut self.prof, None)
    }
}

greedy_arm!(Glm53Engine {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset()?;
        let progress = PrefillProgress::new("glm53", prompt.len(), self.d.rows, progress);
        let mut first = 0;
        for ids in prompt.chunks(self.d.rows) {
            self.pass(ids)?;
            let (n, end) = (ids.len(), self.seen);
            if end == prompt.len() {
                first = self.pick(n - 1)?;
            }
            if self.drafter.is_some() {
                self.draft_prompt(n, &prompt[end + 1 - n..prompt.len().min(end + 1)])?;
            }
            progress.done(end);
        }
        Ok(first)
    }
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        format!(" ({} hits / {} misses so far)", f0.hits, f0.misses)
    }
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.pass_at(&[cur], pos)?;
        let next = self.pick(0)?;
        self.pin.routed.flush_trace()?;
        Ok(next)
    }
    /// `--mtp` replaces the one-token step: a speculative step emits at least as much.
    fn speculate(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Option<Advanced> {
        self.drafter.is_some().then(|| crate::speculative::step(self, cur, pos, out))
    }
    fn decode_done(&self) {
        if let Some(drafter) = &self.drafter {
            drafter.report();
        }
    }
});
