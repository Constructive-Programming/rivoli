//! The forward pass: the embedding into the residual streams, the layers, the streams' mean and
//! the head.
//!
//! A pass is 1 to `Dims::rows` consecutive tokens. A decode step is a pass of one, a prompt is cut
//! into passes of `Dims::rows`, and nothing else tells the two apart.

use super::geometry::Dims;
use super::linear::{self, LinearRows, LinearScratch, LinearState};
use super::moe::MoeExtents;
use super::moe::run::{MoeScratch, Rows};
use super::pin::{Pin, PinSpec};
use super::sparse::{self, SparseScratch, SparseState, SparseStep};
use super::weights::{AttnPin, FfnPin, LayerPin};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::greedy::{HeadOut, greedy_arm};
use crate::resident::PinCfg;
use crate::seam::Fetched;
use crate::telemetry::{Phase, Phases};
use crate::v4::forward::{Embed, Hc, HcGeom, HcOut, SubNorm, hc_pre, join_layer};
use anyhow::{Result, ensure};
use rivoli_artifact::glm53_config::Glm53TextConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemv_bf16, launch_rmsnorm_batch, rivoli_hc_blend_only,
};
use std::time::Instant;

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
    /// `[streams]` of `1 / streams`: the weights of the mean.
    even: DeviceBuf,
}

/// [`Streams`]' sizes in f32, in its fields' order with one of `h`.
const fn stream_floats(d: &Dims) -> [usize; 6] {
    let (row, s) = (d.rows * d.hidden, d.streams);
    [row * s, row, row, d.rows * s, d.rows * s * s, s]
}

impl Streams {
    fn new(d: &Dims) -> Result<Self> {
        let buf = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let [h, x, sub, post, comb, even] = stream_floats(d);
        let mut even = buf(even)?;
        even.copy_in_at(0, as_le_bytes(&vec![1.0 / d.streams as f32; d.streams]))?;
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

    /// Row `row`'s streams averaged into `x`'s first row.
    fn mean(&mut self, row: usize, geom: HcGeom) -> Result<()> {
        let (even, x) = (self.even.ptr().cast(), self.x.ptr_mut().cast());
        let h = self.h[self.cur].ptr().cast::<f32>();
        // SAFETY: `row` is one of the pass's; `x` holds a row and is no part of `h`.
        let rc = unsafe {
            let h = h.add(row * geom.hc * geom.dim);
            rivoli_hc_blend_only((h, even, x), (1, geom.hc, geom.dim), NULL_STREAM)
        };
        ensure!(rc == 0, "the streams' mean failed with status {rc}");
        Ok(())
    }
}

/// Device bytes an engine allocates beside the weights, the pool and `Dims::state_bytes`.
pub fn scratch_bytes(d: &Dims) -> usize {
    let [h, x, sub, post, comb, even] = stream_floats(d);
    let own = (2 * h + x + sub + post + comb + even + d.vocab) * size_of::<f32>();
    let sparse = d.sparse.scratch(d.hidden, d.rows).total();
    own + linear::scratch_bytes(d) + sparse + MoeExtents::new(d).bytes()
}

/// A loaded model and one sequence.
pub struct Glm53Engine {
    pin: Pin,
    d: Dims,
    attn: Vec<AttnState>,
    parts: Sublayers,
    streams: Streams,
    head: HeadOut,
    /// Tokens the state holds.
    seen: usize,
    prof: Phases,
}

impl Glm53Engine {
    /// Open the snapshot at `dir` for sequences of at most `max_ctx` tokens.
    pub fn open(
        dir: &str,
        cfg: &Glm53TextConfig,
        pin: PinCfg<'_>,
        max_ctx: usize,
    ) -> Result<Self> {
        let d = Dims::new(cfg, max_ctx, PASS_ROWS.min(max_ctx))?;
        let spec = PinSpec {
            cfg,
            dims: &d,
            scratch: scratch_bytes(&d),
        };
        let pin = Pin::open(dir, spec, pin)?;
        let attn = (0..d.layers)
            .map(|l| {
                Ok(match pin.layer(l)?.attn {
                    AttnPin::Linear(_) => AttnState::Linear(LinearState::new(&d, false)?),
                    AttnPin::Sparse(_) => AttnState::Sparse(SparseState::new(&d)?),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            attn,
            parts: Sublayers {
                linear: LinearScratch::new(&d)?,
                sparse: SparseScratch::new(&d)?,
                moe: MoeScratch::new(&d)?,
            },
            streams: Streams::new(&d)?,
            head: HeadOut::new(d.vocab)?,
            seen: 0,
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
        for l in 0..self.d.layers {
            self.sublayer(l, ids.len(), false)?;
            self.sublayer(l, ids.len(), true)?;
            join_layer(&mut self.prof)?;
        }
        self.seen += ids.len();
        Ok(())
    }

    /// One half of layer `l` inside its hyper-connection.
    fn sublayer(&mut self, l: usize, n: usize, ffn: bool) -> Result<()> {
        let t = Instant::now();
        let (geom, half) = (self.geom(), usize::from(ffn));
        let layer = self.pin.layer(l)?;
        let w = SubNorm {
            w: layer.mix[half],
            norm: layer.norm[half],
        };
        self.streams.collapse(geom, n, w)?;
        let rows = Rows {
            x: self.streams.x.ptr().cast(),
            n,
            out: self.streams.sub.ptr_mut().cast(),
        };
        match ffn {
            true => self.feed_forward(l, rows)?,
            false => self.attend(l, rows)?,
        }
        let hc = self.streams.sandwich(geom);
        let s = &mut self.streams;
        s.cur = hc.expand(&mut s.h, s.cur, n)?;
        self.prof.lap_sublayer(ffn, t);
        Ok(())
    }

    fn attend(&mut self, l: usize, Rows { x, n, out }: Rows) -> Result<()> {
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
                    pos0: self.seen,
                    rows: n,
                    out,
                };
                sparse::forward(pin, &self.d, (state, &mut parts.sparse), step)
            },
            _ => anyhow::bail!("layer {l}'s state is not its attention's"),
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

    /// The greedy pick after the last pass's row `row`; its logits stay readable.
    fn pick(&mut self, row: usize) -> Result<u32> {
        let (t, geom) = (Instant::now(), self.geom());
        self.streams.mean(row, geom)?;
        let x = self.streams.x.ptr_mut().cast::<f32>();
        let (head, logits) = (self.pin.head, self.head.logits.ptr_mut().cast());
        // SAFETY: `x` holds the row, `logits` the vocabulary, and the weights are resident.
        unsafe {
            launch_rmsnorm_batch(x, self.pin.final_norm, 1, geom.dim, geom.eps, NULL_STREAM)?;
            launch_gemv_bf16(x, head.packed, self.d.vocab, geom.dim, 1, logits, NULL_STREAM)?;
        }
        self.prof.lap(Phase::Head, t);
        self.head.argmax(&mut self.prof, None)
    }

    /// `ids` in passes of `Dims::rows`, and the pick after the last of them.
    fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "no tokens to run");
        let mut last = 0;
        for ids in ids.chunks(self.d.rows) {
            self.pass(ids)?;
            last = ids.len() - 1;
        }
        self.pick(last)
    }
}

greedy_arm!(Glm53Engine {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset()?;
        if progress {
            let passes = prompt.len().div_ceil(self.d.rows);
            tracing::info!("prefill: {} tokens in {passes} passes", prompt.len());
        }
        self.feed(prompt)
    }
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        format!(" ({} hits / {} misses so far)", f0.hits, f0.misses)
    }
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        ensure!(pos == self.seen, "a step at {pos} after {} tokens", self.seen);
        let next = self.feed(&[cur])?;
        self.pin.routed.flush_trace()?;
        Ok(next)
    }
});
