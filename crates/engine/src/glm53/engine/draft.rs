//! `--mtp`: the checkpoint's extra layer drafts the next tokens, one multi-row pass of the model
//! verifies them, and only the model's own picks are kept.
//!
//! The layer reads the model's normed hidden row at position `p` beside the embedding of the token
//! at `p + 1`, and its own normed output goes through the model's head to pick the token at `p + 2`.
//! That output is the hidden row of a further draft. It is one more indexed sparse attention and
//! routed mixture, around one residual instead of the hyper-connected streams, with a cache of its
//! own that holds every position of the text.
//!
//! **Lossless.** Row `r` of a verifying pass has the bits of a one-token pass: the same launches
//! run both, and each keeps its rows apart.

use super::{AttnState, Glm53Engine, Span, stream_row};
use crate::device::DeviceBuf;
use crate::glm53::geometry::Dims;
use crate::glm53::linear;
use crate::glm53::weights::{AttnPin, DraftPin, LayerPin, Residual};
use crate::speculative::{Drafts, Speculator, Unread, chain};
use crate::v4::forward::Embed;
use anyhow::{Context as _, Result, bail};
use rivoli_backend::hip::{launch_bf16_scale_inplace_f32, memcpy_dtod_async};
use rivoli_backend::{NULL_STREAM, launch_gemm_bf16, launch_rmsnorm_batch, launch_vadd};

/// Drafts a step makes. Anything up to [`MAX_DRAFTS`](crate::glm53::geometry::MAX_DRAFTS) runs.
pub const DRAFTS: usize = 1;

/// What a drafting run holds beside the layer's weights and cache.
pub(super) struct Drafter {
    spec: Speculator,
    /// `[1 + drafts][hidden]`: the model's hidden rows whose next token the layer has not read.
    hidden: DeviceBuf,
}

/// Device bytes of a run's [`Drafter`].
pub(super) const fn hidden_bytes(d: &Dims) -> usize {
    match d.drafts {
        0 => 0,
        n => (1 + n) * stream_row(d),
    }
}

impl Drafter {
    /// `None` in a run that does not draft.
    pub(super) fn new(d: &Dims) -> Result<Option<Self>> {
        let one = || {
            Ok(Self {
                spec: Speculator::default(),
                hidden: DeviceBuf::new(hidden_bytes(d))?,
            })
        };
        (d.drafts > 0).then(one).transpose()
    }

    pub(super) fn reset(&mut self) {
        self.spec.reset();
    }

    pub(super) fn report(&self) {
        self.spec.report();
    }
}

/// The tokens one run of the draft layer reads: `next[r]` follows the hidden row at `at + r`.
#[derive(Clone, Copy)]
struct Reads<'a> {
    next: &'a [u32],
    at: usize,
    /// As [`SparseStep::reuse`](crate::glm53::sparse::SparseStep::reuse).
    reuse: Option<usize>,
}

impl Glm53Engine {
    fn draft_pin(&self) -> Result<(&LayerPin, &DraftPin)> {
        let layer = self.pin.layer(self.d.layers)?;
        match &layer.residual {
            Residual::Plain(pin) => Ok((layer, pin)),
            Residual::Streams(_) => bail!("the layer after the decoder's is not a draft layer"),
        }
    }

    fn hidden(&mut self) -> Result<*mut f32> {
        let drafter = self.drafter.as_mut().context("no draft state")?;
        Ok(drafter.hidden.ptr_mut().cast())
    }

    /// Rows of `hidden` floats, copied behind the launches so far.
    ///
    /// # Safety
    /// `from` and `to` hold `rows` rows of live device memory, apart.
    unsafe fn copy_rows(&self, from: *const f32, to: *mut f32, rows: usize) -> Result<()> {
        let bytes = rows * stream_row(&self.d);
        // SAFETY: the caller's contract.
        unsafe { memcpy_dtod_async(to.cast(), from.cast(), bytes, NULL_STREAM) }
    }

    /// The layer's input, left in `h[0]`: the normed embeddings of `next` and the hidden rows at
    /// `hidden`, which this norms in place, through the fused projection.
    fn fuse(&mut self, hidden: *mut f32, next: &[u32]) -> Result<()> {
        let (n, dim, eps) = (next.len(), self.d.hidden, self.d.norm_eps);
        let table = Embed::new(self.pin.embed.packed, (dim, 1), self.d.vocab);
        let (_, w) = self.draft_pin()?;
        let ([embed_norm, hidden_norm], [embed_in, hidden_in]) = (w.fuse_norm, w.fuse);
        let [r, embed] = self.streams.h.each_mut().map(|b| b.ptr_mut().cast::<f32>());
        let sub = self.streams.sub.ptr_mut().cast::<f32>();
        // SAFETY: `h` and `sub` hold a pass's rows, `hidden` `n` of them, and all are apart.
        unsafe {
            table.run(next, embed)?;
            for (x, norm, w, out) in [
                (embed, embed_norm, embed_in, r),
                (hidden, hidden_norm, hidden_in, sub),
            ] {
                launch_rmsnorm_batch(x, norm, n, dim, eps, NULL_STREAM)?;
                launch_gemm_bf16(x, w.packed, out, n, w.o_dim, w.i_dim, NULL_STREAM)?;
            }
            launch_vadd(r, sub, n * dim)?;
            launch_bf16_scale_inplace_f32(r, n * dim, 1.0, NULL_STREAM)
        }
    }

    /// The draft layer over the `reads.next.len()` hidden rows at `hidden`, which it destroys.
    /// Its residual is left in `h[0]`.
    fn draft_layer(&mut self, hidden: *mut f32, reads: Reads<'_>) -> Result<()> {
        self.fuse(hidden, reads.next)?;
        self.halves(|e, ffn| e.draft_sublayer(reads, ffn))
    }

    /// One half of the layer: the norm, the sublayer, and its output added to the residual.
    fn draft_sublayer(&mut self, reads: Reads<'_>, ffn: bool) -> Result<()> {
        let (n, dim, eps) = (reads.next.len(), self.d.hidden, self.d.norm_eps);
        let norm = self.draft_pin()?.0.norm[usize::from(ffn)];
        let r = self.streams.h[0].ptr_mut().cast::<f32>();
        let x = self.streams.x.ptr_mut().cast::<f32>();
        let out = self.streams.sub.ptr_mut().cast::<f32>();
        // SAFETY: three buffers of a pass's rows, apart.
        unsafe {
            self.copy_rows(r, x, n)?;
            launch_rmsnorm_batch(x, norm, n, dim, eps, NULL_STREAM)?;
        }
        let span = Span {
            pos0: reads.at,
            n,
            reuse: reads.reuse,
        };
        self.run_half(self.d.layers, ffn, span)?;
        // SAFETY: as above.
        unsafe { launch_vadd(r, out, n * dim) }
    }

    /// Run the layer over the hidden rows held and pick the token after the last of `reads.next`.
    /// The layer's normed output for it becomes hidden row 0.
    fn draft_one(&mut self, reads: Reads<'_>) -> Result<u32> {
        let hidden = self.hidden()?;
        self.draft_layer(hidden, reads)?;
        let norm = self.draft_pin()?.1.head_norm;
        let last = (reads.next.len() - 1) * self.d.hidden;
        let r = self.streams.h[0].ptr().cast::<f32>().wrapping_add(last);
        // SAFETY: the last row the layer wrote, into a buffer that holds one.
        unsafe {
            self.copy_rows(r, hidden, 1)?;
            launch_rmsnorm_batch(hidden, norm, 1, self.d.hidden, self.d.norm_eps, NULL_STREAM)?;
        }
        self.head_rows(hidden, 1)?;
        Ok(self.head.picks(&mut self.prof, (1, self.d.vocab))?[0])
    }

    /// Feed the layer the `rows` prompt tokens the model has just run, behind the head's pick. `next`
    /// are the tokens after them: one short for the prompt's last row, whose hidden row waits for
    /// the first draft.
    pub(super) fn draft_prompt(&mut self, rows: usize, next: &[u32]) -> Result<()> {
        self.hidden_rows(0, rows)?;
        let (x, held) = (self.streams.x.ptr_mut().cast::<f32>(), self.hidden()?);
        if next.len() < rows {
            let last = x.wrapping_add((rows - 1) * self.d.hidden);
            // SAFETY: the last of the rows just written, into a buffer that holds one.
            unsafe { self.copy_rows(last, held, 1)? };
        }
        if next.is_empty() {
            return Ok(());
        }
        let reads = Reads {
            next,
            at: self.seen - rows,
            reuse: None,
        };
        self.draft_layer(x, reads)
    }
}

impl Drafts for Glm53Engine {
    const DRAFTS: usize = DRAFTS;

    fn speculator(&mut self) -> Result<&mut Speculator> {
        let drafter = self.drafter.as_mut().context("no draft state")?;
        Ok(&mut drafter.spec)
    }

    fn forget_drafts(&mut self, at: usize) -> Result<()> {
        match &mut self.attn[self.d.layers] {
            AttnState::Sparse(state) => state.truncate(at),
            AttnState::Linear(_) => bail!("the draft layer has no attention cache"),
        }
    }

    fn draft(&mut self, unread: Unread, depth: usize) -> Result<Vec<u32>> {
        // The first draft scores the index; the rest attend what it selected.
        let mut reuse = None;
        chain(depth, unread, |next, at| {
            let tok = self.draft_one(Reads { next, at, reuse })?;
            reuse = Some(next.len() - 1);
            Ok(tok)
        })
    }

    fn verify(&mut self, toks: &[u32], pos: usize) -> Result<Vec<u32>> {
        self.pass_at(toks, pos)?;
        let n = toks.len();
        self.hidden_rows(0, n)?;
        let (x, held) = (self.streams.x.ptr().cast::<f32>(), self.hidden()?);
        // SAFETY: `n <= 1 + drafts` rows of both.
        unsafe { self.copy_rows(x, held, n)? };
        self.head_rows(x, n)?;
        let picks = self.head.picks(&mut self.prof, (n, self.d.vocab))?;
        self.pin.routed.flush_trace()?;
        Ok(picks)
    }

    fn keep(&mut self, kept: usize, pos: usize, rows: usize) -> Result<()> {
        if kept == rows {
            return Ok(());
        }
        for (l, state) in self.attn[..self.d.layers].iter_mut().enumerate() {
            match (&self.pin.layer(l)?.attn, state) {
                (AttnPin::Linear(pin), AttnState::Linear(state)) => {
                    // SAFETY: the pin of the pass just run, resident.
                    unsafe { linear::rollback(pin, state, &mut self.parts.linear, kept)? }
                }
                (_, AttnState::Sparse(state)) => state.truncate(pos + kept)?,
                _ => bail!("layer {l}'s state is not its attention's"),
            }
        }
        self.seen = pos + kept;
        Ok(())
    }
}
