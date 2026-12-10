//! The V4 forward pass: the hyper-connection sandwich around each sublayer, the layer loop,
//! and the head tail.
//!
//! Ported from `old:src/f4gpu.rs`'s `pre_norm` / `layer` / `begin_step` / `forward` /
//! `head_tail`. The sublayers live in their own modules (`attn.rs`, `moe.rs`); this file owns
//! the ORDER — embed → layers → tail — and the residual discipline the hyper-connections
//! impose on it.
//!
//! # The residual is `[m, hc_mult, dim]`, and the SECOND `residual = h` is the trap
//!
//! `Block.forward` is `residual = h; hc_pre; attn_norm; attention; hc_post;` then
//! `residual = h; hc_pre; ffn_norm; moe; hc_post`. Note the second assignment: **the FFN's
//! residual is the POST-ATTENTION `h`, not the block's input.** Taking the block input for
//! both is a silent-wrong no shape check sees, which is why the loop below re-reads the
//! current buffer after the flip rather than hoisting a pointer.
//!
//! # There is ONE pass over the prompt, and it is not a schedule
//!
//! GLM prefills layer-major because its attention is per row and its experts are re-fetched
//! per token; V4 prefills in a single whole-prompt call because both the ring seeding and the
//! compressor's block pooling are whole-prompt BY CONSTRUCTION — attention is the only
//! operation here with a cross-token dependency, and it takes every row at once. That is why
//! every `[m, ..]` buffer is sized for the prompt rather than for a row budget, and why this
//! file has no schedule to test.
//!
//! # The sandwich and the head tail are SHARED with the V4.1 arm
//!
//! V4.1 holds the same buffers under the same field names and runs the same kernel sequence
//! over them, so [`Hc`], [`HcGeom`], [`HcMix`], [`HcExpand`] and [`sub_norm`] below ARE that
//! sequence and [`hc_arm!`] instantiates the methods that reach into an engine's fields.
//! What stays per-arm is what the arms genuinely do differently: V4's `hc_head` collapse
//! against V4.1's `hc_pre` one, and V4.1's Engram pre-hook. A second spelling of `hc_pre`'s
//! argument order (`scale` then `base`) or of `hc_post`'s no-alias rule is a second chance to
//! get either wrong, which is the whole reason the two arms share one copy.

use super::engine::V4Engine;
use super::select::Extent;
use crate::device::DeviceBuf;
use crate::resident::HyperConn;
use crate::telemetry::{Phase, Phases};
use anyhow::{Result, ensure};
use rivoli_backend::{
    NULL_STREAM, device_sync, launch_embed_bf16_row_bcast, launch_hc_head_collapse, launch_hc_post,
    launch_hc_pre, launch_rmsnorm_batch,
};

/// The five numbers a hyper-connection sandwich runs at: the residual's copy count, the hidden
/// width, and the three scalars the mixing kernels take.
#[derive(Clone, Copy)]
pub(crate) struct HcGeom {
    pub dim: usize,
    pub hc: usize,
    pub eps: f32,
    pub iters: usize,
    pub hc_eps: f32,
}

impl HcGeom {
    /// `(dim, hc, norm_eps)` from the arm's geometry and `(hc_sinkhorn_iters, hc_eps)` from its
    /// config — the same five numbers on both V4 arms, under two spellings of the source.
    pub(crate) fn of((dim, hc, eps): (usize, usize, f32), (iters, hc_eps): (usize, f32)) -> Self {
        Self {
            hc,
            dim,
            iters,
            eps,
            hc_eps,
        }
    }

    /// One `hc_pre`'s arguments: `m` rows of `h` against `w`, into `out`.
    pub(crate) fn mix(self, h: *const f32, w: HyperConn, (m, out): (usize, HcOut)) -> HcMix {
        HcMix {
            h,
            w,
            m,
            hc: self.hc,
            dim: self.dim,
            iters: self.iters,
            eps: self.eps,
            hc_eps: self.hc_eps,
            y: out.y,
            post: out.post,
            comb: out.comb,
            stream: NULL_STREAM,
        }
    }
}

/// `hc_pre`'s three outputs for one mixing: the collapsed row, and the two tables `hc_post`
/// consumes.
#[derive(Clone, Copy)]
pub(crate) struct HcOut {
    pub y: *mut f32,
    pub post: *mut f32,
    pub comb: *mut f32,
}

impl HcOut {
    /// `y` is `m·dim`, `post` is `m·hc`, `comb` is `m·hc·hc`.
    pub(crate) fn of(y: *mut f32, post: *mut f32, comb: *mut f32) -> Self {
        Self { y, post, comb }
    }
}

/// The hyper-connection weight and the pre-norm weight one sublayer half runs with.
#[derive(Clone, Copy)]
pub(crate) struct SubNorm {
    pub w: HyperConn,
    pub norm: *const f32,
}

/// The half a sublayer runs: `hc_attn`/`attn_norm` for attention, `hc_ffn`/`ffn_norm` for the
/// FFN.
///
/// One function because both arms read it off a layer pin whose TYPE is the arm's own but whose
/// four fields are the reference's `Block` tables — and a swapped pair here is a model that
/// decodes fluently from the wrong weights.
pub(crate) fn sub_norm(
    attn: (HyperConn, *const f32),
    ffn: (HyperConn, *const f32),
    half: bool,
) -> SubNorm {
    let (w, norm) = if half { ffn } else { attn };
    SubNorm { w, norm }
}

/// The hyper-connection sandwich's device scratch, bound once per call.
///
/// Pointers, not references: both V4 arms hold these buffers as plain fields (their attention
/// and MoE code reaches them by name), so a bundle of references would borrow the engine for
/// the whole call and lock out the sublayer work that runs between the two mixing kernels.
/// Every device buffer is allocated once, at construction, so the pointers outlive the engine.
#[derive(Clone, Copy)]
pub(crate) struct Hc {
    pub(crate) xw: *mut f32,
    pub(crate) post: *mut f32,
    pub(crate) comb: *mut f32,
    pub(crate) sub: *mut f32,
    pub(crate) geom: HcGeom,
}

impl Hc {
    /// `hc_pre` then the sublayer's RMSNorm — the pre-mix half, over `m` rows of `h`.
    ///
    /// `launch_rmsnorm_batch` rounds to bf16, which is the reference's `RMSNorm(...).to(dtype)`.
    /// NOT the single-row `launch_rmsnorm_single` GLM uses: that one is out-of-place, does not
    /// round, and takes ONE mean over its whole `n`, so handing it `m * dim` would compute a
    /// joint statistic over every token and read the norm weight past its allocation.
    pub(crate) fn pre_norm(&self, h: &DeviceBuf, sn: SubNorm, m: usize) -> Result<()> {
        let g = self.geom;
        let out = HcOut::of(self.xw, self.post, self.comb);
        // SAFETY: `h` is `m * hc * dim`; `xw` is `m * dim`, `post` is `m * hc` and `comb` is
        // `m * hc * hc`, none aliasing `h` — `launch_hc_pre`'s `__restrict__` contract.
        unsafe {
            hc_pre(g.mix(h.ptr().cast(), sn.w, (m, out)))?;
            launch_rmsnorm_batch(out.y, sn.norm, m, g.dim, g.eps, NULL_STREAM)?;
        }
        Ok(())
    }

    /// `hc_post`: expand the sublayer output back to `hc` copies and flip the residual buffer.
    ///
    /// Returns the buffer the next sublayer reads. `y` must not alias `residual` — both are
    /// `__restrict__`, and thread `i` writes `y[i]` while other threads still read every source
    /// copy — which is what the double buffer in `h` exists for.
    pub(crate) fn expand(&self, h: &mut [DeviceBuf; 2], cur: usize, m: usize) -> Result<usize> {
        let dst = 1 - cur;
        let x = self.sub.cast_const();
        let (post, comb) = (self.post.cast_const(), self.comb.cast_const());
        let residual = h[cur].ptr().cast();
        let y = h[dst].ptr_mut().cast();
        // SAFETY: `x` is `m * dim`; `residual` and `y` are `m * hc * dim` and DISTINCT;
        // `post`/`comb` are the tables `hc_pre` just wrote.
        unsafe {
            hc_post(HcExpand {
                x,
                y,
                residual,
                post,
                comb,
                m,
                hc: self.geom.hc,
                dim: self.geom.dim,
                stream: NULL_STREAM,
            })?;
        }
        Ok(dst)
    }
}

/// The sandwich and head-tail steps, the argmax, and the [`crate::greedy::GreedyArm`], as
/// methods on each V4 engine.
///
/// The two arms hold these buffers under the same field names (`xw`, `post`, `comb`, `sub`,
/// `head_pre`, `head_x`, `head`, `prof`, `pin`, `cfg`,
/// `misses0`) and run the SAME kernel sequence over them, so the sequence is written once and
/// instantiated twice. The per-arm inputs are the three geometry expressions (the two configs
/// spell the same numbers under different names) and the vocabulary field.
///
/// **The prefill is ONE call over the whole prompt**, and not a choice: the attention block's
/// prefill arm seeds the ring from the prompt's last `window` positions and the compressor's
/// prefill arm pools every complete block in one go. Both are whole-prompt by construction.
///
/// **Prefill and decode index different SPACES**, and nothing in the types says so:
/// `start_pos == 0` means the selection's window columns are absolute positions over the
/// prompt's own KV, and `start_pos > 0` means they are ring slots. The greedy loop never steps
/// at `pos == 0` after the prefill consumed position 0, so the decode arm is unreachable with a
/// prefill's index space and vice versa.
///
/// **Speculative decode is not available on this path and cannot be.**
/// `crates/kernels/src/moe_f4.rs` instantiates the FP4 expert range at `R = 1` only, so there
/// is no `--mtp` argument here to switch off; `rivoli_core::legality` refuses it at startup as
/// a missing KERNEL rather than a missing head, because that is which would have to arrive
/// first.
macro_rules! hc_arm {
    ($t:ty, $s:ident, $vocab:ident, $dim:expr, $hc:expr, $eps:expr) => {
        impl $t {
            /// The five numbers the mixing kernels run at.
            fn hc_geom(&self) -> $crate::v4::forward::HcGeom {
                let $s = self;
                $crate::v4::forward::HcGeom::of(
                    ($dim, $hc, $eps),
                    ($s.cfg.hc_sinkhorn_iters, $s.cfg.hc_eps as f32),
                )
            }
            /// The sandwich's device scratch, bound at this arm's geometry.
            fn hc(&mut self) -> $crate::v4::forward::Hc {
                $crate::v4::forward::Hc {
                    xw: self.xw.ptr_mut().cast(),
                    post: self.post.ptr_mut().cast(),
                    comb: self.comb.ptr_mut().cast(),
                    sub: self.sub.ptr_mut().cast(),
                    geom: self.hc_geom(),
                }
            }

            /// One forward pass over `ids` starting at `start_pos`, leaving the LAST row's
            /// logits in the logit buffer.
            pub(super) fn forward(
                &mut self,
                ids: &[u32],
                start_pos: usize,
            ) -> ::anyhow::Result<()> {
                let m = self.begin_step(ids, start_pos)?;
                // `h[0]` is where the embedding lands, so every pass starts from the same
                // buffer regardless of how many times the previous one flipped. `layer` flips
                // TWICE, so the count is always even and this returns to 0 on its own —
                // belt, not the mechanism.
                self.cur = 0;
                self.embed_step(ids)?;
                let at = $crate::v4::select::Extent {
                    seqlen: m,
                    start_pos,
                };
                for l in self.range.clone() {
                    self.pre_layer(l, at)?;
                    self.layer(l, at)?;
                }
                self.head_tail(m)
            }

            /// Embed the step's ids into the residual stream's first buffer.
            fn embed_step(&mut self, ids: &[u32]) -> ::anyhow::Result<()> {
                let g = self.hc_geom();
                let embed = $crate::v4::forward::Embed::new(
                    self.pin.embed.packed,
                    (g.dim, g.hc),
                    self.cfg.$vocab,
                );
                // SAFETY: `h[0]` is an `m * hc * dim` allocation with `m <= max_m`, and `run`
                // bounds every id against the vocabulary.
                unsafe { embed.run(ids, self.h[0].ptr_mut().cast()) }
            }

            /// Everything after the head's collapse: the model norm over the one row, then the
            /// projection. `t` opened the head's span before the collapse.
            fn head_finish(&mut self, t: std::time::Instant) -> ::anyhow::Result<()> {
                let g = self.hc_geom();
                let x = self.head_x.ptr_mut().cast::<f32>();
                let vocab = self.cfg.$vocab;
                // SAFETY: `head_x` is `dim` writable f32 and `final_norm` is `[dim]`, resident.
                unsafe {
                    ::rivoli_backend::launch_rmsnorm_batch(
                        x,
                        self.pin.final_norm,
                        1,
                        g.dim,
                        g.eps,
                        ::rivoli_backend::NULL_STREAM,
                    )?;
                }
                if let Some(head) = self.pin.secondary_head.as_mut() {
                    // The norm STAYED on the primary, deliberately: `launch_rmsnorm_batch`
                    // rounds to bf16, and handing the secondary the pre-rounding f32 would move
                    // every logit. The staging copy's blocking D2H drains the primary's null
                    // stream, so the normed row is settled.
                    //
                    // SAFETY: `head_x` is `dim` live f32 written by the launch above; the head
                    // reads it as `hidden` f32 and writes only its own secondary buffers.
                    unsafe { head.project_pre_normed_from_primary(x)? };
                } else {
                    // `launch_gemv_bf16` rather than the `m = 1` `launch_gemm_bf16` the
                    // reference calls: the GEMM launches one wave per OUTPUT element, which
                    // measured 175 GB/s on the 8060S and 251 GB/s on the RX 5700, where this
                    // GEMV's wave per ROW measured 235 and 400+ GB/s. The secondary head runs
                    // the same kernel (`HeadSpec::use_gemv_bf16`), so Option 2 stays
                    // bit-identical.
                    let out = self.head.logits.ptr_mut().cast();
                    // SAFETY: `head_x` and `logits` are distinct `dim`/`vocab` buffers and the
                    // weight is resident; no parameter aliases another.
                    unsafe {
                        ::rivoli_backend::launch_gemv_bf16(
                            x,
                            self.pin.head.packed,
                            vocab,
                            g.dim,
                            1,
                            out,
                            ::rivoli_backend::NULL_STREAM,
                        )?;
                    }
                }
                self.prof.lap($crate::telemetry::Phase::Head, t);
                Ok(())
            }

            /// Greedy argmax over this arm's logits — [`$crate::greedy::HeadOut::argmax`],
            /// whose `device_sync` is the join that drains the head chain; an offloaded head's
            /// own blocking D2H is its join.
            pub(crate) fn argmax(&mut self) -> anyhow::Result<u32> {
                let offloaded = self.pin.secondary_head.as_mut();
                self.head.argmax(&mut self.prof, offloaded)
            }

            /// Expert fetch totals, Option 2's tier hits included —
            /// [`crate::v4::f4_pin::F4Pin::fetched`].
            pub(crate) fn fetched(&self) -> $crate::seam::Fetched {
                self.pin.fetched()
            }

            /// The row the last pick reduced, on the host — the offloaded head's own buffer, or
            /// the primary's `vocab`-f32 tail.
            #[cfg(feature = "teacher-forcing")]
            fn logits(&self) -> anyhow::Result<Vec<f32>> {
                match self.pin.secondary_head.as_ref() {
                    Some(head) => head.logits(),
                    None => self.head.read_logits(),
                }
            }
        }

        $crate::greedy::greedy_arm!($t {
            fn prefill(&mut self, prompt: &[u32], _progress: bool) -> anyhow::Result<u32> {
                self.reset()?;
                self.forward(prompt, 0)?;
                self.argmax()
            }
            fn prefill_note(&self, f0: $crate::seam::Fetched, tokens: usize) -> String {
                let misses = f0.misses - self.misses0;
                format!(
                    " (one whole-prompt pass) | {misses} expert reads, {:.2}/token",
                    misses as f64 / tokens as f64
                )
            }
            fn step(&mut self, cur: u32, pos: usize) -> anyhow::Result<u32> {
                self.forward(&[cur], pos)?;
                self.pin.routed.flush_trace()?;
                self.argmax()
            }
        });
    };
}
pub(crate) use hc_arm;

impl V4Engine<'_> {
    /// Bind this step's token ids and bound its position; returns the row count.
    ///
    /// **`ids` and not just `m`**, because a hash layer's gate indexes `tid2eid` by TOKEN ID: a
    /// caller that passed row counts alone would route every hash layer by the previous step's
    /// tokens, and the difference looks like ordinary routing variation.
    fn begin_step(&mut self, ids: &[u32], start_pos: usize) -> Result<usize> {
        let m = super::engine::bind_step(ids, start_pos, (self.max_m, self.max_ctx))?;
        self.step_ids.clear();
        self.step_ids.extend_from_slice(ids);
        Ok(m)
    }

    /// One `Block.forward` over `m` rows at `start_pos`.
    fn layer(&mut self, layer: usize, at: Extent) -> Result<()> {
        let m = at.query_rows();
        for ffn in [false, true] {
            // Phase stamp per sublayer half — COARSE on this arm, deliberately: the
            // gate D2H (this arm's one host join besides the layer sync) sits inside
            // the ffn half and its span lands there, so `attend` is launch time only.
            // `telemetry::ProfileSummary` carries the table; sharpening it the way GLM
            // does is deferred until a V4 phase number is actually needed — V4 decodes
            // at the old tree's speed (9.17 vs 9.10–9.17), so nothing is being
            // attributed here yet.
            let t = std::time::Instant::now();
            let lp = self.pin.layer(layer)?;
            let sn = sub_norm((lp.hc_attn, lp.attn_norm), (lp.hc_ffn, lp.ffn_norm), ffn);
            self.hc().pre_norm(&self.h[self.cur], sn, m)?;
            if ffn {
                self.moe_sublayer(layer, m)?;
            } else {
                self.attention_block(layer, at)?;
            }
            self.cur = self.hc().expand(&mut self.h, self.cur, m)?;
            self.prof.lap_sublayer(ffn, t);
            self.prof.shift_to_fetch_wait(&mut self.moe.fetch_wait);
        }
        join_layer(&mut self.prof)
    }

    /// V4 has no per-layer pre-hook. The shared loop calls this for both arms so the ORDER —
    /// hook, then the block — has one spelling; V4.1's Engram blocks are what fills it.
    fn pre_layer(&mut self, _layer: usize, _at: Extent) -> Result<()> {
        Ok(())
    }

    /// `hc_head`, the final `RMSNorm`, and the head projection — the last three operations of
    /// `Transformer.forward`, over the LAST of `m` rows.
    ///
    /// The head slices `x[:, -1]` AFTER the norm, but RMSNorm is per row, so norming one row
    /// and norming all `m` then keeping the last are the same arithmetic. A norm whose
    /// statistic was taken over ALL tokens is a real defect and it is a defect precisely
    /// because the statistic is per row.
    fn head_tail(&mut self, m: usize) -> Result<()> {
        // Launch time only; the head's execution drains inside `argmax`'s
        // `device_sync`, which `decode.rs` stamps into the same Head bucket.
        let t = std::time::Instant::now();
        let g = self.hc_geom();
        let last = m - 1;
        let h_last = self.h[self.cur].ptr();
        // SAFETY: `h[cur]` row `last` is `hc * dim` f32 within an `m * hc * dim` allocation;
        // `head_pre` is `hc` writable and `head_x` is `dim`. None aliases another, which every
        // parameter of this launcher requires.
        unsafe {
            launch_hc_head_collapse(
                h_last.cast::<f32>().add(last * g.hc * g.dim),
                self.pin.hc_head.func,
                // `base` THEN `scale` — the OPPOSITE order from `launch_hc_pre` below. Both are
                // `*const f32`, and the head's scale is `[1]` where a block's is `[3]`, so a
                // swap reads one of three floats as the scalar and three floats of `base` as
                // the `[3]`: finite, plausible, wrong.
                self.pin.hc_head.base,
                self.pin.hc_head.scale,
                self.head_pre.ptr_mut().cast(),
                self.head_x.ptr_mut().cast(),
                1,
                g.hc,
                g.dim,
                g.eps,
                g.hc_eps,
                NULL_STREAM,
            )?;
        }
        self.head_finish(t)
    }
}

hc_arm!(
    V4Engine<'_>,
    this,
    vocab,
    this.cfg.hidden,
    this.cfg.hc_mult,
    this.dims.norm_eps
);

/// The pre-mix half of one hyper-connection sandwich, bundled.
///
/// A struct rather than thirteen parameters for two reasons that agree: this workspace's
/// arity gate refuses the flat form, and `scale`/`base` are both `*const f32` in an order
/// that is OPPOSITE between `launch_hc_pre` and `launch_hc_head_collapse` — naming them once
/// here is the only place a transposition can be seen.
pub(crate) struct HcMix {
    pub h: *const f32,
    pub w: HyperConn,
    pub m: usize,
    pub hc: usize,
    pub dim: usize,
    pub iters: usize,
    pub eps: f32,
    pub hc_eps: f32,
    pub y: *mut f32,
    pub post: *mut f32,
    pub comb: *mut f32,
    pub stream: *mut std::ffi::c_void,
}

/// The post-mix half — `hc_post`'s expansion of one sublayer output back to `hc` copies.
///
/// `y` must not alias `residual`; that is the kernel's contract and the reason the engine
/// double-buffers the residual stream. `y` is declared beside `x` because those two are the
/// pair a reader checks the aliasing rule against, and the shapes follow.
pub(crate) struct HcExpand {
    pub x: *const f32,
    pub y: *mut f32,
    pub residual: *const f32,
    pub post: *const f32,
    pub comb: *const f32,
    pub m: usize,
    pub hc: usize,
    pub dim: usize,
    pub stream: *mut std::ffi::c_void,
}

/// # Safety
/// [`HcMix`]'s fields must satisfy `launch_hc_pre`'s contract: `h` is `m·hc·dim`, `y` is
/// `m·dim`, `post` is `m·hc`, `comb` is `m·hc·hc`, none aliases another, and all outlive
/// `stream`'s completion.
pub(crate) unsafe fn hc_pre(a: HcMix) -> Result<()> {
    // SAFETY: forwarded verbatim from this function's own contract.
    unsafe {
        launch_hc_pre(
            a.h, a.w.func,
            // `scale` THEN `base`, which is this kernel's order and the opposite of the
            // head collapse's.
            a.w.scale, a.w.base, a.m, a.hc, a.dim, a.iters, a.eps, a.hc_eps, a.y, a.post, a.comb,
            a.stream,
        )
    }
}

/// # Safety
/// [`HcExpand`]'s fields must satisfy `launch_hc_post`'s contract: `x` is `m·dim`,
/// `residual` and `y` are `m·hc·dim` and distinct, `post` is `m·hc`, `comb` is `m·hc·hc`.
pub(crate) unsafe fn hc_post(a: HcExpand) -> Result<()> {
    // SAFETY: forwarded verbatim from this function's own contract.
    unsafe {
        launch_hc_post(
            a.x, a.residual, a.post, a.comb, a.m, a.hc, a.dim, a.y, a.stream,
        )
    }
}

/// One step's token embedding: the step's ids row-broadcast into `hc` copies of the residual
/// stream. Bundled because the launcher takes six positional values and the destination is the
/// one that moves.
#[derive(Clone, Copy)]
pub(crate) struct Embed {
    packed: *const u16,
    dim: usize,
    hc: usize,
    vocab: usize,
}

impl Embed {
    /// `packed` is the artifact's `[vocab, dim]` bf16 embedding placement.
    pub(crate) fn new(packed: *const u16, (dim, hc): (usize, usize), vocab: usize) -> Self {
        Self {
            packed,
            dim,
            hc,
            vocab,
        }
    }

    /// Embed every id of the step into `dst`.
    ///
    /// # Safety
    /// `dst` holds `ids.len() * hc * dim` writable f32 and `packed` is the `[vocab, dim]` bf16
    /// embedding placement.
    pub(crate) unsafe fn run(&self, ids: &[u32], dst: *mut f32) -> Result<()> {
        for (t, &tok) in ids.iter().enumerate() {
            ensure!(
                (tok as usize) < self.vocab,
                "token id {tok} is outside the {} the artifact holds",
                self.vocab
            );
            let row = dst.wrapping_add(t * self.hc * self.dim);
            // SAFETY: `row` is inside `dst`'s allocation by the contract above, and `tok` was
            // just bounded against the placement's vocabulary.
            unsafe { self.one(tok, row)? };
        }
        Ok(())
    }

    /// One id's row, broadcast into `hc` copies at `dst`.
    ///
    /// # Safety
    /// `dst` holds `hc * dim` writable f32 and `tok` is below `vocab`.
    unsafe fn one(&self, tok: u32, dst: *mut f32) -> Result<()> {
        // SAFETY: forwarded from this method's contract.
        unsafe {
            launch_embed_bf16_row_bcast(
                self.packed,
                tok as usize,
                self.dim,
                self.hc,
                dst,
                NULL_STREAM,
            )
        }
    }
}

/// The one join per layer: layer `L+1`'s first atomic into the accumulator cannot race
/// `L`'s drain. GLM pays the same one for the same reason.
pub(crate) fn join_layer(prof: &mut Phases) -> Result<()> {
    let t = std::time::Instant::now();
    device_sync()?;
    prof.lap(Phase::Ffn, t);
    Ok(())
}
