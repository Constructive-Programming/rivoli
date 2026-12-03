//! Inkling 2's forward pass: the looped decoder — sliding/full attention with a sink and a
//! relative-position bias, short convolutions on every k/v path and after both sub-blocks, the
//! block-residual query banks, the per-pass message gates, and the softcapped SwiGLU MoE.
//!
//! Everything consumes [`super::pin::InklingLayerPin`]'s resolved addresses and the launcher
//! family; residency is the pin's decision, not this file's, and the chain runs on the NULL stream
//! uniformly. The one host readback inside a layer is the router's (`route_into` is host math); the
//! token's one join is the sampler's.
//!
//! Traps this file is the last line of: **T7** layer 0 is a block boundary and a boundary's
//! residual is the attention output ALONE; **T8** an extra pass restarts from the pre-loop states
//! and skips the layer-`core_start` boundary; **T11** a sliding layer norms all three gated inputs
//! with ONE shared norm, a full layer with three distinct ones; **T16** each pass has its own cache
//! layers; **T17** `rel_extent`'s SOURCE differs by layer kind; **T13** message order is
//! `(q, k, v, mlp)`.

use super::decode::LayerStep;
use super::engine::InklingScratch;
use super::geometry::{qk_scale, sconv_dynamic_divisor, sconv_static_divisor};
use super::pin::{DenseWeight, InklingLayerPin, LayerSconv};
use crate::device::DeviceBuf;
use crate::resident::Bf16Weight;
use anyhow::{Result, ensure};
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemm_bf16, launch_gemv_bf16, launch_gemv_fp8, launch_kv_scatter,
    launch_l2_clip, launch_log_scaled_l2_clip, launch_logit_softcap, launch_rel_bias_gather,
    launch_rmsnorm_single, launch_rmsnorm_weightless_batch, launch_scaled_l2_clip, launch_sconv,
    launch_sconv_dynamic, launch_sigmoid_gate, launch_sink_attend, memcpy_dtod_async,
};

/// A buffer's device address as an f32 pointer. `DeviceBuf::ptr` takes `&self`, so the pointer is
/// a copy — no borrow of the scratch outlives the expression, which is what lets the loop launch
/// from `&mut self` without re-borrowing the struct.
pub(super) fn p(b: &DeviceBuf) -> *mut f32 {
    b.ptr() as *mut f32
}

pub(super) fn pc(b: &DeviceBuf) -> *const f32 {
    b.ptr() as *const f32
}

/// `dst = src` over `n` f32, enqueued on the null stream.
///
/// # Safety
/// `dst`/`src` are `n`-element live device regions, NON-OVERLAPPING, outliving `stream`'s
/// completion (`memcpy_dtod_async` returns as soon as the copy is enqueued).
pub(super) unsafe fn copy_dev(dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    // SAFETY: the caller's contract; `n` elements are `n·4` bytes.
    unsafe { memcpy_dtod_async(dst as *mut u8, src as *const u8, n * 4, NULL_STREAM) }
}

/// The `i_dim` agreement every projection launch owes its weight — written once because both
/// storage widths check the same thing and a second copy of the message is a clone the build
/// refuses. A mismatch here reads past the end of a live buffer and produces fluent wrong text.
fn check_i_dim(want: usize, got: usize) -> Result<()> {
    ensure!(
        want == got,
        "projection expects an activation of {want} but was handed {got} — a shape mismatch here \
         reads past the end of a live buffer and produces fluent wrong text"
    );
    Ok(())
}

/// One projection on a single row: `out = w · x`, `w` being `[o_dim, i_dim]` bf16. `m = 1` is
/// the GEMV's shape, so this is [`launch_gemv_bf16`] — the wide-load kernel — and not the
/// scalar [`launch_gemm_bf16`] that `rel_logits` still needs at `m = num_heads`.
///
/// # Safety
/// `x` is `i_dim` live f32, `out` is `w.o_dim` live f32, `w.packed` is `w.o_dim·w.i_dim` live
/// bf16; all outlive the null-stream launch's completion.
pub unsafe fn proj(x: *const f32, w: &Bf16Weight, out: *mut f32, i_dim: usize) -> Result<()> {
    // SAFETY: the caller's contract, at one row.
    unsafe { proj_rows(x, w, out, Shape { i_dim, nrow: 1 }) }
}

/// A row-batched projection's activation shape: `nrow` rows of `i_dim` f32, contiguous.
#[derive(Clone, Copy)]
pub struct Shape {
    pub i_dim: usize,
    pub nrow: usize,
}

/// [`proj`] over `nrow` rows sharing ONE read of the weight: row `r` reads `x[r·i_dim..]` and
/// writes `out[r·o_dim..]`, each row bit-identical to its own `nrow = 1` launch when it sits at
/// serial decode's 16-byte alignment (`launch_gemv_bf16`'s contract; `kernel_rows_gemv.rs`).
///
/// # Safety
/// [`proj`]'s contract with `x` and `out` widened to `nrow` rows.
pub unsafe fn proj_rows(x: *const f32, w: &Bf16Weight, out: *mut f32, sh: Shape) -> Result<()> {
    check_i_dim(w.i_dim, sh.i_dim)?;
    // SAFETY: the caller's contract, plus the `i_dim` agreement checked above.
    unsafe { launch_gemv_bf16(x, w.packed, w.o_dim, w.i_dim, sh.nrow, out, NULL_STREAM) }
}

/// One projection over `nrow` rows sharing one read of the weight, in whichever container the
/// artifact stores it in: bf16 ([`proj_rows`]) or fp8-e4m3 block-scaled ([`launch_gemv_fp8`]).
/// Both GEMVs take `nrow` 1..=4 and keep each row bit-identical to its single-row launch.
///
/// **The two arms are the same arithmetic on the same null stream.** `launch_gemv_fp8` takes no
/// stream and defaults to it exactly as `proj` passes [`NULL_STREAM`] to the bf16 GEMV, so a
/// dispatch here cannot reorder against the rest of the layer's chain. Only the five large
/// attention projections are [`DenseWeight`]s; every other projection in this file is bf16 on
/// every artifact and stays on [`proj`].
///
/// # Safety
/// `x` is `nrow·i_dim` live f32, `out` is `nrow` rows of the weight's `o_dim` live f32, and the
/// weight's own bytes (bf16, or e4m3 plus its `ceil(o/block)·ceil(i/block)` scale grid) are live
/// and outlive the null-stream launch's completion.
pub unsafe fn proj_dense_rows(
    x: *const f32,
    w: &DenseWeight,
    out: *mut f32,
    sh: Shape,
) -> Result<()> {
    check_i_dim(w.i_dim(), sh.i_dim)?;
    match w {
        // SAFETY: the caller's contract; `proj_rows` re-checks the same agreement.
        DenseWeight::Bf16(b) => unsafe { proj_rows(x, b, out, sh) },
        // SAFETY: the caller's contract, plus the agreement checked above; the scale grid is the
        // one `place_fp8` verified against this weight's shape.
        DenseWeight::Fp8(f) => unsafe {
            launch_gemv_fp8(
                x, f.packed, f.scale, f.o_dim, f.i_dim, f.block, sh.nrow, out,
            )
        },
    }
}

/// The logit tail's weights and dims: the final norm, the lm_head (live rows only, T14), the
/// softcap. Bundled so [`logit_tail`] stays at four arguments.
pub struct LogitTail<'a> {
    pub norm_w: *const f32,
    pub head: &'a Bf16Weight,
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub cap: f32,
}

/// Final RMSNorm into `xn`, the lm_head into `logits`, the final-logit softcap in place.
///
/// # Safety
/// `x`/`xn` are `hidden` live f32, `logits` is `vocab` live f32, `norm_w` is `hidden` f32,
/// `head.packed` is `vocab·hidden` live bf16; all outlive the null-stream launches.
pub unsafe fn logit_tail(
    x: *const f32,
    xn: *mut f32,
    logits: *mut f32,
    t: &LogitTail,
) -> Result<()> {
    // SAFETY: the caller's contract; `xn` is `hidden` f32 for the norm's one row.
    unsafe { launch_rmsnorm_single(x, t.norm_w, t.hidden, t.eps, xn) }?;
    // SAFETY: `proj` checks the `i_dim` agreement.
    unsafe { proj(xn, t.head, logits, t.hidden) }?;
    // SAFETY: `logits` is `vocab` live f32; the softcap is in place.
    unsafe { launch_logit_softcap(logits, t.vocab, 1.0, t.cap, NULL_STREAM) }
}

/// The attention head geometry.
#[derive(Clone, Copy)]
pub struct AttnDims {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `qk_l2_clip_threshold` (16√2).
    pub qk_clip: f32,
    pub eps: f32,
    /// `head_dim^−0.5`.
    pub scaling: f32,
}

/// The rel-bias geometry. `rel_extent` comes from a DIFFERENT config field per layer kind (T17).
#[derive(Clone, Copy)]
pub struct RelDims {
    pub heads: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    /// `Some` on full layers (the LogScale τ); sliding layers clip without it.
    pub tau: Option<f32>,
}

/// One call's full geometry.
#[derive(Clone, Copy)]
pub struct LayerDims {
    pub attn: AttnDims,
    pub rel: RelDims,
    pub hidden: usize,
    pub k_size: usize,
    pub ctx: usize,
}

impl LayerDims {
    pub(super) fn of(cfg: &InklingTextConfig, full: bool, n_ctx: usize) -> Self {
        let (heads, kv_heads, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        Self {
            attn: AttnDims {
                heads,
                kv_heads,
                head_dim: hd,
                qk_clip: cfg.qk_l2_clip_threshold as f32,
                eps: cfg.rms_norm_eps as f32,
                scaling: qk_scale(hd),
            },
            rel: RelDims {
                heads,
                d_rel: cfg.d_rel,
                // T17: a sliding layer's extent is the WINDOW; a full layer's is `rel_extent`.
                rel_extent: match full {
                    true => cfg.rel_extent,
                    false => cfg.sliding_window_size,
                },
                rel_clip: cfg.rel_l2_clip_threshold as f32,
                tau: None, // a function of `pos`: the caller fills it in
            },
            hidden: cfg.hidden_size,
            k_size: cfg.sconv_kernel_size,
            ctx: n_ctx,
        }
    }
}

/// Batched scaled clip (sliding when `tau` is `None`, full-layer LogScale when `Some`), in place.
///
/// # Safety
/// `x`/`scale` are `rows·n` live f32; each row's clip is barrier-separated in place.
unsafe fn clip_scaled(
    x: *mut f32,
    scale: *const f32,
    (rows, n): (usize, usize),
    (threshold, tau): (f32, Option<f32>),
) -> Result<()> {
    // SAFETY: the caller's contract; the arms differ only in the LogScale factor.
    unsafe {
        match tau {
            Some(t) => launch_log_scaled_l2_clip(x, scale, rows, n, threshold, t, x, NULL_STREAM),
            None => launch_scaled_l2_clip(x, scale, rows, n, threshold, x, NULL_STREAM),
        }
    }
}

/// The q norm over ALL heads (T4/T18): learned per-head scale, then the L2 clip; full layers also
/// apply the LogScale τ.
///
/// # Safety
/// `q`/`scale` are `heads·head_dim` live f32; each row reads its vector before writing it.
unsafe fn q_norm(q: *mut f32, scale: *const f32, d: &AttnDims, tau: Option<f32>) -> Result<()> {
    // SAFETY: the caller's contract.
    unsafe { clip_scaled(q, scale, (d.heads, d.head_dim), (d.qk_clip, tau)) }
}

/// The k norm: the L2 clip over all KV heads, no learned scale (T18).
///
/// # Safety
/// `k` is `kv_heads·head_dim` live f32; barrier-separated in place.
unsafe fn k_norm(k: *mut f32, d: &AttnDims) -> Result<()> {
    // SAFETY: the caller's contract.
    unsafe { launch_l2_clip(k, d.kv_heads, d.head_dim, d.qk_clip, k, NULL_STREAM) }
}

/// The v norm: weightless RMSNorm over each KV head (T18).
///
/// # Safety
/// `v` is `kv_heads·head_dim` live f32; `kv_heads` rows of `head_dim` in place.
unsafe fn v_norm(v: *mut f32, d: &AttnDims) -> Result<()> {
    // SAFETY: the caller's contract; scale 1 (weightless).
    unsafe { launch_rmsnorm_weightless_batch(v, d.kv_heads, d.head_dim, d.eps, 1.0, NULL_STREAM) }
}

/// Where one attention call's row-batched operands live. Row `r` of each buffer sits at
/// `base + r·width` — `hidden` for `inputs`/`out`, `heads·head_dim` for `q`/`attn`/`gate`,
/// `kv_heads·head_dim` for `k`/`v`. Serial decode is `nrow = 1` over the scratch's own fields;
/// the k-row verify points these at `[k][width]` buffers so the five heavy projections read
/// their weights once for all rows.
#[derive(Clone, Copy)]
pub(super) struct AttnRows {
    pub nrow: usize,
    /// Row 0 of the three normed inputs, `(q, k, v)` order (T13).
    pub inputs: [*const f32; 3],
    pub q: *mut f32,
    pub k: *mut f32,
    pub v: *mut f32,
    pub attn: *mut f32,
    pub gate: *mut f32,
    pub out: *mut f32,
}

impl AttnRows {
    /// Row `r`'s per-row operands: its q, k, v and attention-output vectors.
    pub(super) fn row(&self, r: usize, d: &AttnDims) -> RowBufs {
        let (qd, kvd) = (d.heads * d.head_dim, d.kv_heads * d.head_dim);
        RowBufs {
            q: self.q.wrapping_add(r * qd),
            k: self.k.wrapping_add(r * kvd),
            v: self.v.wrapping_add(r * kvd),
            attn: self.attn.wrapping_add(r * qd),
        }
    }
}

/// One row's attention vectors, inside an [`AttnRows`] batch.
#[derive(Clone, Copy)]
pub(super) struct RowBufs {
    pub q: *mut f32,
    pub k: *mut f32,
    pub v: *mut f32,
    pub attn: *mut f32,
}

/// The three input projections, `nrow` rows each: q from input 0, k from input 1, v from 2.
///
/// # Safety
/// Every [`AttnRows`] buffer holds `nrow` live rows of its width; the pin's weights are live.
pub(super) unsafe fn attn_project(
    pin: &InklingLayerPin,
    rows: &AttnRows,
    hidden: usize,
) -> Result<()> {
    let [xq, xk, xv] = rows.inputs;
    let geo = Shape {
        i_dim: hidden,
        nrow: rows.nrow,
    };
    // SAFETY: the caller's contract.
    unsafe {
        proj_dense_rows(xq, &pin.q, rows.q, geo)?;
        proj_dense_rows(xk, &pin.k, rows.k, geo)?;
        proj_dense_rows(xv, &pin.v, rows.v, geo)
    }
}

/// `sigmoid(gate_proj(x)) · attn_out`, then `o_proj` (MOD:488–500), over `nrow` rows: the two
/// projections batched, the elementwise gate per row with the single-row kernel. `x` is the
/// LAYER INPUT (the normed Q input passed to `self_attn`) — the gate reads it.
///
/// # Safety
/// Every [`AttnRows`] buffer holds `nrow` live rows of its width; the pin's `attn_gate`/`o`
/// weights are live in whichever container the artifact stores them.
pub(super) unsafe fn attn_output(
    pin: &InklingLayerPin,
    rows: &AttnRows,
    d: &AttnDims,
    hidden: usize,
) -> Result<()> {
    let qd = d.heads * d.head_dim;
    // SAFETY: the caller's contract.
    unsafe {
        proj_dense_rows(
            rows.inputs[0],
            &pin.attn_gate,
            rows.gate,
            Shape {
                i_dim: hidden,
                nrow: rows.nrow,
            },
        )
    }?;
    for r in 0..rows.nrow {
        // SAFETY: row `r` of `attn`/`gate` is `qd` live f32.
        unsafe {
            launch_sigmoid_gate(
                rows.attn.add(r * qd),
                rows.gate.add(r * qd),
                qd,
                NULL_STREAM,
            )
        }?;
    }
    let sh = Shape {
        i_dim: qd,
        nrow: rows.nrow,
    };
    // SAFETY: `attn` is `nrow·qd` f32, `out` is `nrow·hidden` f32; the agreement is checked.
    unsafe { proj_dense_rows(rows.attn, &pin.o, rows.out, sh) }
}

/// One k/v side's short-convolution form. The weights are COPIED (`Bf16Weight` is `Copy`) rather
/// than borrowed, so a value built inside a `match` arm on the pin can outlive that arm.
#[derive(Clone, Copy)]
enum SconvSide {
    /// Sliding: the self-contained `conv1d`, divisor `√(k+1)`.
    Static(*const f32),
    /// Full: `static_weight` plus the tap projection, divisor `√(2k+1)`.
    Dynamic { taps: *const f32, proj: Bf16Weight },
}

/// One k/v path's operands. `buf` holds the projection [`attn_project`] already wrote (the sconv
/// reads it as `current` and writes it as `out`, safe in place); `cache` is this cache layer's
/// deinterleaved K or V. The dynamic sconv's tap projection is NOT one of the five fp8
/// projections, and rides [`SconvSide::Dynamic`] as a plain [`Bf16Weight`].
struct KvPath {
    pub sconv: SconvSide,
    pub state: *mut f32,
    pub buf: *mut f32,
    pub cache: *mut f32,
    pub dyn_w: *mut f32,
    pub is_key: bool,
}

/// One k/v decode path after its projection: short conv (advancing `state`), norm (L2 clip for k,
/// weightless RMSNorm for v — T18), scatter into the cache at `pos`. `geo` is
/// `(hidden, k_size, pos, ctx)`; `x` is the projection's input, which the dynamic taps re-read.
///
/// # Safety
/// `x` is `hidden` live f32; every pointer in `k` is a live scratch allocation sized by `geo`.
unsafe fn kv_path(
    x: *const f32,
    k: &KvPath,
    d: &AttnDims,
    geo: (usize, usize, usize, usize),
) -> Result<()> {
    let (hidden, k_size, pos, ctx) = geo;
    let channels = d.kv_heads * d.head_dim;
    // SAFETY: the caller's contract; the sconv `current`/`out` alias is read-then-write.
    unsafe {
        match k.sconv {
            SconvSide::Static(w) => launch_sconv(
                w,
                k.state,
                k.buf,
                channels,
                k_size,
                sconv_static_divisor(k_size),
                k.buf,
                NULL_STREAM,
            ),
            SconvSide::Dynamic { taps, proj: tap } => {
                proj(x, &tap, k.dyn_w, hidden)?;
                launch_sconv_dynamic(
                    taps,
                    k.dyn_w,
                    k.state,
                    k.buf,
                    channels,
                    d.head_dim,
                    k_size,
                    sconv_dynamic_divisor(k_size),
                    k.buf,
                    NULL_STREAM,
                )
            }
        }?;
        if k.is_key {
            k_norm(k.buf, d)?;
        } else {
            v_norm(k.buf, d)?;
        }
        launch_kv_scatter(k.buf, k.cache, pos, d.head_dim, ctx, channels, NULL_STREAM)
    }
}

/// The two k/v paths. A full layer's dynamic conv projects the SAME input its linear projection
/// read (`key_hidden_states`/`value_hidden_states`, MOD:524–526).
///
/// # Safety
/// The caller's `attention` contract; the scratch and pin are sized for the geometry.
unsafe fn kv_paths(io: &LayerCall<'_>, row: RowBufs) -> Result<()> {
    let (pin, sc, c, g) = (io.pin, io.sc, io.call, io.dims);
    let (k_side, v_side) = match pin.sconv {
        LayerSconv::Static { k, v } => (SconvSide::Static(k), SconvSide::Static(v)),
        LayerSconv::Dynamic {
            k_static,
            k_proj,
            v_static,
            v_proj,
        } => (
            SconvSide::Dynamic {
                taps: k_static,
                proj: k_proj,
            },
            SconvSide::Dynamic {
                taps: v_static,
                proj: v_proj,
            },
        ),
    };
    let geo = (g.hidden, g.k_size, c.step.pos, g.ctx);
    let cache = c.step.cache_layer;
    // SAFETY: the caller's contract; each pointer is a live scratch/pin allocation.
    unsafe {
        let kp = KvPath {
            sconv: k_side,
            state: p(&sc.sconv[cache][0]),
            buf: row.k,
            cache: p(&sc.kc[cache]),
            dyn_w: p(&sc.dyn_w),
            is_key: true,
        };
        kv_path(c.inputs[1], &kp, &g.attn, geo)?;
        let vp = KvPath {
            sconv: v_side,
            state: p(&sc.sconv[cache][1]),
            buf: row.v,
            cache: p(&sc.vc[cache]),
            dyn_w: p(&sc.dyn_w),
            is_key: false,
        };
        kv_path(c.inputs[2], &vp, &g.attn, geo)
    }
}

/// The rel-bias path's operands.
struct RelBiasPath<'a> {
    pub linear: &'a Bf16Weight,
    pub proj: &'a Bf16Weight,
    pub norm_scale: *const f32,
    pub states: *mut f32,
    pub logits: *mut f32,
    pub bias: *mut f32,
}

/// The rel-bias path (MOD:220–227): project, clip all heads, GEMM to `rel_logits` (`rel_proj` is
/// stored transposed so `x·wᵀ` reads it directly), then distance-gather into `[heads, n]`.
/// `geo` is `(pos, n)`.
///
/// # Safety
/// `xn` is `hidden` live f32; the scratch buffers are sized for the geometry; all outlive the
/// null-stream launches.
unsafe fn rel_bias_path(
    xn: *const f32,
    r: &RelBiasPath,
    rd: &RelDims,
    geo: (usize, usize),
) -> Result<()> {
    let (pos, n) = geo;
    ensure!(
        n > 0 && pos + 1 >= n,
        "rel-bias window {n} does not fit position {pos} — the caller decodes left-to-right"
    );
    // T17 both ends: the extent the caller derived from the layer KIND must be the row count the
    // placed projection actually has, or the gather reads past the weight.
    ensure!(
        rd.rel_extent == r.proj.o_dim,
        "rel extent {} against the placed projection's {} rows: the layer kind and the artifact \
         disagree about T17",
        rd.rel_extent,
        r.proj.o_dim
    );
    let start = pos + 1 - n;
    // SAFETY: the caller's contract; `heads` rows of `d_rel` are clipped in place.
    unsafe {
        proj(xn, r.linear, r.states, r.linear.i_dim)?;
        clip_scaled(
            r.states,
            r.norm_scale,
            (rd.heads, rd.d_rel),
            (rd.rel_clip, rd.tau),
        )?;
        launch_gemm_bf16(
            r.states,
            r.proj.packed,
            r.logits,
            rd.heads,
            rd.rel_extent,
            rd.d_rel,
            NULL_STREAM,
        )?;
        launch_rel_bias_gather(
            r.logits,
            r.bias,
            pos,
            start,
            n,
            rd.heads,
            rd.rel_extent,
            NULL_STREAM,
        )
    }
}

/// The GQA attend's buffers; `sink` is the `[heads]` logit vector, read ON THE DEVICE.
struct GqaIo {
    pub q: *const f32,
    pub kc: *const f32,
    pub vc: *const f32,
    pub bias: *const f32,
    pub sink: *const f32,
    pub attn: *mut f32,
    pub pos: usize,
    pub n: usize,
    pub ctx: usize,
}

/// The GQA decode attend once across all query heads, with the rel bias and the sink (T10).
///
/// # Safety
/// `q`/`attn` are `heads·head_dim` live f32; `kc`/`vc` hold `kv_heads·ctx·head_dim` at the
/// window's first slot; `bias` is `heads·n`; `sink` is `heads` device f32.
unsafe fn attend_gqa(io: &GqaIo, d: &AttnDims) -> Result<()> {
    ensure!(
        io.n > 0 && io.pos + 1 >= io.n,
        "attend window {} does not fit position {} — the caller decodes left-to-right",
        io.n,
        io.pos
    );
    ensure!(
        d.kv_heads > 0 && d.heads.is_multiple_of(d.kv_heads),
        "{} query heads do not group onto {} KV heads",
        d.heads,
        d.kv_heads
    );
    let start = io.pos + 1 - io.n;
    // SAFETY: the caller's contract; both cache pointers are the window's first slot.
    unsafe {
        launch_sink_attend(
            io.q,
            io.kc.add(start * d.head_dim),
            io.vc.add(start * d.head_dim),
            io.bias,
            io.sink,
            d.scaling,
            io.n,
            d.head_dim,
            d.heads,
            d.kv_heads,
            io.ctx,
            io.attn,
            NULL_STREAM,
        )
    }
}

/// One attention call: the three PRE-NORMED inputs in `(q, k, v)` order (T13 — the same triple
/// `attn_norms` hands over) and the branch output.
pub struct AttnCall {
    pub step: LayerStep,
    pub n: usize,
    pub tau: Option<f32>,
    pub inputs: [*const f32; 3],
    pub out: *mut f32,
}

/// What every per-layer launch chain reads: the layer's resolved weights, the scratch, this
/// position's call, and the geometry. Bundled because [`attention`] and [`kv_paths`] take exactly
/// these four and a separate four-argument signature each made the second a copy of the first.
pub(super) struct LayerCall<'a> {
    pub pin: &'a InklingLayerPin,
    pub sc: &'a InklingScratch,
    pub call: &'a AttnCall,
    pub dims: &'a LayerDims,
}

/// One MessageGate's operands: which gate of which layer, and the two vectors it mixes.
pub struct MsgIo {
    pub layer: usize,
    pub which: usize,
    pub hidden: *const f32,
    pub message: *const f32,
    pub out: *mut f32,
}

/// A block-residual attention's sources (MOD:833–858): the bank rows, the partial row, and the
/// query bank (`[nq, hidden]`).
pub struct BlockRes {
    pub bank: *const f32,
    pub n_bank: usize,
    pub partial: *const f32,
    pub query: *const f32,
    pub nq: usize,
}

/// The attention sub-block (MOD:515–546) for one position: the three projections, then
/// [`attend_row`], then the gated output — [`AttnRows`] at `nrow = 1` over the scratch's fields.
///
/// # Safety
/// `io.call.inputs` are the `hidden` f32 the caller normed; `io.call.out` is `hidden` writable f32;
/// the scratch and pin are sized by `io.dims`; all outlive the null-stream launches.
pub(super) unsafe fn attention(io: &LayerCall<'_>) -> Result<()> {
    let (pin, sc, g) = (io.pin, io.sc, io.dims);
    let rows = AttnRows {
        nrow: 1,
        inputs: io.call.inputs,
        q: p(&sc.q),
        k: p(&sc.k),
        v: p(&sc.v),
        attn: p(&sc.attn),
        gate: p(&sc.gate),
        out: io.call.out,
    };
    // SAFETY: the caller's contract; every buffer is the scratch's live allocation.
    unsafe {
        attn_project(pin, &rows, g.hidden)?;
        attend_row(io, rows.row(0, &g.attn))?;
        attn_output(pin, &rows, &g.attn, g.hidden)
    }
}

/// One row's attention between the projections and the output: q norm, rel bias, the per-head
/// sink, the k/v paths (advancing this cache layer's windows and appending at `pos`), and the
/// GQA attend into `row.attn`. `io.call` is THIS row's call (position, window, τ, inputs).
///
/// # Safety
/// [`attention`]'s contract; `row` holds this row's projected q/k/v and a writable `attn`.
pub(super) unsafe fn attend_row(io: &LayerCall<'_>, row: RowBufs) -> Result<()> {
    let (pin, sc, c, g) = (io.pin, io.sc, io.call, io.dims);
    let q_in = c.inputs[0];
    // SAFETY: the caller's contract; every buffer is a live allocation.
    unsafe {
        q_norm(row.q, pin.q_norm_scale, &g.attn, c.tau)?;
        let rbp = RelBiasPath {
            linear: &pin.rel_linear,
            proj: &pin.rel_proj,
            norm_scale: pin.rel_norm_scale,
            states: p(&sc.rel_states),
            logits: p(&sc.rel_logits),
            bias: p(&sc.bias),
        };
        rel_bias_path(q_in, &rbp, &g.rel, (c.step.pos, c.n))?;
        proj(q_in, &pin.sink, p(&sc.sink), g.hidden)?;
        kv_paths(io, row)?;
    }
    let gio = GqaIo {
        q: row.q,
        kc: pc(&sc.kc[c.step.cache_layer]),
        vc: pc(&sc.vc[c.step.cache_layer]),
        bias: pc(&sc.bias),
        sink: pc(&sc.sink),
        attn: row.attn,
        pos: c.step.pos,
        n: c.n,
        ctx: g.ctx,
    };
    // SAFETY: every pointer is a live allocation sized for the geometry.
    unsafe { attend_gqa(&gio, &g.attn) }
}
