//! Inkling 2's forward-pass vocabulary: the projection helpers (`proj`, `proj_rows`,
//! `proj_dense_rows` over bf16 or fp8 weights, at one row or `nrow`), the device copy, the logit
//! tail, the attention geometry (`LayerDims`, with **T17**: `rel_extent`'s SOURCE differs by layer
//! kind), and the call structs the launch chains share (`AttnCall`, `LayerCall`, `BlockRes`).
//!
//! The launch chains themselves live elsewhere: the attention sub-block — q/k/v, rel bias, sink,
//! the k/v sconv paths and the GQA attend (T10, T18) — in `attention.rs`; the attention half's
//! order, the bank and the position loop (**T7**, **T11**) in `decode.rs`; the MLP half and the
//! router (**T5**) in `decode_mlp.rs`; the loop passes and message gates (**T8**, **T13**,
//! **T16**) in `passes.rs`. Everything runs on the NULL stream; residency is the pin's decision.

use super::decode::LayerStep;
use super::engine::InklingScratch;
use super::geometry::qk_scale;
use super::pin::{DenseWeight, InklingLayerPin};
use crate::device::DeviceBuf;
use crate::resident::Bf16Weight;
use anyhow::{Result, ensure};
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemv_bf16, launch_gemv_fp8, launch_logit_softcap, launch_rmsnorm_single,
    memcpy_dtod_async,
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
/// the GEMV's shape, so this is [`launch_gemv_bf16`] — the wide-load kernel — and not the scalar
/// `launch_gemm_bf16` that the rel logits still need at `m = heads·nrow` (`attention.rs`).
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
/// attention projections are [`DenseWeight`]s; every other projection is bf16 on every artifact
/// and goes through [`proj`] / [`proj_rows`] (the small ones in `attention.rs`, `passes.rs` and
/// `decode_mlp.rs`).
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
    /// One side's dynamic sconv taps, in f32: `kv_heads·k` (`ScratchSizes::dyn_taps` in bytes).
    pub(super) fn taps(&self) -> usize {
        self.attn.kv_heads * self.k_size
    }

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
            },
            hidden: cfg.hidden_size,
            k_size: cfg.sconv_kernel_size,
            ctx: n_ctx,
        }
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

/// What every per-row launch chain reads: the layer's resolved weights, the scratch, this
/// position's call, and the geometry. Bundled because `attend_row` and `kv_paths` take exactly
/// these four and a separate four-argument signature each made the second a copy of the first.
pub(super) struct LayerCall<'a> {
    pub pin: &'a InklingLayerPin,
    pub sc: &'a InklingScratch,
    pub call: &'a AttnCall,
    pub dims: &'a LayerDims,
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
