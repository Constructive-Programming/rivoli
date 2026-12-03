//! Inkling 2's attention sub-block (MOD:515–546) over `nrow` rows: every projection once for all
//! rows, every row-ordered dependency per row. Serial decode is `nrow = 1` over the scratch's own
//! fields; the k-row verify points the same code at `[k][width]` buffers.
//!
//! **The order is the identity argument.** Each kernel is a pure function of its inputs, so only
//! the order of the cache-crossing writes can make a row differ from its serial step: the KV
//! scatter at `pos` must precede that row's attend, and the k/v windows must advance in row order.
//! Both happen inside [`attend_row`], which runs per row, in row order, after every projection.
//! Everything batched across rows — the five `DenseWeight`s, the rel-state/sink/tap bf16
//! projections (`gemv_bf16` at `nrow`, each row bit-identical to its one-row launch from a
//! 16-byte-aligned row, `kernel_rows_gemv.rs`) and the rel-logit GEMM — reads only the rows' own
//! normed inputs or their own clipped states.
//!
//! **The rel-logit GEMM at `m = heads · nrow` is per-element identical to `nrow` launches at
//! `m = heads`**, from the kernel source (`crates/kernels/src/kvcompress.rs` `gemm_bf16`): one wave
//! per output element `gw = r·n + c`, reading only `x` row `r` and `w` row `c` over the same
//! lane-strided `fma` and the same `wave_sum` ladder; `m` reaches it only through the bound
//! `gw < m·n` and the grid size, and the scalar loads carry no alignment-dependent path. So
//! state row `h` of verify row `t` (GEMM row `t·heads + h`) computes what row `h` of a one-row
//! launch on that state computes. The probe checks it end to end.

use super::engine::InklingScratch;
use super::forward::{
    AttnCall, AttnDims, LayerCall, LayerDims, RelDims, Shape, p, pc, proj_dense_rows, proj_rows,
};
use super::geometry::{sconv_dynamic_divisor, sconv_static_divisor};
use super::pin::{InklingLayerPin, LayerSconv};
use anyhow::{Result, ensure};
use rivoli_backend::{
    NULL_STREAM, launch_gemm_bf16, launch_kv_scatter, launch_l2_clip, launch_log_scaled_l2_clip,
    launch_rel_bias_gather, launch_rmsnorm_weightless_batch, launch_scaled_l2_clip, launch_sconv,
    launch_sconv_dynamic, launch_sigmoid_gate, launch_sink_attend,
};

/// The small projections' row buffers: the rel states (`heads·d_rel`), the sink logits (`heads`),
/// the k and v sconv taps (`kv_heads·k` each), and the rel logits (`heads·rel_extent`).
#[derive(Clone, Copy)]
pub(super) struct SmallRows {
    pub states: *mut f32,
    pub sink: *mut f32,
    pub dyn_k: *mut f32,
    pub dyn_v: *mut f32,
    pub logits: *mut f32,
}

/// Where one attention call's row-batched operands live. Row `r` of each buffer sits at
/// `base + r·width` — `hidden` for `inputs`/`out`, `heads·head_dim` for `q`/`attn`/`gate`,
/// `kv_heads·head_dim` for `k`/`v`, and [`SmallRows`]' widths for `small`.
#[derive(Clone, Copy)]
pub(super) struct AttnRows {
    pub nrow: usize,
    /// Row 0 of the three normed inputs, `(q, k, v)` order (T13).
    pub inputs: [*const f32; 3],
    pub bufs: AttnBufs,
}

/// The sub-block's own buffers, row 0 of each: the projections, the attention output, the gate,
/// the output, and the small projections.
#[derive(Clone, Copy)]
pub(super) struct AttnBufs {
    pub q: *mut f32,
    pub k: *mut f32,
    pub v: *mut f32,
    pub attn: *mut f32,
    pub gate: *mut f32,
    pub out: *mut f32,
    pub small: SmallRows,
}

/// One row's vectors inside an [`AttnRows`] batch — everything the per-row kernels touch.
#[derive(Clone, Copy)]
struct RowBufs {
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    attn: *mut f32,
    gate: *mut f32,
    small: SmallRows,
}

impl AttnRows {
    /// Row `r`'s operands.
    fn row(&self, r: usize, g: &LayerDims) -> RowBufs {
        let (d, rd) = (&g.attn, &g.rel);
        let (qd, kvd, taps) = (d.heads * d.head_dim, d.kv_heads * d.head_dim, g.taps());
        let (b, s) = (&self.bufs, &self.bufs.small);
        RowBufs {
            q: b.q.wrapping_add(r * qd),
            k: b.k.wrapping_add(r * kvd),
            v: b.v.wrapping_add(r * kvd),
            attn: b.attn.wrapping_add(r * qd),
            gate: b.gate.wrapping_add(r * qd),
            small: SmallRows {
                states: s.states.wrapping_add(r * rd.heads * rd.d_rel),
                sink: s.sink.wrapping_add(r * d.heads),
                dyn_k: s.dyn_k.wrapping_add(r * taps),
                dyn_v: s.dyn_v.wrapping_add(r * taps),
                logits: s.logits.wrapping_add(r * rd.heads * rd.rel_extent),
            },
        }
    }
}

/// One attention call over `nrow` rows: the layer's weights, the scratch, the shared geometry, the
/// row buffers, and one [`AttnCall`] per row (its position, window, τ, inputs and output).
pub(super) struct AttnBatch<'a> {
    pub pin: &'a InklingLayerPin,
    pub sc: &'a InklingScratch,
    pub dims: &'a LayerDims,
    pub rows: AttnRows,
    pub calls: &'a [AttnCall],
}

/// The attention sub-block for one position: [`attention_rows`] at `nrow = 1` over the scratch's
/// fields.
///
/// # Safety
/// `io.call.inputs` are the `hidden` f32 the caller normed; `io.call.out` is `hidden` writable f32;
/// the scratch and pin are sized by `io.dims`; all outlive the null-stream launches.
pub(super) unsafe fn attention(io: &LayerCall<'_>) -> Result<()> {
    let sc = io.sc;
    let taps = io.dims.taps();
    let batch = AttnBatch {
        pin: io.pin,
        sc,
        dims: io.dims,
        rows: AttnRows {
            nrow: 1,
            inputs: io.call.inputs,
            bufs: AttnBufs {
                q: p(&sc.q),
                k: p(&sc.k),
                v: p(&sc.v),
                attn: p(&sc.attn),
                gate: p(&sc.gate),
                out: io.call.out,
                small: SmallRows {
                    states: p(&sc.rel_states),
                    sink: p(&sc.sink),
                    dyn_k: p(&sc.dyn_w),
                    // `dyn_w` holds both sides' taps, v one `dyn_taps` past k.
                    dyn_v: p(&sc.dyn_w).wrapping_add(taps),
                    logits: p(&sc.rel_logits),
                },
            },
        },
        calls: std::slice::from_ref(io.call),
    };
    // SAFETY: the caller's contract.
    unsafe { attention_rows(&batch) }
}

/// The attention sub-block over `b.rows.nrow` rows: every projection once, each row's q norm and
/// rel-state clip at its own τ, the rel-logit GEMM once, each row's [`attend_row`] in row order,
/// then the gated output once.
///
/// # Safety
/// Every row buffer holds `nrow` live rows of its width; the pin and scratch are sized by
/// `b.dims`; all outlive the null-stream launches.
pub(super) unsafe fn attention_rows(b: &AttnBatch<'_>) -> Result<()> {
    let (pin, g, rows) = (b.pin, b.dims, &b.rows);
    ensure!(
        b.calls.len() == rows.nrow,
        "{} calls for {} rows",
        b.calls.len(),
        rows.nrow
    );
    let rd = &g.rel;
    // SAFETY: the caller's contract; each row's clip runs in place on its own vectors.
    unsafe {
        attn_project(pin, rows, g)?;
        for (r, c) in b.calls.iter().enumerate() {
            let row = rows.row(r, g);
            q_norm(row.q, pin.q_norm_scale, &g.attn, c.tau)?;
            let clip = (rd.rel_clip, c.tau);
            clip_scaled(
                row.small.states,
                pin.rel_norm_scale,
                (rd.heads, rd.d_rel),
                clip,
            )?;
        }
        rel_logits(pin, rows, rd)?;
        for (r, call) in b.calls.iter().enumerate() {
            let io = LayerCall {
                pin,
                sc: b.sc,
                call,
                dims: g,
            };
            attend_row(&io, rows.row(r, g))?;
        }
        attn_output(pin, rows, g)
    }
}

/// Every projection the sub-block makes from its inputs, `nrow` rows each: the q/k/v
/// `DenseWeight`s, the rel states and sink logits from input 0, and on a full layer the dynamic
/// sconv taps from inputs 1 and 2.
///
/// # Safety
/// Every [`AttnRows`] buffer holds `nrow` live rows of its width; the pin's weights are live.
unsafe fn attn_project(pin: &InklingLayerPin, rows: &AttnRows, g: &LayerDims) -> Result<()> {
    let ([xq, xk, xv], b) = (rows.inputs, rows.bufs);
    let s = b.small;
    let geo = Shape {
        i_dim: g.hidden,
        nrow: rows.nrow,
    };
    // SAFETY: the caller's contract.
    unsafe {
        proj_dense_rows(xq, &pin.q, b.q, geo)?;
        proj_dense_rows(xk, &pin.k, b.k, geo)?;
        proj_dense_rows(xv, &pin.v, b.v, geo)?;
        proj_rows(xq, &pin.rel_linear, s.states, geo)?;
        proj_rows(xq, &pin.sink, s.sink, geo)?;
        if let LayerSconv::Dynamic { k_proj, v_proj, .. } = pin.sconv {
            proj_rows(xk, &k_proj, s.dyn_k, geo)?;
            proj_rows(xv, &v_proj, s.dyn_v, geo)?;
        }
    }
    Ok(())
}

/// The rel logits of every row in ONE GEMM: `heads · nrow` clipped state rows against the
/// transposed `rel_proj` (per-element identical to a GEMM per row — the module header).
///
/// # Safety
/// `small.states` holds `nrow·heads·d_rel` and `small.logits` `nrow·heads·rel_extent` live f32.
unsafe fn rel_logits(pin: &InklingLayerPin, rows: &AttnRows, rd: &RelDims) -> Result<()> {
    // T17 both ends: the extent the caller derived from the layer KIND must be the row count the
    // placed projection actually has, or the gather reads past the weight.
    ensure!(
        rd.rel_extent == pin.rel_proj.o_dim,
        "rel extent {} against the placed projection's {} rows: the layer kind and the artifact \
         disagree about T17",
        rd.rel_extent,
        pin.rel_proj.o_dim
    );
    let s = rows.bufs.small;
    // SAFETY: the caller's contract.
    unsafe {
        launch_gemm_bf16(
            s.states,
            pin.rel_proj.packed,
            s.logits,
            rd.heads * rows.nrow,
            rd.rel_extent,
            rd.d_rel,
            NULL_STREAM,
        )
    }
}

/// One row between the projections and the output: the rel-bias gather at its position, the k/v
/// paths (advancing this cache layer's windows and appending at `pos` — BEFORE the attend), and the
/// GQA attend into `row.attn`. `io.call` is THIS row's call.
///
/// # Safety
/// [`attention_rows`]' contract; `row` holds this row's projected vectors.
unsafe fn attend_row(io: &LayerCall<'_>, row: RowBufs) -> Result<()> {
    let (sc, c, g) = (io.sc, io.call, io.dims);
    let (pos, n) = (c.step.pos, c.n);
    ensure!(
        n > 0 && pos + 1 >= n,
        "attend window {n} does not fit position {pos} — the caller decodes left-to-right"
    );
    let rd = &g.rel;
    // SAFETY: the caller's contract; `bias` is the scratch's `heads·n_ctx` f32.
    unsafe {
        launch_rel_bias_gather(
            row.small.logits,
            p(&sc.bias),
            pos,
            pos + 1 - n,
            n,
            rd.heads,
            rd.rel_extent,
            NULL_STREAM,
        )?;
        kv_paths(io, row)?;
    }
    let gio = GqaIo {
        q: row.q,
        kc: pc(&sc.kc[c.step.cache_layer]),
        vc: pc(&sc.vc[c.step.cache_layer]),
        bias: pc(&sc.bias),
        sink: row.small.sink,
        attn: row.attn,
        pos,
        n,
        ctx: g.ctx,
    };
    // SAFETY: every pointer is a live allocation sized for the geometry.
    unsafe { attend_gqa(&gio, &g.attn) }
}

/// `sigmoid(gate_proj(x)) · attn_out`, then `o_proj` (MOD:488–500), over `nrow` rows: the two
/// projections batched, the elementwise gate per row with the single-row kernel. `x` is the
/// LAYER INPUT (the normed Q input passed to `self_attn`) — the gate reads it.
///
/// # Safety
/// Every [`AttnRows`] buffer holds `nrow` live rows of its width; the pin's `attn_gate`/`o`
/// weights are live in whichever container the artifact stores them.
unsafe fn attn_output(pin: &InklingLayerPin, rows: &AttnRows, g: &LayerDims) -> Result<()> {
    let (qd, b) = (g.attn.heads * g.attn.head_dim, rows.bufs);
    let geo = |i_dim| Shape {
        i_dim,
        nrow: rows.nrow,
    };
    // SAFETY: the caller's contract.
    unsafe { proj_dense_rows(rows.inputs[0], &pin.attn_gate, b.gate, geo(g.hidden)) }?;
    for r in 0..rows.nrow {
        let row = rows.row(r, g);
        // SAFETY: row `r` of `attn`/`gate` is `qd` live f32.
        unsafe { launch_sigmoid_gate(row.attn, row.gate, qd, NULL_STREAM) }?;
    }
    // SAFETY: `attn` is `nrow·qd` f32, `out` is `nrow·hidden` f32; the agreement is checked.
    unsafe { proj_dense_rows(b.attn, &pin.o, b.out, geo(qd)) }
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

/// One k/v side's short-convolution form.
#[derive(Clone, Copy)]
enum SconvSide {
    /// Sliding: the self-contained `conv1d`, divisor `√(k+1)`.
    Static(*const f32),
    /// Full: `static_weight` plus the taps `attn_project` projected, divisor `√(2k+1)`.
    Dynamic(*const f32),
}

/// One k/v path's operands. `buf` holds the projection `attn_project` already wrote (the sconv
/// reads it as `current` and writes it as `out`, safe in place) and `dyn_w` the dynamic taps it
/// projected; `cache` is this cache layer's deinterleaved K or V.
struct KvPath {
    pub sconv: SconvSide,
    pub state: *mut f32,
    pub buf: *mut f32,
    pub cache: *mut f32,
    pub dyn_w: *mut f32,
    pub is_key: bool,
}

/// One k/v decode path after its projections: short conv (advancing `state`), norm (L2 clip for k,
/// weightless RMSNorm for v — T18), scatter into the cache at `pos`. `geo` is `(k_size, pos, ctx)`.
///
/// # Safety
/// Every pointer in `k` is a live scratch allocation sized by `geo`.
unsafe fn kv_path(
    k: &KvPath,
    d: &AttnDims,
    (k_size, pos, ctx): (usize, usize, usize),
) -> Result<()> {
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
            SconvSide::Dynamic(taps) => launch_sconv_dynamic(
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
            ),
        }?;
        if k.is_key {
            k_norm(k.buf, d)?;
        } else {
            v_norm(k.buf, d)?;
        }
        launch_kv_scatter(k.buf, k.cache, pos, d.head_dim, ctx, channels, NULL_STREAM)
    }
}

/// The two k/v paths of one row. A full layer's dynamic taps were projected from the SAME input its
/// linear projection read (`key_hidden_states`/`value_hidden_states`, MOD:524–526).
///
/// # Safety
/// The caller's attention contract; `row` holds this row's projected k/v and taps.
unsafe fn kv_paths(io: &LayerCall<'_>, row: RowBufs) -> Result<()> {
    let (pin, sc, c, g) = (io.pin, io.sc, io.call, io.dims);
    let (k_side, v_side) = match pin.sconv {
        LayerSconv::Static { k, v } => (SconvSide::Static(k), SconvSide::Static(v)),
        LayerSconv::Dynamic {
            k_static, v_static, ..
        } => (SconvSide::Dynamic(k_static), SconvSide::Dynamic(v_static)),
    };
    let geo = (g.k_size, c.step.pos, g.ctx);
    let cache = c.step.cache_layer;
    // SAFETY: the caller's contract; each pointer is a live scratch/pin allocation.
    unsafe {
        let kp = KvPath {
            sconv: k_side,
            state: p(&sc.sconv[cache][0]),
            buf: row.k,
            cache: p(&sc.kc[cache]),
            dyn_w: row.small.dyn_k,
            is_key: true,
        };
        kv_path(&kp, &g.attn, geo)?;
        let vp = KvPath {
            sconv: v_side,
            state: p(&sc.sconv[cache][1]),
            buf: row.v,
            cache: p(&sc.vc[cache]),
            dyn_w: row.small.dyn_v,
            is_key: false,
        };
        kv_path(&vp, &g.attn, geo)
    }
}
