//! One Glimmer decoder layer's launch chain — the code BOTH devices run.
//!
//! [`LayerWork`] names no device, no stream and owns no buffer: the caller hands it an
//! [`ActBufs`], resolves its own [`Handles`] from its own slab, and has already made its
//! device current. The primary engine (`super::forward`) calls it with device 0's buffers;
//! [`super::tail`] calls it with the secondary card's, under one `DeviceGuard` for the whole
//! suffix.
//!
//! **That is one copy of the arithmetic rather than two**, which is both `build.rs`'s jscpd
//! rule and the only way the two rungs can be relied on to launch the same kernels with the
//! same arguments. A drift here is not a rounding difference: it is fluent wrong text on one
//! rung only, and every gate that compares the two would be reading a difference the weights
//! did not cause.
//!
//! It lives in its own file because `forward.rs` was at its soft line cap when the tail
//! arrived, and because the chain is the one thing in this arm whose author is genuinely
//! shared: moving it into either caller would make the other one import its execution half.

use super::geometry::{qk_scales, window_of};
use super::pin::{GlimmerLayerPin, ProjPin};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::glimmer_config::GlimmerTextConfig;
use rivoli_backend::{
    NULL_STREAM, launch_gemm_bf16, launch_gemv_fp8, launch_gqa_attend,
    launch_rmsnorm_centered_single, launch_rmsnorm_weightless_batch, launch_rope_split_half,
    launch_sigmoid_gate, launch_swiglu, launch_vadd,
};

/// One projection applied to a single row: `out = w · x`, `w` being `[o_dim, i_dim]` in the
/// pin's own format — **the only place the layer loop looks inside a [`ProjPin`].**
///
/// The bf16 arm is a GEMM at `m = 1` rather than a GEMV because there is no bf16 GEMV in the
/// tree and adding one is arithmetic to price, not to assume. The fp8 arm is
/// [`launch_gemv_fp8`] at `nrow = 1` — the same f32-in/f32-out contract with the block scales
/// applied inside, and the launcher GLM's resident projections already ride. **Deliberately
/// NOT [`rivoli_backend::launch_gemv_fp8_bf16`]**: that one rounds its output to bf16 because
/// V4's reference does; Glimmer's reference keeps f32 activations end to end, and adding a
/// rounding the bf16 arm doesn't have would put arithmetic between the two rungs that the
/// paired-dNLL gate could not attribute to the weights. Both launchers enqueue on the default
/// stream — the same stream every `NULL_STREAM` launch in this file uses, so ordering is
/// unchanged.
///
/// **The secondary card's tail rides this same function**, which is why it is `pub(super)`:
/// a different bf16 kernel on the other rung would reduce in a different order and move every
/// logit bit.
///
/// The shape check is here rather than trusted: every caller below passes a buffer sized from
/// the config, and a projection whose `i_dim` disagrees with the activation it is handed
/// reads past the end of a live allocation and stays fluent.
///
/// # Safety
/// `x` is the projection's `i_dim` live f32, `out` its `o_dim` writable f32, the two do not
/// alias, and both outlive the next device join.
pub(super) unsafe fn proj(x: *const f32, w: &ProjPin, out: *mut f32, i_dim: usize) -> Result<()> {
    let want = match w {
        ProjPin::Bf16(w) => w.i_dim,
        ProjPin::Fp8(w) => w.i_dim,
    };
    ensure!(
        want == i_dim,
        "projection expects an activation of {want} but was handed {i_dim} — a shape mismatch \
         here reads past the end of a live buffer and produces fluent wrong text"
    );
    // SAFETY: the caller's contract, plus the `i_dim` agreement checked above.
    match w {
        ProjPin::Bf16(w) => unsafe {
            launch_gemm_bf16(x, w.packed, out, 1, w.o_dim, w.i_dim, NULL_STREAM)
        },
        ProjPin::Fp8(w) => unsafe {
            launch_gemv_fp8(x, w.packed, w.scale, w.o_dim, w.i_dim, w.block, 1, out)
        },
    }
}

/// The D2H prefix readback both devices' buffers offer.
///
/// One trait rather than two readers: the primary's `DeviceBuf` and the secondary's
/// `SecondaryBuf` differ only in WHICH device the copy comes from, and the length arithmetic
/// plus the f32 decode below is one fact written once — a second copy that disagreed would
/// return a short vector rather than an error, which is the defect jscpd reported against the
/// two readbacks that lived in `old:`.
pub(super) trait Readback {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()>;
}

impl Readback for crate::device::DeviceBuf {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()> {
        crate::device::DeviceBuf::copy_out_prefix(self, out, len)
    }
}

impl Readback for crate::secondary::SecondaryBuf {
    fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()> {
        crate::secondary::SecondaryBuf::copy_out_prefix(self, out, len)
    }
}

/// The first `n` f32 of a device buffer, on the host.
///
/// Shared by every readback this arm makes — the logits, the branch, and the tail's own copies
/// of both — because the `copy_out_prefix` length and the `read_f32` width are one fact
/// written twice, and a pair that disagreed would return a shorter vector rather than an
/// error.
pub(super) fn read_f32(b: &impl Readback, n: usize) -> Result<Vec<f32>> {
    let mut raw = Vec::new();
    b.copy_out_prefix(&mut raw, n * 4)?;
    Ok(rivoli_artifact::quant::read_f32(&raw))
}

/// One layer's twelve device handles, resolved from the pin ONCE per layer.
///
/// **This exists to make [`GlimmerPin::layer`](super::pin::GlimmerPin::layer)'s narrowest rule
/// structural.** That contract says in as many words: *do not launch from pointers captured
/// across a `layer()` call* — the fence it performs syncs kernels already enqueued and cannot
/// see a caller that captures layer `l`'s addresses, requests another layer, and only then
/// launches. `old:`'s first loop requested the pin three times per layer and launched from the
/// first request's pointers after the second and third, which was safe only because all three
/// asked for the SAME `l` and a repeat request takes the hit path. Safe by accident is the
/// state a prefetch turns into wrong text, so the request happens once and the handles are
/// passed down.
///
/// It also fixes a live measurement defect: the pin's `hits` counter is documented as the way
/// to tell a working partition from a thrashing one, and three requests per layer inflated it
/// threefold.
///
/// A copy of [`GlimmerLayerPin`] rather than a borrow, because holding the borrow would keep
/// `pin` mutably borrowed across every `&mut self` call in the layer body.
pub(super) struct Handles {
    input_ln: *const f32,
    post_attn_ln: *const f32,
    pre_ffn_ln: *const f32,
    post_ffn_ln: *const f32,
    q: ProjPin,
    k: ProjPin,
    v: ProjPin,
    o: ProjPin,
    attn_gate: ProjPin,
    mlp_gate: ProjPin,
    mlp_up: ProjPin,
    mlp_down: ProjPin,
}

impl Handles {
    pub(super) fn of(p: &GlimmerLayerPin) -> Self {
        Self {
            input_ln: p.input_ln,
            post_attn_ln: p.post_attn_ln,
            pre_ffn_ln: p.pre_ffn_ln,
            post_ffn_ln: p.post_ffn_ln,
            q: p.q,
            k: p.k,
            v: p.v,
            o: p.o,
            attn_gate: p.attn_gate,
            mlp_gate: p.mlp_gate,
            mlp_up: p.mlp_up,
            mlp_down: p.mlp_down,
        }
    }
}

/// Where in the model a launch is: which layer, and the absolute position of the token row.
///
/// **Two bare `usize` side by side that index different axes.** `layer(x, &h, l, pos)`
/// transposed still compiles, still addresses real memory, and produces fluent wrong text —
/// the KV slot would be derived from the layer id and the weights indexed by position. Named
/// fields move that mistake to the construction site, where it has a name. Same argument, and
/// the same shape, as `glm::forward`'s `Rows`.
///
/// CodeScene also reads it: `attention` and `layer` were 5-argument functions before this
/// (Excess Number of Function Arguments, 1.0 penalty). **A tuple parameter would have scored
/// the same green and fixed nothing** — `(usize, usize)` is exactly the transposition hazard
/// with a shorter spelling.
#[derive(Clone, Copy)]
pub(super) struct At {
    pub layer: usize,
    pub pos: usize,
}

/// The activation buffers one layer body reads and writes, all on the CALLER's device.
///
/// The x pointer is per-call (a decode row, or one row of a prefill chunk); the rest are the
/// caller's fixed working set. Bundled rather than threaded because a layer body would
/// otherwise carry eleven pointers through four signatures, and CodeScene's arity rule fires
/// at five whatever the pointers mean.
#[derive(Clone, Copy)]
pub(super) struct ActBufs {
    pub x: *mut f32,
    pub xn: *mut f32,
    pub br: *mut f32,
    pub q: *mut f32,
    pub attn: *mut f32,
    pub gate: *mut f32,
    pub mg: *mut f32,
    pub mu: *mut f32,
    pub mh: *mut f32,
    /// This layer's KV cache bases — the window's slot indexes inside them.
    pub kc: *mut f32,
    pub vc: *mut f32,
}

/// Assemble an [`ActBufs`] from a scratch owner plus one layer's cache pair.
///
/// The primary engine and the secondary tail own the eight fixed buffers as different types
/// (`DeviceBuf` / `SecondaryBuf`) with no trait between them, but the FIELD MAPPING into
/// [`ActBufs`] is one claim about the model: a transposed pair reads another buffer's contents
/// with no error and fluent wrong text. Two hand-written copies of it were the 176-token clone
/// jscpd caught 2026-12-04; the macro is the one site that names the order.
macro_rules! act_bufs {
    ($s:expr, $x:expr, $kc:expr, $vc:expr $(,)?) => {
        $crate::glimmer::layer::ActBufs {
            x: $x,
            xn: $s.xn.ptr() as *mut f32,
            br: $s.br.ptr() as *mut f32,
            q: $s.q.ptr() as *mut f32,
            attn: $s.attn.ptr() as *mut f32,
            gate: $s.gate.ptr() as *mut f32,
            mg: $s.mg.ptr() as *mut f32,
            mu: $s.mu.ptr() as *mut f32,
            mh: $s.mh.ptr() as *mut f32,
            kc: $kc,
            vc: $vc,
        }
    };
}

pub(super) use act_bufs;

/// One layer's pure launch chain: the scalars a layer body needs, resolved once per
/// (layer, position).
///
/// **This names no device and owns no buffer**, which is what lets the primary engine and the
/// secondary-card tail run the SAME code: each hands in its own [`ActBufs`] and its own
/// [`Handles`] with its device already current. The window's three fields are stored as
/// numbers rather than as a [`Window`](super::geometry::Window) because that type is
/// deliberately not `Copy` — deriving all three together is its contract, and holding one of
/// its values past its `window_of` call is exactly the drift it prevents.
pub(super) struct LayerWork {
    hidden: usize,
    inter: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    /// `head_dim^-0.5`, the softmax scale. Applies IN ADDITION to `qk_scale_factor`.
    attn_scale: f32,
    /// 1e-5 — the two pre-norms, the weightless QK-norm, the embedding norm, the final norm.
    eps_pre: f32,
    /// 1e-8 — the two POST norms, and nothing else. Three orders of magnitude from `eps_pre`,
    /// assigned by position rather than by name.
    eps_post: f32,
    /// [`qk_scales`]'s pair: `qk_scale_factor` on Q, 1.0 on K.
    qk_q: f32,
    qk_k: f32,
    /// Whether this layer rotates, from `layer_rope_theta != 0` — the boolean that field
    /// really is. The first-party code builds ONE table from `rope_parameters.rope_theta` and
    /// passes it or `None`, so a port that builds 52 tables is doing arithmetic nobody asked
    /// for.
    rotated: bool,
    /// `rope_parameters.rope_theta`, which the launcher's kernarg carries as `f64` — narrowing
    /// it here would rotate every layer at a base the first-party table never used.
    rope_theta: f64,
    win: usize,
    ring_cap: usize,
    slot: usize,
}

impl LayerWork {
    /// Layer `at.layer`'s scalars at absolute position `at.pos`.
    ///
    /// **`layer_types[l]`, never `l % 4 == 3`.** The `[s,s,s,full]` period is a fact about
    /// this checkpoint and not a rule about the architecture, so a loop that computes it is
    /// right until the first checkpoint whose pattern differs — and wrong fluently when one
    /// does.
    pub(super) fn of(cfg: &GlimmerTextConfig, n_ctx: usize, at: At) -> Result<Self> {
        let kind = *cfg
            .layer_types
            .get(at.layer)
            .with_context(|| format!("layer {} is past this model's layer_types", at.layer))?;
        let w = window_of(kind, cfg.sliding_window, n_ctx, at.pos)?;
        let s = qk_scales(cfg.qk_scale_factor as f32);
        Ok(Self {
            hidden: cfg.hidden,
            inter: cfg.inter,
            hq: cfg.n_heads,
            hkv: cfg.num_key_value_heads,
            hd: cfg.head_dim,
            attn_scale: (cfg.head_dim as f64).powf(-0.5) as f32,
            eps_pre: cfg.rms_norm_eps as f32,
            eps_post: cfg.post_norm_eps as f32,
            qk_q: s.q,
            qk_k: s.k,
            rotated: cfg.layer_rope_theta.get(at.layer).copied().unwrap_or(0.0) != 0.0,
            rope_theta: cfg.rope_parameters.rope_theta,
            win: w.win,
            ring_cap: w.ring_cap,
            slot: w.slot,
        })
    }

    /// One decoder layer: sandwich norms around an attention block and an MLP.
    pub(super) fn layer(&self, b: &ActBufs, h: &Handles, pos: usize) -> Result<()> {
        self.attend_block(b, h, pos)?;
        self.ffn_block(b, h)
    }

    /// Norm, attention, post-norm and residual add — the first half, so a caller that stamps
    /// phases can put its clock between the halves.
    pub(super) fn attend_block(&self, b: &ActBufs, h: &Handles, pos: usize) -> Result<()> {
        // SAFETY: every pointer in `h` is live in the caller's slab and stays at its address
        // for as long as that slab holds this layer — which is the whole of this call, per
        // `Handles`' doc.
        unsafe { self.pre_norm(b, b.x, h.input_ln)? };
        self.attention(b, h, pos)?;
        // SAFETY: as above.
        unsafe { self.branch_add(b, b.x, h.post_attn_ln) }
    }

    /// The second half: pre-FFN norm, MLP, post-norm and residual add.
    pub(super) fn ffn_block(&self, b: &ActBufs, h: &Handles) -> Result<()> {
        // SAFETY: as `attend_block`.
        unsafe { self.pre_norm(b, b.x, h.pre_ffn_ln)? };
        self.mlp(b, h)?;
        // SAFETY: as above.
        unsafe { self.branch_add(b, b.x, h.post_ffn_ln) }
    }

    /// The attention block at absolute position `pos`, reading `xn` and leaving the gated,
    /// projected output in `br`.
    ///
    /// Order is **norm → scale → rope → cache → attend**, so the cache holds post-QK-norm,
    /// post-RoPE keys. Each projection writes where its result is consumed: `k` and `v` go
    /// STRAIGHT into their cache slot, so the norm and the rotation run in place on the cache
    /// and no copy exists to get wrong.
    fn attention(&self, b: &ActBufs, h: &Handles, pos: usize) -> Result<()> {
        let (qd, kvd) = (self.hq * self.hd, self.hkv * self.hd);
        let xn = b.xn as *const f32;
        // SAFETY: `slot` is inside this layer's cache by `window_of`'s construction, which is
        // also what sized the allocation.
        let kslot = unsafe { b.kc.add(self.slot * kvd) };
        // SAFETY: as above.
        let vslot = unsafe { b.vc.add(self.slot * kvd) };
        // SAFETY: `xn` is `hidden` live f32 written by this layer's pre-norm; each destination
        // is its projection's `o_dim` f32 inside a live allocation — `q` its own buffer,
        // `k`/`v` one `hkv·hd` slot of a cache with at least `slot+1` slots. None aliases `xn`
        // or another. All outlive the caller's join.
        unsafe {
            proj(xn, &h.q, b.q, self.hidden)?;
            proj(xn, &h.k, kslot, self.hidden)?;
            proj(xn, &h.v, vslot, self.hidden)?;
            // **The 3.87 is Q's alone**, and it arrives here by NAME — see `qk_scales`, which
            // also records what a swap actually costs (nothing: only the product enters the
            // score). What is NOT free is dropping or doubling the factor.
            launch_rmsnorm_weightless_batch(
                b.q,
                self.hq,
                self.hd,
                self.eps_pre,
                self.qk_q,
                NULL_STREAM,
            )?;
            launch_rmsnorm_weightless_batch(
                kslot,
                self.hkv,
                self.hd,
                self.eps_pre,
                self.qk_k,
                NULL_STREAM,
            )?;
            // NoPE: the full-attention layers carry no rotation at all. `rotated` is the
            // boolean `layer_rope_theta` really is; the base comes from the ONE
            // `rope_parameters` table.
            if self.rotated {
                let theta = self.rope_theta;
                launch_rope_split_half(b.q, self.hq, self.hd, self.hd, pos, theta)?;
                launch_rope_split_half(kslot, self.hkv, self.hd, self.hd, pos, theta)?;
            }
            launch_gqa_attend(
                b.q,
                b.kc,
                b.vc,
                self.hq,
                self.hkv,
                self.hd,
                1,
                pos,
                self.win,
                self.ring_cap,
                self.attn_scale,
                b.attn,
                NULL_STREAM,
            )?;
            // **The gate reads the layer input, not the attend output.** `attn_gate` consumes
            // `xn`; a gate built from `attn` has the right shapes, the right tensor and the
            // wrong model.
            proj(xn, &h.attn_gate, b.gate, self.hidden)?;
            launch_sigmoid_gate(b.attn, b.gate, qd, NULL_STREAM)?;
            proj(b.attn, &h.o, b.br, qd)
        }
    }

    /// A sandwich norm's PRE half: `xn = centered_norm(x, w, eps_pre)`, leaving the residual
    /// stream untouched for the add that closes the block.
    ///
    /// # Safety
    /// `w` is `hidden` live f32 and stays valid until the caller's slab releases this layer.
    unsafe fn pre_norm(&self, b: &ActBufs, x: *mut f32, w: *const f32) -> Result<()> {
        // SAFETY: `x` is `hidden` live f32 and `xn` is the caller's own; `w` is the caller's
        // obligation.
        unsafe {
            launch_rmsnorm_centered_single(x, w, self.hidden, self.eps_pre, b.xn, NULL_STREAM)
        }
    }

    /// A sandwich norm's POST half: `br = centered_norm(br, w, eps_post); x += br`.
    ///
    /// **This is the shape of the whole trap.** The norm runs on the BRANCH, before the
    /// residual add — not on the sum, and not on the stream. One function rather than two
    /// copies because the attention block and the MLP close identically, and two copies of
    /// "which operand does the post-norm take" is the pair that can drift with only one of
    /// them wrong.
    ///
    /// `eps_post` is 1e-8 against `eps_pre`'s 1e-5, and the assignment is by POSITION: both
    /// halves take it from the field rather than from a parameter, so no call site can pass
    /// the other.
    ///
    /// # Safety
    /// `w` is `hidden` live f32 and stays valid until the caller's slab releases this layer.
    unsafe fn branch_add(&self, b: &ActBufs, x: *mut f32, w: *const f32) -> Result<()> {
        // SAFETY: `br` and `x` are each `hidden` f32 the caller owns; the centered norm's own
        // contract permits `y` aliasing `x`, which is what makes the in-place form legal.
        unsafe {
            launch_rmsnorm_centered_single(
                b.br as *const f32,
                w,
                self.hidden,
                self.eps_post,
                b.br,
                NULL_STREAM,
            )?;
            launch_vadd(x, b.br as *const f32, self.hidden)
        }
    }

    /// The MLP: `down(silu(gate(xn)) · up(xn))`, leaving its output in `br` for the post-norm.
    fn mlp(&self, b: &ActBufs, h: &Handles) -> Result<()> {
        let xn = b.xn as *const f32;
        let (hidden, inter) = (self.hidden, self.inter);
        // SAFETY: `xn` is `hidden` live f32 from the pre-norm; `mg`/`mu`/`mh` are each `inter`
        // and `br` is `hidden`, all owned by the caller. `swiglu` writes `mh`, which aliases
        // neither of its operands. The three weights are live until the caller's slab releases
        // this layer.
        unsafe {
            proj(xn, &h.mlp_gate, b.mg, hidden)?;
            proj(xn, &h.mlp_up, b.mu, hidden)?;
            launch_swiglu(
                b.mg as *const f32,
                b.mu as *const f32,
                inter,
                b.mh,
                NULL_STREAM,
            )?;
            proj(b.mh as *const f32, &h.mlp_down, b.br, inter)
        }
    }
}

/// `pick`'s two words, checked. Shared by the primary's head and the secondary tail's.
///
/// **The VALUE is the fault detector, and the index is not.** `argmax_reduce` initialises its
/// index to 0 and only ever assigns one of its two candidate indices, so the result is always
/// in `[0, n)` — an all-NaN logit vector returns index 0 with no complaint. `old:` read
/// `ensure!(idx >= 0, "argmax found no finite logit")` for one commit, which is a branch that
/// cannot be taken carrying the message of one that matters: it deleted the ONLY
/// post-final-layer fault detector this model has, one launch after `logit_softcap`
/// deliberately passes non-finite values through to preserve it.
pub(super) fn check_pick(out: &[u8], vocab: usize) -> Result<u32> {
    ensure!(
        out.len() >= 8,
        "the argmax readback was {} bytes, expected 8",
        out.len()
    );
    let idx = i32::from_le_bytes([out[0], out[1], out[2], out[3]]);
    let val = f32::from_le_bytes([out[4], out[5], out[6], out[7]]);
    debug_assert!(idx >= 0, "argmax returned {idx}");
    ensure!(
        val.is_finite(),
        "the head produced a non-finite winning logit ({val}) at token index {idx} — \
         every candidate was NaN or Inf, and an argmax over those picks index 0 silently"
    );
    ensure!(
        (idx as usize) < vocab,
        "argmax returned {idx}, past the vocabulary of {vocab}"
    );
    Ok(idx as u32)
}
