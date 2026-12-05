//! Option 2 for Muse Glimmer: `lm_head` plus a CONTIGUOUS suffix of layers, pinned on a
//! secondary discrete GPU.
//!
//! A dense model is the case Option 2 was designed for. Every weight is read every token, so
//! the resident fraction *is* the tok/s (P6), and a card with ~7.4 GiB usable can hold the
//! 2.69 GB head plus several whole layers and their KV caches — memory the primary then spends
//! on pinning MORE of the layers it keeps. The suffix is contiguous by construction
//! ([`rivoli_core::secondary::plan_tail`] takes a prefix of the reversed layer list), and that
//! is what bounds the transfer cost: one hidden-state peer copy per token in, one 8-byte
//! argmax out, no matter how many layers moved.
//!
//! # What this module owns, and what it deliberately does NOT
//!
//! It owns the PLACEMENT decision (`plan`), the primary's adjusted [`Floor`]
//! (`primary_floor`), and the secondary device's whole state: the tail layers' weight slab,
//! their KV caches, the activation scratch, and the head. It owns NO layer arithmetic —
//! [`LayerWork`](super::layer::LayerWork) is the one launch chain, and the tail enters it
//! with its own device current and its own buffers. A second copy of that chain is both the
//! jscpd clone this file exists to avoid and the only way the two rungs could drift in launch
//! order or argument, which would be fluent wrong text on one rung only.
//!
//! # The accounting, because the card is not the primary's to overrun
//!
//! `plan_tail` is charged for the head's WEIGHTS, for the head's scratch **and** for the
//! tail's own activation scratch, and each layer unit it is handed is that layer's weights
//! plus its KV cache. So the returned plan's `secondary_bytes` covers every allocation this
//! module then makes, with `SECONDARY_HEADROOM` still free on the card. The one thing the
//! charge does not itemise is the 256-byte alignment each placement rounds up to — at most 255
//! bytes per placement, ~20 placements per fp8 layer — which the head charge's
//! [`SecondaryHead::scratch_bytes`] slack covers with three orders of magnitude to spare.

use std::num::NonZeroU64;

use super::geometry::{
    PIN_SLACK, PREFILL_CHUNK, ProjFmt, check_footprint_inputs, global_bytes, layer_bytes,
    scratch_bytes, slots_of,
};
use super::layer::{ActBufs, At, Handles, LayerWork, act_bufs, check_pick, proj, read_f32};
use super::pin::{GlimmerLayerPin, ProjPin};
use super::place::{self, Schema};
use crate::resident::Bf16Weight;
use crate::secondary::{
    PeerStage, SecondaryBuf, SecondaryHead, SecondaryTier, budget_of, probe_secondary,
};
use anyhow::{Context, Result, anyhow, ensure};
use rivoli_artifact::format::Safetensors;
use rivoli_artifact::glimmer_config::GlimmerTextConfig;
use rivoli_backend::{
    DeviceGuard, DeviceId, DeviceInfo, NULL_STREAM, device_sync_on, launch_argmax,
    launch_logit_softcap, launch_rmsnorm_single,
};
use rivoli_core::residency::{Bytes, Floor, Unit, UnitId};
use rivoli_core::secondary::{HeadCharge, TailPlan, plan_tail};

/// One argmax result: an `i32` index followed by an `f32` value.
const PICK_BYTES: usize = 8;

/// Slack over each slab's exact byte sum, for the 256-byte boundary every placement starts on.
///
/// A slab sized to the exact sum is short by up to 255 bytes per placement (four norms plus
/// eight projections, or twenty tensor placements on an fp8 artifact, per layer). The plan's
/// head charge carries 4 MiB of the same slack, so sizing these generously here cannot
/// over-commit the card — it is memory the planner already reserved.
const ALIGN_SLACK: usize = 1 << 20;

/// Where a batch of tail rows starts and how many it carries.
///
/// Two bare `usize` side by side that index different axes — the absolute position of the
/// first row and the row count — which is the same transposition hazard
/// [`At`](super::layer::At) names, and the same fix.
#[derive(Clone, Copy)]
pub(super) struct Chunk {
    pub base: usize,
    pub rows: usize,
}

/// What Option 2 decided: the core planner's [`TailPlan`], the first layer the PRIMARY still
/// owns, and the device the plan was made against.
///
/// **`split == n_layers` with an empty plan is the single-GPU answer**, and it is the same
/// value whether `secondary_gpu` was `false`, no second card was found, or the head did not
/// fit. One shape for all three means the primary-only path has no branch that can be
/// forgotten.
pub(super) struct Offload {
    plan: TailPlan,
    split: usize,
    n_ctx: usize,
    dev: Option<DeviceInfo>,
}

impl Offload {
    /// Nothing offloaded — the single-GPU answer.
    pub(super) fn primary(n_layers: usize, n_ctx: usize) -> Self {
        Self {
            plan: TailPlan::empty(),
            split: n_layers,
            n_ctx,
            dev: None,
        }
    }

    /// Whether `lm_head` and the final norm live on the secondary card.
    pub(super) fn offloads_head(&self) -> bool {
        self.plan.offload_head
    }

    /// Layers `0..split()` are the primary's; `split()..n_layers` are the tail's.
    pub(super) fn split(&self) -> usize {
        self.split
    }
}

/// Ask the secondary GPU how much of the model it can take.
///
/// The layer units handed to the planner are **weights plus that layer's KV cache**: the cache
/// is memory the card must have too, and a plan charged only for weights would over-commit it
/// by the whole tail's cache. The head charge adds the tail's own activation scratch on top of
/// what [`SecondaryHead`] would need, for the same reason.
pub(super) fn plan(cfg: &GlimmerTextConfig, n_ctx: usize, fmt: ProjFmt) -> Result<Offload> {
    let Some(dev) = probe_secondary() else {
        return Ok(Offload::primary(cfg.n_layers, n_ctx));
    };
    let layer = layer_bytes(cfg, fmt)?;
    // Highest layer first, because a PREFIX of this list is a contiguous suffix in forward
    // order — the planner's input convention, argued in `rivoli_core::secondary`.
    let mut units = Vec::with_capacity(cfg.n_layers);
    for l in (0..cfg.n_layers).rev() {
        let bytes = layer + layer_kv_bytes(cfg, l, n_ctx)?;
        let bytes = NonZeroU64::new(bytes as u64)
            .ok_or_else(|| anyhow!("a Glimmer layer computes to 0 bytes"))?;
        units.push(Unit {
            id: UnitId(u32::try_from(l).unwrap_or(u32::MAX)),
            bytes,
        });
    }
    let head_scratch = SecondaryHead::scratch_bytes(cfg.hidden, cfg.vocab);
    let charge = HeadCharge {
        weight_bytes: Bytes(head_bytes(cfg) as u64),
        scratch_bytes: Bytes((tail_scratch_bytes(cfg, n_ctx)? + head_scratch) as u64),
    };
    let plan = plan_tail(budget_of(&dev), charge, &units);
    if !plan.offload_head {
        return Ok(Offload::primary(cfg.n_layers, n_ctx));
    }
    let split = cfg.n_layers - plan.tail_layers.len();
    tracing::info!(
        "secondary GPU {} ({}): lm_head + final norm + {} contiguous tail layers [{}..{}) \
         offloaded, freeing {:.2} GiB of primary GTT",
        dev.id.0,
        dev.arch,
        plan.tail_layers.len(),
        split,
        cfg.n_layers,
        plan.primary_freed.0 as f64 / (1u64 << 30) as f64,
    );
    Ok(Offload {
        plan,
        split,
        n_ctx,
        dev: Some(dev),
    })
}

/// The primary's [`Floor`] for this run: what it must hold before a single layer is resident.
///
/// **This replaces [`super::geometry::floor_of`] rather than wrapping it**, because the floor
/// is the one place Option 2's saving becomes spendable: the head's weight bytes leave
/// `always_resident`, and the tail layers' KV bytes leave `kv_at_max_ctx`, so `partition` sees
/// exactly the memory the card took over. With nothing offloaded the two are equal field for
/// field — `slot_bytes` starts at zero and the caller adds the slot charge when it needs one.
pub(super) fn primary_floor(cfg: &GlimmerTextConfig, n_ctx: usize, off: &Offload) -> Result<Floor> {
    check_footprint_inputs(cfg, n_ctx)?;
    let mut kv = 0usize;
    for l in 0..off.split() {
        kv += layer_kv_bytes(cfg, l, n_ctx)?;
    }
    Ok(Floor {
        always_resident: Bytes((global_bytes_for(cfg, off) + PIN_SLACK) as u64),
        kv_at_max_ctx: Bytes(kv as u64),
        scratch: Bytes(scratch_bytes(cfg, n_ctx)? as u64),
        slot_bytes: Bytes(0),
    })
}

/// [`global_bytes`] less whatever the secondary card took. The embedding always stays.
pub(super) fn global_bytes_for(cfg: &GlimmerTextConfig, off: &Offload) -> usize {
    global_bytes(cfg)
        - if off.offloads_head() {
            head_bytes(cfg)
        } else {
            0
        }
}

/// `lm_head` plus the final norm, in bytes — the part of [`global_bytes`] that can move.
fn head_bytes(cfg: &GlimmerTextConfig) -> usize {
    cfg.vocab * cfg.hidden * 2 + cfg.hidden * 4
}

/// One layer's K and V together, at `n_ctx` — the charge the planner's unit adds to the layer's
/// weights, and the bytes [`build`] then allocates half of per buffer.
fn layer_kv_bytes(cfg: &GlimmerTextConfig, l: usize, n_ctx: usize) -> Result<usize> {
    let kind = *cfg
        .layer_types
        .get(l)
        .with_context(|| format!("layer {l} is past this model's layer_types"))?;
    let slots = slots_of(kind, cfg.sliding_window, n_ctx)?;
    Ok(2 * slots * cfg.num_key_value_heads * cfg.head_dim * 4)
}

/// The tail's activation scratch, in bytes: one residual row per prefill position plus the
/// per-layer working set and the head's logits.
///
/// Every buffer here is allocated in [`build`] and none is shared with the primary — the two
/// devices have separate memories, which is the whole reason this is a charge the planner is
/// told about rather than a saving it gets to assume.
fn tail_scratch_bytes(cfg: &GlimmerTextConfig, n_ctx: usize) -> Result<usize> {
    let rows = PREFILL_CHUNK.min(n_ctx);
    let elems = rows * cfg.hidden // `xs`: one residual row per prefill position
        + 2 * cfg.hidden // `xn`, `br`
        + 3 * cfg.n_heads * cfg.head_dim // `q`, `attn`, `gate`
        + 3 * cfg.inter // `mg`, `mu`, `mh`
        + cfg.vocab // the head's logits
        + 2; // `pick`: one i32 and one f32
    elems
        .checked_mul(4)
        .context("the tail activation footprint overflows a usize")
}

/// Build the secondary device's state, or `None` when nothing was offloaded.
pub(super) fn build(
    st: &Safetensors,
    cfg: &GlimmerTextConfig,
    fmt: ProjFmt,
    off: &Offload,
) -> Result<Option<GlimmerTail>> {
    let Some(info) = off.dev.as_ref() else {
        return Ok(None);
    };
    if !off.offloads_head() {
        return Ok(None);
    }
    let dev = info.id;
    let n_ctx = off.n_ctx;
    let split = off.split();
    let schema = Schema { cfg, fmt };

    // The head's two tensors, through the SAME checked placers the primary's prefix goes
    // through — same shapes, same refusals, one author.
    let mut head_tier = SecondaryTier::new(dev, head_bytes(cfg) + ALIGN_SLACK)?;
    let final_norm = place::place_norm(
        &mut head_tier,
        st,
        cfg.hidden,
        "model.language_model.norm.weight",
    )?;
    let head = place::place_global(&mut head_tier, st, cfg, "lm_head.weight")?;

    let placed = place_tail_layers(dev, st, schema, off)?;

    let (hidden, vocab) = (cfg.hidden, cfg.vocab);
    let qd = cfg.n_heads * cfg.head_dim;
    Ok(Some(GlimmerTail {
        dev,
        _layers_tier: placed.tier,
        layers: placed.layers,
        kc: placed.kc,
        vc: placed.vc,
        xs: SecondaryBuf::new(dev, PREFILL_CHUNK.min(n_ctx) * hidden * 4)?,
        stage: PeerStage::new(PREFILL_CHUNK.min(n_ctx) * hidden * 4)?,
        xn: SecondaryBuf::new(dev, hidden * 4)?,
        br: SecondaryBuf::new(dev, hidden * 4)?,
        q: SecondaryBuf::new(dev, qd * 4)?,
        attn: SecondaryBuf::new(dev, qd * 4)?,
        gate: SecondaryBuf::new(dev, qd * 4)?,
        mg: SecondaryBuf::new(dev, cfg.inter * 4)?,
        mu: SecondaryBuf::new(dev, cfg.inter * 4)?,
        mh: SecondaryBuf::new(dev, cfg.inter * 4)?,
        _head_tier: head_tier,
        final_norm,
        head,
        logits: SecondaryBuf::new(dev, vocab * 4)?,
        pick: SecondaryBuf::new(dev, PICK_BYTES)?,
        pick_host: Vec::with_capacity(PICK_BYTES),
        n_ctx,
        split,
        n_layers: cfg.n_layers,
        hidden,
        vocab,
        eps: cfg.rms_norm_eps as f32,
        softcap: (
            cfg.output_multiplier as f32,
            cfg.final_logit_softcapping as f32,
        ),
        sampled: false,
        last: 0,
    }))
}

/// Placed tail layers and their per-layer K/V caches on the secondary GPU.
struct PlacedTail {
    tier: SecondaryTier,
    layers: Vec<GlimmerLayerPin>,
    kc: Vec<SecondaryBuf>,
    vc: Vec<SecondaryBuf>,
}

/// The tail's weight slab and its per-layer KV caches, on `dev`.
///
/// The slab sizes from the locked layers' weights alone; each KV half is charged from the same
/// per-layer unit the planner used — weights plus K and V TOGETHER — so the allocation and the
/// charge stay one number.
fn place_tail_layers(
    dev: DeviceId,
    st: &Safetensors,
    schema: Schema<'_>,
    off: &Offload,
) -> Result<PlacedTail> {
    let (cfg, fmt) = (schema.cfg, schema.fmt);
    let split = off.split();
    let tail_len = cfg.n_layers - split;
    let mut tier = SecondaryTier::new(dev, tail_len * layer_bytes(cfg, fmt)? + ALIGN_SLACK)?;
    let mut layers = Vec::with_capacity(tail_len);
    let mut kc = Vec::with_capacity(tail_len);
    let mut vc = Vec::with_capacity(tail_len);
    for l in split..cfg.n_layers {
        layers.push(place::place_layer(&mut tier, st, schema, l)?);
        let half = layer_kv_bytes(cfg, l, off.n_ctx)? / 2;
        kc.push(SecondaryBuf::new(dev, half)?);
        vc.push(SecondaryBuf::new(dev, half)?);
    }
    Ok(PlacedTail {
        tier,
        layers,
        kc,
        vc,
    })
}

/// The offloaded suffix and the logit head, resident on the secondary device.
///
/// Every buffer here lives on [`Self::dev`] and every launch this type issues runs with that
/// device current — the [`DeviceGuard`] in [`Self::decode`]/[`Self::prefill`] is entered once
/// per call and covers the whole suffix plus the head, so a token costs ONE device switch, one
/// peer copy in and one 8-byte read back.
pub(super) struct GlimmerTail {
    dev: DeviceId,
    /// Owns the tail layers' weight bytes; `layers` points into it, so it is never read.
    #[allow(dead_code)] // RAII owner of the slab every `layers` pointer points into.
    _layers_tier: SecondaryTier,
    /// Layers `split..n_layers`, indexed by `l - split`.
    layers: Vec<GlimmerLayerPin>,
    kc: Vec<SecondaryBuf>,
    vc: Vec<SecondaryBuf>,
    /// One residual row per prefill position — the decode path's single row is row 0.
    xs: SecondaryBuf,
    /// The pinned bounce buffer `xs` is filled through — one transfer per token, so the
    /// arena is allocated with the tail rather than per call (see [`PeerStage`]).
    stage: PeerStage,
    xn: SecondaryBuf,
    br: SecondaryBuf,
    q: SecondaryBuf,
    attn: SecondaryBuf,
    gate: SecondaryBuf,
    mg: SecondaryBuf,
    mu: SecondaryBuf,
    mh: SecondaryBuf,
    /// Owns the final norm and `lm_head`; both pointers below point into it.
    #[allow(dead_code)] // RAII owner of the slab `final_norm` and `head` point into.
    _head_tier: SecondaryTier,
    final_norm: *const f32,
    head: Bf16Weight,
    logits: SecondaryBuf,
    pick: SecondaryBuf,
    pick_host: Vec<u8>,
    n_ctx: usize,
    split: usize,
    n_layers: usize,
    hidden: usize,
    vocab: usize,
    /// The final norm's epsilon — `rms_norm_eps`, the plain form, as on the primary.
    eps: f32,
    /// `(output_multiplier, final_logit_softcapping)` — the same pair the primary applies, and
    /// argmax-invariant, which is why only a logit-space gate can see it.
    softcap: (f32, f32),
    sampled: bool,
    last: u32,
}

impl GlimmerTail {
    /// How many prefill rows [`Self::xs`] holds.
    fn rows(&self) -> usize {
        PREFILL_CHUNK.min(self.n_ctx)
    }

    /// The activation buffers one row of layer `l` writes.
    fn bufs(&self, row: usize, l: usize) -> ActBufs {
        let i = l - self.split;
        // SAFETY: `row` is inside [`Self::rows`] for every caller (a decode is row 0, a
        // prefill its own rows), and `i` indexes this tail's own caches.
        let x = unsafe { (self.xs.ptr() as *mut f32).add(row * self.hidden) };
        act_bufs!(
            self,
            x,
            self.kc[i].ptr() as *mut f32,
            self.vc[i].ptr() as *mut f32
        )
    }

    /// Row `row` of `xs`, as the head reads it.
    fn row_ptr(&self, row: usize) -> *const f32 {
        // SAFETY: `row` is inside [`Self::rows`] for every caller.
        unsafe { (self.xs.ptr() as *const f32).add(row * self.hidden) }
    }

    /// Copy `chunk`'s hidden rows from the primary into `xs`.
    ///
    /// **This transfer is the whole primary→secondary traffic of a token.** For a decode it is
    /// `hidden · 4` bytes — 26 KB at this model's 6656 — and it rides the pinned [`PeerStage`]
    /// rather than `hipMemcpyPeer`, whose cold-pair wake-up measured 1.5–10 ms. The stage's
    /// blocking D2H drains the primary's null stream, so "the primary has enqueued it" is
    /// enough.
    fn pull(&mut self, chunk: Chunk, src: *const f32) -> Result<()> {
        ensure!(
            chunk.rows <= self.rows(),
            "a tail chunk of {} rows is past the {} this tail was sized for",
            chunk.rows,
            self.rows()
        );
        let bytes = chunk.rows * self.hidden * 4;
        // SAFETY: `src` is `chunk.rows · hidden` live f32 on the primary — the engine's `x` for
        // a decode, the head of its `xs` for a prefill — and `bytes` is inside `xs`.
        unsafe {
            self.stage
                .primary_to_secondary(&mut self.xs, src.cast(), bytes)
        }
    }

    /// Run layers `split..n_layers` over `chunk`, layer-major.
    ///
    /// **The caller has already made [`Self::dev`] current**; that is what keeps the whole
    /// suffix under one [`DeviceGuard`]. Layer-major rather than row-major for the primary's
    /// own reason: layer `l`'s cache must hold every row of the chunk before layer `l+1` reads
    /// it, and nothing here reorders the arithmetic — the launches and their arguments are the
    /// primary's, in the primary's order.
    fn run(&self, cfg: &GlimmerTextConfig, chunk: Chunk) -> Result<()> {
        for l in self.split..self.n_layers {
            let h = Handles::of(&self.layers[l - self.split]);
            for i in 0..chunk.rows {
                let pos = chunk.base + i;
                let work = LayerWork::of(cfg, self.n_ctx, At { layer: l, pos })?;
                let b = self.bufs(i, l);
                work.layer(&b, &h, pos)?;
            }
        }
        Ok(())
    }

    /// One token's suffix AND its head: pull the hidden state in, run the tail, sample there.
    ///
    /// Returns the token this device chose; [`Self::token`] hands the same value to the
    /// engine's sampler seam.
    pub(super) fn decode(
        &mut self,
        cfg: &GlimmerTextConfig,
        pos: usize,
        src: *const f32,
    ) -> Result<u32> {
        let chunk = Chunk { base: pos, rows: 1 };
        let r = self.pull(chunk, src).and_then(|()| {
            let _guard = DeviceGuard::enter(self.dev)?;
            self.run(cfg, chunk)?;
            self.sample_row(0)
        });
        self.finish(r)?;
        self.token()
    }

    /// A prefill chunk's suffix: pull every row in, run the layers, stop before the head — the
    /// caller samples the last row with [`Self::sample_row`].
    pub(super) fn prefill(
        &mut self,
        cfg: &GlimmerTextConfig,
        chunk: Chunk,
        src: *const f32,
    ) -> Result<()> {
        let r = self.pull(chunk, src).and_then(|()| {
            let _guard = DeviceGuard::enter(self.dev)?;
            self.run(cfg, chunk)
        });
        self.finish(r)
    }

    /// Final norm, head, softcap, argmax on row `row` of `xs` — the primary's `sample` chain,
    /// on the other device and with no peer copy of its own.
    ///
    /// **The D2H of `pick` is the join**: a blocking copy on a null stream, so every launch
    /// before it on this device has retired by the time the token is returned.
    pub(super) fn sample_row(&mut self, row: usize) -> Result<()> {
        let _guard = DeviceGuard::enter(self.dev)?;
        let x = self.row_ptr(row);
        let xn = self.xn.ptr() as *mut f32;
        let logits = self.logits.ptr() as *mut f32;
        let pick = self.pick.ptr() as *mut u8;
        let (hidden, vocab) = (self.hidden, self.vocab);
        let (mult, cap) = self.softcap;
        // SAFETY: `x` is row `row` of `xs`, `hidden` live f32 written by the tail's last layer;
        // `xn` and `logits` are this tail's own buffers; `pick` owns 8 bytes, an i32 at +0 and
        // an f32 at +4. None of the three aliases another.
        unsafe {
            launch_rmsnorm_single(x, self.final_norm, hidden, self.eps, xn)?;
            // The head stays bf16 in both artifact formats, exactly as on the primary, and it
            // rides the SAME projection helper — a different bf16 kernel reduces in a
            // different order and would move every logit bit.
            proj(xn, &ProjPin::Bf16(self.head), logits, hidden)?;
            launch_logit_softcap(logits, vocab, mult, cap, NULL_STREAM)?;
            launch_argmax(logits, vocab, pick.cast::<i32>(), pick.add(4).cast::<f32>())?;
        }
        self.pick.copy_out_prefix(&mut self.pick_host, PICK_BYTES)?;
        self.last = check_pick(&self.pick_host, vocab)?;
        self.sampled = true;
        Ok(())
    }

    /// The token the last sample chose.
    pub(super) fn token(&self) -> Result<u32> {
        ensure!(
            self.sampled,
            "no token yet: the tail's head has not run on this engine"
        );
        Ok(self.last)
    }

    /// The last sample's logits, post-softcap, `vocab` long — what `--ppl` scores.
    pub(super) fn logits(&self) -> Result<Vec<f32>> {
        ensure!(
            self.sampled,
            "no logits yet: `sample` has not run on this engine, so the tail's buffer holds \
             whatever `hipMalloc` returned"
        );
        read_f32(&self.logits, self.vocab)
    }

    /// The branch buffer as the last tail layer left it — its post-FFN norm output, `hidden`
    /// long, before the residual add.
    pub(super) fn branch(&self) -> Result<Vec<f32>> {
        ensure!(
            self.sampled,
            "no branch yet: no forward has completed on this engine"
        );
        read_f32(&self.br, self.hidden)
    }

    /// Join the secondary device on an error, before this tail's buffers can be freed with its
    /// kernels still in flight.
    ///
    /// The engine's own error path (`decode`'s `inspect_err`) joins the PRIMARY, and it cannot
    /// see this device. Doing it here keeps that call site from having to know a second GPU
    /// exists — and a `hipFree` that implicitly joins is a guarantee nobody wrote down.
    fn finish(&self, r: Result<()>) -> Result<()> {
        if r.is_err() {
            drop(device_sync_on(self.dev));
        }
        r
    }
}
