//! **The DFlash block drafter, v1 and v2, on a chosen device.**
//!
//! A drafter sub-artifact (`<artifact>/drafter/`) is a 58-tensor DFlash v1 checkpoint or an
//! 81-tensor DFlash2 one (`crates/artifact/src/drafter_config.rs`). Both decode a `block_size`
//! row block from one anchor token: the target's raw embeddings become the noise rows, five
//! Qwen3-shaped layers denoise them against the target's concatenated hidden states, and the
//! target's own `lm_head` produces the logits. DFlash2 adds two grouped DYNAMIC causal
//! convolutions per layer and a bilinear candidate selector; v1 takes the plain argmax.
//!
//! # Why it lives on a device of its own, and why that device may be the primary
//!
//! The RX 5700 case is the design point: an fp8 DFlash2 (3.10 GB) plus the target's 2.68 GB
//! `lm_head` fit in 7.5 GiB, while the 5.54 GB bf16 drafter alone does not. [`GlimmerDrafter::open`]
//! takes the device, so the caller passes `dev 1` when a supported secondary card has room and
//! `dev 0` otherwise; every buffer here is a [`SecondaryBuf`] (`hipMalloc` on the named device),
//! which is correct on both — the unified primary needs no VMM for a 3 GB slab read every draft
//! step.
//!
//! # What stays on the HOST, and the measurement behind it
//!
//! The two candidate codebooks (`[vocab, 256]` bf16 each, 103.4 MB apiece) are loaded into host
//! `Vec<u16>` and never placed on the device. The greedy walk reads **15 predecessor rows and
//! 240 successor rows per draft block** (7.6 KB + 122 KB), so keeping them resident on the card
//! would spend 207 MB of VRAM to save a 130 KB read per block. The same argument keeps the
//! 12 MB of logits on the device: `row_topk16_f32` reduces them to 1.9 KB of `(value, index)`
//! pairs before the D2H, and only the 15 KB hidden projection follows.
//!
//! # The cache is absolute-position-indexed, and the noise rows are ephemeral
//!
//! `gqa_block_attend` compares `abs(q_idx - kv_idx) <= win` against the KV row INDEX, so row
//! `p` of the cache must hold position `p`. Each block writes its context rows at
//! `[start - ctx_rows, start)` (already-roped, k-normed) and its noise rows at
//! `[start, start + block)`; attention reads `kv_len = start + block`; the next block's context
//! write starts at its own `start - ctx_rows`, overwriting the noise rows. Nothing is copied
//! out or cropped — the logical length is `start`, which the caller owns.
//!
//! # The forward chain is one copy for both generations
//!
//! v1 and v2 differ in exactly three places: the encoder's tensor names, the two optional convs
//! per layer, and the selector versus argmax. Everything else — RMSNorm, projections, RoPE,
//! block attention, SwiGLU — is the same launch chain, so it is written once and the convs are
//! `Option`s. A second copy would be the jscpd clone this file exists to avoid and the only way
//! the two generations could drift in launch order.
//!
//! # Where the pieces are
//!
//! Three modules, split by lifetime. This one is the STATE an open leaves behind: the extents
//! every buffer derives from, the scratch, and [`GlimmerDrafter::open`]'s artifact walk.
//! [`pin`] is the load half proper — the slab's capacity, placement, and the names the two
//! generations spell differently; [`step`] is the launch chain one draft block spends the state
//! on; [`selector`] is DFlash2's host-side candidate walk. Nothing in `step` names a tensor, and
//! nothing in `pin` launches a kernel.

use crate::resident::{Bf16Weight, Fp8Weight};
use crate::secondary::{SecondaryBuf, SecondaryTier};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::drafter_config::{DrafterKind, DrafterModel};
use rivoli_artifact::format::{FormatMeta, Safetensors};
use rivoli_artifact::glimmer_config::GlimmerTextConfig;
use rivoli_backend::DeviceId;

mod pin;
mod selector;
mod step;

use pin::{PlaceCtx, check_census, fc_name, hidden_norm_name, tier_capacity};
use selector::Selector;

/// The candidate count the top-16 kernel writes and the selector walks. MUST equal
/// `rivoli_abi::geom::TOPK16` (the kernel's register-array width); [`GlimmerDrafter::open`]
/// refuses a checkpoint whose `selector_top_k` disagrees, so the two cannot drift silently.
const TOP_K: usize = 16;

/// One projection in the artifact's own format — the pin-side twin of `ProjPin`, kept local
/// because the drafter is not a Glimmer layer and must not import that pin's census.
#[derive(Clone, Copy)]
enum Proj {
    Bf16(Bf16Weight),
    Fp8(Fp8Weight),
}

/// One grouped dynamic conv's weights: the rank-3 `[2 stages, taps, hidden]` base (widened to
/// f32 by the converter) and the `[2·taps·groups, hidden]` projection.
struct ConvWeights {
    base: *const f32,
    proj: Proj,
}

/// One drafter layer's resolved device handles. The caches are absolute-position-indexed and
/// `n_ctx + block` rows long.
struct Layer {
    input_ln: *const f32,
    post_ln: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    gate: Proj,
    up: Proj,
    down: Proj,
    attn_conv: Option<ConvWeights>,
    mlp_conv: Option<ConvWeights>,
    k_cache: SecondaryBuf,
    v_cache: SecondaryBuf,
}

/// One conv launch's operands. A struct rather than six positional arguments, because `h` and
/// `out` are both `f32` pointers and a transposition would be a fluent wrong answer.
struct ConvCall {
    h: *const f32,
    dyn_k: *const f32,
    base: *const f32,
    stage: usize,
    rows: usize,
    out: *mut f32,
}

/// One row-norm launch's operands (`launch_rmsnorm_single`, out of place).
struct NormCall {
    src: *const f32,
    w: *const f32,
    rows: usize,
    dst: *mut f32,
}

/// Attention's operands: the layer index, the step, the post-conv input and `o_proj`'s output.
struct AttnCall<'a> {
    layer: usize,
    io: &'a DraftIo<'a>,
    input: *const f32,
    out: *mut f32,
}

/// Everything one draft step's caller knows. `ctx` points at the concatenated target features
/// (`[ctx_rows, n_target_layers · hidden]` f32) **on this drafter's device**; `noise` is the
/// `[rows, hidden]` raw embedding block on the HOST (the target's embedding matrix stays where
/// it lives — 2.68 GB does not fit beside an fp8 drafter, and eight rows per step do).
/// `rows` is `noise.len() / hidden`, at most the artifact's `block_size`: the caller sizes the
/// block to the verify it is about to run (`dflash_generate`'s own `verify_size`).
pub struct DraftIo<'a> {
    pub anchor_tok: u32,
    pub start_pos: usize,
    pub ctx_rows: usize,
    pub ctx: *const f32,
    pub noise: &'a [f32],
    pub head: Bf16Weight,
}

/// The step's intermediate buffers, allocated once. Every pointer is re-derived per call from
/// the buffer, never cached across one.
struct Scratch {
    x: SecondaryBuf,
    xn: SecondaryBuf,
    ctx: SecondaryBuf,
    h: SecondaryBuf,
    h2: SecondaryBuf,
    attn_out: SecondaryBuf,
    dyn_a: SecondaryBuf,
    dyn_b: SecondaryBuf,
    mlp_a: SecondaryBuf,
    mlp_b: SecondaryBuf,
    q: SecondaryBuf,
    dh: SecondaryBuf,
    logits: SecondaryBuf,
    topk_vals: SecondaryBuf,
    topk_idx: SecondaryBuf,
    hp: Option<SecondaryBuf>,
}

/// The byte length of every buffer [`Scratch::new`] allocates, derived once from [`Shape`].
/// [`Scratch::bytes`] sums it for [`footprint`] and [`Scratch::new`] allocates from it, so the
/// planned bytes and the allocated bytes cannot drift.
struct ScratchLayout {
    x: usize,
    xn: usize,
    ctx: usize,
    h: usize,
    h2: usize,
    attn_out: usize,
    dyn_a: usize,
    dyn_b: usize,
    mlp_a: usize,
    mlp_b: usize,
    q: usize,
    dh: usize,
    logits: usize,
    topk_vals: usize,
    topk_idx: usize,
    hp: Option<usize>,
}

impl ScratchLayout {
    fn of(s: &Shape) -> Self {
        let (b, h, inter, hq, hd, vocab) = (
            s.block,
            s.hidden,
            s.intermediate,
            s.q_heads,
            s.head_dim,
            s.vocab,
        );
        let f32b = |n: usize| n * 4;
        let conv = b * s.conv_cols;
        let topk = f32b(b * TOP_K);
        Self {
            x: f32b(b * h),
            xn: f32b(b * h),
            ctx: f32b(b * h),
            h: f32b(b * h),
            h2: f32b(b * h),
            attn_out: f32b(b * h),
            dyn_a: f32b(conv),
            dyn_b: f32b(conv),
            mlp_a: f32b(b * inter),
            mlp_b: f32b(b * inter),
            q: f32b(b * hq * hd),
            dh: f32b(b * h),
            logits: f32b(b * vocab),
            topk_vals: topk,
            topk_idx: topk,
            hp: s.rank.map(|rank| f32b(b * rank)),
        }
    }

    fn sum(&self) -> usize {
        self.x
            + self.xn
            + self.ctx
            + self.h
            + self.h2
            + self.attn_out
            + self.dyn_a
            + self.dyn_b
            + self.mlp_a
            + self.mlp_b
            + self.q
            + self.dh
            + self.logits
            + self.topk_vals
            + self.topk_idx
            + self.hp.unwrap_or(0)
    }
}

impl Scratch {
    /// The byte sum of every allocation [`Self::new`] makes — [`ScratchLayout`]'s sum, read by
    /// [`footprint`] before anything is allocated.
    fn bytes(s: &Shape) -> usize {
        ScratchLayout::of(s).sum()
    }

    fn new(dev: DeviceId, s: &Shape) -> Result<Self> {
        let l = ScratchLayout::of(s);
        Ok(Self {
            x: SecondaryBuf::new(dev, l.x)?,
            xn: SecondaryBuf::new(dev, l.xn)?,
            ctx: SecondaryBuf::new(dev, l.ctx)?,
            h: SecondaryBuf::new(dev, l.h)?,
            h2: SecondaryBuf::new(dev, l.h2)?,
            attn_out: SecondaryBuf::new(dev, l.attn_out)?,
            dyn_a: SecondaryBuf::new(dev, l.dyn_a)?,
            dyn_b: SecondaryBuf::new(dev, l.dyn_b)?,
            mlp_a: SecondaryBuf::new(dev, l.mlp_a)?,
            mlp_b: SecondaryBuf::new(dev, l.mlp_b)?,
            q: SecondaryBuf::new(dev, l.q)?,
            dh: SecondaryBuf::new(dev, l.dh)?,
            logits: SecondaryBuf::new(dev, l.logits)?,
            topk_vals: SecondaryBuf::new(dev, l.topk_vals)?,
            topk_idx: SecondaryBuf::new(dev, l.topk_idx)?,
            hp: l.hp.map(|n| SecondaryBuf::new(dev, n)).transpose()?,
        })
    }
}

/// The extents every buffer and launch derives from — read once at open.
struct Shape {
    block: usize,
    hidden: usize,
    intermediate: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    /// `2 · taps · groups`, the projection width and one row of the dynamic kernel. `1` on v1,
    /// which has no conv (its two dynamic buffers are then one float wide).
    conv_cols: usize,
    rank: Option<usize>,
}

impl Shape {
    /// Attention's four extents, in one value so `qkv` and `attend` cannot read them in
    /// different orders.
    fn attn(&self) -> (usize, usize, usize, usize) {
        (self.block, self.q_heads, self.kv_heads, self.head_dim)
    }

    fn new(model: &DrafterModel, target: &GlimmerTextConfig) -> Self {
        let h = model.hidden();
        let p = model.selector();
        let conv_cols = p.map_or(1, |p| 2 * p.conv_kernel_size * (h / p.conv_group_size));
        Self {
            block: model.block_size(),
            hidden: h,
            intermediate: model.intermediate(),
            q_heads: model.heads(),
            kv_heads: model.kv_heads(),
            head_dim: model.head_dim(),
            vocab: target.vocab,
            conv_cols,
            rank: p.map(|p| p.selector_rank),
        }
    }
}

/// The drafter, loaded and ready for `draft_block`. Owns its weight slab, its per-layer KV
/// caches and its scratch; the caller owns the position and the target's context features.
pub struct GlimmerDrafter {
    dev: DeviceId,
    model: DrafterModel,
    shape: Shape,
    n_ctx: usize,
    /// Owns every placed weight; the layer/global pointers point into its slab, so it must
    /// outlive them and is never read directly.
    _tier: SecondaryTier,
    layers: Vec<Layer>,
    fc: Proj,
    hidden_norm: *const f32,
    final_norm: *const f32,
    hidden_proj: Option<Bf16Weight>,
    selector: Option<Selector>,
    scratch: Scratch,
    host_vals: Vec<u8>,
    host_idx: Vec<u8>,
    host_hp: Vec<u8>,
}

impl GlimmerDrafter {
    /// Load `<dir>/drafter/` if it exists. `None` is the ordinary answer for an artifact with no
    /// drafter — no error, no device touched — and the predicate is `manifest.json`, written
    /// last by the converter, rather than the directory.
    pub fn open(
        dir: &str,
        target: &GlimmerTextConfig,
        n_ctx: usize,
        dev: DeviceId,
    ) -> Result<Option<Self>> {
        if !std::path::Path::new(&format!("{dir}/drafter/manifest.json")).is_file() {
            return Ok(None);
        }
        let header = load_header(dir, target, n_ctx)?;
        check_census(&header.src, &header.census)?;
        let mut tier = SecondaryTier::new(
            dev,
            tier_capacity(&header.src, &header.census, header.fp8_block)?,
        )?;
        let placed = place_all(
            &mut tier,
            &header.src,
            &header.model,
            (header.fp8_block, n_ctx, dev),
        )?;
        let selector = load_selector(&header.src, &header.model)?;
        let scratch = Scratch::new(dev, &header.shape)?;
        Ok(Some(Self {
            dev,
            model: header.model,
            shape: header.shape,
            n_ctx,
            _tier: tier,
            layers: placed.layers,
            fc: placed.fc,
            hidden_norm: placed.hidden_norm,
            final_norm: placed.final_norm,
            hidden_proj: placed.hidden_proj,
            selector,
            scratch,
            host_vals: Vec::new(),
            host_idx: Vec::new(),
            host_hp: Vec::new(),
        }))
    }

    pub fn kind(&self) -> DrafterKind {
        self.model.kind()
    }

    pub fn block_size(&self) -> usize {
        self.shape.block
    }

    /// The device this drafter's weights and caches live on.
    ///
    /// Last of the accessors rather than first: three sibling types in this crate open with the
    /// same `dev`/`len` pair, and jscpd's 15-token window read that shared prefix as a clone.
    pub fn dev(&self) -> DeviceId {
        self.dev
    }

    /// The mask token the reference fills the block's rows 1.. with.
    pub fn mask_token_id(&self) -> usize {
        self.model.mask_token_id()
    }

    /// The target layer ids whose post-layer hidden states the encoder concatenates.
    pub fn target_layer_ids(&self) -> Vec<usize> {
        self.model.target_layer_ids()
    }
}

/// The artifact walk both [`GlimmerDrafter::open`] and [`footprint`] start with — the model
/// config, the pairing facts, the tensor file, its census and the fp8 block size. One spelling,
/// so the bytes a plan is made from are the bytes an open reads.
struct Header {
    model: DrafterModel,
    shape: Shape,
    src: Safetensors,
    census: Vec<(String, Vec<usize>)>,
    fp8_block: usize,
}

fn load_header(dir: &str, target: &GlimmerTextConfig, n_ctx: usize) -> Result<Header> {
    let drafter_dir = format!("{dir}/drafter");
    let model = DrafterModel::load(&drafter_dir)
        .with_context(|| format!("load the drafter at {drafter_dir}"))?;
    check_pair(&model, target, n_ctx)?;
    let shape = Shape::new(&model, target);
    let src = Safetensors::open_file(&format!("{drafter_dir}/resident.safetensors"))?;
    let census = model.census();
    let fp8_block = FormatMeta::load(&drafter_dir)?.fp8_block;
    Ok(Header {
        model,
        shape,
        src,
        census,
        fp8_block,
    })
}

/// Bytes an [`GlimmerDrafter::open`] of this artifact will allocate on its device: the weight
/// slab, the two absolute-position KV caches, and the step scratch.
///
/// `super::spec` reads this to decide whether the drafter AND the target's `lm_head` fit on
/// the secondary card TOGETHER — the RX 5700 rule. The slab capacity is
/// `pin::tier_capacity`'s exact sum (not the file length), so a run that passes this check
/// cannot fail the allocation it was planned against.
pub fn footprint(dir: &str, target: &GlimmerTextConfig, n_ctx: usize) -> Result<usize> {
    let header = load_header(dir, target, n_ctx)?;
    let tier = tier_capacity(&header.src, &header.census, header.fp8_block)?;
    let model = &header.model;
    let cache =
        2 * model.layers() * (n_ctx + model.block_size()) * model.kv_heads() * model.head_dim() * 4;
    tier.checked_add(cache)
        .and_then(|n| n.checked_add(Scratch::bytes(&header.shape)))
        .context("the drafter footprint overflows a usize")
}

struct PlacedDrafter {
    fc: Proj,
    hidden_norm: *const f32,
    final_norm: *const f32,
    hidden_proj: Option<Bf16Weight>,
    layers: Vec<Layer>,
}

fn place_all(
    tier: &mut SecondaryTier,
    src: &Safetensors,
    model: &DrafterModel,
    (fp8_block, n_ctx, dev): (usize, usize, DeviceId),
) -> Result<PlacedDrafter> {
    let mut ctx = PlaceCtx {
        tier,
        src,
        model,
        fp8_block,
        n_ctx,
        dev,
    };
    let fc = ctx.proj(fc_name(model))?;
    let hidden_norm = ctx.norm(hidden_norm_name(model))?;
    let final_norm = ctx.norm("norm.weight")?;
    let hidden_proj = match model.selector() {
        Some(_) => Some(ctx.bf16("candidate_selector.hidden_projection.weight")?),
        None => None,
    };
    let layers = (0..model.layers())
        .map(|l| ctx.layer(l))
        .collect::<Result<Vec<_>>>()?;
    Ok(PlacedDrafter {
        fc,
        hidden_norm,
        final_norm,
        hidden_proj,
        layers,
    })
}

fn load_selector(src: &Safetensors, model: &DrafterModel) -> Result<Option<Selector>> {
    let Some(p) = model.selector() else {
        return Ok(None);
    };
    ensure!(
        p.selector_top_k == TOP_K,
        "selector_top_k {} != the kernel's {TOP_K}",
        p.selector_top_k
    );
    Ok(Some(Selector::load(src, p)?))
}

/// The three pairing facts: the drafter borrows the target's embedding and head, so a width
/// or id that disagrees is not a warning.
fn check_pair(model: &DrafterModel, target: &GlimmerTextConfig, n_ctx: usize) -> Result<()> {
    ensure!(
        model.hidden() == target.hidden,
        "drafter hidden {} != target hidden {}",
        model.hidden(),
        target.hidden
    );
    ensure!(
        model.mask_token_id() < target.vocab,
        "mask_token_id {} is past the target's vocabulary {}",
        model.mask_token_id(),
        target.vocab
    );
    let past: Vec<usize> = model
        .target_layer_ids()
        .into_iter()
        .filter(|&id| id >= target.n_layers)
        .collect();
    ensure!(
        past.is_empty(),
        "target_layer_ids {past:?} reach past the target's {} layers",
        target.n_layers
    );
    ensure!(n_ctx > 0, "the drafter needs a non-zero context length");
    Ok(())
}
