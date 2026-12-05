//! The Muse Glimmer engine: the device scratch, the KV cache, and the one call that opens
//! both beside a placed pin. `forward.rs` and `decode.rs` drive the state this file
//! allocates; `geometry.rs` owns every shape and byte count it reads.
//!
//! Ported from `old:src/glimmer_gpu.rs::Glimmer::new` under this tree's split of authorship.
//! `old:` had the constructor subtract a runtime footprint from the budget and hand the
//! remainder to a pin that partitioned it — two authors, and the CLI could not reach the
//! refusal that lived between them. Here [`GlimmerEngine::open_cfg`] states the footprint
//! once, `partition()` decides placement, and this constructor allocates what the floor
//! charged for.
//!
//! **The KV cache is allocated for the layers THIS device owns**, which is
//! [`GlimmerPin::primary_layers`] — the whole model on a single-GPU run, and the primary's
//! prefix when Option 2 moved a contiguous suffix to a second card. The tail allocates its own
//! caches on its own device; neither side sizes a buffer for a layer the other runs.
//!
//! # This model's traps, and which file answers each
//!
//! | trap | where |
//! |---|---|
//! | `qk_scale_factor` 3.87 on **Q alone**, K gets 1.0 | `geometry::qk_scales`, one call each in `forward.rs` |
//! | the gate reads the LAYER INPUT, not the attend output | `layer.rs::LayerWork::attention` |
//! | two eps three orders apart, assigned by POSITION | [`LayerWork::of`](super::layer::LayerWork::of) vs `branch_add` |
//! | post-norms sit on the BRANCH, before the residual add | `layer.rs::LayerWork::branch_add` |
//! | `layer_types`, never `l % 4 == 3` | [`LayerWork::of`](super::layer::LayerWork::of) |
//! | NoPE on full layers — `layer_rope_theta` read as a boolean | [`LayerWork::of`](super::layer::LayerWork::of) |
//! | the window is a RING on sliding layers and linear on full ones | `geometry::window_of` |
//! | centered norm (`1+w`) per layer, plain (`w`) at the head | two launchers, never a flag |

use super::geometry::{PREFILL_CHUNK, check_footprint_inputs, slots_of};
use super::pin::{GlimmerPin, GlimmerPinCfg, scratch};
use super::spec::{SpecOpen, SpecState};
use super::tail::GlimmerTail;
use crate::device::DeviceBuf;
use anyhow::{Result, ensure};
use rivoli_artifact::glimmer_config::GlimmerTextConfig;

/// The Muse Glimmer decode path: weights, activations, KV cache, and the geometry the loop
/// over them reads.
pub struct GlimmerEngine<'a> {
    pub(super) pin: GlimmerPin,
    /// The offloaded suffix and `lm_head`, on the secondary card — `None` on every single-GPU
    /// run, and the only thing that decides whether the primary's head path or the tail's runs.
    pub(super) tail: Option<GlimmerTail>,
    /// The DFlash/DFlash2 drafter and the batched verify scratch — `Some` exactly when
    /// `--mtp` opened this engine over an artifact that carries a `drafter/` sub-directory.
    /// **The target's layer stack stays entirely on the primary whenever this is `Some`**, so
    /// `tail` is always `None` here (see [`GlimmerPinCfg::mtp`]).
    pub(super) spec: Option<SpecState>,
    pub(super) cfg: &'a GlimmerTextConfig,
    /// 1e-5 — the two pre-norms, the weightless QK-norm, the embedding norm, the final norm.
    /// The per-layer pre/post norms take their epsilons from
    /// [`LayerWork`](super::layer::LayerWork), which resolves the same two config fields.
    pub(super) eps_pre: f32,

    // Activations. One set, reused every layer and every token.
    /// The residual stream for ONE position — the decode path's. A prefill reads its last row
    /// out of `xs` instead.
    pub(super) x: DeviceBuf,
    /// The residual streams of one prefill CHUNK, `PREFILL_CHUNK · hidden`. Layer-major
    /// prefill advances a layer at a time across a batch of positions, so every stream in the
    /// batch has to survive until the next layer reaches it — that is the memory the reorder
    /// costs, and `geometry::scratch_bytes` charges it.
    pub(super) xs: DeviceBuf,
    /// A pre-norm's output — the attention block's and the MLP's input.
    pub(super) xn: DeviceBuf,
    /// The branch, from the attention output or the MLP output up to its post-norm.
    pub(super) br: DeviceBuf,
    pub(super) q: DeviceBuf,
    pub(super) attn: DeviceBuf,
    pub(super) gate: DeviceBuf,
    pub(super) mg: DeviceBuf,
    pub(super) mu: DeviceBuf,
    pub(super) mh: DeviceBuf,
    pub(super) logits: DeviceBuf,
    /// `argmax`'s two outputs, one i32 then one f32.
    pub(super) pick: DeviceBuf,

    /// Per layer the PRIMARY owns, keys then values, sized by that layer's own window.
    pub(super) kc: Vec<DeviceBuf>,
    pub(super) vc: Vec<DeviceBuf>,
    /// How many positions the linear (full-attention) layers can hold. A sliding layer's
    /// capacity is its clamped window and needs no field.
    pub(super) n_ctx: usize,
    /// Whether [`Self::sample`](super::forward) has ever run, so the logit accessor cannot
    /// hand back an uninitialised buffer.
    pub(super) sampled: bool,
    /// Decode-thread phase spans — `forward.rs` stamps them around this arm's existing
    /// sync points (`telemetry::ProfileSummary` documents what each bucket covers here:
    /// the slot-fill memcpy is the real fetch-wait; `sample`'s `device_sync` drains the
    /// whole layer stack into `head`).
    pub(super) prof: crate::telemetry::Phases,
}

impl<'a> GlimmerEngine<'a> {
    /// Build the engine over `pin`: allocate activations and a KV cache sized for `n_ctx`
    /// positions.
    ///
    /// `n_ctx` is the caller's prompt plus what it intends to generate, not
    /// `max_position_embeddings` — this model's is 131072, and a full-attention layer's cache
    /// is linear in it, so sizing from the config would ask for 3.5 GB of cache to decode
    /// twelve tokens.
    pub fn new(mut pin: GlimmerPin, cfg: &'a GlimmerTextConfig, n_ctx: usize) -> Result<Self> {
        check_footprint_inputs(cfg, n_ctx)?;
        // **The geometry is asserted here rather than inherited from
        // `GlimmerTextConfig::validate`, WHICH THIS CONSTRUCTOR DOES NOT CALL.** `new` is
        // `pub` on a `pub` type, so a caller can hand it a config the artifact loader never
        // saw. The KV vectors below are built by iterating `layer_types` while everything that
        // indexes them runs `0..primary_layers()`, so a short array is an index panic
        // mid-token after the pin is already placed.
        ensure!(
            cfg.layer_types.len() == cfg.n_layers && cfg.layer_rope_theta.len() == cfg.n_layers,
            "the config declares {} layers but carries {} layer_types and {} layer_rope_theta",
            cfg.n_layers,
            cfg.layer_types.len(),
            cfg.layer_rope_theta.len()
        );
        // **The tail is MOVED out of the pin, not borrowed from it.** The layer loop holds
        // `&mut self.pin` across a token while the tail's own loop holds `&mut` of itself; two
        // fields of one struct is a borrow the compiler cannot split, and a `RefCell` for it
        // would be a runtime check standing where a move is enough.
        let tail = pin.take_tail();
        let n_primary = pin.primary_layers();
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        // **The allocation is sized BY `window_of`, not alongside it.** A ring the loop
        // indexes modulo `cap` and a buffer sized from a second copy of that expression is a
        // device write past the end the first time the two disagree, and neither the launcher
        // nor HIP would say so.
        let mut kc = Vec::with_capacity(n_primary);
        let mut vc = Vec::with_capacity(n_primary);
        for &k in cfg.layer_types.iter().take(n_primary) {
            let slots = slots_of(k, cfg.sliding_window, n_ctx)?;
            kc.push(scratch(slots * kvd)?);
            vc.push(scratch(slots * kvd)?);
        }
        Ok(Self {
            pin,
            tail,
            spec: None,
            cfg,
            eps_pre: cfg.rms_norm_eps as f32,
            x: scratch(cfg.hidden)?,
            xs: scratch(PREFILL_CHUNK.min(n_ctx) * cfg.hidden)?,
            xn: scratch(cfg.hidden)?,
            br: scratch(cfg.hidden)?,
            q: scratch(cfg.n_heads * cfg.head_dim)?,
            attn: scratch(cfg.n_heads * cfg.head_dim)?,
            gate: scratch(cfg.n_heads * cfg.head_dim)?,
            mg: scratch(cfg.inter)?,
            mu: scratch(cfg.inter)?,
            mh: scratch(cfg.inter)?,
            logits: scratch(cfg.vocab)?,
            pick: DeviceBuf::new(8)?,
            kc,
            vc,
            n_ctx,
            sampled: false,
            prof: crate::telemetry::Phases::default(),
        })
    }

    /// Open `dir` as a Glimmer engine with an explicit pin configuration — the entry
    /// `seam.rs` uses, because it is where `OpenSpec::secondary_gpu` reaches the pin.
    ///
    /// **`n_ctx` reaches the pin rather than two byte counts computed here.** The KV cache and
    /// the activation scratch are charges the floor must cover AND allocations [`Self::new`]
    /// then makes, and both sides derive them from `geometry`'s one pair of functions — so the
    /// bytes the partition was refused or granted against are the bytes that get allocated,
    /// by construction rather than by two call sites agreeing.
    pub fn open_cfg(dir: &str, cfg: &'a GlimmerTextConfig, pin: GlimmerPinCfg) -> Result<Self> {
        let n_ctx = pin.n_ctx;
        let (mtp, secondary_gpu) = (pin.mtp, pin.secondary_gpu);
        let pin = GlimmerPin::build(dir, cfg, pin)?;
        let mut eng = Self::new(pin, cfg, n_ctx)?;
        // **The drafter opens AFTER the pin, and that ordering is the memory rule.** The pin's
        // placement has already been decided with `--mtp` suppressing the Option 2 tail, so the
        // secondary card is untouched when [`SpecState::open`] probes it; the drafter and its
        // `lm_head` copy are planned against the card's full free memory.
        if mtp {
            let open = SpecOpen {
                dir,
                cfg,
                n_ctx,
                secondary_gpu,
            };
            eng.spec = Some(SpecState::open(open, &eng.pin)?);
        }
        Ok(eng)
    }

    /// Open `dir` as a Glimmer engine on the primary device alone.
    ///
    /// The single-GPU spelling of [`Self::open_cfg`], kept as its own signature so every
    /// existing caller — the anchor and fp8 decode gates included — compiles and behaves
    /// exactly as it did before Option 2 existed.
    pub fn open(
        dir: &str,
        cfg: &'a GlimmerTextConfig,
        capacity: usize,
        n_ctx: usize,
    ) -> Result<Self> {
        Self::open_cfg(
            dir,
            cfg,
            GlimmerPinCfg {
                capacity,
                n_ctx,
                secondary_gpu: false,
                mtp: false,
            },
        )
    }

    /// The KV ceiling this engine allocated for, in tokens — see
    /// [`Engine::max_ctx`](crate::seam::Engine::max_ctx), whose only job is to hand this
    /// number to a caller that must refuse an over-long request before decoding it.
    pub fn max_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Slot hits and fills — see [`GlimmerPin::slot_stats`]. The decode loops read the
    /// same numbers through [`Self::fetched`]; this raw pair stays for the fp8 decode
    /// test, which asserts on it directly.
    pub fn slot_stats(&self) -> (u64, u64) {
        self.pin.slot_stats()
    }

    /// [`Self::slot_stats`] as one named pair — this arm's answer to the seam's
    /// `hits`/`misses` question, at its own whole-layer granularity; the arm rebases with
    /// `Fetched::since`.
    pub fn fetched(&self) -> crate::seam::Fetched {
        let (hits, misses) = self.slot_stats();
        crate::seam::Fetched { hits, misses }
    }

    /// How many layers are resident (the primary's prefix plus any offloaded suffix), and how
    /// many stream through the primary's slots.
    pub fn residency(&self) -> (usize, usize) {
        (self.pin.pinned_layers(), self.pin.streamed_layers())
    }
}
