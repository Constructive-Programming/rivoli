//! DeepSeek-V4.1-Flash 3-layer DSpark speculative drafter (`mtp.0..2`), resident on the
//! secondary GPU (RX 5700 `gfx1010`, 7.98 GiB GDDR6 at 436 GB/s).
//!
//! Architecture (`inference/model.py::DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`):
//! - Captures `h.mean(dim=2)` at target layers `[37, 38, 39]` (`[1, 15360]` f32).
//! - `main_x = main_norm(main_proj(main_hidden))` (`[1, 5120]`).
//! - Prefill (`start_pos == 0`): seeds each DSpark layer's 128-row window KV cache from `main_x`.
//! - Draft (`start_pos > 0`): embeds `[seed_tok, noise, noise, noise, noise]` (`block_size = 5`),
//!   runs 3 DSpark layers (window KV + 5 draft KV rows, 128 MXFP4 experts top-3 + shared expert,
//!   shift-by-one HC `pre_mix`), then `norm(hc_pre(h, pre_mix))` -> `head` + `markov_head` to
//!   propose 5 draft tokens.
//!
//! The forward pass is [`forward.rs`]; this file owns the drafter's device state, the per-call
//! scratch, and the rotary table every DSpark layer shares.

pub mod forward;
pub mod pin;
pub mod prefill;

pub use pin::{DsparkLayerPin, DsparkPin};

use crate::secondary::SecondaryBuf;
use anyhow::{Result, ensure};
use rivoli_artifact::v41_config::V41TextConfig;
use rivoli_backend::{DeviceGuard, DeviceId, ExpertDescF4};
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScale, RowRouter};

/// The rotary table's initial row count. The DSpark layers have no compressor (`compress_ratios`
/// tail is `[0, 0, 0]`), so there is no YaRN table to carry; the plain table grows by doubling
/// from here as the main model's position advances.
const FREQS_MIN_ROWS: usize = 1024;

/// Every width and scalar the DSpark forward pass runs at, resolved once from the artifact.
///
/// `route_scale` is the config's `routed_scaling_factor` and `inter` its `moe_intermediate_size`:
/// the DSpark tail carries only the expert COUNT and the per-token top-k, so the two numbers the
/// routed path shares with the target model come from the target model's fields.
#[derive(Clone, Copy)]
pub(crate) struct DsparkGeom {
    pub dim: usize,
    pub hc: usize,
    pub window: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub n_heads: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub block: usize,
    pub vocab: usize,
    pub markov_rank: usize,
    pub eps: f32,
    pub hc_eps: f32,
    pub hc_iters: usize,
    pub swiglu_limit: f32,
    pub route_scale: RouteScale,
    pub rope_theta: f32,
}

impl DsparkGeom {
    pub(crate) fn from_config(cfg: &V41TextConfig) -> Self {
        Self {
            dim: cfg.hidden_size,
            hc: cfg.hc_mult,
            window: cfg.sliding_window,
            head_dim: cfg.head_dim,
            rope_head_dim: cfg.qk_rope_head_dim,
            q_lora: cfg.q_lora_rank,
            o_groups: cfg.o_groups,
            o_lora: cfg.o_lora_rank,
            n_heads: cfg.num_attention_heads,
            inter: cfg.moe_intermediate_size,
            n_experts: cfg.dspark_n_routed_experts,
            top_k: cfg.dspark_num_experts_per_tok,
            block: cfg.dspark_block_size,
            vocab: cfg.vocab_size,
            markov_rank: cfg.dspark_markov_rank,
            eps: cfg.rms_norm_eps as f32,
            hc_eps: cfg.hc_eps as f32,
            hc_iters: cfg.hc_sinkhorn_iters,
            swiglu_limit: cfg.swiglu_limit as f32,
            route_scale: RouteScale(cfg.routed_scaling_factor as f32),
            rope_theta: cfg.rope_theta as f32,
        }
    }

    /// The one rotary parameter set a DSpark layer uses: the plain base, YaRN off
    /// (`original_seq_len = 0`), which is `Attention.__init__`'s `compress_ratio == 0` branch.
    pub(crate) fn rope_params(&self) -> crate::v4::rope::Params {
        crate::v4::rope::Params::of(
            self.rope_head_dim,
            f64::from(self.rope_theta),
            (0, 0.0, 0.0, 0.0),
        )
    }

    /// One `wo_a` group's reduction extent — `n_heads · head_dim / o_groups`.
    pub(crate) fn group_width(&self) -> usize {
        self.n_heads * self.head_dim / self.o_groups
    }

    /// The attention output's width per row.
    pub(crate) fn nhd(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// `o_groups · o_lora_rank` — `wo_a`'s output width, `wo_b`'s reduction extent.
    pub(crate) fn groups_lora(&self) -> usize {
        self.o_groups * self.o_lora
    }
}

/// Per-layer window KV cache for one DSpark stage on `dev`.
struct DsparkLayerState {
    /// `[window_size, head_dim]` f32 ring buffer on `dev`.
    window_kv: SecondaryBuf,
    /// Slot for slot with `window_kv`: what the last verify block's commit overwrote, so a
    /// rejection can put back the positions its rows evicted ([`DsparkDrafter::rollback_window`]).
    stash: SecondaryBuf,
}

/// One f32 scratch buffer of `n` elements on `dev`.
fn f32_buf(dev: DeviceId, n: usize) -> Result<SecondaryBuf> {
    SecondaryBuf::new(dev, n * size_of::<f32>())
}

/// The per-call scratch, sized for the draft block once at construction.
///
/// Every buffer is allocated here rather than per token: a draft allocates nothing on the hot
/// path, which is this engine's rule and the reason this `new` is long.
struct DsparkScratch {
    /// `[3 · dim]` — the captured target-layer mean hiddens, quantized in place.
    main_hidden: SecondaryBuf,
    /// `[dim]` — `main_norm(main_proj(main_hidden))`, quantized in place for every stage's `wkv`.
    main_x: SecondaryBuf,
    /// `[head_dim]` — one stage's `main_kv` at the main model's position.
    main_kv: SecondaryBuf,
    /// The residual stream, `[block, hc, dim]`, double-buffered because `hc_post` may not alias.
    h: [SecondaryBuf; 2],
    /// `[block, dim]` — the collapsed sublayer input, and the draft's returned hidden.
    xw: SecondaryBuf,
    /// `[block, dim]` — the sublayer output (`hc_post`'s `x`).
    sub: SecondaryBuf,
    /// `[block, hc]` — `hc_pre`'s post coefficients.
    post: SecondaryBuf,
    /// `[block, hc, hc]` — `hc_pre`'s doubly-stochastic comb.
    comb: SecondaryBuf,
    /// `[block, hc]` — the incoming collapse mix, and a constant `[1, 0, 0, 0]` template on device.
    pre_mix: SecondaryBuf,
    init_pre_dev: SecondaryBuf,
    /// `[block - 1, hc, dim]` — rows 1.. of the draft input (the noise embedding, `hc` times
    /// each), step-invariant, so built once and placed by ONE device copy per draft.
    noise_rows: SecondaryBuf,
    /// `[block, hc]` — the next sublayer's mix, swapped with `pre_mix` after every half.
    head_pre: SecondaryBuf,
    /// `[block, q_lora]` — the q bottleneck.
    qr: SecondaryBuf,
    /// `[block, n_heads · head_dim]` — the roped queries.
    q: SecondaryBuf,
    /// `[block, head_dim]` — the draft KV rows.
    kv: SecondaryBuf,
    /// `[block, n_heads · head_dim]` — the attended output.
    o: SecondaryBuf,
    /// `[block, o_groups · o_lora]` — `wo_a`'s output.
    y: SecondaryBuf,
    /// `[window + block, head_dim]` — the ring followed by this step's draft KV rows.
    kv_cat: SecondaryBuf,
    /// `[block · (window + block)]` i32 — the gathered row list, `topk` per draft row.
    idxs: SecondaryBuf,
    /// `[block, n_experts]` — the router logits.
    gate_logits: SecondaryBuf,
    /// `[block, dim]` — the fp8-quantized MoE input.
    xq: SecondaryBuf,
    /// `[block · top_k]` — the draft rows' deduplicated MXFP4 descriptors.
    descs: SecondaryBuf,
    /// `[block · block · top_k]` — expert-major `[n_desc, block]` routing weights.
    wexpert: SecondaryBuf,
    /// `[block · block · top_k, inter]` — routed gate/up scratch (`block · n_desc · inter`).
    moe_h: SecondaryBuf,
    /// `[block, dim]` u64 — fixed-point routed accumulators, one row per draft row.
    acc: SecondaryBuf,
    shared_g: SecondaryBuf,
    shared_u: SecondaryBuf,
    /// `[markov_rank]` — one Markov embedding row on primary GPU, widened to f32.
    markov_x: crate::device::DeviceBuf,
    /// `[vocab]` — the Markov head's logit bias on primary GPU.
    markov_out: crate::device::DeviceBuf,
}

impl DsparkScratch {
    fn new(dev: DeviceId, g: DsparkGeom) -> Result<Self> {
        let m = g.block;
        Ok(Self {
            main_hidden: f32_buf(dev, 3 * g.dim)?,
            main_x: f32_buf(dev, g.dim)?,
            main_kv: f32_buf(dev, g.head_dim)?,
            h: [
                f32_buf(dev, m * g.hc * g.dim)?,
                f32_buf(dev, m * g.hc * g.dim)?,
            ],
            xw: f32_buf(dev, m * g.dim)?,
            sub: f32_buf(dev, m * g.dim)?,
            post: f32_buf(dev, m * g.hc)?,
            comb: f32_buf(dev, m * g.hc * g.hc)?,
            pre_mix: f32_buf(dev, m * g.hc)?,
            init_pre_dev: f32_buf(dev, m * g.hc)?,
            noise_rows: f32_buf(dev, m.saturating_sub(1) * g.hc * g.dim)?,
            head_pre: f32_buf(dev, m * g.hc)?,
            qr: f32_buf(dev, m * g.q_lora)?,
            q: f32_buf(dev, m * g.nhd())?,
            kv: f32_buf(dev, m * g.head_dim)?,
            o: f32_buf(dev, m * g.nhd())?,
            y: f32_buf(dev, m * g.groups_lora())?,
            kv_cat: f32_buf(dev, (g.window + m) * g.head_dim)?,
            idxs: SecondaryBuf::new(dev, m * (g.window + m) * size_of::<i32>())?,
            gate_logits: f32_buf(dev, m * g.n_experts)?,
            xq: f32_buf(dev, m * g.dim)?,
            descs: SecondaryBuf::new(dev, m * g.top_k * size_of::<ExpertDescF4>())?,
            wexpert: f32_buf(dev, m * m * g.top_k)?,
            moe_h: f32_buf(dev, m * m * g.top_k * g.inter)?,
            acc: SecondaryBuf::new(dev, m * g.dim * size_of::<u64>())?,
            shared_g: f32_buf(dev, m * g.inter)?,
            shared_u: f32_buf(dev, m * g.inter)?,
            markov_x: {
                let _g = rivoli_backend::DeviceGuard::enter(DeviceId::PRIMARY)?;
                crate::device::DeviceBuf::new(g.markov_rank * size_of::<f32>())?
            },
            markov_out: {
                let _g = rivoli_backend::DeviceGuard::enter(DeviceId::PRIMARY)?;
                crate::device::DeviceBuf::new(g.vocab * size_of::<f32>())?
            },
        })
    }
}

/// The prompt-sized scratch, grown to the largest prompt seen and reused after that.
struct PrefillScratch {
    rows: usize,
    /// `[rows, 3 · dim]` — the uploaded target hiddens, quantized in place.
    hidden: SecondaryBuf,
    /// `[rows, dim]` — `main_x` for the whole prompt, quantized in place.
    x: SecondaryBuf,
    /// `[rows, head_dim]` — one stage's window KV before it is scattered into the ring.
    kv: SecondaryBuf,
}

/// Live 3-layer DSpark drafter state on `pin.dev` (RX 5700).
pub struct DsparkDrafter {
    pub pin: DsparkPin,
    layers: Vec<DsparkLayerState>,
    geom: DsparkGeom,
    scratch: DsparkScratch,
    prefill: Option<PrefillScratch>,
    /// The shared rotary table, built on first use and doubled when a position outruns it.
    freqs: Option<SecondaryBuf>,
    freqs_rows: usize,
    /// The residual buffer `hc_post` wrote and the next sublayer reads.
    cur: usize,
    /// `dspark_noise_token_id` — the id the draft's rows 1.. carry in the reference's
    /// `forward_embed`. The caller resolves the embedding; this is what it reports.
    noise_token_id: u32,
    /// Router logits, D2H'd once per draft: routing is host math.
    gl_host: Vec<u8>,
    /// True once `scratch.noise_rows` holds the replicated noise embedding.
    noise_uploaded: bool,
    /// `[hc, dim]` host staging: the seed embedding replicated `hc` times, uploaded in one copy.
    seed_rep: Vec<f32>,
    /// Reusable D2H byte buffer for `draft_hidden`.
    hidden_bytes: Vec<u8>,
    router: RowRouter,
    wexpert_host: Vec<f32>,
    descs_host: Vec<ExpertDescF4>,
    idx_host: Vec<i32>,
    /// Cached `visible` count currently uploaded in `scratch.idxs`; avoids re-uploading once
    /// the sliding window saturates (`visible == window`).
    idx_uploaded_visible: Option<usize>,
}

impl DsparkDrafter {
    /// Allocate the 3-layer DSpark drafter over `pin` on `pin.dev`.
    pub fn new(pin: DsparkPin, cfg: &V41TextConfig) -> Result<Self> {
        let dev = pin.dev;
        let _guard = DeviceGuard::enter(dev)?;
        let geom = DsparkGeom::from_config(cfg);
        ensure!(
            pin.layers.len() == cfg.num_nextn_predict_layers,
            "DSpark pin holds {} layers, config names {}",
            pin.layers.len(),
            cfg.num_nextn_predict_layers
        );
        let mut layers = Vec::with_capacity(pin.layers.len());
        for _ in 0..pin.layers.len() {
            layers.push(DsparkLayerState {
                window_kv: SecondaryBuf::new(dev, geom.window * geom.head_dim * size_of::<f32>())?,
                stash: SecondaryBuf::new(dev, geom.window * geom.head_dim * size_of::<f32>())?,
            });
        }
        let scratch = DsparkScratch::new(dev, geom)?;
        let policy = RoutePolicy {
            top_k: geom.top_k,
            scoring: Scoring::SqrtSoftplus,
        };
        let mut me = Self {
            pin,
            layers,
            geom,
            scratch,
            prefill: None,
            freqs: None,
            freqs_rows: 0,
            cur: 0,
            noise_token_id: cfg.dspark_noise_token_id,
            gl_host: Vec::new(),
            noise_uploaded: false,
            seed_rep: Vec::with_capacity(geom.hc * geom.dim),
            hidden_bytes: Vec::with_capacity(geom.block * geom.dim * size_of::<f32>()),
            router: RowRouter::new(geom.n_experts, policy, geom.route_scale),
            wexpert_host: vec![0.0; geom.block * geom.block * geom.top_k],
            descs_host: vec![ExpertDescF4::null(); geom.block * geom.top_k],
            idx_host: vec![0; geom.block * (geom.window + geom.block)],
            idx_uploaded_visible: None,
        };
        let init_pre: Vec<f32> = (0..geom.block * geom.hc)
            .map(|i| if i % geom.hc == 0 { 1.0 } else { 0.0 })
            .collect();
        me.scratch
            .init_pre_dev
            .copy_in_at(0, crate::device::as_le_bytes(&init_pre))?;
        // `hipMalloc` does not zero, and the first drain READS the accumulator before resetting
        // it, so garbage here would add to layer 0's first row. The window rings are zeroed for
        // the same reason: a draft's row list can name a slot the prompt never reached.
        me.reset()?;
        Ok(me)
    }

    pub fn device(&self) -> DeviceId {
        self.pin.dev
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn block_size(&self) -> usize {
        self.geom.block
    }

    pub fn noise_token_id(&self) -> u32 {
        self.noise_token_id
    }

    /// The 3 window KV rings, copied off the device: the drafter's half of a resumable
    /// prompt ([`crate::v41::resume`]). The rings are its only cross-step state.
    pub fn save_rings(&self) -> Result<Vec<Vec<u8>>> {
        self.layers.iter().map(|l| l.window_kv.copy_out()).collect()
    }

    /// How many rings [`Self::save_rings`] returns.
    pub fn ring_count(&self) -> usize {
        self.layers.len()
    }

    /// Put back rings [`Self::save_rings`] returned.
    pub fn load_rings(&mut self, rings: &[Vec<u8>]) -> Result<()> {
        ensure!(
            rings.len() == self.layers.len(),
            "{} saved rings for {} drafter layers",
            rings.len(),
            self.layers.len()
        );
        for (l, r) in self.layers.iter_mut().zip(rings) {
            l.window_kv.copy_in_at(0, r)?;
        }
        Ok(())
    }

    /// Zero all 3 window KV rings and the routed accumulator between sequences.
    pub fn reset(&mut self) -> Result<()> {
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        let bytes = self.geom.window * self.geom.head_dim * size_of::<f32>();
        for l in &mut self.layers {
            // SAFETY: `window_kv` is `bytes` long on `self.pin.dev`; nothing in flight.
            unsafe {
                rivoli_backend::fill_u32(l.window_kv.ptr_mut(), 0, bytes)?;
            }
        }
        self.zero_routed_acc()
    }

    fn zero_routed_acc(&mut self) -> Result<()> {
        let bytes = self.geom.block * self.geom.dim * size_of::<u64>();
        // SAFETY: `acc` is `bytes` long on `self.pin.dev`; nothing in flight.
        unsafe { rivoli_backend::fill_u32(self.scratch.acc.ptr_mut(), 0, bytes) }
    }
}
