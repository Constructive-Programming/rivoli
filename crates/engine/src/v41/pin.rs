//! The V4.1 resident set (attention core, hyper-connections, the fp8 shared expert, the
//! layered KV/index producers and the two Engram blocks) plus the `.f4` routed pool.
//!
//! Same ONE re-architecture as [`crate::v4::pin`] and [`crate::glm::pin`], and the same code:
//! the shared skeleton ([`crate::v4::f4_pin`]) enumerates the streamable units (the routed
//! experts, layer-major), states the [`Floor`](rivoli_core::residency::Floor) through
//! [`PoolPlan`](crate::resident::PoolPlan), and EXECUTES the
//! [`Partition`](rivoli_core::residency::Partition) that `partition()` returns. A budget below
//! the floor is a refusal with the arithmetic in it, at startup, before any device allocation
//! (P6). Opening the pool is the LAST thing the skeleton does, because the resident tier is the
//! allocation that must not fail. This file places V4.1's own tensors.
//!
//! # One authority per producer set: the schedule, not the artifact
//!
//! V4.1's per-layer producer lists are not properties of a layer the checkpoint states; they
//! are the shared-attention SCHEDULE (`rivoli_core::v41_schedule`), and the schedule is what
//! the layer loop will run. `V41TextConfig::validate` pins the artifact's own
//! `kv_source_layer_ids`/`index_source_layer_ids`/`engram_layer_ids` equal to the schedule's
//! constants, so the two cannot disagree without the config load failing first. This pin
//! therefore reads the schedule and NOT `st.has(..)`: a layer whose tensors disagree with
//! `compress_ratios` must fail at load, never take whichever branch the artifact happens to
//! satisfy — the failure `st.has` would hide is a silently shared cache read from a layer
//! that never wrote it.
//!
//! # What this pin does NOT place, and why each is a decision
//!
//! * **A model-level `hc_head`.** V4 has one; V4.1's model level is `embed.weight`,
//!   `head.weight` and `norm.weight` and nothing else (the census is generated from the
//!   config, so this is not an omission).
//! * **A compressor `ape`.** V4's compressor carries one; V4.1's is `norm` + `wkv` (+
//!   `wgate` on the ratio-2 sources) and the port doc records the tensor as gone.
//! * **Any `tid2eid`.** V4.1 has zero hash-routed layers; the router is scored on every
//!   layer, so [`RouterBias`] is a pair of host vectors rather than V4's `GateRoute` sum type.
//! * **The Engram tables themselves.** `layers.{1,14}.engram.embed` is 188.98 GiB and lives
//!   in two row-addressed side files read by [`super::engram`]; what is resident here is the
//!   block's `q_weight`/`k_weight`/`wkv` (157.7 MB), which is the part that is actually
//!   multiplied every token.

use crate::device::DeviceTier;
use crate::resident::{Fp8Mlp, Fp8Source, Fp8Weight, HyperConn, PinCfg, place_f32, place_fp8};
use crate::v4::f4_pin::{F4Dims, F4Layout, F4Pin, place_hc, place_shared, read_bias};
use anyhow::{Context, Result};
use rivoli_artifact::format::Safetensors;
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41TextConfig};
use rivoli_core::v41_schedule::{INDEX_SOURCES, KV_SOURCES, LayerId, compress_ratio, engram_slot};

/// One shared-KV compressor's tensors, all f32 in the artifact.
///
/// The converter widens them from bf16 because the reference's compressor runs in fp32
/// ("compression need fp32"), so this pin reads what the artifact holds rather than choosing.
/// `wgate` is `Option` because ratio 1 (layers 20–39) is a plain `norm(wkv(x))` with no gate;
/// the ratio that decides it comes from the schedule, never from a `st.has(..)` probe.
#[derive(Clone, Copy)]
pub struct CompressorWeights {
    pub norm: *const f32,
    pub wgate: Option<*const f32>,
    pub wkv: *const f32,
}

/// The index key and its norm, owned only by the four index sources that are ALSO KV sources.
///
/// Layers 24/28/32/36 publish a selection but read layer 20's `k_cache`, so the checkpoint
/// gives them no `wk`/`k_norm` at all; `None` here is that fact, not a missing placement.
#[derive(Clone, Copy)]
pub struct IndexKeyWeights {
    pub wk: *const f32,
    pub k_norm: *const f32,
}

/// One layer's lightning indexer: the fp8 query projection, its f32 weight projection, and
/// (on the KV sources) the key it owns.
///
/// `wq_b` is the one fp8 tensor on this path and ships a `.weight_scale_inv` at the same
/// block-32 grid as every attention projection; `weights_proj` is f32 because the converter
/// widened the checkpoint's bf16. The indexer's K path is the SHARED index cache, not a
/// nested compressor — V4.1 deleted that — so the only extra tensors are [`IndexKeyWeights`].
pub struct IndexerWeights {
    pub wq_b: Fp8Weight,
    /// `[index_n_heads, hidden]` f32.
    pub weights_proj: *const f32,
    pub key: Option<IndexKeyWeights>,
}

/// One Engram block's three resident tensors.
///
/// `wkv` is `[hidden · (hc_mult + 1), HASH_COLS · HEAD_DIM]` fp8 — 25,600 rows of the 24
/// concatenated 256-wide table rows to the 20,480 key and 5,120 value of one token — and it
/// is the tensor that makes the gather a GEMM instead of 24 independent reads. `q`/`k` are
/// the `[4, hidden]` gate projections; their rank is `ENGRAM_GATE_RANK` in the artifact crate
/// and the checkpoint has no config field for it, so it is not stored here.
pub struct EngramWeights {
    pub q: *const f32,
    pub k: *const f32,
    pub wkv: Fp8Weight,
}

/// One layer's two router correction biases.
///
/// Both are HOST-side, like V4's `GateRoute::Scored`: routing (sqrt-softplus scoring, bias,
/// top-6) runs on the CPU, and the extent check is only expressible where the vector is.
/// `vision` is loaded although v1 is text-only — the checkpoint has a vision tower and the
/// census counts `bias_vl` on every layer, so a missing one must fail at load rather than at
/// the first multimodal token. A text-only decode reads `text`.
pub struct RouterBias {
    pub text: Vec<f32>,
    pub vision: Vec<f32>,
}

/// One V4.1 layer's resident weights.
pub struct V41LayerPin {
    pub attn_norm: *const f32,
    pub ffn_norm: *const f32,
    /// `[n_heads]` f32, added to the softmax DENOMINATOR only.
    pub attn_sink: *const f32,
    /// Over `q_lora_rank`, after `wq_a`.
    pub q_norm: *const f32,
    /// Over `head_dim`, inside the shared-KV compressor's output.
    pub kv_norm: *const f32,
    pub wq_a: Fp8Weight,
    pub wq_b: Fp8Weight,
    /// ONE `[head_dim, hidden]` entry serving as both K and V for every head (shared-K=V MQA).
    pub wkv: Fp8Weight,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    /// The always-resident fp8 e4m3 shared expert — NOT in the `.f4`, which names the routed
    /// experts only. [`V4_PROJ`](rivoli_artifact::quant::V4_PROJ)'s `[w1, w3, w2]` order is
    /// gate/up/down.
    pub shared: Fp8Mlp,
    /// `ffn.gate.weight`, `[n_routed_experts, hidden]` f32 (`convert_v41` widens the bf16
    /// source to f32, matching V4's router projection `linear(x.float(), weight.float())`).
    pub gate_w: *const f32,
    pub bias: RouterBias,
    pub hc_attn: HyperConn,
    pub hc_ffn: HyperConn,
    /// Present iff this layer is one of the four KV sources (schedule `KV_SOURCES`).
    pub compressor: Option<CompressorWeights>,
    /// Present iff this layer is one of the eight index sources (schedule `INDEX_SOURCES`).
    pub indexer: Option<IndexerWeights>,
    /// Present iff this layer carries an Engram block (layers 1 and 14).
    pub engram: Option<EngramWeights>,
}

/// Place one compressor. `attn` is the layer's `layers.{l}.attn` prefix; `gated` is the
/// schedule's `compress_ratio > 1` and decides whether a `wgate` tensor exists at all.
fn place_compressor(
    tier: &mut DeviceTier,
    st: &Safetensors,
    attn: &str,
    gated: bool,
) -> Result<CompressorWeights> {
    let prefix = format!("{attn}.compressor");
    Ok(CompressorWeights {
        norm: place_f32(tier, st, &format!("{prefix}.norm.weight"))?,
        wgate: gated
            .then(|| place_f32(tier, st, &format!("{prefix}.wgate.weight")))
            .transpose()?,
        wkv: place_f32(tier, st, &format!("{prefix}.wkv.weight"))?,
    })
}

/// Place one layer's indexer. `owns_key` is the `kv_source && index_source` intersection the
/// checkpoint spells by writing `wk`/`k_norm` on exactly those four layers.
fn place_indexer(from: Fp8Source<'_>, attn: &str, owns_key: bool) -> Result<IndexerWeights> {
    let Fp8Source { tier, st, block } = from;
    let base = format!("{attn}.indexer");
    Ok(IndexerWeights {
        wq_b: place_fp8(tier, st, &format!("{base}.wq_b"), block)?,
        weights_proj: place_f32(tier, st, &format!("{base}.weights_proj.weight"))?,
        key: owns_key
            .then(|| -> Result<IndexKeyWeights> {
                Ok(IndexKeyWeights {
                    wk: place_f32(tier, st, &format!("{base}.wk.weight"))?,
                    k_norm: place_f32(tier, st, &format!("{base}.k_norm.weight"))?,
                })
            })
            .transpose()?,
    })
}

/// Place one Engram block's resident half. `lb` is the layer prefix (`layers.14`).
fn place_engram(from: Fp8Source<'_>, lb: &str) -> Result<EngramWeights> {
    let Fp8Source { tier, st, block } = from;
    let base = format!("{lb}.engram");
    Ok(EngramWeights {
        q: place_f32(tier, st, &format!("{base}.q_weight"))?,
        k: place_f32(tier, st, &format!("{base}.k_weight"))?,
        wkv: place_fp8(tier, st, &format!("{base}.wkv"), block)?,
    })
}

/// One layer's resident weights.
///
/// Driven off the schedule for the module's reason; the tensor names are literals because
/// that is what the census wrote.
fn place_layer(from: Fp8Source<'_>, cfg: &V41TextConfig, l: usize) -> Result<V41LayerPin> {
    let Fp8Source { tier, st, block } = from;
    let lb = format!("layers.{l}");
    let a = format!("{lb}.attn");
    let id = LayerId::new(l).with_context(|| format!("layer {l} is outside the text stack"))?;
    let ratio = compress_ratio(id);
    let mut fp8 = |p: &str| place_fp8(tier, st, &format!("{a}.{p}"), block);
    let (wq_a, wq_b, wkv, wo_a, wo_b) = (
        fp8("wq_a")?,
        fp8("wq_b")?,
        fp8("wkv")?,
        fp8("wo_a")?,
        fp8("wo_b")?,
    );
    let gate = format!("{lb}.ffn.gate");
    let kv_source = KV_SOURCES.contains(&l);
    Ok(V41LayerPin {
        attn_norm: place_f32(tier, st, &format!("{lb}.attn_norm.weight"))?,
        ffn_norm: place_f32(tier, st, &format!("{lb}.ffn_norm.weight"))?,
        attn_sink: place_f32(tier, st, &format!("{a}.attn_sink"))?,
        q_norm: place_f32(tier, st, &format!("{a}.q_norm.weight"))?,
        kv_norm: place_f32(tier, st, &format!("{a}.kv_norm.weight"))?,
        wq_a,
        wq_b,
        wkv,
        wo_a,
        wo_b,
        shared: place_shared(Fp8Source::new(tier, st, block), l, cfg.n_routed_experts)?,
        gate_w: place_f32(tier, st, &format!("{gate}.weight"))?,
        bias: RouterBias {
            text: read_bias(st, &format!("{gate}.bias"), cfg.n_routed_experts)?,
            vision: read_bias(st, &format!("{gate}.bias_vl"), cfg.n_routed_experts)?,
        },
        hc_attn: place_hc(tier, st, &format!("{lb}.hc_attn"))?,
        hc_ffn: place_hc(tier, st, &format!("{lb}.hc_ffn"))?,
        compressor: kv_source
            .then(|| place_compressor(tier, st, &a, ratio > 1))
            .transpose()?,
        indexer: INDEX_SOURCES
            .contains(&l)
            .then(|| place_indexer(Fp8Source::new(tier, st, block), &a, kv_source))
            .transpose()?,
        engram: engram_slot(id)
            .map(|_| place_engram(Fp8Source::new(tier, st, block), &lb))
            .transpose()?,
    })
}

/// Place every layer the artifact holds, in artifact order.
fn place_layers(
    from: Fp8Source<'_>,
    cfg: &V41TextConfig,
    range: &std::ops::Range<usize>,
) -> Result<Vec<V41LayerPin>> {
    let Fp8Source { tier, st, block } = from;
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        layers.push(place_layer(Fp8Source::new(tier, st, block), cfg, l)?);
    }
    Ok(layers)
}

/// The V4.1 resident weight set: the [`F4Pin`] skeleton over V4.1's layers. Its model level is
/// `embed`/`head`/`norm` and nothing else, hence `()`.
pub type V41Pin = F4Pin<V41LayerPin, ()>;

impl V41Pin {
    /// Build the V4.1 resident set and its routed streaming pool from the snapshot at `dir`.
    pub fn build(dir: &str, cfg: &V41TextConfig, pin: PinCfg<'_>) -> Result<Self> {
        let dims = F4Dims {
            layout: F4Layout::Snapshot,
            label: "V4.1",
            n_layers: cfg.num_hidden_layers,
            n_experts: cfg.n_routed_experts,
            hidden: cfg.hidden_size,
            moe_inter: cfg.moe_intermediate_size,
            vocab: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            top_k: cfg.num_experts_per_tok,
            rows: crate::moe_shared::MOE_BATCH_ROWS,
            fp8_block: QUANT_BLOCK,
        };
        F4Pin::assemble(dir, dims, pin, |from, range| {
            Ok(((), place_layers(from, cfg, range)?))
        })
    }
}
