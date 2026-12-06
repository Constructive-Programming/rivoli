//! The V4.1 resident set (attention core, hyper-connections, the fp8 shared expert, the
//! layered KV/index producers and the two Engram blocks) plus the `.f4` routed pool.
//!
//! Same ONE re-architecture as [`crate::v4::pin`] and [`crate::glm::pin`]: the pin enumerates
//! its streamable units (the routed experts, layer-major), states its
//! [`Floor`](rivoli_core::residency::Floor) through
//! [`PoolPlan`](crate::resident::PoolPlan), and EXECUTES the
//! [`Partition`](rivoli_core::residency::Partition) that `partition()` returns. A budget below
//! the floor is a refusal with the arithmetic in it, at startup, before any device allocation
//! (P6). Opening the pool is the LAST thing `build` does, because the resident tier is the
//! allocation that must not fail.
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

use super::ROWS;
use crate::{
    device::DeviceTier,
    resident::{
        Batch, Bf16Weight, Fp8Mlp, Fp8Source, Fp8Weight, HyperConn, PinCfg, PoolPlan, head_spec,
        no_bf16_weight, place_bf16, place_f32, place_fp8, safetensors_bytes, split_offload,
        stream_units, tier_after_offload, try_offload_bf16_head,
    },
    routed::{RoutedGeom, RoutedPool},
    secondary::SecondaryHead,
    secondary_moe::{SecondaryMoETier, TierCfg, TierRequest, plan_tier},
};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::{
    format::{Dtype, ExpertSet, FormatMeta, RoutedFmt, Safetensors, SetDims, f4_layer_range},
    quant::{V4_PROJ, f4::f4_expert_stride},
    v41_config::{QUANT_BLOCK, V41TextConfig},
};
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
    /// experts only. [`V4_PROJ`]'s `[w1, w3, w2]` order is gate/up/down.
    pub shared: Fp8Mlp,
    /// `ffn.gate.weight`, `[n_routed_experts, hidden]` bf16. The router's projection — the
    /// reference calls `linear(x.float(), self.weight.float())`, so the checkpoint's bf16 is
    /// widened on the fly; this arm hands the bf16 to the GEMV and lets the kernel read it.
    pub gate_w: Bf16Weight,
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

/// The V4.1 resident weight set, plus the validated `.f4` routed-expert source and its pool.
pub struct V41Pin {
    /// The resident weight slab. Never read through after `build` — held purely as the RAII
    /// owner of the VMM allocation every resident pointer points into.
    #[allow(dead_code)]
    tier: DeviceTier,
    /// `[vocab, hidden]` bf16. See [`Bf16Weight`] — exposed, not consumed.
    pub embed: Bf16Weight,
    /// `head.weight`, `[vocab, hidden]` bf16. Null when the head was offloaded;
    /// [`Self::secondary_head`] is then its reader.
    pub head: Bf16Weight,
    /// Present when the head (and its weight upload) went to a secondary device.
    pub secondary_head: Option<SecondaryHead>,
    pub final_norm: *const f32,
    /// The `.f4` set: fd owner for the routed pool's `(fd, begin, len)` read table, and the
    /// thing whose headers and lengths were validated at startup rather than at the first miss.
    #[allow(dead_code)]
    f4: ExpertSet,
    /// Artifact order, so `layers[0]` is [`Self::range`]`.start` — which is not always 0.
    /// Private, and reachable only through [`Self::layer`], because an absolute layer id used
    /// as a direct index reads the wrong layer's weights and never fails.
    layers: Vec<V41LayerPin>,
    range: std::ops::Range<usize>,
    /// The routed FP4 streaming pool. Not optional: the shipped set is 40 layers × 384
    /// experts and cannot be resident on any configuration this machine has.
    pub routed: RoutedPool,
    /// Option 2's expert half: a static slice of the routed experts on the second device.
    /// `None` on every single-GPU run, under `--trace`, and when the primary holds them all.
    pub secondary_moe: Option<SecondaryMoETier>,
}

/// Alignment slack added to the tier cap before the partition.
///
/// `DeviceTier::place` starts every reservation at the next 256-byte boundary, so total
/// padding is under 256 B per placement; V4.1 places ~40 tensors a layer over 40 layers plus
/// three model-level ones, i.e. under 0.5 MB. 16 MiB is ~30× that bound — and it is a TRADE,
/// because every over-counted byte comes out of the pool.
const SLACK: usize = 16 << 20;

/// Place one hyper-connection triple. `base` is the tensor-name PREFIX (`layers.3.hc_attn`).
fn place_hc(tier: &mut DeviceTier, st: &Safetensors, base: &str) -> Result<HyperConn> {
    let mut table = |suffix: &str| place_f32(tier, st, &format!("{base}{suffix}"));
    Ok(HyperConn {
        base: table("_base")?,
        func: table("_fn")?,
        scale: table("_scale")?,
    })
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

/// Place one layer's always-resident fp8 shared expert.
///
/// The slot meanings must match [`Fp8Mlp`]'s FIELDS rather than the tensors' names, which is
/// what [`V4_PROJ`]'s `[w1, w3, w2]` order carries: gate/up/down against w1/w3/w2.
fn place_shared(from: Fp8Source<'_>, l: usize) -> Result<Fp8Mlp> {
    let Fp8Source { tier, st, block } = from;
    let base = format!("layers.{l}.ffn.shared_experts");
    let [gate, up, down] = V4_PROJ.map(|p| place_fp8(tier, st, &format!("{base}.{p}"), block));
    Ok(Fp8Mlp {
        gate: gate?,
        up: up?,
        down: down?,
    })
}

/// Read one router bias HOST-side, refusing an extent the top-k would index past.
///
/// The length check is the whole point of reading it here rather than placing it: the device
/// placement would check the tensor's byte span, which a `[n_experts]` shape disagrees with
/// only if the header lies, while the consumer indexes `0..n_experts` regardless.
fn read_bias(st: &Safetensors, name: &str, n_experts: usize) -> Result<Vec<f32>> {
    let (raw, _) = st.typed(name, Dtype::F32)?;
    let bias = rivoli_artifact::quant::read_f32(raw);
    ensure!(
        bias.len() == n_experts,
        "{name} has {} entries, expected {n_experts}",
        bias.len()
    );
    Ok(bias)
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
        shared: place_shared(Fp8Source::new(tier, st, block), l)?,
        gate_w: place_bf16(tier, st, &format!("{gate}.weight"))?,
        bias: RouterBias {
            text: read_bias(st, &format!("{gate}.bias"), cfg.n_routed_experts)?,
            vision: read_bias(st, &format!("{gate}.bias_vl"), cfg.n_routed_experts)?,
        },
        hc_attn: place_hc(tier, st, &format!("{lb}.hc_attn"))?,
        hc_ffn: place_hc(tier, st, &format!("{lb}.hc_ffn"))?,
        compressor: (ratio > 0)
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

/// The three model-level tensors, placed.
///
/// `offload_head` keeps the head's bytes out of the primary tier but leaves `final_norm` here:
/// the head tail runs the final RMSNorm on the primary so the secondary sees exactly the
/// bytes `launch_rmsnorm_batch` would have handed the GEMM — V4's bit-identity argument,
/// unchanged because the two arms share the head kernels.
struct Globals {
    embed: Bf16Weight,
    head: Bf16Weight,
    final_norm: *const f32,
}

impl Globals {
    fn place(tier: &mut DeviceTier, st: &Safetensors, offload_head: bool) -> Result<Self> {
        let head = offload_head
            .then(|| place_bf16(tier, st, "head.weight"))
            .transpose()?
            .unwrap_or_else(no_bf16_weight);
        Ok(Self {
            embed: place_bf16(tier, st, "embed.weight")?,
            head,
            final_norm: place_f32(tier, st, "norm.weight")?,
        })
    }
}

/// The artifact's open handles and the facts its manifest states.
///
/// A struct rather than five `let`s in [`V41Pin::build`] for [`Globals`]'s reason: `build`
/// already owns the offload, the partition and the pool, and every tensor name it also spells
/// is one more thing in a function whose subject is the DECISION.
struct Artifact {
    range: std::ops::Range<usize>,
    st: Safetensors,
    f4: ExpertSet,
    geom: RoutedGeom,
    /// The artifact's declared fp8 block, checked equal to [`QUANT_BLOCK`].
    block: usize,
}

impl Artifact {
    /// Open the resident file and the routed set, and refuse a block this arm cannot decode.
    ///
    /// Every quantized projection on this path quantizes its ACTIVATION at the same block its
    /// WEIGHT was quantized on, so the layer loop reads the compiled-in constant while the
    /// weights carry the file's number. If the two disagreed, every fp8 GEMV would tile its
    /// activation against the wrong scale grid: right addresses, wrong arithmetic.
    fn open(dir: &str, cfg: &V41TextConfig) -> Result<Self> {
        let block = FormatMeta::load(dir)?.fp8_block;
        ensure!(
            block == QUANT_BLOCK,
            "this artifact declares an fp8 block of {block}; the V4.1 layer loop quantizes \
             activations at {QUANT_BLOCK} and the two must be the same number"
        );
        let range = f4_layer_range(dir, cfg.num_hidden_layers)?;
        let st = Safetensors::open_dir(dir)?;
        let dims = SetDims::new(
            range.clone(),
            cfg.n_routed_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
        );
        let f4 = ExpertSet::open_routed(dir, RoutedFmt::F4, dims)?;
        let geom = RoutedGeom::new(&f4).context("v4.1 routed geometry")?;
        Ok(Self {
            range,
            st,
            f4,
            geom,
            block,
        })
    }
}

impl V41Pin {
    /// Build the V4.1 resident set and its `.f4` streaming pool from artifact directory `dir`.
    pub fn build(dir: &str, cfg: &V41TextConfig, pin: PinCfg<'_>) -> Result<Self> {
        let art = Artifact::open(dir, cfg)?;
        let spec = head_spec(cfg.hidden_size, cfg.vocab_size, cfg.rms_norm_eps as f32);
        let (secondary_head, freed) = split_offload(try_offload_bf16_head(
            pin.secondary_gpu,
            &art.st,
            ("norm.weight", "head.weight"),
            spec,
        )?);
        // The freed primary bytes leave the resident set BEFORE the partition, because that
        // is the GTT the pinned `.f4` experts are sized from (P6).
        let resident = safetensors_bytes(dir, None)?;
        let tier_cap = tier_after_offload(resident, freed)? + SLACK;
        let unit = art.f4.expert_slot();
        let units = stream_units(art.range.len() * cfg.n_routed_experts, unit);
        let batch = Batch::union(cfg.num_experts_per_tok, ROWS, 0, unit)?;
        let (placement, pool) = PoolPlan::new("V4.1", &units, tier_cap, batch).decide(pin)?;
        let routed_total = (art.range.len() * cfg.n_routed_experts) as u64
            * f4_expert_stride(cfg.hidden_size, cfg.moe_intermediate_size) as u64;
        let pct = 100.0 * (placement.pinned.len() * unit) as f64 / routed_total.max(1) as f64;
        tracing::info!(
            "v4.1 resident {:.2} GiB layers [{}, {}); routed {:.2} GiB ({pct:.1}% resident)",
            resident as f64 / (1u64 << 30) as f64,
            art.range.start,
            art.range.end,
            routed_total as f64 / (1u64 << 30) as f64,
        );
        let mut tier = DeviceTier::new(tier_cap)?;
        let g = Globals::place(&mut tier, &art.st, secondary_head.is_some())?;
        let layers = place_layers(
            Fp8Source::new(&mut tier, &art.st, art.block),
            cfg,
            &art.range,
        )?;
        let tier_cfg = TierCfg {
            hidden: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            max_k: cfg.num_experts_per_tok,
        };
        let req = TierRequest {
            set: &art.f4,
            cfg: tier_cfg,
            pinned: placement.pinned.len(),
            enabled: pin.secondary_gpu && pin.trace_path.is_none(),
        };
        let secondary_moe = plan_tier(req)?;
        Ok(Self {
            routed: RoutedPool::new(pool, art.geom)?,
            secondary_moe,
            range: art.range,
            layers,
            f4: art.f4,
            final_norm: g.final_norm,
            secondary_head,
            head: g.head,
            embed: g.embed,
            tier,
        })
    }

    /// Absolute layer range held by this V4.1 pin.
    pub fn layer_range(&self) -> std::ops::Range<usize> {
        self.range.clone()
    }
    /// Resident weights for absolute layer `layer_id`.
    pub fn layer(&self, layer_id: usize) -> Result<&V41LayerPin> {
        let idx = layer_id
            .checked_sub(self.range.start)
            .filter(|&i| i < self.layers.len())
            .with_context(|| {
                format!(
                    "layer {layer_id} outside [{}, {})",
                    self.range.start, self.range.end
                )
            })?;
        Ok(&self.layers[idx])
    }
}
