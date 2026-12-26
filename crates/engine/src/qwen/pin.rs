//! Qwen3.8-Flash-Next resident weight pin and P6 residency decision (`QwenPin::build`).
//!
//! Places the resident BF16 trunk (embeddings, lm_head, GDN/QSA projections, hyper-connections,
//! shared experts, router gates, PLE projections) plus widened F32 norms/conv kernels into a
//! single `DeviceTier`, opens the evicting [`RoutedPool`] over the converted expert files in what
//! the budget leaves (P6), and opens the mmap-backed [`NgramTable`].
//!
//! Impossible budgets are refused at the door by [`PoolPlan::decide`] before any device allocation.

use super::gdn::GdnWeights;
use super::geometry::{Dims, PREFILL_CHUNK, Speculative, state_terms};
use super::ngram::NgramTable;
use super::qsa::QsaDeviceWeights;
use crate::device::{DeviceTier, as_le_bytes};
use crate::resident::{Batch, Bf16Weight, PinCfg, PoolPlan, log_residency, place_bf16};
use crate::routed::{PoolCfg, RoutedGeom, RoutedPool};
use anyhow::{Context as _, Result, ensure};
use rivoli_artifact::format::{Dtype, ExpertSet, Safetensors, SetDims};
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_core::num::bf16_to_f32;

/// Alignment + BF16→F32 widening slack on top of `resident.safetensors`.
const PIN_SLACK: usize = 64 << 20;

/// One Gated Residual hyper-connection wrapper (`attn_hyper_connection` or `mlp_hyper_connection`).
#[derive(Clone, Copy)]
pub struct GatedResidualWeights {
    /// `[hc_stream]` widened f32 (zero-centred RMSNorm: `(1 + w)`).
    pub hc_norm: *const f32,
    /// `[hc_lowrank, hc_stream]` bf16.
    pub mix_down: Bf16Weight,
    /// `[hc_stream, hc_lowrank]` bf16.
    pub mix_up: Bf16Weight,
    /// `[hc_count, hc_stream]` bf16.
    pub block_inject: Bf16Weight,
    /// `mix_down` then `block_inject`, one weight.
    pub down_inject: Bf16Weight,
}

/// Model-level final 4→1 hyper-connection collapse (`hyper_connection_mixer`, no `block_inject`).
#[derive(Clone, Copy)]
pub struct FinalMixerWeights {
    pub hc_norm: *const f32,
    pub mix_down: Bf16Weight,
    pub mix_up: Bf16Weight,
}

/// Resident weights for the PLE (hashed n-gram) injection at `ple_host_layer` (layer 1).
#[derive(Clone, Copy)]
pub struct PleWeights {
    /// `[hc_stream, hidden]` bf16.
    pub key_proj: Bf16Weight,
    /// `[hidden, hidden]` bf16.
    pub value_proj: Bf16Weight,
    /// `[hc_stream]` widened f32 (zero-centred).
    pub norm_key: *const f32,
    /// `[hc_stream]` widened f32 (zero-centred).
    pub norm_query: *const f32,
    /// `[hc_stream]` widened f32 (zero-centred).
    pub norm_conv: *const f32,
    /// `[hc_stream, ple_conv_taps]` widened f32 (dilated conv kernel, newest tap last).
    pub conv1d: *const f32,
}

/// Resident shared-expert + router weights on every MoE layer.
#[derive(Clone, Copy)]
pub struct MoeTrunkWeights {
    /// `[num_experts, hidden]` bf16 router gate (softmax, no bias).
    pub router: Bf16Weight,
    /// `[shared_inter, hidden]` bf16.
    pub shared_gate: Bf16Weight,
    /// `[shared_inter, hidden]` bf16.
    pub shared_up: Bf16Weight,
    /// `[hidden, shared_inter]` bf16.
    pub shared_down: Bf16Weight,
    /// `[1, hidden]` bf16 sigmoid gate over the shared expert output.
    pub shared_expert_gate: Bf16Weight,
    /// `router`, `shared_gate`, `shared_up`, `shared_expert_gate`: what reads the sublayer input.
    pub inputs: Bf16Weight,
    /// `inputs`, then the next decoder layer's `router`; `None` where no decoder layer follows.
    pub inputs_and_next: Option<Bf16Weight>,
}

/// Per-layer attention weight family.
#[derive(Clone, Copy)]
pub enum AttnWeights {
    Gdn(GdnWeights),
    Qsa(QsaDeviceWeights),
}

/// One decoder layer's resident weights.
pub struct QwenLayerPin {
    pub attn_hc: GatedResidualWeights,
    pub mlp_hc: GatedResidualWeights,
    pub attn: AttnWeights,
    pub moe: MoeTrunkWeights,
}

/// What the draft layer has beside its [`QwenLayerPin`]: the two projections that join the trunk's
/// residual to the next token's embedding, and its own 4→1 mixer.
#[derive(Clone, Copy)]
pub struct MtpWeights {
    /// `[hidden, hidden]` bf16, both.
    pub fc_embedding: Bf16Weight,
    pub fc_hidden: Bf16Weight,
    /// `[hidden]` widened f32 (zero-centred).
    pub norm_embedding: *const f32,
    /// `[hc_stream]` widened f32 (zero-centred): ONE norm over all four streams.
    pub norm_hidden: *const f32,
    pub mixer: FinalMixerWeights,
}

/// Complete Qwen3.8-Flash-Next weight pin: resident tier, routed expert pool, and n-gram table.
pub struct QwenPin {
    /// Owns the VMM every weight pointer this pin hands out points into: never read, and it must
    /// outlive them, so it is a field rather than a local in [`QwenPin::build`].
    #[allow(dead_code)]
    tier: DeviceTier,
    pub(super) d: Dims,
    pub embed: Bf16Weight,
    pub lm_head: Bf16Weight,
    pub final_mixer: FinalMixerWeights,
    pub ple: PleWeights,
    /// The decoder's layers, then the draft layer when `mtp` is there.
    pub layers: Vec<QwenLayerPin>,
    pub mtp: Option<MtpWeights>,
    /// Every expert, evicting: whatever the budget holds, warm from the first layers on.
    pub pool: RoutedPool,
    /// Owns the descriptors `pool` reads through.
    _experts: ExpertSet,
    pub ngram: NgramTable,
}

impl QwenPin {
    /// Open `dir`, compute the P6 residency partition against `pin.capacity` and `max_ctx`
    /// (charging resident weights, GDN recurrent state, QSA KV + indexer caches, scratch, one
    /// step's experts and the fetch ring), refuse impossible budgets before allocating, then place
    /// weights, fill the expert pool and open the n-gram table.
    pub fn build(
        dir: &str,
        cfg: &QwenTextConfig,
        pin: PinCfg<'_>,
        (max_ctx, speculative): (usize, Speculative),
    ) -> Result<Self> {
        let d = Dims::from_config(cfg)?;
        let res_path = format!("{dir}/resident.safetensors");
        let draft_path = format!("{dir}/drafter/resident.safetensors");
        let len = |path: &str| -> Result<usize> {
            let meta = std::fs::metadata(path).with_context(|| format!("stat {path}"))?;
            Ok(meta.len() as usize)
        };
        let draft_len = match speculative.0 {
            true => len(&draft_path).context("--mtp needs the artifact's drafter/")?,
            false => 0,
        };
        let tier_cap = len(&res_path)? + draft_len + PIN_SLACK;

        let extent = (max_ctx, speculative);
        let experts = open_experts(dir, cfg, speculative)?;
        let geom = RoutedGeom::new(&experts)?;
        let plan = plan_pool(cfg, pin, extent, (&experts, &geom, tier_cap))?;

        let st = Safetensors::open_file(&res_path).with_context(|| format!("open {res_path}"))?;
        let mut tier = DeviceTier::new(tier_cap)?;

        let embed = place_bf16(&mut tier, &st, "model.language_model.embed_tokens.weight")?;
        let lm_head = place_bf16(&mut tier, &st, "lm_head.weight")?;
        let final_mixer = place_final_mixer(&mut tier, &st, "model.language_model")?;
        let ple = place_ple(&mut tier, &st, d.ple_host)?;
        let ngram_scale = ngram_scale(&st, d.ple_host)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (l, moe) in place_moe_trunks(&mut tier, &st, 0..cfg.n_layers)? {
            let sparse = cfg.layer_is_sparse_attention(l)?;
            layers.push(place_layer(&mut tier, &st, (l, sparse), moe)?);
        }
        let mtp = match speculative.0 {
            true => {
                let st = Safetensors::open_file(&draft_path)
                    .with_context(|| format!("open {draft_path}"))?;
                for (l, moe) in place_moe_trunks(&mut tier, &st, cfg.n_layers..cfg.n_layers + 1)? {
                    layers.push(place_layer(&mut tier, &st, (l, true), moe)?);
                }
                Some(place_mtp(&mut tier, &st)?)
            }
            false => None,
        };

        let mut pool = RoutedPool::new(plan, geom)?;
        pool.preload_fitting()?;
        let ngram = NgramTable::open(dir, cfg, ngram_scale)?;

        Ok(Self {
            tier,
            d,
            embed,
            lm_head,
            final_mixer,
            ple,
            layers,
            mtp,
            pool,
            _experts: experts,
            ngram,
        })
    }
}

/// The scale of the n-gram table hosted at layer `host`.
fn ngram_scale(st: &Safetensors, host: usize) -> Result<f32> {
    let ple = format!("model.language_model.layers.{host}.ple");
    read_bf16_scalar(
        st,
        &format!("{ple}.ple_embedding.ngram_embedding.weight_scale"),
    )
}

/// The routed experts `convert_qwen` wrote: one file a layer, the draft layer's under `drafter/`.
fn open_experts(dir: &str, cfg: &QwenTextConfig, speculative: Speculative) -> Result<ExpertSet> {
    let layers = 0..speculative.moe_layers(cfg);
    let file = |l: usize| {
        let sub = if l < cfg.n_layers { "" } else { "drafter/" };
        format!("{dir}/{sub}L{l:02}.experts.safetensors").into()
    };
    let files: Vec<std::path::PathBuf> = layers.clone().map(file).collect();
    let dims = SetDims::new(layers, cfg.num_experts, cfg.hidden, cfg.moe_inter);
    ExpertSet::open_fp8_files(&files, dims).with_context(|| format!("routed experts of {dir}"))
}

/// Compute and log the pool's share of `pin.capacity` before any device allocation.
///
/// The prefill's chunk scratch is charged with the rest: a budget that cannot hold it is refused
/// now, not by an OOM in the middle of a prompt.
fn plan_pool<'a>(
    cfg: &QwenTextConfig,
    pin: PinCfg<'a>,
    extent: (usize, Speculative),
    (experts, geom, tier_cap): (&ExpertSet, &RoutedGeom, usize),
) -> Result<PoolCfg<'a>> {
    // The n-gram table is exempt from the floor. The pin is a function of FREE memory (P6), and
    // the table is a read-only file mapping: the kernel takes its clean pages back under pressure
    // and rereads them, which costs time and never text (P4). Charging it would unpin experts, or
    // refuse a budget that runs, for memory the run can always give up. The chunk walk's host
    // staging (`ChunkHost`, about 0.1 GiB) is not charged either: it is anonymous memory of a fixed
    // size, which the operating system's share outside the budget holds.
    let state = state_terms(cfg, extent)?;
    let batch = Batch::union(cfg.top_k, extent.1.step_rows(), 0, geom.pool_stride())?;
    let (placement, pool) = PoolPlan::for_set("qwen", experts, tier_cap, batch)
        .with_state(state.total())
        .decide(pin, geom)?;
    let pinned = (placement.pinned.len(), batch.unit_bytes);
    log_residency("qwen", tier_cap, experts, pinned);
    let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    tracing::info!(
        "qwen state: KV+state {:.2} GiB, scratch {:.2} GiB, chunk scratch {:.3} GiB for \
         C={PREFILL_CHUNK} rows",
        gib(state.kv_and_state),
        gib(state.trunk_scratch + state.qsa_scratch),
        gib(state.chunk_scratch),
    );
    Ok(pool)
}

/// Widen a BF16 tensor from `st` into f32 and place it into `tier`.
fn place_bf16_as_f32(
    tier: &mut DeviceTier,
    st: &Safetensors,
    name: &str,
    add_one: bool,
) -> Result<*const f32> {
    let (bytes, _) = st.typed(name, Dtype::Bf16)?;
    let vals: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|c| {
            let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            if add_one { v + 1.0 } else { v }
        })
        .collect();
    Ok(tier.place(as_le_bytes(&vals))? as *const f32)
}

fn read_bf16_scalar(st: &Safetensors, name: &str) -> Result<f32> {
    let (bytes, shape) = st.typed(name, Dtype::Bf16)?;
    ensure!(
        shape == [1] && bytes.len() == 2,
        "{name}: expected BF16 [1], got {shape:?} ({} B)",
        bytes.len()
    );
    Ok(bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])))
}

fn place_hc(tier: &mut DeviceTier, st: &Safetensors, prefix: &str) -> Result<GatedResidualWeights> {
    let mix_down = place_bf16(tier, st, &format!("{prefix}.input_mix_weight_down.weight"))?;
    let block_inject = place_bf16(tier, st, &format!("{prefix}.block_inject_weight.weight"))?;
    Ok(GatedResidualWeights {
        hc_norm: place_bf16_as_f32(tier, st, &format!("{prefix}.hc_norm.weight"), false)?,
        mix_down,
        mix_up: place_bf16(tier, st, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block_inject,
        down_inject: Bf16Weight::stacked(&[mix_down, block_inject])?,
    })
}

/// The draft layer's own tensors, from `drafter/resident.safetensors`.
fn place_mtp(tier: &mut DeviceTier, st: &Safetensors) -> Result<MtpWeights> {
    let mut norm =
        |n: &str| place_bf16_as_f32(tier, st, &format!("mtp.pre_fc_norm_{n}.weight"), false);
    let (norm_embedding, norm_hidden) = (norm("embedding")?, norm("hidden")?);
    Ok(MtpWeights {
        fc_embedding: place_bf16(tier, st, "mtp.fc_embedding.weight")?,
        fc_hidden: place_bf16(tier, st, "mtp.fc_hidden.weight")?,
        norm_embedding,
        norm_hidden,
        mixer: place_final_mixer(tier, st, "mtp")?,
    })
}

fn place_final_mixer(
    tier: &mut DeviceTier,
    st: &Safetensors,
    at: &str,
) -> Result<FinalMixerWeights> {
    let p = format!("{at}.hyper_connection_mixer");
    Ok(FinalMixerWeights {
        hc_norm: place_bf16_as_f32(tier, st, &format!("{p}.hc_norm.weight"), false)?,
        mix_down: place_bf16(tier, st, &format!("{p}.input_mix_weight_down.weight"))?,
        mix_up: place_bf16(tier, st, &format!("{p}.input_mix_weight_up.weight"))?,
    })
}

fn place_ple(tier: &mut DeviceTier, st: &Safetensors, host: usize) -> Result<PleWeights> {
    let p = format!("model.language_model.layers.{host}.ple");
    Ok(PleWeights {
        key_proj: place_bf16(tier, st, &format!("{p}.key_proj.weight"))?,
        value_proj: place_bf16(tier, st, &format!("{p}.value_proj.weight"))?,
        norm_key: place_bf16_as_f32(tier, st, &format!("{p}.norm_key.weight"), false)?,
        norm_query: place_bf16_as_f32(tier, st, &format!("{p}.norm_query.weight"), false)?,
        norm_conv: place_bf16_as_f32(tier, st, &format!("{p}.norm_conv.weight"), false)?,
        conv1d: place_bf16_as_f32(tier, st, &format!("{p}.conv1d.weight"), false)?,
    })
}

fn place_layer(
    tier: &mut DeviceTier,
    st: &Safetensors,
    (l, sparse_attention): (usize, bool),
    moe: MoeTrunkWeights,
) -> Result<QwenLayerPin> {
    let p = format!("model.language_model.layers.{l}");
    let attn_hc = place_hc(tier, st, &format!("{p}.attn_hyper_connection"))?;
    let mlp_hc = place_hc(tier, st, &format!("{p}.mlp_hyper_connection"))?;
    Ok(QwenLayerPin {
        attn_hc,
        mlp_hc,
        attn: place_attention(tier, st, &p, sparse_attention)?,
        moe,
    })
}

/// Layer `p`'s attention projections and norms, of the kind the layer has.
fn place_attention(
    tier: &mut DeviceTier,
    st: &Safetensors,
    p: &str,
    sparse_attention: bool,
) -> Result<AttnWeights> {
    Ok(if sparse_attention {
        let a = format!("{p}.self_attn");
        AttnWeights::Qsa(QsaDeviceWeights {
            q_proj: place_bf16(tier, st, &format!("{a}.q_proj.weight"))?.packed,
            k_proj: place_bf16(tier, st, &format!("{a}.k_proj.weight"))?.packed,
            v_proj: place_bf16(tier, st, &format!("{a}.v_proj.weight"))?.packed,
            o_proj: place_bf16(tier, st, &format!("{a}.o_proj.weight"))?.packed,
            q_norm: place_bf16_as_f32(tier, st, &format!("{a}.q_norm.weight"), false)?,
            k_norm: place_bf16_as_f32(tier, st, &format!("{a}.k_norm.weight"), false)?,
            index_qk_proj: place_bf16(tier, st, &format!("{a}.indexer.index_qk_proj.weight"))?
                .packed,
            idx_q_norm: place_bf16_as_f32(
                tier,
                st,
                &format!("{a}.indexer.q_layernorm.weight"),
                false,
            )?,
            // Pre-shifted by +1.0 for `launch_index_pool_norm_f32` (zero-centred -> bare w).
            idx_k_norm_one_plus_w: place_bf16_as_f32(
                tier,
                st,
                &format!("{a}.indexer.k_layernorm.weight"),
                true,
            )?,
        })
    } else {
        let a = format!("{p}.linear_attn");
        let mut proj = |n: &str| place_bf16(tier, st, &format!("{a}.in_proj_{n}.weight"));
        let (in_proj_qkv, in_proj_z) = (proj("qkv")?, proj("z")?);
        let (in_proj_a, in_proj_b) = (proj("a")?, proj("b")?);
        AttnWeights::Gdn(GdnWeights {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            in_proj: Bf16Weight::stacked(&[in_proj_qkv, in_proj_z, in_proj_a, in_proj_b])?,
            conv1d: place_bf16_as_f32(tier, st, &format!("{a}.conv1d.weight"), false)?,
            a_log: place_bf16_as_f32(tier, st, &format!("{a}.A_log"), false)?,
            dt_bias: place_bf16_as_f32(tier, st, &format!("{a}.dt_bias"), false)?,
            // Ones-centred output norm (trap T1): bare `w`, no +1 offset.
            norm: place_bf16_as_f32(tier, st, &format!("{a}.norm.weight"), false)?,
            out_proj: place_bf16(tier, st, &format!("{a}.out_proj.weight"))?,
        })
    })
}

/// The router, the shared expert and its gate of each of `layers`. What reads a sublayer input is
/// placed back to back over all of them, so that a layer's launch can run on into the next router.
fn place_moe_trunks(
    tier: &mut DeviceTier,
    st: &Safetensors,
    layers: std::ops::Range<usize>,
) -> Result<Vec<(usize, MoeTrunkWeights)>> {
    let mut place = |l: usize, n: &str| {
        place_bf16(
            tier,
            st,
            &format!("model.language_model.layers.{l}.mlp.{n}.weight"),
        )
    };
    let mut inputs = Vec::with_capacity(layers.len());
    for l in layers.clone() {
        inputs.push([
            place(l, "gate")?,
            place(l, "shared_expert.gate_proj")?,
            place(l, "shared_expert.up_proj")?,
            place(l, "shared_expert_gate")?,
        ]);
    }
    let trunk = |(i, l): (usize, usize)| {
        let own @ [router, shared_gate, shared_up, shared_expert_gate] = inputs[i];
        let all = Bf16Weight::stacked(&own)?;
        let next = inputs.get(i + 1).map(|n| Bf16Weight::stacked(&[all, n[0]]));
        let trunk = MoeTrunkWeights {
            router,
            shared_gate,
            shared_up,
            shared_down: place(l, "shared_expert.down_proj")?,
            shared_expert_gate,
            inputs: all,
            inputs_and_next: next.transpose()?,
        };
        Ok((l, trunk))
    };
    layers.enumerate().map(trunk).collect()
}
