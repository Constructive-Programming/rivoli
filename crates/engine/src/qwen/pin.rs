//! Qwen3.8-Flash-Next resident weight pin and P6 residency decision (`QwenPin::build`).
//!
//! Places the resident BF16 trunk (embeddings, lm_head, GDN/QSA projections, hyper-connections,
//! shared experts, router gates, PLE projections) plus widened F32 norms/conv kernels into a
//! single `DeviceTier`, opens the safetensors-backed [`Fp8ExpertPool`] sized by
//! `rivoli_core::residency::partition` (P6), and opens the mmap-backed [`NgramTable`].
//!
//! Impossible budgets are refused at the door via `partition()` before any device allocation.

use super::gdn::GdnWeights;
use super::geometry::{ChunkGeom, Dims};
use super::ngram::NgramTable;
use super::pool::{Fp8ExpertPool, PoolPolicyCfg};
use super::qsa::QsaDeviceWeights;
use crate::device::{DeviceTier, as_le_bytes};
use crate::resident::{Bf16Weight, PinCfg, place_bf16, stream_units};
use anyhow::{Context as _, Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_core::num::bf16_to_f32;
use rivoli_core::residency::{Bytes, Floor, Partition, Refusal, partition};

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

/// Complete Qwen3.8-Flash-Next weight pin: resident tier, FP8 expert pool, and n-gram table.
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
    pub layers: Vec<QwenLayerPin>,
    pub pool: Fp8ExpertPool,
    pub ngram: NgramTable,
}

impl QwenPin {
    /// Open `dir`, compute the P6 residency partition against `pin.capacity` and `max_ctx`
    /// (charging resident weights, GDN recurrent state, QSA KV + indexer caches, scratch, and
    /// `top_k` streaming slots), refuse impossible budgets before allocating, then place weights
    /// and open the FP8 expert pool and n-gram table.
    pub fn build(
        dir: &str,
        cfg: &QwenTextConfig,
        pin: PinCfg<'_>,
        max_ctx: usize,
    ) -> Result<Self> {
        let d = Dims::from_config(cfg)?;
        let res_path = format!("{dir}/resident.safetensors");
        let tier_cap = std::fs::metadata(&res_path)
            .with_context(|| format!("stat {res_path}"))?
            .len() as usize
            + PIN_SLACK;
        let placement = plan_partition(PartitionPlan {
            d: &d,
            cfg,
            pin,
            max_ctx,
            tier_cap,
        })?;

        let st = Safetensors::open_file(&res_path).with_context(|| format!("open {res_path}"))?;
        let mut tier = DeviceTier::new(tier_cap)?;

        let embed = place_bf16(&mut tier, &st, "model.language_model.embed_tokens.weight")?;
        let lm_head = place_bf16(&mut tier, &st, "lm_head.weight")?;
        let final_mixer = place_final_mixer(&mut tier, &st)?;
        let ple = place_ple(&mut tier, &st, d.ple_host)?;
        let ngram_scale = read_bf16_scalar(
            &st,
            &format!(
                "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.weight_scale",
                d.ple_host
            ),
        )?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(place_layer(&mut tier, &st, cfg, l)?);
        }

        let policy_cfg = PoolPolicyCfg {
            pinned: &placement.pinned,
            cache_policy: pin.cache_policy,
            two_q: pin.two_q,
        };
        let pool = Fp8ExpertPool::open(dir, cfg, policy_cfg)?;
        let ngram = NgramTable::open(dir, cfg, ngram_scale)?;

        Ok(Self {
            tier,
            d,
            embed,
            lm_head,
            final_mixer,
            ple,
            layers,
            pool,
            ngram,
        })
    }
}

/// Inputs to the P6 partition: composed geometry, validated config, pool knobs, and resident bytes.
struct PartitionPlan<'a> {
    d: &'a Dims,
    cfg: &'a QwenTextConfig,
    pin: PinCfg<'a>,
    max_ctx: usize,
    tier_cap: usize,
}

/// Compute and log the P6 residency partition against `pin.capacity` before any device allocation.
fn plan_partition(plan: PartitionPlan<'_>) -> Result<Partition> {
    let PartitionPlan {
        d,
        cfg,
        pin,
        max_ctx,
        tier_cap,
    } = plan;
    let (qsa_kv, qsa_scratch) = d.qsa_bytes(cfg, max_ctx)?;
    let gdn_state = d.gdn_state_bytes();
    let trunk_scratch = d.trunk_scratch_bytes(cfg.vocab);
    // The layer-major prefill's chunk scratch is charged HERE, not allocated hopefully: a
    // budget that cannot hold it is refused by `partition` before any device allocation rather
    // than by an OOM in the middle of a prompt or — worse — by silently shrinking the chunk.
    let chunk_scratch = ChunkGeom::new(d).bytes();
    let slot_unit = Fp8ExpertPool::slot_bytes(cfg.hidden, cfg.moe_inter);

    let floor = Floor {
        always_resident: Bytes(tier_cap as u64),
        kv_at_max_ctx: Bytes((qsa_kv + gdn_state) as u64),
        scratch: Bytes((trunk_scratch + qsa_scratch + chunk_scratch) as u64),
        slot_bytes: Bytes((cfg.top_k * slot_unit) as u64),
    };
    let total_experts = cfg.n_layers * cfg.num_experts;
    let units = stream_units(total_experts, slot_unit);
    let placement = partition(&units, Bytes(pin.capacity as u64), floor)
        .map_err(|r: Refusal| anyhow::anyhow!("{r} (qwen pin, --max-mem)"))?;

    let n_slots = cfg.top_k + placement.pinned.len();
    tracing::info!(
        "qwen partition: {} of {} FP8 experts pinned resident ({} total slots = {} streaming + {} pinned, \
         policy {}, resident {:.2} GiB, KV+state {:.2} GiB, scratch {:.2} GiB)",
        placement.pinned.len(),
        total_experts,
        n_slots,
        cfg.top_k,
        placement.pinned.len(),
        pin.cache_policy,
        tier_cap as f64 / (1u64 << 30) as f64,
        (qsa_kv + gdn_state) as f64 / (1u64 << 30) as f64,
        (trunk_scratch + qsa_scratch) as f64 / (1u64 << 30) as f64,
    );
    tracing::info!(
        "qwen chunk scratch: {:.3} GiB for C={} rows (layer-major prefill, charged to the floor)",
        chunk_scratch as f64 / (1u64 << 30) as f64,
        super::geometry::PREFILL_CHUNK,
    );
    Ok(placement)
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

fn place_hc(
    tier: &mut DeviceTier,
    st: &Safetensors,
    prefix: &str,
) -> Result<GatedResidualWeights> {
    Ok(GatedResidualWeights {
        hc_norm: place_bf16_as_f32(tier, st, &format!("{prefix}.hc_norm.weight"), false)?,
        mix_down: place_bf16(tier, st, &format!("{prefix}.input_mix_weight_down.weight"))?,
        mix_up: place_bf16(tier, st, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block_inject: place_bf16(tier, st, &format!("{prefix}.block_inject_weight.weight"))?,
    })
}

fn place_final_mixer(tier: &mut DeviceTier, st: &Safetensors) -> Result<FinalMixerWeights> {
    let p = "model.language_model.hyper_connection_mixer";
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
    cfg: &QwenTextConfig,
    l: usize,
) -> Result<QwenLayerPin> {
    let p = format!("model.language_model.layers.{l}");
    let attn_hc = place_hc(tier, st, &format!("{p}.attn_hyper_connection"))?;
    let mlp_hc = place_hc(tier, st, &format!("{p}.mlp_hyper_connection"))?;
    let attn = if cfg.layer_is_sparse_attention(l)? {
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
        AttnWeights::Gdn(GdnWeights {
            in_proj_qkv: place_bf16(tier, st, &format!("{a}.in_proj_qkv.weight"))?,
            in_proj_z: place_bf16(tier, st, &format!("{a}.in_proj_z.weight"))?,
            in_proj_a: place_bf16(tier, st, &format!("{a}.in_proj_a.weight"))?,
            in_proj_b: place_bf16(tier, st, &format!("{a}.in_proj_b.weight"))?,
            conv1d: place_bf16_as_f32(tier, st, &format!("{a}.conv1d.weight"), false)?,
            a_log: place_bf16_as_f32(tier, st, &format!("{a}.A_log"), false)?,
            dt_bias: place_bf16_as_f32(tier, st, &format!("{a}.dt_bias"), false)?,
            // Ones-centred output norm (trap T1): bare `w`, no +1 offset.
            norm: place_bf16_as_f32(tier, st, &format!("{a}.norm.weight"), false)?,
            out_proj: place_bf16(tier, st, &format!("{a}.out_proj.weight"))?,
        })
    };
    let m = format!("{p}.mlp");
    let moe = MoeTrunkWeights {
        router: place_bf16(tier, st, &format!("{m}.gate.weight"))?,
        shared_gate: place_bf16(tier, st, &format!("{m}.shared_expert.gate_proj.weight"))?,
        shared_up: place_bf16(tier, st, &format!("{m}.shared_expert.up_proj.weight"))?,
        shared_down: place_bf16(tier, st, &format!("{m}.shared_expert.down_proj.weight"))?,
        shared_expert_gate: place_bf16(tier, st, &format!("{m}.shared_expert_gate.weight"))?,
    };
    Ok(QwenLayerPin {
        attn_hc,
        mlp_hc,
        attn,
        moe,
    })
}
