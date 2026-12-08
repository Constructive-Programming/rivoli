//! Resident weight placement for DeepSeek-V4.1-Flash's 3-layer DSpark drafter (`mtp.0..2`).
//!
//! Loads `<dir>/resident.safetensors` (~686 MiB) and `<dir>/L00..L02.f4` (3 × 2.24 GiB =
//! 6.72 GiB, 128 native MXFP4 routed experts per layer) 100% resident onto a single device
//! (the RX 5700 `gfx1010` when present, leaving 100% of primary Strix Halo RAM for the target).

use crate::device::DeviceBuf;
use crate::resident::{Bf16Weight, Fp8Mlp, Fp8Weight, HyperConn};
use crate::secondary::{SecondaryBuf, SecondaryTier, probe_secondary};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, ExpertSet, RoutedFmt, Safetensors, SetDims};
use rivoli_artifact::quant::read_f32;
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41TextConfig};
use rivoli_backend::DeviceId;
use std::fs::File;
use std::io::Read;

const V4_PROJ: [&str; 3] = ["w1", "w3", "w2"];

/// One DSpark layer's weights on `dev`, plus its 128 resident MXFP4 routed experts.
pub struct DsparkLayerPin {
    pub attn_norm: *const f32,
    pub ffn_norm: *const f32,
    pub attn_sink: *const f32,
    pub q_norm: *const f32,
    pub kv_norm: *const f32,
    pub wq_a: Fp8Weight,
    pub wq_b: Fp8Weight,
    pub wkv: Fp8Weight,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    pub shared: Fp8Mlp,
    pub gate_w: *const f32,
    pub bias: Vec<f32>,
    pub hc_attn: HyperConn,
    pub hc_ffn: HyperConn,
    /// Contiguous `[128, expert_slot_bytes]` MXFP4 expert slab on `dev`.
    pub experts: SecondaryBuf,
    pub expert_slot: usize,
    /// The six projection offsets inside one expert's slot, from the artifact's own layout —
    /// the offsets `launch_moe_expert_range_f4`'s descriptors are built at.
    pub expert_off: [usize; 6],
}

/// Complete 3-layer DSpark drafter weight set resident on `dev`.
pub struct DsparkPin {
    pub dev: DeviceId,
    #[allow(dead_code)]
    tier: SecondaryTier,
    /// Primary-GPU backing buffers for `markov_embed` + `markov_head` (~132 MiB) so
    /// Markov bias addition runs on card0 with zero USB4 D2H/H2D round-trips.
    #[allow(dead_code)]
    markov_bufs: [DeviceBuf; 2],
    pub main_proj: Fp8Weight,
    pub main_norm: *const f32,
    pub layers: Vec<DsparkLayerPin>,
    pub norm: *const f32,
    pub confidence_w: *const f32,
    pub markov_embed: Bf16Weight,
    pub markov_head: Bf16Weight,
}

fn place_hc(tier: &mut SecondaryTier, st: &Safetensors, base: &str) -> Result<HyperConn> {
    Ok(HyperConn {
        base: tier.place_f32(st, &format!("{base}_base"))?,
        func: tier.place_f32(st, &format!("{base}_fn"))?,
        scale: tier.place_f32(st, &format!("{base}_scale"))?,
    })
}

fn load_expert_slab(
    dev: DeviceId,
    dir: &str,
    layer: usize,
    f4: &ExpertSet,
) -> Result<SecondaryBuf> {
    let slot = f4.expert_slot();
    let total = f4.n_experts() * slot;
    let (_, off0, _) = f4.read_spec(layer, 0)?;
    let path = format!("{dir}/L{layer:02}.f4");
    let mut file = File::open(&path).with_context(|| format!("open {path}"))?;
    let mut skip = vec![0u8; off0];
    file.read_exact(&mut skip)
        .with_context(|| format!("read header {path}"))?;
    let mut host = vec![0u8; total];
    file.read_exact(&mut host)
        .with_context(|| format!("read {total} expert bytes from {path}"))?;
    let mut buf = SecondaryBuf::new(dev, total)?;
    buf.copy_in_at(0, &host)?;
    Ok(buf)
}

fn place_layer(
    tier: &mut SecondaryTier,
    st: &Safetensors,
    (dir, f4, l): (&str, &ExpertSet, usize),
) -> Result<DsparkLayerPin> {
    let base = format!("mtp.{l}");
    let a = format!("{base}.attn");
    let [gate, up, down] =
        V4_PROJ.map(|p| tier.place_fp8(st, &format!("{base}.ffn.shared_experts.{p}"), QUANT_BLOCK));
    let (bias_raw, _) = st.typed(&format!("{base}.ffn.gate.bias"), Dtype::F32)?;
    let experts = load_expert_slab(tier.dev(), dir, l, f4)?;
    Ok(DsparkLayerPin {
        attn_norm: tier.place_f32(st, &format!("{base}.attn_norm.weight"))?,
        ffn_norm: tier.place_f32(st, &format!("{base}.ffn_norm.weight"))?,
        attn_sink: tier.place_f32(st, &format!("{a}.attn_sink"))?,
        q_norm: tier.place_f32(st, &format!("{a}.q_norm.weight"))?,
        kv_norm: tier.place_f32(st, &format!("{a}.kv_norm.weight"))?,
        wq_a: tier.place_fp8(st, &format!("{a}.wq_a"), QUANT_BLOCK)?,
        wq_b: tier.place_fp8(st, &format!("{a}.wq_b"), QUANT_BLOCK)?,
        wkv: tier.place_fp8(st, &format!("{a}.wkv"), QUANT_BLOCK)?,
        wo_a: tier.place_fp8(st, &format!("{a}.wo_a"), QUANT_BLOCK)?,
        wo_b: tier.place_fp8(st, &format!("{a}.wo_b"), QUANT_BLOCK)?,
        shared: Fp8Mlp {
            gate: gate?,
            up: up?,
            down: down?,
        },
        gate_w: tier.place_f32(st, &format!("{base}.ffn.gate.weight"))?,
        bias: read_f32(bias_raw),
        hc_attn: place_hc(tier, st, &format!("{base}.hc_attn"))?,
        hc_ffn: place_hc(tier, st, &format!("{base}.hc_ffn"))?,
        experts,
        expert_slot: f4.expert_slot(),
        expert_off: f4.slot_offsets(),
    })
}

impl DsparkPin {
    /// Load the 3-layer DSpark drafter artifact from `dir` onto the secondary GPU.
    pub fn load(dir: &str, cfg: &V41TextConfig) -> Result<Self> {
        let dev = probe_secondary()
            .context("DSpark drafter requires a supported secondary GPU (e.g. RX 5700 gfx1010)")?
            .id;
        Self::load_on(dir, cfg, dev)
    }

    /// Load the 3-layer DSpark drafter artifact onto an explicit `dev`.
    pub fn load_on(dir: &str, cfg: &V41TextConfig, dev: DeviceId) -> Result<Self> {
        let st = Safetensors::open_dir(dir)?;
        let st_path = format!("{dir}/resident.safetensors");
        let f4 = ExpertSet::open_routed(
            dir,
            RoutedFmt::F4,
            SetDims {
                first_layer: 0,
                n_layers: cfg.num_nextn_predict_layers,
                n_experts: cfg.dspark_n_routed_experts,
                expert_in: cfg.hidden_size,
                moe_inter: cfg.moe_intermediate_size,
            },
        )?;
        ensure!(
            f4.layers() == (0..cfg.num_nextn_predict_layers),
            "DSpark .f4 range {:?} != 0..{}",
            f4.layers(),
            cfg.num_nextn_predict_layers
        );
        let res_bytes = std::fs::metadata(&st_path)?.len() as usize + (16 << 20);
        let mut tier = SecondaryTier::new(dev, res_bytes)?;
        let main_proj = tier.place_fp8(&st, "mtp.0.main_proj", QUANT_BLOCK)?;
        let main_norm = tier.place_f32(&st, "mtp.0.main_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_nextn_predict_layers);
        for l in 0..cfg.num_nextn_predict_layers {
            layers.push(place_layer(&mut tier, &st, (dir, &f4, l))?);
        }
        let last = cfg.num_nextn_predict_layers - 1;
        let (markov_embed, embed_buf) =
            place_primary_bf16(&st, &format!("mtp.{last}.markov_head.embed.weight"))?;
        let (markov_head, head_buf) =
            place_primary_bf16(&st, &format!("mtp.{last}.markov_head.head.weight"))?;
        Ok(Self {
            dev,
            main_proj,
            main_norm,
            norm: tier.place_f32(&st, &format!("mtp.{last}.norm.weight"))?,
            confidence_w: tier
                .place_f32(&st, &format!("mtp.{last}.confidence_head.proj.weight"))?,
            markov_embed,
            markov_head,
            layers,
            tier,
            markov_bufs: [embed_buf, head_buf],
        })
    }
}

/// Upload one bf16 tensor directly into a primary-GPU `DeviceBuf` (no `DeviceTier` sole-tenant
/// check, since the target engine's own tier is already live on card0).
fn place_primary_bf16(st: &Safetensors, name: &str) -> Result<(Bf16Weight, DeviceBuf)> {
    let (bytes, shape) = st.typed(name, Dtype::Bf16)?;
    ensure!(shape.len() == 2, "{name}: expected 2D bf16, got {shape:?}");
    let _guard = rivoli_backend::DeviceGuard::enter(rivoli_backend::DeviceId::PRIMARY)?;
    let mut buf = DeviceBuf::new(bytes.len())?;
    buf.copy_in_at(0, bytes)?;
    let w = Bf16Weight {
        packed: buf.ptr().cast(),
        o_dim: shape[0],
        i_dim: shape[1],
    };
    Ok((w, buf))
}
