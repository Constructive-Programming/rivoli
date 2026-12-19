//! The V4.1 resident pin skeleton: open the snapshot, decide the partition, place the resident
//! tier, plan Option 2's expert tier, open the pool.
//!
//! The block check, the head offload, the partition, the residency line, the global tensors, the
//! tier and the pool are one sequence over [`F4Dims`]; the caller hands in a closure that places
//! its LAYER tensors. The order is P6's: the DECISION runs before any device allocation, the
//! resident tier is allocated before the pool, and the pool opens LAST because its reservation
//! is ~100x the tier's.
//!
//! K3 stays out: its experts' input is a LATENT width (`expert_in`, not `hidden`), its head norm
//! is widened before the offload decision, and its trunk is bf16 through its own placer — the
//! parts this skeleton fixes are the parts K3 does differently. It shares
//! [`PoolPlan::for_set`] and [`log_residency`] instead.
//!
//! The placers the layer closure calls ([`place_hc`], [`place_shared`], [`read_bias`]) live here
//! beside it; DSpark's secondary-tier pin shares [`hc_triple`].

use crate::device::DeviceTier;
use crate::resident::{
    Batch, Bf16Weight, Fp8Mlp, Fp8Source, HyperConn, PinCfg, PoolPlan, head_spec, log_residency,
    no_bf16_weight, place_bf16, place_f32, place_fp8, split_offload, tier_after_offload,
    try_offload_bf16_head,
};
use crate::routed::{RoutedGeom, RoutedPool};
use crate::seam::{ExpertSource, Fetched};
use crate::secondary::SecondaryHead;
use crate::secondary_moe::{SecondaryMoETier, TierCfg, TierRequest, plan_tier};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, ExpertSet, Safetensors, SetDims};
use rivoli_artifact::quant::{V4_PROJ, v4_expert_base};
use rivoli_artifact::v41_home::V41Home;

/// What [`F4Pin::assemble`] reads off the directory before it decides anything.
struct Opened {
    st: Safetensors,
    f4: ExpertSet,
    /// The resident set's bytes as placed, before the head offload.
    resident: usize,
}

/// `source` picks the routed set: the snapshot itself, or under `--expert-copy` the rANS-head
/// copy, which is opened against the snapshot and refused unless it was written from it.
fn open(dir: &str, d: &F4Dims, source: &ExpertSource) -> Result<Opened> {
    let st = Safetensors::open_dir(dir)?;
    let dims = SetDims::new(0..d.n_layers, d.n_experts, d.hidden, d.moe_inter);
    let n = d.n_experts;
    let name = |l, e| v4_expert_base(l, e, n);
    let snap = ExpertSet::open_snapshot(&st, &name, dims)?;
    let f4 = match source {
        ExpertSource::Copy(copy) => ExpertSet::open_copy(copy, dir, &snap, dims)?,
        ExpertSource::Snapshot | ExpertSource::ScalesInRam => snap,
    };
    let resident = V41Home::Trunk.placed_bytes(&st)?;
    Ok(Opened { st, f4, resident })
}

/// The routed geometry, with every expert's scale head rANS-packed into RAM under
/// `--scales-in-ram`.
fn routed_geom(f4: &ExpertSet, source: &ExpertSource) -> Result<RoutedGeom> {
    match source {
        ExpertSource::ScalesInRam => {
            let t = std::time::Instant::now();
            let packed = rivoli_artifact::format::scale_head::pack_heads(f4)?;
            tracing::info!(
                "scales-in-ram: {} scale heads of {} B packed into {} B in {:.1} s",
                packed.at.len(),
                packed.head,
                packed.bytes.len(),
                t.elapsed().as_secs_f64()
            );
            RoutedGeom::with_ram_heads(f4, packed)
        }
        ExpertSource::Snapshot | ExpertSource::Copy(_) => RoutedGeom::new(f4),
    }
}

/// Alignment slack added to the tier cap before the partition.
///
/// `DeviceTier::place` starts every reservation at the next 256-byte boundary, so total
/// padding is under 256 B per placement; V4.1 places ~40 tensors a layer over 40 layers, plus a
/// handful of model-level ones — under 0.5 MB. 16 MiB is
/// ~30x that bound, and it is a TRADE, because every over-counted byte comes out of the pool.
pub(crate) const SLACK: usize = 16 << 20;

/// The numbers the skeleton reads from the model's config.
pub(crate) struct F4Dims {
    /// Names the model in the partition refusal and the residency line.
    pub label: &'static str,
    /// The model's layer count; the pin holds every layer, `0..n_layers`.
    pub n_layers: usize,
    pub n_experts: usize,
    pub hidden: usize,
    pub moe_inter: usize,
    pub vocab: usize,
    pub rms_norm_eps: f32,
    pub top_k: usize,
    /// Rows the expert kernel runs at — its [`Batch`] shape.
    pub rows: usize,
    /// The fp8 block the layer loop quantizes ACTIVATIONS at.
    pub fp8_block: usize,
}

/// A resident weight set, plus the validated routed-expert source and its pool. `L` is the layer
/// pin; the model level is embed/head/norm and nothing else.
pub struct F4Pin<L> {
    /// The resident weight slab. Never read through after `build` — held purely as the RAII
    /// owner of the VMM allocation every resident pointer points into.
    #[allow(dead_code)]
    tier: DeviceTier,
    /// `[vocab, hidden]` bf16. See [`Bf16Weight`] — exposed, not consumed.
    pub embed: Bf16Weight,
    /// `head.weight`, `[vocab, hidden]` bf16, untied from [`Self::embed`]. Null when the head
    /// was offloaded; [`Self::secondary_head`] is then its reader.
    pub head: Bf16Weight,
    /// Present when the head (and its weight upload) went to a secondary device.
    pub secondary_head: Option<SecondaryHead>,
    /// Placed on the primary even when the head is offloaded: the head tail runs the final
    /// RMSNorm here so the secondary sees exactly the bytes `launch_rmsnorm_batch` would have
    /// handed the GEMV — the bit-identity argument in `forward.rs::head_finish`.
    pub final_norm: *const f32,
    /// The routed-expert set: fd owner for the routed pool's `(fd, begin, len)` read table, and the
    /// thing whose headers and lengths were validated at startup rather than at the first
    /// miss. Dropping it would close the fds under a live pool.
    #[allow(dead_code)]
    f4: ExpertSet,
    /// One pin per model layer, `layers[l]` for layer `l`. Private, and reachable only through
    /// [`Self::layer`], which refuses an id past the end rather than panicking.
    layers: Vec<L>,
    /// The routed FP4 streaming pool. Not optional: the shipped set fits resident on no
    /// configuration this machine has.
    pub routed: RoutedPool,
    /// Option 2's expert half: a static slice of the routed experts on the second device.
    /// `None` on every single-GPU run, under `--trace` (the capture records the demand path,
    /// which a preloaded tier would leave empty), and when the primary holds them all.
    pub secondary_moe: Option<SecondaryMoETier>,
}

impl<L> F4Pin<L> {
    /// Build the resident set and its routed streaming pool from snapshot directory `dir`.
    /// `place` puts every layer's tensors into the tier once it exists, layer 0 first.
    pub(crate) fn assemble(
        dir: &str,
        d: F4Dims,
        pin: PinCfg<'_>,
        place: impl FnOnce(Fp8Source<'_>, usize) -> Result<Vec<L>>,
    ) -> Result<Self> {
        let Opened { st, f4, resident } = open(dir, &d, pin.expert_source)?;
        let geom = routed_geom(&f4, pin.expert_source)
            .with_context(|| format!("{} routed geometry", d.label))?;
        // P6: the RAM scale heads are device bytes like any other, so the partition sees the
        // budget without them. Their buffer is the one allocation made before the decision,
        // because its size is the packed records' and is known only once they are encoded.
        let capacity = pin
            .capacity
            .checked_sub(geom.ram_bytes())
            .with_context(|| {
                format!(
                    "--scales-in-ram needs {} B, more than the {} B budget",
                    geom.ram_bytes(),
                    pin.capacity
                )
            })?;
        let pin = PinCfg { capacity, ..pin };
        // Option 2: the freed PRIMARY bytes leave the resident set BEFORE the partition,
        // because that is the GTT the pinned routed experts are sized from (P6).
        let spec = head_spec(d.hidden, d.vocab, d.rms_norm_eps);
        let names = ("norm.weight", "head.weight");
        let offload = try_offload_bf16_head(pin.secondary_gpu, &st, names, spec)?;
        let (secondary_head, freed) = split_offload(offload);
        let tier_cap = tier_after_offload(resident, freed)? + SLACK;
        // ZERO shared blocks: the shared expert is fp8 e4m3 and RESIDENT, so the routed set
        // holds `n_experts` blocks with none folded in.
        let batch = Batch::union(d.top_k, d.rows, 0, f4.expert_slot())?;
        let (placement, pool) = PoolPlan::for_set(d.label, &f4, tier_cap, batch).decide(pin)?;
        log_residency(d.label, tier_cap, &f4, placement.pinned.len());
        let mut tier = DeviceTier::new(tier_cap)?;
        let embed = place_bf16(&mut tier, &st, "embed.weight")?;
        let head = match secondary_head {
            Some(_) => no_bf16_weight(),
            None => place_bf16(&mut tier, &st, "head.weight")?,
        };
        let final_norm = place_f32(&mut tier, &st, "norm.weight")?;
        let layers = place(Fp8Source::new(&mut tier, &st, d.fp8_block), d.n_layers)?;
        // `layer()` indexes by the layer id, which is right only if the closure placed exactly
        // one pin per model layer.
        ensure!(
            layers.len() == d.n_layers,
            "the {} pin placed {} layers for a {}-layer model",
            d.label,
            layers.len(),
            d.n_layers
        );
        // Planned AFTER the partition so it can see which experts are already resident here:
        // the tier takes STREAMED ones and never a duplicate.
        let secondary_moe = plan_tier(TierRequest {
            set: &f4,
            cfg: TierCfg {
                hidden: d.hidden,
                inter: d.moe_inter,
                max_k: d.top_k,
            },
            pinned: placement.pinned.len(),
            enabled: pin.secondary_gpu && pin.trace_path.is_none(),
        })?;
        Ok(Self {
            tier,
            embed,
            head,
            secondary_head,
            final_norm,
            layers,
            f4,
            routed: RoutedPool::new(pool, geom)?,
            secondary_moe,
        })
    }

    /// The number of layers this pin holds — every layer of the model.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// One layer's resident weights by layer id.
    pub fn layer(&self, l: usize) -> Result<&L> {
        self.layers
            .get(l)
            .with_context(|| format!("layer {l} is past this pin's {} layers", self.layers.len()))
    }

    /// Expert fetch counters: the pool's, with Option 2's tier hits added — an expert the
    /// second device computed was served without a read, so it is a hit, and leaving it out
    /// makes a tiered run's PREFILL/DECODE stats undercount its hits.
    pub fn fetched(&self) -> Fetched {
        let mut f = self.routed.fetched();
        f.hits += self.secondary_moe.as_ref().map_or(0, |t| t.hits());
        f
    }
}

/// Place one hyper-connection triple on the primary. `base` is the tensor-name PREFIX
/// (`hc_head`, `layers.3.hc_attn`), not a directory.
pub(crate) fn place_hc(tier: &mut DeviceTier, st: &Safetensors, base: &str) -> Result<HyperConn> {
    hc_triple(base, |name| place_f32(tier, st, name))
}

/// The triple's three names under `base`, each placed by `place` — the one spelling of the
/// `_base`/`_fn`/`_scale` suffixes, whichever tier (primary, or DSpark's secondary) holds it.
pub(crate) fn hc_triple(
    base: &str,
    mut place: impl FnMut(&str) -> Result<*const f32>,
) -> Result<HyperConn> {
    Ok(HyperConn {
        base: place(&format!("{base}_base"))?,
        func: place(&format!("{base}_fn"))?,
        scale: place(&format!("{base}_scale"))?,
    })
}

/// Place one layer's always-resident fp8 shared expert.
///
/// `e == n_experts` selects `ffn.shared_experts` — the convention `v4_expert_base` owns. The
/// slot meanings must match [`Fp8Mlp`]'s FIELDS rather than the tensors' names, which is what
/// `V4_PROJ`'s `[w1, w3, w2]` order carries: gate/up/down against w1/w3/w2.
pub(crate) fn place_shared(from: Fp8Source<'_>, l: usize, n_experts: usize) -> Result<Fp8Mlp> {
    let Fp8Source { tier, st, block } = from;
    let base = v4_expert_base(l, n_experts, n_experts);
    let [w1, w3, w2] = V4_PROJ;
    let mut sh = |p: &str| place_fp8(tier, st, &format!("{base}.{p}"), block);
    Ok(Fp8Mlp {
        gate: sh(w1)?,
        up: sh(w3)?,
        down: sh(w2)?,
    })
}

/// Read one router correction bias HOST-side, refusing an extent the top-k would index past.
///
/// Host-side because routing runs on the CPU (sqrt-softplus scoring, bias, top-k). The
/// length check is the point of reading it here rather than placing it: a device placement
/// would check the tensor's byte span, which a `[n_experts]` shape disagrees with only if the
/// header lies, while the consumer indexes `0..n_experts` regardless.
pub(crate) fn read_bias(st: &Safetensors, name: &str, n_experts: usize) -> Result<Vec<f32>> {
    let (raw, _) = st.typed(name, Dtype::F32)?;
    let bias = rivoli_artifact::quant::read_f32(raw);
    ensure!(
        bias.len() == n_experts,
        "{name} has {} entries, expected {n_experts}",
        bias.len()
    );
    Ok(bias)
}
