//! The `.f4` pin skeleton both V4-family arms instantiate: open the artifact, decide the
//! partition, place the resident tier, plan Option 2's expert tier, open the pool.
//!
//! V4 and V4.1 differ in their LAYER tensors (V4's hash routes and nested compressors, V4.1's
//! schedule-driven producers and Engram blocks) and in one model-level tensor (V4's
//! `hc_head`). Everything around those — the block check, the head offload, the partition,
//! the residency line, the global tensors, the tier and the pool — is the same sequence over
//! the same numbers, so it is written once here and each arm hands in its [`F4Dims`] and a
//! closure that places its own tensors. The order is P6's and is the same for both: the
//! DECISION runs before any device allocation, the resident tier is allocated before the
//! pool, and the pool opens LAST because its reservation is ~100x the tier's.
//!
//! K3 is also an `.f4` arm and stays out: its experts' input is a LATENT width (`expert_in`,
//! not `hidden`), its head norm is widened before the offload decision, and its trunk is bf16
//! through its own placer — the parts this skeleton fixes are the parts K3 does differently.
//! It shares [`PoolPlan::for_set`] and [`log_residency`] instead.
//!
//! The placers both arms call ([`place_hc`], [`place_shared`], [`read_bias`]) live here for
//! the same reason; DSpark's secondary-tier pin shares [`hc_triple`].

use crate::device::DeviceTier;
use crate::resident::{
    Batch, Bf16Weight, Fp8Mlp, Fp8Source, HyperConn, PinCfg, PoolPlan, head_spec, log_residency,
    no_bf16_weight, place_bf16, place_f32, place_fp8, safetensors_bytes, split_offload,
    tier_after_offload, try_offload_bf16_head,
};
use crate::routed::{RoutedGeom, RoutedPool};
use crate::seam::Fetched;
use crate::secondary::SecondaryHead;
use crate::secondary_moe::{SecondaryMoETier, TierCfg, TierRequest, plan_tier};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{
    Dtype, ExpertSet, FormatMeta, RoutedFmt, Safetensors, SetDims, f4_layer_range,
};
use rivoli_artifact::quant::{V4_PROJ, v4_expert_base};
use rivoli_artifact::v41_home::V41Home;

/// What [`F4Pin::assemble`] reads off the directory before it decides anything.
struct Opened {
    range: std::ops::Range<usize>,
    st: Safetensors,
    f4: ExpertSet,
    /// The resident set's bytes as placed, before the head offload.
    resident: usize,
}

fn open(dir: &str, d: &F4Dims) -> Result<Opened> {
    let st = Safetensors::open_dir(dir)?;
    let dims = |range| SetDims::new(range, d.n_experts, d.hidden, d.moe_inter);
    match d.layout {
        F4Layout::Artifact => {
            // Which layers the artifact HOLDS. Not required to start at 0 — that is a property
            // of a DECODE, refused by the engine; refusing it here made every partial artifact
            // but the first unloadable in the old tree.
            let range = f4_layer_range(dir, d.n_layers)?;
            // Every quantized projection quantizes its ACTIVATION at the same block its WEIGHT
            // was quantized on, so the layer loop reads the compiled-in constant while the
            // weights carry the file's number. If the two disagreed, every fp8 GEMV would tile
            // its activation against the wrong scale grid: right addresses, wrong arithmetic.
            let block = FormatMeta::load(dir)?.fp8_block;
            ensure!(
                block == d.fp8_block,
                "this artifact declares an fp8 block of {block}; the {} layer loop quantizes \
                 activations at {} and the two must be the same number",
                d.label,
                d.fp8_block
            );
            let f4 = ExpertSet::open_routed(dir, RoutedFmt::F4, dims(range.clone()))?;
            let resident = safetensors_bytes(dir, None)?;
            Ok(Opened {
                range,
                st,
                f4,
                resident,
            })
        }
        F4Layout::Snapshot => {
            let n = d.n_experts;
            let name = |l, e| v4_expert_base(l, e, n);
            let f4 = ExpertSet::open_snapshot(&st, &name, dims(0..d.n_layers))?;
            let resident = V41Home::Trunk.placed_bytes(&st)?;
            Ok(Opened {
                range: 0..d.n_layers,
                st,
                f4,
                resident,
            })
        }
    }
}

/// Alignment slack added to the tier cap before the partition.
///
/// `DeviceTier::place` starts every reservation at the next 256-byte boundary, so total
/// padding is under 256 B per placement; V4 places ~30 tensors a layer over <= 43 layers and
/// V4.1 ~40 over 40, plus a handful of model-level ones — under 0.5 MB either way. 16 MiB is
/// ~30x that bound, and it is a TRADE, because every over-counted byte comes out of the pool.
pub(crate) const SLACK: usize = 16 << 20;

/// Where an arm's weights live on disk.
#[derive(Clone, Copy)]
pub(crate) enum F4Layout {
    /// A rivoli artifact: `resident.safetensors`, `L{ll}.f4` layer files and a manifest that
    /// names the layer range and the fp8 block (V4-0731).
    Artifact,
    /// An upstream HuggingFace snapshot read in place (V4.1): every layer, the routed experts
    /// as regions of the shards ([`ExpertSet::open_snapshot`]), the fp8 block the config's
    /// `weight_block_size`, already checked against the arm's by its config loader.
    Snapshot,
}

/// The numbers the skeleton reads from an arm's config, which the two configs spell under
/// different names.
pub(crate) struct F4Dims {
    pub layout: F4Layout,
    /// Names the arm in the partition refusal and the residency line.
    pub label: &'static str,
    /// The MODEL's layer count; the artifact's own range comes from its `.f4` files.
    pub n_layers: usize,
    pub n_experts: usize,
    pub hidden: usize,
    pub moe_inter: usize,
    pub vocab: usize,
    pub rms_norm_eps: f32,
    pub top_k: usize,
    /// Rows the arm's expert kernel runs at — its [`Batch`] shape.
    pub rows: usize,
    /// The fp8 block the arm's layer loop quantizes ACTIVATIONS at.
    pub fp8_block: usize,
}

/// A V4-family resident weight set, plus the validated `.f4` routed-expert source and its pool.
///
/// `L` is the arm's layer pin; `H` its model-level extra beyond embed/head/norm — V4's
/// `hc_head`, and `()` on V4.1, whose model level has nothing else.
pub struct F4Pin<L, H> {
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
    pub hc_head: H,
    /// The `.f4` set: fd owner for the routed pool's `(fd, begin, len)` read table, and the
    /// thing whose headers and lengths were validated at startup rather than at the first
    /// miss. Dropping it would close the fds under a live pool.
    #[allow(dead_code)]
    f4: ExpertSet,
    /// Artifact order, so `layers[0]` is [`Self::range`]`.start` — which is NOT always 0.
    /// Private, and reachable only through [`Self::layer`], because an absolute layer id used
    /// as a direct index into a pin over layers 3..6 reads layer 6's weights for layer 3 and
    /// never fails.
    layers: Vec<L>,
    range: std::ops::Range<usize>,
    /// The routed FP4 streaming pool. Not optional: neither arm's shipped set fits resident
    /// on any configuration this machine has.
    pub routed: RoutedPool,
    /// Option 2's expert half: a static slice of the routed experts on the second device.
    /// `None` on every single-GPU run, under `--trace` (the capture records the demand path,
    /// which a preloaded tier would leave empty), and when the primary holds them all.
    pub secondary_moe: Option<SecondaryMoETier>,
}

impl<L, H> F4Pin<L, H> {
    /// Build the resident set and its `.f4` streaming pool from artifact directory `dir`.
    /// `place` puts the arm's own tensors into the tier once it exists: its `H`, then every
    /// layer of the range, in artifact order.
    pub(crate) fn assemble(
        dir: &str,
        d: F4Dims,
        pin: PinCfg<'_>,
        place: impl FnOnce(Fp8Source<'_>, &std::ops::Range<usize>) -> Result<(H, Vec<L>)>,
    ) -> Result<Self> {
        let Opened {
            range,
            st,
            f4,
            resident,
        } = open(dir, &d)?;
        let geom = RoutedGeom::new(&f4).with_context(|| format!("{} routed geometry", d.label))?;
        // Option 2: the freed PRIMARY bytes leave the resident set BEFORE the partition,
        // because that is the GTT the pinned `.f4` experts are sized from (P6).
        let spec = head_spec(d.hidden, d.vocab, d.rms_norm_eps);
        let names = ("norm.weight", "head.weight");
        let offload = try_offload_bf16_head(pin.secondary_gpu, &st, names, spec)?;
        let (secondary_head, freed) = split_offload(offload);
        let tier_cap = tier_after_offload(resident, freed)? + SLACK;
        // ZERO shared blocks: both arms' shared expert is fp8 e4m3 and RESIDENT, so the `.f4`
        // set holds `n_experts` blocks with none folded in.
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
        let (hc_head, layers) = place(Fp8Source::new(&mut tier, &st, d.fp8_block), &range)?;
        // `layer()` indexes by `l - range.start`, which is right only if the closure placed
        // exactly one pin per layer of the range.
        ensure!(
            layers.len() == range.len(),
            "the {} pin placed {} layers for the artifact's range [{}, {})",
            d.label,
            layers.len(),
            range.start,
            range.end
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
            hc_head,
            layers,
            range,
            f4,
            routed: RoutedPool::new(pool, geom)?,
            secondary_moe,
        })
    }

    /// The layer range this pin holds, in the model's own numbering.
    pub fn range(&self) -> std::ops::Range<usize> {
        self.range.clone()
    }

    /// One layer's resident weights by ABSOLUTE layer id.
    ///
    /// The only way in, so the artifact-order offset cannot be applied twice or not at all.
    pub fn layer(&self, l: usize) -> Result<&L> {
        self.layers
            .get(l.checked_sub(self.range.start).unwrap_or(usize::MAX))
            .with_context(|| {
                format!(
                    "layer {l} is outside this artifact's range [{}, {})",
                    self.range.start, self.range.end
                )
            })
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
/// Host-side because both arms route on the CPU (sqrt-softplus scoring, bias, top-k). The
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
