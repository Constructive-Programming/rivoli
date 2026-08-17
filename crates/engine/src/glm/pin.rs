//! The GLM resident set + routed pool, placed by `core::residency::partition()`.
//!
//! Ported from `old:src/memory/pin.rs` with the M4 narrowings (single routed format, no
//! DSA indexer, no MTP head) and ONE re-architecture: **the old `Pin::build` derived
//! placement itself** — resident tier sized to a footprint it computed, pool handed
//! whatever was left. Here the split has one author: the pin enumerates its streamable
//! units (the routed experts, layer-major), states its [`Floor`], and EXECUTES the
//! [`Partition`] that `partition()` returns. A budget below the floor is a [`Refusal`]
//! with the arithmetic in it, at startup, before any device allocation — the run never
//! degrades (P6; INV-8 is the monotonicity gate on the function this defers to).
//!
//! The partition's `pinned` prefix sizes the pool beyond its minimum batch slots; the
//! pool's cache then decides WHICH experts occupy those bytes as the run's access
//! pattern emerges. That division of labour is deliberate: `partition()` owns how many
//! bytes of experts are resident (a pure function of free memory), the pool owns which
//! (residency moves bytes — never arithmetic, and in this tree never a format either).

use crate::device::DeviceTier;
// `Fp8Weight` and its placers moved to `crate::resident` when the V4 arm needed the same
// three (M8) — same types, same bodies, one home. Re-exported below so every
// `crate::glm::pin::Fp8Weight` path in this arm is unchanged.
use crate::resident::{
    Batch, PinCfg, PoolPlan, dims2, place_f32, place_fp8, safetensors_bytes, stream_units,
};
use crate::routed::{ExpertSlot, RoutedGeom, RoutedPool, slot_at};
use crate::seam::{GlmSpec, Speculate};
use anyhow::{Result, ensure};
use rivoli_artifact::format::{
    Dtype, ExpertSet, FormatMeta, RoutedFmt, Safetensors, SetDims, load_codebooks,
};
use rivoli_artifact::glm_config::ModelConfig;
use rivoli_artifact::quant::vq::{VQ_DIM, VQ_K};
use rivoli_core::legality::AttnKind;
use rivoli_core::residency::Unit;

/// `Fp8Weight` and `Fp8Mlp` moved to [`crate::resident`] when the V4 arm needed the same
/// two (M8) — same types, same bodies, one home. Re-exported so every
/// `crate::glm::pin::Fp8Weight` path in this arm is unchanged. A dense GLM layer's MLP and
/// V4's resident shared expert ARE the same object; see [`Fp8Mlp`]'s own note.
pub use crate::resident::{Fp8Mlp, Fp8Weight};

/// An int8 per-row-scaled weight (embed / lm_head).
#[derive(Clone, Copy)]
pub struct Int8Weight {
    pub packed: *const u8,
    pub scale: *const f32,
    pub o_dim: usize,
    pub i_dim: usize,
}

/// A layer's MLP: the first `dense_layers` are ordinary fp8 MLPs; the rest are MoE —
/// a host-side router gate plus the always-resident shared expert (same format as the
/// routed pool; there is exactly one format per run at M4).
pub enum LayerMlp {
    Dense(Fp8Mlp),
    Moe {
        gate_w: *const f32,
        shared: ExpertSlot,
    },
}

/// The MTP (multi-token prediction) head's OWN weights — the four tensors it has on top of
/// the ordinary [`LayerPin`] it is otherwise stored as.
///
/// The checkpoint numbers the head one past the last real layer (`model.layers.78` at
/// `n_layers == 78`) and it IS a full MoE layer in every other respect: its own attention
/// projections, its own router gate and correction bias, its own 256 routed experts in
/// `L78.<fmt>`. That is why it rides `layers[n_layers]` and the routed pool rather than
/// getting a placement path of its own.
///
/// What is not an ordinary layer is its ENTRY and its EXIT. It consumes the main model's last
/// hidden state `h` together with the embedding of the token just sampled —
/// `eh_proj·[enorm(emb) ‖ hnorm(h)]` is its residual-stream input — and `shared_head.norm`
/// replaces `model.norm` before the lm_head, which is SHARED with the main model (the
/// checkpoint ships no `shared_head.head.weight`).
#[derive(Clone, Copy)]
pub struct MtpPin {
    /// `[hidden, 2·hidden]` f32 — the projection down from the concatenated pair.
    pub eh_proj: *const f32,
    /// `[hidden]` — the norm on the EMBEDDING half.
    pub enorm: *const f32,
    /// `[hidden]` — the norm on the HIDDEN-STATE half.
    pub hnorm: *const f32,
    /// `[hidden]` — `shared_head.norm`, the head's final norm before the shared lm_head.
    pub shared_norm: *const f32,
    /// The confidence gate's threshold ([`Speculate::Mtp`]), carried HERE rather than beside
    /// this struct's `Option`.
    ///
    /// "The head's weights are placed" and "this run speculates" are ONE startup answer, and
    /// holding them in two places means they can disagree — which then needs a cross-check,
    /// which is a runtime test for a state the type can simply not have. One `Option`, one
    /// authority, nothing to check. (A threshold is not a weight, so it does look out of place
    /// in a pointer struct; that is the price, and it is smaller than the check.)
    pub min_conf: f32,
}

/// One full layer's DSA lightning-indexer weights — the trained-in scorer `--attn dsa` selects
/// rows with. `None` on a SHARED layer, which reuses the nearest preceding full layer's
/// selection verbatim rather than scoring its own (`indexer_types` in the config says which).
///
/// **`k_norm` ships a BIAS, unlike every RMSNorm in this model**, which is why it is a
/// LayerNorm here and carries its own epsilon (`crate::indexer::K_NORM_EPS`, 1e-6, distinct
/// from `cfg.rms_norm_eps`). Using the model's norm or its eps would be a defect that still
/// decodes and only shows up as worse selection.
#[derive(Clone, Copy)]
pub struct IndexerPin {
    /// `[index_head_dim, hidden]` fp8 — the key projection, run on EVERY token so the key
    /// cache is warm when the run crosses `index_topk`.
    pub wk: Fp8Weight,
    /// `[index_n_heads * index_head_dim, q_lora_rank]` fp8 — the query heads, off the
    /// mid-attention q-LoRA residual (which is why selection cannot be hoisted out of the
    /// attention sublayer).
    pub wq_b: Fp8Weight,
    /// `[index_n_heads, hidden]` f32 — the per-head gate the scorer weights heads by.
    pub weights_proj: *const f32,
    pub k_norm_w: *const f32,
    pub k_norm_b: *const f32,
}

/// One layer's resolved always-resident weights.
pub struct LayerPin {
    pub input_ln: *const f32,
    pub post_ln: *const f32,
    pub q_a: Fp8Weight,
    pub q_a_ln: *const f32,
    pub q_b: Fp8Weight,
    pub kv_a: Fp8Weight,
    pub kv_a_ln: *const f32,
    pub kv_b: Fp8Weight,
    pub o_proj: Fp8Weight,
    pub mlp: LayerMlp,
    /// The DSA indexer weights — `Some` on a FULL layer when this run selects, `None` on a
    /// shared layer and on every layer of a dense run. The MTP head (layer `n_layers`) is
    /// always `None`: it ships no indexer weights of its own, so it attends dense.
    pub indexer: Option<IndexerPin>,
}

/// The GLM resident weight set + cold-expert streaming pool.
pub struct GlmPin<'a> {
    cfg: &'a ModelConfig,
    /// The resident weight slab. Never read through after `build` — held purely as the
    /// RAII owner of the VMM allocation every resident pointer points into.
    #[allow(dead_code)]
    tier: DeviceTier,
    pub embed: Int8Weight,
    pub lm_head: Int8Weight,
    pub final_norm: *const f32,
    /// `n_layers` entries, or `n_layers + 1` when the MTP head was placed — see
    /// [`MtpPin`] for why the head is stored as an ordinary layer.
    pub layers: Vec<LayerPin>,
    /// The MTP head's four extra tensors, `Some` exactly when this run asked to speculate
    /// AND the artifact carries the head. Its ordinary layer weights are `layers[n_layers]`.
    pub mtp: Option<MtpPin>,
    /// Per MODEL layer: does it own indexer weights (`indexer_types == "full"`)? EMPTY in a
    /// dense run, which is how the engine learns not to allocate a key cache.
    ///
    /// Held rather than recomputed because `GlmPin::build` already validated it and PLACED from
    /// it: recomputing in the engine would be a second authority on which layers are full, and
    /// a disagreement would read a slab that holds no weights.
    pub full: Vec<bool>,
    /// Router correction bias per MoE layer, kept HOST-side (the sigmoid/bias/top-k
    /// routing runs on the CPU). `moe_bias[layer - dense_layers]`, len n_experts.
    moe_bias: Vec<Vec<f32>>,
    /// The three per-projection codebooks (gate/up/down), resident, fp16 (narrowed
    /// from the f32 source at load — the random idx→cb gather is the MoE hot path,
    /// and fp16 halves it into L1). Null in int4 (decodes without a codebook).
    codebooks: [*const u16; 3],
    /// The streaming source — fd owner backing the pool's read table; held for the
    /// run, not read through after `build`.
    #[allow(dead_code)]
    src: ExpertSet,
    pub routed: RoutedPool,
}

/// Place an int8 per-row weight (`<name>` I8 + `<name>.scale` F32) into the tier
/// (embed / lm_head).
fn place_i8(tier: &mut DeviceTier, st: &Safetensors, name: &str) -> Result<Int8Weight> {
    let (w, shape) = st.typed(name, Dtype::I8)?;
    let (o_dim, i_dim) = dims2(name, shape)?;
    let (sc, _) = st.typed(&format!("{name}.scale"), Dtype::F32)?;
    let packed = tier.place(w)?;
    let scale = tier.place(sc)?;
    Ok(Int8Weight {
        packed,
        scale: scale as *const f32,
        o_dim,
        i_dim,
    })
}

fn place_dense_mlp(
    tier: &mut DeviceTier,
    st: &Safetensors,
    base: &str,
    block: usize,
) -> Result<Fp8Mlp> {
    Ok(Fp8Mlp {
        gate: place_fp8(tier, st, &format!("{base}.gate_proj"), block)?,
        up: place_fp8(tier, st, &format!("{base}.up_proj"), block)?,
        down: place_fp8(tier, st, &format!("{base}.down_proj"), block)?,
    })
}

/// Device bytes the always-resident set occupies — everything read every token EXCEPT
/// the routed experts. `n_pin` is how many layers are actually placed: `cfg.n_layers`, or one
/// more when the MTP head rides along.
///
/// The file total and its bias are [`safetensors_bytes`]'s. `indexer.safetensors` is the `skip`
/// it takes — which IS the per-tensor `.indexer` filter, since the converter writes nothing
/// else into that file — and since M13 the skip is CONDITIONAL: a dense run places no indexer
/// and must not budget 209 MB for one, a dsa run places every full layer's and must. Passing
/// the flag rather than always counting it is what keeps a dense run's partition exactly where
/// it was (P4/P6: the same artifact and the same `--max-mem` must give the same pin).
///
/// What is GLM's own, and therefore here: one shared expert block per placed MoE layer (carved
/// from the routed slab, which no safetensors holds) and, under VQ, the three fp16 codebooks.
///
/// **Known over-reservation, named rather than fixed here (M12, 2026-08-17).** `total` is the
/// WHOLE of `resident.safetensors`, and that file carries checkpoint layer 78 — the MTP head —
/// whether or not this run places it. Summed from the artifact's own safetensors header on
/// 2026-08-17: **473,475,520 B = 451.5 MiB**, of which `eh_proj`'s `[6144, 12288]` f32 is
/// 288.0 MiB and `o_proj` most of the rest. A `--mtp`-off run therefore reserves tier bytes it
/// never writes, and [`DeviceTier::new`] does allocate them, so they come out of the pool.
/// Making the total per-tensor would move the partition of EVERY existing GLM run, which is a
/// baseline change and does not belong inside a feature commit; it belongs in its own,
/// measured against `docs/measurement/baseline-2026-08-16.md`.
fn resident_bytes(dir: &str, cfg: &ModelConfig, fmt: RoutedFmt, plan: PinPlan) -> Result<usize> {
    let skip = (!plan.selects).then_some("indexer.safetensors");
    let total = safetensors_bytes(dir, skip)?;
    let shared = expert_bytes(cfg, fmt)?;
    let cbs = if fmt == RoutedFmt::Vq3 {
        3 * VQ_K * VQ_DIM * 2
    } else {
        0
    };
    Ok(total + (plan.n_pin - cfg.dense_layers) * shared + cbs)
}

/// The two placement facts that are not the artifact's and not the budget's: how many layers
/// this run pins, and whether it places indexer weights. Both come off the run's flags.
///
/// A struct so [`resident_bytes`] keeps four parameters, and because they belong together: they
/// are the entire difference between one run's resident set and another's on the same artifact.
#[derive(Clone, Copy)]
struct PinPlan {
    /// `cfg.n_layers`, or one more when the MTP head rides along.
    n_pin: usize,
    /// Does attention select rows (`dsa`/`misa`)? Dense does not, and must not budget for an
    /// indexer it will not place.
    selects: bool,
}

/// One expert block's bytes in `fmt` — the routed unit size and the shared expert's.
/// The one place GLM's format set is confronted: `.f4` is a V4 container, and refusing
/// it here (rather than an `unreachable!` after a check somewhere upstream) keeps the
/// function total when a new caller arrives without the check.
fn expert_bytes(cfg: &ModelConfig, fmt: RoutedFmt) -> Result<usize> {
    match fmt {
        RoutedFmt::Vq3 => Ok(rivoli_artifact::quant::vq::vq_expert_bytes(
            cfg.hidden,
            cfg.moe_inter,
        )),
        RoutedFmt::I4 => Ok(rivoli_artifact::quant::int4::i4_expert_bytes(
            cfg.hidden,
            cfg.moe_inter,
        )),
        RoutedFmt::F4 => anyhow::bail!("GLM streams .vq3 or .i4; .f4 is a V4 format"),
    }
}

/// The routed experts as residency units, LAYER-MAJOR — the priority order handed to
/// `partition()`. Layer-major because decode's access is cyclic over layers: pinning a
/// prefix of it is the static partition that cyclic access makes optimal (the Belady
/// degenerate), and any per-expert evidence that beats uniform arrives later as a
/// reordering of this list, never as a second placement author.
///
/// The construction is [`stream_units`]'s and the ORDER is this function's, which is the
/// whole split: GLM's list skips the dense layers and V4's spans the artifact's own range,
/// and neither fact belongs in a shared helper.
///
/// The MTP head's 256 experts are the TAIL of this list when it is placed, which is the
/// favourable end: layer-major order means a pinned prefix reaches them last, so a run that
/// speculates does not evict a real layer's experts to keep the head's resident.
fn expert_units(cfg: &ModelConfig, n_pin: usize, unit: usize) -> Vec<Unit> {
    stream_units((n_pin - cfg.dense_layers) * cfg.n_experts, unit)
}

impl<'a> GlmPin<'a> {
    /// Build the resident set from the artifact directory `dir`, placing by
    /// `partition()`. See the module doc for the split of authorship.
    pub fn build(dir: &str, cfg: &'a ModelConfig, glm: GlmSpec, pin: PinCfg<'_>) -> Result<Self> {
        // Open the artifact: format meta (fp8 block), the resident safetensors,
        // codebooks, and the one streaming source. `open_dir` merges every
        // *.safetensors; the routed slab files are not safetensors and are ignored.
        let fmt = glm.fmt;
        let fmt_meta = FormatMeta::load(dir)?;
        let block = fmt_meta.fp8_block;
        let st = Safetensors::open_dir(dir)?;
        // Layers this pin PLACES. The MTP head is checkpoint layer `n_layers`, so asking to
        // speculate is asking for one more layer of everything: safetensors tensors, a shared
        // expert block, a routed slab file, and (in `GlmEngine::new`) a KV slab.
        //
        // Refused at the door with the artifact's own vocabulary rather than deferred to
        // whichever of the two loads happens to fail first: `open_routed` below would report
        // a missing `L78.<ext>` as an open error naming a path, which is true but does not
        // say that re-running the converter is the fix.
        let want_mtp = matches!(glm.speculate, Speculate::Mtp { .. });
        if want_mtp {
            ensure!(
                st.has(&format!("model.layers.{}.eh_proj.weight", cfg.n_layers)),
                "--mtp: this artifact carries no MTP head. `resident.safetensors` has no \
                 `model.layers.{}.eh_proj.weight`, so there is nothing to draft with — \
                 reconvert with a converter that keeps `num_nextn_predict_layers` layers, \
                 or drop --mtp",
                cfg.n_layers,
            );
            ensure!(
                std::fs::metadata(format!("{dir}/L{:02}.{}", cfg.n_layers, fmt.ext())).is_ok(),
                "--mtp: the MTP head's expert slab `L{:02}.{}` is missing. The head is a full \
                 MoE layer and streams its 8 picks like any other, so it needs a slab in the \
                 format this run decodes in — re-run the requantizer for layer {}, or decode \
                 in the format whose slab exists",
                cfg.n_layers,
                fmt.ext(),
                cfg.n_layers,
            );
        }
        let n_pin = cfg.n_layers + usize::from(want_mtp);
        // Row selection: which layers own an indexer, or EMPTY on a dense run. `indexer_layout`
        // is the validator — it refuses a snapshot whose config predates the indexer dims, and
        // it refuses a layer-0 "shared" (there is no preceding full layer to reuse) — so a dsa
        // run that gets past this line has a table it can trust for every layer.
        //
        // Called ONLY under a selecting mode, deliberately: a dense run must keep working on an
        // artifact with no indexer fields at all, which is the shape `indexer_layout`'s own doc
        // describes. `Streaming` never arrives (legality refuses it) and `Misa` is refused too,
        // but both are written into the match rather than swept into `_`: when misa lands it
        // must be a compile error here, not a silent dense fallback.
        let selects = matches!(glm.attn, AttnKind::Dsa | AttnKind::Misa);
        let full: Vec<bool> = match selects {
            true => cfg.indexer_layout()?,
            false => Vec::new(),
        };
        if selects {
            tracing::info!(
                "DSA indexer: {} full layers of {} own scoring weights, {} shared (reusing the \
                 nearest preceding full layer's selection); index_topk {}",
                full.iter().filter(|&&f| f).count(),
                full.len(),
                full.iter().filter(|&&f| !f).count(),
                cfg.index_topk,
            );
        }
        let plan = PinPlan { n_pin, selects };
        let dims = SetDims::new(
            cfg.dense_layers..n_pin,
            cfg.n_experts,
            cfg.hidden,
            cfg.moe_inter,
        );
        let src = ExpertSet::open_routed(dir, fmt, dims)?;
        let geom = RoutedGeom::new(&src)?;

        // THE PLACEMENT DECISION — one call, one author, and it runs before any device
        // allocation. The tier's SLACK is per-reservation alignment padding, which
        // `DeviceTier::place` charges at 256 B a placement.
        const SLACK: usize = 256 << 20; // 256 MiB
        let resident = resident_bytes(dir, cfg, fmt, plan)?;
        let tier_cap = resident + SLACK;
        let unit = src.expert_slot();
        let units = expert_units(cfg, n_pin, unit);
        // A batched forward submits the UNION of every token row's picks, and folds the ONE
        // routed-format shared expert in beside them — so the scratch bound is
        // `top_k * MAXROW + n_shared` and not one row's picks. `Batch::union` is where that
        // bound is checked, at startup, with the friendly message.
        let batch = Batch::union(cfg.top_k, super::MAXROW, cfg.n_shared, unit)?;
        let (_, pool) = PoolPlan::new("GLM", &units, tier_cap, batch).decide(pin)?;
        let mut tier = DeviceTier::new(tier_cap)?;

        // Codebooks resident (gate/up/down), narrowed f32 → fp16 at load. VQ only —
        // int4 decodes without a codebook.
        let mut codebooks = [std::ptr::null(); 3];
        if fmt == RoutedFmt::Vq3 {
            let cbs = load_codebooks(dir)?;
            for (i, cb) in cbs.iter().enumerate() {
                let half: Vec<u8> = cb
                    .iter()
                    .flat_map(|&v| rivoli_core::num::f32_to_f16(v).to_le_bytes())
                    .collect();
                codebooks[i] = tier.place(&half)? as *const u16;
            }
        }

        // Global tensors.
        let embed = place_i8(&mut tier, &st, "model.embed_tokens.weight")?;
        let lm_head = place_i8(&mut tier, &st, "lm_head.weight")?;
        let final_norm = place_f32(&mut tier, &st, "model.norm.weight")?;
        let (layers, moe_bias) = place_layers(
            &mut tier,
            &st,
            cfg,
            LayerSrc {
                src: &src,
                block,
                full: &full,
            },
        )?;
        // The head's own four tensors, AFTER the layer loop that already placed its ordinary
        // ones at `layers[n_layers]`.
        let mtp = match glm.speculate {
            Speculate::Off => None,
            Speculate::Mtp { min_conf } => {
                let lb = format!("model.layers.{}", cfg.n_layers);
                Some(MtpPin {
                    eh_proj: place_f32(&mut tier, &st, &format!("{lb}.eh_proj.weight"))?,
                    enorm: place_f32(&mut tier, &st, &format!("{lb}.enorm.weight"))?,
                    hnorm: place_f32(&mut tier, &st, &format!("{lb}.hnorm.weight"))?,
                    shared_norm: place_f32(
                        &mut tier,
                        &st,
                        &format!("{lb}.shared_head.norm.weight"),
                    )?,
                    min_conf,
                })
            }
        };
        // Only the positive: an ordinary GLM run should not narrate an absence.
        if want_mtp {
            tracing::info!(
                "MTP head placed: layer {} rides the routed pool like any other MoE layer",
                cfg.n_layers
            );
        }

        let routed = RoutedPool::new(pool, geom)?;

        Ok(Self {
            cfg,
            tier,
            embed,
            lm_head,
            final_norm,
            layers,
            mtp,
            full,
            moe_bias,
            codebooks,
            src,
            routed,
        })
    }

    /// Host router correction bias for a MoE `layer` (len n_experts).
    pub fn moe_bias(&self, layer: usize) -> &[f32] {
        &self.moe_bias[layer - self.cfg.dense_layers]
    }

    /// The three per-projection codebooks (gate/up/down), fp16. Null pointers in int4.
    pub fn codebooks(&self) -> [*const u16; 3] {
        self.codebooks
    }
}

/// The routed slab the shared blocks are carved from, plus the fp8 block size — the two
/// arguments that are neither the tier nor the config, bundled so [`place_layers`] keeps four
/// parameters. They travel together because both describe how a layer's weights are STORED.
#[derive(Clone, Copy)]
struct LayerSrc<'a> {
    src: &'a ExpertSet,
    block: usize,
    /// Per-layer "this layer owns an indexer" flags from `cfg.indexer_layout()`, or EMPTY on a
    /// dense run. Empty rather than `Option<&[bool]>` because the read below is
    /// `full.get(l).copied().unwrap_or(false)` either way — a dense run and a layer past the
    /// end of the table are the same answer, and the MTP head is exactly that second case.
    full: &'a [bool],
}

/// Place every layer's always-resident weights. `l` indexes both the weight-name
/// `format!`s and the dense/MoE split. Returns the layers and the host-side router
/// bias, which accrete together because both are per-MoE-layer.
///
/// **How many layers is the SLAB's question, not the config's.** The loop bound comes off
/// `src.layers().end`, which is `n_layers` or — when the run speculates — `n_layers + 1`. It
/// cannot disagree with `build`'s `n_pin` because `n_pin` is what built the `SetDims` the set
/// was opened over; taking it as a fifth parameter would restate that number for nothing (and
/// put this function over the arity gate).
fn place_layers(
    tier: &mut DeviceTier,
    st: &Safetensors,
    cfg: &ModelConfig,
    LayerSrc { src, block, full }: LayerSrc<'_>,
) -> Result<(Vec<LayerPin>, Vec<Vec<f32>>)> {
    let n_pin = src.layers().end;
    let off = src.slot_offsets();
    let mut layers = Vec::with_capacity(n_pin);
    let mut moe_bias = Vec::new();
    for l in 0..n_pin {
        let lb = format!("model.layers.{l}");
        let a = format!("{lb}.self_attn");
        let mlp = if l < cfg.dense_layers {
            LayerMlp::Dense(place_dense_mlp(tier, st, &format!("{lb}.mlp"), block)?)
        } else {
            let gate_w = place_f32(tier, st, &format!("{lb}.mlp.gate.weight"))?;
            let (bias, _) = st.typed(
                &format!("{lb}.mlp.gate.e_score_correction_bias"),
                Dtype::F32,
            )?;
            let bias = rivoli_artifact::quant::read_f32(bias);
            ensure!(
                bias.len() == cfg.n_experts,
                "layer {l} gate bias has {} entries, expected {}",
                bias.len(),
                cfg.n_experts
            );
            moe_bias.push(bias);
            // The always-resident shared expert rides the run's one routed format,
            // carved from the same slab the pool streams from.
            let shared_block = src.shared_block(l)?;
            let dst = tier.place(&shared_block)?;
            // SAFETY: `off` are this format's slot offsets and `shared_block` is one
            // whole expert block, so every offset lies inside the reservation.
            let shared = unsafe { slot_at(dst, &off) };
            LayerMlp::Moe { gate_w, shared }
        };
        // A LOCAL FIRST, then the indexer, then the push — and that order is the point, not an
        // accident of style.
        //
        // The promise M13 makes is that a dsa run places every weight a dense run places at the
        // SAME tier offset, so `tests/parity-glm.sh` compares the same arithmetic and the smoke's
        // `dsa == dense` cell cannot be green for a reason nobody meant. `DeviceTier::place` is a
        // bump allocator, so that promise is exactly "the indexer's five placements come after
        // this layer's nine".
        //
        // Written the obvious way — `let indexer = ...;` above a struct literal — it was
        // BACKWARDS: Rust runs the statement before the literal's fields, so the indexer landed
        // FIRST and shifted every ordinary weight on every full layer. Nothing downstream
        // noticed, because a kernel result does not depend on a device address and the 256 B
        // alignment is unconditional — which is exactly why this needed a reviewer and not a
        // test: the guarantee was false and every gate stayed green. Found 2026-08-17.
        let mut lp = LayerPin {
            input_ln: place_f32(tier, st, &format!("{lb}.input_layernorm.weight"))?,
            post_ln: place_f32(tier, st, &format!("{lb}.post_attention_layernorm.weight"))?,
            q_a: place_fp8(tier, st, &format!("{a}.q_a_proj"), block)?,
            q_a_ln: place_f32(tier, st, &format!("{a}.q_a_layernorm.weight"))?,
            q_b: place_fp8(tier, st, &format!("{a}.q_b_proj"), block)?,
            kv_a: place_fp8(tier, st, &format!("{a}.kv_a_proj_with_mqa"), block)?,
            kv_a_ln: place_f32(tier, st, &format!("{a}.kv_a_layernorm.weight"))?,
            kv_b: place_fp8(tier, st, &format!("{a}.kv_b_proj"), block)?,
            o_proj: place_fp8(tier, st, &format!("{a}.o_proj"), block)?,
            mlp,
            indexer: None,
        };
        // INLINE rather than a `place_indexer(tier, st, base, block)` helper, which is how this
        // was first written: rustfmt explodes that four-parameter signature into the same shape
        // `v4/pin.rs::place_compressor` already has, and `build.rs`'s duplication gate reported
        // the 41-token clone on the next build. One caller, so the helper bought only the
        // collision.
        //
        // The weights live in `indexer.safetensors` (209 MB, 147 tensors = 21 full layers x 7),
        // which `Safetensors::open_dir` already merged — there is no second opener, and the only
        // difference between a dense run and a dsa run is whether this arm is taken.
        //
        // The dims are confronted against the config HERE, at startup, once. `dsa.rs` sizes its
        // scratch from `cfg.index_n_heads`/`index_head_dim` while the GEMVs launch at the
        // TENSOR's own extents — two authorities with nothing between them, so a checkpoint whose
        // `wq_b` had more rows than `nh * hd` would write past `DeviceIndexer::q`. `place_fp8`
        // already confronts the scale grid against the weight shape for this same class of
        // defect; this is the other half of it.
        if full.get(l).copied().unwrap_or(false) {
            let ix = format!("{a}.indexer");
            let ip = IndexerPin {
                wk: place_fp8(tier, st, &format!("{ix}.wk"), block)?,
                wq_b: place_fp8(tier, st, &format!("{ix}.wq_b"), block)?,
                weights_proj: place_f32(tier, st, &format!("{ix}.weights_proj.weight"))?,
                k_norm_w: place_f32(tier, st, &format!("{ix}.k_norm.weight"))?,
                k_norm_b: place_f32(tier, st, &format!("{ix}.k_norm.bias"))?,
            };
            let (nh, hd) = (cfg.index_n_heads, cfg.index_head_dim);
            for (what, got, want) in [
                ("wk rows", ip.wk.o_dim, hd),
                ("wk cols", ip.wk.i_dim, cfg.hidden),
                ("wq_b rows", ip.wq_b.o_dim, nh * hd),
                ("wq_b cols", ip.wq_b.i_dim, cfg.q_lora_rank),
            ] {
                ensure!(
                    got == want,
                    "layer {l} indexer {what} is {got} but the config says {want} \
                     (index_n_heads {nh} x index_head_dim {hd}, hidden {}, q_lora_rank {}) — the \
                     selection scratch is sized from the config and the GEMV writes at the \
                     tensor's width, so a mismatch writes past it",
                    cfg.hidden,
                    cfg.q_lora_rank,
                );
            }
            lp.indexer = Some(ip);
        }
        layers.push(lp);
    }
    Ok((layers, moe_bias))
}
