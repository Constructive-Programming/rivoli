//! The V4 resident set (attention core, hyper-connections, the fp8 shared expert) plus the
//! `.f4` routed pool, placed by `core::residency::partition()`.
//!
//! Ported from `old:src/memory/pin.rs`'s `F4Pin` half, with the same ONE re-architecture
//! [`crate::glm::pin`] took and for the same reason: **the old build derived placement
//! itself** — the resident tier took the artifact's own byte length and the pool took
//! `pool_budget(capacity, tier_cap)`, i.e. "whatever is left". Here the split has one author:
//! the shared skeleton ([`super::f4_pin`]) enumerates the streamable units (the routed experts,
//! layer-major, through [`PoolPlan::for_set`](crate::resident::PoolPlan::for_set)), states the
//! [`Floor`](rivoli_core::residency::Floor) through
//! [`weights_only_floor`](crate::resident::weights_only_floor), and EXECUTES the
//! [`Partition`](rivoli_core::residency::Partition) that `partition()` returns. A budget below
//! the floor is a refusal with the arithmetic in it, at startup, before any device allocation
//! (P6; INV-8 is the monotonicity gate on the function this defers to). This file places V4's
//! own tensors.
//!
//! **A separate type from [`GlmPin`](crate::glm::pin::GlmPin), for the reason
//! `rivoli_artifact` keeps `V4Config` separate from `ModelConfig`:** the two architectures
//! share no tensor name, no attention shape and no expert format, and one pin parameterised
//! by an arch flag is a GLM-shaped placement path one `if` away from running on a V4
//! artifact. What IS shared is factored — [`crate::resident`]'s placers and floor,
//! [`crate::routed`]'s pool, `ExpertSet` itself, and the build skeleton V4.1 shares
//! ([`super::f4_pin`]) — and this arm is where `RoutedFmt::F4` is
//! OWNED rather than refused (`glm::pin::expert_bytes` bails on it by name).
//!
//! # What this pin does NOT place, and why it is a decision
//!
//! * **An int8 embed or head.** V4 carries both as bf16 and the int8 launchers are GLM's;
//!   widening them at load would double 2.1 GB of resident set to paper over a missing
//!   kernel, and whether to requantize is a quality question with a paired-dNLL measurement
//!   attached. [`Bf16Weight`](crate::resident::Bf16Weight) is the type that says so.
//!
//! The lightning indexer (`attn.indexer.*` on the 21 ratio-4 layers, ~374 MB) used to head
//! this list — counted in [`safetensors_bytes`](crate::resident::safetensors_bytes)'s total
//! but never placed, because the positional selection read nothing. The scored selection (M15)
//! is its reader, so it is placed like everything else now; the tier was ALREADY sized for it, so the pool loses
//! nothing. Placement is unconditional even though an engine below
//! [`super::select::positional_context_limit`] never launches against it: the pin cannot
//! know `max_ctx` (it is the ENGINE's argument), and a conditional placement would make the
//! resident layout a function of a decode parameter — the exact coupling P6 forbids.

use super::f4_pin::{F4Dims, F4Layout, F4Pin, place_hc, place_shared, read_bias};
use super::geometry::FP8_BLOCK;
use crate::device::DeviceTier;
use crate::resident::{
    Fp8Mlp, Fp8Source, Fp8Weight, HyperConn, PinCfg, dims2, place_f32, place_fp8,
};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::v4_config::V4Config;

/// One `Compressor`'s four tensors, all f32 in the artifact.
///
/// They are f32 because `Compressor.__init__` declares `wkv`/`wgate` fp32 and its forward
/// runs `x.float()` ("compression need fp32", the reference's own comment), so the converter
/// widens rather than choosing. Extents are NOT stored: they vary with `compress_ratio`
/// (`ape` is `[ratio, coff·head_dim]`) and belong to the [`super::geometry::Geom`] that
/// derives them, not to the pin that places them.
#[derive(Clone, Copy)]
pub struct CompressorWeights {
    pub ape: *const f32,
    pub norm: *const f32,
    pub wgate: *const f32,
    pub wkv: *const f32,
}

/// One layer's lightning indexer: the two projections and its nested compressor.
///
/// `wq_b` is the one fp8 tensor on this path (it ships a `.weight_scale_inv`, `[64, 8]` —
/// the same 128-block grid as every attention projection); `weights_proj` and the
/// compressor's four are f32 in the artifact, widened by the converter from bf16 exactly as
/// the attention compressor's were, and the engine narrows the GEMM operands back at build
/// ([`super::kvcompress`]'s `narrow_to_bf16` carries why that is exact). The nested
/// compressor reuses [`CompressorWeights`] because it IS the same four tensors at a
/// different width — `index_head_dim` (128) against the attention's `head_dim` (512) — and
/// what separates the two at launch is the [`super::geometry::Quantize`] finish, not the
/// field types.
pub struct IndexerWeights {
    pub wq_b: Fp8Weight,
    /// `[index_n_heads, hidden]` f32.
    pub weights_proj: *const f32,
    pub compressor: CompressorWeights,
}

/// How a layer's gate SELECTS experts.
///
/// A sum type rather than two `Option`s because the two are exclusive in the checkpoint — a
/// hash layer carries `ffn.gate.tid2eid` and no `.bias`, a scored layer the reverse — so
/// `Some`/`Some` and `None`/`None` are states no artifact can be in.
/// `V4Config::layer_routes_by_hash` decides which and the converter wrote whichever it
/// decided, so the config and the artifact cannot disagree without one of them failing.
///
/// Both variants are HOST-side, like GLM's router bias: V4's routing (sqrt-softplus scoring,
/// bias, top-k) runs on the CPU, and the hash path is a lookup by TOKEN ID, which the host
/// already holds. Placing 6.2 MB of `tid2eid` per hash layer on the device to index it there
/// would buy nothing — and the range check below is only expressible host-side.
pub enum GateRoute {
    /// `tid2eid[token * top_k + j]` — already range-checked, see [`parse_tid2eid`].
    Hash { tid2eid: Vec<u32> },
    /// The router correction bias added before top-k, `n_experts` long.
    Scored { bias: Vec<f32> },
}

/// One V4 layer's resident weights.
pub struct V4LayerPin {
    pub attn_norm: *const f32,
    pub ffn_norm: *const f32,
    /// `q_norm` (over `q_lora_rank`). The weightless QK-norm that follows `wq_b` has no
    /// tensor at all — it is `rsqrt(mean(q²) + eps)`.
    pub q_norm: *const f32,
    /// `kv_norm` (over `head_dim`). Also `[d]` and also f32, which is exactly why the
    /// compressor's own `norm` is a different field on a different struct.
    pub kv_norm: *const f32,
    /// `[n_heads]` f32, added to the softmax DENOMINATOR only.
    pub attn_sink: *const f32,
    pub wq_a: Fp8Weight,
    pub wq_b: Fp8Weight,
    /// ONE kv entry, `head_dim` wide, serving as both K and V for every head.
    pub wkv: Fp8Weight,
    /// `[wkv ‖ wq_a]` as one `[head_dim + q_lora_rank, hidden]` weight — [`Self::wkv`] and
    /// [`Self::wq_a`] are VIEWS into this placement, so it costs no bytes. `Some` whenever
    /// the seam divides the scale block (this checkpoint: `512 % 128 == 0`). See
    /// [`place_fp8_qkv`], and `super::attn::Weights::wqkv` for what a decode does with it.
    pub wqkv: Option<Fp8Weight>,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    /// Router gate `[n_experts, hidden]` f32, device-side (the scores are a GEMV).
    pub gate_w: *const f32,
    pub route: GateRoute,
    pub hc_attn: HyperConn,
    pub hc_ffn: HyperConn,
    /// The always-on shared expert — fp8 e4m3, resident, NOT in the `.f4`. This is what makes
    /// `.f4` a name for the ROUTED experts only. Same type as a GLM dense layer's MLP, which
    /// is the honest reading: one weight set, three fp8 projections, read by every row.
    pub shared: Fp8Mlp,
    /// Present iff `compress_ratio != 0` — the same condition
    /// [`super::geometry::Geom::attention`] returns `Some` for, decided from the same config
    /// in a different file. `super::kvcompress` asserts the two agree rather than assuming.
    pub compressor: Option<CompressorWeights>,
    /// Present iff `compress_ratio == 4` — [`super::geometry::LayerKind::has_indexer`]'s
    /// condition, decided from the config like [`V4LayerPin::compressor`]'s and for the same
    /// reason: an artifact whose tensors disagree with `compress_ratios` must fail at load,
    /// not take whichever branch it happens to satisfy.
    pub indexer: Option<IndexerWeights>,
}

/// Place one `Compressor` — the attention's own, and the indexer's nested one, which differ
/// only in width and are therefore the same four names under different prefixes.
fn place_compressor(
    tier: &mut DeviceTier,
    st: &Safetensors,
    base: &str,
) -> Result<CompressorWeights> {
    Ok(CompressorWeights {
        ape: place_f32(tier, st, &format!("{base}.ape"))?,
        norm: place_f32(tier, st, &format!("{base}.norm.weight"))?,
        wgate: place_f32(tier, st, &format!("{base}.wgate.weight"))?,
        wkv: place_f32(tier, st, &format!("{base}.wkv.weight"))?,
    })
}

/// Place a V4 layer's `wkv` and `wq_a` as ONE fp8 placement — `wkv`'s rows FIRST, then
/// `wq_a`'s, weight bytes and scale grids each concatenated row-wise — and resolve the two
/// original weights as VIEWS into it (offsets, zero extra bytes), plus the whole
/// `[head_dim + q_lora_rank, hidden]` concat a fused decode GEMV reads.
///
/// kv FIRST because the fused output row must land the KV entry at the base of the attention
/// scratch's `kv` buffer, where every consumer already looks. The seam is scale-exact iff
/// `wkv`'s row count is a multiple of `block` — the kernel's scale row is
/// `j >> log2(block)`, so row `head_dim + r` reads concatenated scale row
/// `head_dim/block + r/block` exactly when nothing straddles. **A checkpoint where it does
/// not divide gets two ordinary placements and NO fused weight**, and decode runs the
/// two-launch path unchanged; that is the whole reason the return is an `Option` rather than
/// an `ensure!`.
///
/// The two GEMVs it replaces are grid-starved rather than bandwidth-bound (512 and 1024 waves
/// against ~2560 wave slots), so this is a launch-shape win and not a byte one — and every
/// output value is bit-identical, because it is the same kernel over the same per-row `k`
/// with a taller grid. What MOVES is where the q intermediate lands; `super::attn` owns that.
fn place_fp8_qkv(
    tier: &mut DeviceTier,
    st: &Safetensors,
    attn: &str,
    block: usize,
) -> Result<(Fp8Weight, Fp8Weight, Option<Fp8Weight>)> {
    let mut parts = Vec::with_capacity(2);
    for name in ["wkv", "wq_a"] {
        let wname = format!("{attn}.{name}.weight");
        let (w, shape) = st.typed(&wname, Dtype::F8E4M3)?;
        let (sc, _) = st.typed(&format!("{attn}.{name}.weight_scale_inv"), Dtype::F32)?;
        let (o, i) = dims2(&wname, shape)?;
        parts.push((w, sc, o, i));
    }
    let [(kw, ks, ko, ki), (qw, qs, qo, qi)] = parts[..] else {
        unreachable!("two names pushed above");
    };
    if ki != qi || !ko.is_multiple_of(block) {
        // The unfused fallback goes back through `place_fp8`, so both tensors still get the
        // scale-grid extent check — which is the reason this arm reaches for that placer
        // rather than the reference's, and the reason this branch is not a second placer.
        return Ok((
            place_fp8(tier, st, &format!("{attn}.wkv"), block)?,
            place_fp8(tier, st, &format!("{attn}.wq_a"), block)?,
            None,
        ));
    }
    // The grids must BE the `ceil(o/block) x ceil(i/block)` f32 the kernel indexes, or the
    // row-wise concat below would misattribute scale rows silently. `place_fp8` makes the
    // same check from a `shape`; this one is on the BYTE LENGTH, because the concat is what
    // the offset arithmetic below indexes into.
    let cols = ki.div_ceil(block);
    for (sc, o, what) in [(ks, ko, "wkv"), (qs, qo, "wq_a")] {
        ensure!(
            sc.len() == o.div_ceil(block) * cols * size_of::<f32>(),
            "{attn}.{what}.weight_scale_inv is {} bytes, expected [{}, {cols}] f32 = {}",
            sc.len(),
            o.div_ceil(block),
            o.div_ceil(block) * cols * size_of::<f32>()
        );
    }
    let packed = tier.place(&[kw, qw].concat())?;
    let scale = tier.place(&[ks, qs].concat())? as *const f32;
    // SAFETY: both offsets are inside the two placements above — `wq_a`'s rows start `ko`
    // weight rows (`ko/block` scale rows, exact by the divisibility gate) in.
    let (a_packed, a_scale) = unsafe { (packed.add(ko * ki), scale.add((ko / block) * cols)) };
    let view = |packed, scale, o_dim| Fp8Weight {
        packed,
        scale,
        block,
        o_dim,
        i_dim: ki,
    };
    Ok((
        view(packed, scale, ko),
        view(a_packed, a_scale, qo),
        Some(view(packed, scale, ko + qo)),
    ))
}

/// The three extents a hash table is checked against.
///
/// A struct because they are three bare `usize` and every one is plausible in another's
/// position: this checkpoint's `vocab` and `n_experts` are both counts of things and `top_k`
/// is a small one, so a transposed pair produces a shape check that passes on the wrong
/// rectangle. Named fields move that mistake to the one construction site.
#[derive(Clone, Copy)]
struct HashDims {
    vocab: usize,
    top_k: usize,
    n_experts: usize,
}

impl HashDims {
    fn of(cfg: &V4Config) -> Self {
        Self {
            vocab: cfg.vocab,
            top_k: cfg.top_k,
            n_experts: cfg.n_experts,
        }
    }
}

/// `ffn.gate.tid2eid` (I64) parsed into expert ids that are valid by construction.
///
/// **Nothing downstream has ever looked at these.** The converter shape-checks the tensor
/// against `[vocab, top_k]` and then copies it verbatim, so no VALUE is ever read, and the
/// MoE launch path indexes its descriptor array with whatever arrives. An entry outside
/// `0..n_experts` therefore selects another expert's slot, or reads past the array, and
/// `moe.hip`'s own note records that the kernel does not check.
///
/// Parsed to `u32` rather than checked and left `i64`, so the check and the storage are one
/// act: a negative or oversized id cannot exist in the returned vector. `u32::try_from`
/// rather than `as u32` because the cast truncates — 2^32 would become 0, an id that is
/// perfectly in range. 775,680 entries per hash layer x 3 layers, read once at startup.
///
/// Takes [`HashDims`] rather than `&V4Config` so its test needs no config, and so no machine
/// can end up running a vacuous version of it.
fn parse_tid2eid(raw: &[u8], shape: &[usize], d: HashDims) -> Result<Vec<u32>> {
    let (vocab, top_k, n_experts) = (d.vocab, d.top_k, d.n_experts);
    ensure!(
        shape == [vocab, top_k],
        "ffn.gate.tid2eid: shape {shape:?} != [{vocab}, {top_k}]"
    );
    // The EXTENT, separately from the shape. `Safetensors::typed` matches the dtype and
    // nothing else — a tensor's byte span comes from the header's `data_offsets` and is never
    // confronted with `product(shape) * 8` — so a tensor whose span disagrees with its
    // declared shape passes the check above, `chunks_exact` drops the partial tail, and the
    // returned table is SHORT. `GateRoute::Hash`'s consumer indexes it at `token * top_k + j`,
    // so a short table is an out-of-bounds read for the last tokens.
    let want = vocab * top_k * 8;
    ensure!(
        raw.len() == want,
        "ffn.gate.tid2eid: {} bytes for shape [{vocab}, {top_k}] — expected {want}",
        raw.len()
    );
    raw.chunks_exact(8)
        .enumerate()
        .map(|(k, c)| {
            let v = i64::from_le_bytes(c.try_into()?);
            let e = u32::try_from(v).ok().filter(|&e| (e as usize) < n_experts);
            e.with_context(|| {
                format!(
                    "ffn.gate.tid2eid[{}][{}] = {v}, outside 0..n_experts={n_experts}",
                    k / top_k,
                    k % top_k,
                )
            })
        })
        .collect()
}

/// The V4 resident weight set: the [`F4Pin`] skeleton over V4's layers, with `hc_head` as its
/// one extra model-level tensor.
pub type V4Pin = F4Pin<V4LayerPin, HyperConn>;

impl V4Pin {
    /// Build the V4 resident set and its `.f4` streaming pool from artifact directory `dir`.
    pub fn build(dir: &str, cfg: &V4Config, pin: PinCfg<'_>) -> Result<Self> {
        // `super::ROWS` rows — a fact about this arm's kernels rather than a preference:
        // `moe_f4.rs` instantiates the FP4 expert range at `R = 1` only, so a V4 decode is
        // structurally single-row and there is no union to take.
        let dims = F4Dims {
            layout: F4Layout::Artifact,
            label: "V4",
            n_layers: cfg.n_layers,
            n_experts: cfg.n_experts,
            hidden: cfg.hidden,
            moe_inter: cfg.moe_inter,
            vocab: cfg.vocab,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            top_k: cfg.top_k,
            rows: super::ROWS,
            fp8_block: FP8_BLOCK,
        };
        F4Pin::assemble(dir, dims, pin, |from, range| {
            let Fp8Source { tier, st, block } = from;
            let hc_head = place_hc(tier, st, "hc_head")?;
            Ok((
                hc_head,
                place_layers(Fp8Source::new(tier, st, block), cfg, range)?,
            ))
        })
    }
}

/// Place every layer the artifact holds, in artifact order.
///
/// The closure [`V4Pin::build`] hands the skeleton, so the tensor names stay out of the
/// function whose subject is the placement decision.
fn place_layers(
    from: Fp8Source<'_>,
    cfg: &V4Config,
    range: &std::ops::Range<usize>,
) -> Result<Vec<V4LayerPin>> {
    let Fp8Source { tier, st, block } = from;
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        let lb = format!("layers.{l}");
        let a = format!("{lb}.attn");
        let route = place_route(st, cfg, l, &lb)?;
        // wkv + wq_a go through the concat placer: one placement, three views.
        let (wkv, wq_a, wqkv) = place_fp8_qkv(tier, st, &a, block)?;
        // The concat seams at the TENSOR's row count while the fused landing offset is the
        // CONFIG's `head_dim` — a checkpoint where they disagree would put the q intermediate
        // at the wrong offset silently. (The split path is equally wrong under such a
        // mismatch, but wrongly DIMENSIONED, which fails louder.) Load-time and not a
        // `debug_assert!` in the launch path, because that one is compiled out exactly when
        // benchmarks run.
        if wqkv.is_some() {
            ensure!(
                wkv.o_dim == cfg.head_dim && wq_a.o_dim == cfg.q_lora_rank,
                "layer {l}: wkv/wq_a rows ({}, {}) disagree with the config's \
                 head_dim/q_lora_rank ({}, {}) — the fused qkv landing offset would be wrong",
                wkv.o_dim,
                wq_a.o_dim,
                cfg.head_dim,
                cfg.q_lora_rank
            );
        }
        let mut fp8 = |name: &str| place_fp8(tier, st, &format!("{a}.{name}"), block);
        let (wq_b, wo_a, wo_b) = (fp8("wq_b")?, fp8("wo_a")?, fp8("wo_b")?);
        layers.push(V4LayerPin {
            attn_norm: place_f32(tier, st, &format!("{lb}.attn_norm.weight"))?,
            ffn_norm: place_f32(tier, st, &format!("{lb}.ffn_norm.weight"))?,
            q_norm: place_f32(tier, st, &format!("{a}.q_norm.weight"))?,
            kv_norm: place_f32(tier, st, &format!("{a}.kv_norm.weight"))?,
            attn_sink: place_f32(tier, st, &format!("{a}.attn_sink"))?,
            wq_a,
            wq_b,
            wkv,
            wqkv,
            wo_a,
            wo_b,
            gate_w: place_f32(tier, st, &format!("{lb}.ffn.gate.weight"))?,
            route,
            hc_attn: place_hc(tier, st, &format!("{lb}.hc_attn"))?,
            hc_ffn: place_hc(tier, st, &format!("{lb}.hc_ffn"))?,
            shared: place_shared(Fp8Source::new(tier, st, block), l, cfg.n_experts)?,
            // Driven off the CONFIG, never off `st.has(..)` — the same choice the converter
            // made and for the same reason: a layer whose tensors disagree with
            // `compress_ratios` must fail here, not silently take whichever branch the
            // artifact happens to satisfy.
            compressor: cfg
                .layer_has_compressor(l)?
                .then(|| place_compressor(tier, st, &format!("{a}.compressor")))
                .transpose()?,
            // The lightning indexer, same rule: `wq_b` through the fp8 placer (scale-grid
            // checked like every other quantized projection), `weights_proj` as f32, and
            // the nested compressor through `place_compressor` — the same four names the
            // attention one has, under the `attn.indexer.compressor` prefix. Inline
            // rather than a fourth placer fn: it is three lines with one caller, and its
            // signature would be `place_fp8_qkv`'s to the token.
            indexer: cfg
                .layer_has_indexer(l)?
                .then(|| -> Result<IndexerWeights> {
                    Ok(IndexerWeights {
                        wq_b: place_fp8(tier, st, &format!("{a}.indexer.wq_b"), block)?,
                        weights_proj: place_f32(
                            tier,
                            st,
                            &format!("{a}.indexer.weights_proj.weight"),
                        )?,
                        compressor: place_compressor(tier, st, &format!("{a}.indexer.compressor"))?,
                    })
                })
                .transpose()?,
        });
    }
    Ok(layers)
}

/// One layer's [`GateRoute`], read HOST-side. Driven off the config for [`place_layers`]'s
/// reason.
fn place_route(st: &Safetensors, cfg: &V4Config, l: usize, lb: &str) -> Result<GateRoute> {
    if cfg.layer_routes_by_hash(l) {
        let (raw, shape) = st.typed(&format!("{lb}.ffn.gate.tid2eid"), Dtype::I64)?;
        let tid2eid =
            parse_tid2eid(raw, shape, HashDims::of(cfg)).with_context(|| format!("layer {l}"))?;
        return Ok(GateRoute::Hash { tid2eid });
    }
    let bias = read_bias(st, &format!("{lb}.ffn.gate.bias"), cfg.n_experts)?;
    Ok(GateRoute::Scored { bias })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)] // tests: panic-on-failure is the idiom

    use super::*;

    /// The table's own bytes, `[vocab, top_k]` row-major i64.
    fn table(ids: &[i64]) -> Vec<u8> {
        ids.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// **Every way a hash table can be unusable, refused by name** — and each case starts
    /// from one that PASSES, so no case can be passing for another's reason.
    ///
    /// The two length checks are separate for a reason a shape check alone cannot cover: a
    /// declared `[vocab, top_k]` whose byte span is short passes the shape test, and
    /// `chunks_exact` then drops the tail rather than failing, leaving a table the consumer
    /// indexes past for the last tokens.
    #[test]
    fn a_hash_table_is_refused_for_shape_extent_and_every_out_of_range_id() {
        let d = HashDims {
            vocab: 3,
            top_k: 2,
            n_experts: 8,
        };
        let (vocab, top_k) = (d.vocab, d.top_k);
        let good = table(&[0, 7, 3, 3, 1, 6]);
        assert_eq!(
            parse_tid2eid(&good, &[vocab, top_k], d).expect("the shipped shape must parse"),
            vec![0u32, 7, 3, 3, 1, 6]
        );
        let cases: [(&[usize], Vec<u8>, &str); 4] = [
            (&[top_k, vocab], good.clone(), "shape"),
            (&[vocab, top_k], good[..40].to_vec(), "expected 48"),
            (&[vocab, top_k], table(&[0, 7, 3, -1, 1, 6]), "= -1"),
            (
                &[vocab, top_k],
                table(&[0, 7, 3, 8, 1, 6]),
                "outside 0..n_experts=8",
            ),
        ];
        for (shape, raw, want) in cases {
            let msg = format!(
                "{}",
                parse_tid2eid(&raw, shape, d).expect_err("must refuse")
            );
            assert!(msg.contains(want), "wrong refusal for {want:?}: {msg}");
        }
    }

    /// `u32::try_from`, never `as u32`. The cast truncates, so `2^32` would arrive as `0` —
    /// an id that is perfectly in range and selects a real expert's slot. This is the one
    /// case a range check written the obvious way lets through.
    #[test]
    fn an_id_that_truncates_into_range_is_still_refused() {
        let raw = table(&[1 << 32, 1]);
        let d = HashDims {
            vocab: 1,
            top_k: 2,
            n_experts: 8,
        };
        let msg = format!(
            "{}",
            parse_tid2eid(&raw, &[1, 2], d).expect_err("must refuse")
        );
        assert!(msg.contains("4294967296"), "wrong refusal: {msg}");
    }
}
