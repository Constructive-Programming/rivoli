//! The exact tensor census of DeepSeek-V4.1-Flash-1017, and the resident set it implies.
//!
//! **The checkpoint is 96,085 tensors in 48 shards and the five categories are pinned
//! EXACTLY** (`docs/investigations/v41-port.md` §2): 1,246 trunk, 92,160 routed FP4 experts,
//! 12 Engram, 2,401 MTP/DSpark, 266 vision. A checkpoint that differs by one tensor is not
//! the checkpoint this converter was written for, and the refusal names the tensor rather
//! than reporting a byte count — the failure mode a bare total would hide is a rename plus a
//! rename, which keeps the total and moves a weight.
//!
//! **The trunk and Engram expectations are GENERATED from the config, not listed.** Every
//! resident tensor is built here with the shape the config implies, so this module answers
//! two questions with one table: does the index hold exactly these names, and does each one
//! have the shape the engine will size its launches from? `convert_v4` had the same job in
//! `confront_config_with_tensors`, but that table named a dozen tensors by hand; here the
//! table IS the resident writer's work list, so a tensor cannot be written without first
//! having been confronted.
//!
//! **Exclusions are by NAME and counted by family**, never absorbed by a prefix that a new
//! tensor could join silently: 259 `vision.*` + 4 `aligner.*` + 3 `image_*` = 266, and
//! `mtp.0/1/2` = 801/798/802 = 2,401. Any name matching no family is a hard error, which is
//! the "a skipped tensor not in the named exclusion set fails" half of the port checklist.

use std::collections::BTreeSet;

use anyhow::{Context, Result, bail, ensure};
use rivoli_artifact::engram::{HASH_COLS, HEAD_DIM};
use rivoli_artifact::format::Dtype;
use rivoli_artifact::quant::V4_PROJ;
use rivoli_artifact::v41_config::V41TextConfig;

/// The five category totals of the shipped index.
pub const TRUNK: usize = 1_246;
pub const ROUTED: usize = 92_160;
pub const ENGRAM: usize = 12;
pub const VISION: usize = 266;
pub const MTP: usize = 2_401;
pub const TOTAL: usize = 96_085;

/// `metadata.total_size` of the shipped index — 475.24 GiB, and the one number that closes
/// the census against bytes rather than against a tensor count two renames could preserve.
pub const TOTAL_BYTES: u64 = 510_286_023_000;

/// The HuggingFace revision this converter was written against, used only when the snapshot's
/// `.cache/huggingface/download/config.json.metadata` is absent (a copy that dropped dotfiles).
pub const SOURCE_REVISION: &str = "08c8657f02291e11b6f6b63e0e16014f8e748518";

/// `vision.*` / `aligner.*` / `image_*` — three families, three counts.
const VISION_FAMILIES: [usize; 3] = [259, 4, 3];
/// `mtp.0`, `mtp.1`, `mtp.2` — the three DSpark draft layers.
const MTP_LAYERS: [usize; 3] = [801, 798, 802];
/// `(2 + hc_mult) · hc_mult` rows of hyper-connection coefficients.
const HC_MIX: usize = 6;
/// `engram.q_weight`/`k_weight` are `[4, dim]`: the gate's low-rank query/key width, which
/// the checkpoint fixes at 4 and the config carries no field for.
const ENGRAM_GATE_RANK: usize = 4;
/// The six Engram tensors of a layer: two table halves (the side file) and four small weights.
const ENGRAM_SUFFIXES: [&str; 6] = [
    "embed.weight",
    "embed.scale",
    "q_weight",
    "k_weight",
    "wkv.weight",
    "wkv.scale",
];

/// What the resident writer does with one source tensor. Spelled out rather than inferred
/// from the dtype, because bf16 alone does not say which: `norm.weight` is widened (the
/// loader reads norms as f32) while `embed`/`head` stay bf16 on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emit {
    /// F8_E4M3 weight + F8_E8M0 scale at [`rivoli_artifact::v41_config::QUANT_BLOCK`],
    /// emitted as `<name>.weight` + `<name>.weight_scale_inv`.
    Fp8E8m0,
    /// Same dtype, same bytes.
    Verbatim(Dtype),
    /// bf16 → f32.
    WidenToF32,
}

/// One resident tensor: the source base name (`<name>.weight`/`.scale` for [`Emit::Fp8E8m0`]),
/// how to emit it, and the shape the config implies for its weight.
pub struct ResidentTensor {
    pub name: String,
    pub emit: Emit,
    pub shape: Vec<usize>,
}

/// One Engram table, which is a row-addressed side file rather than a resident tensor.
pub struct EngramTable {
    pub layer: usize,
    pub rows: u64,
}

/// The category counts, in the order the port doc prints them.
#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub trunk: usize,
    pub routed: usize,
    pub engram: usize,
    pub vision: usize,
    pub mtp: usize,
}

impl Counts {
    pub const fn total(&self) -> usize {
        self.trunk + self.routed + self.engram + self.vision + self.mtp
    }
}

/// Everything the converter needs that the index and the config together decide.
pub struct Census {
    /// The resident set, in write order (model level, then layers ascending).
    pub resident: Vec<ResidentTensor>,
    /// The two Engram tables, in `engram_layer_ids` order.
    pub engram: Vec<EngramTable>,
    pub counts: Counts,
}

/// A name the converter consumes: everything except the 266 vision and 2,401 MTP tensors.
///
/// ONE predicate, because it drives two things that have to agree — which shards
/// `open_indexed` maps, and what the census classified as consumable. As two lists, adding a
/// family to the census alone meant its shard was never opened, failing as "tensor not
/// found", which points at the checkpoint rather than at the filter.
pub fn is_consumed(name: &str) -> bool {
    !(name.starts_with("vision.")
        || name.starts_with("aligner.")
        || name.starts_with("mtp.")
        || image_embedding(name))
}

/// The index's tensor names and its declared byte total. Read whole: 7.4 MB, and the census
/// cannot be a filter over what `open_indexed` happened to map.
fn read_index(src_dir: &str) -> Result<(Vec<String>, u64)> {
    let path = format!("{src_dir}/model.safetensors.index.json");
    let bytes = std::fs::read(&path).with_context(|| format!("read {path}"))?;
    let idx: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {path}"))?;
    let map = idx["weight_map"]
        .as_object()
        .with_context(|| format!("{path}: no weight_map"))?;
    let total = idx["metadata"]["total_size"]
        .as_u64()
        .with_context(|| format!("{path}: no metadata.total_size"))?;
    Ok((map.keys().cloned().collect(), total))
}

/// How one index name is accounted for. The payload is the family's own coordinate: a layer
/// id for trunk/routed/Engram, a family slot for vision, an MTP layer for DSpark.
#[derive(Clone, Copy)]
enum Class {
    Trunk,
    Routed(usize),
    Engram,
    Vision(usize),
    Mtp(usize),
}

fn image_embedding(name: &str) -> bool {
    matches!(name, "image_start" | "image_end" | "image_newline")
}

fn split_layer(name: &str) -> Result<(usize, &str)> {
    let rest = name
        .strip_prefix("layers.")
        .with_context(|| format!("unclassified tensor {name}"))?;
    let (layer, tail) = rest
        .split_once('.')
        .with_context(|| format!("{name}: no field after the layer id"))?;
    let layer: usize = layer
        .parse()
        .with_context(|| format!("{name}: layer id is not a number"))?;
    Ok((layer, tail))
}

fn mtp_index(name: &str) -> Result<usize> {
    let rest = name
        .strip_prefix("mtp.")
        .with_context(|| format!("unclassified tensor {name}"))?;
    let (index, _) = rest
        .split_once('.')
        .with_context(|| format!("{name}: malformed MTP name"))?;
    let index: usize = index
        .parse()
        .with_context(|| format!("{name}: MTP layer id is not a number"))?;
    ensure!(
        index < MTP_LAYERS.len(),
        "{name}: MTP layer {index} outside 0..{}",
        MTP_LAYERS.len()
    );
    Ok(index)
}

/// Check one routed-expert name: `ffn.experts.{e}.{w1,w3,w2}.{weight,scale}`, `e` in range.
fn routed_projection(rest: &str, cfg: &V41TextConfig, name: &str) -> Result<()> {
    let (expert, proj) = rest
        .split_once('.')
        .with_context(|| format!("{name}: malformed routed-expert name"))?;
    let expert: usize = expert
        .parse()
        .with_context(|| format!("{name}: expert id is not a number"))?;
    ensure!(
        expert < cfg.n_routed_experts,
        "{name}: expert {expert} outside 0..{}",
        cfg.n_routed_experts
    );
    let known = V4_PROJ
        .iter()
        .any(|p| proj == format!("{p}.weight") || proj == format!("{p}.scale"));
    ensure!(known, "{name}: unknown routed-expert projection {proj}");
    Ok(())
}

/// Classify one name, validating its family's own spelling as it goes. A name matching no
/// family is a refusal that names it — the "skipped tensor not in the named exclusion set"
/// gate.
fn classify(name: &str, cfg: &V41TextConfig) -> Result<Class> {
    if name.starts_with("vision.") {
        return Ok(Class::Vision(0));
    }
    if name.starts_with("aligner.") {
        return Ok(Class::Vision(1));
    }
    if image_embedding(name) {
        return Ok(Class::Vision(2));
    }
    if name.starts_with("mtp.") {
        return Ok(Class::Mtp(mtp_index(name)?));
    }
    if matches!(name, "embed.weight" | "head.weight" | "norm.weight") {
        return Ok(Class::Trunk);
    }
    let (layer, tail) = split_layer(name)?;
    ensure!(
        layer < cfg.num_hidden_layers,
        "{name}: layer {layer} outside 0..{}",
        cfg.num_hidden_layers
    );
    if let Some(rest) = tail.strip_prefix("ffn.experts.") {
        routed_projection(rest, cfg, name)?;
        return Ok(Class::Routed(layer));
    }
    if let Some(rest) = tail.strip_prefix("engram.") {
        ensure!(
            cfg.engram_layer_ids.contains(&layer),
            "{name}: Engram tensor on a layer the config does not name"
        );
        ensure!(
            ENGRAM_SUFFIXES.contains(&rest),
            "{name}: unknown Engram tensor {rest}"
        );
        return Ok(Class::Engram);
    }
    Ok(Class::Trunk)
}

fn tensor(name: String, emit: Emit, shape: Vec<usize>) -> ResidentTensor {
    ResidentTensor { name, emit, shape }
}

fn is_engram_name(name: &str) -> bool {
    name.starts_with("layers.") && name.contains(".engram.")
}

/// The resident set, generated from the config: model level first, then layers ascending.
///
/// `1,246` trunk + the 8 Engram small weights (`q_weight`, `k_weight`, and `wkv`'s pair on
/// layers 1 and 14) = 1,254 source tensors. The two `embed` halves per layer are the side
/// file instead, and they are in [`Self::engram`] rather than here.
fn expected(cfg: &V41TextConfig) -> Result<(Vec<ResidentTensor>, Vec<EngramTable>)> {
    let h = cfg.hidden_size;
    let mut resident = Vec::with_capacity(TRUNK + 8);
    resident.push(tensor(
        "embed.weight".into(),
        Emit::Verbatim(Dtype::Bf16),
        vec![cfg.vocab_size, h],
    ));
    resident.push(tensor(
        "head.weight".into(),
        Emit::Verbatim(Dtype::Bf16),
        vec![cfg.vocab_size, h],
    ));
    resident.push(tensor("norm.weight".into(), Emit::WidenToF32, vec![h]));
    for layer in 0..cfg.num_hidden_layers {
        layer_into(&mut resident, layer, cfg)?;
    }
    let engram = cfg
        .engram_layer_ids
        .iter()
        .copied()
        .zip(cfg.engram_num_embeddings.iter().copied())
        .map(|(layer, rows)| EngramTable { layer, rows })
        .collect();
    Ok((resident, engram))
}

/// One layer's always-present tensors: norms, attention, shared expert, router and the
/// hyper-connection tables — 30 names, the count §2.1 of the port doc derives.
fn layer_into(out: &mut Vec<ResidentTensor>, layer: usize, cfg: &V41TextConfig) -> Result<()> {
    let base = format!("layers.{layer}");
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let qdim = cfg.num_attention_heads * hd;
    let mi = cfg.moe_intermediate_size;
    for (name, dim) in [
        ("attn_norm", h),
        ("ffn_norm", h),
        ("attn.q_norm", cfg.q_lora_rank),
        ("attn.kv_norm", hd),
    ] {
        out.push(tensor(
            format!("{base}.{name}.weight"),
            Emit::WidenToF32,
            vec![dim],
        ));
    }
    out.push(tensor(
        format!("{base}.attn.attn_sink"),
        Emit::Verbatim(Dtype::F32),
        vec![cfg.num_attention_heads],
    ));
    for (proj, shape) in [
        ("wq_a", vec![cfg.q_lora_rank, h]),
        ("wq_b", vec![qdim, cfg.q_lora_rank]),
        ("wkv", vec![hd, h]),
        (
            "wo_a",
            vec![cfg.o_groups * cfg.o_lora_rank, qdim / cfg.o_groups],
        ),
        ("wo_b", vec![h, cfg.o_groups * cfg.o_lora_rank]),
    ] {
        out.push(tensor(format!("{base}.attn.{proj}"), Emit::Fp8E8m0, shape));
    }
    for (proj, shape) in V4_PROJ
        .iter()
        .copied()
        .zip([vec![mi, h], vec![mi, h], vec![h, mi]])
    {
        out.push(tensor(
            format!("{base}.ffn.shared_experts.{proj}"),
            Emit::Fp8E8m0,
            shape,
        ));
    }
    out.push(tensor(
        format!("{base}.ffn.gate.weight"),
        Emit::WidenToF32,
        vec![cfg.n_routed_experts, h],
    ));
    for name in ["ffn.gate.bias", "ffn.gate.bias_vl"] {
        out.push(tensor(
            format!("{base}.{name}"),
            Emit::Verbatim(Dtype::F32),
            vec![cfg.n_routed_experts],
        ));
    }
    hc_into(out, &base, cfg);
    producers_into(out, layer, cfg)
}

fn hc_into(out: &mut Vec<ResidentTensor>, base: &str, cfg: &V41TextConfig) {
    let h = cfg.hidden_size;
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(tensor(
            format!("{base}.{hc}_base"),
            Emit::Verbatim(Dtype::F32),
            vec![HC_MIX * cfg.hc_mult],
        ));
        out.push(tensor(
            format!("{base}.{hc}_fn"),
            Emit::Verbatim(Dtype::F32),
            vec![HC_MIX * cfg.hc_mult, h * cfg.hc_mult],
        ));
        out.push(tensor(
            format!("{base}.{hc}_scale"),
            Emit::Verbatim(Dtype::F32),
            vec![cfg.hc_mult - 1],
        ));
    }
}

fn producers_into(out: &mut Vec<ResidentTensor>, layer: usize, cfg: &V41TextConfig) -> Result<()> {
    let base = format!("layers.{layer}");
    let kv_source = cfg.kv_source_layer_ids.contains(&layer);
    if kv_source {
        kv_producer_into(out, &base, layer, cfg)?;
    }
    if cfg.index_source_layer_ids.contains(&layer) {
        indexer_producer_into(out, &base, kv_source, cfg);
    }
    if cfg.engram_layer_ids.contains(&layer) {
        let h = cfg.hidden_size;
        for name in ["q_weight", "k_weight"] {
            out.push(tensor(
                format!("{base}.engram.{name}"),
                Emit::WidenToF32,
                vec![ENGRAM_GATE_RANK, h],
            ));
        }
        out.push(tensor(
            format!("{base}.engram.wkv"),
            Emit::Fp8E8m0,
            vec![h * (cfg.hc_mult + 1), HASH_COLS * HEAD_DIM],
        ));
    }
    Ok(())
}

fn kv_producer_into(
    out: &mut Vec<ResidentTensor>,
    base: &str,
    layer: usize,
    cfg: &V41TextConfig,
) -> Result<()> {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim);
    let ratio = *cfg
        .compress_ratios
        .get(layer)
        .with_context(|| format!("compress_ratios has no entry {layer}"))?;
    out.push(tensor(
        format!("{base}.attn.compressor.norm.weight"),
        Emit::WidenToF32,
        vec![hd],
    ));
    out.push(tensor(
        format!("{base}.attn.compressor.wkv.weight"),
        Emit::WidenToF32,
        vec![hd, h],
    ));
    if ratio > 1 {
        out.push(tensor(
            format!("{base}.attn.compressor.wgate.weight"),
            Emit::WidenToF32,
            vec![hd, h],
        ));
    }
    Ok(())
}

fn indexer_producer_into(
    out: &mut Vec<ResidentTensor>,
    base: &str,
    kv_source: bool,
    cfg: &V41TextConfig,
) {
    let (h, hd) = (cfg.hidden_size, cfg.head_dim);
    out.push(tensor(
        format!("{base}.attn.indexer.wq_b"),
        Emit::Fp8E8m0,
        vec![cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank],
    ));
    out.push(tensor(
        format!("{base}.attn.indexer.weights_proj.weight"),
        Emit::WidenToF32,
        vec![cfg.index_n_heads, h],
    ));
    if kv_source {
        out.push(tensor(
            format!("{base}.attn.indexer.wk.weight"),
            Emit::WidenToF32,
            vec![cfg.index_head_dim, hd],
        ));
        out.push(tensor(
            format!("{base}.attn.indexer.k_norm.weight"),
            Emit::WidenToF32,
            vec![cfg.index_head_dim],
        ));
    }
}

fn expected_names(resident: &[ResidentTensor], engram_small: bool) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for t in resident
        .iter()
        .filter(|t| is_engram_name(&t.name) == engram_small)
    {
        if matches!(t.emit, Emit::Fp8E8m0) {
            names.insert(format!("{}.weight", t.name));
            names.insert(format!("{}.scale", t.name));
        } else {
            names.insert(t.name.clone());
        }
    }
    names
}

fn confront_family(what: &str, seen: &BTreeSet<String>, want: &BTreeSet<String>) -> Result<()> {
    if seen == want {
        return Ok(());
    }
    if let Some(name) = want.difference(seen).next() {
        bail!("{what}: {name} is implied by the config but absent from the index");
    }
    if let Some(name) = seen.difference(want).next() {
        bail!("{what}: {name} is in the index but the config implies no such tensor");
    }
    bail!("{what}: the index and the config disagree")
}

/// Everything observed in one pass, bundled so the confrontations take one argument.
struct Observed {
    total_names: usize,
    counts: Counts,
    routed_per_layer: Vec<usize>,
    mtp_per_layer: [usize; MTP_LAYERS.len()],
    vision_per_family: [usize; 3],
}

fn confront_totals(obs: &Observed) -> Result<()> {
    let c = &obs.counts;
    ensure!(
        obs.total_names == TOTAL,
        "index holds {} tensors, expected {TOTAL}",
        obs.total_names
    );
    ensure!(c.trunk == TRUNK, "trunk is {}, expected {TRUNK}", c.trunk);
    ensure!(
        c.routed == ROUTED,
        "routed experts are {}, expected {ROUTED}",
        c.routed
    );
    ensure!(
        c.engram == ENGRAM,
        "Engram is {}, expected {ENGRAM}",
        c.engram
    );
    ensure!(
        c.vision == VISION,
        "vision is {}, expected {VISION}",
        c.vision
    );
    ensure!(c.mtp == MTP, "MTP/DSpark is {}, expected {MTP}", c.mtp);
    ensure!(
        c.total() == TOTAL,
        "the five categories sum to {}, expected {TOTAL}",
        c.total()
    );
    let consumed = c.trunk + c.routed + c.engram;
    ensure!(
        consumed + c.vision + c.mtp == TOTAL,
        "consumed {consumed} + excluded {} != {TOTAL}",
        c.vision + c.mtp
    );
    Ok(())
}

fn confront_layers(obs: &Observed, cfg: &V41TextConfig) -> Result<()> {
    let want = cfg.n_routed_experts * V4_PROJ.len() * 2;
    for (layer, &got) in obs.routed_per_layer.iter().enumerate() {
        ensure!(
            got == want,
            "layers.{layer}: {got} routed-expert tensors, expected {want}"
        );
    }
    for (slot, &got) in obs.mtp_per_layer.iter().enumerate() {
        ensure!(
            got == MTP_LAYERS[slot],
            "mtp.{slot}: {got} tensors, expected {}",
            MTP_LAYERS[slot]
        );
    }
    for (family, &got) in obs.vision_per_family.iter().enumerate() {
        ensure!(
            got == VISION_FAMILIES[family],
            "vision family {family}: {got} tensors, expected {}",
            VISION_FAMILIES[family]
        );
    }
    Ok(())
}

/// Read the index and confront it with the config: every name classified, every family
/// counted, and the resident set compared name-for-name with what the config implies.
pub fn build(src_dir: &str, cfg: &V41TextConfig) -> Result<Census> {
    let (names, total_size) = read_index(src_dir)?;
    ensure!(
        total_size == TOTAL_BYTES,
        "index metadata.total_size is {total_size}, expected {TOTAL_BYTES}"
    );
    let mut obs = Observed {
        total_names: names.len(),
        counts: Counts::default(),
        routed_per_layer: vec![0; cfg.num_hidden_layers],
        mtp_per_layer: [0; MTP_LAYERS.len()],
        vision_per_family: [0; 3],
    };
    let mut trunk = BTreeSet::new();
    let mut engram_seen = BTreeSet::new();
    for name in &names {
        match classify(name, cfg)? {
            Class::Trunk => {
                obs.counts.trunk += 1;
                trunk.insert(name.clone());
            }
            Class::Routed(layer) => {
                obs.counts.routed += 1;
                obs.routed_per_layer[layer] += 1;
            }
            Class::Engram => {
                obs.counts.engram += 1;
                engram_seen.insert(name.clone());
            }
            Class::Vision(family) => {
                obs.counts.vision += 1;
                obs.vision_per_family[family] += 1;
            }
            Class::Mtp(slot) => {
                obs.counts.mtp += 1;
                obs.mtp_per_layer[slot] += 1;
            }
        }
    }
    confront_totals(&obs)?;
    confront_layers(&obs, cfg)?;

    let (resident, engram) = expected(cfg)?;
    confront_family("trunk", &trunk, &expected_names(&resident, false))?;
    let mut want_engram = expected_names(&resident, true);
    for table in &engram {
        want_engram.insert(format!("layers.{}.engram.embed.weight", table.layer));
        want_engram.insert(format!("layers.{}.engram.embed.scale", table.layer));
    }
    confront_family("Engram", &engram_seen, &want_engram)?;

    Ok(Census {
        resident,
        engram,
        counts: obs.counts,
    })
}
