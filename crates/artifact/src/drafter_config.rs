//! **The block drafter's config and tensor census — the one statement of what a drafter
//! sub-artifact contains.**
//!
//! The DFlash drafter (`meta-models/Muse-Glimmer-30B-assistant`; `old:docs/reference/glimmer-architecture.md`
//! §11) is a **sub-artifact, not an architecture**: it decodes nothing on its own — it owns
//! neither embedding nor lm_head — so it deliberately does NOT implement
//! [`crate::schema::ArchConfig`] and mints no `Arch` variant. An `Arch` is a row in core's (arch × flag)
//! legality table, and a drafter alone must never be servable; what M17d must make `--mtp`
//! legal by is a GLIMMER artifact that HAS a drafter, which is a fact about the artifact, not a
//! fifth architecture — and core's `decide(arch, flag)` takes no such input today, so that is a
//! signature change M17d owes, not a description of the current table. The `model_type` refusal below plays the role `parse_config`'s arch
//! check plays — wrong-document reported as itself, before serde names a missing width.
//!
//! [`DrafterConfig::census`] has three readers: the converter (what must be in the checkpoint),
//! the converter's end-to-end gate `crates/cli/tests/drafter_convert.rs` (what the real file
//! carries) and the engine's drafter pin (what to map). **CORRECTED 2026-12-05**: this paragraph
//! called the last two RESERVED and said neither existed; both exist now, and the sentence is
//! kept as the record of what the schema was written against. `GLIMMER_LAYER_TENSORS` next door
//! is the same pattern for the target.
//!
//! # Two generations, one backbone
//!
//! DFlash2 (`incoai/Muse-Glimmer-30B-DFlash2`, [`dflash2`]) keeps v1's layer and changes the
//! encoder's spelling, adds two grouped dynamic convolutions per layer and a bilinear candidate
//! selector. The nine fields the two documents spell identically — the widths, the norm eps, the
//! sliding window and the layer-type list — are stated once in [`DrafterBackbone`],
//! `#[serde(flatten)]`ed into both configs, and so are the per-layer census walk, the
//! `manifest.json`-then-`config.json` load and every refusal the two share. A second spelling
//! would be both the clone jscpd refuses and the drift no gate can see.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

mod dflash2;

pub use dflash2::{
    DFLASH2_LAYER_RAW_TENSORS, DFLASH2_LAYER_WEIGHT_TENSORS, DFlash2Config, DFlash2Params,
    RopeParameters,
};

/// The eleven tensors every drafter layer ships, as `layers.{l}.{}.weight`.
///
/// Four attention projections, the two WEIGHTED per-head QK-norms (`[head_dim]` — tensors
/// the target's weightless QK-norm does not even ship), three MLP projections, two plain
/// pre-norm layernorms. No sandwich norms, no attention gate, no biases — the drafter's
/// layer is not the target's, and defaulting any of this from `GLIMMER_LAYER_TENSORS` is
/// the S6 item-1 mistake the spec warns about.
pub const DRAFTER_LAYER_TENSORS: [&str; 11] = [
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// The fields both drafter generations spell identically, and their shipped defaults.
///
/// Field names are the reference's (`configuration_muse_glimmer_assistant.py`); defaults mirror
/// the reference's defaults, so a config that omits a defaulted field parses as the reference
/// would build it. One block rather than nine one-value serde callables: the block can be read
/// against `glimmer-architecture.md` §11 in a glance, which nine scattered `fn`s cannot.
///
/// The JSON keys are unchanged by the flatten — a document says `"hidden_size": 6656` exactly as
/// it did when these were fields of [`DrafterConfig`] itself.
#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct DrafterBackbone {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub sliding_window: usize,
    /// `None` means all-sliding, exactly as the reference's `__post_init__` fills it.
    pub layer_types: Option<Vec<String>>,
}

impl Default for DrafterBackbone {
    fn default() -> Self {
        Self {
            hidden_size: 6656,
            intermediate_size: 19968,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 2048,
            layer_types: None,
        }
    }
}

/// What a generation contributes to [`DrafterBackbone::validate`] beyond the shared fields.
///
/// `rope_theta` and `block_size` are here rather than in the backbone because the two documents
/// spell them differently — v1 flat, DFlash2 nested in `rope_parameters`/`dflash_config` — and
/// the extras are that generation's own zero-refusals and positivity checks.
pub(crate) struct Extras<'a> {
    pub rope_theta: f64,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub widths: &'a [(&'static str, usize)],
    pub positive: &'a [(&'static str, f64)],
}

impl DrafterBackbone {
    /// The per-layer widths, as one value the census resolves shapes from.
    pub(crate) fn dims(&self) -> LayerDims {
        LayerDims {
            hidden: self.hidden_size,
            head_dim: self.head_dim,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            intermediate: self.intermediate_size,
        }
    }

    /// Every refusal the two generations share, in the order they can fire.
    pub(crate) fn validate(&self, x: Extras<'_>) -> Result<()> {
        // The zero guard stays and must stay FIRST: `is_multiple_of(0)` is `self == 0`, so a
        // config with no KV heads would otherwise pass this on `num_attention_heads == 0` and
        // fail one loop later with the wrong message.
        ensure!(
            self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads),
            "heads {} do not divide into KV heads {}",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        for (what, v) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("head_dim", self.head_dim),
            ("sliding_window", self.sliding_window),
            // Added 2026-08-16: `num_attention_heads: 0` used to pass EVERY refusal here —
            // `0.is_multiple_of(8)` is true, so the divisibility guard above waves it through —
            // and produced a census with `q_proj [0, 6656]`.
            ("num_attention_heads", self.num_attention_heads),
        ]
        .into_iter()
        .chain(x.widths.iter().copied())
        {
            ensure!(v > 0, "{what} is zero");
        }
        // The eps is an f64 the kernels narrow to f32: `schema.rs`'s rule, and its failure —
        // "a 1e-46 eps passes an f64 positivity test and reaches every RMSNorm as 0.0f32".
        crate::schema::ensure_f32_positive(&[
            ("rms_norm_eps", self.rms_norm_eps),
            ("rope_theta", x.rope_theta),
        ])?;
        if !x.positive.is_empty() {
            crate::schema::ensure_f32_positive(x.positive)?;
        }
        // One anchor token plus at least one candidate: the cycle slices index 0 off, so a
        // block of 1 drafts nothing and a block of 0 cannot carry its anchor.
        ensure!(
            x.block_size >= 2,
            "block_size {} leaves no candidate after the anchor row is sliced off",
            x.block_size
        );
        ensure!(
            !x.target_layer_ids.is_empty() && x.target_layer_ids.windows(2).all(|w| w[0] < w[1]),
            "target_layer_ids {:?} must be non-empty and strictly increasing — the encoder \
             concatenates one column block per entry, in order",
            x.target_layer_ids
        );
        // The engine's bidirectional block-attend implements the sliding form only, which
        // is every layer of the shipped drafter. A full-attention layer type is a different
        // mask, refused here rather than silently attended with the wrong one.
        if let Some(kinds) = &self.layer_types {
            ensure!(
                kinds.len() == self.num_hidden_layers,
                "layer_types has {} entries for {} layers",
                kinds.len(),
                self.num_hidden_layers
            );
            ensure!(
                kinds.iter().all(|k| k == "sliding_attention"),
                "layer_types {kinds:?}: every shipped drafter layer is sliding_attention, and \
                 the engine's block-attend implements no other mask"
            );
        }
        Ok(())
    }
}

/// The per-layer widths the census derives from — a value, so a shape resolver takes one
/// argument and two `usize`s cannot be transposed at a call site.
#[derive(Clone, Copy)]
pub(crate) struct LayerDims {
    pub hidden: usize,
    pub head_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub intermediate: usize,
}

/// One of [`DRAFTER_LAYER_TENSORS`]' shapes, which both generations spell the same way.
///
/// The two pre-norm arms are written out even though they return the same `[hidden]` as the
/// default: `_` is then reachable ONLY by a twelfth name added to `DRAFTER_LAYER_TENSORS`, which
/// moves `census().len()` — an absolute in the gate next door. The sibling
/// `GlimmerTextConfig::layer_tensor_shape` bails instead; making this one fallible ripples `?`
/// through two callers to buy the same red.
pub(crate) fn layer_weight_shape(t: &str, d: LayerDims) -> Vec<usize> {
    let (h, hd) = (d.hidden, d.head_dim);
    let (nq, nkv, inter) = (d.heads, d.kv_heads, d.intermediate);
    match t {
        "self_attn.q_proj" => vec![nq * hd, h],
        "self_attn.k_proj" | "self_attn.v_proj" => vec![nkv * hd, h],
        "self_attn.o_proj" => vec![h, nq * hd],
        "self_attn.q_norm" | "self_attn.k_norm" => vec![hd],
        "mlp.gate_proj" | "mlp.up_proj" => vec![inter, h],
        "mlp.down_proj" => vec![h, inter],
        "input_layernorm" | "post_attention_layernorm" => vec![h],
        _ => vec![h],
    }
}

/// The census accumulator both generations fill — one statement of how a layer's names are
/// spelled, so v1's 58 and DFlash2's 81 cannot drift in that spelling.
pub(crate) struct CensusBuilder {
    out: Vec<(String, Vec<usize>)>,
    dims: LayerDims,
}

impl CensusBuilder {
    pub(crate) fn new(dims: LayerDims) -> Self {
        Self {
            out: Vec::new(),
            dims,
        }
    }

    /// One block per layer: every `weighted` name gets `.weight` appended and its shape from
    /// [`layer_weight_shape`]; every `raw` name is written as it stands, with the shape the
    /// caller derived (DFlash2's two convs carry no suffix — the checkpoint's own spelling —
    /// and v1 passes none).
    pub(crate) fn layers(&mut self, count: usize, weighted: &[&str], raw: &[(&str, Vec<usize>)]) {
        for l in 0..count {
            for t in weighted {
                let shape = layer_weight_shape(t, self.dims);
                self.out.push((format!("layers.{l}.{t}.weight"), shape));
            }
            for (t, shape) in raw {
                self.out.push((format!("layers.{l}.{t}"), shape.clone()));
            }
        }
    }

    pub(crate) fn push(&mut self, name: &str, shape: Vec<usize>) {
        self.out.push((name.to_owned(), shape));
    }

    pub(crate) fn finish(self) -> Vec<(String, Vec<usize>)> {
        self.out
    }
}

/// `<dir>/manifest.json` if present, else `<dir>/config.json` — the fallback pair every
/// sub-artifact loader in this tree uses.
fn read_document(dir: &str) -> Result<(String, String)> {
    let manifest = format!("{dir}/manifest.json");
    let path = if std::path::Path::new(&manifest).is_file() {
        manifest
    } else {
        format!("{dir}/config.json")
    };
    let text = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
    Ok((path, text))
}

/// The reference's `__post_init__` default when `target_layer_ids` is absent.
pub(crate) fn target_layer_ids_or_default(ids: Option<&[usize]>) -> Vec<usize> {
    ids.map(<[usize]>::to_vec)
        .unwrap_or_else(|| vec![1, 13, 25, 37, 49])
}

/// `config.json` of the assistant checkpoint (or the drafter sub-artifact's `manifest.json`,
/// which is that config plus a `format` section).
#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct DrafterConfig {
    pub model_type: String,
    /// The nine shared fields, inlined into this document by `#[serde(flatten)]`.
    #[serde(flatten)]
    pub backbone: DrafterBackbone,
    pub block_size: usize,
    pub mask_token_id: usize,
    /// `None` means the reference default `[1, 13, 25, 37, 49]`.
    pub target_layer_ids: Option<Vec<usize>>,
    /// §11's `rope_theta 500000` — bound because the TARGET's is a different number, and a
    /// drafter whose RoPE base is inherited from it is §11's own "off by `ctx_len` here is a
    /// silent quality loss, not a crash" in another guise. Added 2026-08-16 after review found
    /// it the one parameter of §11's block this schema did not read.
    pub rope_theta: f64,
}

impl Default for DrafterConfig {
    fn default() -> Self {
        Self {
            // Empty, and `validate` refuses it: the wrong document must be reported as itself.
            // There IS no default architecture — every other field below is a width the
            // reference ships, and this one is the claim that the file is the drafter at all.
            model_type: String::new(),
            backbone: DrafterBackbone::default(),
            block_size: 16,
            mask_token_id: 201_818,
            target_layer_ids: None,
            rope_theta: 500_000.0,
        }
    }
}

/// Field reads (`cfg.hidden_size`) reach through to the shared backbone, so the flat public
/// surface every existing caller uses — `crates/cli/tests/drafter_convert.rs` reads a dozen of
/// these — is unchanged while the fields are stated once.
impl std::ops::Deref for DrafterConfig {
    type Target = DrafterBackbone;

    fn deref(&self) -> &DrafterBackbone {
        &self.backbone
    }
}

impl DrafterConfig {
    /// Parse and validate one document, refusing anything that does not declare itself the
    /// assistant. The check comes FIRST so a target config handed to the drafter path is
    /// reported as the wrong document rather than as whichever field it lacks.
    fn parse(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text)
            .context("the assistant config does not parse as a drafter schema")?;
        cfg.validate().map(|()| cfg)
    }

    /// [`Self::parse`] over `<dir>/manifest.json`, falling back to `<dir>/config.json` —
    /// the same two spellings `schema::load_config` accepts, so the sub-artifact reads
    /// exactly as its source checkpoint did.
    pub fn load(dir: &str) -> Result<Self> {
        let (path, text) = read_document(dir)?;
        Self::parse(&text).with_context(|| format!("parse {path}"))
    }

    /// The reference's `__post_init__` default for absent `target_layer_ids`.
    pub fn target_layer_ids(&self) -> Vec<usize> {
        target_layer_ids_or_default(self.target_layer_ids.as_deref())
    }

    fn validate(&self) -> Result<()> {
        // FIRST, so a target config handed to the drafter path is reported as the wrong
        // DOCUMENT rather than as whichever width happens to look implausible. Every width
        // below has a default, so nothing else in this function can name the real problem.
        ensure!(
            self.model_type == "muse_glimmer_assistant",
            "this config declares model_type {:?}, not \"muse_glimmer_assistant\" — it is not \
             a DFlash drafter checkpoint",
            self.model_type
        );
        self.backbone.validate(Extras {
            rope_theta: self.rope_theta,
            block_size: self.block_size,
            target_layer_ids: self.target_layer_ids(),
            widths: &[],
            positive: &[],
        })
    }

    /// **The tensor census: every name the checkpoint must carry, with its shape.** Derived
    /// from the config and nothing else, so the converter's completeness walk, its gate's
    /// fixture and the engine's pin are one statement.
    ///
    /// 11 per layer plus 3 globals — 58 for the real five-layer drafter. The spec's prose
    /// says "59 tensors" for the shipped checkpoint while its own per-layer enumeration
    /// derives 58; the converter compares this census against the real file by exact SET
    /// equality, so whichever tensor accounts for the difference (an `fc` bias is the
    /// candidate) is NAMED by the gate on first contact instead of silently copied or
    /// silently dropped.
    ///
    /// > **RESOLVED 2026-08-17 against the real file: it is 58, and there is no `fc` bias.** The
    /// > enumeration was right and the prose was wrong. The prediction is kept because the
    /// > *reason* it was made is the reusable part — a set-equality census names the
    /// > disagreement instead of choosing a side — and because it is the record of what this
    /// > schema knew before it had a checkpoint to read.
    pub fn census(&self) -> Vec<(String, Vec<usize>)> {
        let b = &self.backbone;
        let mut out = CensusBuilder::new(b.dims());
        out.layers(b.num_hidden_layers, &DRAFTER_LAYER_TENSORS, &[]);
        // The three model-level tensors. Not a constant: unlike `DRAFTER_LAYER_TENSORS`, which
        // the builder ITERATES, a three-name list would only be read for its length — and the
        // absent names matter more than the present ones. There is no `embed_tokens` and no
        // `lm_head`: the drafter borrows the target's, and the converter's set equality treats
        // their PRESENCE in a checkpoint as an error, not a bonus.
        let h = b.hidden_size;
        out.push(
            "encoder.fc.weight",
            vec![h, self.target_layer_ids().len() * h],
        );
        out.push("encoder.output_norm_enc.weight", vec![h]);
        out.push("norm.weight", vec![h]);
        out.finish()
    }
}

/// The one value the converter and the engine read without knowing which generation produced
/// it: a drafter sub-artifact is either DFlash v1 or DFlash2, and every shared accessor below
/// answers for both.
#[derive(Debug)]
pub enum DrafterModel {
    DFlash(DrafterConfig),
    DFlash2(DFlash2Config),
}

impl DrafterModel {
    /// Load `<dir>/manifest.json` (or `config.json`) and dispatch on `architectures`. The
    /// dispatch reads the architecture marker, never `model_type` — DFlash2 declares
    /// `model_type: "qwen3"`, which is a FACT ABOUT ITS BACKBONE and not an identity.
    pub fn load(dir: &str) -> Result<Self> {
        let (path, text) = read_document(dir)?;
        #[derive(Deserialize, Default)]
        struct Probe {
            #[serde(default)]
            architectures: Vec<String>,
        }
        let probe: Probe = serde_json::from_str(&text)
            .with_context(|| format!("{path}: not a JSON config document"))?;
        let parsed = if probe.architectures.iter().any(|a| a == "DFlash2DraftModel") {
            Self::DFlash2(DFlash2Config::parse(&text).with_context(|| format!("parse {path}"))?)
        } else {
            Self::DFlash(DrafterConfig::parse(&text).with_context(|| format!("parse {path}"))?)
        };
        Ok(parsed)
    }

    pub fn kind(&self) -> DrafterKind {
        match self {
            Self::DFlash(_) => DrafterKind::DFlash,
            Self::DFlash2(_) => DrafterKind::DFlash2,
        }
    }

    pub fn census(&self) -> Vec<(String, Vec<usize>)> {
        match self {
            Self::DFlash(c) => c.census(),
            Self::DFlash2(c) => c.census(),
        }
    }

    pub fn hidden(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.hidden_size,
            Self::DFlash2(c) => c.backbone.hidden_size,
        }
    }

    pub fn intermediate(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.intermediate_size,
            Self::DFlash2(c) => c.backbone.intermediate_size,
        }
    }

    pub fn layers(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.num_hidden_layers,
            Self::DFlash2(c) => c.backbone.num_hidden_layers,
        }
    }

    pub fn heads(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.num_attention_heads,
            Self::DFlash2(c) => c.backbone.num_attention_heads,
        }
    }

    pub fn kv_heads(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.num_key_value_heads,
            Self::DFlash2(c) => c.backbone.num_key_value_heads,
        }
    }

    pub fn head_dim(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.head_dim,
            Self::DFlash2(c) => c.backbone.head_dim,
        }
    }

    pub fn eps(&self) -> f64 {
        match self {
            Self::DFlash(c) => c.backbone.rms_norm_eps,
            Self::DFlash2(c) => c.backbone.rms_norm_eps,
        }
    }

    pub fn sliding_window(&self) -> usize {
        match self {
            Self::DFlash(c) => c.backbone.sliding_window,
            Self::DFlash2(c) => c.backbone.sliding_window,
        }
    }

    pub fn rope_theta(&self) -> f64 {
        match self {
            Self::DFlash(c) => c.rope_theta,
            Self::DFlash2(c) => c.rope_theta(),
        }
    }

    pub fn block_size(&self) -> usize {
        match self {
            Self::DFlash(c) => c.block_size,
            Self::DFlash2(c) => c.dflash_config.block_size,
        }
    }

    pub fn mask_token_id(&self) -> usize {
        match self {
            Self::DFlash(c) => c.mask_token_id,
            Self::DFlash2(c) => c.dflash_config.mask_token_id,
        }
    }

    pub fn target_layer_ids(&self) -> Vec<usize> {
        match self {
            Self::DFlash(c) => c.target_layer_ids(),
            Self::DFlash2(c) => c.target_layer_ids(),
        }
    }

    /// DFlash2's selector parameters, `None` for v1 — the one structural difference the engine
    /// branches on.
    pub fn selector(&self) -> Option<&DFlash2Params> {
        match self {
            Self::DFlash(_) => None,
            Self::DFlash2(c) => Some(&c.dflash_config),
        }
    }
}

/// Which DFlash generation a drafter sub-artifact holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    /// `meta-models/Muse-Glimmer-30B-assistant` — 58 tensors, no convs, no selector.
    DFlash,
    /// `incoai/Muse-Glimmer-30B-DFlash2` — 81 tensors, two dynamic convs per layer, a selector.
    DFlash2,
}

/// A refusal that must fire, carrying the message fragment it must name — one statement of the
/// "a missing refusal is a failing test, not a passing one" rule, shared by both refusal tables.
#[cfg(test)]
pub(crate) fn assert_refused<F, T>(with: F, extra: &str, want: &str)
where
    F: FnOnce(&str) -> Result<T>,
{
    let e = with(extra)
        .err()
        .unwrap_or_else(|| panic!("{extra} must be refused"));
    let msg = format!("{e:#}");
    assert!(
        msg.contains(want),
        "{extra}: refused with {msg:?}, not {want:?}"
    );
}

/// One census entry's shape, or a panic naming the entry — both generations' shape tables.
#[cfg(test)]
pub(crate) fn shape_of(census: &[(String, Vec<usize>)], name: &str) -> Vec<usize> {
    census
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no census entry {name}"))
        .1
        .clone()
}

/// The census's parameter count, which both generations reconcile against their published file
/// size — a wrong SHAPE cannot hide from this, a wrong name can.
#[cfg(test)]
pub(crate) fn census_params(census: &[(String, Vec<usize>)]) -> usize {
    census
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>())
        .sum()
}

#[cfg(test)]
mod tests;
