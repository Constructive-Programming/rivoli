//! Model dimensions, parsed from the snapshot's `config.json`.
//!
//! **One type per architecture, and the type is the proof.** [`ModelConfig`] describes the MLA
//! (multi-head latent attention) + dense-prefix lineage — GLM-5.2, DeepSeek-V3. DeepSeek-V4.1 has
//! its own type, `V41Config`. [`K3Config`] describes Kimi-K3: KDA/MLA interleaved, routed experts
//! in a latent narrower than `hidden_size`, and — alone among the three — a config nested behind a
//! multimodal wrapper. Each refuses the others by name at [`crate::arch::Arch`], *before* serde
//! looks at a single dimension, so holding a value of any one of them is evidence about which
//! architecture the snapshot is.
//!
//! **No type may give an absent field a default.** V4.1's config lacks
//! `kv_lora_rank`, `qk_nope_head_dim`, `v_head_dim`, `intermediate_size` and
//! `first_k_dense_replace` *because it is not MLA and has no dense layers* — not because
//! they are optional. `#[serde(default)]` on those five would produce a `ModelConfig` that
//! parses, reports zeros, and launches the MLA decode path against an MQA model: fluent
//! output, wrong text, no crash. The same rule binds the other way and binds later
//! stages: a V4.1 field that a later stage needs is added as REQUIRED, or the guard rots.
//! `#[serde(default)]` survives here only on fields that are genuinely absent from *older
//! snapshots of the same architecture* — each one says so at its declaration.

use crate::arch::Arch;
use crate::format::RoutedFmt;
use anyhow::{Context, Result, ensure};

/// Resolve a config document's architecture, from `model_type` and `architectures` BOTH.
///
/// Two independent statements of the same fact live in every config this engine has seen
/// (verified 2026-08-04 over all six manifests and source configs under `/var/db/rivoli`
/// and `/swarm/storage/ai/rivoli`: each carries `model_type` *and* `architectures`). When
/// both are present they must agree — a disagreement means the file was hand-edited, and
/// silently preferring one field would let that edit choose a decode path.
///
/// Absent-from-both and unrecognised are BOTH refusals. There is deliberately no fallback
/// to the architecture this engine happens to run today: an artifact whose architecture we
/// cannot name is one whose decode path we cannot choose, and choosing anyway is the exact
/// failure this port is built to avoid — it does not crash, it produces fluent wrong text.
///
/// **Both fields are read at the DOCUMENT ROOT, and both must be THERE — since 2026-08-31
/// that is a check rather than a habit.** `Qwen4ExpForConditionalGeneration`'s
/// `vision_config.model_type` is the root string verbatim (`qwen4_exp`), so a recursive
/// search would match the vision block and resolve a trimmed or vision-only config as the
/// whole model — the trap [`crate::arch::from_manifest_str`] documents in full. Root-only
/// reading closes the recursive case; requiring both fields closes the case root-only cannot,
/// which is a nested block PROMOTED to a document (`{"model_type": "qwen4_exp"}` plus vision
/// dimensions), because a sub-config carries `model_type` alone and never `architectures`.
///
/// > **STRENGTHENED 2026-08-31 (S1 review).** This accepted a document declaring only ONE of
/// > the two, and the paragraph above was a comment claiming a property nothing enforced. The
/// > doc's own evidence is what makes the check safe: every checkpoint and every artifact this
/// > engine has converted carries both (verified 2026-08-04 over all six manifests and source
/// > configs; a converted artifact's `manifest.json` is the source `config.json` plus a
/// > `format` section, so it inherits both fields). A file with one is hand-edited or
/// > promoted, and choosing a decode path for it is the failure mode this function exists to
/// > refuse.
///
/// Also returns the config string it resolved — so a refusal can quote the file rather
/// than only the enum variant.
fn arch_of_named(cfg: &serde_json::Value) -> Result<(Arch, String)> {
    const MODEL_TYPE: &str = "model_type";
    const ARCHITECTURES: &str = "architectures";
    let declared = cfg
        .get(MODEL_TYPE)
        .and_then(|v| v.as_str())
        .map(|s| (MODEL_TYPE, s))
        .into_iter()
        .chain(
            cfg.get(ARCHITECTURES)
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str())
                .map(|s| (ARCHITECTURES, s)),
        );
    let mut found: Option<(Arch, &str)> = None;
    let mut fields: Vec<&str> = Vec::new();
    for (field, s) in declared {
        let a = crate::arch::from_manifest_str(s)
            .with_context(|| format!("unsupported architecture {s:?}"))?;
        if let Some((prev, prev_s)) = found {
            ensure!(
                prev == a,
                "config disagrees with itself: {prev_s:?} and {s:?} name different architectures"
            );
        }
        fields.push(field);
        // Keep the FIRST — `model_type` when present, which is the canonical field and the
        // one a reader will grep for. The agreement check above already compared it to
        // every later spelling, so nothing is lost by not overwriting.
        found.get_or_insert((a, s));
    }
    let (arch, spelling) = found.context(
        "config declares neither `model_type` nor `architectures` — refusing rather than \
         assuming one. Every checkpoint and every artifact this engine has converted carries both",
    )?;
    ensure!(
        fields.contains(&MODEL_TYPE) && fields.contains(&ARCHITECTURES),
        "config names {spelling:?} in `{}` alone — the other of `model_type` / `architectures` \
         is absent or names nothing this engine recognises, so there is only ONE statement of \
         identity here and nothing for it to agree with. A sub-config carries `model_type` \
         without `architectures`, so this is the shape a nested block promoted to a document \
         has, and Qwen3.8-Flash-Next's `vision_config.model_type` is its root string verbatim",
        fields[0]
    );
    Ok((arch, spelling.to_string()))
}

/// `<dir>/manifest.json` if present (a converted artifact), else `<dir>/config.json` (a
/// raw checkpoint). Shared by both configs' loaders so they cannot disagree on which file
/// describes a directory.
fn config_path(dir: &str) -> String {
    match std::fs::metadata(format!("{dir}/manifest.json")) {
        Ok(_) => format!("{dir}/manifest.json"),
        Err(_) => format!("{dir}/config.json"),
    }
}

/// Which architecture `<dir>` holds, from its manifest alone — **the sniff, and the only
/// one.**
///
/// > **ARRIVED 2026-08-16 with `main`'s second arm.** This was a comment reserving the name
/// > ("returns with its caller at M4; a pub fn with no caller is the shape this file already
/// > deleted twice"). The caller is now real: with two engine arms, `main` has to know which
/// > config type to load BEFORE it loads one, and the previous shape — load `ModelConfig`,
/// > read `ArchConfig::ARCH` off the type — could only ever answer "GLM", because that load
/// > refuses everything else.
///
/// It reads the same `model_type`/`architectures` pair [`parse_config`] does, through the
/// same [`arch_of_named`], so the sniff and the parse cannot disagree about a file: a
/// directory this accepts as Glimmer is one `GlimmerConfig::load` will accept, and the
/// per-type refusal stays in place behind it as the check that the two agreed.
///
/// Deliberately NOT a `--model`/`--arch` flag: the artifact IS the model, and a flag naming
/// the architecture is a flag that can disagree with the weights it describes. Disagreeing is
/// not a crash — it launches the wrong decode path and produces fluent wrong text.
pub fn arch_of_artifact(dir: &str) -> Result<Arch> {
    let path = config_path(dir);
    let text = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
    let doc: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parse {path}"))?;
    Ok(arch_of_named(&doc)
        .with_context(|| format!("sniff {path}"))?
        .0)
}

/// A config schema that describes exactly one architecture.
///
/// The binding of schema to architecture is a trait CONSTANT rather than a check each
/// impl remembers to write, so a third config added later cannot acquire a parse that
/// skips the discriminant — [`parse_config`] is the only constructor and it always
/// consults `ARCH`.
pub trait ArchConfig: Sized + serde::de::DeserializeOwned {
    /// The architecture a document must declare to parse as this type.
    const ARCH: Arch;
    /// Cross-field checks, run on every successful parse.
    fn validate(&self) -> Result<()>;
}

/// Parse one config document as `T`, refusing it unless it declares `T::ARCH`.
///
/// The arch check happens BEFORE serde looks at a dimension, so "wrong architecture" is
/// reported as itself rather than as whichever field the other architecture happens to
/// omit first. `ModelConfig` used to fail V4 with `missing field kv_lora_rank`, which
/// reads like a corrupt checkpoint rather than like a different model.
pub fn parse_config<T: ArchConfig>(text: &str) -> Result<T> {
    let doc: serde_json::Value = serde_json::from_str(text)?;
    let (got, declared) = arch_of_named(&doc)?;
    // The offending STRING as well as the resolved variant: `"deepseek_v41"` is what the
    // reader will grep the config for, and `V41` is what the code calls it.
    ensure!(
        got == T::ARCH,
        "this snapshot declares {declared:?} ({got:?}), but this is the {:?} schema — the \
         two architectures do not share a decode path",
        T::ARCH
    );
    let cfg: T = serde_json::from_str(text)?;
    cfg.validate()?;
    Ok(cfg)
}

/// [`parse_config`] over `<dir>`'s manifest or config.
pub fn load_config<T: ArchConfig>(dir: &str) -> Result<T> {
    let path = config_path(dir);
    let text = std::fs::read_to_string(&path).with_context(|| format!("read {path}"))?;
    parse_config(&text).with_context(|| format!("parse {path}"))
}

// > **UPDATED 2026-08-16.** This read "(`ensure_f32_positive` returns with K3Config at M9 —
// > its only caller.)". It arrived at **M7** instead, with `GlimmerConfig`: the anticipated
// > shape was right and the milestone was wrong. `K3TextConfig::validate` became the second
// > caller later the same day (M9), which is what keeps this shared rather than inlined
// > into `glimmer_config.rs`.

/// Every f64 a kernel narrows to f32, checked in the **f32 domain** rather than only in the
/// f64 the JSON carries. Underflow (`x <= 2^-150` -> `0.0f32`) collapses the value; overflow
/// (`x > ~3.4e38` -> `inf`, which passes any bare `> 0.0` test) is the silent one. A `1e-46`
/// eps passes an f64 positivity test and reaches every RMSNorm as `0.0f32`.
///
/// Shared by `GlimmerTextConfig` and `K3TextConfig` because it is one rule about the
/// hardware, not a coincidence of two checkpoints — which is what separates it from the
/// dimension serde renames in each config, where the shared text IS a coincidence and stays
/// exempted rather than factored. Factored in the old tree 2026-08-11, when Glimmer's arrival
/// made jscpd report it; it arrives here already factored, for the same reason.
pub(crate) fn ensure_f32_positive(items: &[(&str, f64)]) -> Result<()> {
    for &(what, x) in items {
        let narrowed = x as f32;
        ensure!(
            narrowed > 0.0 && narrowed.is_finite(),
            "{what} {x} narrows to {narrowed} in f32, the domain the kernels work in"
        );
    }
    Ok(())
}

/// Every width is non-zero. A zero passes every divisibility check (0 is a multiple of
/// anything) and then sizes a projection, an expert row, an arena stride or a GEMV `dim` to
/// nothing, or counts a layer or loop stack to nothing — no crash, no text.
///
/// One message shape for every config, so a refusal row reads `"<key> is 0"` in every gate.
pub(crate) fn ensure_nonzero(items: &[(&str, usize)]) -> Result<()> {
    for &(what, dim) in items {
        ensure!(
            dim > 0,
            "{what} is 0 — it sizes or counts a tensor, a stride, a GEMV dim or a loop to nothing"
        );
    }
    Ok(())
}

/// The query heads group onto the KV heads exactly: `heads % kv == 0`, with `kv > 0` checked
/// HERE rather than left to a width loop that may or may not run first — `is_multiple_of(0)`
/// is `self == 0`, so without it a zero KV count passes on zero query heads.
///
/// No `kv <= heads` conjunct: for `0 < heads < kv` the multiple test is already false, and a
/// conjunct that can never be the sole cause of a refusal makes the message ambiguous for free.
/// `heads == 0` passes (0 is a multiple of anything) — the caller's [`ensure_nonzero`] owns it.
///
/// Shared by every GQA-shaped grouping (attention heads onto KV heads, Qwen's GDN value heads
/// onto key heads): the direction of the broadcast is head `j` -> group `j / (heads/kv)`, NOT
/// `j % kv`, and the divisibility is what makes that well-defined at all.
pub(crate) fn ensure_gqa((h_key, h): (&str, usize), (kv_key, k): (&str, usize)) -> Result<()> {
    ensure!(
        k > 0 && h.is_multiple_of(k),
        "{h_key} {h} does not group onto {kv_key} {k} — a ragged grouping silently drops or \
         duplicates heads, and every mapping of head to group type-checks"
    );
    Ok(())
}

/// The document ROOT's `model_type` / `architectures` pair, asserted as ONE refusal: which half
/// disagrees is not the interesting fact, "this is not the document we think it is" is, and a
/// reader holding the file wants both spellings in front of them.
///
/// [`arch_of_named`] already refused a root that resolves to another architecture or carries
/// only one field; what this adds is the exact spelling and the exact one-entry list, so a
/// manifest whose `architectures` was padded or merged with a second resolving entry is refused
/// too.
pub(crate) fn ensure_root_pair(
    model_type: &str,
    architectures: &[String],
    want: (&str, &str),
) -> Result<()> {
    ensure!(
        model_type == want.0 && architectures == [want.1],
        "the document ROOT declares {model_type:?} / {architectures:?} — this schema's wrapper \
         is {:?} / [{:?}], exactly one entry: a padded or merged `architectures` list resolves \
         but is not this document",
        want.0,
        want.1
    );
    Ok(())
}

/// A wrapper's root identity, embedded with `#[serde(flatten)]` and held by
/// [`ensure_root_pair`].
#[derive(Debug, Clone, serde::Deserialize)]
pub struct RootIdentity {
    pub model_type: String,
    pub architectures: Vec<String>,
}

impl RootIdentity {
    pub(crate) fn ensure(&self, want: (&str, &str)) -> Result<()> {
        ensure_root_pair(&self.model_type, &self.architectures, want)
    }
}

/// Exact-value pin with the field's name in the message: `ensure!(got == want)`, refusing as
/// `"<what> is <got>, not <want>"` plus the optional reason. EQUALITY only — a bound is a
/// different claim and is written as its own `ensure!`.
///
/// One macro rather than a hand-written `ensure!` per setting, because the claim is always the
/// same ("this setting selects an arithmetic this port implements in one form only") and the
/// only part that varies is the reason. `what` is an expression so a table of pins can loop.
macro_rules! pinned {
    ($what:expr, $got:expr, $want:expr $(,)?) => {
        anyhow::ensure!($got == $want, "{} is {:?}, not {:?}", $what, $got, $want)
    };
    ($what:expr, $got:expr, $want:expr, $why:expr $(,)?) => {
        anyhow::ensure!(
            $got == $want,
            "{} is {:?}, not {:?} — {}",
            $what,
            $got,
            $want,
            $why
        )
    };
}
pub(crate) use pinned;

/// A per-config TABLE of `(key, got, want)` pins that share ONE reason — a config's string
/// selectors (`dtype`, activation, router) or its boolean architecture switches. A table rather
/// than one [`pinned!`] per key, so a config states its pins as data and the check exists once.
/// A pin whose reason is its own stays a [`pinned!`] call.
pub(crate) fn ensure_pins<T: PartialEq + std::fmt::Debug>(
    pins: &[(&str, T, T)],
    why: &str,
) -> Result<()> {
    for (what, got, want) in pins {
        pinned!(what, got, want, why);
    }
    Ok(())
}

/// The document ROOT `dtype` is `"bfloat16"`, the dtype the converter reads the unquantized
/// tensors as — an fp16 or fp8 export of the same model passes every shape check and decodes as
/// noise. (Packed weights are a separate claim, made by each config's own quantization check.)
pub(crate) fn ensure_root_bf16(dtype: &str) -> Result<()> {
    pinned!(
        "dtype",
        dtype,
        "bfloat16",
        "the converter reads the unquantized tensors as BF16, and any other export of the same \
         weights passes every shape check and decodes as noise"
    );
    Ok(())
}

/// `tie_word_embeddings` is false: every model this port reads ships `lm_head.weight` as its own
/// tensor, and reading the output projection out of the embedding table instead is a different
/// set of weights at the same shape — fluent wrong text, no error.
pub(crate) fn ensure_untied(tie_word_embeddings: bool) -> Result<()> {
    pinned!(
        "tie_word_embeddings",
        tie_word_embeddings,
        false,
        "this port reads `lm_head.weight` as its own tensor, and the output projection read out \
         of the embedding table is a different set of weights at the same shape"
    );
    Ok(())
}

/// `attention_bias` is false: no projection in this port's attention reads a bias tensor, so a
/// config claiming one disagrees with the weights the converter carries.
pub(crate) fn ensure_no_attention_bias(attention_bias: bool) -> Result<()> {
    pinned!(
        "attention_bias",
        attention_bias,
        false,
        "no projection in this port's attention reads a bias tensor, so the flag and the shipped \
         weights would disagree"
    );
    Ok(())
}

/// The part of `quantization_config` every dynamic-FP8 checkpoint declares, embedded with
/// `#[serde(flatten)]`. The activation side is computed at run time from this claim and the
/// block sizes the scale grids, so neither is visible in a shape.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Fp8Dynamic {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: Vec<usize>,
}

impl Fp8Dynamic {
    /// fp8 with dynamic activation scales over `block`-shaped weight tiles.
    pub(crate) fn ensure(&self, block: [usize; 2]) -> Result<()> {
        pinned!(
            "quantization_config.quant_method",
            self.quant_method.as_str(),
            "fp8"
        );
        pinned!(
            "quantization_config.activation_scheme",
            self.activation_scheme.as_str(),
            "dynamic"
        );
        pinned!(
            "quantization_config.weight_block_size",
            self.weight_block_size.as_slice(),
            block
        );
        Ok(())
    }
}

/// The inherent `load(dir)` every [`ArchConfig`] carries: [`load_config`] over the artifact's
/// `manifest.json`, falling back to a bare `config.json` for reading a raw checkpoint.
///
/// Inherent rather than a trait default method because 31 call sites outside this crate's
/// `src` (the converters, `main.rs`, the engine and the tests; `grep -rnE '\b<Type>::load\('
/// crates` over the eight types, 2026-12-10) spell `GlimmerConfig::load(dir)` with no
/// `ArchConfig` import, and that spelling is what a reader greps for.
macro_rules! inherent_load {
    ($t:ty) => {
        impl $t {
            /// See [`crate::schema::load_config`].
            pub fn load(dir: &str) -> anyhow::Result<Self> {
                $crate::schema::load_config(dir)
            }
        }
    };
}
pub(crate) use inherent_load;

/// Both of an expert's input widths must divide the group-scale span exactly.
///
/// `vq_row_bytes`/`vq_groups` and their `.f4` counterparts round up with only a
/// `debug_assert` to catch a ragged dim, so in a RELEASE build a bad width silently
/// truncates every expert row instead of failing. Each width is an `i_dim` for some
/// projection — gate/up take `expert_in`, down takes `moe_inter` — so one check covers both.
///
/// `expert_in` is the routed block's entry width, not `hidden_size`; see
/// [`crate::quant::vq_expert_layout`] for why those differ on K3 and why this
/// takes the former. GLM-5.2 and V4 pass `cfg.hidden` because for them they are equal.
pub(crate) fn ensure_group_aligned(
    expert_in: usize,
    moe_inter: usize,
    fmt: RoutedFmt,
) -> Result<()> {
    let (group, what) = (fmt.group(), fmt.group_name());
    // Named for the CONFIG KEY, not for the parameter. The reader of this message is holding a
    // `config.json` and needs to know which field to look at; `expert_in 6144 is not a multiple
    // of ...` makes them go find out what feeds `expert_in` first. Which key that is differs by
    // model, so both candidates are named.
    for (key, dim) in [
        ("hidden_size / routed_expert_hidden_size", expert_in),
        ("moe_intermediate_size", moe_inter),
    ] {
        ensure!(
            dim.is_multiple_of(group),
            "{key} is {dim}, not a multiple of {what} {group} — expert rows would \
             silently truncate in a release build"
        );
    }
    Ok(())
}

// > **ARRIVED 2026-08-16 with M8's `V4Config`.** This read "(`ensure_f4_group_aligned`, the
// > V4/K3 wrapper over the same check, returns with its first consumer at M8 — a helper with
// > no caller is a warning under -D warnings, not a seam.)". The consumer is now real and the
// > prediction held: it landed at M8, unchanged in shape.

/// [`ensure_group_aligned`] at [`crate::quant::F4_GROUP`] — the routed-expert scheme both
/// `.f4` models use, so both configs' `validate` want the same call (four arguments until
/// 2026-11-20, when the group and its name became one [`RoutedFmt`]).
///
/// Wrapped rather than restated at each call: the five-line form was a duplication-gate failure
/// the moment K3 became the second caller in the old tree, and the group is not the interesting
/// part of either call. The interesting part is *which width* is `expert_in` — `cfg.hidden` on
/// V4, the 3584 latent on K3 — which is what the one-line call sites show.
///
/// One caller, [`crate::k3_config::K3TextConfig::validate`] — the caller whose `expert_in` is
/// NOT `hidden`. It stays here for the reason [`ensure_f32_positive`] is: the rule is about the
/// FORMAT, not about one checkpoint.
pub(crate) fn ensure_f4_group_aligned(expert_in: usize, moe_inter: usize) -> Result<()> {
    ensure_group_aligned(expert_in, moe_inter, RoutedFmt::F4)
}

#[cfg(test)]
mod tests {
    // tests: a firing panic IS the report, and the workspace denies both at lib level
    // (`drafter_config.rs`'s inline module carries the same line for the same reason).
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// **The root-only, both-fields rule, against the SHIPPED document it exists for.**
    ///
    /// [`arch_of_named`]'s doc names Qwen3.8-Flash-Next's `vision_config.model_type` as the
    /// reason it reads the root and requires both fields. That reason was a comment until this
    /// test: `arch.rs`'s spelling test feeds four bare strings to `from_manifest_str` and
    /// never sees a nested document at all, so nothing in the tree ran a real wrapper config
    /// through the resolution path.
    ///
    /// The vendored `config.json` is the whole point — 71 KB of the shipped file, whose root
    /// carries the wrapper's two spellings, whose `text_config.model_type` is `qwen4_exp_text`
    /// and whose `vision_config.model_type` is `qwen4_exp` verbatim. Three cases, and the two
    /// refusals are the ones that matter: a `vision_config` block promoted to a document
    /// (which has no root identity at all) and a bare `model_type` with the vision dimensions
    /// trimmed off (which has exactly one, and is what a hand-edit produces).
    #[test]
    fn the_shipped_qwen_wrapper_resolves_from_its_root_and_a_promoted_block_does_not() {
        let doc: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/measurement/qwen-reference/config.json"
        ))
        .expect("the vendored config must parse");
        let (arch, spelling) = arch_of_named(&doc).expect("the shipped wrapper must resolve");
        assert_eq!(arch, Arch::QwenFlashNext);
        assert_eq!(
            spelling, "qwen4_exp",
            "the ROOT `model_type` is what resolved — not `text_config`'s `qwen4_exp_text`, \
             which names the text half, and not `vision_config`'s identical `qwen4_exp`"
        );
        // The near-miss, asserted rather than assumed: if upstream renamed the vision block's
        // model_type, this rule would still be right and its reason would be gone.
        assert_eq!(
            doc["vision_config"]["model_type"], doc["model_type"],
            "the vision block's spelling is no longer the root's — re-argue the rule below"
        );
        for (why, promoted) in [
            (
                "a vision_config block promoted to a document declares no root identity",
                serde_json::json!({"vision_config": {"model_type": "qwen4_exp"}}),
            ),
            (
                "a bare `model_type` is ONE statement of identity, which is the shape a \
                 hand-trimmed or promoted sub-config has",
                serde_json::json!({"model_type": "qwen4_exp"}),
            ),
            (
                "and the same, the other way round: `architectures` alone is also one",
                serde_json::json!({"architectures": ["Qwen4ExpForConditionalGeneration"]}),
            ),
        ] {
            let err = arch_of_named(&promoted)
                .map(|(a, s)| format!("resolved as {a:?} via {s:?}"))
                .expect_err(why);
            let err = format!("{err:#}");
            assert!(
                err.contains("model_type") && err.contains("architectures"),
                "{why}: the refusal must name both fields, since which one is missing is the \
                 actionable half — got {err}"
            );
        }
    }

    /// The both-fields rule binds every architecture, not just the fifth — so a GLM manifest
    /// with one field is refused too.
    ///
    /// Its own case because the rule was ADDED for qwen's near-miss and a reader will ask
    /// whether it was scoped to that row. It is not: two independent statements of identity is
    /// a property of every config this engine has seen, and a per-architecture exemption would
    /// be the "two authorities that can independently judge one configuration" hazard.
    #[test]
    fn one_field_is_refused_on_the_four_architectures_that_already_decode() {
        for (mt, arch) in [
            ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
            ("deepseek_v41", "DeepseekV41ForCausalLM"),
            ("kimi_k3", "KimiK3ForConditionalGeneration"),
            ("muse_glimmer", "MuseGlimmerForConditionalGeneration"),
        ] {
            let both = serde_json::json!({"model_type": mt, "architectures": [arch]});
            assert!(
                arch_of_named(&both).is_ok(),
                "{mt}: a document with BOTH fields must still resolve — this rule tightens \
                 what is refused, and tightening it into refusing real checkpoints is the \
                 regression to catch here"
            );
            for one in [
                serde_json::json!({"model_type": mt}),
                serde_json::json!({"architectures": [arch]}),
            ] {
                assert!(
                    arch_of_named(&one).is_err(),
                    "{mt}: a document declaring one field alone must be refused, on every \
                     architecture and not only on the one whose near-miss motivated the rule"
                );
            }
        }
    }

    /// Inkling 2's two wrappers, against BOTH shipped documents — the same root-only claim as
    /// the qwen test above, for two members of one port. The promoted-block refusals are the
    /// ones that matter: Mini's `text_config` carries `inkling2_loop_text` and its
    /// `vision_config` carries `inkling2_vision`; Small's `text_config` carries NO `model_type`
    /// and its `vision_config` carries none either, so a promoted Small block has no identity at
    /// all. The cross-member parse is refused by `parse_config`'s arch check, not by serde — and
    /// the full `parse_config` run exercises `validate`, including the DERIVED `local_layer_ids`
    /// complement (20 sliding layers on Mini, 40 on Small).
    #[test]
    fn the_shipped_inkling_wrappers_resolve_from_their_roots_and_promoted_blocks_do_not() {
        use crate::inkling_config::{Inkling2Config, Inkling2LoopConfig};
        let mini = include_str!("../../../docs/measurement/inkling2-reference/mini/config.json");
        let small =
            include_str!("../../../docs/measurement/inkling2-reference/small-mxfp8/config.json");
        let mini_cfg = parse_config::<Inkling2LoopConfig>(mini)
            .expect("Mini's shipped wrapper must parse and validate");
        let small_cfg =
            parse_config::<Inkling2Config>(small).expect("Small's shipped wrapper must parse");
        assert_eq!(mini_cfg.text.num_hidden_layers, 24);
        assert_eq!(small_cfg.text.num_hidden_layers, 48);
        for (text, want_arch, want_mt) in [
            (mini, Arch::Inkling2Loop, "inkling2_loop"),
            (small, Arch::Inkling2, "inkling2"),
        ] {
            let doc: serde_json::Value = serde_json::from_str(text).unwrap();
            let (arch, spelling) = arch_of_named(&doc).expect("the shipped wrapper must resolve");
            assert_eq!(arch, want_arch);
            assert_eq!(
                spelling, want_mt,
                "the ROOT model_type is what resolved — not a nested text/vision spelling"
            );
        }
        assert!(
            parse_config::<Inkling2Config>(mini).is_err(),
            "Mini's document is not the Small schema — the arch check must refuse it"
        );
        assert!(
            parse_config::<Inkling2LoopConfig>(small).is_err(),
            "Small's document is not the Mini schema"
        );
        let mini_doc: serde_json::Value = serde_json::from_str(mini).unwrap();
        let small_doc: serde_json::Value = serde_json::from_str(small).unwrap();
        for (why, promoted) in [
            (
                "Mini's text_config promoted: one nested spelling, no architectures",
                mini_doc["text_config"].clone(),
            ),
            (
                "Mini's vision_config promoted: inkling2_vision, no architectures",
                mini_doc["vision_config"].clone(),
            ),
            (
                "Small's text_config promoted: NO model_type at all",
                small_doc["text_config"].clone(),
            ),
            (
                "Small's vision_config promoted: NO model_type at all",
                small_doc["vision_config"].clone(),
            ),
        ] {
            assert!(
                arch_of_named(&promoted).is_err(),
                "{why}: a promoted block must not resolve to a decode path"
            );
        }
    }
}
