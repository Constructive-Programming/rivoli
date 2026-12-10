//! DFlash2: the second-generation drafter (`incoai/Muse-Glimmer-30B-DFlash2`).
//!
//! **A different checkpoint, not a flag on the first.** DFlash2 keeps the v1 layer (Qwen3-shaped
//! attention + SwiGLU) and adds two grouped DYNAMIC causal convolutions per layer, a bilinear
//! candidate selector over two vocabulary codebooks, and an encoder spelled `fc`/`hidden_norm`
//! instead of `encoder.fc`/`encoder.output_norm_enc`. Its 81 tensors share only the per-layer
//! attention/MLP names with v1's 58, so one schema with a boolean would be two censuses behind
//! one `if` — the same argument `drafter_config.rs`'s header makes for not minting an `Arch`.
//!
//! The shapes below are read from `/swarm/storage/ai/rivoli/muse-glimmer-30b-dflash2/config.json`
//! and its `model.safetensors` header (2026-12-05, 81 tensors, 5,544,319,488 B of payload), and
//! the tests at the bottom pin every one of them.
//!
//! Everything the two generations spell identically — the widths, the norm eps, the sliding
//! window, the layer-type list, the per-layer census walk, the load path and the shared
//! refusals — comes from the parent module, so this file holds only what is DFlash2's.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use super::{
    CensusBuilder, DRAFTER_LAYER_TENSORS, DrafterBackbone, Extras, target_layer_ids_or_default,
};

/// Every per-layer DFlash2 tensor whose name ends in `.weight`.
///
/// Eleven of the fifteen: the same attention/MLP set v1 ships (weighted per-head QK-norms
/// included), spelled `layers.{l}.{t}.weight`. The other four are [`DFLASH2_LAYER_RAW_TENSORS`].
pub const DFLASH2_LAYER_WEIGHT_TENSORS: [&str; 11] = DRAFTER_LAYER_TENSORS;

/// The four per-layer DFlash2 tensors that carry no `.weight` tail — the two convs' rank-3
/// `base_kernel`s and their rank-2 `kernel_projection`s.
///
/// **The absent suffix is the checkpoint's, not a typo**, and it is the reason the census
/// cannot be one suffix-appending loop: `layers.0.attention_conv.base_kernel` is the file's own
/// name, and renaming it here would make the converter's set equality report 81 missing and 81
/// unexpected tensors on first contact.
pub const DFLASH2_LAYER_RAW_TENSORS: [&str; 4] = [
    "attention_conv.base_kernel",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.base_kernel",
    "mlp_conv.kernel_projection.weight",
];

/// The `dflash_config` block of a DFlash2 checkpoint. Field names are the reference's
/// (`dflash_model.py::_draft_value`); defaults mirror the shipped file.
#[derive(Deserialize, Debug, Clone)]
#[serde(default)]
pub struct DFlash2Params {
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub final_logit_softcapping: Option<f64>,
    pub mask_token_id: usize,
    pub output_multiplier: f64,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Option<Vec<usize>>,
}

impl Default for DFlash2Params {
    fn default() -> Self {
        Self {
            block_size: 16,
            conv_group_size: 16,
            conv_kernel_size: 2,
            final_logit_softcapping: Some(20.0),
            mask_token_id: 201_818,
            output_multiplier: 0.196_116_135_138_184_04,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: None,
        }
    }
}

impl DFlash2Params {
    /// The reference's `__post_init__` default when `target_layer_ids` is absent.
    pub fn target_layer_ids(&self) -> Vec<usize> {
        target_layer_ids_or_default(self.target_layer_ids.as_deref())
    }
}

/// `rope_parameters` — the shipped file carries `rope_theta` here, not at the top level
/// (`transformers` 5.x moved it). Both spellings are read: the nested one for the real
/// checkpoint, the flat one for synthetic fixtures.
#[derive(Deserialize, Debug, Clone)]
#[serde(default)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: 500_000.0,
        }
    }
}

/// `config.json` of a DFlash2 checkpoint (or its `manifest.json`, which is that config plus the
/// `format` section). One block, for the reason [`super::DrafterConfig`] is one block.
#[derive(Deserialize, Debug)]
#[serde(default)]
pub struct DFlash2Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    /// The nine shared fields, inlined into this document by `#[serde(flatten)]`.
    #[serde(flatten)]
    pub backbone: DrafterBackbone,
    pub vocab_size: usize,
    pub num_target_layers: usize,
    pub rope_parameters: RopeParameters,
    /// The flat spelling some fixtures use; the shipped file nests it in `rope_parameters`.
    pub rope_theta: Option<f64>,
    pub dflash_config: DFlash2Params,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            architectures: Vec::new(),
            // The backbone is Qwen3's — a FACT ABOUT DFlash2's layers, and the reason the
            // dispatcher reads `architectures` instead of this.
            model_type: "qwen3".into(),
            backbone: DrafterBackbone::default(),
            vocab_size: 202_048,
            num_target_layers: 52,
            rope_parameters: RopeParameters::default(),
            rope_theta: None,
            dflash_config: DFlash2Params::default(),
        }
    }
}

impl DFlash2Config {
    /// Parse and validate one document. The architecture marker is checked FIRST, so a v1
    /// config or a target config handed to this path is reported as the wrong document rather
    /// than as whichever width it lacks.
    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text)
            .context("the DFlash2 config does not parse as a DFlash2 schema")?;
        cfg.validate().map(|()| cfg)
    }

    /// [`Self::parse`] over `<dir>/manifest.json`, falling back to `<dir>/config.json` — the
    /// same two spellings [`super::DrafterConfig::load`] accepts.
    pub fn load(dir: &str) -> Result<Self> {
        let (path, text) = super::read_document(dir)?;
        Self::parse(&text).with_context(|| format!("parse {path}"))
    }

    pub fn target_layer_ids(&self) -> Vec<usize> {
        self.dflash_config.target_layer_ids()
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_theta.unwrap_or(self.rope_parameters.rope_theta)
    }

    /// The reference's `compute_logits`: `tanh(l/softcap)·softcap` after the multiplier.
    pub fn softcap(&self) -> Option<f64> {
        self.dflash_config
            .final_logit_softcapping
            .filter(|c| *c > 0.0)
    }

    fn validate(&self) -> Result<()> {
        // FIRST, for the reason `DrafterConfig::validate` gives: every width below has a
        // default, so nothing else here can name the real problem.
        ensure!(
            self.architectures.iter().any(|a| a == "DFlash2DraftModel"),
            "this config declares architectures {:?}, not \"DFlash2DraftModel\" — it is not a \
             DFlash2 drafter checkpoint",
            self.architectures
        );
        let p = &self.dflash_config;
        self.backbone.validate(Extras {
            rope_theta: self.rope_theta(),
            block_size: p.block_size,
            target_layer_ids: self.target_layer_ids(),
            widths: &[
                ("vocab_size", self.vocab_size),
                ("block_size", p.block_size),
                ("conv_group_size", p.conv_group_size),
                ("conv_kernel_size", p.conv_kernel_size),
                ("selector_rank", p.selector_rank),
                ("selector_top_k", p.selector_top_k),
            ],
            positive: &[("output_multiplier", p.output_multiplier)],
        })?;
        self.validate_dflash2()
    }

    /// The refusals only this generation has: the grouped conv's channel map, the selector
    /// against the vocabulary, the target's layer count and the softcap.
    fn validate_dflash2(&self) -> Result<()> {
        let p = &self.dflash_config;
        let h = self.backbone.hidden_size;
        ensure!(
            h.is_multiple_of(p.conv_group_size),
            "conv_group_size {} does not divide hidden_size {h} — the grouped conv's channel \
             map would read a partial group",
            p.conv_group_size
        );
        ensure!(
            p.selector_top_k <= self.vocab_size,
            "selector_top_k {} exceeds vocab_size {} — torch.topk would refuse",
            p.selector_top_k,
            self.vocab_size
        );
        let ids = self.target_layer_ids();
        if self.num_target_layers > 0 {
            ensure!(
                ids.iter().all(|&id| id < self.num_target_layers),
                "target_layer_ids {ids:?} reach past the target's {} layers",
                self.num_target_layers
            );
        }
        if let Some(cap) = p.final_logit_softcapping {
            ensure!(cap > 0.0, "final_logit_softcapping {cap} is not positive");
        }
        Ok(())
    }

    /// **The DFlash2 census: every name the checkpoint carries, with its shape.** 15 per layer
    /// plus 6 globals — 81 for the shipped five-layer drafter, and the tests pin the 81.
    pub fn census(&self) -> Vec<(String, Vec<usize>)> {
        let b = &self.backbone;
        let h = b.hidden_size;
        let p = &self.dflash_config;
        let (taps, groups) = (p.conv_kernel_size, h / p.conv_group_size);
        let conv_proj = vec![2 * taps * groups, h];
        // The two dynamic convs: a [stages, taps, hidden] base and a [2·taps·groups, hidden]
        // projection. 1664 = 2 stages × 2 taps × 416 groups, and 416 = 6656 / 16.
        let raw = [
            ("attention_conv.base_kernel", vec![2, taps, h]),
            ("attention_conv.kernel_projection.weight", conv_proj.clone()),
            ("mlp_conv.base_kernel", vec![2, taps, h]),
            ("mlp_conv.kernel_projection.weight", conv_proj),
        ];
        let mut out = CensusBuilder::new(b.dims());
        out.layers(b.num_hidden_layers, &DFLASH2_LAYER_WEIGHT_TENSORS, &raw);
        let rank = p.selector_rank;
        out.push("fc.weight", vec![h, self.target_layer_ids().len() * h]);
        out.push("hidden_norm.weight", vec![h]);
        out.push("norm.weight", vec![h]);
        out.push("candidate_selector.hidden_projection.weight", vec![rank, h]);
        // The two codebooks carry NO `.weight` tail — the checkpoint's own spelling, which
        // `DFlash2DraftModel.from_pretrained`'s `key_mapping` is there to translate.
        out.push(
            "candidate_selector.predecessor_codebook",
            vec![self.vocab_size, rank],
        );
        out.push(
            "candidate_selector.successor_codebook",
            vec![self.vocab_size, rank],
        );
        out.finish()
    }
}

#[cfg(test)]
mod tests {
    //! **The DFlash2 census against the SHIPPED checkpoint's own config and header.**
    //!
    //! The JSON below is `incoai/Muse-Glimmer-30B-DFlash2/config.json`, copied verbatim on
    //! 2026-12-05 and embedded so the test needs no NFS mount. The byte arithmetic beside it is
    //! the real `model.safetensors`'s `ls -l` (5,544,328,424 B) and the sum of its header's
    //! tensor spans (2,772,159,744 params × 2 B = 5,544,319,488 B): the 8,936-byte difference is
    //! the 8-byte length prefix plus the 8,928-byte header, which is the same reconciliation
    //! v1's `the_census_accounts_for_the_published_checkpoint_size` makes. If a shape drifts,
    //! one of those two numbers moves and this reddens.
    #![allow(clippy::unwrap_used, clippy::expect_used)] // tests: a firing panic IS the report
    use super::super::{assert_refused, census_params, shape_of};
    use super::*;

    /// The shipped DFlash2 `config.json`, verbatim.
    const SHIPPED: &str = r#"{
      "architectures": ["DFlash2DraftModel"],
      "attention_bias": false,
      "attention_dropout": 0.0,
      "bos_token_id": 200000,
      "is_causal": false,
      "dflash_config": {
        "block_size": 16,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "final_logit_softcapping": 20.0,
        "mask_token_id": 201818,
        "output_multiplier": 0.19611613513818404,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [1, 13, 25, 37, 49]
      },
      "dtype": "bfloat16",
      "head_dim": 128,
      "hidden_size": 6656,
      "intermediate_size": 19968,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
      "max_position_embeddings": 131072,
      "model_type": "qwen3",
      "num_attention_heads": 32,
      "num_hidden_layers": 5,
      "num_key_value_heads": 8,
      "num_target_layers": 52,
      "rms_norm_eps": 1e-05,
      "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "sliding_window": 2048,
      "vocab_size": 202048
    }"#;

    fn shipped() -> DFlash2Config {
        DFlash2Config::parse(SHIPPED).unwrap()
    }

    /// 6 globals + 15 per layer × 5 = 81, and every load-bearing shape the file carries.
    #[test]
    fn the_census_is_the_shipped_checkpoints_81_tensors() {
        let census = shipped().census();
        assert_eq!(census.len(), 81);
        for (name, shape) in [
            ("fc.weight", vec![6656, 33280]),
            ("hidden_norm.weight", vec![6656]),
            ("norm.weight", vec![6656]),
            (
                "candidate_selector.hidden_projection.weight",
                vec![256, 6656],
            ),
            (
                "candidate_selector.predecessor_codebook",
                vec![202_048, 256],
            ),
            ("candidate_selector.successor_codebook", vec![202_048, 256]),
            ("layers.0.attention_conv.base_kernel", vec![2, 2, 6656]),
            (
                "layers.0.attention_conv.kernel_projection.weight",
                vec![1664, 6656],
            ),
            (
                "layers.4.mlp_conv.kernel_projection.weight",
                vec![1664, 6656],
            ),
            ("layers.3.self_attn.q_proj.weight", vec![4096, 6656]),
            ("layers.3.self_attn.k_proj.weight", vec![1024, 6656]),
            ("layers.3.self_attn.o_proj.weight", vec![6656, 4096]),
            ("layers.3.self_attn.k_norm.weight", vec![128]),
            ("layers.3.mlp.up_proj.weight", vec![19968, 6656]),
            ("layers.3.mlp.down_proj.weight", vec![6656, 19968]),
        ] {
            assert_eq!(shape_of(&census, name), shape, "{name}");
        }
        // No name twice: the count alone cannot catch a duplicate replacing a lost name.
        let mut unique = std::collections::BTreeSet::new();
        for (name, _) in &census {
            assert!(unique.insert(name.as_str()), "duplicate {name}");
        }
    }

    /// The census reconciles the file's own size, which is the check a wrong SHAPE cannot hide
    /// from: shapes that are plausible but not the checkpoint's change the sum.
    #[test]
    fn the_census_accounts_for_the_published_checkpoint_size() {
        let params = census_params(&shipped().census());
        assert_eq!(params, 2_772_159_744, "shipped DFlash2 params");
        let published = 5_544_328_424usize;
        assert_eq!(published - params * 2, 8_936, "safetensors prefix + header");
    }

    /// The shipped file's `dflash_config` is what the defaults say, so a config that omits the
    /// block parses as the reference would build it.
    #[test]
    fn the_defaults_are_the_shipped_dflash2_block() {
        let c = DFlash2Config::parse(r#"{"architectures": ["DFlash2DraftModel"]}"#).unwrap();
        assert_eq!(c.backbone.hidden_size, 6656);
        assert_eq!(c.dflash_config.block_size, 16);
        assert_eq!(c.dflash_config.mask_token_id, 201_818);
        assert_eq!(c.dflash_config.conv_kernel_size, 2);
        assert_eq!(c.dflash_config.conv_group_size, 16);
        assert_eq!(c.dflash_config.selector_rank, 256);
        assert_eq!(c.dflash_config.selector_top_k, 16);
        assert_eq!(c.softcap(), Some(20.0));
        assert_eq!(c.target_layer_ids(), vec![1, 13, 25, 37, 49]);
        assert!((c.rope_theta() - 500_000.0).abs() < f64::EPSILON);
        // The 15 per-layer names are the checkpoint's, including the four without `.weight`.
        assert_eq!(DFLASH2_LAYER_WEIGHT_TENSORS.len(), 11);
        assert_eq!(DFLASH2_LAYER_RAW_TENSORS.len(), 4);
    }

    /// The dispatch is on `architectures`, never `model_type`: DFlash2 says `"qwen3"` there.
    #[test]
    fn the_model_loader_dispatches_on_the_architecture_marker() {
        let dir = std::env::temp_dir().join(format!("rivoli-dflash2-{}", std::process::id()));
        std::fs::create_dir(&dir).ok();
        std::fs::write(dir.join("config.json"), SHIPPED).expect("write the DFlash2 config");
        let m = super::super::DrafterModel::load(dir.to_str().unwrap()).unwrap();
        assert_eq!(m.kind(), super::super::DrafterKind::DFlash2);
        assert_eq!(m.census().len(), 81);
        assert_eq!(m.block_size(), 16);
        assert_eq!(m.mask_token_id(), 201_818);
        assert!(m.selector().is_some());
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "muse_glimmer_assistant"}"#,
        )
        .expect("write the v1 config");
        let v1 = super::super::DrafterModel::load(dir.to_str().unwrap()).unwrap();
        assert_eq!(v1.kind(), super::super::DrafterKind::DFlash);
        assert_eq!(v1.census().len(), 58);
        assert!(v1.selector().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every refusal, each on the document that reaches it and on nothing else — the same shape
    /// as v1's `each_refusal_fires_on_its_own_document`.
    #[test]
    fn each_dflash2_refusal_fires_on_its_own_document() {
        let with = |extra: &str| {
            DFlash2Config::parse(&format!(
                r#"{{"architectures": ["DFlash2DraftModel"]{extra}}}"#
            ))
        };
        assert!(with("").is_ok(), "the shipped block must parse");
        for (extra, want) in [
            (
                r#", "dflash_config": {"conv_group_size": 17}"#,
                "does not divide hidden_size",
            ),
            (
                r#", "num_key_value_heads": 7"#,
                "does not group onto num_key_value_heads",
            ),
            (r#", "hidden_size": 0"#, "hidden_size is 0 —"),
            (
                r#", "dflash_config": {"selector_top_k": 300000}"#,
                "exceeds vocab_size",
            ),
            (
                r#", "dflash_config": {"block_size": 1}"#,
                "leaves no candidate",
            ),
            (
                r#", "dflash_config": {"target_layer_ids": [13, 1]}"#,
                "strictly increasing",
            ),
            (
                r#", "dflash_config": {"target_layer_ids": [60]}"#,
                "past the target's 52 layers",
            ),
            (
                r#", "layer_types": ["full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]"#,
                "every shipped drafter layer is sliding_attention",
            ),
        ] {
            assert_refused(with, extra, want);
        }
        // The wrong DOCUMENT, reported as itself.
        let e = DFlash2Config::parse(r#"{"architectures": ["Qwen3Model"]}"#).unwrap_err();
        assert!(format!("{e:#}").contains("not a DFlash2 drafter checkpoint"));
    }
}
