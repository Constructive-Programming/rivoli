//! GLM-5.3-Flash's config schema — one architecture, one file ([`crate::schema`]'s header
//! carries the argument). Read from `docs/measurement/glm53-flash-reference/config.json`.
//!
//! **Every value that changes a shape or a number is pinned to the checkpoint's own**: this
//! type describes that one document, and a second member of the family arrives as data here
//! rather than as a default. Every field is REQUIRED, so an absent key refuses at serde.
//!
//! **What is deliberately NOT bound.** `vision_config` (v1 is text-only; the census excludes
//! its families by name), `modules_to_not_convert` (the shard headers state which tensors are
//! FP8 and the name census holds them), and `initializer_range`, `router_aux_loss_coef`,
//! `output_router_logits`, `use_cache` (none changes a decode).
//!
//! [`Glm53Config::parse`] is the only door. It is not an [`crate::schema::ArchConfig`] impl
//! because that needs an `Arch` variant; the impl replaces `parse` when the variant lands.

use crate::quant::FP8_BLOCK;
use crate::schema::{self, ensure_f32_positive, ensure_pins, pinned};
use anyhow::{Result, ensure};
use serde::Deserialize;

/// The checkpoint's spelling for a KDA layer.
pub const LINEAR_ATTENTION: &str = "linear_attention";
/// The checkpoint's spelling for a DSA layer.
pub const SPARSE_ATTENTION: &str = "deepseek_sparse_attention";

/// The decoder's DSA layers, listed rather than computed: which family a layer runs is a
/// statement of the checkpoint's arrays, not of a stride.
const DSA_LAYERS: [usize; 11] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43];

/// The root wrapper, `Glm5NextForConditionalGeneration` / `glm5_next`.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm53Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub tie_word_embeddings: bool,
    pub quantization_config: Glm53QuantConfig,
    #[serde(rename = "text_config")]
    pub text: Glm53TextConfig,
}

/// The root `quantization_config`: the W8A8 claim every FP8 linear runs under.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm53QuantConfig {
    #[serde(flatten)]
    pub scheme: schema::Fp8Dynamic,
    pub fmt: String,
}

/// `linear_attn_config`: KDA's geometry and its statement of the layer partition.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm53LinearAttn {
    pub num_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    /// Negative: it multiplies the gate's sigmoid.
    pub gate_lower_bound: f64,
    pub kda_layers: Vec<usize>,
    pub full_attn_layers: Vec<usize>,
}

/// `text_config`. Fields are the checkpoint's JSON keys verbatim.
#[derive(Debug, Clone, Deserialize)]
pub struct Glm53TextConfig {
    pub model_type: String,
    pub dtype: String,
    pub hidden_act: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// The MTP layers stored after the decoder's, at indices `num_hidden_layers..`.
    pub num_nextn_predict_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub eos_token_id: Vec<usize>,
    pub pad_token_id: usize,

    // --- the layer partition.
    /// One entry per decoder layer.
    pub layer_types: Vec<String>,
    pub mlp_layer_types: Vec<String>,
    pub indexer_types: Vec<String>,
    pub first_k_dense_replace: usize,
    pub linear_attn_config: Glm53LinearAttn,

    // --- DSA (MLA without RoPE) and its indexer.
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// 0: the RoPE width under the reference's naming, equal to `qk_rope_head_dim`.
    pub head_dim: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub mla_use_nope: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_kpool: usize,
    pub index_kpool_compress: bool,
    pub index_kpool_always_select_tail: bool,
    pub index_share_for_mtp_iteration: bool,
    pub indexer_rope_interleave: bool,

    // --- MLP and MoE.
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub scoring_func: String,
    pub moe_router_dtype: String,
    pub routed_scaling_factor: f64,
    pub swiglu_limit: f64,

    // --- manifold-constrained hyper-connections.
    pub mhc: bool,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
}

impl Glm53Config {
    /// Parse and validate one `config.json`.
    pub fn parse(document: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(document)?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        schema::ensure_root_pair(
            &self.model_type,
            &self.architectures,
            ("glm5_next", "Glm5NextForConditionalGeneration"),
        )?;
        schema::ensure_untied(self.tie_word_embeddings)?;
        self.quantization_config.validate()?;
        self.text.validate()
    }
}

impl Glm53QuantConfig {
    fn validate(&self) -> Result<()> {
        self.scheme.ensure([FP8_BLOCK; 2])?;
        pinned!("quantization_config.fmt", self.fmt.as_str(), "e4m3");
        Ok(())
    }
}

impl Glm53TextConfig {
    /// Every stored layer: the decoder's, then the MTP layers.
    pub fn stored_layers(&self) -> usize {
        self.num_hidden_layers + self.num_nextn_predict_layers
    }

    /// Does `layer` run DSA? Read from `layer_types`; an MTP layer, which the array does not
    /// cover, ships DSA tensors.
    pub fn is_sparse_attention(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_none_or(|kind| kind == SPARSE_ATTENTION)
    }

    /// Does `layer` route experts, rather than run the dense MLP?
    pub fn is_moe(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace
    }

    fn validate(&self) -> Result<()> {
        pinned!(
            "model_type",
            self.model_type.as_str(),
            "glm5_next_text",
            "the text half's spelling; any other dict of this config is not the text stack"
        );
        schema::ensure_untied(self.tie_word_embeddings)?;
        schema::ensure_no_attention_bias(self.attention_bias)?;
        self.validate_widths()?;
        self.validate_experts()?;
        self.validate_indexer()?;
        self.validate_selectors()?;
        self.validate_switches()?;
        self.validate_scalars()?;
        self.validate_layers()?;
        self.validate_linear_attention()
    }

    fn validate_widths(&self) -> Result<()> {
        ensure_pins(
            &[
                ("vocab_size", self.vocab_size, 154_880),
                ("hidden_size", self.hidden_size, 4096),
                ("num_hidden_layers", self.num_hidden_layers, 45),
                ("num_nextn_predict_layers", self.num_nextn_predict_layers, 1),
                (
                    "max_position_embeddings",
                    self.max_position_embeddings,
                    1_048_576,
                ),
                ("num_attention_heads", self.num_attention_heads, 64),
                ("num_key_value_heads", self.num_key_value_heads, 64),
                ("head_dim", self.head_dim, 0),
                ("q_lora_rank", self.q_lora_rank, 1536),
                ("kv_lora_rank", self.kv_lora_rank, 512),
                ("qk_head_dim", self.qk_head_dim, 256),
                ("qk_nope_head_dim", self.qk_nope_head_dim, 256),
                ("qk_rope_head_dim", self.qk_rope_head_dim, 0),
                ("v_head_dim", self.v_head_dim, 256),
                ("intermediate_size", self.intermediate_size, 12_288),
                ("pad_token_id", self.pad_token_id, 154_820),
            ],
            "it sizes or counts a tensor this port carries",
        )
    }

    fn validate_experts(&self) -> Result<()> {
        ensure_pins(
            &[
                ("first_k_dense_replace", self.first_k_dense_replace, 3),
                ("moe_intermediate_size", self.moe_intermediate_size, 2048),
                ("n_routed_experts", self.n_routed_experts, 288),
                ("n_shared_experts", self.n_shared_experts, 1),
                ("num_experts_per_tok", self.num_experts_per_tok, 8),
                ("n_group", self.n_group, 1),
                ("topk_group", self.topk_group, 1),
            ],
            "it sets which experts run, and there is no grouped routing here",
        )
    }

    fn validate_indexer(&self) -> Result<()> {
        ensure_pins(
            &[
                ("index_n_heads", self.index_n_heads, 32),
                ("index_head_dim", self.index_head_dim, 128),
                ("index_topk", self.index_topk, 2048),
                ("index_kpool", self.index_kpool, 4),
                ("hc_mult", self.hc_mult, 4),
                ("hc_sinkhorn_iters", self.hc_sinkhorn_iters, 20),
            ],
            "it sets what the indexer selects or how the streams mix",
        )
    }

    fn validate_selectors(&self) -> Result<()> {
        ensure_pins(
            &[
                ("dtype", self.dtype.as_str(), "bfloat16"),
                ("hidden_act", self.hidden_act.as_str(), "silu"),
                ("scoring_func", self.scoring_func.as_str(), "sigmoid"),
                ("topk_method", self.topk_method.as_str(), "noaux_tc"),
                (
                    "moe_router_dtype",
                    self.moe_router_dtype.as_str(),
                    "float32",
                ),
            ],
            "it selects an arithmetic this port implements in one form only",
        )
    }

    fn validate_switches(&self) -> Result<()> {
        ensure_pins(
            &[
                ("mhc", self.mhc, true),
                ("mla_use_nope", self.mla_use_nope, true),
                ("norm_topk_prob", self.norm_topk_prob, true),
                ("index_kpool_compress", self.index_kpool_compress, true),
                (
                    "index_kpool_always_select_tail",
                    self.index_kpool_always_select_tail,
                    true,
                ),
                (
                    "index_share_for_mtp_iteration",
                    self.index_share_for_mtp_iteration,
                    true,
                ),
                (
                    "indexer_rope_interleave",
                    self.indexer_rope_interleave,
                    true,
                ),
            ],
            "it switches an arithmetic this port implements in one position only",
        )
    }

    /// The f64 settings, pinned and then checked in the f32 domain the kernels narrow them to.
    fn validate_scalars(&self) -> Result<()> {
        ensure_pins(
            &[
                ("rms_norm_eps", self.rms_norm_eps, 1e-5),
                ("hc_eps", self.hc_eps, 1e-6),
                ("routed_scaling_factor", self.routed_scaling_factor, 2.5),
                ("swiglu_limit", self.swiglu_limit, 10.0),
                ("attention_dropout", self.attention_dropout, 0.0),
            ],
            "nothing downstream would refuse another value",
        )?;
        ensure_f32_positive(&[("rms_norm_eps", self.rms_norm_eps), ("hc_eps", self.hc_eps)])
    }

    /// The per-layer arrays, each against an explicit list.
    fn validate_layers(&self) -> Result<()> {
        pinned!(
            "eos_token_id",
            self.eos_token_id.as_slice(),
            [154_820, 154_827, 154_829]
        );
        let layers = self.num_hidden_layers;
        let attention: Vec<&str> = (0..layers)
            .map(|l| {
                if DSA_LAYERS.contains(&l) {
                    SPARSE_ATTENTION
                } else {
                    LINEAR_ATTENTION
                }
            })
            .collect();
        ensure_array("layer_types", &self.layer_types, &attention)?;
        let dense = self.first_k_dense_replace;
        let mlp: Vec<&str> = (0..layers)
            .map(|l| if l < dense { "dense" } else { "sparse" })
            .collect();
        ensure_array("mlp_layer_types", &self.mlp_layer_types, &mlp)?;
        // `shared` would reuse the previous layer's selection, which this port does not do.
        ensure_array("indexer_types", &self.indexer_types, &vec!["full"; layers])
    }

    /// KDA's geometry, and its two layer lists against `layer_types`.
    fn validate_linear_attention(&self) -> Result<()> {
        let kda = &self.linear_attn_config;
        ensure_pins(
            &[
                ("linear_attn_config.num_heads", kda.num_heads, 64),
                ("linear_attn_config.head_dim", kda.head_dim, 128),
                (
                    "linear_attn_config.short_conv_kernel_size",
                    kda.short_conv_kernel_size,
                    4,
                ),
            ],
            "it sizes the KDA projections and state",
        )?;
        pinned!(
            "linear_attn_config.gate_lower_bound",
            kda.gate_lower_bound,
            -5.0
        );
        let (dsa, linear): (Vec<usize>, Vec<usize>) =
            (0..self.num_hidden_layers).partition(|&l| self.is_sparse_attention(l));
        pinned!(
            "linear_attn_config.kda_layers",
            kda.kda_layers,
            linear,
            "it and layer_types are two statements of one partition"
        );
        pinned!(
            "linear_attn_config.full_attn_layers",
            kda.full_attn_layers,
            dsa,
            "it and layer_types are two statements of one partition"
        );
        Ok(())
    }
}

/// `got` is exactly `want`, refused at the first differing entry rather than by printing both.
fn ensure_array(key: &str, got: &[String], want: &[&str]) -> Result<()> {
    pinned!(format!("{key} length"), got.len(), want.len());
    let differs = got.iter().zip(want).position(|(g, w)| g != w);
    ensure!(
        differs.is_none(),
        "{key}[{}] is not {:?}",
        differs.unwrap_or_default(),
        differs.and_then(|i| want.get(i))
    );
    Ok(())
}
