//! DeepSeek-V4.1-Flash-1017's config schema — one architecture, one file.
//!
//! **Not [`crate::v4_config::V4Config`] with optional fields, and that is a measured
//! decision, not a stylistic one.** V4.1 is a new architecture: 40 text layers plus 3 DSpark
//! draft layers (V4: 43 + 1), `[32,32]` FP8 blocks (V4: `[128,128]`), `rms_norm_eps 1e-20`
//! (V4: 1e-6), layered KV/index producers instead of per-layer ownership, two streamed Engram
//! n-gram tables, and NO `tid2eid` hash-routed layers. A shared schema would let any of those
//! silently satisfy the other, which is the defect the load boundary exists to prevent;
//! `docs/investigations/v41-port.md` §3 carries the full diff table.
//!
//! Every field is REQUIRED — no `#[serde(default)]` anywhere — so an absent field refuses at
//! serde rather than defaulting to a value that decodes plausible-but-wrong text. Every field
//! is also checked in [`V41Config::validate`] (or one of the groups it calls) against the
//! shipped `docs/measurement/v41-reference/config.json`, including every scalar that changes
//! arithmetic without changing a shape (`rms_norm_eps`, `swiglu_limit`, `hc_eps`, the two
//! thetas). The pins are exact on purpose: this type IS that checkpoint's document.
//!
//! The nested `text_config.model_type` (`deepseek_v41_text`) and
//! `vision_config.model_type` (`deepseek_v41_vision`) are ASSERTED here, never accepted by
//! the sniff — [`crate::arch::from_manifest_str`] recognises the root pair only.

use crate::arch::Arch;
use crate::schema::{ArchConfig, ensure_f32_positive as check_pos};
use anyhow::{Result, ensure};
use serde::Deserialize;
/// `quantization_config.weight_block_size`: one e8m0 scale per 32 weights, along the input
/// dim. V4's `FP8_BLOCK` is 128 and must not be reached for here — the resident fp8 stride
/// and the FP4 group count both follow it.
pub const QUANT_BLOCK: usize = 32;

/// Exact-value pin with the field's name in the message. One helper rather than 50
/// hand-written `ensure!` bodies: the check is always the same claim ("this document is the
/// shipped checkpoint's"), and the argument lives in the module header.
macro_rules! pinned {
    ($what:literal, $got:expr, $want:expr $(,)?) => {
        ensure!(
            $got == $want,
            concat!($what, " is {:?}, the shipped V4.1 config declares {:?}"),
            $got,
            $want
        )
    };
}

/// The root `quantization_config` block. Checked rather than ignored: the resident fp8 path
/// assumes one scheme, and `expert_dtype: "fp4"` is what the routed-repack reads — an fp8
/// export of the same model would be decoded as nibble pairs and produce noise.
#[derive(Debug, Clone, Deserialize)]
pub struct V41QuantConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: Vec<usize>,
    pub scale_fmt: String,
    pub expert_dtype: String,
}

impl V41QuantConfig {
    fn validate(&self) -> Result<()> {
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
            [QUANT_BLOCK; 2]
        );
        pinned!(
            "quantization_config.scale_fmt",
            self.scale_fmt.as_str(),
            "ue8m0"
        );
        pinned!(
            "quantization_config.expert_dtype",
            self.expert_dtype.as_str(),
            "fp4"
        );
        Ok(())
    }
}

/// The multimodal wrapper's vision tower. **Not converted in v1** — all 266 tensors are
/// excluded by name in the census — but its identity is checked so a vision-only or trimmed
/// document cannot pass as the whole model, and its dimensions pin the exclusion's size.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f64,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<f64>,
}

impl VisionConfig {
    fn validate(&self) -> Result<()> {
        pinned!(
            "vision_config.model_type",
            self.model_type.as_str(),
            "deepseek_v41_vision"
        );
        pinned!(
            "vision_config.num_hidden_layers",
            self.num_hidden_layers,
            32
        );
        pinned!("vision_config.hidden_size", self.hidden_size, 1024);
        pinned!(
            "vision_config.num_attention_heads",
            self.num_attention_heads,
            16
        );
        pinned!(
            "vision_config.intermediate_size",
            self.intermediate_size,
            2816
        );
        pinned!("vision_config.patch_size", self.patch_size, 14);
        pinned!("vision_config.rope_theta", self.rope_theta, 10_000.0);
        pinned!("vision_config.downsample_ratio", self.downsample_ratio, 3);
        pinned!(
            "vision_config.max_image_tokens",
            self.max_image_tokens,
            1024
        );
        pinned!("vision_config.min_pixels", self.min_pixels, 295_936);
        ensure!(
            self.max_wh_ratio.is_none(),
            "vision_config.max_wh_ratio: expected None, got {:?}",
            self.max_wh_ratio
        );
        Ok(())
    }
}

/// The YaRN block. Required, and `rope_type` is checked — a wrong RoPE keeps every frequency
/// plausible while putting every token at the wrong position.
#[derive(Debug, Clone, Deserialize)]
pub struct V41RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub beta_fast: u32,
    pub beta_slow: u32,
    pub original_max_position_embeddings: usize,
}

/// The root wrapper: `DeepseekV41ForCausalLM` / `deepseek_v41`.
///
/// Every field is REQUIRED, and the two nested blocks are descended into rather than flattened
/// — which is why the root spellings, not the nested ones, are what the sniff accepts.
#[derive(Debug, Clone, Deserialize)]
pub struct V41Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub dtype: String,
    pub transformers_version: String,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub quantization_config: V41QuantConfig,
    pub text_config: V41TextConfig,
    pub vision_config: VisionConfig,
}

impl ArchConfig for V41Config {
    const ARCH: Arch = Arch::V41;

    /// Root identity, then the two nested blocks. Split so the refusal that fired says which
    /// LEVEL was wrong: `deepseek_v41_text` promoted to a document would pass serde and fail
    /// at the root `model_type`, while a vision-only file fails the same line.
    fn validate(&self) -> Result<()> {
        pinned!(
            "architectures",
            self.architectures.as_slice(),
            ["DeepseekV41ForCausalLM"]
        );
        pinned!("model_type", self.model_type.as_str(), "deepseek_v41");
        pinned!("dtype", self.dtype.as_str(), "bfloat16");
        pinned!(
            "transformers_version",
            self.transformers_version.as_str(),
            "5.6.0"
        );
        pinned!("bos_token_id", self.bos_token_id, 0);
        pinned!("eos_token_id", self.eos_token_id, 1);
        pinned!("pad_token_id", self.pad_token_id, 2);
        pinned!("image_token_id", self.image_token_id, 129_264);
        pinned!(
            "text_config.model_type",
            self.text_config.model_type.as_str(),
            "deepseek_v41_text"
        );
        self.quantization_config.validate()?;
        self.vision_config.validate()?;
        self.text_config.validate()
    }
}

impl V41Config {
    /// Load from the artifact's `manifest.json`, falling back to a bare `config.json` for a
    /// raw checkpoint. An inherent wrapper on [`crate::schema::load_config`] so the converter
    /// and its gates can spell `V41Config::load(dir)`.
    pub fn load(dir: &str) -> Result<Self> {
        crate::schema::load_config(dir)
    }

    pub fn text(&self) -> &V41TextConfig {
        &self.text_config
    }
}

/// `text_config`: the 40-layer text stack. Names are the checkpoint's own JSON keys verbatim,
/// so there is no `#[serde(rename)]` here and a schema drift cannot hide behind an alias.
#[derive(Debug, Clone, Deserialize)]
pub struct V41TextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Routed expert intermediate width (2304).
    pub moe_intermediate_size: usize,
    /// Transformer layers (40).
    pub num_hidden_layers: usize,
    /// Query heads (64).
    pub num_attention_heads: usize,
    /// Key/value heads (1).
    pub num_key_value_heads: usize,
    /// Per-head width (512).
    pub head_dim: usize,
    /// Rotary tail width (64).
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub hidden_act: String,
    pub swiglu_limit: f64,
    pub rms_norm_eps: f64,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub use_cache: bool,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rope_scaling: V41RopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub sliding_window: usize,
    /// 43 entries for 40 text layers plus the 3 DSpark draft blocks' tail. The first 40 are
    /// the live table; `2` pools by two, `1` by one, `0` is pure sliding-window.
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f64,
    /// The 4 layers whose compressed KV every consumer reads. V4 owned KV per layer; here 36
    /// of 40 layers consume another layer's cache, which is why this list is required.
    pub kv_source_layer_ids: Vec<usize>,
    /// The 8 layers that emit index keys — a different (larger) producer set than the KV
    /// one, so the two lists cannot be derived from each other.
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    /// The two layers carrying an Engram block. The tables themselves are derived by
    /// [`crate::engram`]; these four scalars are the inputs its generator reads.
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,
    /// The 3 DSpark draft layers. Excluded from v1 by owner scope, but their config is part
    /// of the document and a missing block is a different checkpoint.
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

impl V41TextConfig {
    /// Cross-field checks, grouped by the failure they guard. Each group is small enough for
    /// CodeScene and named for the fact it owns, rather than one 200-line body whose only
    /// structure is comment headings.
    fn validate(&self) -> Result<()> {
        pinned!(
            "text_config.model_type",
            self.model_type.as_str(),
            "deepseek_v41_text"
        );
        self.validate_dimensions()?;
        self.validate_attention()?;
        self.validate_moe()?;
        self.validate_layer_tables()?;
        self.validate_rope()?;
        self.validate_engram()?;
        self.validate_dspark()?;
        self.validate_named_settings()?;
        // Every f64 the kernels narrow to f32, in the f32 domain. 1e-20 is the value that
        // makes this mandatory: it is fine in f64 and still fine in f32, but a typo of 1e-50
        // would underflow to zero and silence every norm.
        check_pos(&[
            ("rms_norm_eps", self.rms_norm_eps),
            ("swiglu_limit", self.swiglu_limit),
            ("hc_eps", self.hc_eps),
        ])
    }

    /// The scalar dimensions that size buffers. Wrong here is a wrong SHAPE, which at least
    /// crashes; the arithmetic-only scalars are in `validate_named_settings`.
    fn validate_dimensions(&self) -> Result<()> {
        pinned!("vocab_size", self.vocab_size, 129_280);
        pinned!("hidden_size", self.hidden_size, 5_120);
        pinned!("moe_intermediate_size", self.moe_intermediate_size, 2_304);
        pinned!("num_hidden_layers", self.num_hidden_layers, 40);
        pinned!(
            "max_position_embeddings",
            self.max_position_embeddings,
            1_048_576
        );
        pinned!("sliding_window", self.sliding_window, 128);
        pinned!("hc_mult", self.hc_mult, 4);
        Ok(())
    }

    /// Shared-K=V MQA: ONE KV entry serving all heads, and a grouped low-rank output whose
    /// split must be exact or `wo_a` reshapes to the wrong stride.
    fn validate_attention(&self) -> Result<()> {
        pinned!("num_attention_heads", self.num_attention_heads, 64);
        pinned!("num_key_value_heads", self.num_key_value_heads, 1);
        pinned!("head_dim", self.head_dim, 512);
        pinned!("qk_rope_head_dim", self.qk_rope_head_dim, 64);
        pinned!("q_lora_rank", self.q_lora_rank, 1_280);
        pinned!("o_lora_rank", self.o_lora_rank, 1_024);
        pinned!("o_groups", self.o_groups, 8);
        ensure!(
            (self.num_attention_heads * self.head_dim).is_multiple_of(self.o_groups),
            "n_heads·head_dim ({}) not divisible by o_groups {}",
            self.num_attention_heads * self.head_dim,
            self.o_groups
        );
        pinned!("index_n_heads", self.index_n_heads, 32);
        pinned!("index_head_dim", self.index_head_dim, 128);
        pinned!("index_topk", self.index_topk, 512);
        Ok(())
    }

    /// Routed-expert counts. 384 routed FP4 experts, 6 per token, one resident fp8 shared
    /// expert — the count that differs from V4's 256 is what resizes the pool.
    fn validate_moe(&self) -> Result<()> {
        pinned!("n_routed_experts", self.n_routed_experts, 384);
        pinned!("n_shared_experts", self.n_shared_experts, 1);
        pinned!("num_experts_per_tok", self.num_experts_per_tok, 6);
        ensure!(
            self.num_experts_per_tok <= self.n_routed_experts,
            "num_experts_per_tok {} > n_routed_experts {}",
            self.num_experts_per_tok,
            self.n_routed_experts
        );
        Ok(())
    }

    /// The per-layer tables and the layer-id lists. `compress_ratios` is indexed by layer id,
    /// so its length and its tail are both load-bearing: 40 live entries and 3 DSpark ones.
    fn validate_layer_tables(&self) -> Result<()> {
        let ratios = &self.compress_ratios;
        ensure!(
            ratios.len() == 43,
            "compress_ratios has {} entries; the shipped document has 43 (40 text + 3 DSpark)",
            ratios.len()
        );
        ensure!(
            ratios[..2] == [0, 0],
            "compress_ratios[0..2] must be [0, 0]"
        );
        ensure!(
            ratios[2..20].iter().all(|&r| r == 2),
            "compress_ratios[2..20] must be all 2 (ratio-2 pooling)"
        );
        ensure!(
            ratios[20..40].iter().all(|&r| r == 1),
            "compress_ratios[20..40] must be all 1 (ratio-1 pooling)"
        );
        ensure!(
            ratios[40..] == [0, 0, 0],
            "compress_ratios[40..] must be the DSpark tail [0, 0, 0]"
        );
        pinned!(
            "kv_source_layer_ids",
            self.kv_source_layer_ids.as_slice(),
            [2, 8, 14, 20]
        );
        pinned!(
            "index_source_layer_ids",
            self.index_source_layer_ids.as_slice(),
            [2, 8, 14, 20, 24, 28, 32, 36]
        );
        ensure!(
            self.kv_source_layer_ids
                .iter()
                .chain(&self.index_source_layer_ids)
                .all(|&l| l < self.num_hidden_layers),
            "a KV/index source layer is >= num_hidden_layers {}",
            self.num_hidden_layers
        );
        pinned!(
            "candidate_source_layer_id",
            self.candidate_source_layer_id,
            20
        );
        pinned!("candidate_topk_blocks", self.candidate_topk_blocks, 2_048);
        pinned!("candidate_block_size", self.candidate_block_size, 8);
        Ok(())
    }

    /// Both thetas and YaRN. Ratio > 0 layers use `compress_rope_theta` with YaRN; ratio-0
    /// layers use the base theta with YaRN off, so both are live in one forward pass.
    fn validate_rope(&self) -> Result<()> {
        pinned!("rope_theta", self.rope_theta, 10_000.0);
        pinned!("compress_rope_theta", self.compress_rope_theta, 160_000.0);
        let scaling = &self.rope_scaling;
        pinned!("rope_scaling.rope_type", scaling.rope_type.as_str(), "yarn");
        pinned!("rope_scaling.factor", scaling.factor, 16.0);
        pinned!("rope_scaling.beta_fast", scaling.beta_fast, 32);
        pinned!("rope_scaling.beta_slow", scaling.beta_slow, 1);
        pinned!(
            "rope_scaling.original_max_position_embeddings",
            scaling.original_max_position_embeddings,
            65_536
        );
        Ok(())
    }

    /// The Engram scalars. They are pinned against the DERIVED layout in [`crate::engram`] as
    /// well as against literals: the primes' sums must equal the two row counts, so a config
    /// and a generator that disagreed would redden one of the two files, not both.
    fn validate_engram(&self) -> Result<()> {
        pinned!(
            "engram_layer_ids",
            self.engram_layer_ids.as_slice(),
            [1, 14]
        );
        pinned!(
            "engram_num_embeddings",
            self.engram_num_embeddings.as_slice(),
            crate::engram::NUM_EMBEDDINGS
        );
        pinned!(
            "engram_max_ngram_size",
            self.engram_max_ngram_size,
            crate::engram::MAX_NGRAM_SIZE
        );
        pinned!(
            "engram_vocab_size",
            self.engram_vocab_size,
            crate::engram::ENGRAM_VOCAB_SIZE
        );
        pinned!(
            "engram_n_heads",
            self.engram_n_heads,
            crate::engram::N_HEADS
        );
        pinned!(
            "engram_head_dim",
            self.engram_head_dim,
            crate::engram::HEAD_DIM
        );
        pinned!(
            "engram_pad_token_id",
            self.engram_pad_token_id,
            crate::engram::PAD_TOKEN_ID
        );
        pinned!(
            "engram_compressed_vocab_size",
            self.engram_compressed_vocab_size,
            crate::engram::COMPRESSED_VOCAB_SIZE
        );
        Ok(())
    }

    /// The DSpark draft block. Excluded from v1, but present in the document and required, so
    /// the exclusion can be asserted against a fully described head rather than an unknown.
    fn validate_dspark(&self) -> Result<()> {
        pinned!("num_nextn_predict_layers", self.num_nextn_predict_layers, 3);
        pinned!("dspark_block_size", self.dspark_block_size, 5);
        pinned!("dspark_noise_token_id", self.dspark_noise_token_id, 128_799);
        pinned!(
            "dspark_target_layer_ids",
            self.dspark_target_layer_ids.as_slice(),
            [37, 38, 39]
        );
        pinned!("dspark_markov_rank", self.dspark_markov_rank, 256);
        pinned!("dspark_n_routed_experts", self.dspark_n_routed_experts, 128);
        pinned!(
            "dspark_num_experts_per_tok",
            self.dspark_num_experts_per_tok,
            3
        );
        Ok(())
    }

    /// Scalars that change arithmetic without changing a shape: nothing downstream would
    /// refuse a wrong one, which is exactly why they are checked here.
    fn validate_named_settings(&self) -> Result<()> {
        pinned!("hidden_act", self.hidden_act.as_str(), "silu");
        pinned!("swiglu_limit", self.swiglu_limit, 10.0);
        pinned!("rms_norm_eps", self.rms_norm_eps, 1e-20);
        pinned!("attention_bias", self.attention_bias, false);
        pinned!("attention_dropout", self.attention_dropout, 0.0);
        pinned!("initializer_range", self.initializer_range, 0.02);
        pinned!("use_cache", self.use_cache, true);
        pinned!("tie_word_embeddings", self.tie_word_embeddings, false);
        pinned!("scoring_func", self.scoring_func.as_str(), "sqrtsoftplus");
        pinned!("topk_method", self.topk_method.as_str(), "noaux_tc");
        pinned!("norm_topk_prob", self.norm_topk_prob, true);
        pinned!("routed_scaling_factor", self.routed_scaling_factor, 1.5);
        pinned!("hc_sinkhorn_iters", self.hc_sinkhorn_iters, 20);
        pinned!("hc_eps", self.hc_eps, 1e-6);
        Ok(())
    }
}

#[cfg(test)]
mod v41_config_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::V41Config;
    use rivoli_core::hash::fnv1a;
    /// Vendored V4.1 reference config bytes (FNV-1a pinned).
    /// re-fetch that changed one byte cannot pass as the config this schema was written for.
    const SHIPPED: &[u8] = include_bytes!("../../../docs/measurement/v41-reference/config.json");
    const TOKENIZER_CONFIG: &[u8] =
        include_bytes!("../../../docs/measurement/v41-reference/tokenizer_config.json");
    const CHAT_TEMPLATE: &[u8] =
        include_bytes!("../../../docs/measurement/v41-reference/chat_template.jinja");

    /// `(file, bytes, length, FNV-1a 64)`. The hash is RECOMPUTED from the live bytes rather
    /// than trusted from a report — `inkling_pins.rs` records the scar of a hand-off that
    /// retyped a pin wrong while claiming it was not retyping.
    const PINS: [(&str, &[u8], usize, u64); 3] = [
        ("config.json", SHIPPED, 3_311, 0xebf4_1f16_270a_d7c8),
        (
            "tokenizer_config.json",
            TOKENIZER_CONFIG,
            801,
            0xf01a_034c_5fff_9734,
        ),
        (
            "chat_template.jinja",
            CHAT_TEMPLATE,
            16_722,
            0x3502_4167_2252_85ea,
        ),
    ];

    #[test]
    fn the_vendored_reference_files_match_their_pins() {
        assert_eq!(PINS.len(), 3, "reference files pinned");
        for (name, bytes, len, hash) in PINS {
            assert_eq!(bytes.len(), len, "{name}: length");
            assert_eq!(fnv1a(bytes), hash, "{name}: FNV-1a over the live bytes");
        }
    }

    #[test]
    fn the_shipped_config_parses_and_validates() {
        let text = std::str::from_utf8(SHIPPED).unwrap();
        let cfg: V41Config = crate::schema::parse_config(text).expect("shipped config parses");
        assert_eq!(cfg.architectures, ["DeepseekV41ForCausalLM"]);
        assert_eq!(cfg.pad_token_id, 2);
        assert_eq!(cfg.image_token_id, 129_264);
        assert_eq!(cfg.text_config.num_hidden_layers, 40);
        assert_eq!(
            cfg.text_config.engram_num_embeddings,
            [384_006_168, 384_016_682]
        );
        assert_eq!(cfg.text_config.rms_norm_eps, 1e-20);
        assert_eq!(cfg.quantization_config.weight_block_size, [32, 32]);
        assert_eq!(cfg.quantization_config.expert_dtype, "fp4");
    }

    /// Proof that `validate` is wired rather than decorative: a document that differs from
    /// the shipped one by a single engram layer id must be REFUSED by `parse_config`, not
    /// parsed into a `V41Config` whose Engram block is aimed at the wrong layer.
    #[test]
    fn a_mutated_engram_layer_id_is_refused() {
        let text = std::str::from_utf8(SHIPPED).unwrap();
        let mutated = text.replace(
            "\"engram_layer_ids\": [\n      1,\n      14\n    ]",
            "\"engram_layer_ids\": [\n      1,\n      15\n    ]",
        );
        assert_ne!(
            mutated, text,
            "the mutation must actually change the document"
        );
        let err = crate::schema::parse_config::<V41Config>(&mutated)
            .expect_err("a wrong engram_layer_ids must not validate");
        assert!(
            format!("{err:#}").contains("engram_layer_ids"),
            "the refusal must name the field, got: {err:#}"
        );
    }

    /// The nested spellings are asserted, never accepted: promoting `text_config` to a
    /// document changes the ROOT `model_type`, which `parse_config` refuses before serde
    /// sees a dimension.
    #[test]
    fn a_promoted_text_config_is_not_a_whole_model() {
        let nested =
            r#"{"model_type":"deepseek_v41_text","architectures":["DeepseekV41ForCausalLM"]}"#;
        let err = crate::schema::parse_config::<V41Config>(nested)
            .expect_err("a promoted text half must not parse as the whole model");
        assert!(
            format!("{err:#}").contains("deepseek_v41_text"),
            "the refusal must quote the nested spelling, got: {err:#}"
        );
    }
}
