//! GLM-5.3-Flash's name census: every text tensor its config implies, with dtype and shape,
//! confronted both ways with a checkpoint's shard headers.
//!
//! The expectation is GENERATED from [`Glm53TextConfig`]; the vendored `tensor-families.tsv`,
//! derived from the headers, is the independent statement `tests/glm53_names.rs` holds the
//! generator to. Vision is excluded by the TSV's named families, never by a prefix.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};

use super::{COL_PATTERN, COL_STATUS, COLS, Tsv, qwen::collapse};
use crate::format::Dtype;
use crate::format::tensors::ensure_same_names;
use crate::glm53_config::Glm53TextConfig;
use crate::quant::FP8_BLOCK;

/// The vendored census. 8 columns, the qwen contract.
pub const FAMILIES: Tsv = Tsv::new(
    "docs/measurement/glm53-flash-reference/tensor-families.tsv",
    include_str!("../../../../docs/measurement/glm53-flash-reference/tensor-families.tsv"),
);

/// The `status` of a family the text artifact never carries.
pub const STATUS_VISION: &str = "EXCLUDED-v1-VISION";

const TEXT_ROOT: &str = "model.language_model";

/// Name to (dtype, shape), one entry per tensor.
pub type Shapes = BTreeMap<String, (Dtype, Vec<usize>)>;

/// Every text tensor `cfg` implies, the MTP layers included.
pub fn expected(cfg: &Glm53TextConfig) -> Shapes {
    let mut names = Names(Shapes::new());
    let hidden = cfg.hidden_size;
    let embedding = [cfg.vocab_size, hidden];
    names.bf16("lm_head.weight", &embedding);
    names.bf16(&format!("{TEXT_ROOT}.embed_tokens.weight"), &embedding);
    names.bf16(&format!("{TEXT_ROOT}.norm.weight"), &[hidden]);
    for layer in 0..cfg.stored_layers() {
        names.layer(cfg, layer);
    }
    names.0
}

struct Names(Shapes);

impl Names {
    fn add(&mut self, name: &str, dtype: Dtype, shape: &[usize]) {
        self.0.insert(name.to_owned(), (dtype, shape.to_vec()));
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) {
        self.add(name, Dtype::Bf16, shape);
    }

    fn f32(&mut self, name: &str, shape: &[usize]) {
        self.add(name, Dtype::F32, shape);
    }

    /// An FP8 linear `[out, in]`: its weight and its per-tile inverse scales.
    fn fp8(&mut self, stem: &str, [out, input]: [usize; 2]) {
        self.add(&format!("{stem}.weight"), Dtype::F8E4M3, &[out, input]);
        let grid = [out.div_ceil(FP8_BLOCK), input.div_ceil(FP8_BLOCK)];
        self.f32(&format!("{stem}.weight_scale_inv"), &grid);
    }

    /// A gated MLP of width `inner`, as the dense layers and every expert ship it.
    fn gated_mlp(&mut self, stem: &str, hidden: usize, inner: usize) {
        self.fp8(&format!("{stem}.gate_proj"), [inner, hidden]);
        self.fp8(&format!("{stem}.up_proj"), [inner, hidden]);
        self.fp8(&format!("{stem}.down_proj"), [hidden, inner]);
    }

    fn layer(&mut self, cfg: &Glm53TextConfig, layer: usize) {
        let at = format!("{TEXT_ROOT}.layers.{layer}");
        let hidden = cfg.hidden_size;
        self.bf16(&format!("{at}.input_layernorm.weight"), &[hidden]);
        self.bf16(&format!("{at}.post_attention_layernorm.weight"), &[hidden]);
        if cfg.is_sparse_attention(layer) {
            self.sparse_attention(cfg, &format!("{at}.self_attn"));
            self.indexer(cfg, &format!("{at}.self_attn.indexer"));
        } else {
            self.linear_attention(cfg, &format!("{at}.self_attn"));
        }
        if cfg.is_moe(layer) {
            self.moe(cfg, &format!("{at}.mlp"));
        } else {
            self.gated_mlp(&format!("{at}.mlp"), hidden, cfg.intermediate_size);
        }
        if layer < cfg.num_hidden_layers {
            self.hyper_connection(cfg, &format!("{at}.hc_attn"));
            self.hyper_connection(cfg, &format!("{at}.hc_ffn"));
        } else {
            self.mtp_head(hidden, &at);
        }
    }

    fn linear_attention(&mut self, cfg: &Glm53TextConfig, at: &str) {
        let kda = &cfg.linear_attn_config;
        let (hidden, head) = (cfg.hidden_size, kda.head_dim);
        let qkv = kda.num_heads * head;
        for side in ["q", "k", "v"] {
            self.bf16(&format!("{at}.{side}_proj.weight"), &[qkv, hidden]);
            let taps = [qkv, 1, kda.short_conv_kernel_size];
            self.bf16(&format!("{at}.{side}_conv1d.weight"), &taps);
        }
        for gate in ["f", "g"] {
            self.bf16(&format!("{at}.{gate}_a_proj.weight"), &[head, hidden]);
            self.bf16(&format!("{at}.{gate}_b_proj.weight"), &[qkv, head]);
        }
        self.f32(&format!("{at}.dt_bias"), &[qkv]);
        self.f32(&format!("{at}.A_log"), &[kda.num_heads]);
        self.bf16(&format!("{at}.b_proj.weight"), &[kda.num_heads, hidden]);
        self.bf16(&format!("{at}.o_norm.weight"), &[head]);
        self.bf16(&format!("{at}.o_proj.weight"), &[hidden, qkv]);
    }

    fn sparse_attention(&mut self, cfg: &Glm53TextConfig, at: &str) {
        let (hidden, heads) = (cfg.hidden_size, cfg.num_attention_heads);
        let (q_rank, kv_rank) = (cfg.q_lora_rank, cfg.kv_lora_rank);
        self.fp8(&format!("{at}.q_a_proj"), [q_rank, hidden]);
        self.bf16(&format!("{at}.q_a_layernorm.weight"), &[q_rank]);
        self.fp8(&format!("{at}.q_b_proj"), [heads * cfg.qk_head_dim, q_rank]);
        let kv_a = [kv_rank + cfg.qk_rope_head_dim, hidden];
        self.fp8(&format!("{at}.kv_a_proj_with_mqa"), kv_a);
        self.bf16(&format!("{at}.kv_a_layernorm.weight"), &[kv_rank]);
        let kv_b = [heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), kv_rank];
        self.bf16(&format!("{at}.kv_b_proj.weight"), &kv_b);
        self.fp8(&format!("{at}.o_proj"), [hidden, heads * cfg.v_head_dim]);
    }

    fn indexer(&mut self, cfg: &Glm53TextConfig, at: &str) {
        let (hidden, head) = (cfg.hidden_size, cfg.index_head_dim);
        let queries = [cfg.index_n_heads * head, cfg.q_lora_rank];
        self.bf16(&format!("{at}.wq_b.weight"), &queries);
        self.bf16(&format!("{at}.wk.weight"), &[head, hidden]);
        self.bf16(&format!("{at}.k_norm.weight"), &[head]);
        self.bf16(&format!("{at}.k_norm.bias"), &[head]);
        let heads = [cfg.index_n_heads, hidden];
        self.bf16(&format!("{at}.weights_proj.weight"), &heads);
        let ape = [cfg.index_kpool, head];
        self.bf16(&format!("{at}.index_kpool_compress_ape"), &ape);
        self.bf16(&format!("{at}.index_kpool_compress_gate"), &[head, hidden]);
    }

    fn moe(&mut self, cfg: &Glm53TextConfig, at: &str) {
        let (hidden, inner) = (cfg.hidden_size, cfg.moe_intermediate_size);
        let experts = cfg.n_routed_experts;
        self.bf16(&format!("{at}.gate.weight"), &[experts, hidden]);
        self.f32(&format!("{at}.gate.e_score_correction_bias"), &[experts]);
        self.gated_mlp(&format!("{at}.shared_experts"), hidden, inner);
        for expert in 0..experts {
            self.gated_mlp(&format!("{at}.experts.{expert}"), hidden, inner);
        }
    }

    /// One sublayer's mixing weights: `(2 + m) * m` rows over the `m` concatenated streams.
    fn hyper_connection(&mut self, cfg: &Glm53TextConfig, stem: &str) {
        let streams = cfg.hc_mult;
        let rows = (2 + streams) * streams;
        let mix = [rows, streams * cfg.hidden_size];
        self.bf16(&format!("{stem}_fn"), &mix);
        self.f32(&format!("{stem}_base"), &[rows]);
        self.f32(&format!("{stem}_scale"), &[3]);
    }

    fn mtp_head(&mut self, hidden: usize, at: &str) {
        self.bf16(&format!("{at}.eh_proj.weight"), &[hidden, 2 * hidden]);
        for norm in ["enorm", "hnorm", "shared_head.norm"] {
            self.bf16(&format!("{at}.{norm}.weight"), &[hidden]);
        }
    }
}

/// What one confrontation examined.
#[derive(Debug, PartialEq, Eq)]
pub struct Summary {
    pub text: usize,
    pub vision: usize,
}

/// The vision tower's name families, as the TSV lists them.
fn vision_families() -> Result<BTreeSet<String>> {
    let rows = FAMILIES.rows(COLS)?;
    let mut families = BTreeSet::new();
    for row in rows {
        if row.str_at(COL_STATUS)? == STATUS_VISION {
            families.insert(row.str_at(COL_PATTERN)?.to_owned());
        }
    }
    Ok(families)
}

/// Confront a checkpoint's header entries with what `cfg` implies: a name too few, one too
/// many, one listed twice, or one with another dtype or shape is each refused by name.
pub fn confront<'a>(
    cfg: &Glm53TextConfig,
    headers: impl IntoIterator<Item = (&'a str, Dtype, &'a [usize])>,
) -> Result<Summary> {
    let vision_families = vision_families()?;
    let want = expected(cfg);
    let mut have = BTreeSet::new();
    let mut vision = 0;
    for (name, dtype, shape) in headers {
        if vision_families.contains(&collapse(name).0) {
            vision += 1;
            continue;
        }
        ensure!(have.insert(name), "{name} is listed twice");
        if let Some((want_dtype, want_shape)) = want.get(name) {
            ensure!(
                (dtype, shape) == (*want_dtype, want_shape.as_slice()),
                "{name} is {dtype:?} {shape:?} where the config implies {want_dtype:?} \
                 {want_shape:?}"
            );
        }
    }
    let wanted = want.keys().map(String::as_str).collect();
    ensure_same_names("GLM-5.3-Flash text tensors", &have, &wanted)?;
    Ok(Summary {
        text: have.len(),
        vision,
    })
}
