//! A layer's resident weights, placed from the upstream snapshot by their upstream names.
//!
//! Matrices that read one activation are placed back to back and named as one, so one launch
//! computes them all. A bf16 vector is widened to the f32 its kernel reads.

use super::geometry::{Dims, FP8_BLOCK, SparseGeom};
use crate::kda::KdaWeights;
use crate::resident::{
    Bf16Weight, Fp8Mlp, Fp8Source, Fp8Weight, HyperConn, place_bf16, place_f32, place_fp8,
};
use crate::v4::f4_pin::{place_hc, read_bias};
use anyhow::{Result, ensure};
use rivoli_artifact::format::Dtype;
use rivoli_artifact::glm53_config::Glm53TextConfig;

/// The decoder's names all start here.
const TRUNK: &str = "model.language_model.";

/// One linear-attention layer.
pub struct LinearPin {
    /// `[q | k | v | b]`, `[3 · channels + heads][hidden]`.
    pub qkvb: Bf16Weight,
    /// The forget gate's low-rank pair, down then up.
    pub forget: [Bf16Weight; 2],
    /// The output gate's.
    pub gate: [Bf16Weight; 2],
    pub out: Bf16Weight,
    pub chain: KdaWeights,
}

/// One sparse-attention layer.
pub struct SparsePin {
    pub q_a: Fp8Weight,
    pub q_norm: *const f32,
    pub q_b: Fp8Weight,
    pub kv_a: Fp8Weight,
    pub kv_norm: *const f32,
    /// The key half of `kv_b` transposed per head, `[heads][kv_rank][head_dim]`: it takes a head's
    /// q into the latent space, where the cached rows are.
    pub absorb: Bf16Weight,
    /// The value half, `[heads][head_dim][kv_rank]`: it takes a head's attended latent to v.
    pub value: Bf16Weight,
    pub out: Fp8Weight,
    pub index: IndexPin,
}

/// The block index of a sparse layer.
pub struct IndexPin {
    /// `[key | pooling gate | head weight]`, `[2 · head_dim + heads][hidden]`.
    pub kgw: Bf16Weight,
    /// `[heads · head_dim][q_rank]`.
    pub q: Bf16Weight,
    /// The key's layernorm, `[head_dim]` each.
    pub norm: [*const f32; 2],
    /// Added to the pooling gate by place in the block, `[group][head_dim]`.
    pub place: *const f32,
}

/// The routed mixture's resident part.
pub struct MoePin {
    /// `[experts][hidden]`.
    pub router: Bf16Weight,
    /// Host-side: it moves the choice only.
    pub bias: Vec<f32>,
    pub shared: Fp8Mlp,
}

pub enum AttnPin {
    Linear(LinearPin),
    Sparse(SparsePin),
}

pub enum FfnPin {
    Dense(Fp8Mlp),
    Moe(MoePin),
}

/// One decoder layer.
pub struct LayerPin {
    pub attn: AttnPin,
    pub ffn: FfnPin,
    /// The stream mixing before attention, then before the mlp.
    pub mix: [HyperConn; 2],
    /// Each half's input norm, `[hidden]`.
    pub norm: [*const f32; 2],
}

impl LayerPin {
    pub fn place(
        src: &mut Fp8Source<'_>,
        cfg: &Glm53TextConfig,
        d: &Dims,
        l: usize,
    ) -> Result<Self> {
        let base = format!("{TRUNK}layers.{l}.");
        let attn = if cfg.is_sparse_attention(l) {
            AttnPin::Sparse(SparsePin::place(src, &base, &d.sparse)?)
        } else {
            AttnPin::Linear(LinearPin::place(src, &base)?)
        };
        let ffn = if cfg.is_moe(l) {
            FfnPin::Moe(MoePin::place(src, &base, d.moe.experts)?)
        } else {
            FfnPin::Dense(place_mlp(src, &format!("{base}mlp"))?)
        };
        let mut mix = |half: &str| place_hc(src.tier, src.st, &format!("{base}hc_{half}"));
        let mix = [mix("attn")?, mix("ffn")?];
        let mut norm = |n: &str| place_f32(src.tier, src.st, &format!("{base}{n}.weight"));
        let norm = [norm("input_layernorm")?, norm("post_attention_layernorm")?];
        Ok(Self {
            attn,
            ffn,
            mix,
            norm,
        })
    }
}

/// `{base}.{gate,up,down}_proj`.
fn place_mlp(src: &mut Fp8Source<'_>, base: &str) -> Result<Fp8Mlp> {
    let mut one = |p: &str| place_fp8(src.tier, src.st, &format!("{base}.{p}_proj"), FP8_BLOCK);
    Ok(Fp8Mlp {
        gate: one("gate")?,
        up: one("up")?,
        down: one("down")?,
    })
}

/// `parts` under `base` as one weight.
fn place_stacked(src: &mut Fp8Source<'_>, base: &str, parts: &[&str]) -> Result<Bf16Weight> {
    let placed: Result<Vec<_>> = parts
        .iter()
        .map(|p| place_bf16(src.tier, src.st, &format!("{base}{p}")))
        .collect();
    Bf16Weight::stacked(&placed?)
}

impl LinearPin {
    fn place(src: &mut Fp8Source<'_>, layer: &str) -> Result<Self> {
        let base = format!("{layer}self_attn.");
        let qkvb = ["q_proj", "k_proj", "v_proj", "b_proj"].map(|p| format!("{p}.weight"));
        let qkvb = place_stacked(src, &base, &qkvb.each_ref().map(String::as_str))?;
        let mut wide = |n: &str| place_bf16(src.tier, src.st, &format!("{base}{n}.weight"));
        let forget = [wide("f_a_proj")?, wide("f_b_proj")?];
        let gate = [wide("g_a_proj")?, wide("g_b_proj")?];
        let out = wide("o_proj")?;
        let mut f32s = |n: &str| place_f32(src.tier, src.st, &format!("{base}{n}"));
        let chain = KdaWeights {
            conv: [
                f32s("q_conv1d.weight")?,
                f32s("k_conv1d.weight")?,
                f32s("v_conv1d.weight")?,
            ],
            a_log: f32s("A_log")?,
            dt_bias: f32s("dt_bias")?,
            norm: f32s("o_norm.weight")?,
        };
        Ok(Self {
            qkvb,
            forget,
            gate,
            out,
            chain,
        })
    }
}

impl SparsePin {
    fn place(src: &mut Fp8Source<'_>, layer: &str, g: &SparseGeom) -> Result<Self> {
        let base = format!("{layer}self_attn.");
        let mut fp8 = |n: &str| place_fp8(src.tier, src.st, &format!("{base}{n}"), FP8_BLOCK);
        let (q_a, q_b) = (fp8("q_a_proj")?, fp8("q_b_proj")?);
        let (kv_a, out) = (fp8("kv_a_proj_with_mqa")?, fp8("o_proj")?);
        let mut norm = |n: &str| place_f32(src.tier, src.st, &format!("{base}{n}.weight"));
        let (q_norm, kv_norm) = (norm("q_a_layernorm")?, norm("kv_a_layernorm")?);
        let [absorb, value] = place_kv_b(src, &format!("{base}kv_b_proj.weight"), g)?;
        Ok(Self {
            q_a,
            q_norm,
            q_b,
            kv_a,
            kv_norm,
            absorb,
            value,
            out,
            index: IndexPin::place(src, &format!("{base}indexer."))?,
        })
    }
}

/// `kv_b`, `[heads · 2 head_dim][kv_rank]` with a head's key rows before its value rows, split
/// into the two matrices [`SparsePin`] runs.
fn place_kv_b(src: &mut Fp8Source<'_>, name: &str, g: &SparseGeom) -> Result<[Bf16Weight; 2]> {
    let (bytes, shape) = src.st.typed(name, Dtype::Bf16)?;
    let (channels, rank) = (g.channels(), g.kv_rank);
    ensure!(
        shape == [2 * channels, rank],
        "{name} is {shape:?}, not [{}, {rank}]",
        2 * channels
    );
    let (absorb, value) = split_kv_b(bytes, g);
    let mut place = |bytes: &[u8], o_dim, i_dim| -> Result<Bf16Weight> {
        Ok(Bf16Weight {
            packed: src.tier.place(bytes)? as *const u16,
            o_dim,
            i_dim,
        })
    };
    Ok([
        place(&absorb, g.heads * rank, g.head_dim)?,
        place(&value, channels, rank)?,
    ])
}

/// The key half transposed per head, and the value half as stored; two bytes an element.
fn split_kv_b(bytes: &[u8], g: &SparseGeom) -> (Vec<u8>, Vec<u8>) {
    let (row, half) = (2 * g.kv_rank, 2 * g.kv_rank * g.head_dim);
    let mut absorb = Vec::with_capacity(bytes.len() / 2);
    let mut value = Vec::with_capacity(bytes.len() / 2);
    for head in bytes.chunks_exact(2 * half) {
        let (k, v) = head.split_at(half);
        for i in (0..row).step_by(2) {
            for key in k.chunks_exact(row) {
                absorb.extend_from_slice(&key[i..i + 2]);
            }
        }
        value.extend_from_slice(v);
    }
    (absorb, value)
}

impl IndexPin {
    fn place(src: &mut Fp8Source<'_>, base: &str) -> Result<Self> {
        let kgw = ["wk.weight", "index_kpool_compress_gate", "weights_proj.weight"];
        let kgw = place_stacked(src, base, &kgw)?;
        let q = place_bf16(src.tier, src.st, &format!("{base}wq_b.weight"))?;
        let mut f32s = |n: &str| place_f32(src.tier, src.st, &format!("{base}{n}"));
        Ok(Self {
            kgw,
            q,
            norm: [f32s("k_norm.weight")?, f32s("k_norm.bias")?],
            place: f32s("index_kpool_compress_ape")?,
        })
    }
}

impl MoePin {
    fn place(src: &mut Fp8Source<'_>, layer: &str, experts: usize) -> Result<Self> {
        let base = format!("{layer}mlp.");
        let router = place_bf16(src.tier, src.st, &format!("{base}gate.weight"))?;
        let bias = read_bias(
            src.st,
            &format!("{base}gate.e_score_correction_bias"),
            experts,
        )?;
        ensure!(
            router.o_dim == experts,
            "{base}gate scores {} experts, not {experts}",
            router.o_dim
        );
        Ok(Self {
            router,
            bias,
            shared: place_mlp(src, &format!("{base}shared_experts"))?,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
mod tests {
    use super::*;
    use crate::block_index::{BlockIndexShape, BlockRule};

    /// Two heads of two keys and two values over a latent of three, every element its own index.
    #[test]
    fn a_heads_keys_are_transposed_and_its_values_are_not() {
        let rule = BlockRule {
            group: 4,
            budget: 1,
            max_ctx: 4,
        };
        let index = BlockIndexShape {
            rule,
            heads: 1,
            head_dim: 1,
            raw_width: 2,
            score_scale: 1.0,
            tile_rows: 1,
        };
        let g = SparseGeom {
            heads: 2,
            head_dim: 2,
            q_rank: 1,
            kv_rank: 3,
            index,
        };
        let bytes: Vec<u8> = (0..24u16).flat_map(u16::to_le_bytes).collect();
        let (absorb, value) = split_kv_b(&bytes, &g);
        let words = |b: Vec<u8>| -> Vec<u16> {
            let word = |w: &[u8]| u16::from_le_bytes(w.try_into().unwrap());
            b.chunks_exact(2).map(word).collect()
        };
        assert_eq!(words(absorb), [0, 3, 1, 4, 2, 5, 12, 15, 13, 16, 14, 17]);
        assert_eq!(words(value), [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23]);
    }
}
