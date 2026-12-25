//! The vendored tiny snapshots and goldens, read as one sparse layer and the rows it is given.

use super::golden_read::{GoldenSet, float, ints, read_member};
use super::reference::{Layer, Mat, rms_norm};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_core::legality::Arch;
use rivoli_core::num::{bf16_to_f32, e4m3_to_f32};
use serde_json::Value;

const ORACLES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../oracles/tests");
/// The prefill's rows; [`STEPS`] one-row decode steps follow it.
pub const PROMPT: usize = 23;
pub const STEPS: usize = 6;
pub const ROWS: usize = PROMPT + STEPS;

/// Every sparse layer of the vendored cells whose output rows a golden holds.
pub const CASES: [(&str, usize); 5] = [
    ("bf16-1", 1),
    ("bf16-1", 3),
    ("bf16-2", 1),
    ("bf16-2", 3),
    ("fp8-1", 1),
];

/// One case: the layer, its input rows, and the golden they came from.
pub struct Case {
    pub name: String,
    pub layer: Layer,
    /// `[ROWS][hidden]`, what the layer's attention read in the reference's run.
    pub x: Vec<Vec<f64>>,
    golden: GoldenSet,
    at: usize,
}

pub fn cases() -> Vec<Case> {
    CASES
        .iter()
        .map(|&(cell, at)| Case::open(cell, at))
        .collect()
}

/// `families[family][column]` of the anchor's tolerance table.
pub fn table(family: &str, column: &str) -> f32 {
    let path = format!("{ORACLES}/glm53-flash-anchor-tolerance.json");
    let table: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    table["families"][family][column].as_f64().unwrap() as f32
}

/// The snapshot's tensors under one layer's prefix, widened.
struct Weights<'a> {
    st: &'a Safetensors,
    layer: String,
}

impl Weights<'_> {
    fn mat(&self, name: &str) -> Mat {
        let name = format!("{}{name}", self.layer);
        let (bytes, dtype, shape) = self.st.raw(&name).unwrap();
        let v: Vec<f32> = match dtype {
            Dtype::Bf16 => {
                let word = |b: &[u8; 2]| bf16_to_f32(u16::from_le_bytes(*b));
                bytes.as_chunks().0.iter().map(word).collect()
            }
            Dtype::F32 => {
                let word = |b: &[u8; 4]| f32::from_le_bytes(*b);
                bytes.as_chunks().0.iter().map(word).collect()
            }
            Dtype::F8E4M3 => {
                let scale = self.st.raw(&format!("{name}_scale_inv")).unwrap().0;
                let [scale] = scale.as_chunks().0 else {
                    panic!("{name} is more than one scale tile")
                };
                let scale = f32::from_le_bytes(*scale);
                bytes.iter().map(|&b| e4m3_to_f32(b) * scale).collect()
            }
            other => panic!("{name} is {other:?}"),
        };
        let i = *shape.last().unwrap();
        Mat {
            o: v.len() / i,
            i,
            v: v.into_iter().map(f64::from).collect(),
        }
    }

    fn attention(&self, text: &Value) -> Layer {
        let size = |key: &str| text[key].as_u64().unwrap() as usize;
        let at = |name: &str| self.mat(&format!("self_attn.{name}"));
        let index = |name: &str| at(&format!("indexer.{name}"));
        Layer {
            heads: size("num_attention_heads"),
            head_dim: size("qk_head_dim"),
            budget: size("index_topk") / size("index_kpool"),
            eps: text["rms_norm_eps"].as_f64().unwrap(),
            q_a: at("q_a_proj.weight"),
            q_norm: at("q_a_layernorm.weight").v,
            q_b: at("q_b_proj.weight"),
            kv_a: at("kv_a_proj_with_mqa.weight"),
            kv_norm: at("kv_a_layernorm.weight").v,
            kv_b: at("kv_b_proj.weight"),
            out: at("o_proj.weight"),
            key: index("wk.weight"),
            gate: index("index_kpool_compress_gate"),
            head_weights: index("weights_proj.weight"),
            index_q: index("wq_b.weight"),
            key_norm: [index("k_norm.weight").v, index("k_norm.bias").v],
            place: index("index_kpool_compress_ape"),
        }
    }

    /// The layer's normed attention input from the residual streams before it.
    fn attn_in(&self, streams: &[f32], text: &Value) -> Vec<f64> {
        let eps = |key: &str| text[key].as_f64().unwrap();
        let flat: Vec<f64> = streams.iter().map(|&x| x.into()).collect();
        let normed = rms_norm(&flat, &vec![1.0; flat.len()], eps("rms_norm_eps"));
        let mix = self.mat("hc_attn_fn").mul(&normed);
        let (base, scale) = (self.mat("hc_attn_base").v, self.mat("hc_attn_scale").v[0]);
        let norm = self.mat("input_layernorm.weight").v;
        let mut collapsed = vec![0.0; norm.len()];
        for (i, stream) in flat.chunks_exact(norm.len()).enumerate() {
            let pre = 1.0 / (1.0 + (-(mix[i] * scale + base[i])).exp()) + eps("hc_eps");
            collapsed
                .iter_mut()
                .zip(stream)
                .for_each(|(c, x)| *c += pre * x);
        }
        rms_norm(&collapsed, &norm, eps("rms_norm_eps"))
    }
}

/// The golden's runs in sequence order.
fn runs() -> impl Iterator<Item = String> {
    std::iter::once("prefill".into()).chain((0..STEPS).map(|i| format!("decode{i}")))
}

impl Case {
    fn open(cell: &str, at: usize) -> Self {
        let dir = format!("{ORACLES}/glm53-flash-tiny/{cell}");
        let st = Safetensors::open_indexed(&dir, |_| true).unwrap();
        let config: Value =
            serde_json::from_slice(&std::fs::read(format!("{dir}/config.json")).unwrap()).unwrap();
        let text = &config["text_config"];
        let bytes = std::fs::read(format!("{ORACLES}/glm53-flash-anchor-{cell}.bin")).unwrap();
        let golden = read_member(Arch::Glm5Next, &bytes).unwrap();
        let w = Weights {
            st: &st,
            layer: format!("model.language_model.layers.{at}."),
        };
        let streams = |run: String| {
            let (shape, v) = float(&golden, &format!("{run}.layers.{}.layer_out", at - 1));
            v.chunks_exact(shape[1] * shape[2])
                .map(|row| w.attn_in(row, text))
                .collect::<Vec<_>>()
        };
        let x: Vec<_> = runs().flat_map(streams).collect();
        assert_eq!(x.len(), ROWS);
        Self {
            name: format!("{cell} layer {at}"),
            layer: w.attention(text),
            x,
            golden,
            at,
        }
    }

    fn tap(&self, run: &str, tap: &str) -> String {
        format!("{run}.layers.{}.{tap}", self.at)
    }

    /// A float tap over all the rows, where every run of the golden has it.
    pub fn rows_of(&self, tap: &str) -> Option<Vec<f32>> {
        let names: Vec<String> = runs().map(|run| self.tap(&run, tap)).collect();
        let held = |name: &String| self.golden.floats.iter().any(|(n, _, _)| n == name);
        names.iter().all(held).then(|| {
            names
                .iter()
                .flat_map(|n| float(&self.golden, n).1.to_vec())
                .collect()
        })
    }

    /// The block keys after the prefill, where the golden has them.
    pub fn prefill_keys(&self) -> Option<Vec<f32>> {
        let name = self.tap("prefill", "indexer.keys");
        let held = self.golden.floats.iter().any(|(n, _, _)| *n == name);
        held.then(|| float(&self.golden, &name).1.to_vec())
    }

    /// The tokens each row attended.
    pub fn selected(&self) -> Vec<Vec<usize>> {
        let width = self.layer.budget * 4 + 3;
        let row = |r: &[i64]| r.iter().filter(|&&t| t >= 0).map(|&t| t as usize).collect();
        let of = |run: String| {
            let v = ints(&self.golden, &self.tap(&run, "indexer.selected"));
            v.chunks_exact(width).map(row).collect::<Vec<_>>()
        };
        runs().flat_map(of).collect()
    }
}
