//! The synthesized Qwen source tree and the vendored pins a converter gate is built over.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use crate::common;
use rivoli_artifact::census::qwen::{Census, Family};
use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};
use rivoli_artifact::schema::parse_config;
use std::path::{Path, PathBuf};

/// The vendored config — the same 71 KB `schema.rs` and `qwen_names.rs` pin by hash.
const CONFIG: &str = include_str!("../../../../docs/measurement/qwen-reference/config.json");

/// One shard name for the synthesized index. It does not exist on disk, and that is the point:
/// every run in `qwen_convert.rs` stops when the converter tries to open it, which is the step
/// AFTER every census check.
pub const SHARD: &str = "model-00001-of-00001.safetensors";

/// The vendored census and the vendored config, as one value — they are always wanted together
/// here.
pub fn pinned() -> (QwenConfig, Census) {
    (
        parse_config(CONFIG).expect("the shipped config must load and validate"),
        Census::load().expect("the vendored qwen census must parse"),
    )
}

// ------------------------------------------------------------------------------------------
// The synthesized index: 152,089 names from the census, no weights.
// ------------------------------------------------------------------------------------------

/// The legal `{L}` values for one pattern, from the CONFIG.
fn layer_domain(t: &QwenTextConfig, pattern: &str) -> Vec<usize> {
    if pattern.starts_with("mtp.") {
        return (0..t.mtp_num_hidden_layers).collect();
    }
    if pattern.contains(".linear_attn.") {
        return (0..t.n_layers)
            .filter(|&l| !t.layer_is_sparse_attention(l).unwrap())
            .collect();
    }
    if pattern.contains(".self_attn.") {
        return (0..t.n_layers)
            .filter(|&l| t.layer_is_sparse_attention(l).unwrap())
            .collect();
    }
    if pattern.contains(".ple.") {
        return vec![t.ple_host_layer().unwrap()];
    }
    (0..t.n_layers).collect()
}

/// One family's real tensor names, expanded from its pattern. **The expansion self-checks against
/// the census's own count**, which is what makes it a fixture rather than a guess: `{L}` x `{E}`
/// over 48 layers and 512 experts must come out at exactly 24,576, and a wrong layer domain (a
/// `self_attn` family expanded over all 48) fails immediately.
fn expand(t: &QwenTextConfig, f: &Family) -> Vec<String> {
    let mut names = vec![f.pattern.clone()];
    for (ph, domain) in [
        ("{L}", layer_domain(t, &f.pattern)),
        ("{E}", (0..t.num_experts).collect()),
        ("{S}", (0..t.split_ngram_parts).collect()),
        // Vision block depth: `vision_config` is deliberately unbound by this port's schema, so
        // the count comes from the census row that is excluded anyway.
        ("{B}", (0..usize::try_from(f.count).unwrap()).collect()),
    ] {
        if !f.pattern.contains(ph) {
            continue;
        }
        names = names
            .iter()
            .flat_map(|n| {
                domain
                    .iter()
                    .map(move |i| n.replacen(ph, &i.to_string(), 1))
            })
            .collect();
    }
    assert_eq!(
        names.len() as u64,
        f.count,
        "{}: the expansion must reproduce the census's own count",
        f.pattern
    );
    names
}

/// Every name the pinned revision's index declares, in census order.
fn all_names(t: &QwenTextConfig, c: &Census) -> Vec<String> {
    c.families().iter().flat_map(|f| expand(t, f)).collect()
}

/// A source directory the converter can get all the way through — minus the weights.
///
/// `mutate` gets the index document before it is written, which is how each plant in
/// `qwen_convert.rs` is planted: one edge of the census closure at a time.
pub fn source(tag: &str, mutate: impl Fn(&mut serde_json::Value)) -> (PathBuf, PathBuf, PathBuf) {
    let (root, src, out) = common::scratch_src_out(tag);
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::create_dir_all(&out).expect("create out");
    std::fs::write(src.join("config.json"), CONFIG).expect("write config");
    let template = "{%- for m in messages %}{{ m.content }}{%- endfor %}";
    common::write_aux(
        &src,
        &[
            ("tokenizer.json", r#"{"model":{"type":"BPE"}}"#),
            (
                "tokenizer_config.json",
                &serde_json::json!({
                    "tokenizer_class": "Qwen2Tokenizer",
                    "chat_template": template,
                })
                .to_string(),
            ),
            (
                "generation_config.json",
                r#"{"eos_token_id":[248046,248044]}"#,
            ),
            // A trailing newline on the file home and none on the embedded copy is a DELIBERATE
            // superset, not a photograph of the source: track D measured the two homes exactly
            // byte-identical (8,952 B, neither carrying a trailing newline), so a fixture that
            // differs by exactly what the converter trims exercises the trim as well as the
            // comparison, and the real source is the easier case.
            ("chat_template.jinja", &format!("{template}\n")),
        ],
    );
    let (cfg, c) = pinned();
    let map: serde_json::Map<String, serde_json::Value> = all_names(&cfg.text, &c)
        .into_iter()
        .map(|n| (n, serde_json::json!(SHARD)))
        .collect();
    let total: u64 = c.families().iter().map(|f| f.total_bytes).sum();
    let mut index = serde_json::json!({
        "metadata": { "total_size": total },
        "weight_map": map,
    });
    mutate(&mut index);
    std::fs::write(src.join("model.safetensors.index.json"), index.to_string())
        .expect("write the synthesized index");
    (root, src, out)
}

// ------------------------------------------------------------------------------------------
// F6: N-gram shard-index == row-order gather helpers and gate.
// ------------------------------------------------------------------------------------------

pub struct NgramGatherFixture {
    pub root: PathBuf,
    parts: usize,
    head_dim: usize,
    mini_rows_per_shard: usize,
    rows_per_shard: u64,
    scale: f32,
    global_rows: Vec<u64>,
    pub touched_shards: std::collections::BTreeSet<usize>,
}

impl NgramGatherFixture {
    pub fn build(tag: &str, tok: u64) -> Self {
        use rivoli_artifact::census::qwen::ngram_hash;
        use rivoli_core::num::{bf16_to_f32, f32_to_bf16};

        let (cfg, _) = pinned();
        let t = &cfg.text;
        let hash = ngram_hash(t, 0).expect("real-parameter ngram_hash");
        let head_dim = t.ngram_head_dim().expect("ngram head_dim");
        assert_eq!(head_dim, 160);

        let global_rows = Self::hash_known_token(t, &hash, tok);
        let touched_shards: std::collections::BTreeSet<usize> = global_rows
            .iter()
            .map(|&r| (r / hash.rows_per_shard) as usize)
            .collect();
        assert!(
            touched_shards.len() >= 8,
            "known token must span multiple distinct shards (got {})",
            touched_shards.len()
        );

        let fixture = Self {
            root: common::scratch(tag),
            parts: t.split_ngram_parts,
            head_dim,
            mini_rows_per_shard: 4,
            rows_per_shard: hash.rows_per_shard,
            scale: bf16_to_f32(f32_to_bf16(0.25)),
            global_rows,
            touched_shards,
        };
        fixture.write_shards();
        fixture
    }

    fn hash_known_token(
        t: &QwenTextConfig,
        hash: &rivoli_artifact::census::qwen::NgramHash,
        tok: u64,
    ) -> Vec<u64> {
        let eos = t.eos_token_id as u64;
        let m = &hash.multipliers;
        let bigram = tok.wrapping_mul(m[0]) ^ eos.wrapping_mul(m[1]);
        let trigram = bigram ^ eos.wrapping_mul(m[2]);
        (0..t.ngram_heads())
            .map(|h| {
                let mix = if h < t.heads_per_ngram {
                    bigram
                } else {
                    trigram
                };
                (mix % hash.vocab_sizes[h]) + hash.offsets[h]
            })
            .collect()
    }

    fn shard_path(&self, s: usize) -> String {
        self.root
            .join(format!("ngram.{s:03}.safetensors"))
            .to_str()
            .expect("utf-8 ngram shard path")
            .to_string()
    }

    fn shard_code(s: usize, lr: usize, col: usize) -> u8 {
        // Non-zero, non-NaN OCP FP8 e4m3 codepoints in [0x20..=0x5f].
        0x20u8 + (((s * 31 + lr * 13 + col * 7) % 64) as u8)
    }

    fn write_shards(&self) {
        use rivoli_artifact::format::{Dtype, SafeWriter, TensorData};
        for &s in &self.touched_shards {
            let first_row = (s as u64) * (self.mini_rows_per_shard as u64);
            let mut bytes = vec![0u8; self.mini_rows_per_shard * self.head_dim];
            for lr in 0..self.mini_rows_per_shard {
                for col in 0..self.head_dim {
                    bytes[lr * self.head_dim + col] = Self::shard_code(s, lr, col);
                }
            }
            let mut w = SafeWriter::new();
            w.add(
                format!("ngram.rows.{first_row}"),
                Dtype::F8E4M3,
                TensorData::new(vec![self.mini_rows_per_shard, self.head_dim], &bytes[..]),
            );
            w.write(&self.shard_path(s)).expect("write ngram shard");
        }
    }

    pub fn expected_ple(&self) -> Vec<f32> {
        use rivoli_core::num::e4m3_to_f32;
        let mut expected = vec![0.0f32; self.global_rows.len() * self.head_dim];
        for (h, &g) in self.global_rows.iter().enumerate() {
            let s = (g / self.rows_per_shard) as usize;
            let lr = (g % (self.mini_rows_per_shard as u64)) as usize;
            for col in 0..self.head_dim {
                expected[h * self.head_dim + col] =
                    e4m3_to_f32(Self::shard_code(s, lr, col)) * self.scale;
            }
        }
        expected
    }

    pub fn gather_with(&self, map_shard: impl Fn(usize) -> usize) -> Vec<f32> {
        use rivoli_artifact::format::{Dtype, Safetensors};
        use rivoli_core::num::e4m3_to_f32;
        let mut out = vec![0.0f32; self.global_rows.len() * self.head_dim];
        for (h, &g) in self.global_rows.iter().enumerate() {
            let s = map_shard((g / self.rows_per_shard) as usize);
            assert!(s < self.parts);
            let lr = (g % (self.mini_rows_per_shard as u64)) as usize;
            let first_row = (s as u64) * (self.mini_rows_per_shard as u64);
            let st = Safetensors::open_file(&self.shard_path(s)).expect("open ngram shard");
            let (bytes, shape) = st
                .typed(&format!("ngram.rows.{first_row}"), Dtype::F8E4M3)
                .expect("typed ngram shard");
            assert_eq!(shape, &[self.mini_rows_per_shard, self.head_dim]);
            for col in 0..self.head_dim {
                out[h * self.head_dim + col] =
                    e4m3_to_f32(bytes[lr * self.head_dim + col]) * self.scale;
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------
// F8: Minimal real-safetensors artifact serialization helpers and gate.
// ------------------------------------------------------------------------------------------

pub struct MinimalShardPayloads {
    w_bytes: Vec<u8>,
    s_f32: Vec<u8>,
    norm_bytes: Vec<u8>,
    ng_scale_bytes: Vec<u8>,
    mult_bytes: Vec<u8>,
}

impl MinimalShardPayloads {
    const FP8_W: &'static str = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
    const F32_S: &'static str =
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";
    const BF16_NORM: &'static str = "model.language_model.layers.0.linear_attn.norm.weight";
    const BF16_NG_SCALE: &'static str =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    const I64_MULT: &'static str =
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";

    pub fn build() -> Self {
        use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
        Self {
            w_bytes: (0..128 * 128).map(|i| ((i * 11 + 5) % 240) as u8).collect(),
            s_f32: bf16_to_f32(f32_to_bf16(0.75)).to_le_bytes().to_vec(),
            norm_bytes: common::bf16_bytes(&common::weights(Self::BF16_NORM, 128)),
            ng_scale_bytes: f32_to_bf16(0.5).to_le_bytes().to_vec(),
            mult_bytes: [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        }
    }

    pub fn write_expert_shard(&self, path: &Path) {
        use rivoli_artifact::format::{Dtype, SafeWriter, TensorData};
        let mut ew = SafeWriter::new();
        ew.add(
            Self::FP8_W,
            Dtype::F8E4M3,
            TensorData::new(vec![128, 128], &self.w_bytes[..]),
        );
        ew.add(
            Self::F32_S,
            Dtype::F32,
            TensorData::new(vec![1, 1], &self.s_f32[..]),
        );
        ew.write(path.to_str().unwrap())
            .expect("write expert shard");
    }

    pub fn write_resident_shard(&self, path: &Path) {
        use rivoli_artifact::format::{Dtype, SafeWriter, TensorData};
        let mut rw = SafeWriter::new();
        rw.add(
            Self::BF16_NORM,
            Dtype::Bf16,
            TensorData::new(vec![128], &self.norm_bytes[..]),
        );
        rw.add(
            Self::BF16_NG_SCALE,
            Dtype::Bf16,
            TensorData::new(vec![1], &self.ng_scale_bytes[..]),
        );
        rw.add(
            Self::I64_MULT,
            Dtype::I64,
            TensorData::new(vec![3], &self.mult_bytes[..]),
        );
        rw.write(path.to_str().unwrap())
            .expect("write resident shard");
    }

    pub fn verify_expert_shard(&self, path: &Path) -> usize {
        use rivoli_artifact::format::{Dtype, Safetensors};
        let exp = Safetensors::open_file(path.to_str().unwrap()).expect("open expert shard");
        assert_eq!(exp.names(), vec![Self::FP8_W, Self::F32_S]);
        let (got_w, got_w_sh) = exp.typed(Self::FP8_W, Dtype::F8E4M3).expect("fp8 weight");
        let (got_s, got_s_sh) = exp.typed(Self::F32_S, Dtype::F32).expect("f32 scale");
        assert_eq!(
            (got_w_sh, got_s_sh),
            (&[128usize, 128][..], &[1usize, 1][..])
        );
        assert_eq!(got_w, self.w_bytes.as_slice());
        assert_eq!(got_s, self.s_f32.as_slice());
        got_w.len() + got_s.len()
    }

    pub fn verify_resident_shard(&self, path: &Path) -> usize {
        use rivoli_artifact::format::{Dtype, Safetensors};
        let res = Safetensors::open_file(path.to_str().unwrap()).expect("open resident shard");
        assert_eq!(
            res.names(),
            vec![Self::BF16_NORM, Self::I64_MULT, Self::BF16_NG_SCALE]
        );
        let (got_n, _) = res.typed(Self::BF16_NORM, Dtype::Bf16).expect("bf16 norm");
        let (got_ng, _) = res
            .typed(Self::BF16_NG_SCALE, Dtype::Bf16)
            .expect("bf16 ngram scale");
        let (got_m, _) = res
            .typed(Self::I64_MULT, Dtype::I64)
            .expect("i64 multipliers");
        assert_eq!(got_n, self.norm_bytes.as_slice());
        assert_eq!(got_ng, self.ng_scale_bytes.as_slice());
        assert_eq!(got_m, self.mult_bytes.as_slice());
        got_n.len() + got_ng.len() + got_m.len()
    }
}

/// A live checkpoint's `config.json`: its bytes against the census TSV's own FNV-1a pin, parsed.
pub fn verify_live_config_pin(dir: &Path) -> anyhow::Result<QwenConfig> {
    use anyhow::{Context, ensure};
    let cfg_bytes = std::fs::read(dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", dir.display()))?;
    let want = rivoli_artifact::census::qwen::FAMILIES
        .header_token("config.json", "fnv1a64 ")
        .context("the TSV's config.json pin")?;
    let got = rivoli_core::hash::fnv1a(&cfg_bytes);
    ensure!(
        format!("{got:016x}") == want,
        "{}/config.json hashes {got:016x}, not the pinned {want} — this is not the revision the \
         census was taken from",
        dir.display(),
    );
    parse_config(std::str::from_utf8(&cfg_bytes)?)
}

/// A live checkpoint's index against the census's exhaustive closure; the tensors examined.
pub fn confront_live_index(dir: &Path, text: &QwenTextConfig) -> anyhow::Result<usize> {
    use anyhow::{Context, ensure};
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let map = doc["weight_map"].as_object().context("no weight_map")?;
    let declared_bytes = doc["metadata"]["total_size"]
        .as_u64()
        .context("index declares no `metadata.total_size`")?;
    let names: Vec<&str> = map.keys().map(String::as_str).collect();
    let summary = Census::load()?.confront_index(text, &names)?;
    let (_, total_bytes) = summary.total();
    ensure!(
        total_bytes == declared_bytes,
        "the census accounts for {total_bytes} B but model.safetensors.index.json declares \
         metadata.total_size {declared_bytes}"
    );
    Ok(names.len())
}
