//! The synthesized Qwen source tree and the vendored pins a converter gate is built over.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use crate::common;
use rivoli_artifact::census::qwen::{Census, CensusMember, Role};
use rivoli_artifact::qwen_config::member::{FlashNext, Qwen4Moe};
use rivoli_artifact::qwen_config::{QwenTextConfig, QwenWrapper};
use rivoli_artifact::schema::parse_config;
use std::path::{Path, PathBuf};

/// One shard name for the synthesized index. It does not exist on disk, and that is the point:
/// every run in `qwen_convert.rs` and `qwen4_moe_convert.rs` stops when the converter tries to
/// open it, which is the step AFTER every census check.
pub const SHARD: &str = "model-00001-of-00001.safetensors";

/// The converter both Qwen members' gates drive.
pub const BIN: common::ConvertBin = common::ConvertBin {
    exe: env!("CARGO_BIN_EXE_convert_qwen"),
    tool: "convert_qwen",
};

/// Both members' stop ids, `[248046, 248044]` in each `generation_config.json`.
const GENERATION: &str = r#"{"eos_token_id":[248046,248044]}"#;

/// The template a member that ships one carries in both homes.
const TEMPLATE: &str = "{%- for m in messages %}{{ m.content }}{%- endfor %}";

// ------------------------------------------------------------------------------------------
// The synthesized index: every name a member's census and config imply, no weights.
// ------------------------------------------------------------------------------------------

/// The synthesized index, shared with the artifact crate's census gates: one expander, read from
/// the config rather than from the census's own layer check.
#[path = "../../../artifact/tests/common/qwen_expand.rs"]
mod qwen_expand;
use qwen_expand::all_names;

/// What a synthesized source needs from one member beyond its census table: its vendored
/// `config.json`. The aux files come from the table's own list (`Table::aux_files`), so the
/// fixture cannot ship a file the converter does not ask for.
pub trait SourceMember: CensusMember {
    const CONFIG: &'static str;
}

impl SourceMember for FlashNext {
    const CONFIG: &'static str = qwen_expand::FLASH_NEXT_CONFIG;
}

impl SourceMember for Qwen4Moe {
    const CONFIG: &'static str =
        include_str!("../../../../docs/measurement/qwen4-35b-a3b-reference/config.json");
}

/// The smallest body the converter accepts for one aux file: it checks presence and copies, and
/// parses only what it confronts. `aux` is the member's whole list, because whether
/// `tokenizer_config.json` embeds a template depends on whether the member ships the file home.
fn aux_body(name: &str, aux: &[&str]) -> String {
    match name {
        "tokenizer.json" => r#"{"model":{"type":"BPE"}}"#.to_string(),
        "tiktoken.model" => "IQ== 0\n".to_string(),
        "generation_config.json" => GENERATION.to_string(),
        // Without a template file home there is no embedded copy either, so a
        // `tokenizer_config.json` WITHOUT a `chat_template` key is part of what a tiktoken
        // member's positive arm proves the converter accepts.
        "tokenizer_config.json" if aux.contains(&"chat_template.jinja") => serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "chat_template": TEMPLATE,
        })
        .to_string(),
        "tokenizer_config.json" => r#"{"tokenizer_class":"Qwen4Tokenizer"}"#.to_string(),
        // A trailing newline on the file home and none on the embedded copy is a DELIBERATE
        // superset of the pinned revision, whose two homes are byte-identical with no trailing
        // newline: a fixture that differs by exactly what the converter trims exercises the trim
        // as well as the comparison.
        "chat_template.jinja" => format!("{TEMPLATE}\n"),
        other => panic!("no fixture body for the aux file {other}"),
    }
}

/// Member `M`'s vendored config, through the resolution path the converter takes, and its census.
pub fn pinned<M: SourceMember>() -> (QwenWrapper<M>, Census) {
    (
        parse_config(M::CONFIG).expect("the member's vendored config must load and validate"),
        Census::of::<M>().expect("the member's vendored census must parse"),
    )
}

/// A source directory the converter can get all the way through — minus the weights: member
/// `M`'s config, its aux files, and every name its census and config imply, in one shard that
/// does not exist.
///
/// `mutate` gets the index document before it is written, which is how each plant in the
/// converter gates is planted: one edge of the census closure at a time.
pub fn source<M: SourceMember>(
    tag: &str,
    mutate: impl Fn(&mut serde_json::Value),
) -> (PathBuf, PathBuf, PathBuf) {
    let (root, src, out) = common::scratch_src_out(tag);
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::create_dir_all(&out).expect("create out");
    std::fs::write(src.join("config.json"), M::CONFIG).expect("write config");
    let aux = M::TABLE.aux_files();
    let bodies: Vec<String> = aux.iter().map(|n| aux_body(n, aux)).collect();
    let files: Vec<(&str, &str)> = aux
        .iter()
        .copied()
        .zip(bodies.iter().map(String::as_str))
        .collect();
    common::write_aux(&src, &files);
    let (cfg, c) = pinned::<M>();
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

/// Member `M`'s source, `mutate`d, refused with `fragment` when run with `args`.
pub fn refused_on_source<M: SourceMember>(
    tag: &str,
    mutate: impl Fn(&mut serde_json::Value),
    args: &[&str],
    fragment: &str,
) {
    let (root, src, out) = source::<M>(tag, mutate);
    BIN.at(&src, &out).refuses(args, fragment);
    common::clean(&root);
}

/// One edit to a synthesized index's tensor names.
pub enum NameEdit<'a> {
    /// A name the checkpoint does not ship, placed in [`SHARD`].
    Add(&'a str),
    /// A name the synthesized index must hold, removed.
    Remove(&'a str),
}

/// Member `M`'s source with one tensor name `edit`ed in its index, refused with `fragment`.
pub fn refused_on_name_edit<M: SourceMember>(tag: &str, edit: &NameEdit, fragment: &str) {
    let mutate = |index: &mut serde_json::Value| {
        let names = index["weight_map"].as_object_mut().expect("weight_map");
        match edit {
            NameEdit::Add(name) => {
                names.insert((*name).to_owned(), serde_json::json!(SHARD));
            }
            NameEdit::Remove(name) => {
                names
                    .remove(*name)
                    .expect("the name must have been in the synthesized index");
            }
        }
    };
    refused_on_source::<M>(tag, mutate, &[], fragment);
}

/// **The positive arm**: member `M`'s synthesized source passes every check before the weights
/// and the run dies on the absent [`SHARD`] — the only evidence the run got PAST the census
/// closure is which error it dies on, and `expect_refusal` fails on any other. Its stderr.
pub fn run_to_the_shard<M: SourceMember>(tag: &str) -> String {
    let (root, src, out) = source::<M>(tag, |_| {});
    let run = BIN.at(&src, &out).invoke(&[]);
    common::expect_refusal(&run, SHARD);
    common::clean(&root);
    String::from_utf8_lossy(&run.stderr).to_string()
}

/// Every census-line `arm` is in `log`: a grand total balances while a class vanishes, so each arm
/// is asserted with its own tensor count and byte total.
pub fn assert_census_arms<S: AsRef<str>>(log: &str, arms: &[S]) {
    assert!(!arms.is_empty(), "assert_census_arms examined nothing");
    for arm in arms.iter().map(AsRef::as_ref) {
        assert!(
            log.contains(arm),
            "the census line must name {arm:?}; got:\n{log}"
        );
    }
}

/// The number after `keyword` on member `M`'s TSV header line that starts `# <anchor>`.
pub fn header_count<M: CensusMember>(anchor: &str, keyword: &str) -> u64 {
    let token = M::TABLE
        .families()
        .header_token(anchor, keyword)
        .unwrap_or_else(|e| panic!("{e:#}"));
    token
        .parse()
        .unwrap_or_else(|e| panic!("`# {anchor}` {keyword}{token:?}: {e}"))
}

/// The census line's grand-total arm, from the two figures every member's header declares.
pub fn census_total_arm<M: CensusMember>() -> String {
    let declared = |label| {
        M::TABLE
            .families()
            .declared(label)
            .unwrap_or_else(|e| panic!("{e:#}"))
    };
    format!(
        "census {} tensors / {} B",
        declared("tensors in model.safetensors.index.json"),
        declared("index metadata.total_size")
    )
}

/// The census line's v1 arm and one arm per role, read off a header that carries a `STATUS v1 …
/// tensors` figure and a `ROLE` line per role; each role populated, and the roles partitioning
/// the header's tensor total.
pub fn census_arms_from_header<M: CensusMember>() -> Vec<String> {
    let v1 = format!(
        "of which v1 {}/{}",
        header_count::<M>("STATUS v1 ", "tensors "),
        header_count::<M>("STATUS v1 ", "bytes ")
    );
    let total = M::TABLE
        .families()
        .declared("tensors in model.safetensors.index.json")
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut arms = vec![census_total_arm::<M>(), v1];
    let mut summed = 0u64;
    for role in Role::ALL {
        let anchor = format!("ROLE {} ", role.label());
        let tensors = header_count::<M>(&anchor, "tensors ");
        assert!(
            tensors > 0,
            "{anchor}: a role arm the header populates with nothing"
        );
        summed += tensors;
        let bytes = header_count::<M>(&anchor, "bytes ");
        arms.push(format!("{} {tensors}/{bytes}", role.label()));
    }
    assert_eq!(
        summed, total,
        "the header's role arms partition its tensor total"
    );
    arms
}

/// **Each of member `M`'s aux files, removed in turn, is refused BY NAME before any shard is
/// opened** — the K3 scar is an aux list naming a file the checkpoint does not ship, refused at
/// the LAST step of a 1.42 TiB run. `oracle` is the caller's own literal list, and it is the
/// oracle: the member table's list (which the converter asks for and the fixture writes) must
/// equal it.
pub fn every_aux_file_is_refused_by_name<M: SourceMember>(tag: &str, oracle: &[&str]) {
    assert_eq!(
        M::TABLE.aux_files(),
        oracle,
        "the member table's aux list against the test's literal"
    );
    let (root, src, out) = source::<M>(tag, |_| {});
    BIN.at(&src, &out).refuses_without_each(oracle);
    common::clean(&root);
}

/// **A family the member's table does not know is a hard error, and the refusal names that
/// table** — the edge that makes an upstream revision which ADDS a tensor loud instead of silently
/// dropped, and the path that shows which member's census the converter loaded.
pub fn an_unknown_family_is_refused<M: SourceMember>(tag: &str) {
    let table = M::TABLE.families().path();
    let added = "model.language_model.layers.0.mlp.experts.0.w4_proj.weight";
    let fragment = format!("which is no family in {table}");
    refused_on_name_edit::<M>(tag, &NameEdit::Add(added), &fragment);
}

/// **One routed `up_proj` weight removed from the member's index is refused by its family's
/// count**, the expected count computed from the CONFIG (every layer carries every expert), not
/// read from the census row the converter itself compares against: a grand total is exactly what
/// would NOT catch it.
pub fn a_vanished_routed_weight_is_refused<M: SourceMember>(
    tag: &str,
    layer: usize,
    expert: usize,
) {
    let t = pinned::<M>().0.text;
    let count = t.n_layers * t.num_experts;
    let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.up_proj.weight");
    let fragment = format!(
        "appears {} times in the source index, but the census records {count}",
        count - 1
    );
    refused_on_name_edit::<M>(tag, &NameEdit::Remove(&name), &fragment);
}

/// The layer range is bounded by the MEMBER's layer count read from its config, at the boundary:
/// `--to <n_layers>` is accepted (the run reaches the absent [`SHARD`]) and `--to <n_layers + 1>`
/// is refused, not clamped, because silently converting every layer would look like it did what
/// was asked. An empty range converts nothing and is refused too.
pub fn a_layer_range_past_the_member_is_refused<M: SourceMember>(tag: &str) {
    let layers = pinned::<M>().0.text.n_layers;
    let (root, src, out) = source::<M>(tag, |_| {});
    let (last, past) = (layers.to_string(), (layers + 1).to_string());
    BIN.at(&src, &out).refuses(&["--to", &last], SHARD);
    BIN.at(&src, &out).refuses(
        &["--to", &past],
        &format!(
            "layer range [0, {}) is not inside this model's [0, {layers})",
            layers + 1
        ),
    );
    BIN.at(&src, &out)
        .refuses(&["--from", "12", "--to", "12"], "layer range [12, 12)");
    common::clean(&root);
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

        let (cfg, _) = pinned::<FlashNext>();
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

/// A live checkpoint's `config.json`: its bytes against member `M`'s census-TSV FNV-1a pin (a
/// header line `# config.json … fnv1a64 <hex>`), parsed through the member's wrapper.
pub fn verify_live_config_pin<M: SourceMember>(dir: &Path) -> anyhow::Result<QwenWrapper<M>> {
    use anyhow::{Context, ensure};
    let cfg_bytes = std::fs::read(dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", dir.display()))?;
    let want = M::TABLE
        .families()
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

/// A live checkpoint's index against member `M`'s exhaustive closure; the tensors examined.
pub fn confront_live_index<M: SourceMember>(
    dir: &Path,
    text: &QwenTextConfig,
) -> anyhow::Result<usize> {
    use anyhow::{Context, ensure};
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let map = doc["weight_map"].as_object().context("no weight_map")?;
    let declared_bytes = doc["metadata"]["total_size"]
        .as_u64()
        .context("index declares no `metadata.total_size`")?;
    let names: Vec<&str> = map.keys().map(String::as_str).collect();
    let summary = Census::of::<M>()?.confront_index(text, &names)?;
    let (_, total_bytes) = summary.total();
    ensure!(
        total_bytes == declared_bytes,
        "the census accounts for {total_bytes} B but model.safetensors.index.json declares \
         metadata.total_size {declared_bytes}"
    );
    Ok(names.len())
}
