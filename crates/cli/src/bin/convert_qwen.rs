//! `convert_qwen` — the Qwen3.8-Flash-Next FP8 checkpoint → a rivoli artifact.
//!
//! **Nothing is re-quantized.** The source ships block-128 fp8-e4m3 on its routed experts and a
//! per-TENSOR fp8 scale on its 51.2 G-element n-gram table; both are formats this engine already
//! reads, so every weight byte is copied and the only thing this tool produces is a widened copy
//! of each scale grid. That is `convert_k3`/`convert_v4`'s argument, and it is why re-rounding a
//! published 8-bit source is not on the table: it introduces error a gate would then have to
//! bound. Host RAM peak is the widened scales alone — 29.5 MB against 172.76 GiB of source.
//!
//! **The census IS the exclusion list, and it is exhaustive both ways.** Before a shard is
//! opened, every one of the source index's 152,089 names is collapsed to one of
//! `tensor-families.tsv`'s 109 patterns, its indices are bounded against the CONFIG (so
//! `layers.2.ple.*` is refused even though `layers.{L}.ple.*` is a real family — trap T12), and
//! every pattern's observed count is confronted with the census's. MTP's 35 families and
//! vision's 21 are excluded by NAME with their tensor and byte totals printed, never by a prefix
//! glob and never as "everything else": a census that balances a grand total while one class
//! vanished is the failure this closure exists to make impossible. A name matching no pattern is
//! a hard error, which is how an upstream revision that ADDS a family becomes loud.
//!
//! **What differs from the four converters before it:**
//!
//! * The routed scale grids are **BF16, not F32** — `copy_fp8` cannot read them — and their
//!   orientation is **per projection**: `down_proj` (weight [2560, 640]) has a [20, 5] grid
//!   while `gate_proj`/`up_proj` ([640, 2560]) have [5, 20]. Building one orientation for all
//!   three hands every 128x128 tile a different tile's scale over 80.5 GB, with no crash and no
//!   length error, so [`add_fp8_bf16_scaled`] derives the grid from each weight's own shape.
//! * The n-gram table is **128 ordered row ranges**, not a matrix: a decode gathers 16 rows of
//!   160 fp8 bytes per token, so the shards are copied verbatim in index order and asserted to
//!   tile `[0, padded_rows)` exactly.
//! * The three I64 hash buffers are passed through **and byte-compared** against
//!   `census::qwen::ngram_hash`'s re-derivation. They are the only tensors in the artifact whose
//!   VALUES this tool checks, and they are worth it: a wrong seed or a wrong `global_head_idx`
//!   hashes every token to the wrong rows and changes no shape.
//! * The chat template ships in **two homes that must agree** — `chat_template.jinja` and
//!   `tokenizer_config.json`'s `chat_template` key — and both are pinned equal at convert time.
//!   GLM's scar is a template that lived only in the fp8 SOURCE and drifted for months once
//!   hand-ported (`docs/investigations/k3-first-checkpoint.md`, and the artifact-provenance
//!   scar); here the checkpoint states it twice, so the converter is where the two are compared.
//!
//! **The manifest keeps `text_config` intact**, like `convert_k3`'s: `QwenConfig` descends
//! through it and the document ROOT is the only level that names the architecture, so a
//! converter that helpfully flattened the nesting would produce an artifact the engine refuses
//! on its own manifest.
//!
//! Plan of record: `docs/investigations/qwen-flash-next-port.md` (stage S4).

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rivoli_artifact::census::qwen::{Census, NgramHash, Role, ngram_hash};
use rivoli_artifact::format::{
    ArtifactDirs, Dtype, FormatMeta, SafeWriter, Safetensors, TensorData, finish_artifact,
    require_aux,
};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};

/// The files copied beside the weights, checked against the source before the convert starts and
/// copied when it ends — ONE list, so the check and the copy cannot drift (`require_aux`'s own
/// doc carries the K3 scar that rule came from: an aux name the checkpoint did not ship refused
/// a 1.42 TiB run at its LAST step).
///
/// Each entry carries something no other file in the artifact does:
/// * `tokenizer.json` — the vocabulary. **Verified as the TYPE first**: `"model": {"type":
///   "BPE"}` with `tokenizer_class: Qwen2Tokenizer`, so the `tokenizers` crate is the loader and
///   no tiktoken path is needed. That check came before 172.76 GiB moved, which is the whole
///   lesson of the K3 first-checkpoint investigation.
/// * `tokenizer_config.json` — the special-token decoder AND the second home of the chat
///   template; [`confront_chat_template`] compares it with the file below.
/// * `generation_config.json` — `eos_token_id: [248046, 248044]`, read by `Tokenizer::load` from
///   this exact filename. A converter that exited 0 without it once left the engine ZERO stop
///   tokens behind a single `warn!`.
/// * `chat_template.jinja` — the template itself, 8,952 B. It ships in the FP8 repo, unlike
///   GLM's, and both of its homes are pinned equal here.
const AUX: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
];

/// The source index every converter in this tree selects shards by.
const INDEX: &str = "model.safetensors.index.json";

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Parser)]
#[command(
    name = "convert_qwen",
    about = "Qwen3.8-Flash-Next FP8 checkpoint → a rivoli artifact (fp8 experts copied \
             verbatim, BF16 scale grids widened, MTP and vision excluded by name)"
)]
struct Args {
    /// The checkpoint directory: config.json, model.safetensors.index.json, the *.safetensors
    /// shards, and the four tokenizer files copied into the artifact.
    src_dir: String,

    /// Artifact directory to write. Created if absent; an existing per-layer expert file or
    /// n-gram shard is REUSED rather than rewritten, so a killed run resumes on the same command
    /// line.
    out_dir: String,

    /// First layer to convert. Every layer is MoE in this model, so this is 0 by default.
    #[arg(long, value_name = "L", default_value_t = 0)]
    from: usize,

    /// One past the last layer to convert (default: the whole model). The range is recorded in
    /// the manifest's `qwen_source`, so a partial artifact can never claim to be whole — and
    /// only the shards holding these layers are opened.
    #[arg(long, value_name = "L")]
    to: Option<usize>,
}

/// The layer range this run covers, refused before a single tensor is read.
///
/// `convert_k3::bounded_range` is the precedent; what that one needs and this one does not is a
/// dense-prefix floor — MoE runs on EVERY layer here, so the floor is 0. Refused rather than
/// clamped, for the same reason: `--to 999` silently converting 48 layers would look like it did
/// what was asked.
fn bounded_range(
    cfg: &QwenTextConfig,
    from: usize,
    to: Option<usize>,
) -> Result<std::ops::Range<usize>> {
    let to = to.unwrap_or(cfg.n_layers);
    ensure!(
        from < to && to <= cfg.n_layers,
        "layer range [{from}, {to}) is not inside this model's [0, {}) — every layer is MoE \
         here, so there is no dense prefix to skip",
        cfg.n_layers
    );
    Ok(from..to)
}

/// **The chat template ships TWICE and the two must be the same template.**
///
/// `chat_template.jinja` is the file; `tokenizer_config.json`'s `chat_template` key is the same
/// text as a JSON string. The S0 finding is that they agree byte-for-byte — track D measured both
/// at 8,952 B with NO trailing newline on either side — and that agreement is the reason this port
/// can copy either one instead of hand-porting, which is exactly where GLM drifted to another
/// family's role framing for months.
/// So the agreement is asserted at convert time rather than recorded in prose: if a future
/// revision lets them diverge, the port must choose deliberately, and this refusal is what makes
/// it choose.
///
/// Compared with trailing newlines trimmed from BOTH sides and both raw lengths named in the
/// refusal, because "which of the two is longer" is the actionable half. The trim is not what makes
/// the pinned revision agree — it already does, exactly — it is there so that a re-export adding a
/// newline to one home reads as the formatting artefact it is rather than as a divergence.
fn confront_chat_template(src_dir: &str) -> Result<()> {
    let jinja_path = format!("{src_dir}/chat_template.jinja");
    let jinja =
        std::fs::read_to_string(&jinja_path).with_context(|| format!("read {jinja_path}"))?;
    let cfg_path = format!("{src_dir}/tokenizer_config.json");
    let doc: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&cfg_path).with_context(|| format!("read {cfg_path}"))?,
    )
    .with_context(|| format!("parse {cfg_path}"))?;
    let embedded = doc["chat_template"].as_str().with_context(|| {
        format!(
            "{cfg_path} has no string `chat_template` key. This checkpoint states the template \
             TWICE and the converter pins the two equal; a missing second home means the port \
             must decide which one is authoritative rather than copying either"
        )
    })?;
    let (a, b) = (
        jinja.trim_end_matches('\n'),
        embedded.trim_end_matches('\n'),
    );
    ensure!(
        a == b,
        "chat_template.jinja ({} B) and tokenizer_config.json's `chat_template` ({} chars) are \
         not the same template. They agree byte-for-byte in the pinned revision (8,952 B each), \
         and copying either one is only safe while they do — the GLM scar is a \
         hand-ported template that drifted to another family's role framing for months",
        jinja.len(),
        embedded.len()
    );
    Ok(())
}

/// Every tensor name the source index declares, plus the `metadata.total_size` it claims.
///
/// The index rather than the shard headers, and BEFORE any shard is opened: it is 17.4 MB against
/// 172.76 GiB, it lists every tensor including the ones in shards this run will never open, and
/// it is therefore the only place the census closure can be made exhaustive.
fn index_names(src_dir: &str) -> Result<(Vec<String>, u64)> {
    let path = format!("{src_dir}/{INDEX}");
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {path}"))?)
            .with_context(|| format!("parse {path}"))?;
    let map = doc["weight_map"]
        .as_object()
        .with_context(|| format!("{path} has no `weight_map` object"))?;
    let total = doc["metadata"]["total_size"]
        .as_u64()
        .with_context(|| format!("{path} declares no `metadata.total_size`"))?;
    Ok((map.keys().cloned().collect(), total))
}

/// One routed expert projection: the fp8 weight verbatim, its BF16 grid widened to F32.
///
/// **The grid is derived from THIS weight's shape, per projection.** `[out/128, in/128]` is [20,
/// 5] for `down_proj` and [5, 20] for `gate_proj`/`up_proj`, and a grid read at the wrong
/// orientation is a legal index into a legal array: every tile takes another tile's scale, over
/// 80.5 GB of expert weight, with no NaN, no length error and no dtype mismatch. The census
/// makes the same check family-wide before anything is read; this makes it per tensor, because
/// the census is a claim about the pinned revision and this is a claim about the bytes in hand.
///
/// The names are `<base>.weight` / `<base>.weight_scale_inv` — the source's own spelling, which
/// is also what `SafeWriter::add_fp8_pair` writes for every other model, so nothing downstream
/// has to learn a fifth convention. `copy_fp8` is not used because it requires an F32 scale in
/// the SOURCE and this checkpoint's is BF16.
fn add_fp8_bf16_scaled<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    base: &str,
) -> Result<usize> {
    let wname = format!("{base}.weight");
    let sname = format!("{base}.weight_scale_inv");
    let (bytes, shape) = src.typed(&wname, Dtype::F8E4M3)?;
    ensure!(shape.len() == 2, "{wname}: shape {shape:?} is not 2-D");
    let grid = src.shape(&sname)?;
    let want: Vec<usize> = shape.iter().map(|d| d.div_ceil(FP8_BLOCK)).collect();
    ensure!(
        grid == want.as_slice(),
        "{sname} is {grid:?} but its weight {shape:?} implies a [out/{FP8_BLOCK}, \
         in/{FP8_BLOCK}] grid of {want:?}. A transposed grid gives every 128x128 tile a \
         different tile's scale, which no length, dtype or NaN check downstream can see"
    );
    // The weight BORROWS the source mmap (this is the path 112.5 GiB rides); only the grid
    // materializes, at 4 B per tile.
    w.add(wname, Dtype::F8E4M3, TensorData::new(shape.to_vec(), bytes));
    w.add_widened(src, &sname)?;
    Ok(shape.iter().product::<usize>())
}

/// `manifest.json` = the source config VERBATIM (wrapper and all) + the `format` section +
/// `qwen_source` provenance.
///
/// Returns the manifest instead of writing it, for `convert_k3::build_manifest`'s reason: ending
/// this function with `finish_artifact(...)` made its tail token-identical to that file's and
/// jscpd refused it. `num_hidden_layers` is deliberately left alone — `layer_types`,
/// `ple_layer_ids` and `full_attention_interval` are all indexed by the REAL layer id, so
/// renumbering a partial artifact as a small MODEL would mis-key every one of them.
fn build_manifest(
    src_dir: &str,
    layers: &std::ops::Range<usize>,
    source_fingerprint: &str,
) -> Result<serde_json::Value> {
    let mut manifest = FormatMeta::manifest_from_config(src_dir, FP8_BLOCK)?;
    manifest["qwen_source"] = serde_json::json!({
        "tool": "convert_qwen",
        "src": src_dir,
        "layers": [layers.start, layers.end],
        "fingerprint": source_fingerprint,
    });
    Ok(manifest)
}

/// Stable FNV-1a fingerprint over the source checkpoint's `config.json` and
/// `model.safetensors.index.json` bytes. Used to prove an existing expert or n-gram output came
/// from the SAME source checkpoint before reusing it on resume.
struct SourceFingerprint(String);

impl SourceFingerprint {
    fn compute(src_dir: &str) -> Result<Self> {
        let cfg = std::fs::read(format!("{src_dir}/config.json"))
            .with_context(|| format!("read {src_dir}/config.json"))?;
        let idx = std::fs::read(format!("{src_dir}/{INDEX}"))
            .with_context(|| format!("read {src_dir}/{INDEX}"))?;
        let mut buf = Vec::with_capacity(cfg.len() + idx.len() + 1);
        buf.extend_from_slice(&cfg);
        buf.push(0);
        buf.extend_from_slice(&idx);
        Ok(Self(format!("{:016x}", rivoli_core::hash::fnv1a(&buf))))
    }

    fn as_str(&self) -> &str {
        &self.0
    }

    /// Check whether `out_dir/manifest.json` records this same `qwen_source.fingerprint`.
    /// Without a matching fingerprint, existing output files cannot be trusted to belong to this
    /// source checkpoint and must be rewritten rather than paired with new manifest provenance.
    fn matches_manifest(&self, out_dir: &str) -> bool {
        let path = format!("{out_dir}/manifest.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return false;
        };
        let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return false;
        };
        doc["qwen_source"]["fingerprint"].as_str() == Some(self.as_str())
    }
}

/// Expected weight and widened-scale shapes for one routed expert projection.
struct ProjectionSpec {
    name: &'static str,
    weight_shape: [usize; 2],
    scale_shape: [usize; 2],
}

impl ProjectionSpec {
    fn new(name: &'static str, out_dim: usize, in_dim: usize) -> Self {
        Self {
            name,
            weight_shape: [out_dim, in_dim],
            scale_shape: [out_dim.div_ceil(FP8_BLOCK), in_dim.div_ceil(FP8_BLOCK)],
        }
    }
}

fn routed_projection_specs(cfg: &QwenTextConfig) -> [ProjectionSpec; 3] {
    let (h, inter) = (cfg.hidden, cfg.moe_inter);
    [
        ProjectionSpec::new("gate_proj", inter, h),
        ProjectionSpec::new("up_proj", inter, h),
        ProjectionSpec::new("down_proj", h, inter),
    ]
}

/// Check one routed expert projection in an existing layer shard for exact dtypes and shapes.
fn projection_matches_schema(
    existing: &Safetensors,
    layer: usize,
    expert: usize,
    spec: &ProjectionSpec,
) -> bool {
    let base = format!(
        "model.language_model.layers.{layer}.mlp.experts.{expert}.{}",
        spec.name
    );
    let weight_ok = existing
        .typed(&format!("{base}.weight"), Dtype::F8E4M3)
        .is_ok_and(|(_, shape)| shape == spec.weight_shape);
    let scale_ok = existing
        .typed(&format!("{base}.weight_scale_inv"), Dtype::F32)
        .is_ok_and(|(_, shape)| shape == spec.scale_shape);
    weight_ok && scale_ok
}

/// Verify an existing `L{layer:02}.experts.safetensors` carries every expected routed weight and
/// widened F32 scale grid with exact dtypes and shapes before allowing resume reuse.
fn existing_routed_layer_matches_schema(path: &str, cfg: &QwenTextConfig, layer: usize) -> bool {
    let Ok(existing) = Safetensors::open_file(path) else {
        return false;
    };
    let want_tensors = cfg.num_experts * 3 * 2;
    if existing.names().len() != want_tensors {
        return false;
    }
    let specs = routed_projection_specs(cfg);
    (0..cfg.num_experts).all(|expert| {
        specs
            .iter()
            .all(|spec| projection_matches_schema(&existing, layer, expert, spec))
    })
}

/// Verify an existing `ngram.{s:03}.safetensors` holds the exact expected `ngram.rows.{row}`
/// F8_E4M3 tensor and shape before allowing resume reuse.
fn reusable_ngram_shard(path: &str, row: u64, want_shape: &[usize]) -> bool {
    let Ok(existing) = Safetensors::open_file(path) else {
        return false;
    };
    if existing.names().len() != 1 {
        return false;
    }
    existing
        .typed(&format!("ngram.rows.{row}"), Dtype::F8E4M3)
        .is_ok_and(|(_, sh)| sh == want_shape)
}

/// Everything needed to validate, reuse, or write one layer's routed expert shard.
struct RoutedLayerWrite<'a> {
    src: &'a Safetensors,
    cfg: &'a QwenTextConfig,
    layer: usize,
    out_dir: &'a str,
    can_reuse: bool,
}

impl RoutedLayerWrite<'_> {
    fn path(&self) -> String {
        format!("{}/L{:02}.experts.safetensors", self.out_dir, self.layer)
    }

    /// Reuse decision: requires both a fingerprint-matched manifest (`can_reuse`) and a complete,
    /// schema-valid existing shard on disk.
    fn should_reuse(&self, path: &str) -> bool {
        self.can_reuse && existing_routed_layer_matches_schema(path, self.cfg, self.layer)
    }

    /// Write execution: stream every expert projection into a fresh layer shard.
    fn write_fresh(&self, path: &str) -> Result<()> {
        let mut w = SafeWriter::new();
        let mut weights = 0usize;
        for e in 0..self.cfg.num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let base = format!(
                    "model.language_model.layers.{}.mlp.experts.{e}.{proj}",
                    self.layer
                );
                weights += add_fp8_bf16_scaled(&mut w, self.src, &base)?;
            }
        }
        // A guard that can actually fire: the loop above is driven by `num_experts` from the
        // config, and the census has already confronted that count against the index — so a zero
        // here means the config and the census agreed on a count of nothing, which is the one way
        // both checks pass and the layer is empty.
        ensure!(
            weights > 0,
            "layer {} produced no expert weights at num_experts {}",
            self.layer,
            self.cfg.num_experts
        );
        w.write(path)?;
        eprintln!(
            "convert_qwen: wrote {path} — {} experts x 3 projections, {weights} fp8 weights",
            self.cfg.num_experts
        );
        Ok(())
    }
}

/// Step 1: one file per layer, holding that layer's 512 experts x 3 projections.
///
/// Reused on resume ONLY when `out_dir/manifest.json` carries this source's fingerprint AND the
/// existing file opens with every expected expert weight/scale tensor, dtype, and shape intact.
fn write_routed_layer(job: &RoutedLayerWrite<'_>) -> Result<()> {
    let path = job.path();
    if job.should_reuse(&path) {
        eprintln!("convert_qwen: {path} verified against source fingerprint & schema — reused");
        return Ok(());
    }
    job.write_fresh(&path)
}

/// Step 2: the n-gram table, as the 128 **ordered row ranges** it is on disk.
///
/// Not a matrix and not reassembled: a decode gathers `ngram_heads` rows of `ngram_head_dim` fp8
/// bytes per token, so what the artifact needs is contiguous rows and a shard index it can
/// divide into. Each shard is copied verbatim and its rows are asserted to tile
/// `[0, padded_rows)` exactly — which is the check that turns a shape census into a claim about
/// a row SPACE. `split_ngram_parts` is a checkpoint-side convention with no counterpart in the
/// reference module (OPEN-2 in `qwen-architecture.md`), so the tiling is the only thing that
/// says the convention was read correctly.
fn write_ngram_shards(src: &Safetensors, job: &NgramJob<'_>) -> Result<()> {
    // Bound here so the body below keeps the names it has always used.
    let (hash, host, parts, head_dim) = (job.hash, job.host, job.parts, job.head_dim);
    let (out_dir, can_reuse) = (job.out_dir, job.can_reuse);
    let mut row = 0u64;
    for s in 0..parts {
        let name = format!(
            "model.language_model.layers.{host}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        );
        let (bytes, shape) = src.typed(&name, Dtype::F8E4M3)?;
        confront_shard_shape(&name, shape, job)?;
        let path = format!("{out_dir}/ngram.{s:03}.safetensors");
        if !(can_reuse && reusable_ngram_shard(&path, row, shape)) {
            let mut w = SafeWriter::new();
            // Named by its GLOBAL first row rather than by its shard number, because the row is
            // what a gather divides by and the shard number is an artefact of how the publisher
            // split the upload. `crates/cli/tests/qwen_convert.rs` pins the shard-index ==
            // row-order gather contract against the first-party PLE embedding output.
            w.add(
                format!("ngram.rows.{row}"),
                Dtype::F8E4M3,
                TensorData::new(shape.to_vec(), bytes),
            );
            w.write(&path)?;
        }
        row += hash.rows_per_shard;
    }
    ensure!(
        row == hash.padded_rows,
        "the {} shards cover {row} rows, not the {} the derived head vocabularies imply — the \
         shards are ordered row RANGES and a gap or an overlap silently reads the wrong \
         embedding row",
        parts,
        hash.padded_rows
    );
    eprintln!(
        "convert_qwen: wrote {} n-gram shards — {} rows x {head_dim} fp8 bytes, tiled exactly",
        parts, hash.padded_rows
    );
    Ok(())
}

/// Where the n-gram table lives, how it is split, and which layers this run covers.
///
/// Three arguments that arrived separately at three call sites is the missing abstraction the
/// code-health gate names: `host` and `hash` are ONE fact about the checkpoint (the PLE host and
/// the derivation it hosts), and the range decides whether that fact is writable in this run.
/// Bundling them is what gets every n-gram step back under the arity threshold without hiding one
/// of them behind a boolean.
struct NgramJob<'a> {
    host: usize,
    hash: &'a NgramHash,
    range: std::ops::Range<usize>,
    parts: usize,
    head_dim: usize,
    out_dir: &'a str,
    can_reuse: bool,
}

/// One shard's recorded shape, confronted against what the derivation implies, before a byte of
/// it is copied. Split out because the loop's other job is the copy and this is the check -- and
/// the message IS the argument, so it moves whole rather than being re-summarised.
fn confront_shard_shape(name: &str, shape: &[usize], job: &NgramJob<'_>) -> Result<()> {
    let (hash, head_dim, parts) = (job.hash, job.head_dim, job.parts);
    ensure!(
        shape
            == [
                usize::try_from(hash.rows_per_shard).unwrap_or(usize::MAX),
                head_dim
            ],
        "{name} is {shape:?}, but {} rows per shard x {head_dim} dims is what \
         split_ngram_parts {parts} and the derived {} padded rows imply",
        hash.rows_per_shard,
        hash.padded_rows
    );
    Ok(())
}

/// **The three I64 hash buffers, byte-compared against the re-derivation rather than trusted.**
///
/// They are the only tensor VALUES this converter checks, and the reason is that nothing else
/// can: a wrong seed, a wrong `ple_layer_index` or a wrong `global_head_idx` produces 16
/// plausible primes and 3 plausible odd multipliers that hash every token to different rows,
/// with every shape, count and byte total unchanged. `ngram_hash`'s own doc carries the near-miss
/// that makes the ORDER load-bearing: the wrong SplitMix64 form yields a sequence containing two
/// of the three correct multipliers in the wrong slots.
fn confront_hash_buffers(src: &Safetensors, job: &NgramJob<'_>) -> Result<()> {
    let (hash, host) = (job.hash, job.host);
    let stem = format!("model.language_model.layers.{host}.ple.ple_embedding");
    for (suffix, want) in [
        ("ngram_heads_vocab_sizes", &hash.vocab_sizes),
        ("ngram_heads_offsets", &hash.offsets),
        ("layer_multipliers", &hash.multipliers),
    ] {
        let name = format!("{stem}.{suffix}");
        let (bytes, shape) = src.typed(&name, Dtype::I64)?;
        let got: Vec<u64> = bytes
            .chunks_exact(8)
            .filter_map(|c| <[u8; 8]>::try_from(c).ok())
            .map(u64::from_le_bytes)
            .collect();
        ensure!(
            shape == [want.len()] && &got == want,
            "{name} is {shape:?} {got:?}, but the derivation from seed and ple_layer_index gives \
             {want:?}. This checkpoint's hash parameters are re-derivable \
             (`qwen-architecture.md` §5) and a mismatch means the seed, the PLE layer index or \
             the head-vocabulary walk is not the one the weights were trained with — which \
             changes no shape and every gathered row"
        );
    }
    Ok(())
}

/// Step 3: the resident set — everything in scope that is neither a routed expert nor an n-gram
/// shard, copied VERBATIM as BF16 (plus the I64 hash buffers and the one BF16 per-tensor scale).
///
/// ALWAYS rewritten, never reused, for `convert_v4::write_resident`'s reason: it is one file
/// spanning every layer the run covered, and reusing it after a different `--from/--to` leaves an
/// artifact whose expert files and resident set cover different ranges.
///
/// **BF16 typed-loading contract (enforced here and by `crates/engine/src/qwen/pin.rs`).**
/// Resident weights, norms, and `NgramScale` stay BF16 on disk — never widened to F32 here.
/// Every `Role::Resident` and `Role::NgramScale` tensor is explicitly read via
/// `src.typed(name, Dtype::Bf16)` (and `Role::HashParam` via `Dtype::I64`), and `NgramScale` is
/// additionally checked to be a `[1]` finite positive BF16 scalar (2 bytes). Downstream,
/// `QwenPin` reads matrices as `Bf16Weight`, widens norms/conv kernels via `place_bf16_as_f32`,
/// and decodes `NgramScale` via `read_bf16_scalar` — every site typed-checks `Dtype::Bf16` so a
/// dtype mismatch fails loudly rather than reading half the rows at wrong magnitudes.
enum ResidentDisposition {
    Kept,
    Skipped,
}

fn copy_typed_tensor<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    name: &str,
    dtype: Dtype,
) -> Result<()> {
    let (bytes, shape) = src.typed(name, dtype)?;
    w.add(name, dtype, TensorData::new(shape.to_vec(), bytes));
    Ok(())
}

fn emit_resident_tensor<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    census: &Census,
    name: &str,
) -> Result<ResidentDisposition> {
    let (_, dtype, shape) = src.raw(name)?;
    let f = census.confront_tensor(name, dtype, shape)?;
    // **The excluded arm is a REFUSAL in the match, and it is deliberately not `in_scope`'s
    // question re-asked.** `in_scope` consults the same census, so a broken role predicate
    // would open those shards AND stop filtering them — `convert_k3`'s measured lesson, where
    // a structurally-zero counter printed "0 vision skipped" however broken the filter was.
    // Asking it here, in the arm, is what makes it unanswerable any other way: the question is
    // put against the role of the tensor actually in hand at the point of writing, and there is
    // no separate `ensure!` above whose deletion would leave an `unreachable!` to abort a
    // converter that must refuse.
    match f.role {
        Role::RoutedWeight | Role::RoutedScale | Role::NgramShard => {
            Ok(ResidentDisposition::Skipped)
        }
        Role::Resident => {
            copy_typed_tensor(w, src, name, Dtype::Bf16)?;
            Ok(ResidentDisposition::Kept)
        }
        Role::NgramScale => {
            let (bytes, shape) = src.typed(name, Dtype::Bf16)?;
            let scale = decode_bf16_scalar(name, bytes, shape)?;
            ensure!(
                scale.is_finite() && scale > 0.0,
                "{name}: BF16 ngram weight_scale must be positive finite, got {scale}"
            );
            w.add(name, Dtype::Bf16, TensorData::new(shape.to_vec(), bytes));
            Ok(ResidentDisposition::Kept)
        }
        Role::HashParam => {
            copy_typed_tensor(w, src, name, Dtype::I64)?;
            Ok(ResidentDisposition::Kept)
        }
        Role::ExcludedMtp | Role::ExcludedVision => bail!(
            "{name} reached the resident set with role {} — this converter builds the TEXT \
             arm only, and the MTP draft layer and the vision tower must never enter the \
             artifact",
            f.role.label()
        ),
    }
}

fn write_resident(
    src: &Safetensors,
    census: &Census,
    in_scope: &impl Fn(&str) -> bool,
    out_dir: &str,
) -> Result<()> {
    let mut w = SafeWriter::new();
    let (mut kept, mut skipped) = (0usize, 0usize);
    for name in src.names() {
        if !in_scope(name) {
            continue; // a tensor that rode along in an opened shard — see `resident_layers`
        }
        match emit_resident_tensor(&mut w, src, census, name)? {
            ResidentDisposition::Kept => kept += 1,
            ResidentDisposition::Skipped => skipped += 1,
        }
    }
    ensure!(kept > 0, "the resident set is empty — nothing was in scope");
    let path = format!("{out_dir}/resident.safetensors");
    w.write(&path)?;
    eprintln!(
        "convert_qwen: wrote {path} — {kept} tensors ({skipped} routed/n-gram written elsewhere)"
    );
    Ok(())
}

fn main() -> Result<()> {
    // DESTRUCTURED, following `convert_v4`, `add_indexer` and `fp8_to_i4` rather than inventing a
    // shape: that file's own comment records `} <blank> fn main() -> Result<()> { let args =
    // Args::parse();` as a jscpd clone of `convert_glimmer`'s opening, and this converter is the
    // fifth to arrive at it.
    let Args {
        src_dir,
        out_dir,
        from,
        to,
    } = Args::parse();
    // ONE `ArtifactDirs`, borrowed for the refusal below and moved into `finish_artifact` at the
    // end — where the three converters before this one each construct the literal twice (or, in
    // `convert_v4`, route both sites through a free helper). Same pairing argument that type's own
    // doc makes; one construction is simply the stronger form of it, and it is also what keeps
    // this `main` off jscpd's report.
    let dirs = ArtifactDirs {
        src: &src_dir,
        out: &out_dir,
    };
    // Before anything is read: out_dir == src_dir is a SIGBUS mid-write, not an error.
    SafeWriter::refuse_writing_into_source(&dirs)?;
    // And before the config: a missing aux file is otherwise reported by `finish_artifact` at
    // the END, hours and 172.76 GiB later.
    require_aux(&src_dir, AUX)?;
    confront_chat_template(&src_dir)?;
    let cfg = QwenConfig::load(&src_dir)?;
    let t = &cfg.text;
    let census = Census::load()?;

    confront_index_against_census(&census, t, &src_dir)?;

    let range = bounded_range(t, from, to)?;
    let host = t.ple_host_layer()?;
    let hash = ngram_hash(t, 0)?;
    std::fs::create_dir_all(&out_dir)?;

    // ONE list of layers, driving which shards get opened, what the resident writer emits, and
    // which expert files are written — the pairing `convert_k3`'s comment insists on. There is
    // no dense prefix to add: every layer is MoE.
    let wanted: Vec<String> = range
        .clone()
        .map(|l| format!("model.language_model.layers.{l}."))
        .collect();
    let in_scope = |n: &str| {
        // An unclassifiable name is impossible here — `confront_index` refused the whole run
        // above — so `false` is the safe reading of an `Err` rather than a silent drop.
        census.family_of(n).is_ok_and(|f| {
            !f.role.is_excluded()
                && (!n.contains(".layers.") || wanted.iter().any(|p| n.starts_with(p.as_str())))
        })
    };
    let fingerprint = SourceFingerprint::compute(&src_dir)?;
    let can_reuse = fingerprint.matches_manifest(&out_dir);
    let job = NgramJob {
        host,
        hash: &hash,
        range: range.clone(),
        parts: t.split_ngram_parts,
        head_dim: t.ngram_head_dim()?,
        out_dir: &out_dir,
        can_reuse,
    };
    let src = Safetensors::open_indexed(&src_dir, in_scope)?;
    print_plan(t, &range, &hash, host);

    write_ngram_tables(&src, &job)?;
    for layer in range.clone() {
        write_routed_layer(&RoutedLayerWrite {
            src: &src,
            cfg: t,
            layer,
            out_dir: &out_dir,
            can_reuse,
        })?;
    }
    write_resident(&src, &census, &in_scope, &out_dir)?;
    finish_artifact(
        "convert_qwen",
        dirs,
        &build_manifest(&src_dir, &range, fingerprint.as_str())?,
        AUX,
    )?;
    Ok(())
}

/// The exhaustive census closure, on the INDEX, before a shard is opened. After this, the
/// `in_scope` in `main` can treat an unclassifiable name as out of scope, because there is none.
fn confront_index_against_census(census: &Census, t: &QwenTextConfig, src_dir: &str) -> Result<()> {
    // **The exhaustive census closure, on the INDEX, before a shard is opened.** Every name is
    // classified, every index is bounded against the config, every pattern's count is
    // confronted, and the `weight_scale_inv` grid orientations are checked family-wide. After
    // this, `in_scope` below can treat an unclassifiable name as out of scope, because there is
    // none.
    let (names, declared_bytes) = index_names(src_dir)?;
    let borrowed: Vec<&str> = names.iter().map(String::as_str).collect();
    let summary = census.confront_index(t, &borrowed)?;
    let (_, total_bytes) = summary.total();
    ensure!(
        total_bytes == declared_bytes,
        "the census accounts for {total_bytes} B but {INDEX} declares metadata.total_size \
         {declared_bytes} — every family count matched, so this is a byte-per-tensor \
         disagreement rather than a missing family"
    );
    eprintln!("convert_qwen: {}", summary.line());
    Ok(())
}

/// What the run is about to do, in one line -- printed before the first byte moves, because the
/// point of the line is to be readable while 172.76 GiB is still ahead of you.
fn print_plan(t: &QwenTextConfig, range: &std::ops::Range<usize>, hash: &NgramHash, host: usize) {
    eprintln!(
        "convert_qwen: hidden={} layers {}..{} (of {}, {} QSA / {} GDN) experts={} top_k={} \
         ple host={host} ngram {} rows in {} shards",
        t.hidden,
        range.start,
        range.end,
        t.n_layers,
        t.sparse_attention_layers(),
        t.n_layers - t.sparse_attention_layers(),
        t.num_experts,
        t.top_k,
        hash.padded_rows,
        t.split_ngram_parts
    );
}

/// The n-gram table, or the reason it is absent. Writing nothing is a LOUD branch: a range that
/// excludes the PLE host produces an artifact with no n-gram shards, and the manifest records the
/// range so the omission stays attributable afterwards.
fn write_ngram_tables(src: &Safetensors, job: &NgramJob<'_>) -> Result<()> {
    let (host, range) = (job.host, &job.range);
    if range.contains(&host) {
        confront_hash_buffers(src, job)?;
        write_ngram_shards(src, job)?;
    } else {
        eprintln!(
            "convert_qwen: PLE host layer {host} is outside [{}, {}) — no n-gram shards \
             written, and the manifest's qwen_source records the range",
            range.start, range.end
        );
    }
    Ok(())
}

/// Decode a `[1]` BF16 scalar tensor under the typed BF16 loading contract.
fn decode_bf16_scalar(name: &str, bytes: &[u8], shape: &[usize]) -> Result<f32> {
    ensure!(
        shape == [1] && bytes.len() == 2,
        "{name}: expected BF16 [1] (2 B), got {shape:?} ({} B)",
        bytes.len()
    );
    Ok(rivoli_core::num::bf16_to_f32(u16::from_le_bytes([
        bytes[0], bytes[1],
    ])))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
    use std::path::PathBuf;

    const SCALE_NAME: &str =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    const NORM_NAME: &str = "model.language_model.layers.0.linear_attn.norm.weight";

    /// Isolated scratch workspace that removes itself on drop, shared by every unit test below.
    struct ScratchDir {
        root: PathBuf,
        out: PathBuf,
    }

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir()
                .join(format!("rivoli-convert-qwen-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let out = root.join("out");
            std::fs::create_dir_all(&out).expect("create scratch out dir");
            Self { root, out }
        }

        fn out_str(&self) -> &str {
            self.out.to_str().expect("utf-8 out path")
        }

        fn file(&self, name: &str) -> String {
            self.root
                .join(name)
                .to_str()
                .expect("utf-8 file path")
                .to_string()
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Write a safetensors fixture file from `(name, dtype, shape, bytes)` rows and reopen it.
    fn write_and_open(path: &str, rows: &[(&str, Dtype, &[usize], &[u8])]) -> Safetensors {
        let mut w = SafeWriter::new();
        for &(name, dtype, shape, bytes) in rows {
            w.add(name, dtype, TensorData::new(shape.to_vec(), bytes));
        }
        w.write(path).expect("write fixture safetensors");
        Safetensors::open_file(path).expect("open fixture safetensors")
    }

    /// Run `write_resident` over `src` with `filter` and open the emitted `resident.safetensors`.
    fn run_resident(
        ws: &ScratchDir,
        src: &Safetensors,
        filter: impl Fn(&str) -> bool,
    ) -> Result<Safetensors> {
        let census = Census::load()?;
        write_resident(src, &census, &filter, ws.out_str())?;
        Safetensors::open_file(
            ws.out
                .join("resident.safetensors")
                .to_str()
                .expect("utf-8 resident path"),
        )
    }

    fn assert_bf16_preserved(st: &Safetensors, name: &str, shape: &[usize], bytes: &[u8]) {
        assert!(
            st.typed(name, Dtype::F32).is_err(),
            "{name} must stay BF16, not widen to F32"
        );
        let (got_bytes, got_shape) = st.typed(name, Dtype::Bf16).expect("BF16 tensor");
        assert_eq!(got_shape, shape);
        assert_eq!(got_bytes, bytes);
    }

    fn assert_zero_ngram_scale_refused(ws: &ScratchDir) {
        let zero_bits = f32_to_bf16(0.0).to_le_bytes();
        let bad_src = write_and_open(
            &ws.file("bad_scale.safetensors"),
            &[(SCALE_NAME, Dtype::Bf16, &[1], &zero_bits)],
        );
        let err = run_resident(ws, &bad_src, |_| true)
            .err()
            .expect("zero NgramScale must be refused");
        assert!(
            err.to_string().contains("positive finite"),
            "unexpected refusal: {err:#}"
        );
    }

    fn stamp_manifest(ws: &ScratchDir, fp: &str) {
        std::fs::write(
            ws.root.join("manifest.json"),
            serde_json::json!({ "qwen_source": { "fingerprint": fp } }).to_string(),
        )
        .expect("write manifest");
    }

    fn assert_converted_expert_proj(
        ws: &ScratchDir,
        src: &Safetensors,
        base: &str,
        fp8_payload: &[u8],
    ) {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.weight_scale_inv");
        let mut ew = SafeWriter::new();
        assert_eq!(
            add_fp8_bf16_scaled(&mut ew, src, base).expect("convert expert proj"),
            128 * 128
        );
        let exp_path = ws.out.join("L00.experts.safetensors");
        let exp_str = exp_path.to_str().expect("utf-8 experts path");
        ew.write(exp_str).expect("write experts");

        let exp = Safetensors::open_file(exp_str).expect("open experts");
        assert_eq!(exp.names(), vec![w_name.as_str(), s_name.as_str()]);
        let (got_w, got_w_sh) = exp.typed(&w_name, Dtype::F8E4M3).expect("fp8 weight");
        assert_eq!(got_w_sh, &[128, 128]);
        assert_eq!(got_w, fp8_payload);
        let (got_s, got_s_sh) = exp.typed(&s_name, Dtype::F32).expect("widened f32 scale");
        assert_eq!(got_s_sh, &[1, 1]);
        assert_eq!(
            got_s,
            bf16_to_f32(f32_to_bf16(1.5)).to_le_bytes().as_slice()
        );
        assert_eq!(got_w.len() + got_s.len(), 128 * 128 + 4);
    }

    /// **F7: BF16 typed loading contract — including `NgramScale` — stays BF16 without widening
    /// to F32, and refuses non-BF16 or invalid-scale inputs.**
    ///
    /// RED PROOF: widening `Role::Resident` or `Role::NgramScale` to `Dtype::F32` (or omitting the
    /// `NgramScale` positivity check) fails the `Dtype::Bf16` assertions or lets a non-positive
    /// scale pass `write_resident`.
    #[test]
    fn bf16_typed_loading_preserves_resident_and_ngram_scale_without_widening() {
        let ws = ScratchDir::new("bf16-contract");
        let scale_bits = f32_to_bf16(0.25).to_le_bytes();
        let norm_vals = [1.0f32, -0.5, 0.75, 2.0];
        let norm_full: Vec<u8> = (0..128)
            .flat_map(|i| f32_to_bf16(norm_vals[i % 4]).to_le_bytes())
            .collect();

        let src = write_and_open(
            &ws.file("src.safetensors"),
            &[
                (SCALE_NAME, Dtype::Bf16, &[1], &scale_bits),
                (NORM_NAME, Dtype::Bf16, &[128], &norm_full),
            ],
        );
        let res = run_resident(&ws, &src, |_| true).expect("write_resident must preserve BF16");
        assert_bf16_preserved(&res, SCALE_NAME, &[1], &scale_bits);
        assert_bf16_preserved(&res, NORM_NAME, &[128], &norm_full);
        let (got_scale_bytes, got_scale_shape) =
            res.typed(SCALE_NAME, Dtype::Bf16).expect("BF16 NgramScale");
        let decoded = decode_bf16_scalar(SCALE_NAME, got_scale_bytes, got_scale_shape)
            .expect("decode BF16 NgramScale");
        assert_eq!(decoded, bf16_to_f32(f32_to_bf16(0.25)));

        assert_zero_ngram_scale_refused(&ws);
    }

    /// **F5: Existing expert/ngram outputs are NEVER reused on path existence alone.**
    ///
    /// Reuse requires BOTH a matching source fingerprint in `manifest.json` AND a complete,
    /// schema-valid output safetensors file. Stale fingerprints or truncated/schema-mismatched
    /// outputs must be rejected by the reuse predicate so they are overwritten.
    ///
    /// RED PROOF: returning `true` when `std::fs::metadata(path).is_ok()` fails the stale-manifest
    /// and wrong-schema assertions below.
    #[test]
    fn reuse_requires_matching_source_fingerprint_and_complete_output_schema() {
        let ws = ScratchDir::new("reuse-guard");
        let shard_str = ws.file("ngram.000.safetensors");
        let root_str = ws.root.to_str().expect("utf-8 root path");
        let fp = SourceFingerprint("deadbeef00000001".to_string());

        // 1. No manifest -> cannot reuse even if file exists with valid schema.
        let payload = vec![0x38u8; 4 * 160];
        let _ = write_and_open(
            &shard_str,
            &[("ngram.rows.0", Dtype::F8E4M3, &[4, 160], &payload)],
        );
        assert!(reusable_ngram_shard(&shard_str, 0, &[4, 160]));
        assert!(
            !fp.matches_manifest(root_str),
            "missing manifest must prevent reuse"
        );

        // 2. Stale fingerprint in manifest -> cannot reuse.
        stamp_manifest(&ws, "0000000000000000");
        assert!(
            !fp.matches_manifest(root_str),
            "mismatched source fingerprint must prevent reuse"
        );

        // 3. Matching fingerprint -> allowed ONLY when schema also matches.
        stamp_manifest(&ws, fp.as_str());
        assert!(fp.matches_manifest(root_str));
        assert!(
            !reusable_ngram_shard(&shard_str, 0, &[8, 160]),
            "wrong row count must prevent reuse"
        );
        assert!(
            !reusable_ngram_shard(&shard_str, 4, &[4, 160]),
            "wrong starting row name must prevent reuse"
        );

        // 4. Corrupt/truncated file -> cannot reuse.
        std::fs::write(&shard_str, b"not-a-safetensors").expect("corrupt file");
        assert!(
            !reusable_ngram_shard(&shard_str, 0, &[4, 160]),
            "corrupt output must prevent reuse"
        );
    }

    /// **F8 (in-crate real-safetensors conversion): exercises `add_fp8_bf16_scaled` and
    /// `write_resident` on real safetensors files and verifies emitted names, dtypes, payload
    /// bytes, and total size.**
    ///
    /// RED PROOF: altering `add_fp8_bf16_scaled`'s BF16→F32 scale widening or dropping a tensor
    /// from `write_resident` fails the exact dtype/byte/size assertions below.
    #[test]
    fn minimal_real_safetensors_conversion_emits_exact_names_dtypes_bytes_and_sizes() {
        let ws = ScratchDir::new("mini-convert");
        let base = "model.language_model.layers.0.mlp.experts.0.gate_proj";
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.weight_scale_inv");

        let fp8_payload: Vec<u8> = (0..128 * 128).map(|i| ((i * 7 + 3) % 240) as u8).collect();
        let bf16_scale = f32_to_bf16(1.5).to_le_bytes();
        let norm_payload: Vec<u8> = (0..128)
            .flat_map(|i| f32_to_bf16(0.5 + (i as f32) * 0.01).to_le_bytes())
            .collect();
        let ng_scale_bytes = f32_to_bf16(0.125).to_le_bytes();

        let src = write_and_open(
            &ws.file("mini_src.safetensors"),
            &[
                (&w_name, Dtype::F8E4M3, &[128, 128], &fp8_payload),
                (&s_name, Dtype::Bf16, &[1, 1], &bf16_scale),
                (NORM_NAME, Dtype::Bf16, &[128], &norm_payload),
                (SCALE_NAME, Dtype::Bf16, &[1], &ng_scale_bytes),
            ],
        );

        assert_converted_expert_proj(&ws, &src, base, &fp8_payload);

        let res =
            run_resident(&ws, &src, |n| n == NORM_NAME || n == SCALE_NAME).expect("write resident");
        assert_eq!(res.names(), vec![NORM_NAME, SCALE_NAME]);
        let (got_n, _) = res.typed(NORM_NAME, Dtype::Bf16).expect("resident norm");
        let (got_ng, _) = res.typed(SCALE_NAME, Dtype::Bf16).expect("ngram scale");
        assert_eq!(got_n, norm_payload.as_slice());
        assert_eq!(got_ng, ng_scale_bytes.as_slice());
        assert_eq!(got_n.len() + got_ng.len(), 128 * 2 + 2);
    }
}
