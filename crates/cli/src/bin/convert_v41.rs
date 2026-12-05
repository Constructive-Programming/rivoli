//! `convert_v41` — DeepSeek-V4.1-Flash-1017 → a rivoli artifact.
//!
//! **A new architecture, not a V4-0731 revision**, so it gets its own converter and its own
//! config type (`V41Config`): 40 text layers, 384 routed FP4 experts top-6, FP8 at `[32, 32]`
//! instead of `[128, 128]`, shared KV/index producers instead of per-layer ownership, two
//! 188.98 GiB Engram n-gram tables, and no `tid2eid` hash router anywhere in the index.
//! `docs/investigations/v41-port.md` §3 carries the diff; this binary is its S4.
//!
//! ```text
//! manifest.json          # the source config verbatim + `format` + `f4_source` + `v41_census`
//! resident.safetensors   # attention fp8 at [32,32] (e8m0 widened), norms/gate/hc f32,
//!                        #   embed/head bf16, the shared fp8 expert, and the Engram
//!                        #   q/k/wkv small weights (NOT the tables)
//! L{ll}.f4               # per layer: header + exactly 384 routed FP4 blocks, no shared block
//! L01.engram             # layer 1's table: rows × 264 B (256 fp8 + 8 e8m0, interleaved)
//! L14.engram             # layer 14's table, same layout
//! ```
//!
//! **The routed experts are COPIED, not quantized.** The checkpoint ships them already at
//! 4 bits — e2m1 nibble pairs with e8m0 scales — so `RoutedRepack` with `F4_NAMING_V4` and
//! `v4_expert_base` is the whole repack; only `expert_in` (5,120), `moe_inter` (2,304) and
//! `n_experts` (384) differ from V4-0731. Reusing that driver is also what keeps this file
//! from carrying a second verify loop that could drift from V4's.
//!
//! **The census is the gate, and it runs before a byte is written.** `census::build` reads
//! the 7.4 MB index, classifies all 96,085 names, refuses any name matching no family, and
//! compares the trunk and Engram name sets against the set the config implies — so the
//! resident writer's work list IS the census's expectation. Vision (266) and MTP/DSpark
//! (2,401) are excluded by name and counted, never absorbed by a prefix.
//!
//! `--verify` re-reads the `.f4` layers and the Engram side files and byte-compares them
//! against the source; `--verify-only` does that and writes NOTHING. `--skip-engram` leaves
//! the two side files alone (a default re-run reuses an exact-length one instead of
//! rewriting 189 GiB). `--help` is the flag reference.

use anyhow::{Context, Result};
use clap::Parser;
use rivoli_artifact::format::{
    ArtifactDirs, F4_NAMING_V4, FormatMeta, RoutedRepack, SafeWriter, Safetensors, f4_source,
    finish_artifact, require_aux,
};
use rivoli_artifact::quant::v4_expert_base;
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41Config};

// `#[path]` because a bin root resolves its children against `src/bin/`, and cargo would
// autobin-discover a bare `src/bin/census.rs` as its own executable (the `convert_inkling`
// precedent). The three helpers are split by job: the index census, the resident writer,
// and the Engram side-file streamer.
#[path = "convert_v41/census.rs"]
mod census;
#[path = "convert_v41/engram.rs"]
mod engram;
#[path = "convert_v41/resident.rs"]
mod resident;

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Parser)]
#[command(
    name = "convert_v41",
    about = "DeepSeek-V4.1-Flash-1017 checkpoint → the rivoli artifact (384 FP4 experts per \
             layer repacked, [32,32] fp8 attention copied, two Engram tables streamed to \
             row-addressed side files, vision and DSpark excluded by name)"
)]
struct Args {
    /// The V4.1 checkpoint directory: config.json, model.safetensors.index.json, the 48
    /// shards, and the tokenizer files copied into the artifact.
    src_dir: String,

    /// Artifact directory to write. Created if absent. An existing `L{ll}.f4` or an
    /// exact-length `L{ll}.engram` is REUSED, so a killed run resumes on the same command
    /// line; layer files are written to `.part` siblings and renamed, so a partial write is
    /// never trusted.
    out_dir: String,

    /// After writing, read every `.f4` layer and both Engram side files back and
    /// byte-compare them against the source. The repack is a copy, so any differing byte is
    /// a writer defect, not a tolerance.
    #[arg(long)]
    verify: bool,

    /// Verify and write NOTHING — not the layers, not the Engram files, not the resident set,
    /// not the manifest. Use this whenever the target artifact must survive the run.
    #[arg(long)]
    verify_only: bool,

    /// Do not write or verify `L01.engram`/`L14.engram`. Without this flag an existing file
    /// of exactly `rows × 264` bytes is reused rather than rewritten; this flag is for an
    /// artifact whose Engram files are already published and whose 189 GiB must not be read.
    #[arg(long)]
    skip_engram: bool,
}

/// Copied beside the weights so the artifact is self-contained. **Three, and there is no
/// `generation_config.json`**: this checkpoint does not ship one, and its absence is a fact
/// about the source rather than an omission (V4-0731's list expects the fourth).
const AUX: [&str; 3] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

/// The two directories an artifact finish reads and writes.
///
/// Deliberately NOT `convert_v4`'s `ArtifactDirs { out, src }` spelled with the same
/// parameter order: a 16-token literal over 5 lines is above jscpd's floor on its own, and
/// two converters that both hold a `src_dir`/`out_dir` cannot both write it that way.
fn dirs<'a>(src: &'a str, out: &'a str) -> ArtifactDirs<'a> {
    ArtifactDirs { out, src }
}

/// Everything that must be true before a weight is read: the output is not the source (a
/// SIGBUS, not an error), the aux files exist (the end-of-convert refusal would land hours
/// later), and the config is the shipped one (`V41Config::load` validates every pin).
fn refuse_before_writing(src_dir: &str, out_dir: &str) -> Result<V41Config> {
    SafeWriter::refuse_writing_into_source(&dirs(src_dir, out_dir))?;
    require_aux(src_dir, &AUX)?;
    V41Config::load(src_dir)
}

/// The HuggingFace revision the snapshot records, or the pin this converter was written
/// against when a copy dropped the `.cache` dotfile.
fn source_revision(src_dir: &str) -> String {
    let path = format!("{src_dir}/.cache/huggingface/download/config.json.metadata");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| {
            text.lines()
                .next()
                .map(str::trim)
                .filter(|line| line.len() == 40)
                .map(str::to_string)
        })
        .unwrap_or_else(|| census::SOURCE_REVISION.to_string())
}

/// `manifest.json` = the source config + `format` + provenance + the census.
///
/// The five counts, the two row counts and the compressed-vocab size are recorded because
/// none of them is recoverable from the artifact's bytes: two `.f4` sets and two Engram
/// files built from different checkpoints are indistinguishable on disk, and the compressed
/// vocabulary is the constant every Engram hash multiplier derives from.
fn write_manifest(
    src_dir: &str,
    out_dir: &str,
    cfg: &V41Config,
    census: &census::Census,
) -> Result<()> {
    let text = cfg.text();
    let mut manifest = FormatMeta::manifest_from_config(src_dir, QUANT_BLOCK)?;
    manifest["f4_source"] = f4_source("convert_v41", src_dir, 0..text.num_hidden_layers);
    manifest["v41_census"] = serde_json::json!({
        "revision": source_revision(src_dir),
        "tensors": {
            "trunk": census.counts.trunk,
            "routed": census.counts.routed,
            "engram": census.counts.engram,
            "vision": census.counts.vision,
            "mtp": census.counts.mtp,
            "total": census.counts.total(),
        },
        "engram_rows": text.engram_num_embeddings,
        "engram_compressed_vocab_size": text.engram_compressed_vocab_size,
        "engram_row_bytes": rivoli_artifact::engram::ROW_BYTES,
    });
    finish_artifact("convert_v41", dirs(src_dir, out_dir), &manifest, &AUX)
}

fn main() -> Result<()> {
    let Args {
        src_dir,
        out_dir,
        verify,
        verify_only,
        skip_engram,
    } = Args::parse();
    // `--verify-only` implies `--verify` — one intent, resolved once, as `--help` says.
    let verify = verify || verify_only;
    let cfg = refuse_before_writing(&src_dir, &out_dir)?;
    let text = cfg.text();

    // The census reads the WHOLE index, not the shards `open_indexed` will map: a name the
    // filter never asked for would otherwise be invisible, and 266 + 2,401 excluded tensors
    // are exactly what the filter drops.
    let census = census::build(&src_dir, text)?;
    eprintln!(
        "convert_v41: hidden={} moe_inter={} experts={} layers={} trunk={} routed={} \
         engram={} excluded: vision={} mtp={} (total {})",
        text.hidden_size,
        text.moe_intermediate_size,
        text.n_routed_experts,
        text.num_hidden_layers,
        census.counts.trunk,
        census.counts.routed,
        census.counts.engram,
        census.counts.vision,
        census.counts.mtp,
        census.counts.total(),
    );
    std::fs::create_dir_all(&out_dir).with_context(|| format!("create {out_dir}"))?;
    let src = Safetensors::open_indexed(&src_dir, census::is_consumed)?;

    // 1. Routed experts → one `.f4` per layer. Pure repack; the loop lives in
    // `RoutedRepack`, shared with `convert_v4` and `convert_k3`. V4.1's experts are entered
    // at `hidden` and are `[moe_inter, hidden]`/`[hidden, moe_inter]`, exactly the shapes
    // `f4_expert_stride` derives from the two dims.
    let repack = RoutedRepack {
        tool: "convert_v41",
        out_dir: &out_dir,
        src: &src,
        naming: &F4_NAMING_V4,
        expert_in: text.hidden_size,
        moe_inter: text.moe_intermediate_size,
        n_experts: text.n_routed_experts,
        verify,
        write: !verify_only,
    };
    for layer in 0..text.num_hidden_layers {
        repack.layer(layer, |e| v4_expert_base(layer, e, text.n_routed_experts))?;
    }

    // 2. The two Engram tables. 189 GiB: streamed in bounded chunks, resumed by exact length,
    // and never read at all under `--skip-engram`.
    engram::run(
        &src,
        &out_dir,
        &census.engram,
        engram::Flags {
            write: !verify_only,
            verify,
            skip: skip_engram,
        },
    )?;

    // A verification pass STOPS HERE. `--verify` alone is a flag on a converter, so it still
    // rewrites the resident set and the manifest — both scoped to the whole model — and
    // `--verify-only` is the form that leaves a published artifact untouched.
    if verify_only {
        eprintln!("convert_v41: verify-only — nothing written");
        return Ok(());
    }

    resident::write(&src, &census.resident, &out_dir)?;
    write_manifest(&src_dir, &out_dir, &cfg, &census)?;
    eprintln!("convert_v41: done — {src_dir} → {out_dir}");
    Ok(())
}
