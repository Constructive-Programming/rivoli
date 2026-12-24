//! `convert_qwen` — a Qwen-arm FP8 checkpoint → a rivoli artifact, for every member the arm
//! admits. **The member is read from the source `config.json`'s ROOT pair** (the shared sniff,
//! `schema::arch_of_artifact`), never from a flag: a flag naming the model is a flag that can
//! disagree with the weights. A pair that resolves to no Qwen member is refused, and from there
//! the run is member-generic: the member's census table (`Census::of::<M>()`, which also lists the
//! files copied beside the weights) and its config wrapper (`QwenWrapper<M>`).
//!
//! **Nothing is re-quantized.** The sources ship block-128 fp8-e4m3 on their routed experts and a
//! per-TENSOR fp8 scale on their n-gram table; both are formats this engine already reads, so every
//! weight byte is copied, and the scale grids reach the artifact as F32 — widened where the member
//! ships BF16 grids, copied where it ships F32 ([`routed::ScaleGrid`], chosen by the census table's
//! `routed_scale`). Re-rounding a published 8-bit source introduces error a gate would then have
//! to bound, which is `convert_k3`/`convert_v4`'s argument.
//!
//! **The census IS the exclusion list, and it is exhaustive both ways.** Before a shard is
//! opened, every name in the source index is collapsed to one of the member's
//! `tensor-families.tsv` patterns, its indices are bounded against the CONFIG (so
//! `layers.2.ple.*` is refused even though `layers.{L}.ple.*` is a real family — trap T12), and
//! every pattern's observed count is confronted with the table's. The vision families are
//! excluded by NAME, from the table's status column, with their tensor and byte totals printed,
//! never by a prefix glob and never as "everything else". A name matching no pattern is a hard
//! error, which is how an upstream revision that ADDS a family becomes loud. After the writers,
//! the tensors the artifact holds are confronted with the tensors the index has in scope, so a
//! writer cannot drop a carried tensor behind a balanced census.
//!
//! **What this converter checks that a generic copy would not:**
//!
//! * The routed scale grids' orientation is **per projection**: `down_proj` has the transpose of
//!   `gate_proj`/`up_proj`'s grid. Building one orientation for all three hands every 128x128 tile
//!   a different tile's scale with no crash and no length error, so [`routed::add_fp8_scaled`]
//!   derives the grid from each weight's own shape and refuses the transposed one by name.
//! * The n-gram table is **ordered row ranges**, not a matrix: a decode gathers rows per token, so
//!   the shards are copied verbatim in index order and asserted to tile `[0, padded_rows)` exactly.
//! * The three I64 hash buffers are passed through **and byte-compared** against
//!   `census::qwen::ngram_hash`'s re-derivation: a wrong seed or a wrong `global_head_idx` hashes
//!   every token to the wrong rows and changes no shape.
//! * Where a member ships its chat template **in two homes** (`chat_template.jinja` and
//!   `tokenizer_config.json`'s `chat_template` key), both are pinned equal at convert time —
//!   a hand-ported template is how GLM's drifted to another family's role framing.
//!
//! **The MTP draft layer is one more layer.** The checkpoint ships it as `mtp.layers.0.*` plus a few
//! `mtp.*` tensors of its own. It is written through the decoder's two writers into
//! `<out>/drafter/`, as the layer after the decoder's last ([`artifact_name`]), so an engine that
//! does not draft never opens it. Like the resident set it belongs to every run, whatever the
//! `--from/--to` range.
//!
//! **The manifest keeps `text_config` intact**, like `convert_k3`'s: `QwenWrapper` descends
//! through it and the document ROOT is the only level that names the architecture, so a
//! converter that helpfully flattened the nesting would produce an artifact the engine refuses
//! on its own manifest.
//!
//! Plans of record: `docs/investigations/qwen-flash-next-port.md` (stage S4) and
//! `docs/investigations/qwen4-35b-a3b-port.md` (stage Q4).

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rivoli::convert::RangeFlags;
use rivoli_artifact::arch::Arch;
use rivoli_artifact::census::qwen::{Census, CensusMember, NgramHash, Role, ngram_hash};
use rivoli_artifact::format::meta::ArtifactRun;
use rivoli_artifact::format::set::qwen_source;
use rivoli_artifact::format::{Dtype, SafeWriter, Safetensors, ShardIndex, TensorData};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::member::{FlashNext, Qwen4Moe, QwenMember};
use rivoli_artifact::qwen_config::{QwenTextConfig, QwenWrapper};
use rivoli_artifact::schema::{arch_of_artifact, load_config};
use std::ops::Range;

// `#[path]` because a plain `mod x;` in a bin's root file resolves to `src/bin/x.rs`, which cargo
// would discover as its own binary.
#[path = "convert_qwen/ngram.rs"]
mod ngram;
#[path = "convert_qwen/routed.rs"]
mod routed;
#[cfg(test)]
#[path = "convert_qwen/tests.rs"]
mod tests;

use ngram::write_ngram_tables;
use routed::{ScaleGrid, write_routed_layer};

const TOOL: &str = "convert_qwen";

/// Everything needed to validate, reuse, or write one layer's routed expert shard.
struct RoutedLayerWrite<'a> {
    src: &'a Safetensors,
    cfg: &'a QwenTextConfig,
    layer: usize,
    out_dir: &'a str,
    can_reuse: bool,
    grid: ScaleGrid,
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
    hash: NgramHash,
    range: Range<usize>,
    parts: usize,
    head_dim: usize,
    out_dir: &'a str,
    /// The layers whose files are this source's ([`SourceFingerprint::recorded_layers`]).
    reusable: Range<usize>,
}

/// The one PLE layer's ORDINAL within `ple_layer_ids` — not its `layer_idx`, which is 1. At
/// ordinal 0 the derivation reproduces the checkpoint's hash buffers (`ngram_hash`'s doc).
const PLE_ORDINAL: u64 = 0;

impl<'a> NgramJob<'a> {
    fn new(plan: &ArtifactPlan<'a>, reusable: Range<usize>) -> Result<Self> {
        let t = plan.cfg;
        Ok(Self {
            host: t.ple_host_layer()?,
            hash: ngram_hash(t, PLE_ORDINAL)?,
            range: plan.range.clone(),
            parts: t.split_ngram_parts,
            head_dim: t.ngram_head_dim()?,
            out_dir: plan.out_dir,
            reusable,
        })
    }

    /// Whether files holding `layer`'s tensors are this source's, from an earlier run.
    fn may_reuse(&self, layer: usize) -> bool {
        self.reusable.contains(&layer)
    }
}

/// What the writers need once the census has closed the index: the member's config, census and
/// grid path, the layers this run covers, and the two directories.
struct ArtifactPlan<'a> {
    cfg: &'a QwenTextConfig,
    census: &'a Census,
    grid: ScaleGrid,
    range: Range<usize>,
    src_dir: &'a str,
    out_dir: &'a str,
}

/// A number of tensors: what the index holds in scope for a run, and what the written files hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct TensorCount(usize);

impl TensorCount {
    /// The tensors a safetensors file on disk holds, read back from its header — what was
    /// written, rather than what a writer meant to write.
    fn held_in(path: &str) -> Result<Self> {
        Ok(Self(Safetensors::open_file(path)?.names().len()))
    }
}

impl std::ops::AddAssign for TensorCount {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl std::fmt::Display for TensorCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} tensors", self.0)
    }
}

/// **The artifact holds as many tensors as the index has in scope.** The census closes the INDEX
/// before a byte moves; this closes the ARTIFACT's COUNT after the writers: `emitted` is the sum
/// of the tensors each written file holds, read back from its header, and each writer walks its
/// own list (the projections, the shard count, the resident roles), so a list or a writer step
/// that lost an entry writes fewer and one that wrote an entry twice writes more.
///
/// A count, not a name set: the n-gram writer renames what it carries (`…shard_{s}.weight` becomes
/// `ngram.rows.{row}`), so the two sides share no names there. A name swapped for another at an
/// equal count is not this check's to see; every tensor a writer emits it first reads from the
/// source by name, and the census has bounded those names before this runs.
fn ensure_conserved(consumed: TensorCount, emitted: TensorCount) -> Result<()> {
    ensure!(
        emitted == consumed,
        "the written files hold {emitted} but the source index has {consumed} in scope for this run. \
         Fewer means a writer dropped a tensor the census classified as carried, more means one was \
         written twice or without being in scope, behind a census whose every count balanced"
    );
    Ok(())
}

/// `Tokenizer::load`'s two vocabulary files, by the names it opens; it prefers the first whenever
/// both are present.
const HF_VOCAB: &str = "tokenizer.json";
const TIKTOKEN_VOCAB: &str = "tiktoken.model";
/// The template's file home; a member whose aux list carries it has its two homes confronted.
const CHAT_TEMPLATE: &str = "chat_template.jinja";

/// **A tiktoken member's artifact must not hold a `tokenizer.json`.** `Tokenizer::load` takes
/// `tokenizer.json` whenever one is present, so a stale one in the output directory (a resumed
/// directory, or one another member's convert wrote into) would decode this artifact with a
/// vocabulary its checkpoint does not ship, and nothing at load would say so. The converse needs
/// no refusal: a `tiktoken.model` beside a `tokenizer.json` member's artifact is never read.
fn refuse_shadowed_vocabulary(aux: &[&str], out_dir: &str) -> Result<()> {
    let shadow = std::path::Path::new(out_dir).join(HF_VOCAB);
    ensure!(
        !aux.contains(&TIKTOKEN_VOCAB) || !shadow.exists(),
        "{} would shadow this artifact's {TIKTOKEN_VOCAB}: `Tokenizer::load` prefers \
         {HF_VOCAB} whenever both are present, so the artifact would decode with a vocabulary \
         its checkpoint does not ship. Remove it, or convert into a fresh directory",
        shadow.display()
    );
    Ok(())
}

/// The source index every converter in this tree selects shards by.
const INDEX: &str = "model.safetensors.index.json";

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Parser)]
#[command(
    name = "convert_qwen",
    about = "Qwen-arm FP8 checkpoint → a rivoli artifact; the member is read from config.json's \
             root pair (fp8 experts copied verbatim, scale grids carried as f32, the MTP draft \
             layer into drafter/, vision excluded by name)"
)]
struct Args {
    /// The checkpoint directory: config.json, model.safetensors.index.json, the *.safetensors
    /// shards, and the member's tokenizer files copied into the artifact.
    src_dir: String,

    /// Artifact directory to write. Created if absent. An existing per-layer expert file or
    /// n-gram shard is reused only when the directory's manifest.json records its layer as converted
    /// from this same source; a run killed before it writes the manifest therefore starts over.
    out_dir: String,

    #[command(flatten)]
    range: RangeFlags,
}

/// **The chat template ships TWICE and the two must be the same template.**
///
/// `chat_template.jinja` is the file; `tokenizer_config.json`'s `chat_template` key is the same
/// text as a JSON string. They agree byte-for-byte in the pinned revision, with no trailing
/// newline on either side, and that agreement is what lets the port copy either one instead of
/// hand-porting, which is where GLM drifted to another family's role framing.
/// So the agreement is asserted at convert time rather than recorded in prose: if a future
/// revision lets them diverge, the port must choose deliberately, and this refusal is what makes
/// it choose.
///
/// Compared with trailing newlines trimmed from BOTH sides and both raw lengths named in the
/// refusal, because "which of the two is longer" is the actionable half. The trim is not what makes
/// the pinned revision agree — it already does, exactly — it is there so that a re-export adding a
/// newline to one home reads as the formatting artefact it is rather than as a divergence.
fn confront_chat_template(src_dir: &str) -> Result<()> {
    let jinja_path = format!("{src_dir}/{CHAT_TEMPLATE}");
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
        "{CHAT_TEMPLATE} ({} B) and tokenizer_config.json's `chat_template` ({} chars) are \
         not the same template. They agree byte-for-byte in the pinned revision, and copying \
         either one is only safe while they do — a hand-ported template is how GLM's drifted to \
         another family's role framing",
        jinja.len(),
        embedded.len()
    );
    Ok(())
}

/// Stable FNV-1a fingerprint of the source checkpoint: the bytes of its `config.json` and
/// `model.safetensors.index.json`, and the name, size and modification time of every shard. The
/// two files alone do not name a checkpoint: a fine-tune or a new upload with the same layout has
/// the same ones. A copy that does not keep the times only costs a rewrite.
struct SourceFingerprint(String);

impl SourceFingerprint {
    fn compute(src_dir: &str) -> Result<Self> {
        let mut buf = Vec::new();
        for name in ["config.json", INDEX] {
            let path = format!("{src_dir}/{name}");
            buf.extend(std::fs::read(&path).with_context(|| format!("read {path}"))?);
            buf.push(0);
        }
        buf.extend(shard_stamps(src_dir)?.join("\n").into_bytes());
        Ok(Self(format!("{:016x}", rivoli_core::hash::fnv1a(&buf))))
    }

    fn as_str(&self) -> &str {
        &self.0
    }

    /// The layers `out_dir/manifest.json` records as converted from this same source: the only
    /// ones whose files a run may reuse. Empty when the manifest is missing, unreadable as JSON or
    /// another source's. A file outside the range can be another checkpoint's, left there by an
    /// earlier run, with the same names and shapes.
    fn recorded_layers(&self, out_dir: &str) -> Result<Range<usize>> {
        let path = format!("{out_dir}/manifest.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0..0),
            Err(e) => return Err(e).with_context(|| format!("read {path}")),
        };
        let doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let block = &doc["qwen_source"];
        let edge = |i: usize| block["layers"][i].as_u64().unwrap_or(0);
        // The draft layer extends a range that reaches it. A narrower range leaves it out, and it
        // is written again.
        let end = edge(1) + u64::from(block["draft_layer"].as_u64() == Some(edge(1)));
        Ok(match block["fingerprint"].as_str() == Some(self.as_str()) {
            true => edge(0) as usize..end as usize,
            false => 0..0,
        })
    }
}

/// The name, size and modification time of every shard in `src_dir`, sorted by name.
fn shard_stamps(src_dir: &str) -> Result<Vec<String>> {
    let mut stamps = Vec::new();
    for entry in std::fs::read_dir(src_dir).with_context(|| format!("list {src_dir}"))? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "safetensors") {
            // Followed, not the entry's own: a Hub cache holds links to its shards.
            let meta = std::fs::metadata(&path).with_context(|| format!("stat {path:?}"))?;
            let time = meta.modified()?;
            stamps.push(format!("{:?} {} {time:?}", path.file_name(), meta.len()));
        }
    }
    stamps.sort();
    Ok(stamps)
}

/// Set a manifest aside whose files this run is about to overwrite with another source's. Left in
/// place, it would vouch for the mix if this run is killed before it writes its own.
fn withdraw_manifest(out_dir: &str) -> Result<()> {
    let path = format!("{out_dir}/manifest.json");
    match std::fs::rename(&path, format!("{path}.stale")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(e).with_context(|| format!("set the stale {path} aside"))
        }
        Err(_) => Ok(()),
        Ok(()) => {
            eprintln!(
                "{TOOL}: {path} describes another source or range and is now {path}.stale; do not \
                 put it back once this run has written a file"
            );
            Ok(())
        }
    }
}

/// The source's spelling of the draft layer's own prefix.
const DRAFT_PREFIX: &str = "mtp.layers.0.";

/// Where the draft layer's two files go, under the artifact directory.
const DRAFT_DIR: &str = "drafter/";

/// The layer number the draft layer has in the artifact, one past the decoder's last, when the
/// checkpoint ships one. The config refuses more than one (`QwenTextConfig`'s validation).
fn draft_layer(cfg: &QwenTextConfig) -> Option<usize> {
    (cfg.mtp_num_hidden_layers > 0).then_some(cfg.n_layers)
}

/// The prefix of layer `layer`'s names in the artifact, and in the source for a decoder layer.
fn layer_prefix(layer: usize) -> String {
    format!("model.language_model.layers.{layer}.")
}

/// A source tensor's name in the artifact: its own, except that the draft layer becomes the layer
/// after the decoder's last, which is where the engine's per-layer code looks for it.
fn artifact_name(cfg: &QwenTextConfig, name: &str) -> String {
    match name.strip_prefix(DRAFT_PREFIX) {
        Some(tail) => layer_prefix(cfg.n_layers) + tail,
        None => name.to_string(),
    }
}

/// Whether the resident writer copied a tensor or left it to the streamed writers.
enum ResidentDisposition {
    Kept,
    Skipped,
}

fn copy_typed_tensor<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    (name, written_as): (&str, &str),
    dtype: Dtype,
) -> Result<()> {
    let (bytes, shape) = src.typed(name, dtype)?;
    w.add(written_as, dtype, TensorData::new(shape.to_vec(), bytes));
    Ok(())
}

fn emit_resident_tensor<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    plan: &ArtifactPlan<'_>,
    name: &str,
) -> Result<ResidentDisposition> {
    let (_, dtype, shape) = src.raw(name)?;
    let f = plan.census.confront_tensor(name, dtype, shape)?;
    let written_as = artifact_name(plan.cfg, name);
    let names = (name, written_as.as_str());
    // **The excluded arm is a REFUSAL in the match, and it is deliberately not `in_scope`'s
    // question re-asked.** `in_scope` consults the same census, so a broken role predicate
    // would open those shards AND stop filtering them — `convert_k3`'s measured lesson, where
    // a structurally-zero counter printed "0 vision skipped" however broken the filter was.
    // Asking it here, in the arm, is what makes it unanswerable any other way: the question is
    // put against the role of the tensor actually in hand at the point of writing, and there is
    // no separate `ensure!` above whose deletion would leave an `unreachable!` to abort a
    // converter that must refuse.
    match f.layout_role() {
        Role::RoutedWeight | Role::RoutedScale | Role::NgramShard => {
            Ok(ResidentDisposition::Skipped)
        }
        Role::Resident => {
            copy_typed_tensor(w, src, names, Dtype::Bf16)?;
            Ok(ResidentDisposition::Kept)
        }
        Role::NgramScale => {
            let (bytes, shape) = src.typed(name, Dtype::Bf16)?;
            let scale = decode_bf16_scalar(name, bytes, shape)?;
            ensure!(
                scale.is_finite() && scale > 0.0,
                "{name}: BF16 ngram weight_scale must be positive finite, got {scale}"
            );
            copy_typed_tensor(w, src, names, Dtype::Bf16)?;
            Ok(ResidentDisposition::Kept)
        }
        Role::HashParam => {
            copy_typed_tensor(w, src, names, Dtype::I64)?;
            Ok(ResidentDisposition::Kept)
        }
        Role::Mtp | Role::ExcludedVision => bail!(
            "{name} reached the resident set with role {} — this converter builds the TEXT \
             arm only, and the vision tower must never enter the artifact",
            f.role.label()
        ),
    }
}

/// Step 3: one resident set, the decoder's or (`dir` [`DRAFT_DIR`]) the draft layer's: everything in scope that is neither a routed expert nor an n-gram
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
fn write_resident(
    src: &Safetensors,
    plan: &ArtifactPlan<'_>,
    in_scope: &impl Fn(&str) -> bool,
    dir: &str,
) -> Result<TensorCount> {
    let mut w = SafeWriter::new();
    let (mut kept, mut skipped) = (0usize, 0usize);
    for name in src.names() {
        if !in_scope(name) {
            continue; // a tensor that rode along in an opened shard — see `resident_layers`
        }
        match emit_resident_tensor(&mut w, src, plan, name)? {
            ResidentDisposition::Kept => kept += 1,
            ResidentDisposition::Skipped => skipped += 1,
        }
    }
    ensure!(kept > 0, "the resident set is empty — nothing was in scope");
    let path = format!("{}/{dir}resident.safetensors", plan.out_dir);
    w.write(&path)?;
    eprintln!("{TOOL}: wrote {path} — {kept} tensors ({skipped} routed/n-gram written elsewhere)");
    TensorCount::held_in(&path)
}

/// The member, from the source's root pair; a pair that names no Qwen member is refused before
/// any member's census, aux list or config wrapper is consulted.
fn main() -> Result<()> {
    let args = Args::parse();
    match arch_of_artifact(&args.src_dir)? {
        Arch::QwenFlashNext => convert::<FlashNext>(&args),
        Arch::Qwen4Moe => convert::<Qwen4Moe>(&args),
        other => bail!(
            "{}/config.json's root pair names {other:?}, which is not a member of the Qwen arm \
             this converter reads ({:?}, {:?})",
            args.src_dir,
            FlashNext::ARCH,
            Qwen4Moe::ARCH
        ),
    }
}

/// The refusals owed before a weight is read, once `main`'s root-pair sniff has named the member
/// (it must come first: the member decides the aux list). Cheapest first from there: the shared
/// preflight (an `out` that is the `src`, a missing aux file — otherwise reported at the END,
/// hours later), then the two that depend on the member's aux list.
fn preflight<'a, M: CensusMember>(args: &'a Args) -> Result<ArtifactRun<'a>> {
    let aux = M::TABLE.aux_files();
    let run = ArtifactRun::preflight(TOOL, &args.src_dir, &args.out_dir, aux)?;
    refuse_shadowed_vocabulary(aux, run.dirs.out)?;
    // Confronted exactly when copied: a template file in the artifact that disagrees with its
    // embedded copy is the drift this check exists for, and a member that copies none has none.
    if aux.contains(&CHAT_TEMPLATE) {
        confront_chat_template(run.dirs.src)?;
    }
    Ok(run)
}

/// One member's whole convert: the refusals, the census closure, then [`write_artifact`].
fn convert<M: CensusMember>(args: &Args) -> Result<()> {
    let run = preflight::<M>(args)?;
    let cfg: QwenWrapper<M> = load_config(run.dirs.src)?;
    let census = Census::of::<M>()?;
    let grid = ScaleGrid::of(census.table().routed_scale())?;
    eprintln!(
        "{TOOL}: member {} ({}), chain {}",
        M::ROOT_ARCHITECTURE,
        M::ROOT_MODEL_TYPE,
        grid.chain()
    );
    let index = confront_index_against_census(&census, &cfg.text, run.dirs.src)?;
    let plan = ArtifactPlan {
        cfg: &cfg.text,
        census: &census,
        grid,
        // MoE runs on EVERY layer, so unlike `convert_k3` there is no dense-prefix floor.
        range: args.range.layers(0..cfg.text.n_layers)?,
        src_dir: run.dirs.src,
        out_dir: run.dirs.out,
    };
    let names: Vec<&str> = index.names().collect();
    let provenance = write_artifact(&plan, &names)?;
    run.finish_from_config(FP8_BLOCK, [("qwen_source", provenance)])
}

/// Which of the decoder's tensors this run carries: ONE list of layers, driving which shards get opened, what the
/// resident writer emits, which expert files are written, and the in-scope count — the pairing
/// `convert_k3`'s comment insists on. Non-layer tensors are always in scope; excluded roles never, and
/// the draft layer has its own scope ([`draft_scope`]).
fn layer_scope<'a>(census: &'a Census, range: &Range<usize>) -> impl Fn(&str) -> bool + 'a {
    let wanted: Vec<String> = range.clone().map(layer_prefix).collect();
    // An unclassifiable name is impossible here — the census closure refused the whole run
    // before this — so `false` is the safe reading of an `Err` rather than a silent drop.
    move |n: &str| {
        census.family_of(n).is_ok_and(|f| {
            !f.role.is_excluded()
                && f.role != Role::Mtp
                && (!n.contains(".layers.") || wanted.iter().any(|p| n.starts_with(p.as_str())))
        })
    }
}

/// The draft layer's tensors: every `mtp.*` one, when the config declares the layer.
fn draft_scope<'a>(plan: &ArtifactPlan<'a>) -> impl Fn(&str) -> bool + 'a {
    let (census, shipped) = (plan.census, draft_layer(plan.cfg).is_some());
    move |n: &str| shipped && census.family_of(n).is_ok_and(|f| f.role == Role::Mtp)
}

/// Steps 1-3 and the conservation check, over the index's `names`; the `qwen_source` provenance
/// block the manifest carries.
fn write_artifact(plan: &ArtifactPlan<'_>, names: &[&str]) -> Result<serde_json::Value> {
    let (decoder, draft) = (layer_scope(plan.census, &plan.range), draft_scope(plan));
    let in_scope = |n: &str| decoder(n) || draft(n);
    let consumed = TensorCount(names.iter().filter(|&&n| in_scope(n)).count());
    std::fs::create_dir_all(plan.out_dir)?;
    let fingerprint = SourceFingerprint::compute(plan.src_dir)?;
    let job = NgramJob::new(plan, fingerprint.recorded_layers(plan.out_dir)?)?;
    let src = Safetensors::open_indexed(plan.src_dir, in_scope)?;
    print_plan(plan.cfg, &job);
    if job.reusable.is_empty() {
        withdraw_manifest(plan.out_dir)?;
    }

    let mut emitted = write_streamed(&src, &job, plan.cfg, plan.grid)?;
    emitted += write_resident(&src, plan, &decoder, "")?;
    if draft_layer(plan.cfg).is_some() {
        emitted += write_resident(&src, plan, &draft, DRAFT_DIR)?;
    }
    ensure_conserved(consumed, emitted)?;
    Ok(provenance(plan, &fingerprint))
}

/// The `qwen_source` block: the member's chain, the layers covered, and the source fingerprint a
/// resumed run reads back before it reuses a file (`SourceFingerprint::recorded_layers`).
/// `num_hidden_layers` is deliberately left alone — `layer_types`, `ple_layer_ids` and
/// `full_attention_interval` are all indexed by the REAL layer id, so renumbering a partial
/// artifact as a small MODEL would mis-key every one of them.
fn provenance(plan: &ArtifactPlan<'_>, fingerprint: &SourceFingerprint) -> serde_json::Value {
    let mut block = qwen_source(plan.src_dir, plan.range.clone(), plan.grid.chain());
    block["fingerprint"] = fingerprint.as_str().into();
    block["draft_layer"] = draft_layer(plan.cfg).into();
    block
}

/// Steps 1 and 2: the n-gram shards, every routed layer in the run's range, and the draft layer;
/// the tensors their files hold.
fn write_streamed(
    src: &Safetensors,
    job: &NgramJob<'_>,
    cfg: &QwenTextConfig,
    grid: ScaleGrid,
) -> Result<TensorCount> {
    let mut emitted = write_ngram_tables(src, job)?;
    let draft = draft_layer(cfg);
    if draft.is_some() {
        std::fs::create_dir_all(format!("{}/{DRAFT_DIR}", job.out_dir))?;
    }
    for layer in job.range.clone().chain(draft) {
        emitted += write_routed_layer(&RoutedLayerWrite {
            src,
            cfg,
            layer,
            out_dir: job.out_dir,
            can_reuse: job.may_reuse(layer),
            grid,
        })?;
    }
    Ok(emitted)
}

/// The exhaustive census closure, on the INDEX, before a shard is opened; the index, for the
/// run's in-scope count. After this, [`layer_scope`] can treat an unclassifiable name as out of
/// scope, because there is none.
fn confront_index_against_census(
    census: &Census,
    t: &QwenTextConfig,
    src_dir: &str,
) -> Result<ShardIndex> {
    // Every name is classified, every index is bounded against the config, every pattern's count
    // is confronted, and the `weight_scale_inv` grid orientations are checked family-wide.
    // The index rather than the shard headers, and BEFORE any shard is opened: it is megabytes
    // against the checkpoint's gigabytes, it lists every tensor including the ones in shards this
    // run will never open, and it is therefore the only place the closure can be exhaustive.
    let index = ShardIndex::read(src_dir)?;
    let declared_bytes = index.total_size()?;
    let borrowed: Vec<&str> = index.names().collect();
    let summary = census.confront_index(t, &borrowed)?;
    let (_, total_bytes) = summary.total();
    ensure!(
        total_bytes == declared_bytes,
        "the census accounts for {total_bytes} B but {INDEX} declares metadata.total_size \
         {declared_bytes} — every family count matched, so this is a byte-per-tensor \
         disagreement rather than a missing family"
    );
    eprintln!("{TOOL}: {}", summary.line());
    Ok(index)
}

/// What the run is about to do, in one line -- printed before the first byte moves, because the
/// point of the line is to be readable while the whole checkpoint is still ahead of you.
fn print_plan(t: &QwenTextConfig, job: &NgramJob<'_>) {
    eprintln!(
        "{TOOL}: hidden={} layers {}..{} (of {}, {} QSA / {} GDN) experts={} top_k={} \
         ple host={} ngram {} rows in {} shards",
        t.hidden,
        job.range.start,
        job.range.end,
        t.n_layers,
        t.sparse_attention_layers(),
        t.n_layers - t.sparse_attention_layers(),
        t.num_experts,
        t.top_k,
        job.host,
        job.hash.padded_rows,
        job.parts
    );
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
