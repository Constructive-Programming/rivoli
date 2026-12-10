//! `convert_glimmer` — build a Muse Glimmer-30B artifact from the HuggingFace checkpoint.
//! Ported from `old:src/bin/convert_glimmer.rs` (`wt/glimmer-s2` @ 6b7f496), comments
//! travelling with their code.
//!
//! **Default: quantizes nothing.** Glimmer ships BF16 and nothing else, so unlike GLM (fp8),
//! DeepSeek-V4 (fp8 + e8m0) and Kimi-K3 (mxfp4) there is no publisher decision to copy —
//! choosing the scales is *rivoli's* quality decision. So the default artifact is **bf16
//! verbatim**, and it is the reference arm every other rung of the ladder is measured against.
//!
//! > **AMENDED 2026-08-16 (M11), following the reference's own S4 amendment.** This said
//! > "quantizes nothing, on purpose", full stop, and deferred the fp8 pass as "the two-pass
//! > work item". `--fp8` now exists and this file is both arms — ported from the reference,
//! > which measured the pair on the old engine (its `benchmarks.md` S4 ladder: fp8-vs-bf16
//! > paired mean dNLL −0.00026, 95% CI [−0.00701, +0.00649] on the 762-token corpus — a pass,
//! > not an underpowered null). What has NOT changed: bf16 stays the DEFAULT, because it is
//! > the arm with no arithmetic of ours between the checkpoint and the kernels, and a ladder
//! > needs a rung nothing was done to. Which format ships as the default for decoding is
//! > settled by this tree re-measuring that dNLL through its own seam, not here.
//!
//! **`--fp8` costs host memory that the bf16 pass does not, and the asymmetry is structural.**
//! `SafeWriter` holds `Cow<'a, [u8]>` and `copy_verbatim` **borrows the mapped source**, so a
//! 55.7 GB bf16 resident set streams through with no host copy at all. Quantized bytes are
//! produced rather than borrowed, so `--fp8` holds ~25.2 GB before the write. That is accepted
//! for a one-off offline conversion on this host; `SafeWriter::add_quantized_fp8` carries the
//! upgrade path.
//!
//! Separate from `bin/convert` because it shares almost nothing with it: no codebook to learn,
//! no VQ encode, no fp8 dequant, no expert files at all. A dense model's artifact is one
//! `resident.safetensors` plus a manifest.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rivoli_artifact::format::meta::ArtifactRun;
use rivoli_artifact::format::{Emit, SafeWriter, Safetensors, ShardIndex};
use rivoli_artifact::glimmer::{GLIMMER_LAYER_PREFIX, GLIMMER_LAYER_TENSORS};
use rivoli_artifact::glimmer_config::GlimmerConfig;
use rivoli_artifact::tokenizer::eos_token_ids;

/// The one file carrying Muse Glimmer's stop tokens. Named because three places spell it and
/// [`eos_ids`] refuses on its contents — a literal repeated beside a check that reads it is one
/// rename away from checking a different file than the one it copies.
const GEN: &str = "generation_config.json";

/// Auxiliary files copied beside the weights. `generation_config.json` is **load-bearing and
/// not optional decoration**: it carries `eos_token_id: [200001, 200008]`, and the
/// `text_config` in `config.json` carries only the scalar `200001` (trap 13). A run that took
/// EOS from the config would stop on one of the two.
///
/// Every entry is refused BEFORE any weight is read (`ArtifactRun::preflight`), not only the two
/// whose loss has already cost a round (`generation_config.json`'s two-element `eos_token_id`,
/// trap 13; `chat_template.jinja`, which drifted for months because it lived only upstream).
/// Until 2026-12-10 this file pre-checked that hand-kept two-of-four subset, so a missing
/// tokenizer refused only after the 53 GB write.
const AUX: [&str; 4] = [
    "tokenizer.json",
    "tokenizer_config.json",
    GEN,
    "chat_template.jinja",
];

#[derive(Parser)]
#[command(about = "Build a Muse Glimmer artifact (bf16 verbatim, or --fp8) from an HF checkpoint")]
struct Args {
    /// The HF checkpoint directory: `config.json` + `model.safetensors.index.json` + shards.
    src_dir: String,
    /// Where to write `resident.safetensors` and `manifest.json`.
    out_dir: String,
    /// Quantize the per-layer projections to fp8-e4m3 at `FP8_BLOCK`. `embed_tokens`,
    /// `lm_head` and every norm are unaffected — see [`is_layer_proj`].
    #[arg(long)]
    fp8: bool,
}

/// The EOS ids `generation_config.json` carries, refusing a file that exists and says nothing.
///
/// **PRESENCE WAS CHECKED AND CONTENT WAS NOT, and that left trap 13 live in a worse spelling.**
/// The aux pre-check refuses a MISSING file — and in the old tree its own Glimmer fixture wrote
/// `generation_config.json` as `{}`, which passes that check, copies into the artifact, and
/// yields the engine's tokenizer **no ids at all**. The whole response there is one
/// `warn!("decode won't stop on EOS")`, after which `eos.contains(&t)` is false for every token
/// and generation runs to `ngen` every time. That is not hypothetical damage: it is the exact
/// signature behind that tree's `benchmarks.md` retraction, where across 56 runs not one
/// terminated naturally and the model drifted into list scaffolding and then looped.
///
/// So a port does not "stop on one of the two" — it stops on NONE, and it says so in a log line
/// nobody reads three hours into a convert. Checked here rather than in `artifact/tokenizer.rs`
/// because that path is shared with three other models and its tolerance is theirs to keep;
/// this binary converts one checkpoint and knows what that checkpoint has to carry.
///
/// **Non-empty, NOT "exactly two".** Glimmer's file carries `[200001, 200008]`, but pinning the
/// count here would over-fit: the pair is a fact about this checkpoint, not a rule about the
/// architecture. What is architectural is that a decode with zero stop tokens cannot terminate.
fn eos_ids(dir: &str) -> Result<Vec<u32>> {
    // **The ENGINE's parser, not a second one.** In the reference this was fifteen lines
    // re-spelling `Tokenizer::load_eos`, with a comment asserting the two "match" — a claim the
    // shared function makes structural rather than asserted (review, 2026-08-13). What belongs
    // here is the REFUSAL: `artifact/tokenizer.rs` is shared with three other models and warns
    // rather than failing, which is its call to keep; this binary converts one checkpoint and
    // knows what that checkpoint has to carry.
    let ids = eos_token_ids(dir)?;
    ensure!(
        !ids.is_empty(),
        "{dir}/{GEN} carries no usable `eos_token_id`. The file exists, so the aux check is \
         satisfied and the artifact would ship — with NO stop token, which makes every decode \
         run to its token limit (glimmer trap 13). Glimmer's is `[200001, 200008]`",
    );
    Ok(ids)
}

/// Every guard that must fire before a single tensor is read, in the order it can fire.
///
/// This function is exactly "what is checked before the 53 GB write"; the directory and aux
/// checks have already passed in [`rivoli::convert::run`].
///
/// Returns the ids, because the converter's last act is comparing the artifact's against them.
fn refuse_before_writing(run: &ArtifactRun<'_>) -> Result<(GlimmerConfig, Vec<u32>)> {
    let src_dir = run.dirs.src;
    // Parsed, and therefore validated, before a single tensor is read: `GlimmerConfig` is
    // where the layer/RoPE pairing invariant and the width checks live, and a checkpoint that
    // fails them must not produce a half-written artifact.
    let cfg = GlimmerConfig::load(src_dir)?;
    // AFTER the config so `vocab` is available, and still before any tensor is read — nothing
    // between the two touches the checkpoint. The bound is what separates "at least one number
    // parses" from "at least one token this model can emit": an id past the vocabulary is a
    // stop token no argmax can ever return, which is the same unstoppable decode one layer down
    // (review, 2026-08-13).
    let ids = eos_ids(src_dir)?;
    for &id in &ids {
        ensure!(
            (id as usize) < cfg.text.vocab,
            "eos_token_id {id} is past this model's vocabulary of {} — no argmax can return it, \
             so it is a stop token that never fires",
            cfg.text.vocab
        );
    }
    // PRINTED, not just checked. The ids decide whether a decode can terminate at all, they
    // live in an aux file rather than in the manifest, and the operator running this has the
    // checkpoint in front of them — so the one line that lets them notice a wrong set is worth
    // more here than after a decode has run to its token limit.
    eprintln!("convert_glimmer: eos_token_id {ids:?}");
    // The config the checks validated IS the config the manifest is built from — one
    // parse, one value; a second read is the changed-during-the-run class this file's
    // own EOS re-check paragraph treats as real (review 2026-08-16).
    Ok((cfg, ids))
}

/// How many tensors the checkpoint's INDEX declares as vision, which is what makes the
/// exclusion an observation rather than an assumption.
///
/// **Counted from the index, NOT from the opened shards.** `open_indexed` selects whole SHARDS
/// containing at least one wanted tensor, and the `want` predicate excludes vision — so a shard
/// holding only vision tensors is never opened and its tensors never appear in `src.names()`.
/// Counting them there under-reports by however many such shards the checkpoint happens to
/// have, which makes the number a function of its shard boundaries rather than of the model.
/// The fixture is single-shard so it could not show this; review found it 2026-08-11, and the
/// count is the whole reason [`is_vision`] exists as a named predicate.
fn vision_count(src_dir: &str) -> Result<usize> {
    Ok(ShardIndex::read(src_dir)?
        .names()
        .filter(|n| is_vision(n))
        .count())
}

/// Every tensor the decode path cannot run without, by NAME, before the write.
///
/// Checked here rather than left to the pin: a missing `lm_head` in a partial checkpoint would
/// otherwise surface as a pin-time "tensor not found" long after the 55 GB write.
///
/// **Twelve** tensors per layer: five attention projections (q/k/v/o and the sigmoid gate),
/// three MLP (gate/up/down), four norms — [`GLIMMER_LAYER_TENSORS`] is the list and it is
/// `[&str; 12]`. The reference's comment here said "Nine ... five projections, four norms" and
/// so omitted the whole MLP; the loop always covered them, because it iterates the constant
/// rather than a count. Reconciled against the shipped checkpoint 2026-08-14: 52 x 12 + 3
/// model-level = 627 text tensors, and 627 + 809 vision = the index's 1436.
fn ensure_complete(names: &Names<'_>, n_layers: usize) -> Result<()> {
    for required in [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    ] {
        ensure!(
            names.has(required),
            "the checkpoint has no {required} — this is not a complete Glimmer text model"
        );
    }
    for l in 0..n_layers {
        for t in GLIMMER_LAYER_TENSORS {
            let n = format!("{GLIMMER_LAYER_PREFIX}.{l}.{t}.weight");
            ensure!(names.has(&n), "the checkpoint has no {n}");
        }
    }
    Ok(())
}

/// Every tensor name the opened shards hold, in [`Safetensors::names`]' sorted order — which is
/// the order the tensor pass adds them in, and so the order of the artifact's data offsets.
///
/// One value for the three passes that read it (the pre-pass quantization count, the write,
/// the completeness sweep), borrowed from the source rather than copied into owned `String`s:
/// the names live exactly as long as the shards they index.
struct Names<'a>(Vec<&'a str>);

impl<'a> Names<'a> {
    /// The only constructor, so the order is always `Safetensors::names`' sort.
    fn of(src: &'a Safetensors) -> Self {
        Self(src.names())
    }

    fn iter(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.0.iter().copied()
    }

    fn has(&self, name: &str) -> bool {
        self.0.contains(&name)
    }
}

/// **The all-or-nothing check, made BEFORE the pass rather than after it** (review,
/// 2026-08-16). `is_layer_proj` is a pure predicate over `names`, and `names` is complete
/// at the call site, so the same claim the post-pass `ensure!` makes is decidable now — for
/// free, in milliseconds, instead of after ~34 GB of owned bytes and a multi-hour
/// quantization pass. That ordering is this file's own discipline (`refuse_before_writing`);
/// the post-pass check stays, because this one says the NAMES imply the count and that one
/// says the loop actually took the branch.
///
/// Returns the expected count so the post-pass check judges the same number this one did.
fn refuse_partial_quantization(names: &Names<'_>, cfg: &GlimmerConfig, fp8: bool) -> Result<usize> {
    let want_quantized = expected_quantized(&cfg.text, fp8)?;
    let projs = names.iter().filter(|n| is_layer_proj(n)).count();
    ensure!(
        projs * usize::from(fp8) == want_quantized,
        "this checkpoint has {projs} layer projections; its {} layers imply {want_quantized}",
        cfg.text.n_layers
    );
    Ok(want_quantized)
}

fn main() -> Result<()> {
    rivoli::convert::run("convert_glimmer", &AUX, |args: &Args, run| {
        let (cfg, ids) = refuse_before_writing(&run)?;
        let skipped = vision_count(run.dirs.src)?;
        std::fs::create_dir_all(run.dirs.out)?;

        // ONE predicate driving both which shards are opened and what is written — the pairing
        // `convert_k3` records as having broken from the other end, where the resident pass looped
        // over every tensor in every opened shard and so made the artifact a function of the
        // checkpoint's shard boundaries rather than of the request.
        let want = |n: &str| !is_vision(n);
        let src = Safetensors::open_indexed(run.dirs.src, want)?;

        let names = Names::of(&src);
        let want_quantized = refuse_partial_quantization(&names, &cfg, args.fp8)?;
        // The one pass over the sorted names, in [`Names`]' order — the order of the artifact's
        // data offsets: norms widened, projections quantized under `--fp8`, everything else bf16.
        let work = names.iter().filter(|n| !is_vision(n));
        let emit = |n| (n, Emit::for_bf16(is_norm(n), args.fp8 && is_layer_proj(n)));
        let (w, counts) = SafeWriter::emit_all(&src, work.map(emit))?;
        // **The count is asserted, not printed and trusted.** `is_layer_proj` is two string
        // predicates over names this binary does not control; if either ever stopped matching, the
        // artifact would come out with some projections bf16 and some fp8, and the pin's header
        // loop would refuse it — correctly, but hours later and with a message about one tensor
        // rather than about the pass that skipped it.
        //
        // **The expected count is DERIVED, not the literal `8`** (review, 2026-08-16) — see
        // [`expected_quantized`], which is the one spelling of that arithmetic both this check and
        // [`refuse_partial_quantization`] judge against.
        //
        // Guarded on `args.fp8` rather than carrying an `else { 0 }` arm: `fp8` is only counted
        // when the pass's `args.fp8 &&` chose `QuantizeFp8`, so that arm could never fail — and
        // its failure message names a flag the run did not pass.
        if args.fp8 {
            ensure!(
                counts.fp8 == want_quantized,
                "--fp8 quantized {} tensors; this checkpoint's {} layers imply {want_quantized}",
                counts.fp8,
                cfg.text.n_layers
            );
        }
        ensure_complete(&names, cfg.text.n_layers)?;

        let out = format!("{}/resident.safetensors", run.dirs.out);
        w.write(&out).with_context(|| format!("write {out}"))?;
        eprintln!(
            "convert_glimmer: {} tensors bf16 verbatim, {} projections quantized to fp8, {} norms \
             widened to f32, {skipped} vision tensors skipped -> {out}",
            counts.verbatim, counts.fp8, counts.widened
        );

        // The manifest is the checkpoint's own `config.json` plus the `format` section, so
        // `GlimmerConfig::load` reads the artifact exactly as it read the source — the wrapper and
        // its `text_config` intact, which is what `arch::from_manifest_str` needs.
        //
        // No provenance stamp: the artifact is the whole checkpoint, and nothing reads a range.
        run.finish_from_config(rivoli_artifact::quant::FP8_BLOCK, [])?;
        // **AGAIN, against the ARTIFACT, and this tree's `finish_artifact` does NOT already
        // establish it.** That function now refuses an aux file that is missing or zero-length
        // after the copy — the old tree's warn-and-continue defect is fixed at the shared function
        // — so what is left is the gap between "a non-empty file arrived" and "the ids the engine
        // will read are the ids this run validated". `std::fs::copy` of a source that changed
        // during a three-hour run reproduces neither, and the engine reads the ARTIFACT's copy and
        // never the source's. Compared as parsed ids rather than bytes because that is the thing
        // the decode depends on; the two are the same file in every non-pathological case.
        //
        // Found by review 2026-08-13 in the reference, against a version whose test already
        // asserted the artifact-side property while the shipped binary only asserted the
        // source-side one.
        let placed = eos_ids(run.dirs.out)?;
        ensure!(
            placed == ids,
            "the artifact's eos_token_id is {placed:?} but the checkpoint's is {ids:?} — the aux \
             copy did not reproduce the file the engine will read"
        );
        Ok(())
    })
}

/// The vision tower, its adapter and its projector — **out of scope, skipped explicitly.**
///
/// Explicitly, and the count is printed, which is what turns "the vision half was excluded"
/// from an assumption into an observation.
///
/// > **CORRECTED 2026-08-11**, by review. This said the text side is "selected by a positive
/// > predicate below, so an unrecognised vision tensor would simply not be copied". **The
/// > predicate is `|n| !is_vision(n)` — negative**, and the real behaviour is the inverse of
/// > what that argued: a fourth vision prefix would be copied verbatim INTO the artifact and
/// > counted as text. In the old tree `tests/glimmer_names.rs` is what actually catches that,
/// > by restating these three prefixes and reconciling 627 + 809 against the shipped index —
/// > so the guard exists, it is just not the one this comment claimed. **That gate has not
/// > been ported** (the shipped index is not on this machine); it arrives with the real
/// > checkpoint work, and until then this class is open (PORT NOTE 2026-08-16).
fn is_vision(name: &str) -> bool {
    name.starts_with("model.vision_tower.")
        || name.starts_with("model.vision_adapter.")
        || name.starts_with("model.vision_projection")
}

/// Norms are widened bf16 -> f32; everything else is copied verbatim.
///
/// Every architecture in this engine reads its norm weights as f32 (`add_widened`'s doc lists
/// them), so this follows the house convention rather than inventing one. It is also cheap:
/// **4** norms per layer plus the final one — 209 tensors, ~5.5 MB widened, against 55.7 GB
/// of weights. (Said 5 until review corrected it 2026-08-11; the count that matters is
/// asserted, as `L * 4 + 1`, by `crates/cli/tests/glimmer_convert.rs`.)
///
/// **Matched on the tail, not on a `layers.N.` prefix**, so the model-level `norm.weight` and
/// the four per-layer `*_layernorm.weight` take the same path — `"…layernorm.weight"` ends
/// with `"norm.weight"`, so one suffix covers both and a second clause for the layer norms
/// would be dead. Glimmer's QK-norm is weightless and ships no tensor, so there is nothing
/// else this can catch today; if one ever appears it is a norm and this is still right.
fn is_norm(name: &str) -> bool {
    name.ends_with("norm.weight")
}

/// The eight per-layer projections — everything `--fp8` quantizes, and nothing else.
///
/// **`embed_tokens` and `lm_head` are deliberately NOT here**, though they are 5.380 GB of the
/// 55.712: requantizing two tensors read once per token each is its own quality question with
/// a dNLL measurement attached, and this pass does not take it up.
///
/// Composed from two existing predicates rather than listing eight suffixes, which would be a
/// fourth spelling of [`GLIMMER_LAYER_TENSORS`]; the count assertion at the call site is what
/// makes "these are the eight" an observation.
fn is_layer_proj(name: &str) -> bool {
    name.starts_with(GLIMMER_LAYER_PREFIX) && !is_norm(name)
}

/// How many tensors `--fp8` must quantize: the rank-2 entries of [`GLIMMER_LAYER_TENSORS`],
/// times the layer count. Zero without the flag.
///
/// **DERIVED, never the literal `8`.** The rank is the same discriminator
/// `geometry::layer_bytes`, `pin::layer_tails`, `pin::check_layer_headers` and
/// `glimmer_anchor::stored` all branch on, so this joins those four rather than becoming a
/// fifth authority on how many projections a layer has — which is precisely the extra
/// spelling [`is_layer_proj`]'s own doc declines to add.
fn expected_quantized(
    cfg: &rivoli_artifact::glimmer_config::GlimmerTextConfig,
    fp8: bool,
) -> Result<usize> {
    if !fp8 {
        return Ok(0);
    }
    let mut per_layer = 0usize;
    for t in GLIMMER_LAYER_TENSORS {
        per_layer += usize::from(cfg.layer_tensor_shape(t)?.len() == 2);
    }
    Ok(per_layer * cfg.n_layers)
}
