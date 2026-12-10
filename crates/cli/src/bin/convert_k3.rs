//! `convert_k3` — the Kimi-K3 checkpoint → a rivoli `.f4` artifact. Ported from
//! `k3:src/bin/convert_k3.rs`, comments travelling with their code.
//!
//! **The routed experts are a REPACK, not a quantization.** K3 ships its 896 experts per
//! layer already at 4 bits — OCP MX e2m1 nibbles with e8m0 group scales, `group_size: 32` —
//! which is byte-for-byte what rivoli's `.f4` container holds. Verified against the
//! checkpoint's own shard headers (`crates/artifact/tests/k3_names.rs`): the source is
//! `[o_dim, i_dim/2]` packed and `[o_dim, i_dim/32]` scales, exactly `f4_row_bytes` and
//! `f4_groups`, so each projection is two `copy_from_slice`s. Nothing is fit, nothing is
//! re-rounded, and no error is introduced — the same argument `convert_v4` makes, and the
//! reason re-quantizing a 4-bit source into int3-vq is not on the table (PPL 73.43,
//! `old:docs/investigations/int4-scales.md`).
//!
//! **What differs from `convert_v4`, and it is all naming and widths:**
//!
//! * Experts are entered at the **3584 latent** (`routed_expert_hidden_size`), not at
//!   `hidden_size` 7168. That is `F4Expert::expert_in`, and binding `hidden` there would
//!   produce a self-consistent file with every stride 2x wrong.
//! * Tensors are `<proj>.weight_packed` / `<proj>.weight_scale`, both `U8` — `F4_NAMING_K3`.
//! * Every text-side name carries a `language_model.model.` prefix that no document
//!   mentioned before the shipped index was read (2026-08-10).
//! * There is **no shared block** in `.f4` and none is wanted: K3's shared expert is one
//!   fused BF16 MLP at full width (`[7168, 6144]`), trunk-side, resident.
//! * Layer **0 is dense** (`first_k_dense_replace: 1`) and has no experts at all, so the
//!   routed set is layers 1..93.
//!
//! **The manifest keeps `text_config` intact.** `K3Config` descends through it and the
//! wrapper is the only level that names the architecture, so a converter that helpfully
//! flattened the nesting would produce an artifact the engine refuses on its own manifest.

use anyhow::{Result, ensure};
use clap::Parser;
use rivoli::convert::{RangeFlags, RepackFlags};
use rivoli_artifact::format::{
    ExpertShape, F4_NAMING_K3, RoutedRepack, SafeWriter, Safetensors, TensorData, f4_source,
};
use rivoli_artifact::k3_config::{K3Config, K3TextConfig};
use rivoli_artifact::quant::{FP8_BLOCK, K3_TEXT_PREFIX, k3_expert_base};
use std::ops::Range;

/// The files copied beside the weights, checked against the source before the convert starts
/// and copied when it ends — ONE list, so the check and the copy cannot drift.
///
/// > **CORRECTED 2026-08-16, on first contact with the real checkpoint.** This was
/// > `["tokenizer.json", "tokenizer_config.json"]` and named a file **Kimi-K3 does not ship**,
/// > so the converter could not finish against the real source at all. It survived every gate
/// > because `k3_convert.rs`'s fixture wrote a `tokenizer.json` of its own — a fixture free to
/// > invent its inputs proves the tool agrees with the fixture. Full account:
/// > `docs/investigations/k3-first-checkpoint.md` §3.
///
/// Each entry carries something no other file in the artifact does:
/// * `tiktoken.model` — the vocabulary. K3's tokenizer is tiktoken, not HuggingFace JSON.
/// * `tokenizer_config.json` — the 16 `added_tokens_decoder` ids. `tiktoken.model` stops at
///   163583, so K3's XTML framing tokens (`<|open|>`, `<|sep|>`, `<|close|>`,
///   `<|end_of_msg|>`) exist ONLY here.
/// * `generation_config.json` — `eos_token_id` 163586, read by `Tokenizer::load` from this
///   exact filename. The old comment claimed K3 ships none; it does.
///
/// No `chat_template.jinja`: that one genuinely does not exist. The checkpoint ships
/// `encoding_k3.py` instead, and `--port` refuses rather than hand-porting it.
const AUX: &[&str] = &[
    "tiktoken.model",
    "tokenizer_config.json",
    "generation_config.json",
];

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Parser)]
#[command(
    name = "convert_k3",
    about = "Kimi-K3 checkpoint → the rivoli .f4 artifact (MXFP4 experts repacked, BF16 \
             trunk copied verbatim)"
)]
struct Args {
    /// The Kimi-K3 checkpoint directory: config.json, model.safetensors.index.json, the
    /// `*.safetensors` shards, and the tokenizer files copied into the artifact.
    src_dir: String,

    /// Artifact directory to write. Created if absent; an existing `L{ll}.f4` is REUSED
    /// rather than rewritten, so a killed run resumes on the same command line.
    out_dir: String,

    #[command(flatten)]
    repack: RepackFlags,
}

/// Tensors that belong to the routed expert set, i.e. the ones `.f4` carries and the
/// resident safetensors must NOT duplicate.
///
/// A substring test on `.experts.` would also catch `shared_experts`, which is exactly
/// backwards: the shared MLP is trunk-side and MUST stay resident. Hence the anchored
/// `.experts.` under `block_sparse_moe`.
fn is_routed(name: &str) -> bool {
    name.contains("block_sparse_moe.experts.")
}

/// Is this tensor part of the multimodal front end?
///
/// Skipped explicitly rather than by omission: `vision_tower` (27 blocks) and
/// `mm_projector` are SIBLINGS of `language_model` in the name tree, so a filter phrased as
/// "not under language_model" would drop nothing, and copying everything would carry a
/// vision tower this engine has no path for. `quantization_config.ignore` names both,
/// which is the one part of that block worth believing.
///
/// **No byte figure here on purpose.** An earlier draft in the k3 tree said "~600 MB"; the
/// vendored `tensor-families.tsv` records `?` for every vision shape, so there is nothing
/// in this repo to derive it from and an estimate stated as a measurement is the defect
/// this port keeps catching.
fn is_vision(name: &str) -> bool {
    name.starts_with("vision_tower.") || name.starts_with("mm_projector.")
}

/// The layer range this run covers, refused before a single tensor is read.
/// A function of the TEXT config: the dense prefix has no experts, so the floor of the range
/// is `first_k_dense_replace`, not 0.
fn bounded_range(k3: &K3TextConfig, flags: &RangeFlags) -> Result<Range<usize>> {
    // `first_k_dense_replace` is the floor, not 0. Layer 0 ships `mlp.{gate,up,down}_proj`
    // and no experts, so `--from 0` would ask `F4Expert` for tensors that do not exist — a
    // confusing "tensor not found" instead of the real answer, which is that the dense
    // layer has none.
    if let Some(from) = flags.from {
        ensure!(
            from >= k3.first_k_dense_replace,
            "layer {from} is inside the dense prefix (first_k_dense_replace = {}) and has no \
             routed experts — the MoE layers are {}..{}",
            k3.first_k_dense_replace,
            k3.first_k_dense_replace,
            k3.n_layers
        );
    }
    // Refused, not clamped: `--to 999` silently converting 93 layers would look like it
    // did what was asked. The floor is the DENSE floor, because that is the bound a K3 range
    // can actually start at.
    flags.layers(k3.first_k_dense_replace..k3.n_layers)
}

/// Confront the config with the tensors ONCE per resident layer, before copying any of
/// them — `convert_v4::confront_config_with_tensors`'s argument, sharpened by this
/// converter's shape: **everything here is copied verbatim and the manifest carries the
/// config verbatim**, so without this the latent, the expert count and the fused shared
/// width would reach the engine's launches having never been compared to the weights they
/// describe. The k3 reference had no such check; the expert side was confronted by
/// `F4Expert::spans` and the trunk by nothing.
///
/// The MoE trunk only. The attention families' tensors are passed through uninterpreted —
/// their shapes are the engine arm's to confront when it launches against them — but the
/// MoE trunk is the set THIS tool splits an artifact around, so a disagreement here is
/// this tool's to refuse.
fn confront_moe_trunk(src: &Safetensors, k3: &K3TextConfig, l: usize) -> Result<()> {
    let moe = format!("{K3_TEXT_PREFIX}layers.{l}.block_sparse_moe");
    let (h, latent) = (k3.hidden, k3.expert_in);
    // The fused shared MLP: the config's COUNT of shared experts times their width, in ONE
    // tensor set — `num_shared_experts` is not a count of tensors (k3 G0 item 4).
    let fused = k3.n_shared * k3.moe_inter;
    src.expect_shapes([
        // The router scores on FULL width, and its bias is per expert, selection-only.
        (format!("{moe}.gate.weight"), vec![k3.n_experts, h]),
        (
            format!("{moe}.gate.e_score_correction_bias"),
            vec![k3.n_experts],
        ),
        // The latent sandwich: down INTO the latent, norm ON it, up OUT of it.
        (
            format!("{moe}.routed_expert_down_proj.weight"),
            vec![latent, h],
        ),
        (format!("{moe}.routed_expert_norm.weight"), vec![latent]),
        (
            format!("{moe}.routed_expert_up_proj.weight"),
            vec![h, latent],
        ),
        (
            format!("{moe}.shared_experts.gate_proj.weight"),
            vec![fused, h],
        ),
        (
            format!("{moe}.shared_experts.up_proj.weight"),
            vec![fused, h],
        ),
        (
            format!("{moe}.shared_experts.down_proj.weight"),
            vec![h, fused],
        ),
    ])
}

/// The routed experts this run's MoE layers hold — the floor [`write_resident`]'s skip count
/// is judged against. Named fields rather than two adjacent `usize` parameters: the product
/// commutes, but the refusal quotes each by name, and a transposed pair would print a wrong
/// account of the shortfall.
#[derive(Clone, Copy)]
struct RoutedScope {
    moe_layers: usize,
    n_experts: usize,
}

/// Step 2: the resident set — everything in scope that is neither routed nor vision,
/// copied VERBATIM. ALWAYS rewritten, never reused, for `convert_v4::write_resident`'s
/// reason: it is one file spanning every layer the run covered, and reusing it after a
/// different `--from/--to` leaves an artifact whose `.f4` set and resident set cover
/// different ranges.
///
/// BF16 and F32 tensors are copied rather than converted, so `SafeWriter`'s `Cow` borrows
/// them straight from the source mmap and host RAM peak stays the sum of the CONVERTED
/// tensors — which here is zero.
///
/// **The norms are copied VERBATIM as BF16, and `convert_v4` does not do that** — it
/// widens them to f32 because its loader reads norms as f32. K3's trunk is BF16 on disk
/// and this converter is a passthrough, so the widening question belongs to whoever writes
/// the K3 loader; it is recorded here rather than left for them to discover, because a
/// BF16 tensor read as f32 is not a length error, it is half the rows at wrong magnitudes.
fn write_resident(
    src: &Safetensors,
    routed: RoutedScope,
    in_scope: &impl Fn(&str) -> bool,
    out_dir: &str,
) -> Result<()> {
    let RoutedScope {
        moe_layers,
        n_experts,
    } = routed;
    let mut w = SafeWriter::new();
    let (mut kept, mut skipped_routed, mut skipped_vision) = (0usize, 0usize, 0usize);
    for name in src.names() {
        if is_vision(name) {
            skipped_vision += 1;
            continue;
        }
        if is_routed(name) {
            skipped_routed += 1;
            continue;
        }
        if !in_scope(name) {
            continue; // a tensor that rode along in an opened shard — see `resident_layers`
        }
        // **The vision guard, and it is deliberately NOT `is_vision`.** `skipped_vision`
        // cannot be one: on the real checkpoint the 168 vision tensors sit alone in shards 95
        // and 96, which `in_scope` therefore never opens, so the counter is structurally 0 and
        // the log line below says `0 vision skipped` however broken the filter is (measured
        // 2026-08-16 — `docs/investigations/k3-first-checkpoint.md` §2). `is_vision` is the
        // same function in `in_scope` and three lines up, so breaking it opens those two
        // shards AND stops filtering them, and 0.83 GiB of vision tower lands here unnoticed.
        //
        // This asks a different question: every text-side tensor carries `language_model.`
        // (`K3_TEXT_PREFIX`, or `lm_head` directly under it — `k3_names.rs` pins exactly that
        // over all 60 families), while `vision_tower.` and `mm_projector.` are its SIBLINGS.
        // A name without the prefix is what `is_vision` should have removed, caught without
        // consulting it.
        ensure!(
            name.starts_with(K3_TEXT_PREFIX) || name == "language_model.lm_head.weight",
            "{name} is in scope for the resident set but is not under `language_model.` — \
             this converter builds the TEXT arm only, and the multimodal siblings \
             (`vision_tower.`, `mm_projector.`) must never reach the artifact"
        );
        let (bytes, dtype, shape) = src.raw(name)?;
        w.add(name, dtype, TensorData::new(shape.to_vec(), bytes));
        kept += 1;
    }
    // **A guard that can actually fire**, replacing the k3 tree's `kept > 0`-with-a-wrong-
    // message (review 2026-08-11 there): if `is_routed`'s literal ever stops matching, 896
    // experts x 6 tensors x each converted layer land in `resident.safetensors` — 15.72 GB
    // per layer of duplicated weights, an artifact that still loads. `>=` rather than `==`
    // because an opened shard may hold more than one layer's experts, and this run only
    // accounts for its own.
    let want_skipped = moe_layers * n_experts * 6;
    ensure!(
        skipped_routed >= want_skipped,
        "only {skipped_routed} routed tensors were skipped, expected at least \
         {want_skipped} ({moe_layers} layers x {} experts x 6) — `is_routed` is no longer \
         matching the checkpoint's expert names, and those weights are about to be \
         duplicated into the resident set",
        n_experts
    );
    ensure!(kept > 0, "the resident set is empty — nothing was in scope");
    let rpath = format!("{out_dir}/resident.safetensors");
    w.write(&rpath)?;
    eprintln!(
        "convert_k3: wrote {rpath} — {kept} tensors ({skipped_routed} routed, \
         {skipped_vision} vision skipped)"
    );
    Ok(())
}

// Not in the k3 reference: the directory and aux checks run before a shard is opened, because
// otherwise a missing aux file is reported at the END, hours and 1.3 TiB later.
fn main() -> Result<()> {
    rivoli::convert::run("convert_k3", AUX, |args: &Args, run| {
        let cfg = K3Config::load(run.dirs.src)?;
        let (src_dir, out_dir) = (run.dirs.src, run.dirs.out);
        let k3 = &cfg.text;
        let range = bounded_range(k3, &args.repack.range)?;
        std::fs::create_dir_all(out_dir)?;

        let layers: Vec<usize> = range.clone().collect();
        // **ONE list of layers, driving which shards get opened, what the resident writer
        // emits, AND what the confrontation walks** — the pairing `convert_v4`'s `MODEL_LEVEL`
        // comment insists on. The k3 tree broke it from the other end until review 2026-08-11
        // there: its resident pass looped over every tensor in every OPENED shard, so the
        // resident set was a function of the checkpoint's shard boundaries rather than of the
        // request (layer 0's dense `mlp.*` survived only because `embed_tokens` happened to
        // share shard 1 with them, and a partial run silently over-collected).
        //
        // The dense prefix is ALWAYS included, and that is not the same as "the requested
        // range": layer 0 carries no experts, so it is never in `from..to`; it is also trunk
        // the model cannot decode without. `convert_v4` has no dense layers and so never had
        // to say this.
        let resident_layers: Vec<usize> =
            (0..k3.first_k_dense_replace).chain(range.clone()).collect();
        let wanted: Vec<String> = resident_layers
            .iter()
            .map(|l| format!("{K3_TEXT_PREFIX}layers.{l}."))
            .collect();
        // A tensor this run is responsible for: model-level (no `layers.` at all —
        // `embed_tokens`, `norm`, `lm_head`, `output_attn_res_*`, verified against all 60
        // families in `tensor-families.tsv`) or belonging to one of `resident_layers`.
        let in_scope = |n: &str| {
            !is_vision(n)
                && (!n.contains("layers.") || wanted.iter().any(|p| n.starts_with(p.as_str())))
        };
        // Only the shards holding what we are about to read. A checkpoint still downloading
        // has truncated shards, and opening one would fail a run over layers we are not
        // converting. K3 is 1.42 TiB across 96 shards, so this is not a nicety.
        let src = Safetensors::open_indexed(src_dir, in_scope)?;
        eprintln!(
            "convert_k3: hidden={} latent={} moe_inter={} experts={} layers {}..{} (of {}, \
             dense prefix {})",
            k3.hidden,
            k3.expert_in,
            k3.moe_inter,
            k3.n_experts,
            range.start,
            range.end,
            k3.n_layers,
            k3.first_k_dense_replace
        );

        // The confrontation runs BEFORE the repack loop, so a config/tensor disagreement
        // refuses with nothing written — including the `.f4` files, which `convert_v4` (whose
        // confrontation sits inside the resident walk) would already have produced.
        for &l in &layers {
            confront_moe_trunk(&src, k3, l)?;
        }

        // 1. Routed experts → one `.f4` per MoE layer. Pure repack, and `RoutedRepack` is the
        // shared loop — the ONLY thing this converter contributes here is `k3_expert_base` and
        // the latent.
        // **The latent, not `hidden`.** The single most consequential line in this file.
        let shape = ExpertShape {
            expert_in: k3.expert_in,
            moe_inter: k3.moe_inter,
            n_experts: k3.n_experts,
        };
        args.repack
            .check
            .apply(RoutedRepack::for_run(&run, &src, &F4_NAMING_K3, shape))
            .layers(range.clone(), k3_expert_base)?;

        // A verification pass STOPS HERE — see `VerifyFlags::stop_after_checks`.
        if args.repack.check.stop_after_checks(run.tool) {
            return Ok(());
        }

        let routed = RoutedScope {
            moe_layers: layers.len(),
            n_experts: k3.n_experts,
        };
        write_resident(&src, routed, &in_scope, out_dir)?;
        // `manifest.json` = the source config VERBATIM (wrapper and all — see the module header) +
        // `format` + `f4_source`. `manifest_from_config` re-reads the source `config.json` rather
        // than re-serializing the parsed `K3Config`, so the nested `text_config` — including every
        // key the schema deliberately does not bind — survives and the artifact re-parses exactly
        // as the source did. `range` is what this artifact HOLDS; `num_hidden_layers` is
        // deliberately left alone — every per-layer structure in a K3 config
        // (`linear_attn_config`'s two one-based arrays, `first_k_dense_replace`) is indexed by the
        // REAL layer id, so renumbering a partial artifact as a small MODEL would mis-key all of
        // them.
        run.finish_from_config(
            FP8_BLOCK,
            [("f4_source", f4_source(run.tool, src_dir, range))],
        )?;
        eprintln!("convert_k3: done — {src_dir} → {out_dir}");
        Ok(())
    })
}
