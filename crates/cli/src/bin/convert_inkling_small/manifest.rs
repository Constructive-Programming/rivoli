//! `manifest.json` for `convert_inkling_small`: the source config verbatim, the `format`
//! section, this member's provenance, and the `<fmt>_source` blocks the loader reads its layer
//! ranges from. Split from the bin root for the 800-line soft cap when `--nvfp4` added the
//! second format's blocks.

use super::{Args, Split};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{
    FormatMeta, f4_layer_range, f4_source, has_f4_source, has_mxfp8_source, has_nvfp4_source,
    mxfp8_layer_range, mxfp8_source, nvfp4_source, routed_layer_plan,
};
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_artifact::quant::FP8_BLOCK;

/// `manifest.json` = the source config VERBATIM (wrapper and all) + the `format` section +
/// this member's provenance blocks.
///
/// Under `--from-mxfp8` the source is an ARTIFACT, so its manifest is loaded verbatim instead of
/// being rebuilt from `config.json` (an artifact need not carry one), and `format` is restamped
/// because this build's VQ parameters are what the loader checks.
pub(super) fn build_manifest(
    src_dir: &std::path::Path,
    layers: &std::ops::Range<usize>,
    a: &Args,
    split: Option<&Split>,
) -> Result<serde_json::Value> {
    let src_str = src_dir.to_string_lossy();
    let mut manifest = match a.from_mxfp8 {
        true => read_manifest(src_dir)?,
        false => FormatMeta::manifest_from_config(src_dir, FP8_BLOCK)?,
    };
    manifest["format"] = serde_json::to_value(FormatMeta::current(FP8_BLOCK))?;
    let mut prov = manifest.get("inkling_source").cloned().unwrap_or_else(|| {
        serde_json::json!({
            "tool": "convert_inkling_small",
            "src": src_str.as_ref(),
            "member": "inkling2",
        })
    });
    prov["tool"] = serde_json::json!("convert_inkling_small");
    if a.fp8 {
        prov["dense"] = serde_json::json!("fp8-block128");
    }
    manifest["inkling_source"] = prov;
    // Which container the layer files are in is a fact about DISK, so a `--resident-only` run —
    // which writes none — must leave every expert key exactly as it found them and only record
    // the trunk. Restamping `mxfp8-streamed` over an `.f4` artifact would be a manifest that
    // lies about every file in the directory.
    if !a.resident_only {
        expert_blocks(&mut manifest, (src_str.as_ref(), layers), a, split)?;
    }
    Ok(manifest)
}

/// The `<fmt>_source` blocks and the `experts` label: one block over every layer, or under
/// `--nvfp4` two that tile it — the native NVFP4 layers, then the tail's container.
fn expert_blocks(
    manifest: &mut serde_json::Value,
    (src_str, layers): (&str, &std::ops::Range<usize>),
    a: &Args,
    split: Option<&Split>,
) -> Result<()> {
    if let Some((native, rest)) = split {
        let tail = a.nvfp4_tail;
        let experts = match tail {
            super::nvfp4_pass::Tail::Mxfp8 => "nvfp4+mxfp8-streamed",
            super::nvfp4_pass::Tail::F4 => "nvfp4+f4-streamed",
        };
        manifest["inkling_source"]["experts"] = serde_json::json!(experts);
        manifest["nvfp4_source"] = nvfp4_source("convert_inkling_small", src_str, native.clone());
        remove_tail_blocks(manifest)?;
        match tail {
            super::nvfp4_pass::Tail::Mxfp8 => {
                manifest["mxfp8_source"] =
                    mxfp8_source("convert_inkling_small", src_str, rest.clone());
            }
            super::nvfp4_pass::Tail::F4 => {
                manifest["f4_source"] = f4_source("convert_inkling_small", src_str, rest.clone());
                // `f4_source`'s literal says `fp4->fp4 (repack)`; every expert this run wrote
                // was fitted from the vendor's MXFP8 by `quantize_f4_row`.
                manifest["f4_source"]["chain"] = serde_json::json!("fp8 -> fp4 (quantize)");
            }
        }
        return Ok(());
    }
    if a.f4 {
        manifest["inkling_source"]["experts"] = serde_json::json!("f4-streamed");
        remove_tail_blocks(manifest)?;
        manifest["f4_source"] = f4_source("convert_inkling_small", src_str, layers.clone());
        // `f4_source`'s literal says `fp4->fp4 (repack)`, which is true of V4 and K3 and
        // false here: every expert this run wrote was fitted from MXFP8 by `quantize_f4_row`.
        manifest["f4_source"]["chain"] = serde_json::json!("mxfp8 -> fp4 (quantize)");
    } else if a.from_mxfp8 {
        // The layer files are HARDLINKS of the source's, so the chain is the source's own
        // repack with this artifact's directory and range.
        manifest["inkling_source"]["experts"] = serde_json::json!("mxfp8-streamed");
        manifest["mxfp8_source"] = mxfp8_source("convert_inkling_small", src_str, layers.clone());
        manifest["mxfp8_source"]["chain"] = serde_json::json!("fp8->fp8 (hardlink)");
    } else {
        manifest["inkling_source"]["experts"] = serde_json::json!("mxfp8-streamed");
        manifest["mxfp8_source"] = mxfp8_source("convert_inkling_small", src_str, layers.clone());
    }
    Ok(())
}

/// `.f4` REPLACES the `.mxfp8` set (and `--nvfp4`'s tail one of the two), so the other key must
/// go: the loader sniffs `mxfp8_source` first and would commit to files this artifact does not
/// hold.
fn remove_tail_blocks(manifest: &mut serde_json::Value) -> Result<()> {
    let obj = manifest
        .as_object_mut()
        .context("the manifest is not a JSON object")?;
    let _ = obj.remove("mxfp8_source");
    let _ = obj.remove("f4_source");
    Ok(())
}

/// An artifact's `manifest.json`, parsed — the source of a `--from-mxfp8` run.
pub(super) fn read_manifest(dir: &std::path::Path) -> Result<serde_json::Value> {
    let path = dir.join("manifest.json");
    let raw = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))
}

/// The shared text config out of an artifact's `manifest.json`, whichever MEMBER wrote it.
///
/// [`Inkling2Config::load`](rivoli_artifact::inkling_config::Inkling2Config) and its loop
/// counterpart each assert their own member's root and absent-or-present fields — right for a
/// checkpoint, wrong here: a `--from-mxfp8` run must accept either member's artifact, and the
/// shared struct is exactly the part both write.
pub(super) fn text_config_from_manifest(dir: &std::path::Path) -> Result<InklingTextConfig> {
    let v = read_manifest(dir)?;
    serde_json::from_value(v["text_config"].clone()).with_context(|| {
        format!(
            "{} carries no `text_config`",
            dir.join("manifest.json").display()
        )
    })
}

/// Refuse to change an artifact's expert CONTAINER in place.
///
/// The provenance key is what tells the loader which layer files exist, and one artifact holds
/// ONE container: a run that rewrote an `.mxfp8` artifact's layers as `.f4` would stamp
/// `f4_source` over a range in which the untouched layers are still `.mxfp8` — the loader would
/// walk to a `.f4` file that was never written, which reads as a damaged artifact. A fresh
/// directory (or the flag the artifact already matches) is the fix, and saying so costs one
/// comparison.
fn container_tag(dir: &str) -> Option<&'static str> {
    match (
        has_nvfp4_source(dir),
        has_f4_source(dir),
        has_mxfp8_source(dir),
    ) {
        (true, true, _) => Some("nvfp4+f4"),
        (true, false, _) => Some("nvfp4+mxfp8"),
        (false, true, _) => Some("f4"),
        (false, false, true) => Some("mxfp8"),
        (false, false, false) => None,
    }
}

fn desired_tag(a: &Args) -> &'static str {
    match (a.nvfp4, a.f4, a.tail()) {
        (true, _, Some(super::nvfp4_pass::Tail::F4)) => "nvfp4+f4",
        (true, _, _) => "nvfp4+mxfp8",
        (false, true, _) => "f4",
        (false, false, _) => "mxfp8",
    }
}

pub(super) fn ensure_same_container(out_dir: &std::path::Path, a: &Args) -> Result<()> {
    if std::fs::metadata(out_dir.join("manifest.json")).is_err() {
        return Ok(());
    }
    let dir = out_dir.to_string_lossy();
    let Some(held) = container_tag(&dir) else {
        return Ok(());
    };
    let want = desired_tag(a);
    ensure!(
        held == want,
        "{} already holds a .{held} expert set and this run writes .{want} — one \
         artifact holds ONE container, so convert into a fresh directory or match the flags",
        out_dir.display(),
    );
    Ok(())
}

/// The layer range this artifact already claims, or `None` when there is no manifest yet.
///
/// A manifest that EXISTS but carries no provenance block is an error rather than a fresh
/// start: it is another format's artifact, and stamping this one's provenance over it would
/// silently reinterpret every file in the directory.
///
/// The KEY decides which format's reader runs, and that is not cosmetic: an `--f4` run removes
/// `mxfp8_source` (the loader sniffs it first and would commit to files that are not there), so
/// asking the `.mxfp8` reader about an `.f4` artifact would refuse the converter's own output on
/// the next resume.
pub(super) fn held_range(
    out_dir: &std::path::Path,
    n_layers: usize,
) -> Result<Option<std::ops::Range<usize>>> {
    if std::fs::metadata(out_dir.join("manifest.json")).is_err() {
        return Ok(None);
    }
    let dir = out_dir.to_string_lossy();
    if has_nvfp4_source(&dir) {
        // Two blocks tile the model; the outer bounds are the range a later run merges with.
        let plan = routed_layer_plan(&dir, n_layers)?;
        let start = plan.first().map_or(0, |(_, r)| r.start);
        let end = plan.last().map_or(0, |(_, r)| r.end);
        return Ok(Some(start..end));
    }
    match has_f4_source(&dir) {
        true => f4_layer_range(&dir, n_layers).map(Some),
        false => mxfp8_layer_range(&dir, n_layers).map(Some),
    }
}
