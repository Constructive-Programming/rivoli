//! `--nvfp4`'s expert pass, shared by `convert_inkling` (Mini) and `convert_inkling_small`
//! (Small's native-NVFP4 checkpoint): the routed experts in the vendor's own encodings, with
//! no decode and no re-rounding where the vendor's bytes can be kept
//! (`docs/investigations/inkling-nvfp4.md`, N1; `native-fp4-census.md` §3, S3).
//!
//! The NVFP4 layers become `L{ll}.nvfp4` by [`Nvfp4Layout::pack`] — a row permutation of the
//! vendor's bytes plus the amax/denominator tail. The MXFP8 layers take the converter's choice
//! of `--nvfp4-tail`: `mxfp8` repacks them bit-exactly into `L{ll}.mxfp8` (verified, the
//! default — the plan's verbatim point), `f4` quantizes them into `L{ll}.f4` (the one lossy
//! step left, at fewer bytes). The choice is the owner's open question O2, so it is a
//! converter flag and never a runtime one.
//!
//! **One pass, two shard layouts.** Mini's checkpoint is one `&Safetensors` and
//! [`Pass::layers`] walks every layer through it; Small's is 24 shards and
//! [`Pass::layers_indexed`] resolves one layer's shard set at a time through
//! `model.safetensors.index.json`. Both end in the same [`Pass::layer`], so the permutation,
//! the shape checks and the consumption marks cannot drift between the two converters (a
//! second copy of this pass is how two artifacts of one model come to hold different bytes).

// Shared by two separate binary crates (`convert_inkling` and `convert_inkling_small`) via `#[path]`;
// each binary uses its own shard-layout entry point (`layers`/`split` vs `layers_indexed`/`open_layer`),
// so the sibling binary's entry points look dead from the other crate's perspective.
#![allow(dead_code)]

use super::f4;
use anyhow::{Context, Result, bail, ensure};
use rivoli_artifact::format::{
    Dtype, LayerInputs, LayerShape, Mxfp8Layer, RoutedFmt, Safetensors, f4_source,
    mxfp8_expert_prefix, mxfp8_source, nvfp4_source,
};
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_artifact::quant::{NVFP4_TENSORS, Nvfp4Layout};
use std::collections::HashSet;
use std::ops::Range;

/// What the MXFP8 layers become beside the native NVFP4 ones.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tail {
    /// Verbatim: the vendor's MXFP8 bytes, repacked and verified (`L{ll}.mxfp8`).
    Mxfp8,
    /// Quantized to MXFP4 (`L{ll}.f4`): fewer bytes, one lossy step.
    F4,
}

impl Tail {
    /// The manifest's `inkling_source.experts` for an `--nvfp4` run with this tail.
    pub(super) fn label(self) -> &'static str {
        match self {
            Tail::Mxfp8 => "nvfp4+mxfp8-streamed",
            Tail::F4 => "nvfp4+f4-streamed",
        }
    }

    /// The two `<fmt>_source` blocks an `--nvfp4` artifact's layers are tiled by — the native
    /// NVFP4 layers, then this tail's container over the rest — stamped by `tool` from `src`.
    /// `routed_layer_plan` is what holds the loader to that tiling.
    ///
    /// One function for both members because the blocks are the loader's input: a member whose
    /// copy drifted (a chain string, a key) would write an artifact the other's reads differently.
    pub(super) fn stamp(
        self,
        manifest: &mut serde_json::Value,
        (tool, src): (&str, &str),
        (native, rest): (Range<usize>, Range<usize>),
    ) {
        manifest["nvfp4_source"] = nvfp4_source(tool, src, native);
        match self {
            // The vendor's MXFP8 bytes, repacked: `mxfp8_source`'s own chain is true of them.
            Tail::Mxfp8 => manifest["mxfp8_source"] = mxfp8_source(tool, src, rest),
            Tail::F4 => {
                manifest["f4_source"] = f4_source(tool, src, rest);
                // `f4_source`'s literal says `fp4->fp4 (repack)`; every expert in the tail was
                // fitted from the vendor's MXFP8 by `quantize_f4_row`.
                manifest["f4_source"]["chain"] = serde_json::json!("fp8 -> fp4 (quantize)");
            }
        }
    }
}

/// The pass: the text config, the artifact directory, the tail's container, and the program
/// name its progress lines carry.
pub(super) struct Pass<'a> {
    pub(super) t: &'a InklingTextConfig,
    pub(super) out_dir: &'a str,
    pub(super) tail: Tail,
    pub(super) tool: &'a str,
}

impl Pass<'_> {
    /// The layers whose `w13_weight` is NVFP4 (U8) and the ones that are MXFP8 (F8_E4M3), as
    /// two ranges that tile the model — refused otherwise, because the manifest can only state
    /// one range per format.
    pub(super) fn split(&self, src: &Safetensors) -> Result<(Range<usize>, Range<usize>)> {
        let dtypes = (0..self.t.num_hidden_layers)
            .map(|l| Ok(src.raw(&w13_name(l))?.1))
            .collect::<Result<Vec<Dtype>>>()?;
        split_dtypes(&dtypes, 0)
    }

    /// Mark and write every layer's routed experts through one shard (Mini).
    pub(super) fn layers(&self, src: &Safetensors, consumed: &mut HashSet<String>) -> Result<()> {
        let (native, rest) = self.split(src)?;
        native
            .chain(rest)
            .try_for_each(|l| self.layer(src, consumed, l).map(|_| ()))
    }

    /// The same pass over a multi-shard checkpoint, one indexed shard set per layer (Small).
    ///
    /// The dtype pass runs FIRST and the split is validated before a byte is written, so a
    /// source whose formats do not tile the model leaves no half-built expert set behind.
    /// Returns the native/tail split the manifest states, derived from the dtypes the pass
    /// itself saw — so the manifest cannot describe a range the layer files disagree with.
    pub(super) fn layers_indexed(
        &self,
        dir: &str,
        want: Range<usize>,
        consumed: &mut HashSet<String>,
    ) -> Result<(Range<usize>, Range<usize>)> {
        let mut dtypes = Vec::with_capacity(want.len());
        for l in want.clone() {
            let src = open_layer(dir, l)?;
            dtypes.push(self.layer_dtype(&src, l)?);
        }
        let split = split_dtypes(&dtypes, want.start)?;
        for l in want {
            let src = open_layer(dir, l)?;
            self.layer(&src, consumed, l)?;
        }
        Ok(split)
    }

    /// One layer: its NVFP4 bytes verbatim, or the tail's container, dispatched on the source
    /// dtype. Returns that dtype so a caller stating the split does not sniff it twice.
    pub(super) fn layer(
        &self,
        src: &Safetensors,
        consumed: &mut HashSet<String>,
        l: usize,
    ) -> Result<Dtype> {
        let dt = self.layer_dtype(src, l)?;
        match dt {
            Dtype::U8 => self.write_nvfp4(l, src, consumed)?,
            Dtype::F8E4M3 => self.tail_layer(src, l, consumed)?,
            other => bail!(
                "{}: expert weight dtype {other:?} is neither NVFP4 (U8) nor MXFP8 (F8_E4M3) \
                 — --nvfp4 has no path for it",
                w13_name(l)
            ),
        }
        Ok(dt)
    }

    /// The source dtype of one layer's `w13_weight` — the bit that selects the container.
    fn layer_dtype(&self, src: &Safetensors, l: usize) -> Result<Dtype> {
        Ok(src.raw(&w13_name(l))?.1)
    }

    /// One NVFP4 layer: its eight vendor tensors, checked against the config's shapes, packed
    /// expert by expert into `L{ll}.nvfp4` by the windowed atomic writer `.f4` uses.
    fn f4_spec(&self, layer: usize) -> f4::F4LayerSpec<'_> {
        let dims = (self.t.hidden_size, self.t.intermediate_size);
        let n_experts = self.t.n_routed_experts;
        f4::F4LayerSpec {
            out_dir: self.out_dir,
            layer,
            n_experts,
            dims,
        }
    }

    /// One NVFP4 layer: its eight vendor tensors, checked against the config's shapes, packed
    /// expert by expert into `L{ll}.nvfp4` by the windowed atomic writer `.f4` uses.
    fn write_nvfp4(
        &self,
        l: usize,
        src: &Safetensors,
        consumed: &mut HashSet<String>,
    ) -> Result<()> {
        let prefix = mxfp8_expert_prefix(l);
        let layout = Nvfp4Layout {
            hidden: self.t.hidden_size,
            inter: self.t.intermediate_size,
        };
        let vendor = layout.read_vendor_layer(src, &prefix, self.t.n_routed_experts)?;
        for suffix in NVFP4_TENSORS {
            consumed.insert(format!("{prefix}{suffix}"));
        }
        let wrote = f4::write_layer(self.f4_spec(l), RoutedFmt::Nvfp4, |e, slot| {
            layout.pack(e, &vendor, slot)
        })
        .with_context(|| format!("write layer {l} (NVFP4, verbatim)"))?;
        let what = if wrote { "written" } else { "kept" };
        eprintln!(
            "{}: {}/L{l:02}.nvfp4 ({what}, vendor NVFP4 bytes)",
            self.tool, self.out_dir
        );
        Ok(())
    }

    /// One MXFP8 layer into the container `--nvfp4-tail` names, marking its four tensors.
    fn tail_layer(
        &self,
        src: &Safetensors,
        l: usize,
        consumed: &mut HashSet<String>,
    ) -> Result<()> {
        let prefix = mxfp8_expert_prefix(l);
        mark_mxfp8_consumed(consumed, &prefix);
        match self.tail {
            Tail::Mxfp8 => repack_mxfp8_layer(
                LayerInputs {
                    tool: self.tool,
                    out_dir: self.out_dir,
                    src,
                },
                self.t,
                l,
            ),
            Tail::F4 => {
                let wrote = f4::quantize_layer_mxfp8(self.f4_spec(l), src, &prefix)?;
                let what = if wrote { "written" } else { "kept" };
                eprintln!("{}: {}/L{l:02}.f4 ({what})", self.tool, self.out_dir);
                Ok(())
            }
        }
    }
}

/// Repack one native MXFP8 layer bit-exactly into `L{ll}.mxfp8`.
pub(super) fn repack_mxfp8_layer(
    inputs: LayerInputs<'_>,
    t: &InklingTextConfig,
    layer: usize,
) -> Result<()> {
    let shape = LayerShape {
        n_experts: t.n_routed_experts,
        expert_in: t.hidden_size,
        moe_inter: t.intermediate_size,
    };
    Mxfp8Layer::new(inputs, layer, shape).mode(true, true).run()
}

/// One layer's shard set out of an indexed checkpoint — the four or eight expert tensors and
/// nothing else, so Small's 24 shards are never opened whole.
pub(super) fn open_layer(dir: &str, layer: usize) -> Result<Safetensors> {
    let prefix = mxfp8_expert_prefix(layer);
    Safetensors::open_indexed(dir, |n| n.starts_with(&prefix))
        .with_context(|| format!("open the shard(s) holding layer {layer}'s experts"))
}

/// The two ranges a checkpoint's `w13` dtypes tile its layers into, `dtypes` starting at
/// layer `first` — refused unless NVFP4 is the prefix and MXFP8 the rest, because the
/// manifest can only state one range per format.
pub(super) fn split_dtypes(dtypes: &[Dtype], first: usize) -> Result<(Range<usize>, Range<usize>)> {
    let n = dtypes.len();
    let k = dtypes.iter().take_while(|d| **d == Dtype::U8).count();
    ensure!(
        k > 0 && k < n && dtypes[k..].iter().all(|d| *d == Dtype::F8E4M3),
        "--nvfp4 needs NVFP4 layers [{first}, {}) then MXFP8 layers [{}, {}); the checkpoint's \
         w13 dtypes are {dtypes:?}",
        first + k,
        first + k,
        first + n
    );
    Ok((first..first + k, first + k..first + n))
}

/// Mark one native-MXFP8 layer's four source tensors consumed (shared by `--mxfp8`, `--f4` and
/// `--nvfp4`'s tail), so the consumption count is the same in every mode.
pub(super) fn mark_mxfp8_consumed(consumed: &mut HashSet<String>, prefix: &str) {
    for suffix in [
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    ] {
        consumed.insert(format!("{prefix}{suffix}"));
    }
}

/// The checkpoint's name for one layer's `w13` weight — the tensor whose dtype decides whether
/// the layer is native NVFP4 or the MXFP8 tail.
fn w13_name(layer: usize) -> String {
    format!("{}w13_weight", mxfp8_expert_prefix(layer))
}
