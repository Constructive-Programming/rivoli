//! `--nvfp4`'s expert pass for `convert_inkling`: Mini's routed experts in the vendor's own
//! encodings, with no decode and no re-rounding where the vendor's bytes can be kept
//! (`docs/investigations/inkling-nvfp4.md`, N1).
//!
//! The NVFP4 layers (0..20) become `L{ll}.nvfp4` by [`Nvfp4Layout::pack`] — a row permutation of
//! the vendor's bytes plus the amax/denominator tail. The MXFP8 layers (20..24) take the
//! converter's choice of `--nvfp4-tail`: `mxfp8` repacks them bit-exactly into `L{ll}.mxfp8`
//! (verified, the default — the plan's verbatim point), `f4` quantizes them into `L{ll}.f4` (the
//! one lossy step left, at fewer bytes). The choice is the owner's open question O2, so it is a
//! converter flag and never a runtime one.

use super::{Mxfp8Layers, expert_prefix, f4, f4_pass};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, RoutedFmt, Safetensors};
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

/// The pass: the shard, the text config, the artifact directory, and the tail's container.
pub(super) struct Pass<'a> {
    pub(super) src: &'a Safetensors,
    pub(super) t: &'a InklingTextConfig,
    pub(super) out_dir: &'a str,
    pub(super) tail: Tail,
}

impl Pass<'_> {
    /// The layers whose `w13_weight` is NVFP4 (U8) and the ones that are MXFP8 (F8_E4M3), as
    /// two ranges that tile the model — refused otherwise, because the manifest can only state
    /// one range per format.
    pub(super) fn split(&self) -> Result<(Range<usize>, Range<usize>)> {
        let n = self.t.num_hidden_layers;
        let dtypes = (0..n)
            .map(|l| Ok(self.src.raw(&format!("{}w13_weight", expert_prefix(l)))?.1))
            .collect::<Result<Vec<Dtype>>>()?;
        let k = dtypes.iter().take_while(|d| **d == Dtype::U8).count();
        ensure!(
            k > 0 && k < n && dtypes[k..].iter().all(|d| *d == Dtype::F8E4M3),
            "--nvfp4 needs NVFP4 layers [0, k) then MXFP8 layers [k, {n}); the checkpoint's \
             w13 dtypes are {dtypes:?}"
        );
        Ok((0..k, k..n))
    }

    /// Mark and write every layer's routed experts.
    pub(super) fn layers(&self, consumed: &mut HashSet<String>) -> Result<()> {
        let (native, rest) = self.split()?;
        native
            .into_iter()
            .try_for_each(|l| self.write_nvfp4(consumed, l))?;
        let (src, t, out_dir) = (self.src, self.t, self.out_dir);
        for l in rest {
            match self.tail {
                Tail::Mxfp8 => Mxfp8Layers { src, t, out_dir }.repack_native(consumed, l)?,
                Tail::F4 => drop(f4_pass::Pass { src, t, out_dir }.quantize_mxfp8(consumed, l)?),
            }
        }
        Ok(())
    }

    /// One NVFP4 layer: its eight vendor tensors, checked against the config's shapes, packed
    /// expert by expert into `L{ll}.nvfp4` by the windowed atomic writer `.f4` uses.
    fn write_nvfp4(&self, consumed: &mut HashSet<String>, l: usize) -> Result<()> {
        let prefix = expert_prefix(l);
        let n = self.t.n_routed_experts;
        let layout = Nvfp4Layout {
            hidden: self.t.hidden_size,
            inter: self.t.intermediate_size,
        };
        let (h, i) = (layout.hidden, layout.inter);
        let vendor = layout.read_vendor_layer(self.src, &prefix, n)?;
        for suffix in NVFP4_TENSORS {
            consumed.insert(format!("{prefix}{suffix}"));
        }
        let spec = f4::F4LayerSpec {
            out_dir: self.out_dir,
            layer: l,
            n_experts: n,
            dims: (h, i),
        };
        let wrote = f4::write_layer(spec, RoutedFmt::Nvfp4, |e, slot| {
            layout.pack(e, &vendor, slot)
        })
        .with_context(|| format!("write layer {l} (NVFP4, verbatim)"))?;
        let what = if wrote { "written" } else { "kept" };
        eprintln!(
            "convert_inkling: {}/L{l:02}.nvfp4 ({what}, vendor NVFP4 bytes)",
            self.out_dir
        );
        Ok(())
    }
}
