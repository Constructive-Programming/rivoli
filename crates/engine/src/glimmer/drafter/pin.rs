//! The drafter's LOAD half: the artifact walk, the slab's capacity, placement, and the names
//! the two generations spell differently.
//!
//! Split from `mod.rs` by lifetime, not by taste: everything here runs once per
//! [`GlimmerDrafter::open`](super::GlimmerDrafter::open) and reads the file, while `mod.rs` is
//! the per-block launch chain and never names a tensor. The two share only the `ProjWeight`/`Layer`
//! types the placement resolves into.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::drafter_config::{DrafterKind, DrafterModel};
use rivoli_artifact::format::Safetensors;
use rivoli_backend::DeviceId;

use super::{ConvWeights, Layer};
use crate::resident::Bf16Weight;
use crate::resident::{AttnProj, ProjWeight};
use crate::secondary::{SecondaryBuf, SecondaryTier};

/// The two globals whose names moved between the generations: v1 spells them under the encoder,
/// DFlash2 at the top level. Everything else the census names is identical or nested in a way
/// the per-layer walk already carries.
pub(super) fn fc_name(model: &DrafterModel) -> &'static str {
    match model.kind() {
        DrafterKind::DFlash => "encoder.fc.weight",
        DrafterKind::DFlash2 => "fc.weight",
    }
}

pub(super) fn hidden_norm_name(model: &DrafterModel) -> &'static str {
    match model.kind() {
        DrafterKind::DFlash => "encoder.output_norm_enc.weight",
        DrafterKind::DFlash2 => "hidden_norm.weight",
    }
}

/// Every census name, at its census shape, and nothing else.
///
/// The name SET is compared with each `<name>_scale_inv` stripped, because an fp8 artifact
/// carries one extra tensor per quantized projection and the census deliberately names only the
/// weights. A missing weight and a stray non-scale tensor both still redden, by name.
pub(super) fn check_census(src: &Safetensors, census: &[(String, Vec<usize>)]) -> Result<()> {
    let have: std::collections::BTreeSet<&str> = src
        .names()
        .into_iter()
        .map(|n| n.strip_suffix("_scale_inv").unwrap_or(n))
        .collect();
    let want: std::collections::BTreeSet<&str> = census.iter().map(|(n, _)| n.as_str()).collect();
    ensure!(
        have == want,
        "the drafter artifact's tensor set is not the census: missing {:?}, unexpected {:?}",
        want.difference(&have).collect::<Vec<_>>(),
        have.difference(&want).collect::<Vec<_>>()
    );
    for (name, shape) in census {
        let got = src
            .shape(name)
            .with_context(|| format!("the drafter artifact is missing {name}"))?;
        ensure!(
            got == shape.as_slice(),
            "{name}: artifact shape {got:?} != census {shape:?}"
        );
    }
    Ok(())
}

/// The slab's capacity: every placed tensor's bytes, plus one 256-byte alignment per placement.
pub(super) fn tier_capacity(
    src: &Safetensors,
    census: &[(String, Vec<usize>)],
    block: usize,
) -> Result<usize> {
    let mut total = 0usize;
    for (name, shape) in census {
        total += if shape.len() == 1 || name.ends_with(".base_kernel") {
            shape.iter().product::<usize>() * 4
        } else if src.has(&format!("{name}_scale_inv")) {
            let grid = shape[0].div_ceil(block) * shape[1].div_ceil(block);
            shape.iter().product::<usize>() + grid * 4
        } else {
            shape.iter().product::<usize>() * 2
        };
    }
    Ok(total + 256 * (census.len() + 1))
}

/// The placement context: the tier, the reader, the model's extents, and the two constants a
/// layer's caches need. Bundled so each placement function stays at two arguments.
pub(super) struct PlaceCtx<'a> {
    pub tier: &'a mut SecondaryTier,
    pub src: &'a Safetensors,
    pub model: &'a DrafterModel,
    pub fp8_block: usize,
    pub n_ctx: usize,
    pub dev: DeviceId,
}

impl PlaceCtx<'_> {
    pub(super) fn norm(&mut self, name: &str) -> Result<*const f32> {
        self.tier.place_f32(self.src, name)
    }

    pub(super) fn bf16(&mut self, name: &str) -> Result<Bf16Weight> {
        self.tier.place_bf16(self.src, name)
    }

    pub(super) fn proj(&mut self, name: &str) -> Result<ProjWeight> {
        let scale = format!("{name}_scale_inv");
        if self.src.has(&scale) {
            let base = name
                .strip_suffix(".weight")
                .with_context(|| format!("{name} is fp8 but has no `.weight` tail"))?;
            Ok(ProjWeight::Fp8(self.tier.place_fp8(
                self.src,
                base,
                self.fp8_block,
            )?))
        } else {
            Ok(ProjWeight::Bf16(self.tier.place_bf16(self.src, name)?))
        }
    }

    /// A conv's rank-3 base kernel — widened to f32 by the converter, because the kernel's
    /// arithmetic is f32 and the reference's `to(hidden.dtype)` would be a per-tap cast.
    fn base(&mut self, name: &str) -> Result<*const f32> {
        self.tier.place_f32(self.src, name)
    }

    fn conv(&mut self, l: usize, which: &str) -> Result<Option<ConvWeights>> {
        if self.model.selector().is_none() {
            return Ok(None);
        }
        let base = self.base(&format!("layers.{l}.{which}.base_kernel"))?;
        let proj = self.proj(&format!("layers.{l}.{which}.kernel_projection.weight"))?;
        Ok(Some(ConvWeights { base, proj }))
    }

    pub(super) fn layer(&mut self, l: usize) -> Result<Layer> {
        let w = |t: &str| format!("layers.{l}.{t}.weight");
        let cache = (self.n_ctx + self.model.block_size())
            * self.model.kv_heads()
            * self.model.head_dim()
            * 4;
        Ok(Layer {
            input_ln: self.norm(&w("input_layernorm"))?,
            post_ln: self.norm(&w("post_attention_layernorm"))?,
            q_norm: self.norm(&w("self_attn.q_norm"))?,
            k_norm: self.norm(&w("self_attn.k_norm"))?,
            attn: AttnProj {
                q: self.proj(&w("self_attn.q_proj"))?,
                k: self.proj(&w("self_attn.k_proj"))?,
                v: self.proj(&w("self_attn.v_proj"))?,
                o: self.proj(&w("self_attn.o_proj"))?,
            },
            gate: self.proj(&w("mlp.gate_proj"))?,
            up: self.proj(&w("mlp.up_proj"))?,
            down: self.proj(&w("mlp.down_proj"))?,
            attn_conv: self.conv(l, "attention_conv")?,
            mlp_conv: self.conv(l, "mlp_conv")?,
            k_cache: SecondaryBuf::new(self.dev, cache)?,
            v_cache: SecondaryBuf::new(self.dev, cache)?,
        })
    }
}
