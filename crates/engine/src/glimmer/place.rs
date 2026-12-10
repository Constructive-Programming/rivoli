//! Where one Glimmer tensor lands: the shape and scale-grid checks, the twelve-field layer
//! layout, and the ONE placer both weight slabs go through.
//!
//! Moved out of `pin.rs` 2026-12-04, when Option 2 gave this model a SECOND slab to place
//! into. The layout below is one claim about the artifact — *these names, these shapes, this
//! storage* — and a second copy of it for the secondary card's tier is a copy that can drift:
//! a permutation of correctly-shaped tensors is fluent wrong text with no error anywhere, and
//! jscpd is what caught the first such pair in `old:`. [`Slab`] is the two-operation seam that
//! makes one placer enough for both.
//!
//! The two slabs differ in exactly what the seam names: the primary's
//! [`DeviceTier`] is host-fillable VMM, the secondary card's
//! [`SecondaryTier`](crate::secondary::SecondaryTier) is `hipMalloc` plus an upload per
//! placement. Every CHECK above that seam is identical, which is why the tail's layers get the
//! same refusal a pinned prefix layer gets.

use super::geometry::ProjFmt;
use super::pin::GlimmerLayerPin;
use crate::device::DeviceTier;
use crate::resident::ProjWeight;
use crate::resident::{Bf16Weight, Fp8Weight};
use crate::secondary::SecondaryTier;
use anyhow::{Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::glimmer::{GLIMMER_LAYER_PREFIX, GLIMMER_LAYER_TENSORS};
use rivoli_artifact::glimmer_config::GlimmerTextConfig;

/// A weight slab a Glimmer tensor can be placed into.
///
/// **Two operations, and no third.** `place_bytes` is the reservation the primary spells
/// `DeviceTier::place`; `place_fp8` is the block-scaled pair *plus its scale-grid extent
/// check*, which both slabs already carry (`resident::place_fp8` for the primary,
/// `SecondaryTier::place_fp8` for the card) — the check `old:`'s review found running zero
/// times on exactly this path, so it is a trait method rather than re-derived here.
pub(super) trait Slab {
    fn place_bytes(&mut self, bytes: &[u8]) -> Result<*mut u8>;
    fn place_fp8(&mut self, st: &Safetensors, name: &str, block: usize) -> Result<Fp8Weight>;
}

/// The ONE body both slabs' [`Slab`] impls share.
///
/// `place_bytes` is each tier's own inherent `place`; only `place_fp8` names a different
/// function (`resident::place_fp8` for the primary, the tier's own for the card). Two
/// hand-written impls spelled that identical six-line signature block twice — the 87-token
/// clone jscpd caught 2026-12-04 — while a blanket impl cannot express it, since the two
/// `place_fp8` targets are different functions on different types. Hence one macro, two rows.
macro_rules! slab_impl {
    ($tier:ty, $fp8:path $(,)?) => {
        impl Slab for $tier {
            fn place_bytes(&mut self, bytes: &[u8]) -> Result<*mut u8> {
                self.place(bytes)
            }

            // `artifact`/`tensor`, not the trait's `st`/`name`: an impl names its own
            // parameters, and this vertical signature otherwise collides token for token with
            // `resident::place_fp8`'s — the jscpd pair a later run found.
            fn place_fp8(
                &mut self,
                artifact: &Safetensors,
                tensor: &str,
                block: usize,
            ) -> Result<Fp8Weight> {
                $fp8(self, artifact, tensor, block)
            }
        }
    };
}

slab_impl!(DeviceTier, crate::resident::place_fp8);
// Qualified, not `self.place_fp8`: the trait method has the same name and would recurse.
slab_impl!(SecondaryTier, SecondaryTier::place_fp8);

/// The two facts every layer placement reads together: the config's shape table and the
/// artifact's sniffed [`ProjFmt`].
///
/// One value because they are ONE claim about the artifact, and because it keeps every placer
/// below at four parameters where threading `fmt` beside `cfg` would widen them all into the
/// same `(tier, st, cfg, fmt, …)` run — [`place_layer`] would sit at **five**, which
/// `crates/cli/tests/codescene.rs` fails on its own (the arity rule fires at 5) whatever jscpd
/// thinks.
#[derive(Clone, Copy)]
pub(super) struct Schema<'a> {
    pub(super) cfg: &'a GlimmerTextConfig,
    pub(super) fmt: ProjFmt,
}

/// The opened artifact beside the [`Schema`] describing it — the pair a byte-reading placer
/// consumes together, since every byte it reads is read under the shapes the schema implies.
///
/// Bundled for [`Schema`]'s own arity reason: [`place_proj`] needs the slab, both artifact-side
/// values and the tensor's two-part name, and the loose spelling of that is the five-parameter
/// signature the arity gate refuses.
#[derive(Clone, Copy)]
pub(super) struct Source<'a> {
    st: &'a Safetensors,
    s: Schema<'a>,
}

/// Place one Glimmer f32 norm, with its LENGTH checked against `hidden`.
///
/// **The check is the whole reason this exists rather than a bare `place`.**
/// [`GlimmerLayerPin`]'s norm fields are bare `*const f32` carrying no extent, so a norm
/// shorter than `hidden` is accepted, sized into a slab that has room to spare, and handed to
/// the RMSNorm launcher as a `hidden`-long array. It then reads inter-placement padding and
/// the next tensor's bytes: a scaled-wrong residual stream, in bounds of the slab, with no
/// error anywhere. Found by two independent reviews in `old:`, 2026-08-11.
pub(super) fn place_norm<S: Slab>(
    slab: &mut S,
    st: &Safetensors,
    hidden: usize,
    name: &str,
) -> Result<*const f32> {
    let (bytes, shape) = st.typed(name, Dtype::F32)?;
    ensure!(
        shape == [hidden],
        "{name} is {shape:?}, but this config implies [{hidden}] — the artifact and the \
         config describe different models"
    );
    Ok(slab.place_bytes(bytes)? as *const f32)
}

/// Place a `[vocab, hidden]` bf16 model-level tensor (embed / lm_head), shape checked.
pub(super) fn place_global<S: Slab>(
    slab: &mut S,
    st: &Safetensors,
    cfg: &GlimmerTextConfig,
    name: &str,
) -> Result<Bf16Weight> {
    let (bytes, shape) = st.typed(name, Dtype::Bf16)?;
    ensure!(
        shape == [cfg.vocab, cfg.hidden],
        "{name} is {shape:?}, but this config implies [{}, {}]",
        cfg.vocab,
        cfg.hidden
    );
    Ok(Bf16Weight {
        packed: slab.place_bytes(bytes)? as *const u16,
        o_dim: cfg.vocab,
        i_dim: cfg.hidden,
    })
}

/// Place one Glimmer layer projection, with the shape the config implies, in the format the
/// artifact was sniffed to carry.
///
/// The shape comes from [`GlimmerTextConfig::layer_tensor_shape`] rather than from the caller,
/// so the eight call sites below cannot each get it slightly wrong — and it is checked from
/// the HEADER, once, before either arm reads a byte, so both formats refuse a transposed tensor
/// with the same message.
///
/// The pairs are why a shape check is not enough on its own: `q_proj` and `self_attn.gate_proj`
/// are both `[n_heads·head_dim, hidden]` and `k_proj`/`v_proj` are both
/// `[kv_heads·head_dim, hidden]`, so within each pair only the NAME separates them. What this
/// DOES catch is the transposition: a `q_proj` stored `[hidden, n_heads·head_dim]` is
/// byte-identical in length and would otherwise be accepted outright — a transposed matrix,
/// fluent wrong text, no error.
pub(super) fn place_proj<S: Slab>(
    slab: &mut S,
    src: Source<'_>,
    prefix: &str,
    tensor: &str,
) -> Result<ProjWeight> {
    let want = src.s.cfg.layer_tensor_shape(tensor)?;
    let name = format!("{prefix}.{tensor}.weight");
    let (_, _, shape) = src.st.raw(&name)?;
    ensure!(
        *shape == want[..],
        "{name} is {shape:?}, but this config implies {want:?} — the artifact and the config \
         describe different models"
    );
    match src.s.fmt {
        ProjFmt::Bf16 => {
            let (bytes, _) = src.st.typed(&name, Dtype::Bf16)?;
            Ok(ProjWeight::Bf16(Bf16Weight {
                packed: slab.place_bytes(bytes)? as *const u16,
                o_dim: want[0],
                i_dim: want[1],
            }))
        }
        ProjFmt::Fp8 { block } => Ok(ProjWeight::Fp8(slab.place_fp8(
            src.st,
            &format!("{prefix}.{tensor}"),
            block,
        )?)),
    }
}

/// One layer's tensor-name TAILS (the part after `{GLIMMER_LAYER_PREFIX}.{l}.`), in
/// [`GLIMMER_LAYER_TENSORS`] order — with each fp8 projection's `weight_scale_inv` immediately
/// after its `weight`, the same expansion [`GlimmerLayerPin::addrs`] applies to the addresses.
///
/// Spelled once here rather than at each of the two call sites (pinned placement and slot
/// refill), because the two must agree tensor-for-tensor or a streamed layer would be a
/// permutation of a pinned one — and a permutation of correctly-shaped tensors is exactly the
/// silent wrongness this port keeps finding. Whether a tensor has a grid is decided by its
/// RANK from the config's own shape table — the same discriminator `check_layer_headers` and
/// `geometry::layer_bytes` use, so the three cannot disagree.
pub(super) fn layer_tails(s: Schema<'_>) -> Result<Vec<String>> {
    let mut tails = Vec::new();
    for t in GLIMMER_LAYER_TENSORS {
        tails.push(format!("{t}.weight"));
        if matches!(s.fmt, ProjFmt::Fp8 { .. }) && s.cfg.layer_tensor_shape(t)?.len() == 2 {
            tails.push(format!("{t}.weight_scale_inv"));
        }
    }
    Ok(tails)
}

/// Tail → the FULL tensor name for layer `l`. The one place the prefix joins the two.
///
/// Named for what it returns, not for what it takes: in a file whose central hazard is one
/// tensor's identity being mistaken for another's, `tail_name` read as "the name of the tail"
/// (review, 2026-08-16).
pub(super) fn layer_tensor_name(l: usize, tail: &str) -> String {
    format!("{GLIMMER_LAYER_PREFIX}.{l}.{tail}")
}

/// Place one whole layer into the slab — the pinned path AND the secondary tail's.
///
/// Extracted so [`Slot::new`](super::pin::GlimmerPin) can build the same twelve-FIELD pin over
/// slot-relative addresses. Every arm goes through [`place_norm`] and [`place_proj`], so every
/// arm keeps the extent and shape checks.
pub(super) fn place_layer<S: Slab>(
    slab: &mut S,
    st: &Safetensors,
    s: Schema<'_>,
    l: usize,
) -> Result<GlimmerLayerPin> {
    let p = format!("{GLIMMER_LAYER_PREFIX}.{l}");
    let norm =
        |slab: &mut S, t: &str| place_norm(slab, st, s.cfg.hidden, &format!("{p}.{t}.weight"));
    let proj = |slab: &mut S, t: &str| place_proj(slab, Source { st, s }, &p, t);
    Ok(GlimmerLayerPin {
        input_ln: norm(slab, "input_layernorm")?,
        post_attn_ln: norm(slab, "post_attention_layernorm")?,
        pre_ffn_ln: norm(slab, "pre_feedforward_layernorm")?,
        post_ffn_ln: norm(slab, "post_feedforward_layernorm")?,
        q: proj(slab, "self_attn.q_proj")?,
        k: proj(slab, "self_attn.k_proj")?,
        v: proj(slab, "self_attn.v_proj")?,
        o: proj(slab, "self_attn.o_proj")?,
        attn_gate: proj(slab, "self_attn.gate_proj")?,
        mlp_gate: proj(slab, "mlp.gate_proj")?,
        mlp_up: proj(slab, "mlp.up_proj")?,
        mlp_down: proj(slab, "mlp.down_proj")?,
    })
}
