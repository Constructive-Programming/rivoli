//! The logit head's offload to a secondary GPU, and what the routed arms' pins read back
//! from it: the head, the primary bytes it freed, and the resident set those bytes leave.

use super::Bf16Weight;
use crate::secondary::{
    Bf16Upload, HeadSpec, Int8Upload, SecondaryHead, budget_of, probe_secondary,
};
use anyhow::{Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_backend::DeviceId;
use rivoli_core::residency::Bytes;
use rivoli_core::secondary::{HeadCharge, plan_tail};

/// An offloaded head together with the primary bytes it freed — `None` when the arm did not
/// opt in, no secondary device was found, or the head did not fit.
pub type OffloadedHead = Option<(SecondaryHead, usize)>;

/// Split an [`OffloadedHead`] into the head and the primary bytes the offload freed.
///
/// The one destructuring every routed arm's pin goes through, so the freed bytes leave the
/// resident set BEFORE the partition that sizes the pinned experts from it (P6); `(None, 0)`
/// is the arm that did not offload, not an error.
pub fn split_offload(offloaded: OffloadedHead) -> (Option<SecondaryHead>, usize) {
    match offloaded {
        Some((head, freed)) => (Some(head), freed),
        None => (None, 0),
    }
}

/// Probe, plan, build, and announce — the one body both head helpers share.
///
/// `weight_bytes` is what the primary gives up, which is exactly what
/// [`plan_tail`]'s `primary_freed` reports back: the head's weights and nothing else
/// (secondary scratch was never primary memory). `build` runs only after the plan says
/// the head fits, so a device too small is never touched.
fn offload_head(
    enabled: bool,
    weight_bytes: usize,
    spec: HeadSpec,
    build: impl FnOnce(DeviceId) -> Result<SecondaryHead>,
) -> Result<OffloadedHead> {
    // No probe at all for an arm that did not opt in.
    let Some(dev) = enabled.then(probe_secondary).flatten() else {
        return Ok(None);
    };
    let charge = HeadCharge {
        weight_bytes: Bytes(u64::try_from(weight_bytes).unwrap_or(u64::MAX)),
        scratch_bytes: Bytes(SecondaryHead::scratch_bytes(spec.hidden, spec.vocab) as u64),
    };
    // No tail layers yet: Option 2 lands the head first, and the plan is all-or-nothing.
    let plan = plan_tail(budget_of(&dev), charge, &[]);
    if !plan.offload_head {
        return Ok(None);
    }
    let head = build(dev.id)?;
    let freed = usize::try_from(plan.primary_freed.0).unwrap_or(usize::MAX);
    tracing::info!(
        "secondary GPU {} ({}): offloaded lm_head + final_norm ({:.2} GiB freed on primary)",
        dev.id.0,
        dev.arch,
        freed as f64 / (1u64 << 30) as f64,
    );
    Ok(Some((head, freed)))
}

/// Offload a bf16 `lm_head` named by `(norm, head)` in `st`, returning the head and the
/// primary bytes it frees. The norm goes through [`Safetensors::f32_bytes`] because a
/// checkpoint read in place stores it BF16 (DeepSeek-V4.1's `norm.weight`), while a converted
/// artifact stored it F32.
pub fn try_offload_bf16_head(
    enabled: bool,
    st: &Safetensors,
    names: (&str, &str),
    spec: HeadSpec,
) -> Result<OffloadedHead> {
    let (norm, _) = st.f32_bytes(names.0)?;
    let (head, _) = st.typed(names.1, Dtype::Bf16)?;
    try_offload_bf16_head_bytes(enabled, &norm, head, spec)
}

/// [`try_offload_bf16_head`] over HOST bytes, for an arm whose final norm is BF16 on disk
/// and must be widened before upload (K3).
pub fn try_offload_bf16_head_bytes(
    enabled: bool,
    norm_f32: &[u8],
    head_bf16: &[u8],
    spec: HeadSpec,
) -> Result<OffloadedHead> {
    let weight_bytes = norm_f32.len() + head_bf16.len();
    offload_head(enabled, weight_bytes, spec, |dev| {
        SecondaryHead::from_bf16(
            dev,
            Bf16Upload {
                norm: norm_f32,
                head: head_bf16,
            },
            spec,
        )
    })
}

/// Offload GLM's int8 `lm_head`: `names.0` is the f32 final norm, `names.1` the i8 matrix,
/// and `<names.1>.scale` its per-row scales.
pub fn try_offload_int8_head(
    enabled: bool,
    st: &Safetensors,
    names: (&str, &str),
    head: HeadSpec,
) -> Result<OffloadedHead> {
    // A disabled arm opens nothing at all: the typed handles below ARE the head's bytes.
    if !enabled {
        return Ok(None);
    }
    let (norm, _) = st.typed(names.0, Dtype::F32)?;
    let (packed, _) = st.typed(names.1, Dtype::I8)?;
    let (scale, _) = st.typed(&format!("{}.scale", names.1), Dtype::F32)?;
    let weight_bytes = norm.len() + packed.len() + scale.len();
    offload_head(enabled, weight_bytes, head, |dev| {
        SecondaryHead::from_int8(
            dev,
            Int8Upload {
                norm,
                packed,
                scale,
            },
            head,
        )
    })
}

/// [`HeadSpec`] for every routed arm: the config's `f64` epsilon rounded to f32, no softcap,
/// and the arm's own kernel — [`launch_gemv_bf16`](rivoli_backend::launch_gemv_bf16), which is
/// the PRIMARY head's kernel since 2026-12-05 too, so the two rungs stay bit-identical.
///
/// It was `launch_gemm_bf16` at `m = 1` until then. The GEMM's one-wave-per-output grid ran
/// the head at 175 GB/s on the 8060S and 251 GB/s on the RX 5700; the GEMV's wave-per-row grid
/// measured 235 and 400+ GB/s — ~4 ms/token on Glimmer's primary and ~2.6 ms on V4's.
///
/// One constructor because the literal is five lines under rustfmt and identical across GLM,
/// V4 and K3.
pub fn head_spec(hidden: usize, vocab: usize, eps: f32) -> HeadSpec {
    HeadSpec {
        hidden,
        vocab,
        eps,
        softcap: None,
        use_gemv_bf16: true,
    }
}

/// The null [`Bf16Weight`] a pin holds in place of an offloaded `head`. The type cannot say
/// "do not read this", so the one construction site does.
pub fn no_bf16_weight() -> Bf16Weight {
    Bf16Weight {
        packed: std::ptr::null(),
        o_dim: 0,
        i_dim: 0,
    }
}

/// Shrink the resident set by the bytes an offloaded head freed on the primary. Must run
/// BEFORE the partition: those bytes are what `partition()` can turn into pinned experts
/// (P6). The check refuses a plan that would subtract more than the artifact holds.
pub fn tier_after_offload(resident: usize, freed: usize) -> Result<usize> {
    ensure!(
        freed <= resident,
        "offloaded head ({freed} bytes) exceeds the resident set ({resident} bytes)"
    );
    Ok(resident - freed)
}
