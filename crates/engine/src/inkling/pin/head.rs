//! Option 2's head for this arm: whether the secondary discrete GPU takes `final_norm` +
//! `lm_head`, and the secondary copy itself when it does.
//!
//! A child module of [`super`] for the 800-line soft cap, and the cohesion line is "what the
//! SECOND device holds" — the parent places everything the primary keeps, `mxfp8` places the
//! routed experts' residency, and this file places the one weight pair whose home can move.
//!
//! **The plan is [`crate::resident::try_offload_bf16_head`]'s, not this file's.** Inkling's head
//! is bf16 behind an f32 final norm on every artifact, which is exactly the V4/K3 shape, so the
//! charge, the `plan_tail` call, the device choice and the "freed = weight bytes only" rule live
//! in one shared helper rather than in four transcriptions.

use super::*;
use crate::resident::try_offload_bf16_head;
use crate::secondary::HeadSpec;

/// The Option 2 head: the secondary device's copy and the primary weight bytes its tensors
/// occupied (`final_norm` + `lm_head`), which the floor must stop charging. `None` when the flag
/// is off, no supported secondary GPU exists, or the head does not fit the card's free memory —
/// then the single-GPU path runs unchanged.
///
/// **The shape check is here, not at the first launch.** The head's own constructor checks the
/// byte LENGTH, which a `[vocab, hidden]` matrix with both dims transposed would still satisfy
/// at equal extent; the artifact's own header is the only place that names the rows.
pub(super) fn plan_head(
    st: &Safetensors,
    text: &InklingTextConfig,
    secondary_gpu: bool,
) -> Result<Option<(SecondaryHead, usize)>> {
    if !secondary_gpu {
        return Ok(None);
    }
    let g = |i: usize| names::GLOBAL_SUFFIXES[i];
    let (_, shape) = st.typed(g(5), Dtype::Bf16)?;
    ensure!(
        shape == &[text.unpadded_vocab_size, text.hidden_size][..],
        "{} is {shape:?}, not [{}, {}]",
        g(5),
        text.unpadded_vocab_size,
        text.hidden_size
    );
    try_offload_bf16_head(
        secondary_gpu,
        st,
        (g(2), g(5)),
        HeadSpec {
            hidden: text.hidden_size,
            vocab: text.unpadded_vocab_size,
            eps: text.rms_norm_eps as f32,
            softcap: Some((1.0, text.final_logit_softcapping as f32)),
            use_gemv_bf16: true,
        },
    )
}
