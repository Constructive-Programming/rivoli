//! What the engine reads from the upstream snapshot, by name: the routed experts it streams, and
//! the tensors it places with the bytes each takes on the device. No device, no feature gate.

use super::geometry::Dims;
use anyhow::Result;
use rivoli_artifact::format::{Dtype, ExpertSet, FP8_NAMING, Safetensors, SetDims};

/// The decoder's names all start here.
pub const TRUNK: &str = "model.language_model.";
pub const EMBED: &str = "model.language_model.embed_tokens.weight";
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
pub const HEAD: &str = "lm_head.weight";

/// Name endings of the bf16 tensors whose kernels read f32: every norm, the short convolutions,
/// the hyper-connection matrices and the pooling gate's place table.
const WIDENED: [&str; 5] = [
    "norm.weight",
    "norm.bias",
    "_conv1d.weight",
    "_fn",
    "_compress_ape",
];

/// Every routed expert of the decoder, read in place.
pub fn open_experts(st: &Safetensors, d: &Dims) -> Result<ExpertSet> {
    let dims = SetDims::new(d.dense..d.layers, d.moe.experts, d.hidden, d.moe.inter);
    let name = |l: usize, e: usize| format!("{TRUNK}layers.{l}.mlp.experts.{e}");
    ExpertSet::open_snapshot_as(st, &name, &FP8_NAMING, dims)
}

/// Is `name` placed? Not the experts, the router bias (host-side), the draft layers stored after
/// the decoder's, or the vision tower.
fn is_placed(d: &Dims, name: &str) -> bool {
    let Some(rest) = name.strip_prefix(TRUNK) else {
        return name == HEAD;
    };
    let layer = rest
        .strip_prefix("layers.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(l, _)| l.parse::<usize>().ok());
    layer.is_none_or(|l| l < d.layers)
        && !rest.contains(".mlp.experts.")
        && !rest.ends_with(".e_score_correction_bias")
}

/// Bytes the tensor `name`, `stored` bytes of `dtype` in its shard, takes on the device: 0 when
/// it is not placed, twice its own when a bf16 vector is widened.
pub fn placed_len(d: &Dims, name: &str, dtype: Dtype, stored: usize) -> usize {
    let widened = dtype == Dtype::Bf16 && WIDENED.iter().any(|end| name.ends_with(end));
    match (is_placed(d, name), widened) {
        (false, _) => 0,
        (true, true) => 2 * stored,
        (true, false) => stored,
    }
}

/// [`placed_len`] over the snapshot's headers: the resident set, before alignment.
pub fn placed_bytes(d: &Dims, st: &Safetensors) -> Result<usize> {
    st.names()
        .into_iter()
        .map(|name| {
            let (bytes, dtype, _) = st.raw(name)?;
            Ok(placed_len(d, name, dtype, bytes.len()))
        })
        .sum()
}
