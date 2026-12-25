//! A top-k mixture of fp8 experts, the parts no model owns: the router's readback, one step's
//! experts as a table launch ([`decode`]), one expert over a prefill chunk's rows ([`tile`]), the
//! arithmetic between the projections ([`arith`]), and the grouping below.
//!
//! An expert arrives as [`crate::resident::Fp8Mlp`]: pointers, dims and block, so nothing here
//! knows which pool holds it. A table launch also takes one compressed expert as it is (`record`),
//! which a tile's caller unpacks into a raw slot first. Ungated at the module so the grouping is tested without a device.

use anyhow::{Result, ensure};

rocm_mods!(arith, decode, record, tile);

/// One expert's selected rows in a chunk: `(row, rank)` pairs, in the order they were routed.
pub type ExpertRows = Vec<(u32, u32)>;

/// Group a chunk's selections, `[rows][top_k]` expert ids in rank order, by expert: `groups[e]`
/// becomes the pairs that chose `e`. An id outside `groups` is refused.
pub fn group_by_expert(
    ids: impl IntoIterator<Item = i32>,
    top_k: usize,
    groups: &mut [ExpertRows],
) -> Result<()> {
    groups.iter_mut().for_each(Vec::clear);
    let n = groups.len();
    for (i, id) in ids.into_iter().enumerate() {
        let e = usize::try_from(id).unwrap_or(n);
        ensure!(e < n, "top-k index {id} outside 0..{n}");
        groups[e].push(((i / top_k) as u32, (i % top_k) as u32));
    }
    Ok(())
}
