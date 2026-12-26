//! A top-k mixture of fp8 experts, the parts no model owns: the router's readback, one step's
//! experts as a table launch ([`decode`]), one expert over a prefill chunk's rows ([`tile`]), the
//! arithmetic between the projections ([`arith`]), the schedule that computes while missing experts
//! load ([`stream`]), and the grouping below.
//!
//! An expert arrives as [`crate::resident::Fp8Mlp`]: pointers, dims and block, so nothing here
//! knows which pool holds it. A table launch also takes one compressed expert as it is (`record`),
//! which a tile's caller unpacks into a raw slot first. Ungated at the module so the grouping is tested without a device.

use anyhow::{Result, ensure};

rocm_mods!(arith, decode, record, stream, tile);

/// One expert's selected rows in a chunk: `(row, rank)` pairs, in the order they were routed.
pub type ExpertRows = Vec<(u32, u32)>;

/// Where pick `i` of a pass goes: `(row, rank)`.
pub fn place(i: usize, top_k: usize) -> (u32, u32) {
    ((i / top_k) as u32, (i % top_k) as u32)
}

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
        groups[e].push(place(i, top_k));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two rows of two picks: each lands at its row and rank under the expert it chose, over
    /// groups that held another pass.
    #[test]
    fn a_pick_is_grouped_at_its_row_and_rank() -> Result<()> {
        let mut groups = vec![vec![(9, 9)]; 3];
        group_by_expert([2, 0, 0, 1], 2, &mut groups)?;
        assert_eq!(groups, [vec![(0, 1), (1, 0)], vec![(1, 1)], vec![(0, 0)]]);
        for bad in [3, -1] {
            assert!(group_by_expert([bad], 2, &mut groups).is_err(), "{bad}");
        }
        Ok(())
    }
}
