//! Arm B's two claims, deviceless, on the two-shard snapshot fixture: a miss with the head held
//! in RAM reads the weight run and nothing else, and every packed head decodes to exactly the
//! slot bytes it replaces.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::*;
use crate::format::fixtures::{HEAD_DIMS, snapshot_fixture};

const EXPERTS: usize = 3;

/// Each expert's full slot image, read the snapshot way (both regions).
fn image(set: &ExpertSet, e: usize) -> Vec<u8> {
    let mut slot = vec![0u8; set.expert_slot()];
    set.read_expert_into(0, e, &mut slot).unwrap();
    slot
}

/// The head is the weight run's slot offset, and splitting there leaves ONE read: the weight
/// run, at its own file span, disjoint from the scale run — what arm B's pool table holds.
#[test]
fn a_miss_with_the_head_in_ram_reads_only_the_weight_run() {
    let (_, set) = snapshot_fixture("head_split", EXPERTS);
    let head = set.scale_head().unwrap();
    // Three scale grids of moe_inter x expert_in / 32 bytes, rounded up to the block the
    // weights start on.
    let (i, m) = HEAD_DIMS;
    assert_eq!(head, (3 * m * i / 32).next_multiple_of(ALIGN));
    for e in 0..EXPERTS {
        let regions = set.read_regions(0, e).unwrap();
        let (heads, tail) = split_at_head(&regions, head);
        assert_eq!(
            (heads.len(), tail.len()),
            (1, 1),
            "expert {e}: one head run, one read"
        );
        let (h, w) = (heads[0], tail[0]);
        assert_eq!(h.slot_off, 0);
        assert_eq!(w.slot_off, head, "expert {e}: the read lands at the head");
        assert_eq!(
            w.span.len,
            3 * m * i / 2,
            "expert {e}: exactly the three weight matrices"
        );
        let apart = h.fd != w.fd
            || h.span.begin + h.span.len <= w.span.begin
            || w.span.begin + w.span.len <= h.span.begin;
        assert!(apart, "expert {e}: the weight read overlaps the scale run");
        // What that one read lands is the snapshot image past the head, byte for byte.
        let mut slot = vec![0u8; set.expert_slot()];
        read_regions_into(&tail, &mut slot, &mut Vec::new()).unwrap();
        assert_eq!(
            slot[head..],
            image(&set, e)[head..],
            "expert {e}: weight bytes"
        );
        assert!(
            slot[..head].iter().all(|&b| b == 0),
            "expert {e}: the read wrote the head"
        );
    }
}

/// Every packed record sits on its alignment and decodes to the expert's own slot prefix —
/// and to no other expert's, so a record handed to the wrong slot is a byte difference.
#[test]
fn packed_heads_decode_to_each_experts_own_slot_prefix() {
    let (_, set) = snapshot_fixture("head_pack", EXPERTS);
    let p = pack_heads(&set).unwrap();
    assert_eq!(p.at.len(), EXPERTS);
    let mut out = vec![0u8; p.head];
    for (e, &(off, len)) in p.at.iter().enumerate() {
        assert_eq!(off % HEAD_RECORD_ALIGN, 0, "expert {e}: record start");
        rans::decode_block_into(&p.bytes[off..off + len], &mut out).unwrap();
        let want = image(&set, e);
        assert_eq!(out, want[..p.head], "expert {e}: decoded head");
        let other = image(&set, (e + 1) % EXPERTS);
        assert_ne!(
            out,
            other[..p.head],
            "experts {e} and {} share a head",
            (e + 1) % EXPERTS
        );
    }
}
