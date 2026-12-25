//! The pool-kind decision and the open-time slot checks, on hand-built tables: both are the
//! precondition every unchecked device copy into a pool slot leans on.

use super::*;
use rivoli_artifact::format::DiskSpan;

const A: usize = crate::fetch::stream::ALIGN;
const STRIDE: usize = 16 * A;
const RAW: usize = 15 * A;

fn region(begin: usize, len: usize, codec: BlockCodec) -> ReadRegion {
    ReadRegion {
        fd: -1,
        span: DiskSpan {
            begin,
            len,
            raw_len: RAW,
            codec,
        },
        slot_off: 0,
    }
}

fn raw(begin: usize) -> ReadRegion {
    ReadRegion {
        span: DiskSpan::raw(begin, RAW),
        ..region(0, 0, BlockCodec::Raw)
    }
}

/// A one-layer geometry over `table`, one region per expert.
fn geom(table: Vec<ReadRegion>) -> RoutedGeom {
    let (kind, pool_stride) = pool_kind(&table, STRIDE);
    RoutedGeom {
        off: [0; 6],
        fmt: RoutedFmt::F4,
        stride: STRIDE,
        pool_stride,
        kind,
        n_experts: table.len(),
        table,
        per_expert: 1,
        first_layer: 0,
        ram: None,
    }
}

#[test]
fn pool_kind_keeps_records_only_when_every_block_is_one_rans_codec_and_smaller() {
    let rans = |len| region(0, len, BlockCodec::Rans);
    let fmx8 = |len| region(0, len, BlockCodec::RansMxfp8);
    // Every block rANS, largest aligned record 3 blocks: kept, at that stride.
    assert_eq!(
        pool_kind(&[rans(A + 1), rans(3 * A - 5)], STRIDE),
        (PoolKind::Rans, 3 * A)
    );
    assert_eq!(
        pool_kind(&[fmx8(2 * A), fmx8(A)], STRIDE),
        (PoolKind::Fused, 2 * A)
    );
    // The FP8 record is kept the same way, its slot the largest aligned record.
    let ffp8 = |len| region(0, len, BlockCodec::RansFp8);
    assert_eq!(
        pool_kind(&[ffp8(A - 4), ffp8(2 * A + 4)], STRIDE),
        (PoolKind::Fused, 3 * A)
    );
    // One raw (incompressible) block among them: the pool holds raw experts.
    assert_eq!(
        pool_kind(&[rans(A), raw(0)], STRIDE),
        (PoolKind::Raw, STRIDE)
    );
    // Mixed rANS codecs: neither kind holds for every block.
    assert_eq!(
        pool_kind(&[rans(A), fmx8(A)], STRIDE),
        (PoolKind::Raw, STRIDE)
    );
    // A record whose aligned superset is the whole stride saves nothing.
    assert_eq!(pool_kind(&[rans(STRIDE)], STRIDE), (PoolKind::Raw, STRIDE));
    // Zstd decodes on the CPU into a raw slot.
    assert_eq!(
        pool_kind(&[region(0, A, BlockCodec::Zstd(4))], STRIDE),
        (PoolKind::Raw, STRIDE)
    );
}

#[test]
fn a_well_formed_table_passes_the_slot_checks() {
    let rans = vec![
        region(0, A, BlockCodec::Rans),
        region(A, 2 * A, BlockCodec::Rans),
    ];
    assert!(geom(rans).check_reads_fit_their_slots().is_ok());
    assert!(
        geom(vec![raw(7), raw(A + 3)])
            .check_reads_fit_their_slots()
            .is_ok()
    );
    // A compressed block in a raw pool is held to the raw stride.
    let mixed = vec![raw(0), region(A, 2 * A, BlockCodec::Zstd(4))];
    assert!(geom(mixed).check_reads_fit_their_slots().is_ok());
}

#[test]
fn every_broken_slot_precondition_is_refused() {
    let zstd = |begin, len| region(begin, len, BlockCodec::Zstd(4));
    // Each table differs from a passing one in exactly the one property named.
    let cases: Vec<(&str, RoutedGeom)> = vec![
        (
            "unaligned compressed record",
            geom(vec![raw(0), zstd(A + 1, A)]),
        ),
        (
            "record that does not shrink",
            geom(vec![raw(0), zstd(A, RAW)]),
        ),
        ("record past the pool slot", {
            let mut g = geom(vec![region(0, A, BlockCodec::Rans)]);
            g.table.push(region(A, 2 * A, BlockCodec::Rans));
            g.n_experts = 2;
            g
        }),
        ("raw extent past the stride", {
            let mut g = geom(vec![raw(0)]);
            g.table[0].span = DiskSpan::raw(0, STRIDE + 1);
            g
        }),
        ("a later expert's raw extent past the stride", {
            let mut g = geom(vec![raw(0), raw(A)]);
            g.table[1].span = DiskSpan::raw(A, STRIDE + 1);
            g
        }),
        ("record past the pool slot from its slot offset", {
            let mut g = geom(vec![region(0, A, BlockCodec::Rans)]);
            g.table[0].slot_off = A;
            g
        }),
        ("stride off the block", {
            let mut g = geom(vec![raw(0)]);
            g.stride = STRIDE + 1;
            g
        }),
    ];
    for (name, g) in cases {
        assert!(g.check_reads_fit_their_slots().is_err(), "{name} accepted");
    }
}
