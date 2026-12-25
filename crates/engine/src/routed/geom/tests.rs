//! The open-time slot checks, on hand-built tables: the precondition every unchecked device copy
//! into a pool slot leans on.

use super::*;
use crate::pool_slot::tests::{RAW, STRIDE, region};
use rivoli_artifact::format::DiskSpan;

const A: usize = crate::fetch::stream::ALIGN;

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
