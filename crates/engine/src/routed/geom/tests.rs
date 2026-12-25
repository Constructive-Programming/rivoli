//! The open-time slot checks, on hand-built tables: the precondition every unchecked device copy
//! into a pool slot leans on.

#![allow(clippy::unwrap_used)] // a panic here is the report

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
        at: (0..=table.len()).collect(),
        table,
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
            g.at.push(2);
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

/// Two layers of two experts, the last in three pieces: every lookup returns its own expert's
/// regions, and the ring is charged the two extra reads once, not for every expert.
#[test]
fn an_expert_in_more_pieces_keeps_every_row_and_adds_its_reads_once() {
    let mut g = geom((0..6).map(|k| raw(k * A)).collect());
    g.at = vec![0, 1, 2, 3, 6];
    g.n_experts = 2;
    let begins = |layer, expert| -> Vec<usize> {
        let regions = g.regions(layer, expert).unwrap();
        regions.iter().map(|r| r.span.begin / A).collect()
    };
    assert_eq!(begins(0, 1), [1]);
    assert_eq!(begins(1, 0), [2]);
    assert_eq!(begins(1, 1), [3, 4, 5]);
    assert_eq!((g.layer_range(), g.total_experts()), (0..2, 4));
    let shape = g.fetch_shape(8);
    assert_eq!((shape.reads_per_expert, shape.split_reads), (1, 2));
}
