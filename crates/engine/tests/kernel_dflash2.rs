//! DFlash2's two kernels on the device, scored against first-party CPU ports of
//! `z-lab/dflash/model.py` — **no C twin** (the `ORACLE_VALIDATED` route, as inkling's kernels
//! take): the grouped dynamic causal convolution (`_grouped_dynamic_convolve`) and the per-row
//! top-16 (`CandidateSelector.select`'s `torch.topk`).
//!
//! The conv's dot may contract to FMA on the device, so its comparison is RELATIVE at `1e-5` —
//! the clip family's convention for a summed expression. The top-16 moves values without
//! arithmetic, so it is compared bitwise AND by index, including the tie rule the kernel fixes
//! where `torch.topk` leaves ties unspecified: equal logits rank by LOWER index.
//!
//! `ORACLE_VALIDATED` in `kernel_coverage.rs` waives the C-twin row; this suite is the oracle it
//! cites, and it is the production drafter's own contract (`glimmer/drafter/step.rs`).
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_backend::hip::{launch_grouped_dyn_conv_f32, launch_row_topk16_f32};

mod common;
use common::*;

/// The candidate count both sides index by (`rivoli_abi::geom::TOPK16`).
const TOPK: usize = 16;

/// One conv geometry. Named fields because `hidden`/`groups`/`group_size` are three bare
/// `usize`s a positional call site transposes into a fluent wrong answer.
#[derive(Clone, Copy)]
struct ConvGeom {
    length: usize,
    hidden: usize,
    groups: usize,
    group_size: usize,
    taps: usize,
    stage: usize,
}

impl ConvGeom {
    fn row_stride(self) -> usize {
        2 * self.taps * self.groups
    }
}

/// The base geometry the ragged case and the stage pair are variations of: 5 rows, 8 channels,
/// 4 groups of 2, two taps.
fn geom() -> ConvGeom {
    ConvGeom {
        length: 5,
        hidden: 8,
        groups: 4,
        group_size: 2,
        taps: 2,
        stage: 0,
    }
}

/// The reference's `_grouped_dynamic_convolve`, ported verbatim: for row `t`, channel `d`,
/// group `g = d / group_size`, and every `tap <= t`,
/// `out[t,d] += (base[tap,d] + dyn[t, stage, tap, g]) · hidden[t - tap, d]`.
fn conv_ref(hidden: &[f32], dyn_kernel: &[f32], base: &[f32], g: ConvGeom) -> Vec<f32> {
    let mut out = vec![0.0f32; g.length * g.hidden];
    for t in 0..g.length {
        for d in 0..g.hidden {
            let grp = d / g.group_size;
            let mut acc = 0.0f32;
            for tap in 0..=t.min(g.taps - 1) {
                let w = base[tap * g.hidden + d]
                    + dyn_kernel
                        [t * g.row_stride() + g.stage * g.taps * g.groups + tap * g.groups + grp];
                acc += w * hidden[(t - tap) * g.hidden + d];
            }
            out[t * g.hidden + d] = acc;
        }
    }
    out
}

/// One device launch, returning the launcher's own `Result` so the guard arms enter the same
/// entry point as the arithmetic arms.
fn conv_launch(
    hidden: &[f32],
    dyn_kernel: &[f32],
    base: &[f32],
    g: ConvGeom,
) -> anyhow::Result<Vec<f32>> {
    let hb = dev(&f32b(hidden));
    let db = dev(&f32b(dyn_kernel));
    let bb = dev(&f32b(base));
    let mut ob = zeros((g.length.max(1)) * g.hidden.max(1) * 4);
    let s = stream();
    // SAFETY: `hidden`/`out` are `length·hidden` f32, `dyn_kernel` `length·row_stride`,
    // `base` `taps·hidden`; all live until the stream `back` syncs on, and the launcher guards
    // every extent before any device access.
    unsafe {
        launch_grouped_dyn_conv_f32(
            hb.ptr() as *const f32,
            db.ptr() as *const f32,
            bb.ptr() as *const f32,
            ob.ptr_mut() as *mut f32,
            g.length,
            g.hidden,
            g.groups,
            g.group_size,
            g.taps,
            g.stage,
            g.row_stride(),
            s.raw(),
        )?;
    }
    Ok(f32v(&back(&ob)))
}

/// The convolution matches the reference for both stages and for a geometry whose `hidden` is
/// not a power of two — the group map is a division, and a ragged width is where it shows.
#[test]
fn grouped_dyn_conv_matches_the_reference() {
    for g in [
        geom(),
        ConvGeom { stage: 1, ..geom() },
        ConvGeom {
            length: 16,
            hidden: 24,
            groups: 8,
            group_size: 3,
            ..geom()
        },
        ConvGeom {
            length: 1,
            hidden: 6,
            groups: 3,
            taps: 1,
            ..geom()
        },
    ] {
        let hidden = fill(g.length * g.hidden, 0x31 + g.length as u64, 2.0);
        let dyn_kernel = fill(g.length * g.row_stride(), 0x57, 0.5);
        let base = fill(g.taps * g.hidden, 0x99, 1.5);
        let got = conv_launch(&hidden, &dyn_kernel, &base, g).unwrap();
        let want = conv_ref(&hidden, &dyn_kernel, &base, g);
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-5 * b.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "stage {} tap {}: out[{i}] {a} != {b} (|d| {})",
                g.stage,
                g.taps,
                (a - b).abs()
            );
        }
    }
}

/// Every geometry refusal, each on the call that reaches it: a zero extent, an out-of-range
/// stage, a group map that does not tile `hidden`, and a row stride that would read a neighbour.
#[test]
fn grouped_dyn_conv_refuses_bad_geometry() {
    let good = ConvGeom {
        length: 2,
        hidden: 4,
        groups: 2,
        group_size: 2,
        taps: 2,
        stage: 0,
    };
    let hidden = fill(8, 1, 1.0);
    let dyn_kernel = fill(2 * good.row_stride(), 2, 1.0);
    let base = fill(8, 3, 1.0);
    let refuse = |g: ConvGeom| {
        assert!(
            conv_launch(&hidden, &dyn_kernel, &base, g).is_err(),
            "geometry {:?} must be refused",
            (g.length, g.hidden, g.groups, g.group_size, g.taps, g.stage)
        );
    };
    refuse(ConvGeom { length: 0, ..good });
    refuse(ConvGeom { hidden: 0, ..good });
    refuse(ConvGeom { stage: 2, ..good });
    refuse(ConvGeom { taps: 3, ..good });
    refuse(ConvGeom {
        group_size: 3,
        ..good
    });
}

/// The reference's top-16, with the kernel's deterministic tie rule: value descending, then
/// lower index first. Non-finite values are dropped, as the kernel drops them.
fn topk_ref(row: &[f32]) -> Vec<(f32, i32)> {
    let mut v: Vec<(f32, i32)> = row
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .map(|(i, x)| (*x, i as i32))
        .collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    v.truncate(TOPK);
    v
}

/// Shape of one `row_topk16_f32` call.
#[derive(Clone, Copy)]
struct TopkShape {
    rows: usize,
    vocab: usize,
}

/// Output buffers and results for a `row_topk16_f32` run.
struct TopkOut {
    values: Vec<f32>,
    indices: Vec<i32>,
}

/// A logits block with deliberate ties around rank 16, plus a negated row: the tie rule and the
/// descending sort are both exercised, over a vocab that is not a multiple of the block.
fn topk_logits(s: TopkShape) -> Vec<f32> {
    let mut logits = fill(s.rows * s.vocab, 0x41, 1.0);
    for r in 0..s.rows {
        let row = &mut logits[r * s.vocab..(r + 1) * s.vocab];
        row[500..540].fill(7.0);
        if r == 2 {
            row.iter_mut().for_each(|x| *x = -*x);
        }
    }
    logits
}

/// One `row_topk16_f32` launch over buffers the CALLER sized, returning the launcher's own
/// `Result` — the refusal arms declare extents their buffers do not cover, which is exactly what
/// the launcher must refuse before touching either.
fn topk_launch(
    logits: &DeviceBuf,
    values: &mut DeviceBuf,
    indices: &mut DeviceBuf,
    shape: TopkShape,
) -> anyhow::Result<()> {
    let s = stream();
    // SAFETY: the buffers are the caller's; `logits` is rows·vocab f32, `values` rows·16 f32 and
    // `indices` rows·16 i32 whenever the launcher accepts the extents, and it guards them first.
    unsafe {
        launch_row_topk16_f32(
            logits.ptr() as *const f32,
            values.ptr_mut() as *mut f32,
            indices.ptr_mut() as *mut i32,
            shape.rows,
            shape.vocab,
            s.raw(),
        )
    }
}

/// One accepted launch and both D2H reads: the `(values, indices)` the selector walks.
fn topk_run(logits: &[f32], shape: TopkShape) -> TopkOut {
    let lb = dev(&f32b(logits));
    let mut vb = zeros(shape.rows * TOPK * 4);
    let mut ib = zeros(shape.rows * TOPK * 4);
    topk_launch(&lb, &mut vb, &mut ib, shape).unwrap();
    let values = f32v(&back(&vb));
    let indices = back(&ib)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    TopkOut { values, indices }
}

/// Every row's 16 pairs against the reference, bitwise and by index.
fn check_topk(logits: &[f32], out: &TopkOut, shape: TopkShape) {
    for r in 0..shape.rows {
        let want = topk_ref(&logits[r * shape.vocab..(r + 1) * shape.vocab]);
        assert_eq!(want.len(), TOPK);
        for (k, &(val, idx)) in want.iter().enumerate() {
            assert_eq!(out.values[r * TOPK + k], val, "row {r} rank {k} value");
            assert_eq!(out.indices[r * TOPK + k], idx, "row {r} rank {k} index");
        }
    }
}

/// The 16 pairs per row, exactly, over a vocab that is not a multiple of the block and a row
/// carrying deliberate ties at the boundary.
#[test]
fn row_topk16_matches_the_reference() {
    let shape = TopkShape {
        rows: 3,
        vocab: 1003,
    };
    let logits = topk_logits(shape);
    let out = topk_run(&logits, shape);
    check_topk(&logits, &out, shape);
}

/// A vocab smaller than the candidate count, and a zero row count, are refused before launch —
/// `torch.topk(k > n)` is the reference's own refusal, and a zero-row grid is not a launch.
#[test]
fn row_topk16_refuses_impossible_extents() {
    let lb = dev(&f32b(&fill(15, 1, 1.0)));
    let mut vb = zeros(TOPK * 4);
    let mut ib = zeros(TOPK * 4);
    for shape in [
        TopkShape { rows: 1, vocab: 15 },
        TopkShape {
            rows: 0,
            vocab: 100,
        },
    ] {
        let r = topk_launch(&lb, &mut vb, &mut ib, shape);
        assert!(
            r.is_err(),
            "rows {}, vocab {} must be refused",
            shape.rows,
            shape.vocab
        );
    }
}
