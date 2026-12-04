//! Batched QSA top-k: one block per row, exactly the single-row selection on every row.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]
mod common;
use common::{DeviceBuf, back, dev, f32b, fill, ok, u32v, zeros};
use rivoli_backend::hip::{launch_index_topk, launch_index_topk_rows};
use rivoli_engine::device::as_le_bytes;

fn buffers(scores: &[f32], rows: usize, k: usize) -> (DeviceBuf, DeviceBuf) {
    let sb = dev(&f32b(scores));
    let out = dev(as_le_bytes(&vec![0xdeadbeefu32; rows * k]));
    (sb, out)
}

/// One ragged-shape case's geometry: where the first row sits, how many rows there are, the
/// row stride the single-row arm walks, the `ratio` the launcher divides by, and `k`.
#[derive(Clone, Copy)]
struct TopkGeom {
    first: usize,
    rows: usize,
    stride: usize,
    ratio: usize,
    k: usize,
}

impl TopkGeom {
    /// The stride is derived, not passed: every case places its rows `(first + rows - 1) /
    /// ratio` scores apart, and a hand-supplied stride could disagree with that silently.
    fn new(first: usize, rows: usize, ratio: usize, k: usize) -> Self {
        Self {
            first,
            rows,
            stride: (first + rows - 1) / ratio,
            ratio,
            k,
        }
    }
}

fn pair(scores: &[f32], geom: TopkGeom) -> (Vec<u32>, Vec<u32>) {
    let TopkGeom {
        first,
        rows,
        stride,
        ratio,
        k,
    } = geom;
    let (sb, mut out) = buffers(scores, rows, k);
    for r in 0..rows {
        let nt = (first + r) / ratio;
        if nt == 0 {
            continue;
        }
        ok(
            unsafe {
                launch_index_topk(
                    sb.ptr().add(r * stride * 4) as *const f32,
                    nt,
                    k.min(nt),
                    out.ptr_mut().add(r * k * 4) as *mut u32,
                )
            },
            "single-row topk",
        );
    }
    let want = u32v(&back(&out));
    let (_sb, mut batched_out) = buffers(scores, rows, k);
    ok(
        unsafe {
            launch_index_topk_rows(
                sb.ptr() as *const f32,
                batched_out.ptr_mut() as *mut u32,
                first,
                rows,
                stride,
                ratio,
                k,
            )
        },
        "batched topk",
    );
    let got = u32v(&back(&batched_out));
    (want, got)
}

fn check(scores: &[f32], geom: TopkGeom, what: &str) {
    let (want, got) = pair(scores, geom);
    assert_eq!(want, got, "{what}");
    assert!(
        want.iter().any(|&x| x != 0xdeadbeef),
        "{what}: no selected rows"
    );
}

#[test]
fn batched_topk_matches_single_rows_over_ragged_shapes() {
    for &(first, rows, ratio, k) in &[
        (1, 4, 4, 1),
        (3, 7, 4, 4),
        (4, 8, 4, 16),
        (31, 16, 4, 4),
        (32, 33, 4, 8),
        (127, 7, 4, 16),
        (128, 2, 4, 32),
        (2048, 7, 4, 16),
        (4093, 9, 4, 32),
        (2048, 512, 4, 512),
    ] {
        let geom = TopkGeom::new(first, rows, ratio, k);
        let scores = fill(rows * geom.stride, (first + rows + k) as u64, 1.0);
        check(&scores, geom, "batched ragged topk");
    }
}

#[test]
fn batched_topk_ties_and_red_proof() {
    let geom = TopkGeom::new(64, 8, 4, 8);
    let scores = vec![0.0f32; geom.rows * geom.stride];
    let (want, got) = pair(&scores, geom);
    assert_eq!(want, got, "all-tie topk must select the lowest ids");
    for (r, row) in want.chunks(geom.k).enumerate() {
        let nt = (geom.first + r) / geom.ratio;
        assert_eq!(
            &row[..geom.k.min(nt)],
            &(0..geom.k.min(nt) as u32).collect::<Vec<_>>(),
            "tie row {r}"
        );
    }
    let mut wrong = got.clone();
    wrong[0] = wrong[0].wrapping_add(1);
    assert_ne!(wrong, got, "changed selected id must redden the comparison");
}

#[test]
fn batched_topk_nan_scores_match_single_rows() {
    let geom = TopkGeom::new(64, 8, 4, 8);
    let mut scores = fill(geom.rows * geom.stride, 0x91, 1.0);
    scores[0] = f32::NAN;
    scores[geom.stride + 1] = f32::NAN;
    let (want, got) = pair(&scores, geom);
    assert_eq!(want, got, "NaN score parity");
}

#[test]
fn batched_topk_guard_rejects_zero_rows() {
    let scores = dev(&f32b(&[0.0; 4]));
    let mut out = zeros(4);
    let err = unsafe {
        launch_index_topk_rows(
            scores.ptr() as *const f32,
            out.ptr_mut() as *mut u32,
            1,
            0,
            1,
            4,
            1,
        )
        .expect_err("zero rows must be refused")
    };
    assert!(format!("{err}").contains("1001"), "zero-row guard: {err}");
}
