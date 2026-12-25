//! `layernorm_rows_bf16` against torch's LayerNorm on a bf16 tensor.
//!
//! Every stored word must be a bf16 value the exact result can round to within 10x the measured
//! fp32 floor (`rivoli_oracles::keypool::LAYER_NORM_FLOOR`; the reference refuses five wrong norms,
//! deviceless, in `crates/oracles/tests/keypool_floor.rs`, and admits the clean f32 formula at every
//! width used here). The in-place run is bit-identical to the copy. The words between two rows and
//! past the last hold their sentinel.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    DeviceBuf, Got, STRIDED_REFUSALS, UNTOUCHED, assert_refused, back, dev, f32b, f32v,
    guard_words_written, ok, rbf16, stream,
};
use rivoli_backend::hip::{LayerNorm, RowNorm, launch_layernorm_rows_bf16};
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::keypool::{
    Affine, Exact, KEY_NORM_EPS, KEY_WIDTH, LAYER_NORM_FLOOR, NORM_ROW_KINDS, layer_norm,
    norm_affine, norm_row,
};
use std::ptr::null_mut;

/// `NORM_ROW_KINDS` rows of `n`, `stride` apart.
#[derive(Clone, Copy, Debug)]
struct Grid {
    n: usize,
    stride: usize,
}

/// The shipped width packed and beside its gates in the stacked projection, and widths below, at
/// and past the kernel's 256 threads.
const GRIDS: [Grid; 6] = [
    Grid {
        n: KEY_WIDTH,
        stride: KEY_WIDTH,
    },
    Grid {
        n: KEY_WIDTH,
        stride: 288,
    },
    Grid { n: 1, stride: 3 },
    Grid {
        n: 255,
        stride: 256,
    },
    Grid {
        n: 256,
        stride: 256,
    },
    Grid {
        n: 700,
        stride: 701,
    },
];

impl Grid {
    /// The rows of `packed` spread to the stride, the gaps and one more stride untouched words.
    fn spread(self, packed: &[f32]) -> Vec<f32> {
        let mut out = vec![UNTOUCHED.0; (NORM_ROW_KINDS + 1) * self.stride];
        for (to, from) in out.chunks_mut(self.stride).zip(packed.chunks(self.n)) {
            to[..self.n].copy_from_slice(from);
        }
        out
    }

    /// The rows of a spread buffer, packed, after holding every other word to its sentinel.
    fn gather(self, spread: &[f32]) -> Vec<f32> {
        let (rows, past) = spread.split_at(NORM_ROW_KINDS * self.stride);
        let gaps = rows.chunks(self.stride).map(|r| &r[self.n..]);
        for gap in gaps.chain([past]) {
            assert_eq!(guard_words_written(Got(gap), UNTOUCHED), 0, "{self:?}: gap");
        }
        rows.chunks(self.stride)
            .flat_map(|r| r[..self.n].iter().copied())
            .collect()
    }
}

struct Case {
    g: Grid,
    x: Vec<f32>,
    affine: [Vec<f32>; 2],
}

impl Case {
    fn draw(g: Grid, seed: u64) -> Self {
        let x = (0..NORM_ROW_KINDS).flat_map(|kind| norm_row(kind, g.n, seed));
        Self {
            g,
            x: x.collect(),
            affine: norm_affine(g.n, seed),
        }
    }

    fn uploaded(&self) -> [DeviceBuf; 2] {
        [0, 1].map(|i| dev(&f32b(&self.affine[i])))
    }

    /// The tile's answer, into a fresh buffer or over `x`.
    fn tile(&self, in_place: bool) -> Vec<f32> {
        let g = self.g;
        let mut x = dev(&f32b(&g.spread(&self.x)));
        let mut fresh = dev(&f32b(&vec![UNTOUCHED.0; (NORM_ROW_KINDS + 1) * g.stride]));
        let [w, b] = self.uploaded();
        let s = stream();
        let x_ptr: *const f32 = x.ptr().cast();
        let to = if in_place { &mut x } else { &mut fresh };
        let row = RowNorm {
            x: x_ptr,
            w: w.ptr().cast(),
            y: to.ptr_mut().cast(),
            n: g.n as i32,
            eps: KEY_NORM_EPS,
        };
        let b = b.ptr().cast();
        // SAFETY: `x` and `y` hold every row at the stride, `w` and `b` one row; `back` joins the
        // device before a buffer or the stream drops.
        let r = unsafe {
            launch_layernorm_rows_bf16(LayerNorm { row, b }, NORM_ROW_KINDS, g.stride, s.raw())
        };
        ok(r, "layernorm_rows_bf16");
        g.gather(&f32v(&back(to)))
    }

    fn exact(&self) -> Vec<Exact> {
        let a = Affine {
            weight: &self.affine[0],
            bias: &self.affine[1],
        };
        let rows = self.x.chunks(self.g.n);
        rows.flat_map(|row| layer_norm(row, a, KEY_NORM_EPS))
            .collect()
    }
}

/// What the words held to the exact result were.
#[derive(Default, Debug)]
struct Seen {
    finite: usize,
    nan: usize,
}

impl Seen {
    fn hold(&mut self, want: &Exact, got: f32) -> bool {
        if want.value.is_nan() {
            self.nan += 1;
            return got.is_nan();
        }
        let [low, high] = want.bf16_range(LAYER_NORM_FLOOR);
        self.finite += 1;
        low <= got && got <= high && rbf16(got) == got
    }
}

#[test]
fn every_row_is_the_exact_norm_rounded_over_64_seeds() {
    let mut seen = Seen::default();
    for seed in 0..64 {
        let c = Case::draw(GRIDS[seed as usize % GRIDS.len()], seed);
        let what = format!("seed {seed} {:?}", c.g);
        let got = c.tile(false);
        let exact = c.exact();
        assert_eq!(exact.len(), got.len(), "{what}: length");
        let missed = exact.iter().zip(&got).position(|(e, &g)| !seen.hold(e, g));
        if let Some(i) = missed {
            panic!("{what}: word {i} is {} against {:?}", got[i], exact[i]);
        }
        assert_eq!(bits_differ(&got, &c.tile(true)), 0, "{what}: in place");
    }
    println!("layernorm_rows_bf16: {seen:?}");
    assert!(seen.nan > 0 && seen.finite > 0, "a class was never seen");
}

#[test]
fn malformed_launches_are_refused() {
    let go = |p: *mut f32, [rows, n, stride]: [usize; 3], eps| {
        let row = RowNorm {
            x: p,
            w: p,
            y: p,
            n: n as i32,
            eps,
        };
        // SAFETY: every case is refused before a launch.
        unsafe { launch_layernorm_rows_bf16(LayerNorm { row, b: p }, rows, stride, null_mut()) }
    };
    assert_refused(STRIDED_REFUSALS, |p, extents| go(p, extents, KEY_NORM_EPS));
    let eps = [0.0, -1e-6, f32::NAN, f32::INFINITY].map(|eps| (1006, "eps", eps));
    assert_refused(eps, |p, eps| go(p, [1, 4, 4], eps));
}
