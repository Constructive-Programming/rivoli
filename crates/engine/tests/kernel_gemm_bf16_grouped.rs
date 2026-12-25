//! `gemm_bf16_grouped`: every output is `gemm_bf16`'s of its own group, bit for bit.
//!
//! Three references per case: the shipped `launch_gemm_bf16` over one group's weights and one
//! `(row, group)` slice, the host's 32-lane fold (`BF16_WAVE`), and the exact dot in f64, held to
//! 10x its measured fp32 floor (`rivoli_oracles::keypool::DOT_FLOOR`). At `groups = 1` the whole
//! launch is also compared with one `gemm_bf16` launch. NaN is compared as a class. The answers of
//! two wrong kernels, every group reading slice 0 and the groups interleaved over the outputs, must
//! leave the device's.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    BF16_BAD, BF16_WAVE, DeviceBuf, GemmOperands, Got, Lcg, Want, assert_refused, back, dev, draws,
    f32b, f32v, launched_prefix, nan_class_diff, ok, padded, stream, u16b,
};
use rivoli_backend::hip::{launch_gemm_bf16, launch_gemm_bf16_grouped};
use rivoli_core::num::f32_to_bf16;
use rivoli_oracles::keypool::{DOT_FLOOR, HEADROOM, dot};
use std::ptr::null_mut;

/// `m` rows of `groups` slices of `k` columns against `groups · per` weight rows.
#[derive(Clone, Copy, Debug)]
struct Shape {
    m: usize,
    groups: usize,
    per: usize,
    k: usize,
}

impl Shape {
    fn n(self) -> usize {
        self.groups * self.per
    }

    /// `f(row, group, weight row)` over every output, in output order.
    fn outputs<T>(self, f: impl Fn(usize, usize, usize) -> T) -> Vec<T> {
        let at = |i: usize| (i / self.n(), i % self.n());
        let one = |i| {
            let (r, c) = at(i);
            f(r, c / self.per, c)
        };
        (0..self.m * self.n()).map(one).collect()
    }
}

const fn shape(m: usize, groups: usize, per: usize, k: usize) -> Shape {
    Shape { m, groups, per, k }
}

/// Around the kernel's four rows a block, eight outputs a block and 256-column windows, with an odd
/// width that no window takes. The last four have the rows of the many-row block: its thirty-two
/// outputs in a group, a group of fewer that sends the launch back to the other one, and an odd width.
const SMALL: [Shape; 12] = [
    shape(1, 4, 8, 256),
    shape(4, 3, 16, 512),
    shape(5, 1, 24, 256),
    shape(3, 7, 8, 33),
    shape(9, 2, 24, 300),
    shape(2, 5, 8, 512),
    shape(6, 1, 8, 1),
    shape(1, 64, 8, 64),
    shape(24, 3, 32, 256),
    shape(33, 2, 64, 300),
    shape(25, 3, 24, 256),
    shape(24, 2, 32, 129),
];
/// GLM-5.3-Flash's two halves of `kv_b`: the absorb and the value, one row and a block and a row.
const SHIPPED: [Shape; 4] = [
    shape(1, 64, 512, 256),
    shape(5, 64, 512, 256),
    shape(1, 64, 256, 512),
    shape(5, 64, 256, 512),
];

struct Case {
    s: Shape,
    a: GemmOperands,
}

impl Case {
    fn draw(s: Shape, seed: u64) -> Self {
        let mut r = Lcg(0x96_0000 + seed);
        let x = draws(&mut r, s.m * s.groups * s.k);
        let w = draws(&mut r, s.n() * s.k);
        let w = w.into_iter().map(f32_to_bf16).collect();
        let a = GemmOperands { k: s.k, x, w };
        Self { s, a }
    }

    /// Infinities, NaNs, signed zeros and subnormals in some slices and some weight rows.
    fn poisoned(s: Shape, seed: u64) -> Self {
        let mut c = Self::draw(s, seed);
        for (i, slice) in c.a.x.chunks_mut(s.k).enumerate().skip(1).step_by(2) {
            slice[i * 7 % s.k] = BF16_BAD[i / 2 % BF16_BAD.len()];
        }
        for (i, row) in c.a.w.chunks_mut(s.k).enumerate().skip(2).step_by(5) {
            row[i * 3 % s.k] = f32_to_bf16(BF16_BAD[i % BF16_BAD.len()]);
        }
        c
    }

    fn slice(&self, r: usize, g: usize) -> &[f32] {
        &self.a.x[(r * self.s.groups + g) * self.s.k..][..self.s.k]
    }

    /// The host fold of every output, `group(g, c)` the slice output `c` of group `g` reads.
    fn fold(&self, group: impl Fn(usize, usize) -> usize) -> Vec<f32> {
        let w = self.a.widened();
        let row = |c: usize| &w[c * self.s.k..][..self.s.k];
        self.s
            .outputs(|r, g, c| BF16_WAVE.dot(self.slice(r, group(g, c)), row(c)))
    }

    /// Outputs of `got` past the bar of the exact dot, where that is finite.
    fn past_the_bar(&self, got: &[f32]) -> usize {
        let w = self.a.widened();
        let exact = self
            .s
            .outputs(|r, g, c| dot(self.slice(r, g), &w[c * self.s.k..][..self.s.k]));
        let past = |(e, &g): (&rivoli_oracles::keypool::Exact, &f32)| {
            let representable = e.scale < f64::from(f32::MAX);
            // A NaN answer is not held.
            let held = e.units(g) <= HEADROOM * DOT_FLOOR;
            representable && !held
        };
        exact.iter().zip(got).filter(|&p| past(p)).count()
    }

    /// Upload, launch over a sentinel, read back the `[m][n]` outputs.
    fn run(&self, what: &str, launch: impl FnOnce(&DeviceBuf, &DeviceBuf, *mut f32)) -> Vec<f32> {
        let (x, w) = (dev(&f32b(&self.a.x)), dev(&u16b(&self.a.w)));
        let len = self.s.m * self.s.n();
        let mut out = dev(&f32b(&padded(&vec![-7.5; len])));
        launch(&x, &w, out.ptr_mut().cast());
        launched_prefix(f32v(&back(&out)), len, what)
    }

    fn grouped(&self) -> Vec<f32> {
        let (s, stream) = (self.s, stream());
        self.run("grouped", |x, w, out| {
            let (x, w) = (x.ptr().cast(), w.ptr().cast());
            // SAFETY: the three buffers hold the launch's extents and outlive the readback.
            let r = unsafe {
                launch_gemm_bf16_grouped(x, w, out, s.m, s.n(), s.k, s.groups, stream.raw())
            };
            ok(r, "gemm_bf16_grouped");
        })
    }

    /// One `gemm_bf16` launch of `rows` rows per `(row block, group)`.
    fn per_group(&self, rows: usize) -> Vec<f32> {
        let s = self.s;
        self.run("per group", |x, w, out| {
            for (r, g) in (0..s.m / rows).flat_map(|r| (0..s.groups).map(move |g| (r, g))) {
                // SAFETY: slice `(r, g)`, group `g`'s weight rows and its outputs of row `r`.
                let launched = unsafe {
                    launch_gemm_bf16(
                        x.ptr().cast::<f32>().add((r * s.groups + g) * s.k),
                        w.ptr().cast::<u16>().add(g * s.per * s.k),
                        out.add(r * s.n() + g * s.per),
                        rows,
                        s.per,
                        s.k,
                        null_mut(),
                    )
                };
                ok(launched, "gemm_bf16");
            }
        })
    }
}

fn differing(want: &[f32], got: &[f32]) -> usize {
    nan_class_diff(Want(want), Got(got)).differing
}

/// Hold one case to its references; the finite words examined.
fn hold(a: &Case, what: &str) -> usize {
    let got = a.grouped();
    assert_eq!(differing(&a.per_group(1), &got), 0, "{what}: per group");
    assert_eq!(differing(&a.fold(|g, _| g), &got), 0, "{what}: host fold");
    assert_eq!(a.past_the_bar(&got), 0, "{what}: outside the exact dot");
    if a.s.groups == 1 {
        assert_eq!(differing(&a.per_group(a.s.m), &got), 0, "{what}: one group");
    }
    got.iter().filter(|v| v.is_finite()).count()
}

#[test]
fn every_group_is_its_own_gemm_over_64_seeds() {
    let mut words = 0;
    for seed in 0..64 {
        let s = SMALL[seed as usize % SMALL.len()];
        for (kind, a) in [
            ("draw", Case::draw(s, seed)),
            ("poisoned", Case::poisoned(s, seed)),
        ] {
            words += hold(&a, &format!("{kind} {seed} {s:?}"));
        }
    }
    assert!(words > 0, "VACUOUS: no finite output");
    println!("gemm_bf16_grouped: {words} finite words held");
}

#[test]
fn the_shipped_shapes_are_their_per_head_gemms() {
    for s in SHIPPED {
        for seed in [0x51, 0x52] {
            let words = hold(&Case::draw(s, seed), &format!("{s:?} seed {seed:#x}"));
            println!("{s:?} seed {seed:#x}: {words} finite words held");
            assert_eq!(words, s.m * s.n(), "an ordinary draw left the finite range");
        }
    }
}

#[test]
fn a_wrong_slice_is_visible() {
    let a = Case::draw(SMALL[1], 7);
    let got = a.grouped();
    let groups = a.s.groups;
    for (defect, wrong) in [
        ("every group on slice 0", a.fold(|_, _| 0)),
        ("groups interleaved", a.fold(|_, c| c % groups)),
    ] {
        let n = differing(&wrong, &got);
        println!("RED {defect}: {n} of {} words", got.len());
        assert!(n > 0, "cannot see: {defect}");
    }
}

#[test]
fn malformed_launches_are_refused() {
    let cases = [
        (1001, "m 0", [0, 16, 4, 2]),
        (1001, "n 0", [1, 0, 4, 2]),
        (1001, "k 0", [1, 16, 0, 2]),
        (1001, "groups 0", [1, 16, 4, 0]),
        (1004, "24 outputs in 5 groups", [1, 24, 4, 5]),
        (1005, "4 outputs a group", [1, 16, 4, 4]),
        (1005, "12 outputs a group", [1, 24, 4, 2]),
    ];
    // SAFETY: every case is refused before a launch.
    assert_refused(cases, |p, [m, n, k, groups]| unsafe {
        launch_gemm_bf16_grouped(p, p.cast(), p.add(512), m, n, k, groups, null_mut())
    });
}
