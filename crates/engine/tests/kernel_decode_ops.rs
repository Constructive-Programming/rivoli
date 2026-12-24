//! `crates/kernels/src/decode_ops.rs` and the `gemm_bf16` fold, bit for bit.
//!
//! | kernel | reference |
//! |---|---|
//! | `silu_scaled_f32` | `rivoli_core::num::silu(x * scale)` on the host |
//! | `sigmoid_scale_f32` | `0.0 + sigmoid(gate) * x` on the host |
//! | `gemv_fp8_bf16_table` | one `launch_gemv_fp8_bf16` per entry |
//! | `gemm_bf16` | [`BF16_WAVE`], the lane fold written on the host |
//!
//! No tolerance: each kernel exists to replace the reference without moving a bit, so one word off
//! is a defect. NaN is compared as a class. Every launch writes over a sentinel and is checked for
//! words written past its extent. Each differential also scores the wrong kernel it guards against
//! ([`Answer::leaves`]): that model must disagree with the device on the same data, or the data prove
//! nothing.
//!
//! The bf16 GEMM is here and not only in `kernel_qwen_prefill_gemm.rs` because that suite's
//! reference is `launch_gemm_bf16`, the same kernel.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    BF16_WAVE, Got, Lcg, Want, WaveFold, assert_guards, back, block_scales, dev, draws, f32b, f32v,
    fill, launched_prefix, nan_class_diff, ok, padded, u16b,
};
use rivoli_backend::hip::{
    FP8_TABLE_MAX, Fp8Table, launch_gemm_bf16, launch_gemv_fp8_bf16, launch_gemv_fp8_bf16_table,
    launch_sigmoid_scale_f32, launch_silu_scaled_f32,
};
use rivoli_core::num::{Scoring, bf16_to_f32, f32_to_bf16, f32_to_e4m3, silu};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

const NULL: *mut c_void = null_mut();
/// What an output holds before its launch: finite, so a word never written cannot pass as a NaN.
const STALE: f32 = -7.5;

/// What the device answered, under the name of the case that asked.
struct Answer {
    case: String,
    words: Vec<f32>,
}

impl Answer {
    /// Launch over a buffer that starts as `init` and read it back, its tail held untouched.
    fn landed(
        case: String,
        init: &[f32],
        launch: impl FnOnce(*mut f32) -> anyhow::Result<()>,
    ) -> Self {
        let mut out = dev(&f32b(&padded(init)));
        ok(launch(out.ptr_mut().cast()), &case);
        let words = launched_prefix(f32v(&back(&out)), init.len(), &case);
        Self { case, words }
    }

    /// Hold every word to `want`; returns those that carried information (not NaN on both sides).
    fn holds(&self, want: &[f32]) -> usize {
        let d = nan_class_diff(Want(want), Got(&self.words));
        let (case, first) = (&self.case, d.first);
        assert_eq!(
            d.differing, 0,
            "{case}: first (index, want, got) {first:x?}"
        );
        d.words - d.nan
    }

    /// The red half: `wrong`, the answer of a kernel with `defect`, must not be this one.
    fn leaves(&self, wrong: &[f32], defect: &str) {
        let d = nan_class_diff(Want(wrong), Got(&self.words));
        let case = &self.case;
        assert!(d.differing > 0, "{case}: cannot see {defect}");
        println!("RED {case}: {defect}: {} of {} words", d.differing, d.words);
    }
}

fn examined(words: usize, label: &str) {
    assert!(words > 0, "{label}: nothing examined");
    println!("{label}: {words} words bit-identical");
}

// ── the activations ─────────────────────────────────────────────────────────────────────────

const SPECIALS: [f32; 12] = [
    0.0,
    -0.0,
    1e-45,
    -1e-45,
    f32::MIN_POSITIVE,
    -3e-39,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    100.0,
    -100.0,
    f32::MAX,
];

/// The specials, both signs of `expf`'s two cut-offs and their neighbours, 2^20 random bit patterns,
/// and 2^20 draws over the range where the exponential is neither 0 nor infinity.
fn sweep() -> Vec<f32> {
    let cuts = [0x42b1_7217u32, 0x42cf_f1b4]
        .into_iter()
        .flat_map(|b| b - 2..=b + 2);
    let cuts = cuts.map(f32::from_bits).flat_map(|v| [v, -v]);
    let mut r = Lcg(0x5e1f);
    let bits = std::iter::repeat_with(|| {
        r.f();
        f32::from_bits((r.0 >> 32) as u32)
    });
    let dense = fill(1 << 20, 0xde45e, 110.0);
    SPECIALS
        .into_iter()
        .chain(cuts)
        .chain(bits.take(1 << 20))
        .chain(dense)
        .collect()
}

/// `rows` rows of `n` elements, `stride` apart.
#[derive(Clone, Copy, Debug)]
struct Grid {
    n: usize,
    rows: usize,
    stride: usize,
}

impl Grid {
    fn packed(n: usize, rows: usize) -> Self {
        Self { n, rows, stride: n }
    }

    /// `f(row, element)` over the grid's rows in `x`, packed.
    fn map(self, x: &[f32], f: impl Fn(usize, f32) -> f32) -> Vec<f32> {
        let row = |r: usize| x[r * self.stride..][..self.n].iter().map(move |&v| (r, v));
        (0..self.rows).flat_map(row).map(|(r, v)| f(r, v)).collect()
    }
}

/// # Safety
/// The `launch_silu_scaled_f32` contract over `g`.
unsafe fn silu_scaled(x: *const f32, y: *mut f32, scale: f32, g: Grid) -> anyhow::Result<()> {
    unsafe { launch_silu_scaled_f32(x, y, scale, g.n, g.rows, g.stride, NULL) }
}

#[test]
fn silu_scaled_is_the_hosts_silu() {
    let x = sweep();
    let xb = dev(&f32b(&x));
    let len = x.len();
    let mut words = 0;
    for scale in [1.0f32, 0.7, -2.5] {
        let strided = Grid {
            n: len / 4 - 13,
            rows: 4,
            stride: len / 4,
        };
        for g in [Grid::packed(len, 1), strided, Grid::packed(len / 4, 4)] {
            let case = format!("silu_scaled_f32 {g:?} scale {scale}");
            let want = g.map(&x, |_, v| silu(v * scale));
            if g.stride == g.n {
                let inplace =
                    Answer::landed(format!("{case} in place"), &x[..want.len()], |y| unsafe {
                        silu_scaled(y, y, scale, g)
                    });
                words += inplace.holds(&want);
            }
            let copy = Answer::landed(case, &vec![STALE; want.len()], |y| unsafe {
                silu_scaled(xb.ptr().cast(), y, scale, g)
            });
            words += copy.holds(&want);
            let quotient = g.map(&x, |_, v| {
                let v = v * scale;
                v / (1.0 + (-v).exp())
            });
            copy.leaves(&quotient, "the silu as one quotient");
        }
    }
    examined(words, "silu_scaled_f32");
}

/// `sigmoid_scale_f32` over `x`, `g.stride` the gates' (`x` is packed).
fn sigmoid_scaled(x: &[f32], gate: &[f32], g: Grid) -> Answer {
    let gb = dev(&f32b(gate));
    let case = format!("sigmoid_scale_f32 {g:?} first gate {}", gate[0]);
    Answer::landed(case, x, |p| unsafe {
        launch_sigmoid_scale_f32(p, gb.ptr().cast(), g.n, g.rows, g.stride, NULL)
    })
}

#[test]
fn sigmoid_scale_is_the_hosts_sigmoid_over_a_zeroed_row() {
    const STRIDE: usize = 3;
    let gates = [
        0.3,
        -200.0,
        f32::NEG_INFINITY,
        5.5,
        f32::INFINITY,
        f32::NAN,
        -88.9,
        -0.0,
    ];
    let sigmoid = |g: f32| Scoring::Sigmoid.apply(g);
    let n = 2051;
    let x = [&SPECIALS[..], &fill(4 * n, 0x516, 3.0)].concat();
    let mut words = 0;
    for rows in 1..=4 {
        for first in 0..gates.len() {
            let live = |r: usize| gates[(first + r) % gates.len()];
            // The words between two rows' gates are decoys.
            let gate: Vec<f32> = (0..rows * STRIDE)
                .map(|i| {
                    if i % STRIDE == 0 {
                        live(i / STRIDE)
                    } else {
                        9.0
                    }
                })
                .collect();
            let g = Grid::packed(n, rows);
            let got = sigmoid_scaled(
                &x[..n * rows],
                &gate,
                Grid {
                    stride: STRIDE,
                    ..g
                },
            );
            let want = g.map(&x, |r, v| 0.0 + sigmoid(live(r)) * v);
            words += got.holds(&want);
            let bare = g.map(&x, |r, v| sigmoid(live(r)) * v);
            if !live(0).is_nan() {
                got.leaves(&bare, "no zeroed row under the product");
            }
        }
    }
    // One element a row: the gate is swept instead of `x`.
    let gate = sweep();
    let got = sigmoid_scaled(&vec![1.0; gate.len()], &gate, Grid::packed(1, gate.len()));
    let want: Vec<f32> = gate.iter().map(|&g| 0.0 + sigmoid(g)).collect();
    words += got.holds(&want);
    examined(words, "sigmoid_scale_f32");
}

// ── the fp8 table ───────────────────────────────────────────────────────────────────────────

const BLOCK: usize = 128;
/// Distinct matrices and activation rows. Entry `t` takes matrix `t / 2` and row `(t + 1) / 2`, so
/// neighbours share one or the other in turn and no two of the 80 share both.
const MATRICES: usize = 10;
const X_ROWS: usize = 8;

/// The matrices of one table.
#[derive(Clone, Copy, Debug)]
struct Fp8 {
    n_out: usize,
    k: usize,
}

/// One table entry's operands: `(w, scale, x)`.
type Entry = (*const u8, *const f32, *const f32);

/// `entries` in a launch's argument block. A slot past `count` is null, so reading one faults.
fn table(entries: &[Entry], out: *mut f32, [n_out, k, block]: [i32; 3]) -> Fp8Table {
    let entry = |i: usize| entries.get(i).copied().unwrap_or((null(), null(), null()));
    Fp8Table {
        w: std::array::from_fn(|i| entry(i).0),
        scale: std::array::from_fn(|i| entry(i).1),
        x: std::array::from_fn(|i| entry(i).2),
        out,
        count: entries.len() as i32,
        n_out,
        k,
        block,
    }
}

/// Every `counts` table of `shape` matrices against one single launch per entry; the words
/// examined.
fn fp8_tables(shape: Fp8, counts: &[usize]) -> usize {
    let Fp8 { n_out, k } = shape;
    // One tape per operand, a matrix a different window of it.
    let (w_step, s_step) = (4 * 1031, 7);
    let mut r = Lcg(0xf8 + k as u64);
    let tape = draws(&mut r, n_out * k + MATRICES * w_step);
    let mut w: Vec<u8> = tape.into_iter().map(f32_to_e4m3).collect();
    (w[5], w[3 * k + 1]) = (0x7f, 0xff);
    let grid = n_out.div_ceil(BLOCK) * k.div_ceil(BLOCK);
    let scale = block_scales(&mut r, grid + MATRICES * s_step);
    let (wb, sb) = (dev(&w), dev(&f32b(&scale)));
    let xb = dev(&f32b(&draws(&mut r, X_ROWS * k)));
    let entry = |t: usize| -> Entry {
        let (m, x) = (t / 2 % MATRICES, t.div_ceil(2) % X_ROWS);
        // SAFETY: both tapes hold `MATRICES` windows past a whole matrix, `xb` holds `X_ROWS` rows.
        unsafe {
            (
                wb.ptr().add(m * w_step),
                sb.ptr().cast::<f32>().add(m * s_step),
                xb.ptr().cast::<f32>().add(x * k),
            )
        }
    };
    let mut words = 0;
    for &count in counts {
        let entries: Vec<Entry> = (0..count).map(entry).collect();
        let stale = vec![STALE; count * n_out];
        let single = Answer::landed("gemv_fp8_bf16".into(), &stale, |out| {
            entries
                .iter()
                .enumerate()
                .try_for_each(|(t, &(w, s, x))| unsafe {
                    launch_gemv_fp8_bf16(x, w, s, 1, n_out, k, BLOCK, 1, out.add(t * n_out), NULL)
                })
        });
        let want = single.words;
        let case = format!("gemv_fp8_bf16_table {count} x {shape:?}");
        let got = Answer::landed(case, &stale, |out| unsafe {
            launch_gemv_fp8_bf16_table(
                table(&entries, out, [n_out, k, BLOCK].map(|v| v as i32)),
                NULL,
            )
        });
        words += got.holds(&want);
        assert_entries_distinct(&want, n_out);
        if count > 1 {
            let interleaved: Vec<f32> = (0..want.len())
                .map(|i| want[i % count * n_out + i / count])
                .collect();
            got.leaves(&interleaved, "outputs stored in wave order");
        }
    }
    words
}

/// No two entries answer alike, so an entry that read a neighbour's operands is visible.
fn assert_entries_distinct(want: &[f32], n_out: usize) {
    let rows: Vec<&[f32]> = want.chunks(n_out).collect();
    for (t, b) in rows.iter().enumerate() {
        for (s, a) in rows[..t].iter().enumerate() {
            let alike = nan_class_diff(Want(a), Got(b)).differing == 0;
            assert!(!alike, "entries {s} and {t} cannot be told apart");
        }
    }
}

/// The shapes are the two models' gate/up and down projections and a ragged one whose last scale
/// tile holds a single output.
#[test]
fn the_fp8_table_is_one_gemv_per_entry() {
    let all = [1, 3, 16, 64, FP8_TABLE_MAX];
    let shape = |n_out, k| Fp8 { n_out, k };
    let words = fp8_tables(shape(512, 2048), &all)
        + fp8_tables(shape(2048, 512), &[40])
        + fp8_tables(shape(640, 2560), &[FP8_TABLE_MAX])
        + fp8_tables(shape(129, 260), &all);
    examined(words, "gemv_fp8_bf16_table");
}

// ── refusals ────────────────────────────────────────────────────────────────────────────────

#[test]
fn bad_arguments_are_refused_by_code() {
    let mut buf = dev(&[0u8; 4096]);
    let p: *mut f32 = buf.ptr_mut().cast();
    let silu = |scale, [n, rows, stride]: [usize; 3]| unsafe {
        silu_scaled(p, p, scale, Grid { n, rows, stride })
    };
    let gate = |[n, rows, stride]: [usize; 3]| unsafe {
        launch_sigmoid_scale_f32(p, p.add(512), n, rows, stride, NULL)
    };
    let one: Entry = (p.cast(), p, p);
    let fp8 = |count, dims| unsafe {
        let t = Fp8Table {
            count,
            ..table(&[one; FP8_TABLE_MAX], p.add(512), dims)
        };
        launch_gemv_fp8_bf16_table(t, NULL)
    };
    let block = BLOCK as i32;
    assert_guards([
        (1001, "silu n 0", silu(1.0, [0, 1, 4])),
        (1001, "silu rows 0", silu(1.0, [4, 0, 4])),
        (1001, "silu stride below n", silu(1.0, [4, 2, 3])),
        (
            1002,
            "silu count 2^31",
            silu(1.0, [1 << 16, 1 << 15, 1 << 16]),
        ),
        (1006, "silu scale NaN", silu(f32::NAN, [4, 1, 4])),
        (1006, "silu scale inf", silu(f32::INFINITY, [4, 1, 4])),
        (1006, "silu scale -inf", silu(f32::NEG_INFINITY, [4, 1, 4])),
        (1001, "sigmoid n 0", gate([0, 1, 1])),
        (1001, "sigmoid rows 0", gate([4, 0, 1])),
        (1001, "sigmoid stride past i32", gate([4, 1, 1 << 31])),
        (1001, "table count 0", fp8(0, [4, 4, block])),
        (1001, "table count -1", fp8(-1, [4, 4, block])),
        (
            1001,
            "table count 81",
            fp8(FP8_TABLE_MAX as i32 + 1, [4, 4, block]),
        ),
        (1001, "table n_out 0", fp8(1, [0, 4, block])),
        (1001, "table k 0", fp8(1, [4, 0, block])),
        (1001, "table block 0", fp8(1, [4, 4, 0])),
        (1003, "table block 96", fp8(1, [4, 4, 96])),
    ]);
}

// ── gemm_bf16 ───────────────────────────────────────────────────────────────────────────────

/// The largest case; every other takes a prefix of its rows.
const M: usize = 9;
const N: usize = 33;
/// Around one and two 32-lane rounds, one and two 256-column windows, and whole pairs of windows.
const WIDTHS: [usize; 17] = [
    1, 2, 31, 32, 33, 255, 256, 257, 258, 300, 511, 512, 513, 514, 768, 1024, 2048,
];

/// Every second round of 32 columns becomes `f` of the round before it: the same lane's last term.
fn repeat_lanes<T: Copy>(row: &mut [T], f: fn(T) -> T) {
    for i in (32..row.len()).filter(|i| i % 64 >= 32) {
        row[i] = f(row[i - 32]);
    }
}

/// `M` activation rows and `N` bf16 weight rows of `k` columns.
struct Operands {
    k: usize,
    x: Vec<f32>,
    w: Vec<u16>,
}

impl Operands {
    /// Each lane's odd terms nearly cancel its even ones, so an extra rounding or another order
    /// shows in the leading bits.
    fn cancelling(k: usize) -> Self {
        let mut x = fill(M * k, 0x6e + k as u64, 1e4);
        let w = fill(N * k, 0x33 + k as u64, 1.0);
        let mut w: Vec<u16> = w.into_iter().map(f32_to_bf16).collect();
        x.chunks_mut(k)
            .for_each(|row| repeat_lanes(row, |v| -v * (1.0 + f32::EPSILON * 1024.0)));
        w.chunks_mut(k).for_each(|row| repeat_lanes(row, |b| b));
        Self { k, x, w }
    }

    /// [`Self::cancelling`] with infinities, NaNs, signed zeros and subnormals in some rows of
    /// each side; row 0 of both stays finite.
    fn poisoned(k: usize) -> Self {
        let mut a = Self::cancelling(k);
        a.x[2 * k - 1] = f32::INFINITY;
        a.x[2 * k + k / 2] = f32::NAN;
        a.x[3 * k] = f32::NEG_INFINITY;
        a.x[4 * k..5 * k].fill(-0.0);
        a.x[5 * k + k / 3] = f32::MAX;
        a.w[4 * k + k / 3] = f32_to_bf16(f32::INFINITY);
        a.w[6 * k - 1] = f32_to_bf16(f32::NAN);
        a.w[6 * k..7 * k].fill(0x0001);
        a.w[7 * k..8 * k].fill(0x8000);
        a
    }

    /// The `[M][N]` answers under `fold`.
    fn host(&self, fold: WaveFold) -> Vec<f32> {
        let w: Vec<f32> = self.w.iter().map(|&b| bf16_to_f32(b)).collect();
        let row = |x| w.chunks(self.k).map(move |w| fold.dot(x, w));
        self.x.chunks(self.k).flat_map(row).collect()
    }
}

/// What a sweep has seen: words that were finite, infinite and NaN on both sides.
#[derive(Default, Debug)]
struct Classes {
    finite: usize,
    infinite: usize,
    nan: usize,
}

impl Classes {
    fn count(&mut self, got: &[f32]) {
        self.finite += got.iter().filter(|v| v.is_finite()).count();
        self.infinite += got.iter().filter(|v| v.is_infinite()).count();
        self.nan += got.iter().filter(|v| v.is_nan()).count();
    }
}

/// Every `(m, n)` prefix of `a`, the weights `skip` bf16 off their
/// allocation, held to `want`; the last answer is the whole `[M][N]`.
fn gemm_prefixes(a: &Operands, skip: usize, want: &[f32], seen: &mut Classes) -> Vec<f32> {
    let xb = dev(&f32b(&a.x));
    let wb = dev(&u16b(&[&vec![0x7fc0; skip][..], &a.w].concat()));
    let mut whole = Vec::new();
    for m in [1, 2, 3, 4, 5, M] {
        for n in [1, 7, 8, 9, N] {
            let case = format!("gemm_bf16 m {m} n {n} k {} skip {skip}", a.k);
            let got = Answer::landed(case, &vec![STALE; m * n], |out| unsafe {
                launch_gemm_bf16(
                    xb.ptr().cast(),
                    wb.ptr().cast::<u16>().add(skip),
                    out,
                    m,
                    n,
                    a.k,
                    NULL,
                )
            });
            let part = Grid {
                n,
                rows: m,
                stride: N,
            }
            .map(want, |_, v| v);
            got.holds(&part);
            seen.count(&got.words);
            whole = got.words;
        }
    }
    whole
}

#[test]
fn gemm_bf16_is_the_strided_lane_fold() {
    let mut seen = Classes::default();
    let (mut unfused, mut contiguous, mut device) = (Vec::new(), Vec::new(), Vec::new());
    for k in WIDTHS {
        for a in [Operands::cancelling(k), Operands::poisoned(k)] {
            let want = a.host(BF16_WAVE);
            // 1 leaves every weight row off a dword, 2 on a dword and off 16 bytes.
            for skip in [0, 1, 2] {
                device.extend(gemm_prefixes(&a, skip, &want, &mut seen));
                unfused.extend(a.host(WaveFold {
                    step: |acc, x, w| acc + x * w,
                    ..BF16_WAVE
                }));
                contiguous.extend(a.host(WaveFold {
                    lane: |i| i / 8 % 32,
                    ..BF16_WAVE
                }));
            }
        }
    }
    println!("gemm_bf16: {seen:?}");
    assert!(
        seen.finite > 0 && seen.infinite > 0 && seen.nan > 0,
        "a class was never seen"
    );
    examined(seen.finite + seen.infinite, "gemm_bf16");
    let whole = Answer {
        case: "gemm_bf16".into(),
        words: device,
    };
    whole.leaves(&unfused, "a multiply and an add per column");
    whole.leaves(&contiguous, "eight contiguous columns to a lane");
}
