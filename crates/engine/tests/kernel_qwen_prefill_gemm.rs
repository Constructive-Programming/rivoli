//! The row-batched prefill kernels against the shipped single-row ones, element for element.
//!
//! Three claims, each a bitwise differential on the device:
//!
//! | kernel | reference | shape |
//! |---|---|---|
//! | `gemm_bf16_rows` | `gemm_bf16` at `m = 1` on each row | `rows · n` outputs |
//! | `gemm_fp8_bf16_rows` | `gemv_fp8_bf16` at `m = 1`, `groups = 1` on each row | `rows · n_out` outputs |
//! | `moe_combine_rows` | `top_k` sequential `launch_vaxpy` calls per token | `rows · hidden` outputs |
//!
//! **Bitwise, with NaN compared as a class.** The new kernels are not re-associations of the
//! shipped arithmetic; they are the same arithmetic with the row index as a runtime argument, so
//! a 1-ulp difference is a defect, not tolerance. NaN is a class because a payload is not a
//! value: two correct runs that both poison a lane agree as NaN even if the payload differs.
//!
//! **Every row count in [`ROWS`] plus a tail-sized larger case.** 1 and 2 are the degenerate
//! batches, 7 and 33 are the partial-last-block cases (8 waves per block), 8/16/31 straddle
//! block boundaries, and 33 is also the prefill tail. The bf16 draws use `n = 37`, `k = 130`
//! (not a multiple of `WAVE`); the fp8 draws use `k = 132` (a multiple of 4, because every
//! weight-row base must stay 4-byte aligned for the dword load) and a ragged 129 × 260 case
//! that puts outputs on the second scale-tile row. The fp8 scalar tail is exercised on its own
//! at `n_out = 1`, `k = 130`, where the only weight row is the aligned base.
//!
//! **Red proofs.** Each kernel carries three: a dropped row/rank, a changed accumulation order,
//! and a wrong tail. The device ones corrupt the real reference output and require the
//! comparison to redden; the host ones model the two associations on the same fixture and
//! require them to differ first (so a fixture that cannot separate them fails loudly instead of
//! passing vacuously). [`a_zero_case_comparison_is_a_failure`] is the non-vacuity gate on the
//! comparator itself.
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded
//! (`--test-threads=1`).
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use std::ffi::c_void;
use std::ops::Range;

use rivoli_backend::hip::{
    launch_gemm_bf16, launch_gemm_bf16_rows, launch_gemm_fp8_bf16_rows, launch_gemv_fp8_bf16,
    launch_moe_combine_rows, launch_vaxpy,
};
use rivoli_core::num::{e4m3_to_f32, f32_to_bf16, f32_to_e4m3};

mod common;
use common::{
    DeviceBuf, Lcg, back, block_scales, dev, draws, f32b, f32v, fill, ok, stream, u16b, zeros,
};

/// The row counts every differential arm walks — see the file header for what each one probes.
const ROWS: [usize; 7] = [1, 2, 7, 8, 16, 31, 33];

// ── the comparator ──────────────────────────────────────────────────────────────────────────

/// The reference side of a comparison.
#[derive(Clone, Copy)]
struct Want<'a>(&'a [f32]);

/// The measured side of a comparison.
#[derive(Clone, Copy)]
struct Got<'a>(&'a [f32]);

/// The arm's name, carried so a failure says which one.
#[derive(Clone, Copy)]
struct Label<'a>(&'a str);

/// Bit equality with NaN as a class. `-0.0` and `0.0` are DIFFERENT, which is the point of
/// comparing bits rather than floats.
fn same(want: f32, got: f32) -> bool {
    want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan())
}

/// The number of elements that differ, panicking on a length mismatch or an empty case. An
/// empty case is a FAILURE: a row that examined nothing is not a pass.
fn mismatches(want: Want, got: Got, label: Label) -> usize {
    assert_eq!(
        want.0.len(),
        got.0.len(),
        "{}: {} want vs {} got elements",
        label.0,
        want.0.len(),
        got.0.len()
    );
    assert!(!want.0.is_empty(), "{}: zero cases examined", label.0);
    want.0
        .iter()
        .zip(got.0)
        .filter(|(a, b)| !same(**a, **b))
        .count()
}

/// Assert the two outputs are bit-identical (NaN as a class), naming the first disagreement.
fn assert_identical(want: Want, got: Got, label: Label) {
    let n = mismatches(want, got, label);
    let first = want
        .0
        .iter()
        .zip(got.0)
        .position(|(a, b)| !same(*a, *b))
        .map(|i| (i, want.0[i].to_bits(), got.0[i].to_bits()));
    assert_eq!(
        n,
        0,
        "{}: {n} of {} differ; first {first:?}",
        label.0,
        want.0.len()
    );
    println!(
        "{}: {} elements bit-identical (NaN as a class)",
        label.0,
        want.0.len()
    );
}

/// The red half: the comparison MUST find a difference, or the arm examined nothing.
fn red(want: Want, got: Got, label: Label) {
    let n = mismatches(want, got, label);
    assert!(n > 0, "{}: the gate did NOT redden", label.0);
    println!("RED {}: {n} of {} elements differ", label.0, want.0.len());
}

/// Zero a span of a copy of the reference — the dropped-row/rank/tail defect — and require the
/// gate to redden.
fn red_with_zeroed(want: Want, span: Range<usize>, label: Label) {
    let mut dropped = want.0.to_vec();
    dropped[span].fill(0.0);
    red(want, Got(&dropped), label);
}

/// A host red proof: two models of the same operands, asserted to differ before the gate is
/// required to redden. `why` is the fixture's claim, kept as the assertion's message.
fn red_host(want: f32, got: f32, label: Label, why: &str) {
    assert_ne!(want.to_bits(), got.to_bits(), "{why}");
    red(Want(&[want]), Got(&[got]), label);
}

/// A device red proof: the arm's differential first, then the reference with `span` zeroed.
fn red_after_zeroing(case: Case, span: Range<usize>, arm: Label, label: Label) {
    let want = differential(case, arm);
    red_with_zeroed(Want(&want), span, label);
}

#[test]
#[should_panic(expected = "zero cases examined")]
fn a_zero_case_comparison_is_a_failure() {
    let _ = mismatches(Want(&[]), Got(&[]), Label("empty"));
}

// ── fixture draws ───────────────────────────────────────────────────────────────────────────

/// Finite extremes that make cancellation matter, and non-finite values that must propagate.
const FINITE: [f32; 12] = [
    0.0,
    -0.0,
    1e30,
    -1e30,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    3.0e-40,
    -3.0e-40,
    1.0,
    -1.0,
    7.0,
    -7.0,
];
const NONFINITE: [f32; 6] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0, 0.0];

/// `n` values cycling a pattern — adversarial operands in one call.
fn cycle(pattern: &[f32], n: usize) -> Vec<f32> {
    (0..n).map(|i| pattern[i % pattern.len()]).collect()
}

/// f32 draws narrowed to bf16 codes, the only precision the kernel ever sees.
fn bf16_codes(values: &[f32]) -> Vec<u16> {
    values.iter().map(|x| f32_to_bf16(*x)).collect()
}

/// An e4m3 byte pattern decoded to the f32 the LUT would produce, for the host models below.
fn decoded(pattern: &[u8], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| e4m3_to_f32(pattern[i % pattern.len()]))
        .collect()
}

/// A draw test's non-vacuity tally, printed under the test's own name.
fn report(examined: usize, what: &str) {
    assert!(examined > 0, "zero outputs examined");
    println!("{what}: {examined} outputs");
}

// ── the device side ────────────────────────────────────────────────────────────────────────

/// Where an arm's launch leaves its answer, and the kernel name its code is checked under.
enum Read<'a> {
    /// The zeroed destination `device_arm` allocated.
    Out(&'a str),
    /// Uploaded input `i`, written in place.
    In(&'a str, usize),
}

/// One arm's device side: the inputs uploaded, a zeroed destination, a stream, and the synced
/// readback. The launch is the caller's closure, so the arms that differ only in their kernel
/// call do not restate this scaffolding.
fn device_arm(
    out_len: usize,
    inputs: &[&[u8]],
    read: Read,
    launch: impl FnOnce(&[DeviceBuf], *mut f32, *mut c_void) -> anyhow::Result<()>,
) -> Vec<f32> {
    let bufs: Vec<DeviceBuf> = inputs.iter().map(|b| dev(b)).collect();
    let mut out = zeros(out_len * 4);
    let s = stream();
    let out_ptr = out.ptr_mut() as *mut f32;
    let raw = s.raw();
    let result = launch(&bufs, out_ptr, raw);
    match read {
        Read::Out(name) => {
            ok(result, name);
            f32v(&back(&out))
        }
        Read::In(name, i) => {
            ok(result, name);
            f32v(&back(&bufs[i]))
        }
    }
}

/// The reference side of a row-batched arm: one launch per row into that row's slice.
fn row_reference(
    out_len: usize,
    rows: usize,
    inputs: &[&[u8]],
    launch: impl Fn(&[DeviceBuf], *mut f32, usize, *mut c_void),
) -> Vec<f32> {
    device_arm(out_len, inputs, Read::Out("single row"), |bufs, out, s| {
        for r in 0..rows {
            launch(bufs, out, r, s);
        }
        Ok(())
    })
}

// ── cases ──────────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct Gemm {
    rows: usize,
    n: usize,
    k: usize,
}

#[derive(Clone, Copy, Debug)]
struct Fp8 {
    rows: usize,
    n_out: usize,
    k: usize,
}

/// The scale-tile width production fp8 GEMMs use (`FP8_BLOCK`).
const BLOCK: usize = 128;

#[derive(Clone, Copy, Debug)]
struct Moe {
    rows: usize,
    hidden: usize,
    top_k: usize,
}

/// A bf16 GEMM case's geometry.
fn gemm(rows: usize, n: usize, k: usize) -> Gemm {
    Gemm { rows, n, k }
}

/// An fp8 GEMM case's geometry at the production tile width.
fn fp8(rows: usize, n_out: usize, k: usize) -> Fp8 {
    Fp8 { rows, n_out, k }
}

/// A MoE combine case's geometry.
fn moe(rows: usize, hidden: usize, top_k: usize) -> Moe {
    Moe {
        rows,
        hidden,
        top_k,
    }
}

fn gemm_outputs(c: Gemm) -> usize {
    c.rows * c.n
}

fn fp8_outputs(c: Fp8) -> usize {
    c.rows * c.n_out
}

fn fp8_scale_len(c: Fp8) -> usize {
    c.n_out.div_ceil(BLOCK) * c.k.div_ceil(BLOCK)
}

fn moe_outputs(c: Moe) -> usize {
    c.rows * c.hidden
}

/// The ranks in the order the fold walks them.
fn moe_order(c: Moe) -> Vec<usize> {
    (0..c.top_k).collect()
}

/// One bf16 GEMM case's operands.
#[derive(Clone, Copy)]
struct GemmOperands<'a> {
    x: &'a [f32],
    w: &'a [u16],
    c: Gemm,
}

/// One fp8 GEMM case's operands.
#[derive(Clone, Copy)]
struct Fp8Operands<'a> {
    x: &'a [f32],
    w: &'a [u8],
    scale: &'a [f32],
    c: Fp8,
}

/// One MoE combine case's operands.
#[derive(Clone, Copy)]
struct MoeOperands<'a> {
    sub: &'a [f32],
    acc: &'a [f32],
    weights: &'a [f32],
    c: Moe,
}

/// The ranks a token folds, in the order the arm walks them.
#[derive(Clone, Copy)]
struct RankOrder<'a>(&'a [usize]);

/// One arm, whichever kernel it scores.
#[derive(Clone, Copy)]
enum Case<'a> {
    Gemm(GemmOperands<'a>),
    Fp8(Fp8Operands<'a>),
    Moe(MoeOperands<'a>),
}

/// The `Case` for one bf16 GEMM arm.
fn gemm_case<'a>(c: Gemm, x: &'a [f32], w: &'a [u16]) -> Case<'a> {
    Case::Gemm(GemmOperands { x, w, c })
}

/// The `Case` for one fp8 GEMM arm.
fn fp8_case<'a>(c: Fp8, x: &'a [f32], w: &'a [u8], scale: &'a [f32]) -> Case<'a> {
    Case::Fp8(Fp8Operands { x, w, scale, c })
}

/// The operands of one MoE arm.
fn moe_operands<'a>(c: Moe, sub: &'a [f32], acc: &'a [f32], weights: &'a [f32]) -> MoeOperands<'a> {
    MoeOperands {
        sub,
        acc,
        weights,
        c,
    }
}

/// The `Case` for one MoE arm.
fn moe_case<'a>(c: Moe, sub: &'a [f32], acc: &'a [f32], weights: &'a [f32]) -> Case<'a> {
    Case::Moe(moe_operands(c, sub, acc, weights))
}

/// The row-batched launch for `case`, read back after the device joins.
fn batched(case: Case) -> Vec<f32> {
    match case {
        Case::Gemm(a) => {
            let (c, (xb, wb)) = (a.c, (f32b(a.x), u16b(a.w)));
            device_arm(
                gemm_outputs(c),
                &[xb.as_slice(), wb.as_slice()],
                Read::Out("gemm_bf16_rows"),
                |bufs, out, s| unsafe {
                    launch_gemm_bf16_rows(
                        bufs[0].ptr() as *const f32,
                        bufs[1].ptr() as *const u16,
                        out,
                        c.rows,
                        c.n,
                        c.k,
                        s,
                    )
                },
            )
        }
        Case::Fp8(a) => {
            let (c, (xb, sb)) = (a.c, (f32b(a.x), f32b(a.scale)));
            device_arm(
                fp8_outputs(c),
                &[xb.as_slice(), a.w, sb.as_slice()],
                Read::Out("gemm_fp8_bf16_rows"),
                |bufs, out, s| unsafe {
                    launch_gemm_fp8_bf16_rows(
                        bufs[0].ptr() as *const f32,
                        bufs[1].ptr(),
                        bufs[2].ptr() as *const f32,
                        out,
                        c.rows,
                        c.n_out,
                        c.k,
                        BLOCK,
                        s,
                    )
                },
            )
        }
        Case::Moe(a) => {
            let (c, (sb, ab, wb)) = (a.c, (f32b(a.sub), f32b(a.acc), f32b(a.weights)));
            device_arm(
                moe_outputs(c),
                &[sb.as_slice(), ab.as_slice(), wb.as_slice()],
                Read::Out("moe_combine_rows"),
                |bufs, out, s| unsafe {
                    launch_moe_combine_rows(
                        bufs[0].ptr() as *const f32,
                        bufs[1].ptr() as *const f32,
                        bufs[2].ptr() as *const f32,
                        out,
                        c.rows,
                        c.hidden,
                        c.top_k,
                        s,
                    )
                },
            )
        }
    }
}

/// The shipped single-row reference for `case`.
fn reference(case: Case) -> Vec<f32> {
    match case {
        Case::Gemm(a) => {
            let c = a.c;
            let (xb, wb) = (f32b(a.x), u16b(a.w));
            row_reference(
                gemm_outputs(c),
                c.rows,
                &[xb.as_slice(), wb.as_slice()],
                |bufs, out, r, s| unsafe {
                    ok(
                        launch_gemm_bf16(
                            (bufs[0].ptr() as *const f32).add(r * c.k),
                            bufs[1].ptr() as *const u16,
                            out.add(r * c.n),
                            1,
                            c.n,
                            c.k,
                            s,
                        ),
                        "gemm_bf16 m=1",
                    );
                },
            )
        }
        Case::Fp8(a) => {
            let c = a.c;
            let (xb, sb) = (f32b(a.x), f32b(a.scale));
            row_reference(
                fp8_outputs(c),
                c.rows,
                &[xb.as_slice(), a.w, sb.as_slice()],
                |bufs, out, r, s| unsafe {
                    ok(
                        launch_gemv_fp8_bf16(
                            (bufs[0].ptr() as *const f32).add(r * c.k),
                            bufs[1].ptr(),
                            bufs[2].ptr() as *const f32,
                            1,
                            c.n_out,
                            c.k,
                            BLOCK,
                            1,
                            out.add(r * c.n_out),
                            s,
                        ),
                        "gemv_fp8_bf16 m=1",
                    );
                },
            )
        }
        Case::Moe(a) => moe_sequential(a, RankOrder(&moe_order(a.c))),
    }
}

/// `top_k` sequential `vaxpy` calls per token, folded in `order`.
fn moe_sequential(a: MoeOperands, order: RankOrder) -> Vec<f32> {
    let (sb, ab) = (f32b(a.sub), f32b(a.acc));
    let weights = a.weights;
    let c = a.c;
    device_arm(
        moe_outputs(c),
        &[sb.as_slice(), ab.as_slice()],
        Read::In("vaxpy rank", 0),
        |bufs, _out, s| unsafe {
            let (rp, ap) = (bufs[0].ptr() as *mut f32, bufs[1].ptr() as *const f32);
            for r in 0..c.rows {
                for &rank in order.0 {
                    ok(
                        launch_vaxpy(
                            rp.add(r * c.hidden),
                            ap.add((r * c.top_k + rank) * c.hidden),
                            weights[r * c.top_k + rank],
                            c.hidden,
                            s,
                        ),
                        "vaxpy rank",
                    );
                }
            }
            Ok(())
        },
    )
}

/// Assert one arm bit-identical, returning the reference for a red proof.
fn differential(case: Case, label: Label) -> Vec<f32> {
    let want = reference(case);
    let got = batched(case);
    assert_identical(Want(&want), Got(&got), label);
    want
}

// ── host models ────────────────────────────────────────────────────────────────────────────

/// The wave ladder the kernel uses: lane-strided `fma`, then `+ shfl_down` over 16, 8, 4, 2, 1
/// (a lane whose source leaves the wave reads itself).
const LANES: usize = 32;

struct Wave<'a> {
    x: &'a [f32],
    w: &'a [f32],
    k: usize,
}

fn wave_dot(wave: Wave) -> f32 {
    let mut lanes = [0.0f32; LANES];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < wave.k {
            acc = wave.x[i].mul_add(wave.w[i], acc);
            i += LANES;
        }
        *slot = acc;
    }
    for &off in &[16usize, 8, 4, 2, 1] {
        lanes = shuffle(lanes, off);
    }
    lanes[0]
}

/// One `shfl_down` step: lane `l` adds the lane `off` above it, or itself at the wave's edge.
fn shuffle(lanes: [f32; LANES], off: usize) -> [f32; LANES] {
    let mut next = lanes;
    for (lane, slot) in next.iter_mut().enumerate() {
        let src = if lane + off >= LANES {
            lane
        } else {
            lane + off
        };
        *slot = lanes[lane] + lanes[src];
    }
    next
}

/// The pair of rows the host dot models fold.
#[derive(Clone, Copy, Debug)]
struct Pair<'a>(&'a [f32], &'a [f32]);

/// A sequential k-sum — the association the kernel must NOT use.
fn sequential_dot(p: Pair) -> f32 {
    p.0.iter()
        .zip(p.1)
        .fold(0.0f32, |acc, (&x, &w)| x.mul_add(w, acc))
}

/// The fp8 dword pass at scale 1: `fma(1, quad, acc)` per four columns.
fn fp8_dwords(p: Pair) -> f32 {
    p.0.chunks_exact(4)
        .zip(p.1.chunks_exact(4))
        .fold(0.0f32, |acc, (xq, wq)| {
            let q = xq[3].mul_add(
                wq[3],
                xq[2].mul_add(wq[2], xq[0].mul_add(wq[0], xq[1] * wq[1])),
            );
            1.0f32.mul_add(q, acc)
        })
}

/// The kernel's dword pass and scalar tail, at scale 1 (the kernel's `fma(s, quad, acc)` and
/// `fma(x·l, s, acc)` with `s = 1`).
fn fp8_kernel_dot(p: Pair) -> f32 {
    let mut acc = fp8_dwords(p);
    let n4 = p.0.len() / 4 * 4;
    for (&x, &w) in p.0[n4..].iter().zip(&p.1[n4..]) {
        acc = (x * w).mul_add(1.0, acc);
    }
    acc
}

/// The dword pass alone, tail dropped — the tail-addressing defect.
fn fp8_dword_only(p: Pair) -> f32 {
    fp8_dwords(p)
}

/// One token's rank fold, and the two roundings it can be computed with.
#[derive(Clone, Copy)]
struct Fold<'a> {
    weights: &'a [f32],
    acc: &'a [f32],
    sub: f32,
}

/// `vaxpy`'s `v + w·a` — two roundings.
fn fold_mul_add(f: Fold) -> f32 {
    f.weights
        .iter()
        .zip(f.acc)
        .fold(f.sub, |v, (&w, &a)| v + w * a)
}

/// A fused `fma` — one rounding. The kernel must be the former: that is `vaxpy`'s body.
fn fold_fma(f: Fold) -> f32 {
    f.weights
        .iter()
        .zip(f.acc)
        .fold(f.sub, |v, (&w, &a)| w.mul_add(a, v))
}

// ── draws ──────────────────────────────────────────────────────────────────────────────────

/// The fp8 draw order: weights, scales, activations — the shared order every fp8 oracle here
/// uses, so a seed means the same data at both call sites.
struct Fp8Draw {
    x: Vec<f32>,
    w: Vec<u8>,
    scale: Vec<f32>,
}

fn fp8_draw(c: Fp8, seed: u64) -> Fp8Draw {
    let mut r = Lcg(seed);
    let w: Vec<u8> = (0..c.n_out * c.k).map(|_| f32_to_e4m3(r.f())).collect();
    let scale = block_scales(&mut r, fp8_scale_len(c));
    let x = draws(&mut r, c.rows * c.k);
    Fp8Draw { x, w, scale }
}

struct MoeDraw {
    sub: Vec<f32>,
    acc: Vec<f32>,
    weights: Vec<f32>,
}

fn moe_draw(c: Moe, seed: u64) -> MoeDraw {
    MoeDraw {
        sub: fill(c.rows * c.hidden, seed, 1.0),
        acc: fill(c.rows * c.top_k * c.hidden, seed ^ 0xa11, 1.0),
        weights: fill(c.rows * c.top_k, seed ^ 0xb22, 1.0),
    }
}

/// Walk every draw cell at every row count, tallying the outputs compared.
fn draw_arms(
    cells: &[(usize, usize, u64)],
    what: Label,
    mut arm: impl FnMut(usize, usize, usize, u64) -> Vec<f32>,
) {
    let mut examined = 0usize;
    for rows in ROWS {
        for &(a, b, seed) in cells {
            examined += arm(rows, a, b, seed).len();
        }
    }
    report(examined, what.0);
}

// ── K1: gemm_bf16_rows ──────────────────────────────────────────────────────────────────────

#[test]
fn gemm_bf16_rows_matches_single_row_over_draws() {
    draw_arms(
        &[(37, 130, 0x51), (37, 130, 0x77), (129, 129, 0x91)],
        Label("gemm_bf16_rows draws"),
        |rows, n, k, seed| {
            let c = gemm(rows, n, k);
            let x = fill(rows * k, seed, 1.0);
            let w = bf16_codes(&fill(n * k, seed ^ 0xbf16, 1.0));
            let label = format!("gemm_bf16_rows rows={rows} n={n} k={k} seed={seed:#x}");
            differential(gemm_case(c, &x, &w), Label(&label))
        },
    );
}

#[test]
fn gemm_bf16_rows_real_widths() {
    for (n, k) in [(768usize, 2560usize), (2560, 768)] {
        let c = gemm(33, n, k);
        let x = fill(c.rows * k, 0xa1 + n as u64, 1.0);
        let w = bf16_codes(&fill(n * k, 0xb2 + n as u64, 1.0));
        differential(
            gemm_case(c, &x, &w),
            Label(&format!("gemm_bf16_rows real n={n} k={k} rows=33")),
        );
    }
}

#[test]
fn gemm_bf16_rows_adversarial() {
    let c = gemm(7, 33, 129);
    for (i, pattern) in [&FINITE[..], &NONFINITE[..]].into_iter().enumerate() {
        let x = cycle(pattern, c.rows * c.k);
        let w = bf16_codes(&cycle(pattern, c.n * c.k));
        differential(
            gemm_case(c, &x, &w),
            Label(&format!("gemm_bf16_rows adversarial #{i}")),
        );
    }
}

#[test]
fn gemm_bf16_rows_red_proof_dropped_row() {
    let c = gemm(7, 17, 130);
    let x = fill(c.rows * c.k, 0x31, 1.0);
    let w = bf16_codes(&fill(c.n * c.k, 0x32, 1.0));
    red_after_zeroing(
        gemm_case(c, &x, &w),
        c.n..2 * c.n,
        Label("gemm_bf16_rows dropped-row arm"),
        Label("gemm_bf16_rows dropped row"),
    );
}

#[test]
fn gemm_bf16_rows_red_proof_accumulation_order() {
    let k = 130;
    let x = fill(k, 0x41, 1.0);
    let w = fill(k, 0x42, 1.0);
    red_host(
        wave_dot(Wave { x: &x, w: &w, k }),
        sequential_dot(Pair(&x, &w)),
        Label("gemm_bf16_rows accumulation order"),
        "fixture does not separate the wave ladder from a sequential k-sum",
    );
}

#[test]
fn gemm_bf16_rows_red_proof_tail() {
    let c = gemm(7, 5, 130);
    let x = fill(c.rows * c.k, 0x43, 1.0);
    let w = bf16_codes(&fill(c.n * c.k, 0x44, 1.0));
    // 7 × 5 = 35 waves: the last of 5 blocks carries 3 of its 8 waves.
    red_after_zeroing(
        gemm_case(c, &x, &w),
        32..35,
        Label("gemm_bf16_rows tail arm"),
        Label("gemm_bf16_rows tail waves"),
    );
}

// ── K2: gemm_fp8_bf16_rows ─────────────────────────────────────────────────────────────────

#[test]
fn gemm_fp8_bf16_rows_matches_single_row_over_draws() {
    draw_arms(
        &[(37, 132, 0x61), (37, 132, 0x67), (129, 260, 0x71)],
        Label("gemm_fp8_bf16_rows draws"),
        |rows, n_out, k, seed| {
            let c = fp8(rows, n_out, k);
            let d = fp8_draw(c, seed);
            let label =
                format!("gemm_fp8_bf16_rows rows={rows} n_out={n_out} k={k} seed={seed:#x}");
            differential(fp8_case(c, &d.x, &d.w, &d.scale), Label(&label))
        },
    );
}

/// The scalar tail of the fp8 dot — columns past the last dword — on the device.
///
/// `n_out = 1` is what makes it safe: the kernel's dword load requires every weight-row base
/// 4-byte aligned, and `w + j·k` is aligned for all `j` only when `k` is a multiple of 4. With
/// one output row the only base is `w` itself, so a ragged `k` (130 = 32 dwords + 2 columns)
/// enters `fp8_dot_strided_r`'s tail loop without a misaligned load.
#[test]
fn gemm_fp8_bf16_rows_scalar_tail() {
    let mut examined = 0usize;
    for rows in ROWS {
        let c = fp8(rows, 1, 130);
        let d = fp8_draw(c, 0x6d);
        let want = differential(
            fp8_case(c, &d.x, &d.w, &d.scale),
            Label(&format!("gemm_fp8_bf16_rows scalar tail rows={rows}")),
        );
        examined += want.len();
    }
    report(examined, "gemm_fp8_bf16_rows scalar tail");
}

#[test]
fn gemm_fp8_bf16_rows_real_widths() {
    for (n_out, k) in [(768usize, 2560usize), (2560, 768)] {
        let c = fp8(33, n_out, k);
        let d = fp8_draw(c, 0xc1 + n_out as u64);
        differential(
            fp8_case(c, &d.x, &d.w, &d.scale),
            Label(&format!(
                "gemm_fp8_bf16_rows real n_out={n_out} k={k} rows=33"
            )),
        );
    }
}

/// Byte patterns that walk e4m3's specials (±0, subnormal, ±max, the two NaN encodings) and
/// scale values that include zero, subnormal, infinity and NaN.
const BYTES: [u8; 10] = [0x00, 0x80, 0x7e, 0x7f, 0xff, 0x01, 0x7d, 0x81, 0x38, 0xb8];
const SCALES: [f32; 9] = [
    1.0,
    -1.0,
    0.0,
    -0.0,
    1e30,
    1e-30,
    f32::MIN_POSITIVE,
    f32::INFINITY,
    f32::NAN,
];

#[test]
fn gemm_fp8_bf16_rows_adversarial() {
    let c = fp8(7, 17, 132);
    let w: Vec<u8> = (0..c.n_out * c.k).map(|i| BYTES[i % BYTES.len()]).collect();
    let scale: Vec<f32> = (0..fp8_scale_len(c))
        .map(|i| SCALES[i % SCALES.len()])
        .collect();
    for (i, pattern) in [&FINITE[..], &NONFINITE[..]].into_iter().enumerate() {
        let x = cycle(pattern, c.rows * c.k);
        differential(
            fp8_case(c, &x, &w, &scale),
            Label(&format!("gemm_fp8_bf16_rows adversarial #{i}")),
        );
    }
}

#[test]
fn gemm_fp8_bf16_rows_red_proof_dropped_row() {
    let c = fp8(7, 17, 132);
    let d = fp8_draw(c, 0x81);
    red_after_zeroing(
        fp8_case(c, &d.x, &d.w, &d.scale),
        c.n_out..2 * c.n_out,
        Label("gemm_fp8_bf16_rows dropped-row arm"),
        Label("gemm_fp8_bf16_rows dropped row"),
    );
}

#[test]
fn gemm_fp8_bf16_rows_red_proof_accumulation_order() {
    let x = fill(8, 0x82, 1.0);
    let w = decoded(&[0x38, 0x40, 0xb8, 0x00], 8);
    red_host(
        fp8_kernel_dot(Pair(&x, &w)),
        sequential_dot(Pair(&x, &w)),
        Label("gemm_fp8_bf16_rows accumulation order"),
        "fixture does not separate the dword quad from a column fold",
    );
}

#[test]
fn gemm_fp8_bf16_rows_red_proof_tail() {
    let x = fill(6, 0x83, 1.0);
    let w = decoded(&[0x38, 0x40, 0xb8, 0x00], 6);
    red_host(
        fp8_kernel_dot(Pair(&x, &w)),
        fp8_dword_only(Pair(&x, &w)),
        Label("gemm_fp8_bf16_rows scalar tail"),
        "fixture has a zero scalar tail, so the defect is invisible",
    );
}

#[test]
fn gemm_fp8_bf16_rows_red_proof_last_wave() {
    let c = fp8(7, 17, 132);
    let d = fp8_draw(c, 0x84);
    // 7 × 17 = 119 waves: the last of 15 blocks carries 7 of its 8 waves.
    red_after_zeroing(
        fp8_case(c, &d.x, &d.w, &d.scale),
        112..119,
        Label("gemm_fp8_bf16_rows last-wave arm"),
        Label("gemm_fp8_bf16_rows tail waves"),
    );
}

// ── K3: moe_combine_rows ───────────────────────────────────────────────────────────────────

#[test]
fn moe_combine_rows_matches_sequential_vaxpy_over_draws() {
    draw_arms(
        &[(257, 10, 0xd1), (257, 10, 0xd7)],
        Label("moe_combine_rows draws"),
        |rows, hidden, top_k, seed| {
            let c = moe(rows, hidden, top_k);
            let d = moe_draw(c, seed);
            let label = format!("moe_combine_rows rows={rows} hidden={hidden} seed={seed:#x}");
            differential(
                moe_case(c, &d.sub, &d.acc, &d.weights),
                Label(label.as_str()),
            )
        },
    );
}

#[test]
fn moe_combine_rows_real_width() {
    let c = moe(33, 2560, 10);
    let d = moe_draw(c, 0xe1);
    differential(
        moe_case(c, &d.sub, &d.acc, &d.weights),
        Label("moe_combine_rows real hidden=2560 rows=33"),
    );
}

#[test]
fn moe_combine_rows_adversarial() {
    let c = moe(7, 33, 10);
    for (i, pattern) in [&FINITE[..], &NONFINITE[..]].into_iter().enumerate() {
        let sub = cycle(pattern, c.rows * c.hidden);
        let acc = cycle(pattern, c.rows * c.top_k * c.hidden);
        let weights = fill(c.rows * c.top_k, 0xf1 + i as u64, 1.0);
        differential(
            moe_case(c, &sub, &acc, &weights),
            Label(&format!("moe_combine_rows adversarial #{i}")),
        );
    }
}

#[test]
fn moe_combine_rows_red_proof_dropped_rank() {
    let c = moe(7, 257, 10);
    let d = moe_draw(c, 0xd9);
    let full = differential(
        moe_case(c, &d.sub, &d.acc, &d.weights),
        Label("moe_combine_rows dropped-rank arm"),
    );
    let ranks = moe_order(c);
    let dropped = moe_sequential(
        moe_operands(c, &d.sub, &d.acc, &d.weights),
        RankOrder(&ranks[..ranks.len() - 1]),
    );
    assert!(
        mismatches(Want(&full), Got(&dropped), Label("rank arm")) > 0,
        "fixture does not separate a dropped last rank"
    );
    red(
        Want(&full),
        Got(&dropped),
        Label("moe_combine_rows dropped rank"),
    );
}

#[test]
fn moe_combine_rows_red_proof_rank_order() {
    let c = moe(7, 257, 10);
    let d = moe_draw(c, 0xda);
    let ranks = moe_order(c);
    let reversed: Vec<usize> = ranks.iter().rev().copied().collect();
    let want = moe_sequential(
        moe_operands(c, &d.sub, &d.acc, &d.weights),
        RankOrder(&ranks),
    );
    let got = moe_sequential(
        moe_operands(c, &d.sub, &d.acc, &d.weights),
        RankOrder(&reversed),
    );
    assert!(
        mismatches(Want(&want), Got(&got), Label("rank order arm")) > 0,
        "fixture does not separate forward from reversed rank order"
    );
    red(Want(&want), Got(&got), Label("moe_combine_rows rank order"));
}

#[test]
fn moe_combine_rows_red_proof_fused_fold() {
    let weights = [1e20f32];
    let acc = [1.0000001f32];
    let f = Fold {
        weights: &weights,
        acc: &acc,
        sub: -1e20,
    };
    red_host(
        fold_mul_add(f),
        fold_fma(f),
        Label("moe_combine_rows fused fold"),
        "fixture does not separate one f32 FMA from a multiply plus an add",
    );
}

#[test]
fn moe_combine_rows_red_proof_tail() {
    let c = moe(7, 257, 10);
    let d = moe_draw(c, 0xdd);
    let want = differential(
        moe_case(c, &d.sub, &d.acc, &d.weights),
        Label("moe_combine_rows tail arm"),
    );
    // 7 × 257 = 1799 elements: the last of 8 blocks carries 7 of its 256.
    red_with_zeroed(
        Want(&want),
        1792..1799,
        Label("moe_combine_rows element tail"),
    );
}
