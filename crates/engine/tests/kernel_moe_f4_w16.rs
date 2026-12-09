//! **The gathered fp4 range on the matrix cores (`nrow = 16`, the `_w16` pair) against an f64
//! oracle: every difference must be a rounding flip that the matrix core's MEASURED
//! accumulator bound explains.**
//!
//! The w16 pair's products are exact (every operand is a bf16 value, `moe_wmma.rs` argues why);
//! its sums are not the dot kernels'. The exact answer is an f64 host pipeline of the same
//! contract — f64 gate/up dots, `swiglu_clamped` and `bf16(· w)` in f32 as the kernels spell
//! them, the oracle's `act_quant` (bit-identical to the device's, `kernel_v4_quant.rs`), an f64
//! down dot, `bf16`, and the fixed-point add — so a kernel can differ from it only through
//! summation, and only visibly where a rounding flips at a boundary.
//!
//! **First specification, RED (2026-12-09): "no further from the oracle than the fp32 dots".**
//! Its floor was measured on the g8 pair (draws 0x7701/0x7702) before the w16 pair ever ran:
//! per-element worst over row RMS 4.0e-3, RMS error over RMS output 1.05e-7, 0 `h` flips. The
//! w16 pair then landed inside the worst (2.6e-3) and the flips (0) but 360× outside the RMS
//! (3.8e-5): ~1% of the down outputs of every large row rounded the other way, where g8 flipped
//! almost none. (The next draw also showed the 0-flip floor was too tight for g8 itself: 1 `h`
//! flip on 0x7802, where w16 had 2.) Cause,
//! measured with `/var/cache/rivoli/scratch/wmma-probe` (`bound.cpp`): the matrix core's
//! accumulator TRUNCATES — even an exact small-integer sum comes back low under cancellation
//! (`-6 → c0c0000b`, 11 ulp), a property of the hardware, not of the kernel. So the claim was
//! false and the gate was right to say so.
//!
//! **The specification that replaced it: flips only where the bound allows.** One WMMA's
//! error, over 5.1M outputs of operands shaped like the kernel's (fp8-valued A over 2^-16..2^18,
//! e2m1 B, C zero or a prior sum), was at worst `2^-22.06 · Σ|terms|` (already the worst at 1M;
//! `bound.cpp`, gfx1151, 2026-12-09). [`WMMA_EPS`] is that, rounded up one binade. The kernel
//! chains two WMMAs per 32-wide group (the second's `C` is the first's sum, so the group costs
//! at most `2ε` of its `Σ|h·w|`) and folds each group into an f32 sum with one IEEE add, so a
//! down output's error is under `B = (2ε + groups · 2^-24) · Σ_j |h_j · w_j|`. For every
//! output, each routed expert may contribute one bf16 rounding flip ONLY if its exact `dv`
//! lies within `B` of a bf16 rounding boundary; the output's error must fit in the sum of
//! those flips. Pass 1 the same way: a quantized `h` element may differ only where moving its
//! gate or up dot by the bound changes it ([`pass1`]); pass 2 is then re-scored from the
//! kernel's OWN `h` row, so a legitimate pass-1 flip is not charged to pass 2.
//!
//! **Vacuity refusals:** every reference output finite with a nonzero RMS per row, at least one
//! short (padded) tile and one full tile in every draw, and the count of compared values
//! printed and refused at zero.
//!
//! **Shapes:** `hidden` 1536, `inter` 768 — whole `ACT_QUANT_BLOCK`s and WMMA blocks, small
//! enough that the f64 reference runs in seconds in the dev profile. 32 prompt rows route to
//! 6 of 12 experts, ~16 rows per expert, so the draws mix full tiles, short tiles and experts
//! with two tiles. The rows are `common::rows`' adversarial kinds, act-quantized as the engine
//! quantizes `xq`.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]

mod common;
use common::moe::{TileRow, desc_buf, f4_matrix, routes, tiles};
use common::{DeviceBuf, Mix, back, dev, f32b, stream, token_rows, zeros};
use rivoli_backend::hip::{ExpertDescF4, device_sync, launch_moe_expert_range_f4_gather};
use rivoli_oracles::v4oracle::numerics::{
    act_quant_inplace, bf16_decode, bf16_encode, e2m1_decode, e8m0_decode,
};

// 52 and 28 groups of 32: multiples of act_quant's 128-wide blocks but not of the kernel's
// 8-group line burst, so both passes run the full-line body AND the one-group tail.
const HIDDEN: usize = 1664;
const INTER: usize = 896;
const POOL: usize = 12;
const TOP_K: usize = 6;
const ROWS: usize = 32;
/// V4's `swiglu_limit`.
const LIMIT: f32 = 10.0;
/// `moe_fixed`'s scale (`prelude::MOE_ACC_SHIFT` = 44).
const ACC_SCALE: f64 = (1u64 << 44) as f64;

/// The draws the gate scores. (The first specification's floor was measured on 0x7701/0x7702.)
const GATE_SEEDS: [u64; 2] = [0x7801, 0x7802];

/// One WMMA's error over the sum of its terms' magnitudes: measured worst `2^-22.06`
/// (module header), rounded up to the next binade so a finite sample is not the bound.
const WMMA_EPS: f64 = 1.0 / (1u64 << 21) as f64;

/// The fold of each group's partial into the f32 sum: one IEEE add, half an ulp of `2^-23`.
const F32_EPS: f64 = 1.0 / (1u64 << 24) as f64;

/// One expert's three fp4 matrices on the host: `[packed, scales]` each.
struct HostExpert([[Vec<u8>; 2]; 3]);

/// The pool, host and device.
struct Pool {
    host: Vec<HostExpert>,
    descs: Vec<ExpertDescF4>,
    _bufs: Vec<DeviceBuf>,
}

fn pool(m: &mut Mix) -> Pool {
    let (mut host, mut descs, mut bufs) = (vec![], vec![], vec![]);
    for _ in 0..POOL {
        let mats =
            [(INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)].map(|(r, c)| f4_matrix(m, r, c));
        let p: Vec<(*const u8, *const u8)> = mats
            .iter()
            .map(|[w, s]| {
                bufs.push(dev(w));
                bufs.push(dev(s));
                (bufs[bufs.len() - 2].ptr(), bufs[bufs.len() - 1].ptr())
            })
            .collect();
        descs.push(ExpertDescF4 {
            gate_packed: p[0].0,
            gate_scale: p[0].1,
            up_packed: p[1].0,
            up_scale: p[1].1,
            down_packed: p[2].0,
            down_scale: p[2].1,
        });
        host.push(HostExpert(mats));
    }
    Pool {
        host,
        descs,
        _bufs: bufs,
    }
}

/// An fp4 matrix `[n, k]` dequantized (exactly, in f32).
fn dequant([w, s]: &[Vec<u8>; 2], k: usize) -> Vec<f32> {
    (0..w.len() * 2)
        .map(|i| {
            let nib = (w[i / 2] >> (4 * (i % 2))) & 15;
            let (row, col) = (i / k, i % k);
            e2m1_decode(nib) * e8m0_decode(s[row * k / 32 + col / 32])
        })
        .collect()
}

fn rbf16(x: f32) -> f32 {
    bf16_decode(bf16_encode(x))
}

/// The bound on one kernel dot of pass 1 (over `HIDDEN`) and pass 2 (over `INTER`), per unit
/// of its `Σ|terms|`: two WMMAs and one f32 fold per 32-group (module header).
const P1_BOUND: f64 = 2.0 * WMMA_EPS + (HIDDEN / 32) as f64 * F32_EPS;
const P2_BOUND: f64 = 2.0 * WMMA_EPS + (INTER / 32) as f64 * F32_EPS;

/// The four corners a gate/up pair moves to under the bound.
const CORNERS: [(f64, f64); 4] = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)];

/// `a · b` exactly (f64), and the sum of the terms' magnitudes.
fn dot_mag(a: &[f32], b: &[f32]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0, 0.0), |(s, m), (&x, &y)| {
        let p = f64::from(x) * f64::from(y);
        (s + p, m + p.abs())
    })
}

/// One routed `(row, expert)`'s pass 1: the quantized `h` row, and which of its elements a
/// rounding flip inside the bound could change.
struct HRow {
    h: Vec<f32>,
    flippable: Vec<bool>,
}

/// [`HRow`] for activation row `xr`, gate/up `g`/`u` (dequantized) and routing weight `w`. An
/// element is flippable when moving its gate or up dot by the bound (any of the four corners)
/// changes `bf16(swiglu · w)`, and the block re-quantized with that value differs there — or
/// anywhere else in the block, when the flip moved the block's amax.
fn pass1(xr: &[f32], (g, u): (&[f32], &[f32]), w: f32) -> HRow {
    let b = P1_BOUND;
    // `bf16(prelude::swiglu_clamped(g, u) · w)` on the host: bf16 before the asymmetric clamp,
    // `x·sigmoid(x)`.
    let act = |gv: f64, uv: f64| {
        let ut = rbf16(uv as f32).clamp(-LIMIT, LIMIT);
        let gt = rbf16(gv as f32).min(LIMIT);
        rbf16(gt * (1.0 / (1.0 + (-gt).exp())) * ut * w)
    };
    let (mut v, mut alt) = (Vec::with_capacity(INTER), vec![]);
    for j in 0..INTER {
        let (gv, gm) = dot_mag(xr, &g[j * HIDDEN..][..HIDDEN]);
        let (uv, um) = dot_mag(xr, &u[j * HIDDEN..][..HIDDEN]);
        let c = act(gv, uv);
        alt.extend(
            CORNERS
                .iter()
                .map(|(sg, su)| act(gv + sg * b * gm, uv + su * b * um))
                .filter(|a| a.to_bits() != c.to_bits())
                .map(|a| (j, a)),
        );
        v.push(c);
    }
    let mut h = v.clone();
    act_quant_inplace(&mut h, 128, true);
    let mut flippable = vec![false; INTER];
    for (j, a) in alt {
        let blk = j / 128 * 128;
        let mut c = v[blk..blk + 128].to_vec();
        c[j - blk] = a;
        act_quant_inplace(&mut c, 128, true);
        let moved = c
            .iter()
            .zip(&h[blk..blk + 128])
            .map(|(x, y)| x.to_bits() != y.to_bits());
        flippable[blk..blk + 128]
            .iter_mut()
            .zip(moved)
            .for_each(|(f, m)| *f |= m);
    }
    HRow { h, flippable }
}

/// Pass 2 over a quantized `h` row and a dequantized down matrix: per output, the fixed-point
/// word `bf16(dv)` adds, and the most a rounding flip inside the bound could move it.
fn pass2(h: &[f32], d: &[f32]) -> Vec<(i64, i64)> {
    // `prelude::moe_fixed` of `bf16(v)`, on the host.
    let max = (1u64 << 14) as f32;
    let at = |v: f64| {
        let v = rbf16(v as f32).clamp(-max, max);
        (f64::from(v) * ACC_SCALE).round_ties_even() as i64
    };
    (0..HIDDEN)
        .map(|o| {
            let (dv, m) = dot_mag(h, &d[o * INTER..][..INTER]);
            let b = P2_BOUND * m;
            let mid = at(dv);
            (mid, (at(dv - b) - mid).abs().max((at(dv + b) - mid).abs()))
        })
        .collect()
}

/// The exact pipeline over a draw.
struct Exact {
    /// Per prompt row, the fixed-point sum over its routes.
    want: Vec<i64>,
    /// Per output, the summed flips the bound allows ([`pass2`]).
    slack: Vec<i64>,
    /// Each routed `(row, expert)`'s pass 1.
    h: HMap,
    /// Each expert's down matrix, dequantized, for re-scoring pass 2 over a device `h`.
    down: Vec<Vec<f32>>,
}

fn oracle(p: &Pool, x: &[f32], routes: &[Vec<(usize, f32)>]) -> Exact {
    let mut want = vec![0i64; ROWS * HIDDEN];
    let mut slack = vec![0i64; ROWS * HIDDEN];
    let (mut hs, mut down) = (HMap::new(), vec![]);
    for (e, HostExpert([g, u, d])) in p.host.iter().enumerate() {
        let (g, u, d) = (dequant(g, HIDDEN), dequant(u, HIDDEN), dequant(d, INTER));
        for (t, r) in routes.iter().enumerate() {
            let Some(&(_, w)) = r.iter().find(|q| q.0 == e) else {
                continue;
            };
            let hr = pass1(&x[t * HIDDEN..][..HIDDEN], (&g, &u), w);
            for (o, (w, s)) in pass2(&hr.h, &d).into_iter().enumerate() {
                want[t * HIDDEN + o] += w;
                slack[t * HIDDEN + o] += s;
            }
            hs.insert((t, e), hr);
        }
        down.push(d);
    }
    Exact {
        want,
        slack,
        h: hs,
        down,
    }
}

/// Pass 1 of every routed `(prompt row, expert)`.
type HMap = std::collections::HashMap<(usize, usize), HRow>;

/// One draw's inputs: act-quantized rows, routes, and the oracle's answer.
struct Draw {
    pool: Pool,
    x: Vec<f32>,
    routes: Vec<Vec<(usize, f32)>>,
    exact: Exact,
}

fn draw(seed: u64) -> Draw {
    let pool = pool(&mut Mix(seed ^ 0xf416));
    let mut x = token_rows(ROWS, HIDDEN, seed);
    x.chunks_mut(HIDDEN)
        .for_each(|r| act_quant_inplace(r, 128, true));
    let mut m = Mix(seed ^ 0x2007);
    let routes: Vec<_> = (0..ROWS).map(|_| routes(&mut m, POOL, TOP_K)).collect();
    let exact = oracle(&pool, &x, &routes);
    assert!(
        exact.want.iter().any(|&v| v != 0),
        "seed {seed:#x}: oracle not finite"
    );
    Draw {
        pool,
        x,
        routes,
        exact,
    }
}

/// The gathered launcher at tile height `g` over the draw: the accumulator words, the quantized
/// `h` rows, and which `(prompt row, expert)` each `h` row is (`None` for a pad).
fn run(d: &Draw, g: usize) -> (Vec<i64>, Vec<f32>, Vec<TileRow>) {
    let (descs, w, rows, who) = tiles(&d.pool.descs, &d.routes, g);
    let pads = who.iter().filter(|t| t.is_none()).count();
    let full = who
        .chunks(g)
        .filter(|t| t.iter().all(Option::is_some))
        .count();
    assert!(
        pads > 0 && full > 0,
        "g={g}: draw needs short AND full tiles ({pads} pad rows, {full} full)"
    );
    let n = descs.len();
    let (xd, dd, wd) = (dev(&f32b(&d.x)), desc_buf(&descs), dev(&f32b(&w)));
    let rd = dev(&rows
        .iter()
        .flat_map(|r| r.to_le_bytes())
        .collect::<Vec<u8>>());
    let (mut h, mut acc) = (zeros(n * g * INTER * 4), zeros(ROWS * HIDDEN * 8));
    let st = stream();
    // SAFETY: `x` holds `ROWS` rows (every row index is < ROWS), `w`/`rows` `n·g`, `h`
    // `n·g·INTER` f32, `acc` `ROWS·HIDDEN` u64; all outlive `device_sync`.
    let rc = unsafe {
        launch_moe_expert_range_f4_gather(
            xd.ptr() as *const f32,
            HIDDEN,
            INTER,
            0,
            n,
            n,
            dd.ptr() as *const ExpertDescF4,
            wd.ptr() as *const f32,
            LIMIT,
            h.ptr_mut() as *mut f32,
            acc.ptr_mut() as *mut u64,
            rd.ptr() as *const u32,
            g,
            st.raw(),
        )
    };
    common::ok(rc, "gathered range");
    common::ok(device_sync(), "sync");
    let words = |b: Vec<u8>, n: usize| -> Vec<[u8; 8]> {
        b.chunks_exact(n)
            .map(|c| core::array::from_fn(|i| c.get(i).copied().unwrap_or(0)))
            .collect()
    };
    let got = words(back(&acc), 8)
        .into_iter()
        .map(i64::from_le_bytes)
        .collect();
    let hq: Vec<f32> = words(back(&h), 4)
        .into_iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (got, hq, who)
}

/// One kernel's distance from the oracle on one draw.
#[derive(Clone, Copy, Debug)]
struct Score {
    /// Largest `|err|` over the prompt, each over its row's RMS.
    worst: f64,
    /// RMS error over RMS output.
    rms: f64,
    /// Quantized `h` elements that differ from the oracle's.
    flips: usize,
    /// Of those, the ones no flip inside the bound explains ([`HRow::flippable`]).
    unexplained_h: usize,
    /// Outputs that differ from the oracle by more than the bound allows ([`Exact::slack`]).
    unexplained: usize,
}

/// The oracle's words and slack re-scored over the kernel's own `h` (a pass-1 flip is not a
/// pass-2 error), and the `h` flips: all of them, and those no flip inside the bound explains
/// ([`HRow::flippable`]).
fn rescore(d: &Draw, hq: &[f32], who: &[TileRow]) -> (Vec<i64>, Vec<i64>, usize, usize) {
    let (mut want, mut slack) = (d.exact.want.clone(), d.exact.slack.clone());
    let (mut flips, mut unexplained_h) = (0, 0);
    let routed = who
        .iter()
        .enumerate()
        .filter_map(|(i, w)| Some((i, w.as_ref()?)));
    for (i, &(t, e)) in routed {
        let (row, o) = (&hq[i * INTER..][..INTER], &d.exact.h[&(t, e)]);
        let diff: Vec<usize> = (0..INTER)
            .filter(|&j| row[j].to_bits() != o.h[j].to_bits())
            .collect();
        flips += diff.len();
        unexplained_h += diff.iter().filter(|&&j| !o.flippable[j]).count();
        if diff.is_empty() {
            continue;
        }
        let dn = &d.exact.down[e];
        let moved = pass2(&o.h, dn).into_iter().zip(pass2(row, dn));
        for (k, ((w0, s0), (w1, s1))) in moved.enumerate() {
            want[t * HIDDEN + k] += w1 - w0;
            slack[t * HIDDEN + k] += s1 - s0;
        }
    }
    (want, slack, flips, unexplained_h)
}

/// `run` at tile height `g`, scored; also returns the count of values compared.
fn score(d: &Draw, g: usize) -> (Score, usize) {
    let (got, hq, who) = run(d, g);
    let (want, slack, flips, unexplained_h) = rescore(d, &hq, &who);
    // The worst `|err|` over its row's RMS, and the RMS error over the RMS output.
    let f = |v: i64| v as f64 / ACC_SCALE;
    let (mut worst, mut se, mut so) = (0.0f64, 0.0, 0.0);
    for (gr, w) in got.chunks(HIDDEN).zip(want.chunks(HIDDEN)) {
        let rms = (w.iter().map(|&v| f(v) * f(v)).sum::<f64>() / HIDDEN as f64).sqrt();
        assert!(rms > 0.0, "a reference row is all zero");
        for (&a, &b) in gr.iter().zip(w) {
            let e = f(a) - f(b);
            worst = worst.max(e.abs() / rms);
            se += e * e;
            so += f(b) * f(b);
        }
    }
    let unexplained = got
        .iter()
        .zip(&want)
        .zip(&slack)
        .filter(|((a, b), s)| (*a - *b).abs() > **s)
        .count();
    let s = Score {
        worst,
        rms: (se / so).sqrt(),
        flips,
        unexplained_h,
        unexplained,
    };
    assert!(s.worst.is_finite() && s.rms.is_finite(), "g={g}: {s:?}");
    (s, got.len())
}

/// The gate: every `h` and output difference of the w16 pair is a rounding flip the bound
/// explains. The g8 pair is scored and printed beside it, not gated: its sums are IEEE fp32
/// chains, which the matrix core's bound does not describe.
#[test]
fn w16_differs_from_the_oracle_only_by_bounded_rounding_flips() {
    let mut examined = 0;
    for seed in GATE_SEEDS {
        let d = draw(seed);
        let (g8, _) = score(&d, 8);
        let (w16, n) = score(&d, 16);
        println!(
            "seed {seed:#x}: w16 {w16:?} ({} h flips) | g8 {g8:?} ({} h flips)",
            w16.flips, g8.flips
        );
        assert!(
            w16.unexplained_h == 0 && w16.unexplained == 0,
            "seed {seed:#x}: w16 {w16:?} — a difference the bound does not explain"
        );
        examined += n;
    }
    assert!(examined > 0, "nothing compared");
    println!("w16: {examined} values examined in all");
}
