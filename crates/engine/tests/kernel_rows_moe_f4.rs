//! **The fp4 routed-expert ranges at `k` token rows against `k` single-token launches,
//! BIT-FOR-BIT** — `launch_moe_expert_range_f4_situ_f32` (Inkling's fp32-latent SiTU pair) and
//! `launch_moe_expert_range_f4_batch` (DeepSeek-V4's clamped-SwiGLU pair) at `nrow` 2..=4,
//! each against its own `nrow = 1` launch.
//!
//! The two differ only in the activation and in where the routing weight lands — V4 folds it
//! into pass 1 and fp8-quantizes `h` between the passes, Inkling keeps `h` f32 and weights pass
//! 2 — and both keep the row contract below, which is what lets one case body score both.
//!
//! The speculative verify runs the UNION of the `k` tokens' routed experts as one range, each
//! token's routing weight `0` on the experts it did not pick. Serial decode runs each token
//! over ITS OWN eight experts, in its own descriptor table. The claim held here is that token
//! `t`'s result is the same bits either way — and the single-token reference below is built the
//! serial way (its own eight descriptors, in a shuffled order, `nrow = 1`), not as the union
//! with one row zeroed, so the union, the zero-weight skip and the arrival order are all inside
//! what is compared.
//!
//! **Three comparisons per token, each exact.** The fixed-point accumulator words (the integer
//! the atomics produce — summed over lanes, wrapping, as the drain sums them); the drained f32
//! (through `launch_moe_acc_drain_to` with the documented `k`-token form, `n = k·hidden`,
//! `rows = lanes`, the union split across TWO lanes so the lane stride `k·hidden` is exercised);
//! and the f32 `h` latent of every routed expert. Why exactness holds is at
//! `moe_mxfp8.rs::down_f4_f32` and at `moe_f4.rs`'s V4 pair: per-row dots in `R = 1`'s order,
//! and an integer add.
//!
//! **Vacuity refusals:** every single-token drained value finite, at least one non-zero per
//! token, and the tokens' drained outputs pairwise different (a row leak cannot hide behind
//! equal rows). Each case counts the values it actually compared and fails at zero.
//!
//! **Shapes are Mini's:** `hidden` 2304, `inter` 1152, 8 experts per token, from a pool of 12
//! so the tokens' sets overlap and the union is 9..=12 wide — V4's launcher is scored at them
//! too, since the row contract is shape-independent and both widths are whole `ACT_QUANT_BLOCK`
//! multiples (18 and 9). Token rows are `common::rows`' adversarial kinds.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
// A test: a malformed readback or a routed expert missing from its own union is a fixture bug,
// and panicking on it loudly is the report.
#![allow(clippy::expect_used)]

use rivoli_backend::hip::{
    ExpertDescF4, device_sync, launch_moe_acc_drain_to, launch_moe_expert_range_f4,
    launch_moe_expert_range_f4_batch, launch_moe_expert_range_f4_gather,
    launch_moe_expert_range_f4_situ_f32,
};

mod common;
use common::{
    DeviceBuf, Mix, NROWS, assert_bits, assert_bitwise, assert_guard,
    assert_rows_pairwise_distinct, back, dev, f32b, f32v, moe::desc_buf, stream, token_rows, zeros,
};

const HIDDEN: usize = 2304;
const INTER: usize = 1152;
const POOL: usize = 12;
const TOP_K: usize = 8;
/// Inkling's SiTU-GLU softcaps (`mlp_gate_softcap`, `mlp_up_softcap` in Mini's config).
const BETAS: (f32, f32) = (4.0, 25.0);
/// V4's `swiglu_limit` from the config.
const LIMIT: f32 = 10.0;
/// The gathered launcher's fixed tile height (`MOE_GATHER_ROWS`).
const G: usize = 8;

/// One fp4 matrix, `rows × cols`: packed nibbles (every byte value is a valid pair) and one
/// e8m0 scale per 32 columns over `2^-15..2^-5`.
fn f4_matrix(m: &mut Mix, rows: usize, cols: usize) -> [Vec<u8>; 2] {
    let packed = (0..rows * cols / 2).map(|_| m.next() as u8).collect();
    let scales = (0..rows * cols / 32)
        .map(|_| 0x70 + (m.next() % 11) as u8)
        .collect();
    [packed, scales]
}

/// The pool's weights on the device: gate, up (`[INTER, HIDDEN]`) and down (`[HIDDEN, INTER]`)
/// per expert, and one descriptor per expert into them.
struct Pool {
    _bufs: Vec<DeviceBuf>,
    descs: Vec<ExpertDescF4>,
}

fn pool(seed: u64) -> Pool {
    let mut m = Mix(seed ^ 0xf4);
    let mut bufs = Vec::new();
    let descs = (0..POOL)
        .map(|_| {
            let mut ptr = |rows, cols| {
                let [p, s] = f4_matrix(&mut m, rows, cols);
                bufs.push(dev(&p));
                bufs.push(dev(&s));
                (bufs[bufs.len() - 2].ptr(), bufs[bufs.len() - 1].ptr())
            };
            let (gate_packed, gate_scale) = ptr(INTER, HIDDEN);
            let (up_packed, up_scale) = ptr(INTER, HIDDEN);
            let (down_packed, down_scale) = ptr(HIDDEN, INTER);
            ExpertDescF4 {
                gate_packed,
                gate_scale,
                up_packed,
                up_scale,
                down_packed,
                down_scale,
            }
        })
        .collect();
    Pool { _bufs: bufs, descs }
}

/// Token `t`'s routing: `TOP_K` distinct pool experts in a shuffled order, each with a
/// positive weight.
fn routes(m: &mut Mix) -> Vec<(usize, f32)> {
    let mut ids: Vec<usize> = (0..POOL).collect();
    for i in (1..POOL).rev() {
        ids.swap(i, (m.next() % (i as u64 + 1)) as usize);
    }
    ids.truncate(TOP_K);
    ids.into_iter()
        .map(|e| (e, 0.05 + m.unit().abs()))
        .collect()
}

/// The two fp4 ranges this file scores. Their argument lists differ in exactly one place —
/// SiTU-GLU's two betas against V4's SwiGLU clamp — and the row contract is otherwise the same
/// (`launch_moe_expert_range_f4_situ_f32`'s and `launch_moe_expert_range_f4`'s docs).
#[derive(Clone, Copy)]
enum Range {
    /// Inkling-2's fp32-latent pair: `bf16(situ_glu(g, u))`, no routing weight in pass 1, `h`
    /// f32 between the passes.
    SituF32,
    /// DeepSeek-V4's pair: `bf16(swiglu_clamped(g, u) · w)`, the weight folded into pass 1, `h`
    /// fp8-quantized between the passes.
    V4 { limit: f32 },
}

impl Range {
    /// The name a case prints, so a failure says which range's rows disagreed.
    fn name(self) -> &'static str {
        match self {
            Self::SituF32 => "moe_f4_situ_f32",
            Self::V4 { .. } => "moe_f4_v4",
        }
    }
}

/// One case's fixed device state: the weight pool, the stream the launches run on, and the
/// range under test. `nrow = 1` goes through each range's C-twin/`R = 1` launcher; `nrow >= 2`
/// through the row-generic one.
struct Case<'a> {
    pool: &'a Pool,
    st: *mut std::ffi::c_void,
    range: Range,
}

/// A range's read-only inputs on the device: the token rows, the descriptor table and the
/// routing weights.
struct Inputs {
    x: DeviceBuf,
    descs: DeviceBuf,
    w: DeviceBuf,
}

impl Inputs {
    fn new(x: &[f32], descs: &[ExpertDescF4], w: &[f32]) -> Self {
        Self {
            x: dev(&f32b(x)),
            descs: desc_buf(descs),
            w: dev(&f32b(w)),
        }
    }
}

/// One SiTU range launch: `io`, into `h` and the accumulator lane at `acc`, over `span` =
/// `[e_start, e_count, n_desc, nrow]`. The fp32-latent pair is row-generic, so `nrow` goes
/// straight through — one launcher covers both the reference and the `k`-row run.
fn launch_situ(
    io: &Inputs,
    (h, acc): (&mut DeviceBuf, *mut u64),
    span: [usize; 4],
    st: *mut std::ffi::c_void,
) -> anyhow::Result<()> {
    let [e_start, e_count, n_desc, nrow] = span;
    // SAFETY: the caller sizes `x` (`nrow·HIDDEN`), `w` (`n_desc·nrow`), `h`
    // (`n_desc·nrow·INTER`) and the `acc` lane (`nrow·HIDDEN` u64); all outlive `device_sync`.
    unsafe {
        launch_moe_expert_range_f4_situ_f32(
            io.x.ptr() as *const f32,
            HIDDEN,
            INTER,
            e_start,
            e_count,
            n_desc,
            io.descs.ptr() as *const ExpertDescF4,
            io.w.ptr() as *const f32,
            BETAS.0,
            BETAS.1,
            h.ptr_mut() as *mut f32,
            acc,
            nrow,
            st,
        )
    }
}

/// What a run leaves to compare: the lane-summed accumulator words (token-major), the drained
/// f32, and `h`.
struct Out {
    acc: Vec<i64>,
    drained: Vec<f32>,
    h: Vec<f32>,
}

/// Read `lanes` accumulator lanes of `n` words, sum them per word (wrapping, as the drain
/// does), then drain them through `launch_moe_acc_drain_to(n, rows = lanes)`.
fn finish(
    acc: &mut DeviceBuf,
    h: &DeviceBuf,
    (n, lanes): (usize, usize),
    st: *mut std::ffi::c_void,
) -> Out {
    common::ok(device_sync(), "sync");
    let words: Vec<i64> = back(acc)
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect();
    let summed = (0..n)
        .map(|o| (0..lanes).fold(0i64, |s, l| s.wrapping_add(words[l * n + o])))
        .collect();
    let mut out = zeros(n * 4);
    // SAFETY: `out` is `n` f32 and `acc` `lanes·n` u64, both live past the sync below.
    let rc = unsafe {
        launch_moe_acc_drain_to(
            out.ptr_mut() as *mut f32,
            acc.ptr_mut() as *mut u64,
            n,
            lanes,
            st,
        )
    };
    common::ok(rc, "moe_acc_drain_to");
    common::ok(device_sync(), "sync");
    Out {
        acc: summed,
        drained: f32v(&back(&out)),
        h: f32v(&back(h)),
    }
}

/// Token `t` alone, the serial way: its own `TOP_K` descriptors in its routing order, `nrow = 1`.
fn single(c: &Case<'_>, x: &[f32], route: &[(usize, f32)]) -> Out {
    let descs: Vec<ExpertDescF4> = route.iter().map(|&(e, _)| c.pool.descs[e]).collect();
    let w: Vec<f32> = route.iter().map(|&(_, w)| w).collect();
    let io = Inputs::new(x, &descs, &w);
    let (mut h, mut acc) = (zeros(TOP_K * INTER * 4), zeros(HIDDEN * 8));
    let accp = acc.ptr_mut() as *mut u64;
    // `nrow = 1` over the token's own `TOP_K` descriptors, in its routing order: the V4 twin's
    // only accepted row count (1003 above it), and the row the batch must reproduce.
    let rc = match c.range {
        Range::SituF32 => launch_situ(&io, (&mut h, accp), [0, TOP_K, TOP_K, 1], c.st),
        // SAFETY: as in `launch_situ` — the buffers are sized above and outlive `finish`'s sync.
        Range::V4 { limit } => unsafe {
            launch_moe_expert_range_f4(
                io.x.ptr() as *const f32,
                HIDDEN,
                INTER,
                0,
                TOP_K,
                TOP_K,
                io.descs.ptr() as *const ExpertDescF4,
                io.w.ptr() as *const f32,
                limit,
                h.ptr_mut() as *mut f32,
                accp,
                1,
                c.st,
            )
        },
    };
    common::ok(rc, "single-token range");
    finish(&mut acc, &h, (HIDDEN, 1), c.st)
}

/// All `k` tokens in one range over the union, split into two accumulator lanes (`[0, u/2)`
/// and `[u/2, u)`), each lane `k·HIDDEN` words. Returns the run and the union's expert order.
fn batched(c: &Case<'_>, x: &[f32], routes: &[Vec<(usize, f32)>]) -> (Out, Vec<usize>) {
    let k = routes.len();
    let mut union: Vec<usize> = routes.iter().flatten().map(|&(e, _)| e).collect();
    union.sort_unstable();
    union.dedup();
    let u = union.len();
    // `wexpert[e·k + t]`: expert-major, token-minor, exactly 0 where token `t` did not route.
    let w: Vec<f32> = union
        .iter()
        .flat_map(|e| {
            routes
                .iter()
                .map(move |r| r.iter().find(|(x, _)| x == e).map_or(0.0, |&(_, w)| w))
        })
        .collect();
    let descs: Vec<ExpertDescF4> = union.iter().map(|&e| c.pool.descs[e]).collect();
    let io = Inputs::new(x, &descs, &w);
    let (mut h, mut acc) = (zeros(u * k * INTER * 4), zeros(2 * k * HIDDEN * 8));
    let base = acc.ptr_mut() as *mut u64;
    // The launcher is the case's, not the lane's: one pick, two lane splits.
    let pass = |(h, acc): (&mut DeviceBuf, *mut u64), (start, count): (usize, usize)| match c.range
    {
        Range::SituF32 => launch_situ(&io, (h, acc), [start, count, u, k], c.st),
        // SAFETY: `x` is `k·HIDDEN`, `w` `u·k`, `h` `u·k·INTER` and the lane `k·HIDDEN` u64 —
        // all sized above, all outliving the sync in `finish`.
        Range::V4 { limit } => {
            let (x_ptr, d_ptr, w_ptr, h_ptr) = (
                io.x.ptr() as *const f32,
                io.descs.ptr() as *const ExpertDescF4,
                io.w.ptr() as *const f32,
                h.ptr_mut() as *mut f32,
            );
            unsafe {
                launch_moe_expert_range_f4_batch(
                    x_ptr, HIDDEN, INTER, start, count, u, d_ptr, w_ptr, limit, h_ptr, acc, k, c.st,
                )
            }
        }
    };
    for (lane, split) in [(0, u / 2), (u / 2, u - u / 2)].into_iter().enumerate() {
        // SAFETY: lane 1 starts `k·HIDDEN` words in, inside the two-lane buffer.
        let lane_acc = unsafe { base.add(lane * k * HIDDEN) };
        common::ok(pass((&mut h, lane_acc), split), "k-token range");
    }
    (finish(&mut acc, &h, (k * HIDDEN, 2), c.st), union)
}

/// One case: `k` tokens, one weight draw. Returns the elements compared.
fn case(c: &Case<'_>, k: usize, seed: u64) -> usize {
    let mut m = Mix(seed);
    let routes: Vec<Vec<(usize, f32)>> = (0..k).map(|_| routes(&mut m)).collect();
    let x = token_rows(k, HIDDEN, seed);
    let (got, union) = batched(c, &x, &routes);
    let singles: Vec<Out> = (0..k)
        .map(|t| single(c, &x[t * HIDDEN..(t + 1) * HIDDEN], &routes[t]))
        .collect();
    let label = format!("{} k={k} seed={seed:#x}", c.range.name());
    let drained: Vec<f32> = singles.iter().flat_map(|o| o.drained.clone()).collect();
    assert!(
        drained.iter().all(|v| v.is_finite()),
        "{label}: non-finite reference"
    );
    assert_rows_pairwise_distinct(&drained, HIDDEN, &label);
    let mut examined = 0;
    for (t, want) in singles.iter().enumerate() {
        let tag = format!("{label} token {t}");
        assert!(
            want.drained.iter().any(|&v| v != 0.0),
            "{tag}: all-zero reference"
        );
        let span = t * HIDDEN..(t + 1) * HIDDEN;
        assert_bitwise(
            &want.acc,
            &got.acc[span.clone()],
            &format!("{tag}: accumulator words"),
        );
        assert_bits(
            &want.drained,
            &got.drained[span.clone()],
            &format!("{tag}: drained f32"),
        );
        examined += 2 * span.len();
        for (pos, &(e, _)) in routes[t].iter().enumerate() {
            let ui = union
                .iter()
                .position(|&x| x == e)
                .expect("routed expert in union");
            let h = &got.h[(ui * k + t) * INTER..][..INTER];
            let want_h = &want.h[pos * INTER..][..INTER];
            assert_bits(want_h, h, &format!("{tag}: h of expert {e}"));
            examined += h.len();
        }
    }
    assert!(examined > 0, "{label}: examined nothing");
    let u = union.len();
    println!("{label}: union {u} experts, {examined} values, bit-identical");
    examined
}

/// Row counts past `common::NROWS` that only V4's pair instantiates: `R = 5`, the DSpark draft
/// block in one dispatch. `kernel_coverage`'s census reads this literal for the `_r5` rows.
const NROWS_WIDE: [usize; 1] = [5];

/// Every seed's weight draw on a fresh stream, `per_case(case, seed)` summing the values it
/// examined; prints the total under `label`.
fn over_seeds(
    label: &str,
    seeds: [u64; 2],
    range: Range,
    per_case: impl Fn(&Case<'_>, u64) -> usize,
) {
    let mut examined = 0;
    for seed in seeds {
        let p = pool(seed);
        let st = stream();
        let c = Case {
            pool: &p,
            st: st.raw(),
            range,
        };
        examined += per_case(&c, seed);
    }
    println!("{label}: {examined} values examined in all");
}

fn run_range_suite(label: &str, seeds: [u64; 2], range: Range, wide: bool) {
    over_seeds(label, seeds, range, |c, seed| {
        let mut examined = 0;
        for nrow in NROWS {
            examined += case(c, nrow, seed + nrow as u64);
        }
        if wide {
            for nrow in NROWS_WIDE {
                examined += case(c, nrow, seed + nrow as u64);
            }
        }
        examined
    });
}

#[test]
fn moe_f4_situ_f32_k_tokens_are_bit_identical_to_single_tokens() {
    run_range_suite("moe_f4_situ_f32", [0x4d01, 0x4d02], Range::SituF32, false);
}

#[test]
fn moe_f4_v4_k_tokens_are_bit_identical_to_single_tokens() {
    run_range_suite(
        "moe_f4_v4",
        [0x4e01, 0x4e02],
        Range::V4 { limit: LIMIT },
        true,
    );
}

/// One tile row: the `(prompt row, expert)` it computes, or `None` for a pad.
type TileRow = Option<(usize, usize)>;

/// Prompt rows grouped by expert, the prefill's way: one descriptor per tile of up to `G` rows
/// that routed to the same expert, a short tile padded with weight 0 at its first row. Returns
/// the descriptors, `wexpert`, the row table, and per tile row its `(row, expert)` or `None`.
fn tiles(
    pool: &Pool,
    routes: &[Vec<(usize, f32)>],
) -> (Vec<ExpertDescF4>, Vec<f32>, Vec<u32>, Vec<TileRow>) {
    let (mut descs, mut w, mut rows, mut who) = (vec![], vec![], vec![], vec![]);
    for e in 0..POOL {
        let picks: Vec<(usize, f32)> = routes
            .iter()
            .enumerate()
            .filter_map(|(t, r)| r.iter().find(|p| p.0 == e).map(|p| (t, p.1)))
            .collect();
        for tile in picks.chunks(G) {
            descs.push(pool.descs[e]);
            for i in 0..G {
                let (t, wt) = tile.get(i).copied().unwrap_or((tile[0].0, 0.0));
                rows.push(t as u32);
                w.push(wt);
                who.push(tile.get(i).map(|_| (t, e)));
            }
        }
    }
    (descs, w, rows, who)
}

/// Row `t` of a gathered run against its own `nrow = 1` run: accumulator words, drained f32,
/// and the `h` row of every tile row that is `t` (`who`). Returns the values compared.
fn check_row(
    got: &Out,
    want: &Out,
    (who, route, t): (&[TileRow], &[(usize, f32)], usize),
    label: &str,
) -> usize {
    let span = t * HIDDEN..(t + 1) * HIDDEN;
    let tag = format!("{label} row {t}");
    assert_bitwise(&want.acc, &got.acc[span.clone()], &format!("{tag}: words"));
    assert_bits(
        &want.drained,
        &got.drained[span.clone()],
        &format!("{tag}: f32"),
    );
    let mut examined = 2 * span.len();
    for (i, (_, e)) in who
        .iter()
        .enumerate()
        .filter_map(|(i, w)| Some((i, w.filter(|w| w.0 == t)?)))
    {
        let pos = route.iter().position(|p| p.0 == e).expect("routed");
        let h_row = &got.h[i * INTER..][..INTER];
        assert_bits(
            &want.h[pos * INTER..][..INTER],
            h_row,
            &format!("{tag}: h of {e}"),
        );
        examined += INTER;
    }
    examined
}

/// `k` prompt rows through the gathered launcher, split over two launches at `e_start` 0 and
/// `n/2` into one accumulator: every row's words, drained f32 and `h` rows must equal its
/// `nrow = 1` launch over its own routes, and every pad row's `h` must be exactly 0.
fn gathered_case(c: &Case<'_>, k: usize, seed: u64) -> usize {
    let mut m = Mix(seed);
    let routes: Vec<Vec<(usize, f32)>> = (0..k).map(|_| routes(&mut m)).collect();
    let x = token_rows(k, HIDDEN, seed);
    let (descs, w, rows, who) = tiles(c.pool, &routes);
    let n = descs.len();
    let io = Inputs::new(&x, &descs, &w);
    let table = dev(&rows
        .iter()
        .flat_map(|r| r.to_le_bytes())
        .collect::<Vec<u8>>());
    let (mut h, mut acc) = (zeros(n * G * INTER * 4), zeros(k * HIDDEN * 8));
    for (start, count) in [(0, n / 2), (n / 2, n - n / 2)] {
        // SAFETY: `x` holds all `k` rows the table names, `w`/`rows` `n·G`, `h` `n·G·INTER`
        // and `acc` `k·HIDDEN` u64 — all outliving the sync in `finish`.
        let rc = unsafe {
            launch_moe_expert_range_f4_gather(
                io.x.ptr() as *const f32,
                HIDDEN,
                INTER,
                start,
                count,
                n,
                io.descs.ptr() as *const ExpertDescF4,
                io.w.ptr() as *const f32,
                LIMIT,
                h.ptr_mut() as *mut f32,
                acc.ptr_mut() as *mut u64,
                table.ptr() as *const u32,
                c.st,
            )
        };
        common::ok(rc, "gathered range");
    }
    let got = finish(&mut acc, &h, (k * HIDDEN, 1), c.st);
    let label = format!("moe_f4_gather k={k} seed={seed:#x}");
    let mut examined = 0;
    for (t, route) in routes.iter().enumerate() {
        let want = single(c, &x[t * HIDDEN..(t + 1) * HIDDEN], route);
        examined += check_row(&got, &want, (&who, route, t), &label);
    }
    let pads: Vec<usize> = (0..who.len()).filter(|&i| who[i].is_none()).collect();
    for &i in &pads {
        let h_row = &got.h[i * INTER..][..INTER];
        assert!(
            h_row.iter().all(|v| v.to_bits() == 0),
            "{label}: pad h row {i} not +0"
        );
        examined += INTER;
    }
    assert!(
        !pads.is_empty() && n > POOL,
        "{label}: no pad tile or no 2-tile expert"
    );
    println!(
        "{label}: {n} tiles, {} pads, {examined} values, bit-identical",
        pads.len()
    );
    examined
}

#[test]
fn moe_f4_gathered_tiles_are_bit_identical_to_single_rows() {
    let v4 = Range::V4 { limit: LIMIT };
    over_seeds("moe_f4_gather", [0x4f01, 0x4f02], v4, |c, seed| {
        [13, 21]
            .iter()
            .map(|&k| gathered_case(c, k, seed + k as u64))
            .sum()
    });
}

/// `nrow` 1..=4 accepted (each really runs: a one-expert range at Mini's widths, every buffer
/// sized for four rows), 0 and 5 refused with 1003.
#[test]
fn moe_f4_situ_f32_guards_nrow() {
    let p = pool(0x6a);
    let io = Inputs::new(&vec![0.5; 4 * HIDDEN], &p.descs[..1], &[1.0; 4]);
    let (mut h, mut acc) = (zeros(4 * INTER * 4), zeros(4 * HIDDEN * 8));
    let st = stream();
    let accp = acc.ptr_mut() as *mut u64;
    let rows = [
        (1, None),
        (2, None),
        (3, None),
        (4, None),
        (0, Some(1003)),
        (5, Some(1003)),
    ];
    for (nrow, want) in rows {
        let rc = launch_situ(&io, (&mut h, accp), [0, 1, 1, nrow], st.raw());
        assert_guard(rc, want, &format!("f4_situ_f32 nrow {nrow}"));
    }
    common::ok(device_sync(), "sync");
}
