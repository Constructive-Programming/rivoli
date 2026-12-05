//! **Inkling's fp32-latent MXFP4 expert range at `k` token rows against `k` single-token
//! launches, BIT-FOR-BIT** — `launch_moe_expert_range_f4_situ_f32` at `nrow` 2..=4.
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
//! `moe_mxfp8.rs::down_f4_f32`: per-row dots in `R = 1`'s order, and an integer add.
//!
//! **Vacuity refusals:** every single-token drained value finite, at least one non-zero per
//! token, and the tokens' drained outputs pairwise different (a row leak cannot hide behind
//! equal rows). Each case counts the values it actually compared and fails at zero.
//!
//! **Shapes are Mini's:** `hidden` 2304, `inter` 1152, 8 experts per token, from a pool of 12
//! so the tokens' sets overlap and the union is 9..=12 wide. Token rows are `common::rows`'
//! adversarial kinds.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
// A test: a malformed readback or a routed expert missing from its own union is a fixture bug,
// and panicking on it loudly is the report.
#![allow(clippy::expect_used)]

use rivoli_backend::hip::{
    ExpertDescF4, device_sync, launch_moe_acc_drain_to, launch_moe_expert_range_f4_situ_f32,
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

/// One range launch: `io`, into `h` and the accumulator lane at `acc`, over `span` =
/// `[e_start, e_count, n_desc, nrow]`.
fn launch(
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
fn single(p: &Pool, x: &[f32], route: &[(usize, f32)], st: *mut std::ffi::c_void) -> Out {
    let descs: Vec<ExpertDescF4> = route.iter().map(|&(e, _)| p.descs[e]).collect();
    let w: Vec<f32> = route.iter().map(|&(_, w)| w).collect();
    let io = Inputs::new(x, &descs, &w);
    let (mut h, mut acc) = (zeros(TOP_K * INTER * 4), zeros(HIDDEN * 8));
    let accp = acc.ptr_mut() as *mut u64;
    common::ok(
        launch(&io, (&mut h, accp), [0, TOP_K, TOP_K, 1], st),
        "single-token range",
    );
    finish(&mut acc, &h, (HIDDEN, 1), st)
}

/// All `k` tokens in one range over the union, split into two accumulator lanes (`[0, u/2)`
/// and `[u/2, u)`), each lane `k·HIDDEN` words. Returns the run and the union's expert order.
fn batched(
    p: &Pool,
    x: &[f32],
    routes: &[Vec<(usize, f32)>],
    st: *mut std::ffi::c_void,
) -> (Out, Vec<usize>) {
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
    let descs: Vec<ExpertDescF4> = union.iter().map(|&e| p.descs[e]).collect();
    let io = Inputs::new(x, &descs, &w);
    let (mut h, mut acc) = (zeros(u * k * INTER * 4), zeros(2 * k * HIDDEN * 8));
    let base = acc.ptr_mut() as *mut u64;
    for (lane, (e_start, e_count)) in [(0, u / 2), (u / 2, u - u / 2)].into_iter().enumerate() {
        // SAFETY: lane 1 starts `k·HIDDEN` words in, inside the two-lane buffer.
        let lane_acc = unsafe { base.add(lane * k * HIDDEN) };
        let rc = launch(&io, (&mut h, lane_acc), [e_start, e_count, u, k], st);
        common::ok(rc, "k-token range");
    }
    (finish(&mut acc, &h, (k * HIDDEN, 2), st), union)
}

/// One case: `k` tokens, one weight draw. Returns the elements compared.
fn case(p: &Pool, k: usize, seed: u64) -> usize {
    let st = stream();
    let mut m = Mix(seed);
    let routes: Vec<Vec<(usize, f32)>> = (0..k).map(|_| routes(&mut m)).collect();
    let x = token_rows(k, HIDDEN, seed);
    let (got, union) = batched(p, &x, &routes, st.raw());
    let singles: Vec<Out> = (0..k)
        .map(|t| single(p, &x[t * HIDDEN..(t + 1) * HIDDEN], &routes[t], st.raw()))
        .collect();
    let label = format!("k={k} seed={seed:#x}");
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
    println!("moe_f4_situ_f32 {label}: union {u} experts, {examined} values, bit-identical");
    examined
}

#[test]
fn moe_f4_situ_f32_k_tokens_are_bit_identical_to_single_tokens() {
    let mut examined = 0;
    for seed in [0x4d01u64, 0x4d02] {
        let p = pool(seed);
        for k in NROWS {
            examined += case(&p, k, seed + k as u64);
        }
    }
    println!("moe_f4_situ_f32: {examined} values examined in all");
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
        let rc = launch(&io, (&mut h, accp), [0, 1, 1, nrow], st.raw());
        assert_guard(rc, want, &format!("f4_situ_f32 nrow {nrow}"));
    }
    common::ok(device_sync(), "sync");
}
