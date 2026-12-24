//! **The row-wise prefill helpers, scored bitwise against the sequential operations they
//! batch.**
//!
//! Each differential arm launches the EXISTING single-row kernel once per row and compares
//! the concatenation to one row-wise launch bit for bit ([`assert_bits`]); the indexed pair
//! arms are pure data movement and compare against a host copy.
//!
//! Each family's red-proof test plants a dropped row, a wrong position/head, a wrong scale,
//! an accumulation-order reversal, or a tiebreak reversal; `census` fails an empty loop.
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom
mod common;
use common::{assert_bits, assert_bitwise, back, dev, f32b, f32v, fill, ok, zeros};
use rivoli_artifact::qwen_config::QwenConfig;
use rivoli_artifact::schema::parse_config;
use rivoli_backend::hip::{
    launch_gated_residual_collapse_f32, launch_gated_residual_collapse_rows_f32,
    launch_moe_gather_rows, launch_moe_scatter_rows, launch_rmsnorm_centered_rows_f32,
    launch_rmsnorm_centered_single, launch_rope_split_half, launch_rope_split_half_rows,
    launch_split_q_gate_rows, launch_topk_rows_i32, launch_vaxpy, launch_vaxpy_rows,
};
use rivoli_engine::qwen::qsa::QsaGeom;
/// Row counts that straddle a wave (`31/33`), a power of two (`8/16`), and the singletons
/// (`1/2/7`). The `33` is the non-power-of-two larger case the gate asks for.
const ROWS: [usize; 7] = [1, 2, 7, 8, 16, 31, 33];

/// The null stream every test launch uses; a named constant keeps the call sites short.
const NULL: *mut std::ffi::c_void = std::ptr::null_mut();
const HIDDEN: usize = 2560;
const HC: usize = 4;
const HEAD_DIM: usize = 256;
const ROTARY: usize = 64;
const THETA: f64 = 1e7;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;
const EPS: f32 = 1e-6;
/// The gather table's row count: larger than the `33`-pair ceiling, and `7` is coprime with
/// it, so every selected index names a distinct source row.
const SRC_ROWS: usize = 64;
/// A width that is not a multiple of `ELEMENTWISE_BLOCK`: the strided copy's last partial
/// round is exercised beside the real 2560.
const RAGGED: usize = 2500;
/// The parameter bundles keep the helpers' argument counts inside CodeScene's budget and give
/// each family's `usize`/`f32` tuple a name at the call site.
#[derive(Clone, Copy)]
struct NormSpec {
    rows: usize,
    n: usize,
    eps: f32,
}
#[derive(Clone, Copy)]
struct RopeSpec {
    rows: usize,
    row_len: usize,
    rotary: usize,
    pos0: usize,
}
#[derive(Clone, Copy)]
struct GatedSpec {
    rows: usize,
    n_r: usize,
    dim: usize,
}
#[derive(Clone, Copy)]
struct VaxpySpec {
    rows: usize,
    n: usize,
}
#[derive(Clone, Copy)]
struct TopkSpec {
    n: usize,
    k: usize,
    rows: usize,
}
#[derive(Clone, Copy)]
struct SplitSpec {
    rows: usize,
    n_heads: usize,
    head_dim: usize,
}
#[derive(Clone, Copy)]
struct MoeSpec {
    n: usize,
    hidden: usize,
}
#[derive(Clone, Copy)]
struct NormIo<'a> {
    w: &'a [f32],
    x: &'a [f32],
}
#[derive(Clone, Copy)]
struct GatedIo<'a> {
    rhat: &'a [f32],
    mix: &'a [f32],
    inject: &'a [f32],
}
#[derive(Clone, Copy)]
struct VaxpyIo<'a> {
    x: &'a [f32],
    y: &'a [f32],
    alpha: &'a [f32],
}

fn gated_io<'a>(rhat: &'a [f32], mix: &'a [f32], inject: &'a [f32]) -> GatedIo<'a> {
    GatedIo { rhat, mix, inject }
}

fn vaxpy_io<'a>(x: &'a [f32], y: &'a [f32], alpha: &'a [f32]) -> VaxpyIo<'a> {
    VaxpyIo { x, y, alpha }
}

fn rope_spec(rows: usize, pos0: usize) -> RopeSpec {
    RopeSpec {
        rows,
        row_len: HEAD_DIM,
        rotary: ROTARY,
        pos0,
    }
}

fn split_spec(rows: usize, n_heads: usize, head_dim: usize) -> SplitSpec {
    SplitSpec {
        rows,
        n_heads,
        head_dim,
    }
}

fn gated_buffers(io: GatedIo<'_>) -> (common::DeviceBuf, common::DeviceBuf, common::DeviceBuf) {
    (
        dev(&f32b(io.rhat)),
        dev(&f32b(io.mix)),
        dev(&f32b(io.inject)),
    )
}
/// A salted draw with every 97th element replaced by a boundary value: zero, negative zero,
/// unit, subnormal-scale, and ±1e30. The specials are what make a scale/eps/sign defect
/// visible; the random remainder keeps the rows distinct.
fn adversarial(n: usize, salt: u64) -> Vec<f32> {
    const SPECIALS: [f32; 9] = [
        1e30,
        0.0,
        -1.0,
        1.0,
        -0.0,
        -1e30,
        1e-30,
        f32::MIN_POSITIVE,
        -1e-30,
    ];
    let mut v = fill(n, salt, 4.0);
    for (i, x) in v.iter_mut().enumerate() {
        if i % 97 == 0 {
            *x = SPECIALS[(i / 97) % SPECIALS.len()];
        }
    }
    v
}
/// A loop that examined zero cases is a FAILURE, not a skip; the expected count is derived
/// from the same row list, so a silently truncated loop cannot pass either.
fn census(examined: usize, expected: usize, what: &str) {
    assert!(examined > 0, "{what}: zero cases examined");
    assert_eq!(examined, expected, "{what}: examined-case census");
}

/// The per-family census, with the expected count derived from `ROWS` and the number of
/// cases each row runs.
fn census_cases(examined: usize, cases: usize, what: &str) {
    census(examined, ROWS.iter().sum::<usize>() * cases, what);
}
fn differs_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    assert!(
        a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()),
        "{what}: the fixture cannot see this defect"
    );
}
fn differs_i32(a: &[i32], b: &[i32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    assert!(
        a.iter().zip(b).any(|(x, y)| x != y),
        "{what}: the fixture cannot see this defect"
    );
}
fn i32v(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_f32(b: &common::DeviceBuf) -> Vec<f32> {
    f32v(&back(b))
}
/// Upload `x`, launch in place, and join the readback.
fn launch_in_place(
    x: &[f32],
    label: &str,
    launch: impl FnOnce(*mut f32) -> anyhow::Result<()>,
) -> Vec<f32> {
    let mut xb = dev(&f32b(x));
    ok(launch(xb.ptr_mut() as *mut f32), label);
    read_f32(&xb)
}
/// A zeroed `n`-f32 destination, the launch, and the joined readback.
fn launch_out(
    n: usize,
    label: &str,
    launch: impl FnOnce(*mut f32) -> anyhow::Result<()>,
) -> Vec<f32> {
    let mut yb = zeros(n * 4);
    ok(launch(yb.ptr_mut() as *mut f32), label);
    read_f32(&yb)
}
/// [`launch_out`] for the top-k index destination.
fn launch_i32_out(
    n: usize,
    label: &str,
    launch: impl FnOnce(*mut i32) -> anyhow::Result<()>,
) -> Vec<i32> {
    let mut ob = zeros(n * 4);
    ok(launch(ob.ptr_mut() as *mut i32), label);
    i32v(&back(&ob))
}
fn rmsnorm_rows(io: NormIo<'_>, spec: NormSpec) -> Vec<f32> {
    let xb = dev(&f32b(io.x));
    let wb = dev(&f32b(io.w));
    launch_out(
        spec.rows * spec.n,
        "rmsnorm_centered_rows_f32",
        |y| unsafe {
            launch_rmsnorm_centered_rows_f32(
                xb.ptr() as *const f32,
                wb.ptr() as *const f32,
                spec.rows,
                spec.n,
                spec.eps,
                y,
                NULL,
            )
        },
    )
}
fn rmsnorm_rows_reference(io: NormIo<'_>, spec: NormSpec) -> Vec<f32> {
    let xb = dev(&f32b(io.x));
    let wb = dev(&f32b(io.w));
    let mut yb = zeros(spec.rows * spec.n * 4);
    let (xp, wp) = (xb.ptr() as *const f32, wb.ptr() as *const f32);
    let yp = yb.ptr_mut() as *mut f32;
    for r in 0..spec.rows {
        let at = r * spec.n;
        ok(
            unsafe {
                launch_rmsnorm_centered_single(
                    xp.add(at),
                    wp.add(at),
                    spec.n,
                    spec.eps,
                    yp.add(at),
                    NULL,
                )
            },
            "rmsnorm_centered_single",
        );
    }
    read_f32(&yb)
}
#[test]
fn rmsnorm_centered_rows_match_the_single_row_kernel() {
    let mut examined = 0;
    for rows in ROWS {
        // 2560 is the real hidden width (10 exact ROW_BLOCKs); 2500 leaves a 196-element tail,
        // so the strided loop's last partial round is exercised too.
        for n in [HIDDEN, 2500] {
            let x = adversarial(rows * n, 0x51 + n as u64);
            let w = adversarial(rows * n, 0x52 + rows as u64);
            let spec = NormSpec { rows, n, eps: EPS };
            let io = NormIo { x: &x, w: &w };
            let want = rmsnorm_rows_reference(io, spec);
            let got = rmsnorm_rows(io, spec);
            assert_bits(
                &want,
                &got,
                &format!("rmsnorm_centered_rows rows={rows} n={n}"),
            );
            examined += rows;
        }
    }
    census_cases(examined, 2, "rmsnorm_centered_rows");
}
#[test]
fn rmsnorm_rows_dropping_a_row_reddens() {
    let (rows, n) = (4, HIDDEN);
    let x = adversarial(rows * n, 0x61);
    let w = adversarial(rows * n, 0x62);
    let spec = NormSpec { rows, n, eps: EPS };
    let io = NormIo { x: &x, w: &w };
    let want = rmsnorm_rows_reference(io, spec);
    let mut dropped = want.clone();
    dropped[n..2 * n].copy_from_slice(&x[n..2 * n]);
    differs_bits(&dropped, &want, "rmsnorm dropped row");
    let got = rmsnorm_rows(io, spec);
    assert_bits(&want, &got, "rmsnorm correct row-wise output");
}
fn rope_rows(x: &[f32], spec: RopeSpec) -> Vec<f32> {
    launch_in_place(x, "rope_split_half_rows", |p| unsafe {
        launch_rope_split_half_rows(
            p,
            spec.rows,
            spec.row_len,
            spec.rotary,
            spec.pos0,
            THETA,
            NULL,
        )
    })
}
fn rope_rows_reference(x: &[f32], spec: RopeSpec) -> Vec<f32> {
    let mut xb = dev(&f32b(x));
    let p = xb.ptr_mut() as *mut f32;
    for r in 0..spec.rows {
        ok(
            unsafe {
                launch_rope_split_half(
                    p.add(r * spec.row_len),
                    1,
                    spec.row_len,
                    spec.rotary,
                    spec.pos0 + r,
                    THETA,
                )
            },
            "rope_split_half",
        );
    }
    read_f32(&xb)
}
#[test]
fn rope_split_half_rows_match_the_single_row_kernel() {
    let mut examined = 0;
    for rows in ROWS {
        for pos0 in [0usize, 11] {
            let x = adversarial(rows * HEAD_DIM, 0x53 + pos0 as u64);
            let spec = rope_spec(rows, pos0);
            let want = rope_rows_reference(&x, spec);
            let got = rope_rows(&x, spec);
            assert_bits(
                &want,
                &got,
                &format!("rope_split_half_rows rows={rows} pos0={pos0}"),
            );
            for r in 0..rows {
                let tail = r * HEAD_DIM + ROTARY..(r + 1) * HEAD_DIM;
                assert_bits(&x[tail.clone()], &got[tail], "rope tail passes through");
            }
            examined += rows;
        }
    }
    census_cases(examined, 2, "rope_split_half_rows");
}
#[test]
fn rope_rows_wrong_position_and_head_redden() {
    let (rows, pos0) = (4, 11);
    let x = adversarial(rows * HEAD_DIM, 0x63);
    let spec = rope_spec(rows, pos0);
    let want = rope_rows_reference(&x, spec);
    // The existing kernel at pos0 for every row: the row-0 rotation reused on rows 1.. .
    let mut xb = dev(&f32b(&x));
    let p = xb.ptr_mut() as *mut f32;
    for r in 0..rows {
        ok(
            unsafe {
                launch_rope_split_half(p.add(r * HEAD_DIM), 1, HEAD_DIM, ROTARY, pos0, THETA)
            },
            "rope wrong position",
        );
    }
    let wrong_pos = read_f32(&xb);
    differs_bits(&wrong_pos, &want, "rope wrong position");
    // A dropped `row · row_len`: row 0's rotation copied into every row.
    let mut wrong_head = want.clone();
    for r in 1..rows {
        wrong_head[r * HEAD_DIM..(r + 1) * HEAD_DIM].copy_from_slice(&want[..HEAD_DIM]);
    }
    differs_bits(&wrong_head, &want, "rope wrong head offset");
    let got = rope_rows(&x, spec);
    assert_bits(&want, &got, "rope correct row-wise output");
}
fn gated_rows(io: GatedIo<'_>, spec: GatedSpec) -> (Vec<f32>, Vec<f32>) {
    gated_rows_at(io, spec, spec.n_r)
}
fn gated_rows_at(io: GatedIo<'_>, spec: GatedSpec, inject_stride: usize) -> (Vec<f32>, Vec<f32>) {
    let (rb, mb, ib) = gated_buffers(io);
    let mut xb = zeros(spec.rows * spec.dim * 4);
    let mut sb = zeros(spec.rows * spec.n_r * 4);
    ok(
        unsafe {
            launch_gated_residual_collapse_rows_f32(
                rb.ptr() as *const f32,
                mb.ptr() as *const f32,
                ib.ptr() as *const f32,
                inject_stride,
                spec.rows,
                spec.n_r,
                spec.dim,
                xb.ptr_mut() as *mut f32,
                sb.ptr_mut() as *mut f32,
                NULL,
            )
        },
        "gated_residual_collapse_rows_f32",
    );
    (read_f32(&xb), read_f32(&sb))
}
fn gated_rows_reference(io: GatedIo<'_>, spec: GatedSpec) -> (Vec<f32>, Vec<f32>) {
    let (rb, mb, ib) = gated_buffers(io);
    let mut xb = zeros(spec.rows * spec.dim * 4);
    let mut sb = zeros(spec.rows * spec.n_r * 4);
    let (rp, mp, ip) = (
        rb.ptr() as *const f32,
        mb.ptr() as *const f32,
        ib.ptr() as *const f32,
    );
    let (xp, sp) = (xb.ptr_mut() as *mut f32, sb.ptr_mut() as *mut f32);
    for r in 0..spec.rows {
        ok(
            unsafe {
                launch_gated_residual_collapse_f32(
                    rp.add(r * spec.n_r * spec.dim),
                    mp.add(r * spec.n_r * spec.dim),
                    ip.add(r * spec.n_r),
                    spec.n_r,
                    spec.dim,
                    xp.add(r * spec.dim),
                    sp.add(r * spec.n_r),
                    NULL,
                )
            },
            "gated_residual_collapse_f32",
        );
    }
    (read_f32(&xb), read_f32(&sb))
}
#[test]
fn gated_residual_collapse_rows_match_the_single_row_kernel() {
    let mut examined = 0;
    for rows in ROWS {
        let rhat = adversarial(rows * HC * HIDDEN, 0x55 + rows as u64);
        let mix = adversarial(rows * HC * HIDDEN, 0x56 + rows as u64);
        let inject = adversarial(rows * HC, 0x57 + rows as u64);
        let spec = GatedSpec {
            rows,
            n_r: HC,
            dim: HIDDEN,
        };
        let io = gated_io(&rhat, &mix, &inject);
        let (want_x, want_s) = gated_rows_reference(io, spec);
        let (got_x, got_s) = gated_rows(io, spec);
        assert_bits(&want_x, &got_x, &format!("gated_residual rows={rows} x"));
        assert_bits(
            &want_s,
            &got_s,
            &format!("gated_residual rows={rows} scale"),
        );
        examined += rows;
    }
    census_cases(examined, 1, "gated_residual_collapse_rows");
}
/// The injections of a row start `inject_stride` floats after the last row's: 0 where every row
/// takes the same ones, past `n_r` where they are a slice of a wider projection.
#[test]
fn gated_rows_read_their_injections_at_the_stride() {
    let spec = GatedSpec {
        rows: 4,
        n_r: HC,
        dim: HIDDEN,
    };
    let rhat = adversarial(4 * HC * HIDDEN, 0x91);
    let mix = adversarial(4 * HC * HIDDEN, 0x92);
    let wide = adversarial(4 * (HC + 3), 0x93);
    for stride in [0, HC + 3] {
        let packed: Vec<f32> = (0..4)
            .flat_map(|r| &wide[r * stride..][..HC])
            .copied()
            .collect();
        let (want_x, want_s) = gated_rows_reference(gated_io(&rhat, &mix, &packed), spec);
        let (got_x, got_s) = gated_rows_at(gated_io(&rhat, &mix, &wide), spec, stride);
        assert_bits(
            &want_x,
            &got_x,
            &format!("gated_residual stride {stride} x"),
        );
        assert_bits(
            &want_s,
            &got_s,
            &format!("gated_residual stride {stride} scale"),
        );
        let (_, at_n_r) = gated_rows(gated_io(&rhat, &mix, &wide), spec);
        differs_bits(&at_n_r, &want_s, "injections read n_r apart");
    }
}
#[test]
fn gated_rows_accumulation_order_and_dropped_row_redden() {
    let (rows, n_r, dim) = (4, HC, HIDDEN);
    let mut rhat = adversarial(rows * n_r * dim, 0x65);
    let mix = vec![0.0f32; rows * n_r * dim];
    let inject = adversarial(rows * n_r, 0x66);
    let spec = GatedSpec { rows, n_r, dim };
    // Row 1, j = 0: exp(0) = 1 exactly, so the four terms are [1e20, 1, -1e20, 1] and the
    // ascending and descending f32 sums differ. The single-row kernel accumulates ascending.
    let rhat_row1 = n_r * dim;
    for (i, v) in [2e20f32, 2.0, -2e20, 2.0].into_iter().enumerate() {
        rhat[rhat_row1 + i * dim] = v;
    }
    let io = gated_io(&rhat, &mix, &inject);
    let (want, _) = gated_rows_reference(io, spec);
    let g = [1e20f32, 1.0, -1e20, 1.0];
    let ascending = g.iter().fold(0.0f32, |a, &v| a + v) / n_r as f32;
    let descending = g.iter().rev().fold(0.0f32, |a, &v| a + v) / n_r as f32;
    assert_ne!(
        ascending.to_bits(),
        descending.to_bits(),
        "the fixture is accumulation-order-insensitive"
    );
    assert_eq!(
        want[dim].to_bits(),
        ascending.to_bits(),
        "the single-row kernel is not accumulating ascending"
    );
    let mut dropped = want.clone();
    dropped[2 * dim..3 * dim].copy_from_slice(&want[..dim]);
    differs_bits(&dropped, &want, "gated dropped row");
    let (got, _) = gated_rows(io, spec);
    assert_bits(&want, &got, "gated correct row-wise output");
}
fn vaxpy_rows(io: VaxpyIo<'_>, spec: VaxpySpec) -> Vec<f32> {
    let yb = dev(&f32b(io.y));
    let ab = dev(&f32b(io.alpha));
    launch_in_place(io.x, "vaxpy_rows", |p| unsafe {
        launch_vaxpy_rows(
            p,
            yb.ptr() as *const f32,
            ab.ptr() as *const f32,
            spec.rows,
            spec.n,
            NULL,
        )
    })
}
fn vaxpy_rows_reference(io: VaxpyIo<'_>, spec: VaxpySpec) -> Vec<f32> {
    let mut xb = dev(&f32b(io.x));
    let yb = dev(&f32b(io.y));
    let (xp, yp) = (xb.ptr_mut() as *mut f32, yb.ptr() as *const f32);
    for r in 0..spec.rows {
        ok(
            unsafe {
                launch_vaxpy(
                    xp.add(r * spec.n),
                    yp.add(r * spec.n),
                    io.alpha[r],
                    spec.n,
                    NULL,
                )
            },
            "vaxpy",
        );
    }
    read_f32(&xb)
}
#[test]
fn vaxpy_rows_match_the_sequential_launches() {
    let mut examined = 0;
    for rows in ROWS {
        let x = adversarial(rows * HIDDEN, 0x58 + rows as u64);
        let y = adversarial(rows * HIDDEN, 0x59 + rows as u64);
        let alpha: Vec<f32> = (0..rows).map(|r| [1.5, -2.5, 0.0, 3.25][r % 4]).collect();
        let spec = VaxpySpec { rows, n: HIDDEN };
        let io = vaxpy_io(&x, &y, &alpha);
        let want = vaxpy_rows_reference(io, spec);
        let got = vaxpy_rows(io, spec);
        assert_bits(&want, &got, &format!("vaxpy_rows rows={rows}"));
        examined += rows;
    }
    census_cases(examined, 1, "vaxpy_rows");
}
#[test]
fn vaxpy_rows_wrong_alpha_and_dropped_row_redden() {
    let (rows, n) = (4, HIDDEN);
    let x = adversarial(rows * n, 0x67);
    let y = adversarial(rows * n, 0x68);
    let alpha = [1.5f32, -2.5, 0.5, 3.25];
    let spec = VaxpySpec { rows, n };
    let io = vaxpy_io(&x, &y, &alpha);
    let want = vaxpy_rows_reference(io, spec);
    // Row 1 through row 0's alpha, through the existing single-row launcher.
    let mut xb = dev(&f32b(&x));
    let yb = dev(&f32b(&y));
    ok(
        unsafe {
            launch_vaxpy(
                (xb.ptr_mut() as *mut f32).add(n),
                (yb.ptr() as *const f32).add(n),
                alpha[0],
                n,
                NULL,
            )
        },
        "vaxpy wrong alpha",
    );
    let wrong = read_f32(&xb);
    differs_bits(&wrong[n..2 * n], &want[n..2 * n], "vaxpy wrong alpha");
    let mut dropped = want.clone();
    dropped[n..2 * n].copy_from_slice(&x[n..2 * n]);
    differs_bits(&dropped, &want, "vaxpy dropped row");
    let got = vaxpy_rows(io, spec);
    assert_bits(&want, &got, "vaxpy correct row-wise output");
}
fn topk_rows(scores: &[f32], spec: TopkSpec) -> Vec<i32> {
    let sb = dev(&f32b(scores));
    launch_i32_out(spec.rows * spec.k, "topk_rows_i32", |out| unsafe {
        launch_topk_rows_i32(sb.ptr() as *const f32, out, spec.rows, spec.n, spec.k, NULL)
    })
}
fn topk_rows_reference(scores: &[f32], spec: TopkSpec) -> Vec<i32> {
    let mut out = Vec::with_capacity(spec.rows * spec.k);
    let mut sel = Vec::new();
    for r in 0..spec.rows {
        rivoli_core::routing::topk_into(&scores[r * spec.n..(r + 1) * spec.n], spec.k, &mut sel);
        out.extend(sel.iter().map(|&i| i as i32));
    }
    out
}
/// Every 13th score repeats its predecessor, exercising the index-ascending tiebreak at and
/// inside the `k` boundary. A helper so the test body stays a single loop.
fn with_ties(scores: &mut [f32]) {
    for row in scores.chunks_mut(EXPERTS) {
        for i in (13..EXPERTS).step_by(13) {
            row[i] = row[i - 1];
        }
    }
}
#[test]
fn topk_rows_match_the_host_ordering() {
    let mut examined = 0;
    for rows in ROWS {
        let mut scores = adversarial(rows * EXPERTS, 0x5a + rows as u64);
        with_ties(&mut scores);
        let spec = TopkSpec {
            rows,
            n: EXPERTS,
            k: TOP_K,
        };
        let want = topk_rows_reference(&scores, spec);
        let got = topk_rows(&scores, spec);
        assert_bitwise(&want, &got, &format!("topk_rows_i32 rows={rows}"));
        examined += rows;
    }
    census_cases(examined, 1, "topk_rows_i32");
}
#[test]
fn topk_rows_tiebreak_and_dropped_row_redden() {
    let (rows, n, k) = (4, EXPERTS, TOP_K);
    let spec = TopkSpec { rows, n, k };
    // A single all-equal row: every slot is decided by the index tiebreak.
    let tied = vec![0.5f32; n];
    let want_tied = topk_rows_reference(&tied, TopkSpec { rows: 1, ..spec });
    let mut wrong = Vec::with_capacity(k);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        tied[b]
            .partial_cmp(&tied[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.cmp(&a))
    });
    wrong.extend(idx[..k].iter().map(|&i| i as i32));
    differs_i32(&wrong, &want_tied[..k], "topk index tiebreak");
    // Distinct rows, then a dropped row; the assignments force the top sets apart.
    let mut scores = adversarial(rows * n, 0x69);
    scores[0] = -1e30;
    scores[n] = 1e30;
    let want = topk_rows_reference(&scores, spec);
    let mut dropped = want.clone();
    dropped[k..2 * k].copy_from_slice(&want[..k]);
    differs_i32(&dropped, &want, "topk dropped row");
    let got = topk_rows(&scores, spec);
    assert_bitwise(&want, &got, "topk correct row-wise output");
}
fn split_rows(q_proj: &[f32], spec: SplitSpec) -> (Vec<f32>, Vec<f32>) {
    let half = spec.n_heads * spec.head_dim;
    let pb = dev(&f32b(q_proj));
    let mut qb = zeros(spec.rows * half * 4);
    let mut gb = zeros(spec.rows * half * 4);
    ok(
        unsafe {
            launch_split_q_gate_rows(
                pb.ptr() as *const f32,
                qb.ptr_mut() as *mut f32,
                gb.ptr_mut() as *mut f32,
                spec.rows,
                spec.n_heads,
                spec.head_dim,
                NULL,
            )
        },
        "split_q_gate_rows",
    );
    (read_f32(&qb), read_f32(&gb))
}
fn split_rows_reference(q_proj: &[f32], spec: SplitSpec, geom: &QsaGeom) -> (Vec<f32>, Vec<f32>) {
    let half = spec.n_heads * spec.head_dim;
    let mut q = vec![0.0f32; spec.rows * half];
    let mut gate = vec![0.0f32; spec.rows * half];
    for r in 0..spec.rows {
        geom.split_q_and_gate_per_head(
            &q_proj[r * 2 * half..(r + 1) * 2 * half],
            &mut q[r * half..(r + 1) * half],
            &mut gate[r * half..(r + 1) * half],
        )
        .expect("split_q_and_gate_per_head");
    }
    (q, gate)
}
const REAL_CONFIG_JSON: &str = include_str!("../../../docs/measurement/qwen-reference/config.json");
fn qsa_geom() -> QsaGeom {
    let cfg = parse_config::<QwenConfig>(REAL_CONFIG_JSON)
        .expect("vendored Qwen config parses")
        .text;
    QsaGeom::from_config(&cfg, 4096).expect("QSA geom")
}
#[test]
fn split_q_gate_rows_match_the_per_head_host_split() {
    let geom = qsa_geom();
    assert_eq!(
        (geom.n_heads, geom.head_dim),
        (24, HEAD_DIM),
        "the vendored config's QSA widths must be the real ones"
    );
    let (n_heads, head_dim) = (geom.n_heads, geom.head_dim);
    let mut examined = 0;
    for rows in ROWS {
        let q_proj = adversarial(rows * 2 * n_heads * head_dim, 0x5b + rows as u64);
        let spec = split_spec(rows, n_heads, head_dim);
        let (want_q, want_g) = split_rows_reference(&q_proj, spec, &geom);
        let (got_q, got_g) = split_rows(&q_proj, spec);
        assert_bits(&want_q, &got_q, &format!("split_q_gate rows={rows} q"));
        assert_bits(&want_g, &got_g, &format!("split_q_gate rows={rows} gate"));
        examined += rows;
    }
    census_cases(examined, 1, "split_q_gate_rows");
}
#[test]
fn split_q_gate_rows_block_split_and_dropped_row_redden() {
    let geom = qsa_geom();
    let (n_heads, head_dim) = (geom.n_heads, geom.head_dim);
    let (rows, half) = (4, n_heads * head_dim);
    let q_proj = adversarial(rows * 2 * half, 0x6a);
    let spec = split_spec(rows, n_heads, head_dim);
    let (want_q, want_g) = split_rows_reference(&q_proj, spec, &geom);
    // The block split `[all q | all gate]`, which is the wrong door this operator's trap T4
    // names: it agrees on head 0 and disagrees everywhere after it.
    let mut wrong_q = Vec::with_capacity(rows * half);
    let mut wrong_g = Vec::with_capacity(rows * half);
    for r in 0..rows {
        wrong_q.extend_from_slice(&q_proj[r * 2 * half..r * 2 * half + half]);
        wrong_g.extend_from_slice(&q_proj[r * 2 * half + half..(r + 1) * 2 * half]);
    }
    differs_bits(&wrong_q, &want_q, "split block q");
    differs_bits(&wrong_g, &want_g, "split block gate");
    let mut dropped = want_q.clone();
    dropped[half..2 * half].copy_from_slice(&want_q[..half]);
    differs_bits(&dropped, &want_q, "split dropped row");
    let (got_q, got_g) = split_rows(&q_proj, spec);
    assert_bits(&want_q, &got_q, "split correct q");
    assert_bits(&want_g, &got_g, "split correct gate");
}

/// u32 slice → little-endian bytes, the pair list's upload form.
fn u32b(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `n` distinct interleaved `(row, rank)` pairs. `7` is coprime with `SRC_ROWS` and `3` with
/// `TOP_K`, so neither coordinate repeats inside the `33`-pair ceiling.
fn index_pairs(n: usize) -> Vec<u32> {
    (0..n)
        .flat_map(|i| {
            [
                ((i * 7 + 3) % SRC_ROWS) as u32,
                ((i * 3 + 1) % TOP_K) as u32,
            ]
        })
        .collect()
}

/// One indexed copy's operands: the source rows, the `(row, rank)` pair list, the destination
/// extent, and the launcher's name. The shared half of the two indexed arms — only the
/// launcher and this extent differ between gather and scatter.
#[derive(Clone, Copy)]
struct IndexedJob<'a> {
    src: &'a [f32],
    pairs: &'a [u32],
    dst_len: usize,
    label: &'a str,
}

/// Upload `job`'s operands, launch into a zeroed destination of its extent, and join the
/// readback.
fn indexed_rows(
    job: IndexedJob<'_>,
    launch: impl FnOnce(*const f32, *mut f32, *const u32) -> anyhow::Result<()>,
) -> Vec<f32> {
    let IndexedJob {
        src,
        pairs,
        dst_len,
        label,
    } = job;
    let sb = dev(&f32b(src));
    let pb = dev(&u32b(pairs));
    launch_out(dst_len, label, |dst| {
        launch(sb.ptr() as *const f32, dst, pb.ptr() as *const u32)
    })
}

fn gather_rows(src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    let job = IndexedJob {
        src,
        pairs,
        dst_len: spec.n * spec.hidden,
        label: "moe_gather_rows",
    };
    indexed_rows(job, |s, d, p| unsafe {
        launch_moe_gather_rows(s, d, p, spec.n, spec.hidden, TOP_K, NULL)
    })
}

fn gather_rows_reference(src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    let mut dst = vec![0.0f32; spec.n * spec.hidden];
    for i in 0..spec.n {
        let at = pairs[2 * i] as usize * spec.hidden;
        dst[i * spec.hidden..(i + 1) * spec.hidden].copy_from_slice(&src[at..at + spec.hidden]);
    }
    dst
}

#[derive(Clone, Copy, Debug)]
enum IndexedKind {
    Gather,
    Scatter,
}

fn indexed_reference(kind: IndexedKind, src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    match kind {
        IndexedKind::Gather => gather_rows_reference(src, pairs, spec),
        IndexedKind::Scatter => scatter_rows_reference(src, pairs, spec),
    }
}

fn indexed_device(kind: IndexedKind, src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    match kind {
        IndexedKind::Gather => gather_rows(src, pairs, spec),
        IndexedKind::Scatter => scatter_rows(src, pairs, spec),
    }
}

#[test]
fn moe_indexed_rows_match_the_host_copy() {
    let mut examined = 0;
    for kind in [IndexedKind::Gather, IndexedKind::Scatter] {
        for n in ROWS {
            let pairs = index_pairs(n);
            for hidden in [HIDDEN, RAGGED] {
                let spec = MoeSpec { n, hidden };
                let (src_len, seed) = match kind {
                    IndexedKind::Gather => (SRC_ROWS * hidden, 0x5c),
                    IndexedKind::Scatter => (n * hidden, 0x5d),
                };
                let src = adversarial(src_len, seed + n as u64 + hidden as u64);
                let want = indexed_reference(kind, &src, &pairs, spec);
                let got = indexed_device(kind, &src, &pairs, spec);
                assert_bits(&want, &got, &format!("{kind:?} n={n} hidden={hidden}"));
                examined += n;
            }
        }
    }
    census_cases(examined, 4, "moe_indexed_rows");
}

#[test]
fn moe_indexed_rows_red_proofs() {
    for kind in [IndexedKind::Gather, IndexedKind::Scatter] {
        let (n, hidden) = (4, HIDDEN);
        let pairs = index_pairs(n);
        let spec = MoeSpec { n, hidden };
        let src = adversarial(SRC_ROWS * hidden, 0x6b);
        let want = indexed_reference(kind, &src, &pairs, spec);
        let mut dropped = want.clone();
        match kind {
            IndexedKind::Gather => dropped[hidden..2 * hidden].fill(0.0),
            IndexedKind::Scatter => {
                let at = (pairs[2] as usize * TOP_K + pairs[3] as usize) * hidden;
                dropped[at..at + hidden].fill(0.0);
            }
        }
        differs_bits(&dropped, &want, &format!("{kind:?} dropped pair"));
        let mut wrong_pairs = pairs.clone();
        match kind {
            IndexedKind::Gather => wrong_pairs[2] = (pairs[2] + 1) % SRC_ROWS as u32,
            IndexedKind::Scatter => wrong_pairs[3] = (pairs[3] + 1) % TOP_K as u32,
        }
        let wrong = indexed_reference(kind, &src, &wrong_pairs, spec);
        differs_bits(&wrong, &want, &format!("{kind:?} wrong indexed row"));
        let got = indexed_device(kind, &src, &pairs, spec);
        assert_bits(&want, &got, &format!("{kind:?} correct row-wise output"));
    }
}

fn scatter_rows(src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    let job = IndexedJob {
        src,
        pairs,
        dst_len: SRC_ROWS * TOP_K * spec.hidden,
        label: "moe_scatter_rows",
    };
    indexed_rows(job, |s, d, p| unsafe {
        launch_moe_scatter_rows(s, d, p, spec.n, spec.hidden, TOP_K, NULL)
    })
}

fn scatter_rows_reference(src: &[f32], pairs: &[u32], spec: MoeSpec) -> Vec<f32> {
    let mut dst = vec![0.0f32; SRC_ROWS * TOP_K * spec.hidden];
    for i in 0..spec.n {
        let slot = pairs[2 * i] as usize * TOP_K + pairs[2 * i + 1] as usize;
        let at = slot * spec.hidden;
        let from = i * spec.hidden..(i + 1) * spec.hidden;
        dst[at..at + spec.hidden].copy_from_slice(&src[from]);
    }
    dst
}
