//! **Inkling 2 Mini and Small native NVFP4 routed-expert ranges on the device** —
//! `launch_moe_expert_range_nvfp4_situ`, scored against N0's oracle
//! (`rivoli_oracles::inkling::expert_range_fixed44` at `EXACT`) at each member's measured
//! tolerance: `NVFP4_EXPERT_REL_TOL` for Mini (`docs/investigations/inkling-nvfp4.md`, N0) and
//! `NVFP4_SMALL_EXPERT_REL_TOL` for Small (`docs/investigations/native-fp4-census.md`, S1/S2).
//! No C twin: `ORACLE_VALIDATED` in `crates/cli/tests/kernel_coverage.rs`.
//!
//! The bytes are REAL experts (Mini: layer 0 experts 0+1, layer 19 experts 77+126; Small: layer 0
//! experts 0+1, layer 39 experts 200+383), packed by the converter's own `Nvfp4Layout::pack` — so
//! a green here scores the block layout the artifact holds, the factor tail the kernel reads after
//! `down_scale`, and the kernel together. The oracle's planes come from the S2-gated
//! `inkling_dequant::Nvfp4` decode of the same vendor bytes, de-interleaved by the S2-gated
//! `deinterleave_rows`; nothing here decodes NVFP4 itself.
//!
//! # RED PROOFS — planted builds in their own target dirs, built outside the lock
//!
//! The per-32 and factor plants are ALSO scored here at runtime, on both members' draws: the
//! kernel's output must be farther than the member's tolerance from the oracle built out of the
//! planted decode (the exact comparison a kernel carrying the plant would fail). The kernel-source
//! plants remain the standing red proof:
//!
//! * **scale per 32, in-row** — the `dot_nib_wave_r` scale index `(col >> 5) << 1`: the odd
//!   16-block reads its even neighbour's scale, exactly N0's CPU plant, so it must reproduce
//!   N0's output error (0.322 at L00, 0.495 at L19, relative).
//! * **the MX grid** — `NV4_GROUP_SHIFT = 5`. CORRECTED 2026-12-01: this is NOT N0's defect. It
//!   halves `nib_row`'s scale row stride (row r reads other rows' scales) AND moves
//!   `nvfp4_factors`' tail address into down's scales — two defects; window 13 measured 1.6e4.
//! * **factor dropped** — `nvfp4_factors` returning 1: output off by ~1/factor (window 13: 3.3e4).
//!
//! Window 13 ran the last two before every draw was scored, so each was shown red on L00 alone.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`. Skips without the
//! source shard(s) unless `RIVOLI_INKLING_REQUIRED` is set.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;
mod k3;

use common::moe::{MoeIo, desc_buf, words};
use common::{DeviceBuf, Got, Want, assert_rel, assert_separates, report_rel};
use k3::{SHIPPED_BETAS, back, dev, f32b, ok, zeros};
use rivoli_artifact::format::{Safetensors, mxfp8_expert_prefix};
use rivoli_artifact::inkling_draws::{
    Loaded, MINI_NVFP4, SMALL_NVFP4, load_mini_draws, load_small_draws,
};
use rivoli_artifact::quant::{Nvfp4Layout, nvfp4_expert_bytes, nvfp4_slot_offsets};
use rivoli_backend::hip::{ExpertDescF4, launch_moe_expert_range_nvfp4_situ};
use rivoli_oracles::inkling::{
    EXACT, Expert, NVFP4_EXPERT_REL_TOL, NVFP4_SMALL_EXPERT_REL_TOL, expert_range_fixed44, unfix44,
};

/// Both members' `(mlp_gate_softcap, mlp_up_softcap)` — the shipped SiTU betas.
const CAPS: (f32, f32) = SHIPPED_BETAS;

/// One real expert: its NVFP4 block as the artifact stores it, its oracle planes, and the eight
/// vendor tensors the plants re-decode.
struct RealExpert {
    block: Vec<u8>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
    vendor: [Vec<u8>; 8],
}

impl RealExpert {
    fn read(layout: Nvfp4Layout, src: &Safetensors, layer: usize, e: usize) -> Self {
        let v = layout
            .read_vendor_expert(src, &mxfp8_expert_prefix(layer), e)
            .unwrap();
        let views: [&[u8]; 8] = core::array::from_fn(|t| v[t].as_slice());
        let mut block = vec![0u8; nvfp4_expert_bytes(layout.hidden, layout.inter)];
        layout.pack(0, &views, &mut block).unwrap();
        let (gate_up, down) = layout.decode_expert(&v).unwrap();
        Self {
            block,
            gate_up,
            down,
            vendor: v,
        }
    }
}

/// One of a member's draws, its experts read and packed.
type Draw = Loaded<RealExpert>;

/// One member: its layout, the tolerance measured for that shape, and its draws.
struct Family {
    layout: Nvfp4Layout,
    tol: f64,
    draws: Vec<Draw>,
}

fn family(layout: Nvfp4Layout, tol: f64, draws: Vec<Draw>) -> Family {
    Family { layout, tol, draws }
}

fn families() -> Vec<Family> {
    vec![
        family(
            MINI_NVFP4,
            NVFP4_EXPERT_REL_TOL,
            load_mini_draws(MINI_NVFP4.hidden, |s, l, e| {
                RealExpert::read(MINI_NVFP4, s, l, e)
            })
            .unwrap(),
        ),
        family(
            SMALL_NVFP4,
            NVFP4_SMALL_EXPERT_REL_TOL,
            load_small_draws(SMALL_NVFP4.hidden, |s, l, e| {
                RealExpert::read(SMALL_NVFP4, s, l, e)
            })
            .unwrap(),
        ),
    ]
}

/// The oracle over experts `range` of the draw, in value units.
fn host(d: &Draw, range: std::ops::Range<usize>) -> Vec<f32> {
    let experts: Vec<Expert<'_>> = range
        .map(|k| Expert::folded(&d.experts[k].gate_up, &d.experts[k].down, d.weights[k]))
        .collect();
    accumulate(d, &experts)
}

fn accumulate(d: &Draw, experts: &[Expert<'_>]) -> Vec<f32> {
    values(&expert_range_fixed44(experts, &d.x, CAPS, EXACT))
}

/// A fixed-point accumulator in value units, as the f32 `assert_rel` compares.
fn values(acc: &[i64]) -> Vec<f32> {
    unfix44(acc).into_iter().map(|v| v as f32).collect()
}

/// The kernel over descriptors `[e_start, e_start + e_count)` of the draw's experts.
fn device(d: &Draw, (e_start, e_count): (usize, usize), layout: Nvfp4Layout) -> Vec<f32> {
    let off = nvfp4_slot_offsets(layout.hidden, layout.inter);
    let bufs: Vec<DeviceBuf> = d.experts.iter().map(|e| dev(&e.block)).collect();
    let at = |b: &DeviceBuf, k: usize| unsafe { b.ptr().add(off[k]) };
    let host_descs: Vec<ExpertDescF4> = bufs
        .iter()
        .map(|b| ExpertDescF4 {
            gate_packed: at(b, 0),
            gate_scale: at(b, 1),
            up_packed: at(b, 2),
            up_scale: at(b, 3),
            down_packed: at(b, 4),
            down_scale: at(b, 5),
        })
        .collect();
    let descs = desc_buf(&host_descs);
    let n = d.experts.len();
    let (xb, wb) = (dev(&f32b(&d.x)), dev(&f32b(&d.weights)));
    let mut hb = zeros(n * layout.inter * 4);
    let mut ab = zeros(layout.hidden * 8);
    let stream = ok(rivoli_backend::Stream::compute(), "stream");
    let (x, w, h, acc) = MoeIo::new(&xb, &wb, &mut hb, &mut ab).ptrs();
    let table = descs.ptr() as *const ExpertDescF4;
    ok(
        // SAFETY: every buffer is sized for `(n, hidden, inter)`; each block is a whole NVFP4
        // block, so `down_scale` is followed by its four-f32 tail; all outlive `device_sync`.
        unsafe {
            launch_moe_expert_range_nvfp4_situ(
                x,
                layout.hidden,
                layout.inter,
                e_start,
                e_count,
                n,
                table,
                w,
                CAPS.0,
                CAPS.1,
                h,
                acc,
                1,
                stream.raw(),
            )
        },
        "moe_expert_range_nvfp4_situ",
    );
    ok(rivoli_backend::device_sync(), "sync");
    values(&words(&back(&ab)))
}

/// **The kernel reproduces the oracle on real experts of each member, at that member's measured
/// tolerance**, both draws, the whole two-expert range.
#[test]
fn the_nvfp4_range_matches_the_oracle_on_real_experts() {
    // Every draw's tolerance check runs before any is asserted, so a red names each draw it
    // reddens — window 13's plants panicked at L00 and never reached L19. (The mostly-zero guard
    // below stays a hard stop: it is a sanity check on the reference, not a scored result.)
    let mut red = Vec::new();
    for f in families() {
        for d in &f.draws {
            let want = host(d, 0..d.experts.len());
            assert!(
                want.iter().filter(|v| **v != 0.0).count() > f.layout.hidden / 2,
                "{}: the reference is mostly zero, so a zero kernel would match it",
                d.label
            );
            let got = device(d, (0, d.experts.len()), f.layout);
            let (err, tol) = report_rel(Want(&want), Got(&got), d.label, f.tol as f32);
            if err > tol {
                red.push(d.label); // `report_rel` already printed this draw's err/tol line
            }
        }
    }
    assert!(red.is_empty(), "draws outside the tolerance: {red:?}");
}

/// **The range is an OFFSET window**: descriptor 1 alone matches the oracle over expert 1 alone,
/// which a kernel indexing `wexpert`/`h` by range position instead of descriptor id would miss.
#[test]
fn the_nvfp4_range_is_a_window() {
    for f in families() {
        let Some(d) = f.draws.into_iter().nth(1) else {
            continue;
        };
        let got = device(&d, (1, 1), f.layout);
        assert_rel(
            &host(&d, 1..2),
            &got,
            &format!("{} window [1,2)", d.label),
            f.tol as f32,
        );
    }
}

// ── the N0 plants, scored at the output ──────────────────────────────────────────────────

/// A defect that rewrites one expert's eight vendor tensors before the shipped decode.
type Plant = fn(&[Vec<u8>; 8], Nvfp4Layout) -> [Vec<u8>; 8];

/// The per-32 scale defect: every odd 16-block reads its even neighbour's e4m3 scale byte,
/// in-row, for both projections — N0's `scale_per_32` on the same bytes.
fn scale_per_32(v: &[Vec<u8>; 8], layout: Nvfp4Layout) -> [Vec<u8>; 8] {
    let mut q = v.clone();
    let (h, i) = (layout.hidden, layout.inter);
    for (t, rows, cols) in [(1usize, 2 * i, h), (5, h, i)] {
        let groups = cols / 16;
        for r in 0..rows {
            for g in (1..groups).step_by(2) {
                q[t][r * groups + g] = q[t][r * groups + g - 1];
            }
        }
    }
    q
}

/// The per-expert `amax/denominator` factor dropped, for both projections.
fn factor_dropped(v: &[Vec<u8>; 8], _layout: Nvfp4Layout) -> [Vec<u8>; 8] {
    let mut q = v.clone();
    for (amax, denom) in [(2usize, 3usize), (6, 7)] {
        let d = q[denom].clone();
        q[amax].copy_from_slice(&d);
    }
    q
}

const PLANTS: [(&str, Plant); 2] = [
    ("scale per 32", scale_per_32),
    ("factor dropped", factor_dropped),
];

/// The expert range over the draw with each expert decoded through `plant`.
fn planted(d: &Draw, layout: Nvfp4Layout, plant: Plant) -> Vec<f32> {
    // `Expert` borrows its planes, so they live in `planes` rather than in the closure.
    let planes: Vec<(Vec<f32>, Vec<f32>)> = d
        .experts
        .iter()
        .map(|x| {
            let v = plant(&x.vendor, layout);
            layout.decode_expert(&v).unwrap()
        })
        .collect();
    let mut experts = Vec::with_capacity(planes.len());
    for (k, (gu, dn)) in planes.iter().enumerate() {
        experts.push(Expert::folded(gu, dn, d.weights[k]));
    }
    accumulate(d, &experts)
}

/// **Each plant separates from the kernel's correct output by more than the member's tolerance,
/// on BOTH draws** — the negative of the positive gate above, so a kernel carrying either plant
/// is provably scored red rather than merely asserted to be.
#[test]
fn the_per_32_and_factor_plants_redden_both_draws() {
    for f in families() {
        for d in &f.draws {
            let got = device(d, (0, d.experts.len()), f.layout);
            for (name, plant) in PLANTS {
                let bad = planted(d, f.layout, plant);
                assert_separates(&got, &bad, &format!("{} {name}", d.label), f.tol as f32);
            }
        }
    }
}
