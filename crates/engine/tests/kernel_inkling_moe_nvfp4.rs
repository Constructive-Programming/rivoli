//! **Inkling 2 Mini's native NVFP4 routed-expert range on the device** —
//! `launch_moe_expert_range_nvfp4_situ`, scored against N0's oracle
//! (`rivoli_oracles::inkling::expert_range_fixed44` at `EXACT`) at `NVFP4_EXPERT_REL_TOL`, the
//! tolerance measured from fp32-vs-f64 floors on THESE draws before the kernel existed
//! (`docs/investigations/inkling-nvfp4.md`, N0). No C twin: `ORACLE_VALIDATED` in
//! `crates/cli/tests/kernel_coverage.rs`.
//!
//! The bytes are REAL Mini experts (layer 0 experts 0+1, layer 19 experts 77+126), packed by the
//! converter's own `Nvfp4Layout::pack` — so a green here scores the block layout the artifact
//! holds, the factor tail the kernel reads after `down_scale`, and the kernel together. The
//! oracle's planes come from the S2-gated `inkling_dequant::Nvfp4` decode of the same vendor
//! bytes, de-interleaved by the S2-gated `deinterleave_rows`; nothing here decodes NVFP4 itself.
//!
//! # RED PROOFS — planted builds in their own target dirs, built outside the lock
//!
//! Each must go red on BOTH draws (the real-experts test scores every draw before asserting):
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
//! Mini shard unless `RIVOLI_INKLING_REQUIRED` is set.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;
mod k3;

use common::moe::{MoeIo, desc_buf, words};
use common::{DeviceBuf, Got, Want, assert_rel, report_rel};
use k3::{SHIPPED_BETAS, back, dev, f32b, ok, zeros};
use rivoli_artifact::format::{Safetensors, mxfp8_expert_prefix};
use rivoli_artifact::inkling_draws::{Loaded, MINI_NVFP4, load_mini_draws};
use rivoli_artifact::quant::{Nvfp4Layout, nvfp4_expert_bytes, nvfp4_slot_offsets};
use rivoli_backend::hip::{ExpertDescF4, launch_moe_expert_range_nvfp4_situ};
use rivoli_oracles::inkling::{EXACT, Expert, NVFP4_EXPERT_REL_TOL, expert_range_fixed44, unfix44};

const L: Nvfp4Layout = MINI_NVFP4;
/// Mini's `(mlp_gate_softcap, mlp_up_softcap)` — the shipped SiTU betas.
const CAPS: (f32, f32) = SHIPPED_BETAS;

/// One real expert: its NVFP4 block as the artifact stores it, and its oracle planes.
struct RealExpert {
    block: Vec<u8>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

impl RealExpert {
    fn read(src: &Safetensors, layer: usize, e: usize) -> Self {
        let v = L
            .read_vendor_expert(src, &mxfp8_expert_prefix(layer), e)
            .unwrap();
        let views: [&[u8]; 8] = core::array::from_fn(|t| v[t].as_slice());
        let mut block = vec![0u8; nvfp4_expert_bytes(L.hidden, L.inter)];
        L.pack(0, &views, &mut block).unwrap();
        let (gate_up, down) = L.decode_expert(&v).unwrap();
        Self {
            block,
            gate_up,
            down,
        }
    }
}

/// One of N0's draws (`MINI_NVFP4_DRAWS`), its experts read and packed.
type Draw = Loaded<RealExpert>;

fn draws() -> Vec<Draw> {
    load_mini_draws(L.hidden, RealExpert::read).unwrap()
}

/// The oracle over experts `range` of the draw, in value units.
fn host(d: &Draw, range: std::ops::Range<usize>) -> Vec<f32> {
    let experts: Vec<Expert<'_>> = range
        .map(|k| Expert::folded(&d.experts[k].gate_up, &d.experts[k].down, d.weights[k]))
        .collect();
    values(&expert_range_fixed44(&experts, &d.x, CAPS, EXACT))
}

/// A fixed-point accumulator in value units, as the f32 `assert_rel` compares.
fn values(acc: &[i64]) -> Vec<f32> {
    unfix44(acc).into_iter().map(|v| v as f32).collect()
}

/// The kernel over descriptors `[e_start, e_start + e_count)` of the draw's experts.
fn device(d: &Draw, (e_start, e_count): (usize, usize)) -> Vec<f32> {
    let off = nvfp4_slot_offsets(L.hidden, L.inter);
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
    let mut hb = zeros(n * L.inter * 4);
    let mut ab = zeros(L.hidden * 8);
    let stream = ok(rivoli_backend::Stream::compute(), "stream");
    let (x, w, h, acc) = MoeIo::new(&xb, &wb, &mut hb, &mut ab).ptrs();
    let table = descs.ptr() as *const ExpertDescF4;
    ok(
        // SAFETY: every buffer is sized for `(n, hidden, inter)`; each block is a whole NVFP4
        // block, so `down_scale` is followed by its four-f32 tail; all outlive `device_sync`.
        unsafe {
            launch_moe_expert_range_nvfp4_situ(
                x,
                L.hidden,
                L.inter,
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

/// **The kernel reproduces the oracle on real Mini experts, at the measured tolerance**, both
/// draws, the whole two-expert range.
#[test]
fn the_nvfp4_range_matches_the_oracle_on_real_mini_experts() {
    // Every draw's tolerance check runs before any is asserted, so a red names each draw it
    // reddens — window 13's plants panicked at L00 and never reached L19. (The mostly-zero guard
    // below stays a hard stop: it is a sanity check on the reference, not a scored result.)
    let mut red = Vec::new();
    for d in draws() {
        let want = host(&d, 0..d.experts.len());
        assert!(
            want.iter().filter(|v| **v != 0.0).count() > L.hidden / 2,
            "{}: the reference is mostly zero, so a zero kernel would match it",
            d.label
        );
        let got = device(&d, (0, d.experts.len()));
        let (err, tol) = report_rel(Want(&want), Got(&got), d.label, NVFP4_EXPERT_REL_TOL as f32);
        if err > tol {
            red.push(d.label); // `report_rel` already printed this draw's err/tol line
        }
    }
    assert!(red.is_empty(), "draws outside the tolerance: {red:?}");
}

/// **The range is an OFFSET window**: descriptor 1 alone matches the oracle over expert 1 alone,
/// which a kernel indexing `wexpert`/`h` by range position instead of descriptor id would miss.
#[test]
fn the_nvfp4_range_is_a_window() {
    let Some(d) = draws().into_iter().nth(1) else {
        return;
    };
    let got = device(&d, (1, 1));
    assert_rel(
        &host(&d, 1..2),
        &got,
        "L19 window [1,2)",
        NVFP4_EXPERT_REL_TOL as f32,
    );
}
