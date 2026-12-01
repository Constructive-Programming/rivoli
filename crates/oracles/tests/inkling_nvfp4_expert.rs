//! **N0 of `docs/investigations/inkling-nvfp4.md`: the oracle, its tolerance and its defect matrix
//! for a native-NVFP4 routed expert, before any kernel exists.**
//!
//! The oracle is `rivoli_oracles::inkling::expert_range_fixed44` (the composition of
//! `Inkling2LoopExperts.forward`, MOD:787–806, at the engine's fixed-point accumulator) fed planes
//! decoded by `rivoli_artifact::inkling_dequant::Nvfp4` — the decoder `crates/artifact/tests/
//! inkling_dequant.rs::the_rust_dequant_matches_the_first_party_golden` bit-compares against the
//! transformers op on these same bytes (layer 0, experts 0 and 1, both projections). Nothing here
//! decodes NVFP4 a second time: every plant is either a perturbation of the gated decoder's INPUT
//! bytes or (the scale-type plant, which no byte edit can express) the gated decode with the
//! block scale divided out and the wrong one multiplied back in.
//!
//! Three things are measured on REAL Mini expert bytes, read through the shard's mmap so only the
//! named experts' pages cross NFS (~4.5 MB an expert):
//!
//! 1. **The tolerance**: the fp32 arms of the oracle (sequential and wave32-strided dots, the
//!    per-expert factor folded into the planes or hoisted onto the dot) against the f64 arm, on two
//!    draws — layer 0 experts {0, 1} and layer 19 experts {77, 126} — each with its own activation.
//!    The largest relative error is `NVFP4_EXPERT_REL_TOL`'s provenance.
//! 2. **Each plant, bidirectionally, per decoded value**: the plant changes a value IF AND ONLY IF
//!    an independent predicate on the raw bytes says the defect acts there, and both sides of the
//!    predicate are populated on real bytes — so the data is shown adversarial (it CAN tell the
//!    plant apart) and the plant is shown inert where the defect has nothing to act on.
//! 3. **Each plant, at the expert's output**: the planted expert range separates from the oracle by
//!    more than the tolerance.
//!
//! The real-bytes cells skip unless `RIVOLI_INKLING_REQUIRED` is set, on `inkling_pins.rs`'s policy.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::inkling_dequant::{Nvfp4, deinterleave_rows};
use rivoli_artifact::quant::read_f32;
use rivoli_core::num::e4m3_to_f32;
use rivoli_oracles::inkling::{
    Arith, EXACT, Expert, NVFP4_EXPERT_REL_TOL, expert_range_fixed44, fixed44, softcap_swiglu,
};

const SHARD: &str = "/swarm/storage/ai/rivoli/inkling-2-mini-src/model-00001-of-00001.safetensors";
/// Mini's `hidden_size` and `moe_intermediate_size` (`mini/config.json`).
const H: usize = 2304;
const I: usize = 1152;
/// Mini's `(mlp_gate_softcap, mlp_up_softcap)` (`mini/config.json`).
const CAPS: (f32, f32) = (4.0, 25.0);

/// One expert's projection exactly as the shard stores it: packed e2m1 codes, e4m3 block-16
/// scales, the expert's `amax` and the projection's `outer_scale_denominator`.
#[derive(Clone)]
struct Proj {
    weight: Vec<u8>,
    scale: Vec<u8>,
    amax: f32,
    denom: f32,
    rows: usize,
    cols: usize,
}

impl Proj {
    fn read(src: &Safetensors, layer: usize, expert: usize, proj: &str) -> Self {
        let base = format!("model.llm.layers.{layer}.mlp.experts.{proj}");
        let (w, shape) = src.typed(&base, Dtype::U8).unwrap();
        let (rows, cols) = (shape[1], shape[2] * 2);
        let (s, _) = src.typed(&format!("{base}_scale"), Dtype::F8E4M3).unwrap();
        let (a, _) = src.typed(&format!("{base}_amax"), Dtype::F32).unwrap();
        let (d, _) = src
            .typed(&format!("{base}_outer_scale_denominator"), Dtype::F32)
            .unwrap();
        let (wn, sn) = (rows * cols / 2, rows * cols / 16);
        Self {
            weight: w[expert * wn..(expert + 1) * wn].to_vec(),
            scale: s[expert * sn..(expert + 1) * sn].to_vec(),
            amax: read_f32(a)[expert],
            denom: read_f32(d)[0],
            rows,
            cols,
        }
    }

    /// The S2-gated decode of this one-expert plane, row-major f32 `[rows, cols]`.
    fn decode(&self) -> Vec<f32> {
        Nvfp4 {
            weight: &self.weight,
            scale: &self.scale,
            amax: &[self.amax],
            denom: self.denom,
            rows: self.rows,
            cols_packed: self.cols / 2,
        }
        .dequant()
        .unwrap()
    }

    fn factor(&self) -> f32 {
        self.amax / self.denom
    }

    /// The raw bytes behind logical value `i` — what the "acts" predicates read, never a decoded
    /// value.
    fn bytes_at(&self, i: usize) -> RawAt {
        let (r, c) = (i / self.cols, i % self.cols);
        let byte = self.weight[r * self.cols / 2 + c / 2];
        let (lo, hi) = (byte & 0xF, byte >> 4);
        let srow = r * self.cols / 16;
        let blk = c / 16;
        let (code, other) = if c.is_multiple_of(2) {
            (lo, hi)
        } else {
            (hi, lo)
        };
        RawAt {
            code,
            other,
            scale: self.scale[srow + blk],
            even_scale: self.scale[srow + blk / 2 * 2],
        }
    }
}

/// One value's raw bytes: its e2m1 code, the other nibble of its byte, its e4m3 block scale, and
/// the scale of the even block of its 32-group.
struct RawAt {
    code: u8,
    other: u8,
    scale: u8,
    even_scale: u8,
}

/// One routed expert's two projections.
#[derive(Clone)]
struct Raw {
    w13: Proj,
    w2: Proj,
}

impl Raw {
    fn read(src: &Safetensors, layer: usize, expert: usize) -> Self {
        Self {
            w13: Proj::read(src, layer, expert, "w13_weight"),
            w2: Proj::read(src, layer, expert, "w2_weight"),
        }
    }
}

/// Decoded planes for the oracle: gate_up de-interleaved (the checkpoint's `[g0,u0,g1,u1,…]` rows,
/// `Interleave` LOAD:243–250) and down, with the factors that go with them.
struct Planes {
    gate_up: Vec<f32>,
    down: Vec<f32>,
    factors: (f32, f32),
}

/// A defect: a whole-projection decode that is NOT the shipped one.
type Plant = fn(&Proj) -> Vec<f32>;

fn planes(raw: &Raw, decode: Plant) -> Planes {
    Planes {
        gate_up: deinterleave_rows(&decode(&raw.w13), 1, 2 * I, H).unwrap(),
        down: decode(&raw.w2),
        factors: (1.0, 1.0),
    }
}

/// The same expert with the per-expert factor HOISTED onto the dots, as a kernel may do: the planes
/// decoded at factor exactly 1 — the factor-dropped plant's decode — and the true factors handed
/// to the oracle.
fn hoisted(raw: &Raw) -> Planes {
    let mut pl = planes(raw, factor_dropped);
    pl.factors = (raw.w13.factor(), raw.w2.factor());
    pl
}

/// One weight draw: real experts from one layer, their routing weights, and an activation.
struct Draw {
    label: &'static str,
    experts: Vec<Raw>,
    weights: Vec<f32>,
    x: Vec<f32>,
}

/// A deterministic uniform `[-1, 1)` activation (the post-RMSNorm `xn` the experts read is O(1)).
fn activation(seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..H)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn draws(src: &Safetensors) -> Vec<Draw> {
    let draw = |label, layer, ids: [usize; 2], weights: [f32; 2], seed| Draw {
        label,
        experts: ids.iter().map(|&e| Raw::read(src, layer, e)).collect(),
        weights: weights.to_vec(),
        x: activation(seed),
    };
    vec![
        // The pair the S2 first-party golden pins byte for byte.
        draw("L00 e0+e1", 0, [0, 1], [0.625, 0.375], 0x1A),
        // The last NVFP4 layer, two experts nothing else reads.
        draw("L19 e77+e126", 19, [77, 126], [0.7, 0.3], 0x2B),
    ]
}

/// The expert range over `pls`, projected out of the fixed point.
fn run(d: &Draw, pls: &[Planes], a: Arith) -> Vec<f64> {
    let experts: Vec<Expert<'_>> = pls
        .iter()
        .zip(&d.weights)
        .map(|(p, &weight)| Expert {
            gate_up: &p.gate_up,
            down: &p.down,
            factors: p.factors,
            weight,
        })
        .collect();
    expert_range_fixed44(&experts, &d.x, CAPS, a)
        .into_iter()
        .map(|v| v as f64 / (1u64 << 44) as f64)
        .collect()
}

/// `max|got − want| / max|want|`: `common::assert_rel`'s metric in the engine suites, so the
/// tolerance measured here is the ratio a device suite passes to it.
fn rel(want: &[f64], got: &[f64]) -> f64 {
    let err = want
        .iter()
        .zip(got)
        .map(|(w, g)| (w - g).abs())
        .fold(0.0, f64::max);
    err / want.iter().map(|w| w.abs()).fold(0.0, f64::max)
}

fn shard() -> Option<Safetensors> {
    if std::fs::metadata(SHARD).is_err() {
        assert!(
            std::env::var_os("RIVOLI_INKLING_REQUIRED").is_none(),
            "Inkling NVFP4 expert gate REQUIRED but did not run: {SHARD} absent"
        );
        eprintln!("skip NVFP4 expert gate: {SHARD} absent (set RIVOLI_INKLING_REQUIRED=1)");
        return None;
    }
    Some(Safetensors::open_file(SHARD).unwrap())
}

// ── 1. the tolerance, measured ────────────────────────────────────────────────────────────

/// The fp32 arithmetics a kernel can take: a sequential sum, a wave32's strided lanes, and the
/// lane layout `dot_mxfp8_wave` ships (16 contiguous columns a lane, `fmuladd`, `wave_sum`'s tree;
/// its scale-outside-the-sum association is not modelled, see `NVFP4_EXPERT_REL_TOL`).
const FP32_ARMS: [(&str, Arith); 3] = [
    (
        "seq",
        Arith {
            fp32: true,
            lanes: 1,
            chunk: 1,
            fma: false,
        },
    ),
    (
        "wave32 strided",
        Arith {
            fp32: true,
            lanes: 32,
            chunk: 1,
            fma: false,
        },
    ),
    (
        "wave32 x16 fma",
        Arith {
            fp32: true,
            lanes: 32,
            chunk: 16,
            fma: true,
        },
    ),
];

/// The fp32 floor of the expert range on both real draws, every fp32 arm a kernel might take.
#[test]
fn the_fp32_floor_of_a_real_nvfp4_expert_range() {
    let Some(src) = shard() else { return };
    let worst = draws(&src).iter().map(draw_floor).fold(0f64, f64::max);
    eprintln!("worst fp32 floor over both draws: {worst:.6e} (tolerance {NVFP4_EXPERT_REL_TOL:e})");
    assert!(
        worst <= NVFP4_EXPERT_REL_TOL && NVFP4_EXPERT_REL_TOL <= worst * 1.01,
        "NVFP4_EXPERT_REL_TOL {NVFP4_EXPERT_REL_TOL:e} is not the measured floor {worst:e}"
    );
}

/// One draw's worst fp32 arm against its f64 reference, with every cell printed.
fn draw_floor(d: &Draw) -> f64 {
    let folded: Vec<Planes> = d.experts.iter().map(|r| planes(r, Proj::decode)).collect();
    let hoist: Vec<Planes> = d.experts.iter().map(hoisted).collect();
    let want = run(d, &folded, EXACT);
    assert!(
        want.iter().filter(|v| **v != 0.0).count() > H / 2,
        "{}: the reference is mostly zero, so any arm would match it",
        d.label
    );
    for r in &d.experts {
        let (f13, f2) = (r.w13.factor(), r.w2.factor());
        eprintln!("{}: factors w13 {f13:e}, w2 {f2:e}", d.label);
    }
    // Folding vs hoisting the factor is a re-association, not a defect: exact arithmetic
    // tells them apart only by f32's rounding of the decoded weight, far inside any fp32 arm.
    let hoist_exact = rel(&want, &run(d, &hoist, EXACT));
    eprintln!("{}: hoisted-vs-folded at f64 {hoist_exact:.3e}", d.label);
    assert!(
        hoist_exact < NVFP4_EXPERT_REL_TOL / 10.0,
        "{}: {hoist_exact:e}",
        d.label
    );
    let cells = [("folded", &folded), ("hoisted", &hoist)]
        .into_iter()
        .flat_map(|cell| FP32_ARMS.map(|arm| (cell, arm)));
    let mut worst = 0f64;
    for ((name, pls), (arm, a)) in cells {
        let floor = rel(&want, &run(d, pls, a));
        eprintln!("{}: fp32 {name} {arm} floor {floor:.6e}", d.label);
        // An arm that rounds to f32 errs by more than f32's unit roundoff (smallest measured
        // cell 2.12e-7); `> 0` alone passed an arm planted as f64, whose re-ordered sum differs
        // from the reference by ~1e-16 (red proof (e), first form).
        assert!(
            floor > f64::from(f32::EPSILON) / 2.0,
            "{}: fp32 {name} {arm} at {floor:e} is not an fp32 arm",
            d.label
        );
        worst = worst.max(floor);
    }
    worst
}

// ── 2 + 3. the defect matrix ──────────────────────────────────────────────────────────────

/// Plant: the scale applied per 32 values (MX's block) instead of 16 — each odd block reads its
/// even neighbour's scale byte.
fn scale_per_32(p: &Proj) -> Vec<f32> {
    let mut q = p.clone();
    for pair in q.scale.chunks_exact_mut(2) {
        pair[1] = pair[0];
    }
    q.decode()
}

/// Plant: the per-expert `amax/denominator` dropped.
fn factor_dropped(p: &Proj) -> Vec<f32> {
    Proj {
        amax: p.denom,
        ..p.clone()
    }
    .decode()
}

/// Plant: the e4m3 block scale read as a ue8m0 exponent `2^(byte−127)`. No byte edit expresses
/// it, so the gated decode runs at block scale 1.0 (`0x38`) and the wrong scale multiplies back in
/// (a power of two: exact).
fn scale_as_ue8m0(p: &Proj) -> Vec<f32> {
    let unit = Proj {
        scale: vec![0x38; p.scale.len()],
        ..p.clone()
    };
    let mut v = unit.decode();
    for (i, x) in v.iter_mut().enumerate() {
        *x *= 2f32.powi(i32::from(p.bytes_at(i).scale) - 127);
    }
    v
}

/// Plant: the nibble order swapped (even element read from the HIGH nibble, trap T2).
fn nibbles_swapped(p: &Proj) -> Vec<f32> {
    let mut q = p.clone();
    for b in &mut q.weight {
        *b = b.rotate_left(4);
    }
    q.decode()
}

/// e2m1 code `c` decodes to ±0 exactly when its magnitude bits are zero.
fn nonzero(c: u8) -> bool {
    c & 7 != 0
}

/// Where a defect ACTS on value `i`, read from raw bytes alone (never from a decode).
type Acts = fn(&Proj, usize) -> bool;

/// A non-zero code under a non-zero block scale: the values any scale or factor defect can move.
fn live(p: &Proj, i: usize) -> bool {
    let b = p.bytes_at(i);
    nonzero(b.code) && e4m3_to_f32(b.scale) != 0.0
}

/// A non-zero code whose block scale differs from its even neighbour's (a zero odd scale under a
/// non-zero even one counts: the plant then turns a zero into a value).
fn acts_per_32(p: &Proj, i: usize) -> bool {
    let b = p.bytes_at(i);
    nonzero(b.code) && e4m3_to_f32(b.scale) != e4m3_to_f32(b.even_scale)
}

fn acts_factor(p: &Proj, i: usize) -> bool {
    live(p, i) && p.factor() != 1.0
}

/// No e4m3 byte equals `2^(byte−127)`, so the scale-type defect moves every non-zero code.
fn acts_ue8m0(p: &Proj, i: usize) -> bool {
    nonzero(p.bytes_at(i).code)
}

/// The two nibbles of the byte decode differently (±0 counts as one value).
fn acts_swap(p: &Proj, i: usize) -> bool {
    let b = p.bytes_at(i);
    (nonzero(b.code) || nonzero(b.other)) && b.code != b.other && e4m3_to_f32(b.scale) != 0.0
}

const PLANTS: [(&str, Plant, Acts); 4] = [
    ("scale per 32", scale_per_32, acts_per_32),
    ("factor dropped", factor_dropped, acts_factor),
    ("e4m3 scale read as ue8m0", scale_as_ue8m0, acts_ue8m0),
    ("nibbles swapped", nibbles_swapped, acts_swap),
];

/// How many of `p`'s values `acts` names, after asserting the plant moved exactly those.
fn acting(p: &Proj, plant: Plant, acts: Acts, label: &str) -> usize {
    let (want, got) = (p.decode(), plant(p));
    let mut n = 0;
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        let a = acts(p, i);
        assert_eq!(w != g, a, "{label}: value {i} ({w} vs {g})");
        n += usize::from(a);
    }
    n
}

/// **Every plant changes a decoded value exactly where its defect acts**, on every value of both
/// projections of every expert in both real draws — and both the acting and the inert sets are
/// non-empty, so the bytes are adversarial for the plant and the plant is not a blanket change.
#[test]
fn each_plant_moves_exactly_the_values_its_defect_acts_on() {
    let Some(src) = shard() else { return };
    for d in draws(&src) {
        for (name, plant, acts) in PLANTS {
            let label = format!("{} {name}", d.label);
            let projs = d.experts.iter().flat_map(|r| [&r.w13, &r.w2]);
            let act_n: usize = projs.clone().map(|p| acting(p, plant, acts, &label)).sum();
            let total: usize = projs.map(|p| p.rows * p.cols).sum();
            let inert_n = total - act_n;
            eprintln!(
                "{} {name}: acts on {act_n}/{total} values, inert on {inert_n}",
                d.label
            );
            assert!(
                act_n > 0,
                "{} {name}: the bytes cannot tell it apart",
                d.label
            );
            assert!(
                inert_n > 0,
                "{} {name}: no inert value to agree on",
                d.label
            );
        }
    }
}

/// **Every plant separates at the expert range's output** by more than [`NVFP4_EXPERT_REL_TOL`].
#[test]
fn each_plant_separates_the_expert_range_beyond_the_floor() {
    let Some(src) = shard() else { return };
    for d in draws(&src) {
        let ship: Vec<Planes> = d.experts.iter().map(|r| planes(r, Proj::decode)).collect();
        let want = run(&d, &ship, EXACT);
        for (name, plant, _) in PLANTS {
            let bad: Vec<Planes> = d.experts.iter().map(|r| planes(r, plant)).collect();
            let err = rel(&want, &run(&d, &bad, EXACT));
            eprintln!("{} {name}: output rel err {err:.3e}", d.label);
            assert!(
                err > NVFP4_EXPERT_REL_TOL,
                "{} {name}: {err:e} is inside the tolerance, so a kernel carrying it passes",
                d.label
            );
        }
    }
}

// ── the composition, deviceless ───────────────────────────────────────────────────────────

/// One intermediate row, `H = 1`, so the composition is computable by hand: the factors land on the
/// dots BEFORE the activation, gate is the first `chunk`, the weight lands after `down`.
#[test]
fn the_expert_composition_orders_factor_activation_and_weight() {
    let (g, u, dn) = (0.75f32, -1.5f32, 0.5f32);
    let fp32 = FP32_ARMS[0].1;
    let acc = |gate_up: &[f32]| {
        let e = Expert {
            gate_up,
            down: &[dn],
            factors: (2.0, 3.0),
            weight: 0.25,
        };
        expert_range_fixed44(&[e], &[1.0], CAPS, fp32)
    };
    // f32 throughout, rounded where the fp32 arm rounds: `(h·down)·f2`, then `·weight`.
    let y = softcap_swiglu(2.0 * g, 2.0 * u, CAPS.0, CAPS.1) * dn * 3.0 * 0.25;
    assert_eq!(acc(&[g, u]), vec![fixed44(f64::from(y))]);
    // Swapping gate and up moves it (the activation is not symmetric), so the cell can fail.
    assert_ne!(acc(&[u, g]), vec![fixed44(f64::from(y))]);
}
