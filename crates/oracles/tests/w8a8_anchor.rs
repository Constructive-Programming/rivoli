//! **The first-party W8A8 operator anchor (port doc §14 O2-O6): the pinned Hub kernel's routed
//! expert path, scored row by row against the host spec in `w8a8_anchor/spec.rs`.**
//!
//! Two halves:
//! * **deviceless** — `w8a8_anchor/pins.rs`: the Rust twin regenerates the pinned inputs (sha256
//!   against `w8a8_golden_inputs.json`, the manifest the device driver refuses to run without);
//!   `w8a8_anchor/plants.rs`: every plant of the defect matrix CHANGES the tap it targets (and
//!   leaves the upstream tap alone) on the regenerated rows, since a plant that changes nothing on
//!   the data could never redden a gate. The `Dot` plants are scored there spec against spec
//!   only, never against a golden: each must move some output past `(1 + f)·B` of the clean
//!   value, `f` the worst measured `|acc − d| / B`, so that a kernel carrying the plant would
//!   leave B even with the device's own worst rounding on top.
//! * **golden-armed** — `w8a8_anchor/fixture.rs` (byte pins, provenance, the input stamps, the
//!   record classes, decode against prefill), `w8a8_anchor/rules.rs` (rule selection by the
//!   bitwise taps, and the one-hot `qdq` tap's measured bound, T0) and `w8a8_anchor/scored.rs`
//!   (the accumulator bound and its measured floor T1, the output bracket T2, the SwiGLU,
//!   weighting and slot combine against the device's own measured tables T3-T5, with their plants
//!   scored against the golden's taps), and `w8a8_anchor/consumer.rs` (S1 of §14 E2: candidate
//!   A through the engine's shipped fp8 consumer, emulated, inside `B_oracle + B_engine`).
//!
//! [`the_vendored_set_is_complete_and_every_ignore_is_allowed`] holds the vendored set to exactly
//! the six files, and every `#[ignore` in this file and every `.rs` under `tests/w8a8_anchor/`
//! (listed at run time, so a module added later is counted unregistered) to [`IGNORED`].

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

#[path = "w8a8_anchor/consumer.rs"]
mod consumer;
#[path = "w8a8_anchor/draws.rs"]
mod draws;
#[path = "w8a8_anchor/fixture.rs"]
mod fixture;
#[path = "common/golden_read.rs"]
mod golden_read;
#[path = "w8a8_anchor/pins.rs"]
mod pins;
#[path = "w8a8_anchor/plants.rs"]
mod plants;
#[path = "w8a8_anchor/rules.rs"]
mod rules;
#[path = "w8a8_anchor/scored.rs"]
mod scored;
#[path = "w8a8_anchor/spec.rs"]
mod spec;
#[path = "common/tolerance.rs"]
mod tolerance;

use draws::ExpertId;
use golden_read::{GoldenSet, Vendored, float, provenance, read_member};
use rivoli_core::legality::Arch;
use rivoli_oracles::tileq::{Bf16, TiledRow};
use spec::DotInput;

/// The vendored goldens: arm w8a8-gold3-A's six files (2026-12-16), byte-identical to arm B's.
/// `len` and `fnv` recomputed from the copies in the tree; their sha256s, the witness verdict of
/// each arm and the repeat verdict are in `w8a8_anchor/provenance.json`, which `fixture.rs`
/// holds to these bytes.
const GOLDENS: &[Vendored] = &[
    Vendored {
        name: "w8a8-anchor-decode-w8a8-anchor-1.bin",
        bytes: include_bytes!("w8a8-anchor-decode-w8a8-anchor-1.bin"),
        len: 709_413,
        fnv: 0x18af_8b6d_bac5_ef26,
    },
    Vendored {
        name: "w8a8-anchor-decode-w8a8-anchor-2.bin",
        bytes: include_bytes!("w8a8-anchor-decode-w8a8-anchor-2.bin"),
        len: 709_410,
        fnv: 0x98c1_2ccd_918b_8500,
    },
    Vendored {
        name: "w8a8-anchor-prefill-w8a8-anchor-1.bin",
        bytes: include_bytes!("w8a8-anchor-prefill-w8a8-anchor-1.bin"),
        len: 3_496_103,
        fnv: 0x12f5_1da8_d1db_2b21,
    },
    Vendored {
        name: "w8a8-anchor-prefill-w8a8-anchor-2.bin",
        bytes: include_bytes!("w8a8-anchor-prefill-w8a8-anchor-2.bin"),
        len: 3_496_100,
        fnv: 0xd44a_5bad_fd71_614f,
    },
    Vendored {
        name: "w8a8-anchor-tables-w8a8-anchor-1.bin",
        bytes: include_bytes!("w8a8-anchor-tables-w8a8-anchor-1.bin"),
        len: 2_978_986,
        fnv: 0xa49b_0668_a43d_1b70,
    },
    Vendored {
        name: "w8a8-anchor-tables-w8a8-anchor-2.bin",
        bytes: include_bytes!("w8a8-anchor-tables-w8a8-anchor-2.bin"),
        len: 2_978_983,
        fnv: 0x847c_ad83_d068_ce35,
    },
];

const FILES: [&str; 3] = ["decode", "prefill", "tables"];
/// The two module cases: one token, and five tokens whose first is the decode token.
#[derive(Clone, Copy, Debug)]
enum Case {
    Decode,
    Prefill,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Case::Decode => "decode",
            Case::Prefill => "prefill",
        }
    }

    fn tokens(self) -> usize {
        match self {
            Case::Decode => 1,
            Case::Prefill => 5,
        }
    }
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

const CASES: [Case; 2] = [Case::Decode, Case::Prefill];
const DRAWS: [&str; 2] = ["uniform", "gauss"];
/// The constructed row sets the tables golden quantises and projects (each `<name>.rows`).
const ROW_SETS: [&str; 6] = [
    "adv.h",
    "adv.x",
    "cancel.down.gauss",
    "cancel.down.uniform",
    "cancel.up.gauss",
    "cancel.up.uniform",
];
const HUB_COMMIT: &str = "3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8";
/// sha256 of `$W/drivers/w8a8_golden_inputs.json`, which the driver pins and stamps.
const INPUTS_SHA256: &str = "df4c8cabd0a06b0490aee2ca51a1f92fb22cb4f764aedf0fb742ae4cdbeb272f";

fn expected_names() -> Vec<String> {
    let mut names: Vec<String> = draws::SALTS
        .iter()
        .flat_map(|s| {
            FILES
                .iter()
                .map(move |f| format!("w8a8-anchor-{f}-{s}.bin"))
        })
        .collect();
    names.sort();
    names
}

/// One golden, read as the qwen4_moe anchor container and held to its provenance by value.
fn golden(file: &str, salt: &str) -> GoldenSet {
    let name = format!("w8a8-anchor-{file}-{salt}.bin");
    let v = GOLDENS
        .iter()
        .find(|v| v.name == name)
        .unwrap_or_else(|| panic!("{name} is not in GOLDENS"));
    let g = read_member(Arch::Qwen4Moe, v.bytes).unwrap();
    let pairs = [
        ("member", "qwen4_moe"),
        ("anchor", "w8a8-operator"),
        ("case", file),
        ("hub_commit", HUB_COMMIT),
        ("inputs_sha256", INPUTS_SHA256),
    ];
    provenance(&g, salt, &pairs);
    g
}

// ------------------------------------------------------------------ views shared by the modules

fn bf16s(v: &[f32]) -> Vec<Bf16> {
    v.iter()
        .map(|x| {
            assert_eq!(
                x.to_bits() & 0xffff,
                0,
                "a bf16 record widens by a 16-bit shift"
            );
            Bf16(u16::try_from(x.to_bits() >> 16).unwrap())
        })
        .collect()
}

/// A bf16 record of `g` as bit patterns.
fn bf16_tap(g: &GoldenSet, name: &str) -> Vec<Bf16> {
    bf16s(float(g, name).1)
}

fn codes(v: &[i64]) -> Vec<u8> {
    v.iter().map(|&c| u8::try_from(c).unwrap()).collect()
}

/// The `{prefix}codes` and `{prefix}scale` records of `g`: one quantisation the device made.
fn quantised(g: &GoldenSet, prefix: &str) -> (Vec<u8>, Vec<f32>) {
    (
        codes(golden_read::ints(g, &format!("{prefix}codes"))),
        float(g, &format!("{prefix}scale")).1.to_vec(),
    )
}

fn differing_bits(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "tap lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn x_f32(salt: &str, case: Case) -> Vec<f32> {
    draws::x_rows(salt, case.tokens())
        .into_iter()
        .map(Bf16::to_f32)
        .collect()
}

fn route_index(salt: &str, case: Case) -> Vec<ExpertId> {
    (0..case.tokens())
        .flat_map(|t| draws::route_index(salt, t))
        .collect()
}

fn route_weight(salt: &str, case: Case) -> Vec<f32> {
    (0..case.tokens())
        .flat_map(|t| draws::route_weight(salt, t))
        .map(f32::from_bits)
        .collect()
}

/// Expert `e` of `w`, its scale block read once for all of its output rows.
struct Expert<'a> {
    w: &'a draws::Weights,
    e: ExpertId,
    block: Vec<f32>,
}

impl<'a> Expert<'a> {
    fn new(w: &'a draws::Weights, e: ExpertId) -> Self {
        Self {
            w,
            e,
            block: w.expert_scales(e),
        }
    }

    /// Activation row `a` against this expert's output row `n`.
    fn dot<'b>(&'b self, a: TiledRow<'b>, n: usize) -> DotInput<'b> {
        DotInput {
            a_codes: a.codes,
            a_scales: a.scales,
            w_codes: self.w.row(self.e, n),
            w_block: &self.block,
            n,
        }
    }
}

// ------------------------------------------------------------------ the census

/// The tests this binary may carry ignored, each with its reason. Empty: every test runs.
const IGNORED: [(&str, &str); 0] = [];

/// The test named by every `#[ignore` line across this file and every module under
/// `tests/w8a8_anchor/`: the next `fn` after the attribute.
fn ignored_tests() -> Vec<String> {
    let tests = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
    let modules = std::fs::read_dir(format!("{tests}/w8a8_anchor"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"));
    let root = std::path::PathBuf::from(format!("{tests}/w8a8_anchor.rs"));
    let mut names = Vec::new();
    for file in std::iter::once(root).chain(modules) {
        let text = std::fs::read_to_string(&file).unwrap();
        let mut lines = text.lines().map(str::trim_start);
        while lines.any(|l| l.starts_with("#[ignore")) {
            let f = lines.find_map(|l| l.strip_prefix("fn ")).unwrap_or("?");
            names.push(f.split('(').next().unwrap_or(f).to_owned());
        }
    }
    names.sort();
    names
}

#[test]
fn the_vendored_set_is_complete_and_every_ignore_is_allowed() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
    let mut on_disk: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.starts_with("w8a8-anchor-") && n.ends_with(".bin"))
        .collect();
    on_disk.sort();
    let mut vendored: Vec<String> = GOLDENS.iter().map(|v| v.name.to_owned()).collect();
    vendored.sort();
    assert_eq!(
        vendored,
        expected_names(),
        "GOLDENS against the six expected files"
    );
    assert_eq!(
        on_disk,
        expected_names(),
        "tests/ against the six expected files"
    );
    let mut allowed: Vec<&str> = IGNORED.iter().map(|i| i.0).collect();
    allowed.sort_unstable();
    assert_eq!(
        ignored_tests(),
        allowed,
        "ignored tests against the allow-list"
    );
}
