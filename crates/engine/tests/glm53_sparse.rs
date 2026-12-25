//! `glm53::sparse` against the first party.
//!
//! The launchers refuse the tiny snapshots' widths (a latent of 512, heads by 16, fp8 tiles of
//! 128), and the goldens hold no W8A8 activation. So the chain has two links. Without a device,
//! [`reference::Layer`] in f64 is held to the goldens on every sparse layer they cover. Then the
//! device runs the same layers padded with zeros to widths it takes, and is scored against that
//! reference with the W8A8 rule on. A selection is compared exactly; keys and outputs are held to
//! the anchor table's `bf16` column, the first party's own distance between its two dtypes.
//!
//! Every wrong model of [`reference::Plant`] must fail those bars on the same rows.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;
#[path = "../../oracles/tests/common/golden_read.rs"]
mod golden_read;
#[path = "glm53_sparse/reference.rs"]
mod reference;
#[path = "glm53_sparse/snapshot.rs"]
mod snapshot;

use common::{Got, Want, worst_rel};
use reference::{Layer, Plant, Rules, Run};
use snapshot::{Case, PROMPT, ROWS, cases, table};

/// The golden's own tiles: the prefill, then a row at a time.
const TILES: [usize; 7] = [PROMPT, 1, 1, 1, 1, 1, 1];

/// The three distances a run is judged by, `max|got - want| / max|want|`.
#[derive(Debug)]
struct Off {
    keys: f32,
    /// Rows that attend other tokens.
    rows: usize,
    out: f32,
}

impl Off {
    fn of(got: &Run, want: &Run) -> Self {
        let rows = got.selected.iter().zip(&want.selected);
        Self {
            keys: worst_rel(Got(&got.keys), Want(&want.keys)),
            rows: rows.filter(|(a, b)| a != b).count(),
            out: worst_rel(Got(&got.out), Want(&want.out)),
        }
    }

    /// Whether the engine's arithmetic explains it.
    fn passes(&self) -> bool {
        let bar = |family| table(family, "bf16");
        self.rows == 0 && self.keys <= bar("indexer.keys") && self.out <= bar("attn.out")
    }
}

const W8A8: Rules = Rules {
    quantised: true,
    rounded: false,
    plant: None,
};

/// Without quantisers the reference is the first party's fp32 run, within ten of its floors, on
/// every tap the goldens hold. A plant misses.
#[test]
fn the_reference_is_the_first_partys() {
    let far = |family: &str, got: &[f32], want: &[f32]| {
        worst_rel(Got(got), Want(want)) / (10.0 * table(family, "floor"))
    };
    let mut examined = 0;
    for c in cases() {
        let flat: Vec<f32> = c.x.iter().flatten().map(|&x| x as f32).collect();
        if let Some(want) = c.rows_of("attn.in") {
            assert!(far("attn.in", &flat, &want) <= 1.0, "{}: input", c.name);
            examined += 1;
        }
        let out = c.rows_of("attn.out").unwrap();
        let run = |plant| {
            let rules = Rules {
                plant,
                ..Rules::default()
            };
            c.layer.run(&c.x, &TILES, rules)
        };
        let right = run(None);
        assert_eq!(right.selected, c.selected(), "{}: selection", c.name);
        assert!(far("attn.out", &right.out, &out) <= 1.0, "{}", c.name);
        if let Some(want) = c.rows_of("dsa.heads") {
            assert!(far("dsa.heads", &right.heads, &want) <= 1.0, "{}", c.name);
            examined += 1;
        }
        if let Some(want) = c.prefill_keys() {
            let got = &right.keys[..want.len()];
            assert!(far("indexer.keys", got, &want) <= 1.0, "{}", c.name);
            examined += 1;
        }
        for plant in Plant::ALL.into_iter().filter(|&p| p != Plant::StraddlerCut) {
            let off = far("attn.out", &run(Some(plant)).out, &out);
            assert!(off > 1.0, "{}: {plant:?} passes at {off}", c.name);
        }
    }
    assert_eq!(examined, 3, "inputs, heads and keys the goldens hold");
}

/// A case as the device runs it, its fp8 weights stored as fp8, and what the reference makes of it.
struct Scored {
    case: Case,
    layer: Layer,
    want: Run,
}

impl Scored {
    /// `None` where the engine's roundings alone decide which block a row takes: there a right
    /// engine and the reference may differ.
    fn of(case: Case) -> Option<Self> {
        let layer = case.layer.clone().stored_as_fp8();
        let want = layer.run(&case.x, &TILES, W8A8);
        let s = Self { case, layer, want };
        let off = s.off(Rules {
            rounded: true,
            ..W8A8
        });
        println!("{}: the engine's roundings {off:?}", s.case.name);
        (off.rows == 0).then(|| {
            assert!(off.passes(), "{}: {off:?}", s.case.name);
            s
        })
    }

    fn off(&self, rules: Rules) -> Off {
        Off::of(&self.layer.run(&self.case.x, &TILES, rules), &self.want)
    }

    /// Every wrong model's run over these rows.
    fn planted(&self) -> impl Iterator<Item = (Plant, Run)> {
        Plant::ALL.into_iter().map(|plant| {
            let rules = Rules {
                plant: Some(plant),
                ..W8A8
            };
            (plant, self.layer.run(&self.case.x, &TILES, rules))
        })
    }
}

/// Four of the five: `bf16-2` layer 3 has two blocks a thousandth of the top score apart.
fn scored() -> Vec<Scored> {
    let kept: Vec<Scored> = cases().into_iter().filter_map(Scored::of).collect();
    assert_eq!(
        kept.len(),
        4,
        "cases whose selection the roundings leave alone"
    );
    kept
}

/// The bars separate the engine's roundings from every plant, on the rows the device is given, and
/// from an engine without its quantisers on some of them.
#[test]
fn the_bars_pass_the_engines_rounding_and_no_plant() {
    let (mut unquantised, mut as_golden) = (0, 0);
    for s in scored() {
        for (plant, run) in s.planted() {
            let off = Off::of(&run, &s.want);
            println!("{}: {plant:?} {off:?}", s.case.name);
            assert!(!off.passes(), "{}: {plant:?} passes, {off:?}", s.case.name);
        }
        unquantised += usize::from(!s.off(Rules::default()).passes());
        as_golden += usize::from(s.want.selected == s.case.selected());
    }
    assert_eq!(ROWS, TILES.iter().sum::<usize>());
    assert_eq!(unquantised, 2, "cases that need the activation quantiser");
    assert_eq!(
        as_golden, 2,
        "cases that select what the golden does under it"
    );
}

#[cfg(feature = "rocm")]
#[path = "glm53_sparse/device.rs"]
mod device;
