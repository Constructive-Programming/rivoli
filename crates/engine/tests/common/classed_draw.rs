//! **The classed goldens as the kernel suites read them**: Qwen4-35B-A3B's vendored CPU anchor,
//! whose head ratios are not the sibling's, each record scored under its own measured tolerance.
//!
//! A child of `kernel_qwen_harness.rs`, not of `common/mod.rs`: it needs that file's [`Bar`] and
//! must compile deviceless. The byte pins, the container's checks and the tolerance table belong
//! to the oracle crate's tests and are included from there.
//!
//! [`ClassedDraw`] takes a record name and never an operator name. The row comes from the record,
//! so a suite cannot score under another operator's row or under the sibling's table, and a run, a
//! population, a record or a parameter that is not there panics.

use super::{Bar, anchor, rope_theta_in};
use reader::{Record, RecordClass, RowMap, Scored, Values};
use serde_json::Value;

#[path = "../../../oracles/tests/common/qwen4_moe_anchor_read.rs"]
pub mod reader;

/// The measurement behind the `QWEN4_MOE` rows, read here for its map from a record's site to the
/// row that prices it.
const PIN: &str = include_str!("../../../oracles/tests/qwen4-moe-anchor-tolerance.json");

/// One golden, with the tolerance row of each of its records.
pub struct ClassedDraw {
    pub label: &'static str,
    golden: reader::ClassedGolden,
    rows: RowMap,
    cfg: Value,
}

/// Both weight draws of `run`, `"decode"` or `"prefill"`.
pub fn draws(run: &str) -> Vec<ClassedDraw> {
    let found: Vec<ClassedDraw> = reader::GOLDENS
        .iter()
        .filter(|v| reader::run_and_salt(v).0 == run)
        .map(ClassedDraw::of)
        .collect();
    assert_eq!(found.len(), 2, "{run}: one golden of each weight draw");
    found
}

impl ClassedDraw {
    fn of(v: &'static reader::Vendored) -> Self {
        let golden = reader::ClassedGolden::vendored(v);
        let pin: Value = serde_json::from_str(PIN).expect("the tolerance pin is JSON");
        Self {
            label: v.name,
            cfg: golden.meta_json("tiny_config"),
            rows: RowMap::from_pin(&pin).expect("the pin's role map"),
            golden,
        }
    }

    /// A config field the reference read, as `usize`.
    pub fn c(&self, key: &str) -> usize {
        anchor::field(&self.cfg, key)
    }

    pub fn rope_theta(&self) -> f64 {
        rope_theta_in(&self.cfg)
    }

    /// The leading dims of one head that the rope turns.
    pub fn rotary_width(&self) -> usize {
        let share = self.cfg["rope_parameters"]["partial_rotary_factor"].as_f64();
        (self.c("head_dim") as f64 * share.expect("partial_rotary_factor")) as usize
    }

    /// The token position of each decode call: call `n`'s records end in `#n`.
    pub fn decode_positions(&self) -> std::ops::Range<usize> {
        let capture = self.golden.meta_json("capture");
        let ids = capture["ids"].as_array().expect("the captured ids");
        anchor::field(&capture, "prefix")..ids.len()
    }

    /// `(prefix, call)` of every record named `{prefix}{part}#{call}`.
    pub fn sites(&self, part: &str) -> Vec<(&str, usize)> {
        let tail = format!("{part}#");
        let found: Vec<(&str, usize)> = RecordClass::ALL
            .into_iter()
            .flat_map(|class| self.golden.names_of(class))
            .filter_map(|name| name.split_once(tail.as_str()))
            .map(|(prefix, call)| (prefix, call.parse().expect("a call index")))
            .collect();
        assert!(!found.is_empty(), "{}: no {part} record", self.label);
        found
    }

    /// One float record's values, holding the element count the fixture reshapes by.
    pub fn flat(&self, name: &str, n: usize) -> Vec<f32> {
        let values = self.values(name);
        assert_eq!(values.len(), n, "{}: {name}'s element count", self.label);
        values.to_vec()
    }

    fn values(&self, name: &str) -> &[f32] {
        let record = self
            .golden
            .record(name)
            .unwrap_or_else(|e| panic!("{}: {e:#}", self.label));
        let (Record::Exact(t) | Record::Mask(t, _) | Record::Ordered(t, _)) = record else {
            return self.scored(name).values();
        };
        match t.values {
            Values::F32(v) => v,
            Values::I64(_) => panic!("{}: {name} holds ids, not floats", self.label),
        }
    }

    /// One drawn parameter by its checkpoint name: the goldens carry no weight, so it is
    /// regenerated and held to the sha256 the capture recorded.
    pub fn param(&self, name: &str, n: usize) -> Vec<f32> {
        let drawn = self.golden.drawn().expect("the golden's draw rows");
        let row = drawn
            .iter()
            .find(|r| r.name == name)
            .unwrap_or_else(|| panic!("{}: {name} is not a drawn parameter", self.label));
        let values = self.golden.regenerate(row).expect("the golden's salt");
        assert_eq!(reader::sha256_hex(&values), row.sha256, "{name}: sha256");
        assert_eq!(values.len(), n, "{}: {name}'s element count", self.label);
        values
    }

    /// A report record under its own row.
    fn scored(&self, name: &str) -> Scored<'_> {
        let own = self
            .rows
            .row_of(name)
            .unwrap_or_else(|e| panic!("{}: {e:#}", self.label));
        let row = reader::tolerance::QWEN4_MOE
            .iter()
            .find(|t| t.operator == own)
            .unwrap_or_else(|| panic!("{name}: the QWEN4_MOE table has no row {own}"));
        self.rows
            .report(&self.golden, name, row)
            .unwrap_or_else(|e| panic!("{}: {e:#}", self.label))
    }

    /// The bar of `record`'s own row, at the `worst` the calling fixture measures.
    pub fn bar(&self, record: &str, worst: f32) -> Bar {
        Bar {
            tol: self.scored(record).bound() as f32,
            worst,
        }
    }

    /// Hold `got` to `record` under [`Self::bar`].
    pub fn hold(&self, record: &str, got: &[f32], worst: f32) {
        let want = self.scored(record).values();
        self.bar(record, worst)
            .site(self.label)
            .hold(record, got, want);
    }
}

// ── this reader's own claims ────────────────────────────────────────────────────────────────

const MEMBER_CONFIG: &str =
    include_str!("../../../../docs/measurement/qwen4-35b-a3b-reference/config.json");

/// `[value heads per key head, query heads per KV head]`.
fn head_ratios(cfg: &Value) -> [usize; 2] {
    [
        ("linear_num_value_heads", "linear_num_key_heads"),
        ("num_attention_heads", "num_key_value_heads"),
    ]
    .map(|(heads, shared)| anchor::field(cfg, heads) / anchor::field(cfg, shared))
}

/// [`head_ratios`] of a vendored checkpoint config.
fn real_ratios(config: &str) -> [usize; 2] {
    let cfg: Value = serde_json::from_str(config).expect("a vendored config is JSON");
    head_ratios(&cfg["text_config"])
}

/// The tiny goldens stand for the member only while they share its head ratios, and show what the
/// sibling's cannot only while the sibling's differ.
#[test]
fn the_classed_goldens_carry_the_members_head_ratios() {
    let member = real_ratios(MEMBER_CONFIG);
    let sibling = real_ratios(anchor::REAL_CONFIG);
    for d in ["decode", "prefill"].into_iter().flat_map(draws) {
        let tiny = head_ratios(&d.cfg);
        assert_eq!(tiny, member, "{}: the member's ratios", d.label);
        assert!(
            tiny.iter().zip(&sibling).all(|(t, s)| t != s),
            "{}: {tiny:?} shares a ratio with the sibling's {sibling:?}",
            d.label
        );
    }
}

#[test]
#[should_panic(expected = "is not a record of this golden")]
fn an_absent_record_is_refused() {
    // The sibling's name for the rule's output.
    draws("decode")[0].flat("model.layers.0.linear_attn.gated_delta_rule.out.o", 120);
}

#[test]
#[should_panic(expected = "no .self_attn.absent record")]
fn an_empty_population_is_refused() {
    draws("decode")[0].sites(".self_attn.absent");
}

#[test]
#[should_panic(expected = "absent: one golden of each weight draw")]
fn an_absent_run_is_refused() {
    draws("absent");
}
