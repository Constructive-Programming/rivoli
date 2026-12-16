//! **The vendored Qwen4-35B-A3B CPU anchor goldens (`RIVQ4GLD`): their byte pins, and the one typed
//! read every gate over them goes through.**
//!
//! The writer is `tests/qwen4_moe_anchor_golden.py`; its module doc and
//! `qwen4_moe_anchor_golden_parse.py` specify the container and the metadata this reads. Every
//! record carries one of four reproducibility classes, and the class decides how a later gate may
//! score it: `exact` bit for bit, `ordered_selection` and `selection_mask` by the selected set under
//! the record's measured score gaps, `report` only under a measured tolerance row. That rule is
//! carried by the type: [`ClassedGolden::exact`] refuses every class but `exact`, and
//! [`Record::Report`] holds no tensor at all; the one path to a report record's values through
//! this type is [`RowMap::report`] (`qwen4_moe_report.rs`), which resolves the record's own row through the
//! tolerance pin's role map, refuses any other, and returns the values with the bound they are
//! scored under ([`Scored::score`]).
//!
//! [`ClassedGolden::open`] refuses by `Result`, never by panic, so the defect matrix can name which
//! check spoke. What each check holds, and against what:
//! * the container: `golden.rs`'s Rust reader (written independently of the python parser), no
//!   trailing bytes, and each tensor's element count equal to the product of its own shape (the
//!   Rust reader reads `count` elements and never compares them with the shape);
//! * the `records` table against the payload: the same names in the same file order, each in the
//!   section its dtype belongs to by the layout spec's rule restated here, with the payload's shape;
//! * each class against the payload's values: an ordered selection is integer ids, a report is float
//!   arithmetic, a selection mask is float and two-valued in `{+0, f32::MIN}`, and every `int32`
//!   record's widened values fit back in `i32`;
//! * `selection_gaps` against the table: exactly the selection records are keyed (the accessor's
//!   precondition, a writer-internal consistency, not a fact independent of the writer), a score
//!   source said to be vendored is a float record of the payload, a mask's `derived_from` is an
//!   ordered record whose entry carries the mask's own `source`, `kind`, `unit`, `rows` and
//!   `boundary` (a mask is that selection's set, so it can carry no other), and each ordered
//!   record's ids have the structure its entry describes (`selection_gaps.rs`);
//! * the payload against `payload_sha256`, last, so a defect a structural check names is refused by
//!   that check: what is left for the digest is a value no structural check constrains;
//! * the writer's own figures against the table: `selection.kept`, `record_classes.counts`, and
//!   `selection.dropped.parameter_alias` against the aliases it lists; no metadata key or tensor
//!   name twice (the Rust reader's lookups return the first, Python's `dict` the last); every
//!   `draw_tensors` row of kind `drawn` or `derived`.

#![allow(dead_code)] // the anchor gate and the later kernel/engine gates each use a subset

#[path = "golden_read.rs"]
pub mod golden_read;
#[path = "qwen4_moe_report.rs"]
pub mod report;
#[path = "selection_gaps.rs"]
mod selection_gaps;
#[path = "tolerance.rs"]
pub mod tolerance;

use anyhow::{Context, Result, bail, ensure};
use golden_read::{GoldenSet, fnv1a, lookup, meta_json, names, provenance, read_member};
use rivoli_core::legality::Arch;
use rivoli_oracles::torchdraw::{self, Family};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

// A re-export no consumer reaches through is an unused import in that binary, and with
// `warnings = deny` a compile error: the same argument `qwen_anchor_read.rs` writes for its list.
#[allow(unused_imports)]
pub use golden_read::{Vendored, check_pinned_bytes, object_keys};
#[allow(unused_imports)]
pub use report::{RowMap, Scored};
#[allow(unused_imports)]
pub use selection_gaps::{GapKind, Gaps, Side};

/// **The four vendored goldens**, labelled `{run}-{salt}`: the label is the claim
/// [`run_and_salt`] hands to [`ClassedGolden::provenance`], which holds it to the file's own
/// metadata. Pins copied from the writer's `pins.json` (len, `fnv1a64`) on 2026-12-15; the FNV is
/// recomputed here from the bytes in the tree by `rivoli_core::hash::fnv1a`.
///
/// **When these fail after a deliberate regeneration, update them and say so in the port's
/// `anchor.md`** — and re-run every red proof measured against the old bytes, which a re-vendor
/// invalidates.
pub const GOLDENS: &[Vendored] = &[
    Vendored {
        name: "prefill-qwen4-moe-anchor-1",
        bytes: include_bytes!("../qwen4-moe-anchor-prefill-qwen4-moe-anchor-1.bin"),
        len: 3_101_925,
        fnv: 0x6030_de7e_05a6_3cdc,
    },
    Vendored {
        name: "prefill-qwen4-moe-anchor-2",
        bytes: include_bytes!("../qwen4-moe-anchor-prefill-qwen4-moe-anchor-2.bin"),
        len: 3_101_910,
        fnv: 0xea0f_e8c9_474e_5d83,
    },
    Vendored {
        name: "decode-qwen4-moe-anchor-1",
        bytes: include_bytes!("../qwen4-moe-anchor-decode-qwen4-moe-anchor-1.bin"),
        len: 2_739_821,
        fnv: 0xa4b7_5194_541c_2291,
    },
    Vendored {
        name: "decode-qwen4-moe-anchor-2",
        bytes: include_bytes!("../qwen4-moe-anchor-decode-qwen4-moe-anchor-2.bin"),
        len: 2_739_759,
        fnv: 0x4e43_a214_72c8_c707,
    },
];

/// `(run, salt)` out of a vendored entry's label.
pub fn run_and_salt(v: &Vendored) -> (&'static str, &'static str) {
    v.name
        .split_once('-')
        .unwrap_or_else(|| panic!("{}: a label is `run-salt`", v.name))
}

/// The byte pin held to ANY bytes, so a planted copy is judged by the same two facts
/// [`Vendored::check_bytes`] asserts of the vendored file.
pub fn pin_holds(v: &Vendored, bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() == v.len,
        "{}: length {} is not the pinned {}",
        v.name,
        bytes.len(),
        v.len
    );
    let got = fnv1a(bytes);
    ensure!(
        got == v.fnv,
        "{}: FNV-1a {got:#018x} is not the pinned {:#018x}",
        v.name,
        v.fnv
    );
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecordClass {
    Exact,
    OrderedSelection,
    SelectionMask,
    Report,
}

impl RecordClass {
    pub const ALL: [RecordClass; 4] = [
        RecordClass::Exact,
        RecordClass::OrderedSelection,
        RecordClass::SelectionMask,
        RecordClass::Report,
    ];

    /// The class's spelling in the `records` table and in `record_classes.counts`.
    pub fn name(self) -> &'static str {
        match self {
            RecordClass::Exact => "exact",
            RecordClass::OrderedSelection => "ordered_selection",
            RecordClass::SelectionMask => "selection_mask",
            RecordClass::Report => "report",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|c| c.name() == s)
            .with_context(|| format!("class {s:?} is none of {:?}", Self::ALL.map(Self::name)))
    }

    /// The section the class's values must live in, or `None` when either can (`exact` covers
    /// integer plumbing and float row-gathers alike).
    fn section(self) -> Option<Section> {
        match self {
            RecordClass::OrderedSelection => Some(Section::Int),
            RecordClass::SelectionMask | RecordClass::Report => Some(Section::Float),
            RecordClass::Exact => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Section {
    Float,
    Int,
}

impl Section {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "float" => Section::Float,
            "int" => Section::Int,
            _ => bail!("section {s:?} is neither float nor int"),
        })
    }
}

/// The record's own dtype; an `I32` record sits widened in the int section.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dtype {
    F32,
    I64,
    I32,
}

impl Dtype {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "torch.float32" => Dtype::F32,
            "torch.int64" => Dtype::I64,
            "torch.int32" => Dtype::I32,
            _ => bail!("dtype {s:?} has no section in the container"),
        })
    }

    /// The layout spec's `SECTION_OF_DTYPE`, restated so the table's `section` column is held to
    /// the spec rather than to itself.
    fn section(self) -> Section {
        match self {
            Dtype::F32 => Section::Float,
            Dtype::I64 | Dtype::I32 => Section::Int,
        }
    }
}

pub enum Values<'g> {
    F32(&'g [f32]),
    I64(&'g [i64]),
}

impl Values<'_> {
    fn len(&self) -> usize {
        match self {
            Values::F32(v) => v.len(),
            Values::I64(v) => v.len(),
        }
    }
}

pub struct Tensor<'g> {
    pub dtype: Dtype,
    pub shape: &'g [usize],
    pub values: Values<'g>,
}

/// A record by its class. A report record carries nothing: its values are scoreable only under its
/// own tolerance row, through [`RowMap::report`].
pub enum Record<'g> {
    Exact(Tensor<'g>),
    Ordered(Tensor<'g>, &'g Gaps),
    Mask(Tensor<'g>, &'g Gaps),
    Report,
}

/// One `parameter_alias` the writer dropped: a record that was a drawn parameter squeezed.
pub struct Alias {
    pub record: String,
    pub param: String,
    pub param_shape: Vec<usize>,
    pub record_shape: Vec<usize>,
}

/// One drawn parameter's `draw_tensors` row: what `torchdraw` regenerates and the sha256 torch's
/// bytes had.
pub struct DrawRow {
    pub name: String,
    pub shape: Vec<usize>,
    pub family: Family,
    pub sha256: String,
}

struct Row {
    name: String,
    section: Section,
    dtype: Dtype,
    shape: Vec<usize>,
    class: RecordClass,
}

/// The `records` table's column order, which the row parse indexes by.
const COLUMNS: [&str; 7] = [
    "name",
    "section",
    "dtype",
    "shape",
    "mark",
    "class",
    "stream_exact",
];

pub struct ClassedGolden {
    set: GoldenSet,
    rows: Vec<Row>,
    gaps: BTreeMap<String, Gaps>,
}

impl ClassedGolden {
    /// Reads and holds one golden; every refusal is an `Err` naming the record and the check.
    pub fn open(bytes: &[u8]) -> Result<Self> {
        let set = read_member(Arch::Qwen4Moe, bytes)?;
        unique("metadata key", set.meta.iter().map(|(k, _)| k.as_str()))?;
        hold_draw_kinds(&set)?;
        let rows = rows(&set)?;
        hold_to_payload(&set, &rows)?;
        let gaps = gaps(&set, &rows)?;
        hold_selections(&set, &rows, &gaps)?;
        hold_selection_counts(&set, &rows)?;
        hold_class_counts(&set, &rows)?;
        hold_payload_digest(&set, bytes)?;
        Ok(Self { set, rows, gaps })
    }

    /// The vendored file, which must open.
    pub fn vendored(v: &Vendored) -> Self {
        Self::open(v.bytes).unwrap_or_else(|e| panic!("the vendored {} must open: {e:#}", v.name))
    }

    fn row(&self, name: &str) -> Result<&Row> {
        self.rows
            .iter()
            .find(|r| r.name == name)
            .with_context(|| format!("{name} is not a record of this golden"))
    }

    pub fn record(&self, name: &str) -> Result<Record<'_>> {
        let r = self.row(name)?;
        Ok(match r.class {
            RecordClass::Report => Record::Report,
            RecordClass::Exact => Record::Exact(tensor(&self.set, r)?),
            RecordClass::OrderedSelection => {
                Record::Ordered(tensor(&self.set, r)?, &self.gaps[name])
            }
            RecordClass::SelectionMask => Record::Mask(tensor(&self.set, r)?, &self.gaps[name]),
        })
    }

    /// The bit-exact accessor: refuses every class but `exact`.
    pub fn exact(&self, name: &str) -> Result<Tensor<'_>> {
        match self.record(name)? {
            Record::Exact(t) => Ok(t),
            _ => bail!(
                "{name} is not an exact record: a selection is scored by its set under its gaps, \
                 a report only under a tolerance row"
            ),
        }
    }

    /// A report record's values and shape; every class but `report` refuses. Private: the one path
    /// to them through `ClassedGolden` is [`RowMap::report`], which resolves the record's own row
    /// first. A known gap: nothing checks that the values returned are the named record's, so a
    /// lookup that returned another record of the same row would pass every gate over them.
    fn report_values(&self, name: &str) -> Result<(&[f32], &[usize])> {
        let r = self.row(name)?;
        ensure!(
            r.class == RecordClass::Report,
            "{name} is a {:?} record: only a report record is scored under a tolerance row",
            r.class
        );
        let t = tensor(&self.set, r)?;
        let Values::F32(values) = t.values else {
            bail!("{name}: a report record outside the float section");
        };
        Ok((values, t.shape))
    }

    /// The records of one class, in file order; a census counts these rather than remembering.
    pub fn names_of(&self, class: RecordClass) -> impl Iterator<Item = &str> {
        self.rows
            .iter()
            .filter(move |r| r.class == class)
            .map(|r| r.name.as_str())
    }

    pub fn provenance(&self, salt: &str, pairs: &[(&str, &str)]) {
        provenance(&self.set, salt, pairs);
    }

    pub fn meta_json(&self, key: &str) -> Value {
        meta_json(&self.set, key)
    }

    /// Every `kind: drawn` row of `draw_tensors` (`open` refused any kind but drawn and derived).
    pub fn drawn(&self) -> Result<Vec<DrawRow>> {
        self.meta_json("draw_tensors")
            .as_array()
            .context("draw_tensors is not an array")?
            .iter()
            .filter(|e| e["kind"] == "drawn")
            .map(|e| draw_row(e).with_context(|| e["name"].to_string()))
            .collect()
    }

    /// One drawn parameter, regenerated under this golden's own salt.
    pub fn regenerate(&self, row: &DrawRow) -> Result<Vec<f32>> {
        let salt = self.set.meta_get("salt").context("salt metadata")?;
        Ok(torchdraw::draw(
            salt,
            &row.name,
            row.shape.iter().product(),
            row.family,
        ))
    }

    /// `selection.parameter_aliases`, each refused unless its relation is a squeeze.
    pub fn aliases(&self) -> Result<Vec<Alias>> {
        let sel = self.meta_json("selection");
        sel["parameter_aliases"]
            .as_object()
            .context("selection.parameter_aliases is not an object")?
            .iter()
            .map(|(n, e)| alias(n, e).with_context(|| n.clone()))
            .collect()
    }
}

/// sha256 over the values' little-endian bytes, as the writer's `tensor_sha` hashes a tensor.
pub fn sha256_hex(values: &[f32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    sha256_of(&bytes)
}

/// sha256 of a byte string as lowercase hex, the form the anchor and tolerance pins record.
pub fn sha256_of(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The first name `names` repeats, refused: a lookup by name would read only one of the two.
fn unique<'a>(what: &str, mut names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    let twice = names.find(|n| !seen.insert(*n));
    ensure!(twice.is_none(), "{what} {twice:?} appears twice");
    Ok(())
}

/// `payload_sha256` (the writer's digest of every byte after the metadata) against the payload.
fn hold_payload_digest(set: &GoldenSet, bytes: &[u8]) -> Result<()> {
    let meta: usize = set.meta.iter().map(|(k, v)| 16 + k.len() + v.len()).sum();
    let payload = bytes
        .get(16 + meta..)
        .context("the metadata overruns the file")?;
    let got = sha256_of(payload);
    let want = set
        .meta_get("payload_sha256")
        .context("payload_sha256 metadata")?;
    ensure!(
        got == want,
        "payload_sha256 {want} but the payload hashes to {got}"
    );
    Ok(())
}

fn hold_draw_kinds(set: &GoldenSet) -> Result<()> {
    let rows = meta_json(set, "draw_tensors");
    let odd = rows
        .as_array()
        .context("draw_tensors is not an array")?
        .iter()
        .find(|e| e["kind"] != "drawn" && e["kind"] != "derived");
    ensure!(
        odd.is_none(),
        "draw_tensors row {} has kind {}, neither drawn nor derived",
        odd.map_or(Value::Null, |e| e["name"].clone()),
        odd.map_or(Value::Null, |e| e["kind"].clone())
    );
    Ok(())
}

/// `selection.kept` against the table, and `selection.dropped.parameter_alias` against the aliases
/// `selection` lists.
fn hold_selection_counts(set: &GoldenSet, rows: &[Row]) -> Result<()> {
    let sel = meta_json(set, "selection");
    let kept = &sel["kept"];
    ensure!(
        kept.as_u64() == Some(rows.len() as u64),
        "selection.kept {kept} but the table lists {} records",
        rows.len()
    );
    let listed = sel["parameter_aliases"].as_object().map_or(0, |m| m.len());
    let dropped = &sel["dropped"]["parameter_alias"];
    ensure!(
        dropped.as_u64() == Some(listed as u64),
        "selection.dropped.parameter_alias {dropped} but {listed} aliases are listed"
    );
    Ok(())
}

/// `record_classes.counts` against the table's own census.
fn hold_class_counts(set: &GoldenSet, rows: &[Row]) -> Result<()> {
    let table = meta_json(set, "record_classes");
    let claimed = table["counts"]
        .as_object()
        .context("record_classes.counts is not an object")?
        .iter()
        .map(|(k, v)| {
            v.as_u64()
                .map(|n| (k.as_str(), n))
                .with_context(|| format!("record_classes.counts.{k} is not a count"))
        })
        .collect::<Result<BTreeMap<&str, u64>>>()?;
    let mut census: BTreeMap<&str, u64> = BTreeMap::new();
    for r in rows {
        *census.entry(r.class.name()).or_insert(0) += 1;
    }
    ensure!(
        claimed == census,
        "record_classes.counts {claimed:?} but the table counts {census:?}"
    );
    Ok(())
}

fn text(v: &Value) -> Result<&str> {
    v.as_str().with_context(|| format!("{v} is not a string"))
}

fn dims(v: &Value) -> Result<Vec<usize>> {
    v.as_array()
        .with_context(|| format!("{v} is not a shape"))?
        .iter()
        .map(|d| d.as_u64().map(|d| d as usize).context("a dim"))
        .collect()
}

fn rows(set: &GoldenSet) -> Result<Vec<Row>> {
    let table = meta_json(set, "records");
    ensure!(
        table["columns"] == serde_json::json!(COLUMNS),
        "records columns {} are not {COLUMNS:?}",
        table["columns"]
    );
    table["rows"]
        .as_array()
        .context("records rows is not an array")?
        .iter()
        .map(row)
        .collect()
}

fn row(r: &Value) -> Result<Row> {
    let name = text(&r[0])?;
    let parsed = || -> Result<Row> {
        Ok(Row {
            name: name.to_owned(),
            section: Section::parse(text(&r[1])?)?,
            dtype: Dtype::parse(text(&r[2])?)?,
            shape: dims(&r[3])?,
            class: RecordClass::parse(text(&r[5])?)?,
        })
    };
    parsed().with_context(|| format!("records row {name}"))
}

fn hold_to_payload(set: &GoldenSet, rows: &[Row]) -> Result<()> {
    let held: Vec<&str> = names(set).collect();
    let listed: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    let first = held.iter().zip(&listed).position(|(a, b)| a != b);
    ensure!(
        held == listed,
        "the payload holds {} tensors and the records table lists {}; first difference at {first:?}",
        held.len(),
        listed.len()
    );
    unique("tensor name", listed.into_iter())?;
    rows.iter()
        .try_for_each(|r| hold_row(set, r).with_context(|| r.name.clone()))
}

fn hold_row(set: &GoldenSet, r: &Row) -> Result<()> {
    ensure!(
        r.dtype.section() == r.section,
        "dtype {:?} belongs in the {:?} section; the table says {:?}",
        r.dtype,
        r.dtype.section(),
        r.section
    );
    let t = tensor(set, r)?;
    let product: usize = t.shape.iter().product();
    ensure!(
        t.values.len() == product,
        "count {} is not the product of its payload shape {:?}",
        t.values.len(),
        t.shape
    );
    ensure!(
        t.shape == r.shape.as_slice(),
        "payload shape {:?}, records shape {:?}",
        t.shape,
        r.shape
    );
    hold_values(r, &t.values)
}

fn tensor<'g>(set: &'g GoldenSet, r: &Row) -> Result<Tensor<'g>> {
    let found = match r.section {
        Section::Float => lookup(&set.floats, &r.name).map(|(s, v)| (s, Values::F32(v))),
        Section::Int => lookup(&set.ints, &r.name).map(|(s, v)| (s, Values::I64(v))),
    };
    let (shape, values) =
        found.with_context(|| format!("not in the {:?} section of the payload", r.section))?;
    Ok(Tensor {
        dtype: r.dtype,
        shape,
        values,
    })
}

fn hold_values(r: &Row, values: &Values) -> Result<()> {
    let section = match values {
        Values::F32(_) => Section::Float,
        Values::I64(_) => Section::Int,
    };
    ensure!(
        r.class.section().is_none_or(|want| want == section),
        "a {:?} record belongs in the {:?} section, not {section:?}",
        r.class,
        r.class.section()
    );
    match values {
        Values::F32(x) if r.class == RecordClass::SelectionMask => two_valued(x),
        Values::I64(x) if r.dtype == Dtype::I32 => fits_i32(x),
        _ => Ok(()),
    }
}

fn two_valued(x: &[f32]) -> Result<()> {
    let masked = f32::MIN.to_bits();
    let odd = x.iter().find(|v| v.to_bits() != 0 && v.to_bits() != masked);
    ensure!(
        odd.is_none(),
        "a selection mask holds {odd:?}, outside {{+0, f32::MIN}}"
    );
    Ok(())
}

fn fits_i32(x: &[i64]) -> Result<()> {
    let odd = x.iter().find(|v| i32::try_from(**v).is_err());
    ensure!(odd.is_none(), "an int32 record holds {odd:?}, outside i32");
    Ok(())
}

fn gaps(set: &GoldenSet, rows: &[Row]) -> Result<BTreeMap<String, Gaps>> {
    let selective: BTreeMap<&str, bool> = rows
        .iter()
        .filter(|r| {
            matches!(
                r.class,
                RecordClass::OrderedSelection | RecordClass::SelectionMask
            )
        })
        .map(|r| (r.name.as_str(), r.class == RecordClass::SelectionMask))
        .collect();
    selection_gaps::parse(&meta_json(set, "selection_gaps"), &selective)
}

fn hold_selections(set: &GoldenSet, rows: &[Row], gaps: &BTreeMap<String, Gaps>) -> Result<()> {
    rows.iter()
        .filter_map(|r| gaps.get(&r.name).map(|g| (r, g)))
        .try_for_each(|(r, g)| {
            hold_selection(set, rows, r, g)
                .and_then(|()| hold_derived(gaps, g))
                .with_context(|| r.name.clone())
        })
}

/// A mask's entry against the entry of the ordered record it is derived from.
fn hold_derived(gaps: &BTreeMap<String, Gaps>, g: &Gaps) -> Result<()> {
    let Some(from) = &g.derived_from else {
        return Ok(());
    };
    let ordered = gaps
        .get(from)
        .with_context(|| format!("derived_from {from} has no selection_gaps entry"))?;
    g.hold_derived(ordered)
}

fn hold_selection(set: &GoldenSet, rows: &[Row], r: &Row, g: &Gaps) -> Result<()> {
    let present = rows
        .iter()
        .any(|s| s.name == g.source && s.section == Section::Float);
    ensure!(
        present == g.source_vendored,
        "score source {} present in the float payload: {present}; selection_gaps says \
         source_vendored: {}",
        g.source,
        g.source_vendored
    );
    if let Some(from) = &g.derived_from {
        let ordered = rows
            .iter()
            .any(|s| &s.name == from && s.class == RecordClass::OrderedSelection);
        ensure!(
            ordered,
            "derived_from {from} is not an ordered record of this golden"
        );
    }
    match tensor(set, r)? {
        Tensor {
            values: Values::I64(ids),
            shape,
            ..
        } if r.class == RecordClass::OrderedSelection => {
            g.hold_ids(ids, shape.last().copied().unwrap_or(1))
        }
        _ => Ok(()),
    }
}

fn family(s: &str) -> Result<Family> {
    Ok(match s {
        "projection" => Family::Projection,
        "norm" => Family::Norm,
        "centered_norm" => Family::CenteredNorm,
        "dt_bias" => Family::DecayBias,
        "a_log" => Family::DecayLogRate,
        "router" => Family::Router,
        _ => bail!("draw family {s:?} has no torchdraw bounds row"),
    })
}

fn draw_row(e: &Value) -> Result<DrawRow> {
    Ok(DrawRow {
        name: text(&e["name"])?.to_owned(),
        shape: dims(&e["shape"])?,
        family: family(text(&e["family"])?)?,
        sha256: text(&e["sha256"])?.to_owned(),
    })
}

fn alias(record: &str, e: &Value) -> Result<Alias> {
    ensure!(
        e["relation"] == "squeeze",
        "relation {} is not a squeeze",
        e["relation"]
    );
    Ok(Alias {
        record: record.to_owned(),
        param: text(&e["param"])?.to_owned(),
        param_shape: dims(&e["param_shape"])?,
        record_shape: dims(&e["record_shape"])?,
    })
}
