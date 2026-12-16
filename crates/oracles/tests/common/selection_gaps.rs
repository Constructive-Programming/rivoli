//! **`selection_gaps`, typed and held**: one entry per selection record of a classed golden, and the
//! structural facts an ordered record's ids must have for those entries to describe them.
//!
//! A child of `qwen4_moe_anchor_read.rs` (included there with `#[path]`), so it reads the parent's
//! private `text` helper rather than restating it. What it holds:
//! * every number a gate may read: `pairs == 0` exactly when its minimum is null, and a minimum is a
//!   positive gap (the writer's `_gap` refuses ties and inversions, class.py `_gap`);
//! * presence by class and kind: `selected` and `tail_columns` only on ordered records,
//!   `derived_from` only on masks, `tail_columns` and `min_rel` exactly on `groups`;
//! * a mask's `source`, `kind`, `unit`, `rows` and `boundary` equal to its `derived_from` entry's
//!   ([`Gaps::hold_derived`], called by the parent once every entry is parsed);
//! * against the payload ([`Gaps::hold_ids`]): `rows` is the number of rows of the ids' last axis,
//!   and a grouped selection's columns are `width - tail_columns` group columns (blocks of
//!   `tail_columns + 1` consecutive KV indices, the -1 padding a suffix of whole blocks) followed by
//!   `tail_columns` columns of the unfinished group's ranks (a run from a group boundary, -1 after).

use super::text;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Debug;

/// How an ordered record's ids map onto its score source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GapKind {
    /// Ids index the source's last axis directly (a router's top-k over its logits).
    Logits,
    /// Ids are whole groups expanded to consecutive KV indices, then tail columns
    /// ([`Gaps::tail_columns`]).
    Groups,
}

/// One side of an entry: how many adjacent pairs were measured and their minimum gaps.
#[derive(PartialEq, Debug)]
pub struct Side {
    pub pairs: usize,
    /// `None` exactly when `pairs == 0`.
    pub min_abs: Option<f64>,
    /// `(a - b) / max(|a|, |b|)` over the same pairs: `groups` only, `None` exactly when `pairs == 0`.
    pub min_rel: Option<f64>,
}

/// One selection record's measured score gaps (the units are the record's own, `unit`).
pub struct Gaps {
    /// The score record the selection was taken over.
    pub source: String,
    pub source_vendored: bool,
    pub unit: String,
    pub kind: GapKind,
    /// Rows of the selection's last axis (for a mask, of the selection it derives from).
    pub rows: usize,
    /// The last selected score minus the best unselected one. `boundary.min_abs == None` means
    /// nothing was left unselected: no swap at the boundary is possible in this call.
    pub boundary: Side,
    /// Adjacent selected pairs; `None` for a mask, which is a set.
    pub selected: Option<Side>,
    /// An ordered `groups` record's trailing plumbing-exact columns (`group_size - 1`): score the
    /// first `width - tail_columns` columns as a selection and the rest bit for bit. `None`
    /// otherwise.
    pub tail_columns: Option<usize>,
    /// A mask's ordered record, which it is rebuilt from bit for bit; `None` for an ordered record.
    pub derived_from: Option<String>,
}

/// Every entry of `table` (`selection_gaps`), whose keys must be exactly `selective`'s; the flag is
/// whether that record is a mask.
pub fn parse(table: &Value, selective: &BTreeMap<&str, bool>) -> Result<BTreeMap<String, Gaps>> {
    let entries = table["records"]
        .as_object()
        .context("selection_gaps.records is not an object")?;
    let beyond: Vec<&String> = entries
        .keys()
        .filter(|k| !selective.contains_key(k.as_str()))
        .take(3)
        .collect();
    let missed: Vec<&&str> = selective
        .keys()
        .filter(|k| !entries.contains_key(**k))
        .take(3)
        .collect();
    ensure!(
        beyond.is_empty() && missed.is_empty(),
        "selection_gaps covers {beyond:?} beyond the selection records and misses {missed:?}"
    );
    entries
        .iter()
        .map(|(n, e)| {
            gap(e, selective[n.as_str()])
                .map(|g| (n.clone(), g))
                .with_context(|| n.clone())
        })
        .collect()
}

fn gap(e: &Value, mask: bool) -> Result<Gaps> {
    let kind = match text(&e["kind"])? {
        "logits" => GapKind::Logits,
        "groups" => GapKind::Groups,
        other => bail!("kind {other:?} is neither logits nor groups"),
    };
    let groups = kind == GapKind::Groups;
    Ok(Gaps {
        source: text(&e["source"])?.to_owned(),
        source_vendored: e["source_vendored"].as_bool().context("source_vendored")?,
        unit: text(&e["unit"])?.to_owned(),
        kind,
        rows: count(&e["rows"]).context("rows")?,
        boundary: side(&e["boundary"], "boundary", groups)?,
        selected: present_when(!mask, &e["selected"], "selected", |v| {
            side(v, "selected", groups)
        })?,
        tail_columns: present_when(!mask && groups, &e["tail_columns"], "tail_columns", count)?,
        derived_from: present_when(mask, &e["derived_from"], "derived_from", |v| {
            text(v).map(str::to_owned)
        })?,
    })
}

/// A key present exactly when `wanted`, read by `read` when it is.
fn present_when<T>(
    wanted: bool,
    v: &Value,
    key: &str,
    read: impl FnOnce(&Value) -> Result<T>,
) -> Result<Option<T>> {
    ensure!(
        v.is_null() != wanted,
        "{key} is {} on this record",
        if wanted { "missing" } else { "present" }
    );
    if wanted { read(v).map(Some) } else { Ok(None) }
}

fn count(v: &Value) -> Result<usize> {
    v.as_u64()
        .map(|n| n as usize)
        .with_context(|| format!("{v} is not a count"))
}

fn side(e: &Value, which: &str, groups: bool) -> Result<Side> {
    let pairs = e["pairs"]
        .as_u64()
        .with_context(|| format!("{which}.pairs"))?;
    let min_abs = measure(e, which, "min_abs", pairs)?;
    let min_rel = if groups {
        measure(e, which, "min_rel", pairs)?
    } else {
        ensure!(e["min_rel"].is_null(), "{which}.min_rel on a logits record");
        None
    };
    Ok(Side {
        pairs: pairs as usize,
        min_abs,
        min_rel,
    })
}

/// One minimum gap, held to its pair count: a minimum over zero pairs does not exist, and a null
/// over counted pairs drops a measured one.
fn measure(e: &Value, which: &str, key: &str, pairs: u64) -> Result<Option<f64>> {
    let raw = &e[key];
    let got = raw.as_f64();
    ensure!(
        got.is_some() || raw.is_null(),
        "{which}.{key} {raw} is neither a number nor null"
    );
    ensure!(
        got.is_none_or(|m| m > 0.0),
        "{which}.{key} {raw} is not a positive gap"
    );
    ensure!(
        (pairs == 0) == got.is_none(),
        "{which}.{key}: {pairs} pairs but {got:?}"
    );
    Ok(got)
}

impl Gaps {
    /// A mask's entry held to `from`, the entry of the ordered record it is rebuilt from: the
    /// writer copies these five fields (`mask_gaps`, class.py), and a mask is that selection's set,
    /// so any other value describes a selection the payload does not hold. Fields compare by `==`;
    /// the first that differs, in the writer's order, is named with both values' `Debug` text.
    pub(super) fn hold_derived(&self, from: &Gaps) -> Result<()> {
        let fields: [(&str, bool, &dyn Debug, &dyn Debug); 5] = [
            (
                "source",
                self.source == from.source,
                &self.source,
                &from.source,
            ),
            ("kind", self.kind == from.kind, &self.kind, &from.kind),
            ("unit", self.unit == from.unit, &self.unit, &from.unit),
            ("rows", self.rows == from.rows, &self.rows, &from.rows),
            (
                "boundary",
                self.boundary == from.boundary,
                &self.boundary,
                &from.boundary,
            ),
        ];
        match fields.iter().find(|(_, same, _, _)| !same) {
            None => Ok(()),
            Some((field, _, mine, theirs)) => {
                let from_name = self.derived_from.as_deref().unwrap_or("?");
                bail!("{field} {mine:?} differs from derived_from {from_name}'s {theirs:?}")
            }
        }
    }

    /// An ordered record's ids (last axis `width`) held to this entry.
    pub(super) fn hold_ids(&self, ids: &[i64], width: usize) -> Result<()> {
        let held = ids.len() / width.max(1);
        ensure!(
            self.rows == held,
            "selection_gaps rows {} but the payload holds {held}",
            self.rows
        );
        self.tail_columns
            .map_or(Ok(()), |tail| hold_groups(ids, width, tail))
    }
}

fn hold_groups(ids: &[i64], width: usize, tail: usize) -> Result<()> {
    let size = tail + 1;
    let budget = width
        .checked_sub(tail)
        .filter(|b| *b > 0 && b % size == 0)
        .with_context(|| {
            format!("width {width} is not whole groups of {size} plus {tail} tail columns")
        })?;
    ids.chunks(width).enumerate().try_for_each(|(i, row)| {
        let (head, rest) = row.split_at(budget);
        hold_group_columns(head, size).with_context(|| format!("row {i}"))?;
        hold_tail(rest, size).with_context(|| format!("row {i}"))
    })
}

/// The head columns: whole expanded groups, then whole -1 blocks.
fn hold_group_columns(head: &[i64], size: usize) -> Result<()> {
    let blocks: Vec<&[i64]> = head.chunks(size).collect();
    let n = blocks.iter().take_while(|b| b[0] != -1).count();
    ensure!(
        blocks[n..].iter().all(|b| b.iter().all(|&x| x == -1)),
        "group columns {head:?}: the -1 padding is not a suffix of whole blocks"
    );
    blocks[..n].iter().try_for_each(|b| hold_group(b, size))
}

fn hold_group(block: &[i64], size: usize) -> Result<()> {
    let size = size as i64;
    let g = block[0].div_euclid(size);
    let ok = block[0] >= 0 && block.iter().zip(g * size..).all(|(&x, w)| x == w);
    ensure!(ok, "ids {block:?} are not one expanded group");
    Ok(())
}

/// The unfinished group's ranks: a run from a group boundary, then -1. That the run starts above
/// every selected group is not held: no plant can redden it on every vendored file (the prefill
/// rows that select groups are not at a fixed offset), so it would be an unproven check.
fn hold_tail(tail: &[i64], size: usize) -> Result<()> {
    let n = tail.iter().take_while(|&&x| x != -1).count();
    ensure!(
        tail[n..].iter().all(|&x| x == -1),
        "tail columns {tail:?}: -1 is not a suffix"
    );
    let Some(&base) = tail[..n].first() else {
        return Ok(());
    };
    let size = size as i64;
    let run = tail[..n].iter().zip(base..).all(|(&x, w)| x == w);
    ensure!(
        base >= 0 && base % size == 0 && run,
        "tail columns {tail:?} are not a run from a group boundary"
    );
    Ok(())
}
