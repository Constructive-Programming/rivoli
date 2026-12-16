//! **A Qwen4-MoE report record scored under its own tolerance row, and only that row.**
//!
//! A child of `qwen4_moe_anchor_read.rs` (included there with `#[path]`), so it reads the parent's
//! private `ClassedGolden::report_values` and is the one path to a report record's values through
//! `ClassedGolden` (`golden_read`'s raw reader is public too and reaches the same bytes unclassed).
//! Which row a record belongs to is not the caller's to say: [`RowMap`] resolves it from the
//! record's name through the tolerance pin's role map (`roles`, written by
//! `qwen4_moe_anchor_floors.py`), and [`RowMap::report`] refuses a row that is not the record's own.
//! The site and role rules here are a second statement of the script's, not the same code: the
//! script's `layers\.\d+` is looser than the segment rule below, and the two are held equal on the
//! vendored names by the tolerance test's per-row count check, not by construction.
//! A [`Scored`] is built only here: its fields are private, so no caller can widen its bound.

use super::ClassedGolden;
use super::tolerance::{Policy, Tol};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

/// A report record's golden values and the bound a candidate is held within.
pub struct Scored<'g> {
    values: &'g [f32],
    shape: &'g [usize],
    bound: f64,
}

impl<'g> Scored<'g> {
    pub fn values(&self) -> &'g [f32] {
        self.values
    }

    pub fn shape(&self) -> &'g [usize] {
        self.shape
    }

    pub fn bound(&self) -> f64 {
        self.bound
    }

    /// `max |got - want| / max |want|` in f64, the measure the tolerance rows were taken in (the
    /// floors script's `rel`, the sibling's `_score`), and stricter than that script in three places
    /// a kernel can reach and the measurement cannot: a non-finite `got` beside a finite golden value
    /// scores infinity (the script drops the pair; a NaN dropped by the max would read as
    /// agreement), an all-zero golden is held exactly (the script floors the scale at 1e-30), and an
    /// empty record is refused (the script scores it 0, which would admit anything).
    pub fn score(&self, got: &[f32]) -> Result<f64> {
        ensure!(!self.values.is_empty(), "an empty record: nothing to score");
        ensure!(
            got.len() == self.values.len(),
            "{} values against a golden of {}",
            got.len(),
            self.values.len()
        );
        ensure!(
            self.values.iter().all(|w| w.is_finite()),
            "the golden side holds a non-finite value"
        );
        if got.iter().any(|g| !g.is_finite()) {
            return Ok(f64::INFINITY);
        }
        let scale = self
            .values
            .iter()
            .fold(0.0f64, |m, w| m.max(f64::from(*w).abs()));
        let diff = got.iter().zip(self.values).fold(0.0f64, |m, (g, w)| {
            m.max((f64::from(*g) - f64::from(*w)).abs())
        });
        // An all-zero golden has no scale to be relative to, so it is held exactly: any nonzero
        // value is infinitely far (the tolerance test pins how many such records there are).
        if scale == 0.0 {
            return Ok(if diff == 0.0 { 0.0 } else { f64::INFINITY });
        }
        Ok(diff / scale)
    }

    /// Whether `got` is inside the bound.
    pub fn admits(&self, got: &[f32]) -> Result<bool> {
        Ok(self.score(got)? <= self.bound)
    }
}

/// A record's site: its name up to the first `.in` / `.out` part segment (the script's `PART`).
pub fn site_of(name: &str) -> Result<&str> {
    let at = [".in.", ".in#", ".out.", ".out#"]
        .iter()
        .filter_map(|p| name.find(p))
        .min()
        .with_context(|| format!("{name}: no .in/.out part"))?;
    Ok(&name[..at])
}

/// The site with each `layers.<n>` written `layers.*` (the script's `role_of`).
pub fn role_of(site: &str) -> String {
    let parts: Vec<&str> = site.split('.').collect();
    let layer_index = |i: usize, p: &str| {
        i > 0 && parts[i - 1] == "layers" && !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit())
    };
    let roled: Vec<&str> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| if layer_index(i, p) { "*" } else { p })
        .collect();
    roled.join(".")
}

/// The tolerance pin's role map: each role (a site with its layer index starred) to its row.
pub struct RowMap {
    roles: BTreeMap<String, String>,
}

impl RowMap {
    /// The pin's `roles` object, every value a row name.
    pub fn from_pin(pin: &Value) -> Result<Self> {
        let roles = pin["roles"]
            .as_object()
            .context("the pin's roles is not an object")?
            .iter()
            .map(|(role, row)| {
                let row = row.as_str().with_context(|| format!("role {role}'s row"))?;
                Ok((role.clone(), row.to_owned()))
            })
            .collect::<Result<_>>()?;
        Ok(Self { roles })
    }

    /// The role a record's name files under.
    pub fn role(&self, name: &str) -> Result<String> {
        Ok(role_of(site_of(name)?))
    }

    /// The row a record belongs to.
    pub fn row_of(&self, name: &str) -> Result<&str> {
        let role = self.role(name)?;
        self.roles
            .get(&role)
            .map(String::as_str)
            .with_context(|| format!("{name}: role {role} has no row in the pin"))
    }

    /// A report record's values under `row`, which must be the record's own: `Rel(t)` scores within
    /// `t`, `ExactOnly` within 0. Every class but `report` refuses, and so does another row.
    pub fn report<'g>(&self, g: &'g ClassedGolden, name: &str, row: &Tol) -> Result<Scored<'g>> {
        let (values, shape) = g.report_values(name)?;
        let own = self.row_of(name)?;
        ensure!(
            own == row.operator,
            "{name} belongs to row {own}, not {}",
            row.operator
        );
        let bound = match row.policy {
            Policy::Rel(t) => f64::from(t),
            Policy::ExactOnly => 0.0,
        };
        Ok(Scored {
            values,
            shape,
            bound,
        })
    }
}

/// The empty-record refusal, here because a [`Scored`] is built only in this module and no
/// vendored report record is empty, so the refusal is reachable only from a value built here. The
/// module is included into every binary that includes the reader, so this runs once in each.
#[test]
fn an_empty_record_is_refused() {
    let empty = Scored {
        values: &[],
        shape: &[0],
        bound: 1.0,
    };
    let got = empty.score(&[]).map_err(|e| e.to_string());
    assert_eq!(got, Err(String::from("an empty record: nothing to score")));
}
