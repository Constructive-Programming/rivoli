//! The numbers `json.dumps` and this crate's `python_json` write alike, and the rule that
//! refuses the rest by name.
//!
//! **The rule.** An integer that `serde_json` holds as `i64` or `u64` passes: both write its
//! decimal digits. A float passes when it is finite, is not negative zero, is zero or has
//! magnitude at least `1e-4`, and has magnitude below 2^53. Everything else refuses.
//!
//! **Why those bounds.** Python's `repr(float)` switches to exponent form below `1e-4`
//! (`1e-05`), where `python_json` writes `0.00001` or `1e-7` — the measured table in
//! `v4_encoding`'s header. From 2^53 up every `f64` is integral, and two hazards live there: the
//! exponent-form switch at `1e16`, and an integer literal past `u64` that `serde_json` (no
//! `arbitrary_precision`) has rounded where Python kept every digit; one bound covers both
//! without measuring the format in between. Negative zero: `serde_json` parses the integer
//! literal `-0` as the float `-0.0`, which Python's `json.loads` keeps as the int `0`; a parsed
//! value cannot say which literal it came from, so the float literal `-0.0` (which both would
//! write as `-0.0`) refuses too.
//!
//! **Why the float in between is the same float.** This crate enables `serde_json`'s
//! `float_roundtrip`, so a decimal literal parses to the correctly rounded `f64`, which is
//! what CPython's `float()` produces. Without it `serde_json` rounds long literals
//! approximately (`0.15838287025480557` came back as `...555`), so this holds for a raw JSON
//! string this module parses (tool arguments) and for a `Value` any caller in the same build
//! parsed: features unify across the build, so no parser of a `Value` here lacks it. Writing:
//! `ryu` and CPython's `repr` both emit the shortest digit string that parses back to the same
//! `f64`, and inside the bounds both write it in positional notation.
//!
//! **Unproven here.** That `float_roundtrip` rounds correctly on every input, and that `ryu`
//! and CPython's `repr` pick the same digits whenever two shortest strings round-trip, are the
//! libraries' claims; the test rows pin instances, not the property. A `Value` built by a
//! parser outside `serde_json` carries whatever `f64` that parser chose.

use anyhow::{Result, bail};
use serde_json::{Number, Value};

/// 2^53, where an `f64` stops holding every integer.
const EXACT_INTEGER_LIMIT: f64 = 9_007_199_254_740_992.0;

/// Below this Python's float repr is exponent form.
const REPR_EXPONENT_BELOW: f64 = 1e-4;

/// Refuse `v` if any number inside it falls outside the rule above.
pub(super) fn require_python_repr(v: &Value) -> Result<()> {
    match v {
        Value::Number(n) => require_number(n),
        Value::Array(items) => items.iter().try_for_each(require_python_repr),
        Value::Object(m) => m.values().try_for_each(require_python_repr),
        _ => Ok(()),
    }
}

fn require_number(n: &Number) -> Result<()> {
    // Held as `i64` or `u64`: both renderings write its decimal digits.
    if n.is_i64() || n.is_u64() {
        return Ok(());
    }
    let x = n.as_f64().unwrap_or(f64::NAN);
    // Positive zero by bits, so `-0.0` refuses; NaN and the infinities are outside the range.
    if x.to_bits() == 0 || (REPR_EXPONENT_BELOW..EXACT_INTEGER_LIMIT).contains(&x.abs()) {
        return Ok(());
    }
    bail!("refused number {n}: its json.dumps rendering is not reproduced here");
}
