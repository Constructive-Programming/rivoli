//! Python string semantics two encoders reproduce: `qwen_encoding` (Jinja's `|trim` is
//! `str.strip()`, and its argument filter is "a string raw, else `tojson`") and
//! `chatml_segments` (`encoding_qwen4.py` calls `strip`, `lstrip` and `rstrip` directly, and its
//! `_as_text` is the same string-or-`json.dumps` rule).
//!
//! **Python's whitespace is not Rust's.** `str.isspace()` is Rust's `White_Space` plus four
//! codepoints, U+001C–U+001F (the ASCII file/group/record/unit separators), which satisfy it
//! because their bidirectional class is `B`/`S` and which Unicode's property leaves out.
//! Everything else agrees, NBSP and the ideographic space included. Measured against CPython
//! 3.14.6 by `qwen_template_driver.py`'s `whitespace_trim` case, which puts all four in a user
//! turn so the reference's own answer is what this is scored against. It matters at every
//! content site the template trims (all four `render_content` call sites plus
//! `reasoning_content`): a port using `str::trim` diverges on any content with a trailing
//! separator.

use crate::tokenizer::python_json;
use serde_json::Value;

fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.lstrip()`.
pub(crate) fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

/// `str.rstrip()`.
pub(crate) fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// A string verbatim, anything else `json.dumps(v, ensure_ascii=False)`: `_as_text` in
/// `encoding_qwen4.py`, and the Qwen template's `v | string if v is string else v | tojson`
/// (filters bind tighter than the inline `if`). A port that quoted strings would put `"Oslo"`
/// where the model was trained on `Oslo`.
pub(crate) fn str_or_dumps(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => python_json(other),
    }
}
