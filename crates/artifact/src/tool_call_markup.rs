//! Tool-call markup shared by the encoders and the reply readers: the `<tool_call>` delimiters,
//! GLM's `<arg_key>`/`<arg_value>` pairs with the reader of one delimited pair, and the
//! `<function=…>`/`<parameter=…>` body both Qwen-family chat encoders render between
//! `<tool_call>` and `</tool_call>`. That body is one grammar: `qwen_encoding` wraps it in one
//! string with the tags, `chatml_segments` emits it as ONE data segment between the two control
//! segments, and the body's bytes are identical in both.

use crate::py_str::str_or_dumps;
use serde_json::Value;

/// `<tool_call>`, the one tool-call delimiter with a control id: the function and parameter
/// tags inside a block are plain text (`encoding_qwen4.py:657-658`).
pub(crate) const TOOL_CALL_OPEN: &str = "<tool_call>";
/// `</tool_call>`.
pub(crate) const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// One paired delimiter. A named pair rather than two loose strings, which a transposition
/// would swap silently.
#[derive(Clone, Copy)]
pub struct Tag {
    pub open: &'static str,
    pub close: &'static str,
}

impl Tag {
    /// The first `open`…`close` pair of `text`: what precedes it, its inside, what follows.
    pub fn take(self, text: &str) -> Option<(&str, &str, &str)> {
        let (before, opened) = text.split_once(self.open)?;
        let (inside, after) = opened.split_once(self.close)?;
        Some((before, inside, after))
    }
}

/// A whole call block.
pub const TOOL_CALL: Tag = Tag {
    open: TOOL_CALL_OPEN,
    close: TOOL_CALL_CLOSE,
};
/// One argument's name in GLM's call syntax.
pub const ARG_KEY: Tag = Tag {
    open: "<arg_key>",
    close: "</arg_key>",
};
/// One argument's value in GLM's call syntax.
pub const ARG_VALUE: Tag = Tag {
    open: "<arg_value>",
    close: "</arg_value>",
};

/// `<function=NAME>\n`, then `<parameter=KEY>\nVALUE\n</parameter>\n` per pair in order, then
/// `</function>\n`. A string value is written raw and anything else `json.dumps`'d
/// ([`str_or_dumps`]).
pub(crate) fn function_block<'v>(
    name: &str,
    pairs: impl IntoIterator<Item = (&'v str, &'v Value)>,
) -> String {
    let mut s = format!("<function={name}>\n");
    for (key, value) in pairs {
        s.push_str(&format!(
            "<parameter={key}>\n{}\n</parameter>\n",
            str_or_dumps(value)
        ));
    }
    s.push_str("</function>\n");
    s
}
