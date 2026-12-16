//! The `<function=…>`/`<parameter=…>` tool-call body both Qwen-family chat encoders render
//! between `<tool_call>` and `</tool_call>`. Shared because it is one grammar: `qwen_encoding`
//! wraps it in one string with the tags, `chatml_segments` emits it as ONE data segment between
//! the two control segments, and the body's bytes are identical in both. The two delimiters'
//! spellings live here too, read by that encoder and by the reply reader `chatml_reply`.

use crate::py_str::str_or_dumps;
use serde_json::Value;

/// `<tool_call>`, the one tool-call delimiter with a control id: the function and parameter
/// tags inside a block are plain text (`encoding_qwen4.py:657-658`).
pub(crate) const TOOL_CALL_OPEN: &str = "<tool_call>";
/// `</tool_call>`.
pub(crate) const TOOL_CALL_CLOSE: &str = "</tool_call>";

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
