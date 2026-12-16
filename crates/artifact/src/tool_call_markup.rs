//! The `<function=…>`/`<parameter=…>` tool-call body both Qwen-family chat encoders render
//! between `<tool_call>` and `</tool_call>`. Shared because it is one grammar: `qwen_encoding`
//! wraps it in one string with the tags, `chatml_segments` emits it as ONE data segment between
//! the two control segments, and the body's bytes are identical in both.

use crate::py_str::str_or_dumps;
use serde_json::Value;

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
