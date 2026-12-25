// Crate-wide `unwrap`/`expect` are `deny`; a firing one IS the report.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::*;
use serde_json::json;

/// The tool markup helpers need NO artifact — they are pure string production — so they
/// are gated here rather than in `tests/glm_chat_parity.rs`, which skips without the
/// 19.3 MB vocab. Ported ahead of their only caller (M6's serve piece), and an item with
/// no caller and no gate is exactly the shape that rots between milestones.
#[test]
fn a_string_argument_is_raw_and_everything_else_is_python_spaced_json() {
    let args = json!({ "path": "/tmp/x", "depth": 2, "flags": ["a", "b"] });
    assert_eq!(
        tool_call_markup("read", &args),
        "<tool_call>read\
         <arg_key>path</arg_key><arg_value>/tmp/x</arg_value>\
         <arg_key>depth</arg_key><arg_value>2</arg_value>\
         <arg_key>flags</arg_key><arg_value>[\"a\", \"b\"]</arg_value>\
         </tool_call>"
    );
    // The string argument arrived UNQUOTED and the array with `", "` between elements.
    // `serde_json`'s compact form would have written `["a","b"]`, which tokenizes
    // differently from what the model was trained on — the whole reason `PythonSpacing`
    // exists. Both halves of that claim are in the one expectation above.
    assert_eq!(
        tool_response_markup("42"),
        "<tool_response>42</tool_response>"
    );
}

/// `json.dumps`'s separators, stated once against a nested value so a formatter hook
/// that got only arrays right (or only objects) cannot pass.
#[test]
fn python_json_spaces_both_separators() {
    assert_eq!(
        python_json(&json!({ "a": [1, 2], "b": { "c": null } })),
        "{\"a\": [1, 2], \"b\": {\"c\": null}}"
    );
}

/// The `# Tools` turn drops `defer_loading` and `strict` per the template's own macro,
/// unwraps the OpenAI `{"type","function":{…}}` envelope, and puts each schema on its
/// own line. A tool declaration that leaked either dropped key would be text the model
/// never saw in training.
#[test]
fn the_tools_turn_unwraps_the_envelope_and_drops_the_two_keys() {
    let tools = json!([{
        "type": "function",
        "function": { "name": "read", "strict": true, "defer_loading": false }
    }]);
    let functions = tools.as_array().into_iter().flatten();
    let turn = tools_system_turn(functions.map(|t| &t["function"]));
    assert!(
        turn.contains("\n<tools>\n{\"name\": \"read\"}\n</tools>\n"),
        "{turn}"
    );
    assert!(
        !turn.contains("strict") && !turn.contains("defer_loading"),
        "{turn}"
    );
}
