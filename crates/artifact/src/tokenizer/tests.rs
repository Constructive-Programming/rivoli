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
    let turn = tools_system_turn(&tools);
    assert!(
        turn.contains("\n<tools>\n{\"name\": \"read\"}\n</tools>\n"),
        "{turn}"
    );
    assert!(
        !turn.contains("strict") && !turn.contains("defer_loading"),
        "{turn}"
    );
}

/// A missing `eos_token_id` is `Ok(vec![])` and an unreadable file is an `Err` — the
/// 2026-08-13 split this function's doc argues for, which only a test can hold apart
/// (both spellings reach `Tokenizer::load` as "no stop tokens" and diverge only here).
#[test]
fn a_missing_eos_key_is_empty_and_an_absent_file_is_an_error() {
    // Salted by pid, and created FRESH: a fixed path poisons every later run if an
    // assertion panics after the first write, and this machine runs several test
    // trees concurrently against one /tmp (review 2026-08-16).
    let dir = std::env::temp_dir().join(format!("rivoli-tok-eos-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_str().unwrap();
    assert!(eos_token_ids(d).is_err(), "no generation_config.json yet");

    let p = dir.join("generation_config.json");
    std::fs::write(&p, br#"{"pad_token_id": 1}"#).unwrap();
    assert_eq!(eos_token_ids(d).unwrap(), Vec::<u32>::new());

    // A bare int and an array are both the artifact's own spelling of the same fact.
    std::fs::write(&p, br#"{"eos_token_id": 7}"#).unwrap();
    assert_eq!(eos_token_ids(d).unwrap(), vec![7]);
    std::fs::write(&p, br#"{"eos_token_id": [7, 9]}"#).unwrap();
    assert_eq!(eos_token_ids(d).unwrap(), vec![7, 9]);

    std::fs::write(&p, b"not json").unwrap();
    assert!(eos_token_ids(d).is_err(), "unreadable content is an Err");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Both `eos_token` spellings, and the two outcomes that must stay distinct: absent is "no
/// stop tokens", a name the vocabulary lacks is an error.
#[test]
fn tokenizer_config_eos_resolves_both_spellings_and_refuses_an_unknown_name() {
    let dir = std::env::temp_dir().join(format!("rivoli-tok-cfg-eos-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("tokenizer_config.json");
    for (cfg, want) in [
        (r#"{"eos_token": "<e>"}"#, Some(vec![1])),
        (r#"{"eos_token": {"content": "<e>"}}"#, Some(vec![1])),
        (r#"{"bos_token": "<b>"}"#, Some(vec![])),
        (r#"{"eos_token": "<nope>"}"#, None),
        (r#"{"eos_token": {"lstrip": false}}"#, None),
    ] {
        std::fs::write(&p, cfg).unwrap();
        let got = tokenizer_config_eos(dir.to_str().unwrap(), |t| (t == "<e>").then_some(1));
        assert_eq!(got.ok(), want, "{cfg}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
