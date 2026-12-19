//! The ENCODER's framing on the paths V4.1's five gold vectors miss: reasoning dropped before the
//! last user turn, tool results merged and reordered, the response-format block, reminders,
//! conversations with no user turn, and the full `## Tools` block. See [`super`] for how the
//! expectations were produced (1214's `encoding.py`, run 2026-12-19) and why this module lives
//! in `src/`.

use super::*;

/// [`calls_conversation`] with reasoning `R` calling `f` (id `c1`) and `g` (id `c2`), followed
/// by `extra`.
fn after_two_calls(extra: Value) -> Value {
    let calls = vec![
        tool_call(Some("c1"), "f", r#"{"x": "1"}"#),
        tool_call(Some("c2"), "g", r#"{"y": "2"}"#),
    ];
    let mut m = calls_conversation("R", calls);
    m.extend(extra.as_array().unwrap().iter().cloned());
    Value::Array(m)
}

/// `drop_thinking` strips reasoning from assistant turns before the last user message — and
/// `<｜Assistant｜>` for those turns closes `</think>` immediately, because there is no reasoning
/// to open it for.
#[test]
fn drop_thinking_strips_earlier_reasoning() {
    let two_turns = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "reasoning_content": "R1", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]);
    assert_eq!(
        ok(&two_turns, &thinking_opts()),
        thinking(
            "S<｜User｜>Hi<｜Assistant｜></think>Hello<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>"
        )
    );
    // Turned off, every turn keeps its reasoning and every prefix opens `<think>`.
    let keep = EncodeOpts {
        drop_thinking: false,
        ..thinking_opts()
    };
    assert_eq!(
        ok(&two_turns, &keep),
        thinking(
            "S<｜User｜>Hi<｜Assistant｜><think>R1</think>Hello<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>"
        )
    );

    // An assistant turn AFTER the last user is a continuation and keeps its reasoning.
    let trailing = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
    ]);
    assert_eq!(
        ok(&trailing, &thinking_opts()),
        thinking("S<｜User｜>U<｜Assistant｜><think>R</think>A<｜end▁of▁sentence｜>")
    );

    // An EMPTY `tools` list is falsy in Python and must NOT disable drop_thinking.
    let empty_tools = json!([
        {"role": "system", "content": "S", "tools": []},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
        {"role": "user", "content": "U2"},
    ]);
    assert_eq!(
        ok(&empty_tools, &thinking_opts()),
        thinking(
            "S<｜User｜>U<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜><think>"
        )
    );
}

/// The thinking-mode prompt of [`after_two_calls`]: the assistant turn opened by `think` (the
/// reasoning kept or dropped), then one user turn holding `user`.
fn two_calls_then(think: &str, user: &str) -> String {
    let calls = [
        ("f", vec![dsml_param("x", Str("1"))]),
        ("g", vec![dsml_param("y", Str("2"))]),
    ];
    thinking(&format!(
        "S{}<｜User｜>{user}<｜Assistant｜><think>",
        calls_prompt("go", think, &calls)
    ))
}

/// Tool results become `<tool_result>` blocks inside a user turn, `\n\n`-joined, and are
/// reordered to match the order the assistant asked for them.
#[test]
fn tool_results_merge_into_the_user_turn() {
    // Results arrive c2-then-c1 and are emitted c1-then-c2. A turn of tool results only does
    // not move the last-user index (difference 4), so `R` survives.
    let out_of_order = after_two_calls(json!([
        {"role": "tool", "tool_call_id": "c2", "content": "SECOND"},
        {"role": "tool", "tool_call_id": "c1", "content": "FIRST"},
    ]));
    assert_eq!(
        ok(&out_of_order, &thinking_opts()),
        two_calls_then(
            "<think>R</think>",
            "<tool_result>FIRST</tool_result>\n\n<tool_result>SECOND</tool_result>"
        )
    );

    // A user message after a tool result joins the SAME turn, `\n\n` between them — and that
    // turn now holds text, so it IS the last user turn and `R` is dropped.
    let then_text = after_two_calls(json!([
        {"role": "tool", "tool_call_id": "c1", "content": "RES"},
        {"role": "user", "content": "and also this"},
    ]));
    assert_eq!(
        ok(&then_text, &thinking_opts()),
        two_calls_then(
            "</think>",
            "<tool_result>RES</tool_result>\n\nand also this"
        )
    );

    // Two plain user messages in a row are one turn.
    let two_users = json!([{"role": "system", "content": "S"}, {"role": "user", "content": "A"},
                           {"role": "user", "content": "B"}]);
    assert_eq!(
        ok(&two_users, &chat_opts()),
        chat("<｜System｜>S<｜User｜>A\n\nB<｜Assistant｜></think>")
    );

    // A tool result with no preceding user turn opens one.
    let orphan = json!([{"role": "system", "content": "S"},
                        {"role": "tool", "tool_call_id": "c", "content": "R"}]);
    assert_eq!(
        ok(&orphan, &thinking_opts()),
        thinking("S<｜User｜><tool_result>R</tool_result><｜Assistant｜><think>")
    );

    // A user turn that already carries a task still ABSORBS a tool result — the reference
    // checks the task only on the text-merging branch, not this one.
    let after_task = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "P", "task": "query"},
        {"role": "tool", "tool_call_id": "c", "content": "R"},
    ]);
    assert_eq!(
        ok(&after_task, &chat_opts()),
        chat("<｜System｜>S<｜User｜>P\n\n<tool_result>R</tool_result><｜query｜>")
    );
}

/// [`calls_conversation`] with no reasoning, calling `f`, `g`, `h`… with the ids in `ids`
/// (`None`: no `id` key), then a tool result per `(id, content)` of `results`.
fn sorted_results(ids: &[Option<&str>], results: &[(&str, &str)]) -> String {
    let calls: Vec<Value> = ids
        .iter()
        .zip(["f", "g", "h"])
        .map(|(id, name)| tool_call(*id, name, "{}"))
        .collect();
    let mut m = calls_conversation("", calls);
    m.extend(
        results
            .iter()
            .map(|(id, c)| json!({"role": "tool", "tool_call_id": id, "content": c})),
    );
    ok(&Value::Array(m), &thinking_opts())
}

/// The sort key is the `enumerate` index over ALL of `tool_calls` (the reference assigns into a
/// dict), not a position in a filtered list. Pinned directly because the differential that once
/// caught a renumbering bug here (review 2026-08-05) is not ported.
#[test]
fn tool_result_order_follows_the_call_index() {
    let head = |names: &[&str]| {
        let invokes: Vec<(&str, Vec<String>)> = names.iter().map(|n| (*n, vec![])).collect();
        format!(
            "S{}<｜User｜>",
            calls_prompt("go", "<think></think>", &invokes)
        )
    };
    // An id-less call still CONSUMES an index, so `c1` is key 1 and the unmatched result keeps
    // the default 0 — unmatched first. Renumbering `c1` to 0 would emit them the other way.
    assert_eq!(
        sorted_results(
            &[None, Some("c1")],
            &[("c1", "RES_C1"), ("zz", "RES_UNKNOWN")]
        ),
        thinking(&format!(
            "{}<tool_result>RES_UNKNOWN</tool_result>\n\n<tool_result>RES_C1</tool_result>\
             <｜Assistant｜><think>",
            head(&["f", "g"])
        ))
    );
    // A repeated id keeps the LAST index, so `d` is key 2 and sorts after `c`.
    assert_eq!(
        sorted_results(
            &[Some("d"), Some("c"), Some("d")],
            &[("d", "D"), ("c", "C")]
        ),
        thinking(&format!(
            "{}<tool_result>C</tool_result>\n\n<tool_result>D</tool_result><｜Assistant｜><think>",
            head(&["f", "g", "h"])
        ))
    );
}

/// `response_format` renders a `## Response Format:` block after the tools; `wo_eos` leaves the
/// assistant turn unterminated so the model continues it.
#[test]
fn response_format_and_wo_eos() {
    let with_format = |format: Value| {
        json!([{"role": "system", "content": "S", "response_format": format},
               {"role": "user", "content": "P"}])
    };
    assert_eq!(
        ok(&with_format(json!({"type": "json_object"})), &chat_opts()),
        chat(
            "<｜System｜>S\n\n## Response Format:\n\nYou MUST strictly adhere to the following \
             schema to reply:\n{\"type\": \"json_object\"}<｜User｜>P<｜Assistant｜></think>"
        )
    );
    // Falsy in Python, so no heading at all.
    assert_eq!(
        ok(&with_format(json!({})), &chat_opts()),
        chat("<｜System｜>S<｜User｜>P<｜Assistant｜></think>")
    );

    let partial = json!([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "P"},
        {"role": "assistant", "content": "partial", "reasoning_content": "R", "wo_eos": true},
    ]);
    assert_eq!(
        ok(&partial, &thinking_opts()),
        thinking("You are a helpful assistant.<｜User｜>P<｜Assistant｜><think>R</think>partial")
    );
}

/// `latest_reminder` is bare `<｜latest_reminder｜>{content}`, and — the odd one — a turn
/// followed by a reminder still emits its transition tokens FIRST, so the reminder lands after
/// `<｜Assistant｜><think>`. Reproduced, not corrected: that is the sequence the model was
/// trained on.
#[test]
fn latest_reminder_placement() {
    let before_user = json!([{"role": "system", "content": "S"},
                             {"role": "latest_reminder", "content": "LR"},
                             {"role": "user", "content": "P"}]);
    assert_eq!(
        ok(&before_user, &thinking_opts()),
        thinking("S<｜latest_reminder｜>LR<｜User｜>P<｜Assistant｜><think>")
    );

    let after_user = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "P"},
        {"role": "latest_reminder", "content": "LR"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
    ]);
    assert_eq!(
        ok(&after_user, &thinking_opts()),
        thinking(
            "S<｜User｜>P<｜Assistant｜><think><｜latest_reminder｜>LRR</think>A<｜end▁of▁sentence｜>"
        )
    );
}

/// Conversations with no user turn at all, which is `find_last_user_index() == -1` in the
/// reference: every `index > last_user_idx` test passes, so reasoning survives and no
/// `<｜Assistant｜>` is ever emitted. A `usize` port that clamped -1 to 0 would differ here and
/// nowhere else.
#[test]
fn conversations_with_no_user_turn() {
    let only_assistant = json!([{"role": "system", "content": "S"},
                                {"role": "assistant", "content": "A", "reasoning_content": "R"}]);
    assert_eq!(
        ok(&only_assistant, &thinking_opts()),
        thinking("SR</think>A<｜end▁of▁sentence｜>")
    );
    assert_eq!(
        ok(
            &json!([{"role": "system", "content": "S"}]),
            &thinking_opts()
        ),
        thinking("S")
    );
    // An assistant turn with no content at all still emits an empty reasoning block.
    let bare = json!([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                      {"role": "assistant"}]);
    assert_eq!(
        ok(&bare, &thinking_opts()),
        thinking("S<｜User｜>U<｜Assistant｜><think></think><｜end▁of▁sentence｜>")
    );
}

/// The `## Tools` block, in full, with V4.1's spaced tag names.
///
/// Hermetic on purpose: `render_tools` is otherwise checked only by gold vectors that need the
/// checkpoint on disk, and it is the only thing that teaches the model the DSML call syntax. The
/// schema line also pins the `json.dumps` spacing (`", "` / `": "`) that `python_json` exists
/// for.
#[test]
fn tools_block_renders_byte_for_byte() {
    let schema = json!({"name": "f", "description": "D", "parameters": {"type": "object",
        "properties": {"x": {"type": "string"}}, "required": ["x"]}});
    let msgs = json!([
        {"role": "system", "content": "S", "tools": [{"type": "function", "function": schema}]},
        {"role": "user", "content": "U"},
    ]);
    assert_eq!(
        ok(&msgs, &thinking_opts()),
        thinking(
            "S\n\n## Tools\n\nYou have access to a set of tools to help answer the user's \
             question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the \
             following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ \
             parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE\
             </｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke \
             name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString \
             parameters should be specified as is and set `string=\"true\"`. For all other \
             types (numbers, booleans, arrays, objects), pass the value in JSON format and set \
             `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you \
             MUST output your complete reasoning inside <think>...</think> BEFORE any tool \
             calls or final response.\n\nOtherwise, output directly after </think> with tool \
             calls or final response.\n\n### Available Tool Schemas\n\n{\"name\": \"f\", \
             \"description\": \"D\", \"parameters\": {\"type\": \"object\", \"properties\": \
             {\"x\": {\"type\": \"string\"}}, \"required\": [\"x\"]}}\n\nYou MUST strictly \
             follow the above defined tool name and parameter schemas to invoke tool \
             calls.\n<｜User｜>U<｜Assistant｜><think>"
        )
    );
}

/// Encode a tool call, slice the assistant turn back out, parse it, and get the same
/// `arguments` string back — over the value alphabet that stresses both DSML regexes. Encode and
/// parse are each pinned against the reference; only a round trip catches the case where BOTH
/// agree on something the reference does differently.
#[test]
fn encode_then_parse_is_the_identity_on_arguments() {
    for args in [
        r#"{"k": "v"}"#,
        r#"{"k": "a<b"}"#,
        r#"{"k": "say \"hi\""}"#,
        r#"{"k": "back\\slash"}"#,
        r#"{"k": "line1\nline2"}"#,
        r#"{"k": "trailing\n"}"#,
        r#"{"k": "中文 💡"}"#,
        r#"{"n": 5, "b": true, "a": [1, 2], "o": {"z": null}}"#,
        "{}",
    ] {
        let m = json!([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "reasoning_content": "R",
             "tool_calls": [tool_call(Some("c1"), "f", args)]},
        ]);
        let prompt = ok(&m, &thinking_opts());
        let marker = "<｜Assistant｜><think>";
        let turn = &prompt[prompt.rfind(marker).unwrap() + marker.len()..];
        let back = parse_v41_completion_text(turn, ThinkingMode::Thinking).unwrap();
        assert_eq!(back.reasoning_content, "R", "{args}");
        assert_eq!(back.content, "", "{args}");
        assert_eq!(
            back.tool_calls,
            vec![ParsedToolCall {
                name: "f".into(),
                arguments: args.into()
            }],
            "{args}"
        );
    }
}
