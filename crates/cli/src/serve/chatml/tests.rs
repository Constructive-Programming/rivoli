//! The member's read-back scored against the first-party record: every D3b reply case in
//! `crates/artifact/tests/data/qwen4-moe-d3b-cases.json`, its recorded ids decoded through the
//! vendored vocabulary by the server's own decode, read back by the server's reader, and compared
//! with what `parse_assistant_response_ids` returned, as the client would be told it. The record
//! and its readers are the parser gate's own (`qwen4_moe` below); the population is the file's,
//! read at run time, and zero rows fail.
//!
//! The prompt side is scored the same way: every D3b encode case goes in as an HTTP request body
//! through the server's own request parse, against the first-party ids.

// `expect_used` only, as in the parent module's tests: every panic names what it expected.
#![allow(clippy::expect_used)]

// The parser's gates compile this file too, and no includer uses every helper in it: the
// allowance `crates/artifact/tests/common/mod.rs` carries for the same file, for the same reason.
#[allow(dead_code)]
#[path = "../../../../artifact/tests/common/qwen4_moe.rs"]
mod qwen4_moe;

use super::super::reply::{Streamed, finish, read_generation};
use super::super::tool_calls::streamable;
use super::super::{Framing, Opts, ask_from, tests::ask_for};
use super::*;
use qwen4_moe::{
    agrees, case_name, d3b_results, data_only, departure, expanded, field, recorded_ids,
    reply_rows, score_rows,
};
// Re-exported for the sibling framings' tests, which drive the request parse and need some
// vocabulary to tokenize with.
pub(in crate::serve) use qwen4_moe::reference_tokenizer;
use rivoli_core::legality::Arch;
use std::sync::{Arc, Mutex};

/// The completion id every call's envelope is derived from.
const ID: &str = "Q";

/// The refusal rows behind an open `<think>` prefill, each with the reasoning and prose the
/// client is answered with, written out rather than recomputed: the text after the prefill up to
/// a `<|im_end|>`, all of it reasoning, since no `</think>` closed it.
const REFUSED_OPEN: [(&str, &str, &str); 3] = [
    ("reply_incomplete_think", "unfinished", ""),
    ("reply_not_strict_utf8", "\u{FFFD}", ""),
    ("r4_reply_im_end_inside_think", "a", ""),
];

fn ask(think: bool) -> Ask {
    ask_for(Arch::Qwen4Moe, think, ID)
}

/// The member's ask behind the prefill `tail`, its think flag read off the tail
/// as the request parse reads it, the request having asked to think.
fn behind(tok: &Tokenizer, tail: Vec<u32>) -> Ask {
    let think = Framing::Qwen4Moe.reply_think(tok, &tail, true);
    Ask {
        think: think.expect("a prompt ending in a think prefill"),
        prompt_ids: tail,
        ..ask(true)
    }
}

/// What the client is told, as one value: the reasoning, the prose, and each call's name and
/// decoded arguments, read off the calls as the stream sends them.
fn as_told(rb: &ReadBack) -> Value {
    let calls = rb.streamed_calls();
    let indices: Vec<u64> = calls.iter().filter_map(|c| c["index"].as_u64()).collect();
    let in_order: Vec<u64> = (0..calls.len() as u64).collect();
    assert_eq!(indices, in_order, "the streamed calls are indexed in order");
    let calls: Vec<Value> = calls.iter().map(call_as_told).collect();
    json!({"reasoning": rb.reasoning, "prose": rb.prose, "calls": calls})
}

/// One streamed call's name and arguments, its envelope held on the way: `call_{id}_{index}`, a
/// function, arguments a JSON string.
fn call_as_told(call: &Value) -> Value {
    let want = format!("call_{ID}_{}", call["index"]);
    let envelope = (call["id"].as_str(), call["type"].as_str());
    assert_eq!(envelope, (Some(want.as_str()), Some("function")), "{call}");
    let arguments = call["function"]["arguments"].as_str();
    let arguments = arguments.expect("arguments is a JSON string");
    let arguments: Value = serde_json::from_str(arguments).expect("arguments parse");
    json!({"name": call["function"]["name"], "arguments": arguments})
}

/// A recorded result as the protocol reports it: an absent reasoning or content is empty.
fn as_recorded(result: &Value) -> Value {
    json!({
        "reasoning": result["reasoning_content"].as_str().unwrap_or_default(),
        "prose": result["content"].as_str().unwrap_or_default(),
        "calls": result["tool_calls"],
    })
}

/// A row scored: a listed departure must disagree with its record, every other row agree.
fn score(row: &Value, got: &Result<ReadBack, String>) -> Result<(), String> {
    let told = got.as_ref().map(as_told);
    let same = |ours: &Value, recorded: &Value| *ours == as_recorded(recorded);
    let departs = departure(case_name(row)).is_some();
    if agrees(row, told.as_ref().map_err(|m| m.as_str()), same) != departs {
        return Ok(());
    }
    let why = match departs {
        true => "a listed departure agrees",
        false => "differs",
    };
    let recorded = &row["outcome"];
    Err(format!(
        "{}: {why}; ours {told:?}, recorded {recorded}",
        case_name(row)
    ))
}

/// Every reply case, its whole recorded body decoded by the server's decode and parsed by the
/// server's reader, against the record.
#[test]
fn every_first_party_reply_body_reads_back_as_recorded() {
    let tok = reference_tokenizer();
    score_rows("reply body", &reply_rows(), |row| {
        let generation = Generation::decode(&tok, &recorded_ids(row), Framing::Qwen4Moe)
            .expect("the reference vocabulary holds every recorded id");
        let body = generation.strict().map(str::to_string);
        score(row, &read(body, &ask(true)).map_err(|e| format!("{e:#}")))
    });
}

/// Whether the row's recorded outcome is a refusal.
fn refuses(row: &Value) -> bool {
    field(&row["outcome"], "kind") == "refusal"
}

/// One arm of the end-to-end gate: the prompt's tail, and the rows read behind it, each having
/// generated its recorded ids after the tail.
struct Arm {
    label: &'static str,
    tail: Vec<u32>,
    rows: Vec<&'static Value>,
}

/// The two prefills a generation prompt ends with, and the rows each arm reads. Behind
/// `<think>`: every row whose body opens with that control id. Behind `<think></think>`: every
/// row whose body opens with both, and, DERIVED rather than recorded, every refusal row with no
/// prefill at all: the id-level reader takes the closed block as an empty reasoning and reads on
/// from its close (`encoding_qwen4.py:779-783`), so it meets the same block and refuses alike.
fn arms(tok: &Tokenizer) -> [Arm; 2] {
    let open = control(tok, THINK_OPEN).expect("<think> is one control id");
    let close = control(tok, THINK_CLOSE).expect("</think> is one control id");
    let opens_with = |tail: &[u32], row: &Value| recorded_ids(row).starts_with(tail);
    let rows = reply_rows();
    let closed = rows.iter().copied().filter(|row| {
        opens_with(&[open, close], row) || (refuses(row) && !opens_with(&[open], row))
    });
    [
        Arm {
            label: "behind <think>",
            tail: vec![open],
            rows: rows
                .iter()
                .copied()
                .filter(|row| opens_with(&[open], row))
                .collect(),
        },
        Arm {
            label: "behind <think></think>",
            tail: vec![open, close],
            rows: closed.collect(),
        },
    ]
}

/// The reader's outcome from a [`ReadBack`], after holding what the client sees beside it. A
/// read reply's reasoning and streamed content are what the stream's split gives the same text,
/// so stream and body agree. A refused reply is answered with no calls and the pinned text:
/// [`REFUSED_OPEN`]'s behind an open prefill, and behind a closed one no reasoning and the whole
/// recorded text as prose.
fn outcome(row: &Value, (text, rb): (String, ReadBack), ask: &Ask) -> Result<ReadBack, String> {
    let name = case_name(row);
    let Some(refusal) = rb.refusal.clone() else {
        let (reasoning, content) = split(&text, ask.think, true);
        let streamed = (reasoning.as_str(), streamable(&content));
        assert_eq!(
            streamed,
            (rb.reasoning.as_str(), rb.prose.as_str()),
            "{name}"
        );
        return Ok(rb);
    };
    let pinned = match ask.think {
        true => REFUSED_OPEN.iter().find(|(case, _, _)| *case == name),
        false => None,
    };
    let want = pinned.map_or(("", field(&row["outcome"], "input_text")), |p| (p.1, p.2));
    let answered = (
        rb.reasoning.as_str(),
        rb.prose.as_str(),
        rb.calls.is_empty(),
    );
    assert_eq!(
        answered,
        (want.0, want.1, true),
        "{name} refused: {refusal}"
    );
    Err(refusal)
}

/// The server end to end, through the function `chat` calls ([`read_generation`]): each arm's
/// rows read behind the prefill their prompt ended with, the request having asked to think in
/// both (the first-party mapping closes the block at effort `off` whatever the request said), so
/// the prefill comes from the prompt's tail and nowhere else. Every refusal behind an open
/// prefill is one [`REFUSED_OPEN`] names.
#[test]
fn the_server_reads_each_reply_behind_the_prefill_its_prompt_ended_with() {
    let tok = reference_tokenizer();
    for arm in arms(&tok) {
        let ask = behind(&tok, arm.tail.clone());
        score_rows(arm.label, &arm.rows, |row| {
            let ids = recorded_ids(row);
            let generated = ids.strip_prefix(arm.tail.as_slice()).unwrap_or(&ids);
            let read = read_generation(&tok, generated, &ask).expect("the generation decodes");
            score(row, &outcome(row, read, &ask))
        });
        if ask.think {
            let refused = arm.rows.iter().copied();
            let refused = refused.filter(|row| refuses(row));
            let names: Vec<&str> = refused.map(case_name).collect();
            let pinned: Vec<&str> = REFUSED_OPEN.iter().map(|(case, _, _)| *case).collect();
            assert_eq!(names, pinned, "every refusal behind <think> is pinned");
        }
    }
}

/// The prompt's tail decides where the member's reply starts, whatever the request asked; a
/// prompt ending in neither prefill is refused. The sibling keeps the request's flag.
#[test]
fn the_prompts_tail_decides_where_the_reply_starts() {
    let tok = reference_tokenizer();
    let open = control(&tok, THINK_OPEN).expect("<think> is one control id");
    let close = control(&tok, THINK_CLOSE).expect("</think> is one control id");
    for requested in [true, false] {
        let think = |tail: &[u32]| Framing::Qwen4Moe.reply_think(&tok, tail, requested).ok();
        assert_eq!(think(&[7, open]), Some(true), "requested {requested}");
        assert_eq!(
            think(&[7, open, close]),
            Some(false),
            "requested {requested}"
        );
        assert_eq!(think(&[open, 7]), None, "requested {requested}");
        assert_eq!(think(&[]), None, "requested {requested}");
        let sibling = Framing::Qwen
            .reply_think(&tok, &[open, close], requested)
            .ok();
        assert_eq!(sibling, Some(requested));
    }
}

/// CONSTRUCTED, not recorded: no reply case in the file has whitespace after `</think>`. Both
/// first-party readers keep it — `parse_assistant_response_ids` returns the decoded span as the
/// content (`encoding_qwen4.py:786-789`, `prefix or None`) and the detector's normal text is
/// `text[:open_pos]` (`qwen4_detector.py:155`) — so neither the read nor the stream trims it.
#[test]
fn whitespace_after_the_think_close_is_content() {
    let tok = reference_tokenizer();
    let open = control(&tok, THINK_OPEN).expect("<think> is one control id");
    let text = "r</think>\n\nanswer";
    let (ask, read) = finished_read(&tok, vec![open], text);
    assert_eq!(read, owned(("r", "\n\nanswer")));
    assert_eq!(split(text, ask.think, false).1, "\n\nanswer", "streamed");
}

/// The member's finished read of `text` generated behind the prefill `tail`, through the step
/// `chat` takes: the ask it was read with, and the reasoning and prose the client is told.
fn finished_read(tok: &Tokenizer, tail: Vec<u32>, text: &str) -> (Ask, (String, String)) {
    let ask = behind(tok, tail);
    let ids = tok.encode(text).expect("the reply encodes");
    let (_, rb) = read_generation(tok, &ids, &ask).expect("the generation decodes");
    (ask, (rb.reasoning, rb.prose))
}

/// A `(reasoning, prose)` pair owned, to compare with what a reader returns.
fn owned((reasoning, prose): (&str, &str)) -> (String, String) {
    (reasoning.to_string(), prose.to_string())
}

/// The stream over `text` arriving a character at a time (every prefix a token boundary could
/// make, and more) through the server's own per-token step, [`Streamed::advance`]. At every
/// step each channel must be a prefix of the finished read's: so nothing the finished read
/// drops is ever sent, neither the end marker, nor a proper prefix of it that later completes,
/// nor anything after it. Returns what the stream sent in all.
fn stream_against(text: &str, ask: &Ask, finished: (&str, &str)) -> (String, String) {
    let mut sent = Streamed::default();
    let ends = text.char_indices().map(|(i, _)| i).chain([text.len()]);
    for end in ends {
        sent.advance(&text[..end], ask);
        let held = finished.0.starts_with(&sent.reasoning) && finished.1.starts_with(&sent.content);
        let streamed = (&sent.reasoning, &sent.content);
        assert!(
            held,
            "{:?} streamed {streamed:?}, finished {finished:?}",
            &text[..end]
        );
    }
    (sent.reasoning, sent.content)
}

/// CONSTRUCTED, not recorded: a literal `<|im_end|>` with more text after it, behind each
/// prefill, read a character at a time as a plain-token spelling would arrive. The stream cuts
/// where the finished read cuts, the reasoning never carries a partial `</think>`, and what it
/// sends in all is what the finished read reports.
#[test]
fn the_stream_never_sends_the_end_marker_or_what_follows_it() {
    let tok = reference_tokenizer();
    let open = control(&tok, THINK_OPEN).expect("<think> is one control id");
    let close = control(&tok, THINK_CLOSE).expect("</think> is one control id");
    for (tail, text, finished) in [
        (vec![open, close], "a<|im_end|>b", ("", "a")),
        (vec![open], "r</think>a<|im_end|>b", ("r", "a")),
    ] {
        let (ask, read) = finished_read(&tok, tail, text);
        assert_eq!(read, owned(finished), "{text}: the finished read");
        let sent = stream_against(text, &ask, finished);
        assert_eq!(sent, owned(finished), "{text}: streamed in all");
    }
}

/// PINS TODAY'S BEHAVIOUR, CONSTRUCTED: a generation the budget cut inside `<think>` on a proper
/// prefix of `<|im_end|>` streams its reasoning without that tail, and the tail is never sent.
/// The finished read keeps it (the refused reply's text), but nothing replays the finished read
/// into the stream: a flush at the stream's end would take `split_channels(.., complete)` for
/// every framing, and Glimmer's finished split is not an extension of its streamed one.
#[test]
fn a_partial_end_marker_ending_the_reasoning_is_never_streamed() {
    let tok = reference_tokenizer();
    let open = control(&tok, THINK_OPEN).expect("<think> is one control id");
    for text in ["r<", "r<|"] {
        let (ask, read) = finished_read(&tok, vec![open], text);
        assert_eq!(read, owned((text, "")), "{text}: the finished read");
        let sent = stream_against(text, &ask, (text, ""));
        assert_eq!(sent, owned(("r", "")), "{text}: streamed in all");
    }
}

/// The request's `tools` reach the member's reader through the real request parse: the
/// detector returns a `string`-typed `75001` as text (`qwen4_detector.py:69-72`, the data-only
/// case `d8_schema_string_typing`), and without a schema it is `json.loads`'s number, as
/// `reply_one_tool_call_typed_by_json` records.
#[test]
fn the_requests_tool_schemas_type_the_arguments() {
    let tok = reference_tokenizer();
    let entry = data_only()
        .iter()
        .find(|e| case_name(e) == "d8_schema_string_typing")
        .expect("the schema-typing case is vendored");
    let body = json!({"messages": [{"role": "user", "content": "zip?"}], "tools": entry["tools"]});
    let parsed = door(&tok, &body, false).expect("the request parses");
    assert_eq!(
        parsed.tools.as_ref(),
        Some(&entry["tools"]),
        "the parse keeps tools"
    );
    let generated = tok.encode(field(entry, "text")).expect("the reply encodes");
    let zip_read_with = |tools: Option<Value>| {
        let open = control(&tok, THINK_OPEN).expect("<think> is one control id");
        let close = control(&tok, THINK_CLOSE).expect("</think> is one control id");
        let ask = Ask {
            tools,
            ..behind(&tok, vec![open, close])
        };
        let (_, rb) = read_generation(&tok, &generated, &ask).ok()?;
        Some(as_told(&rb)["calls"][0]["arguments"]["zip"].clone())
    };
    assert_eq!(
        zip_read_with(parsed.tools),
        Some(json!("75001")),
        "string-typed"
    );
    assert_eq!(zip_read_with(None), Some(json!(75001)), "no schema");
}

/// A log sink: what the `tracing` subscriber below writes, kept for the assertion.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let mut log = self.0.lock().expect("the log is not poisoned");
        log.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A refused reply's parser message reaches the operator's log, the only place a malformed call
/// is reported as malformed (the client is answered with text). Captured on this thread through
/// `tracing_subscriber`, already the cli's logger.
#[test]
fn a_refused_reply_is_logged_with_the_parsers_message() {
    let rb = ReadBack {
        reasoning: String::new(),
        prose: String::new(),
        calls: Vec::new(),
        refusal: Some("incomplete assistant block: missing </tool_call>".to_string()),
    };
    let log = Log::default();
    let sink = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || sink.clone())
        .with_ansi(false)
        .finish();
    let mut reply = Vec::new();
    tracing::subscriber::with_default(subscriber, || finish(&mut reply, &ask(true), &rb, 1))
        .expect("the reply writes");
    let log = String::from_utf8_lossy(&log.0.lock().expect("the log is not poisoned")).into_owned();
    assert!(log.contains("missing </tool_call>"), "{log:?}");
}

/// The encode cases the door refuses in other words than the record's, each with the door's: a
/// role the server's own check meets first, and the requests upstream renders and this port
/// refuses on purpose (media parts, call ids and numbers; `chatml_segments`' module header).
const DOOR_REFUSALS: [(&str, &str); 9] = [
    ("refuse_role_function", "messages[0].role is \"function\""),
    (
        "media_image_parts",
        "`messages`: unsupported media content part \"image\"",
    ),
    (
        "media_video_parts",
        "`messages`: unsupported media content part \"video\"",
    ),
    (
        "media_audio_parts",
        "`messages`: unsupported media content part \"audio\"",
    ),
    ("r2_call_id_bool_vs_string", "`messages`: tool call id true"),
    ("r2_call_id_float", "`messages`: tool call id 1.0"),
    ("r2_number_small_float_in_schema", "`tools`: refused number"),
    (
        "r2_number_big_int_in_arguments",
        "`messages`: refused number",
    ),
    ("r2_number_in_range_floats", "`messages`: refused number"),
];

/// The request fields a refusal can be about, one of which every refusal names.
const FIELDS: [&str; 5] = [
    "messages",
    "tools",
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
];

/// The server's request parse, whose error `chat` answers as a 400: the member's door, on a
/// server started with or without `--think`.
fn door(tok: &Tokenizer, body: &Value, think: bool) -> Result<Ask, String> {
    let opts = Opts {
        port: 0,
        model_id: String::new(),
        think,
        arch: Arch::Qwen4Moe,
    };
    ask_from(body.to_string().as_bytes(), tok, &opts, 1 << 20).map_err(|e| format!("{e:#}"))
}

/// The prompt ids [`door`] frames.
fn door_ids(tok: &Tokenizer, body: &Value, think: bool) -> Result<Vec<u32>, String> {
    door(tok, body, think).map(|ask| ask.prompt_ids)
}

/// The encode row named `case`.
fn encode_row(case: &str) -> &'static Value {
    let row = d3b_results().iter().find(|r| case_name(r) == case);
    row.unwrap_or_else(|| panic!("no recorded case {case}"))
}

/// An encode row's recorded prompt ids.
fn prompt_ids(row: &Value) -> Vec<u32> {
    serde_json::from_value(row["outcome"]["ids"].clone()).expect("outcome.ids")
}

/// An encode row as the body a client sends.
fn request_body(row: &Value) -> Value {
    let request = &row["request"];
    let messages = request["messages"].as_array().expect("messages").iter();
    let mut body = request["options"].clone();
    body["messages"] = messages.map(|m| expanded(case_name(row), m)).collect();
    body["tools"] = request["tools"].clone();
    body
}

/// The ids the door owes an accepted row: the recorded ones, and, where the case asked for no
/// generation prompt, which the server always adds, the recorded generation prompt of a case at
/// the same effort. That prompt is upstream's last segments and nothing else
/// (`encoding_qwen4.py:309-317`).
fn framed_ids(row: &Value) -> Vec<u32> {
    let mut ids = prompt_ids(row);
    let options = &row["request"]["options"];
    if options["add_generation_prompt"].as_bool() == Some(false) {
        let donor = prompt_ids(encode_row(match options["reasoning_effort"].as_str() {
            Some("off") => "mapping_none_off",
            _ => "mapping_none_none",
        }));
        // Every prompt opens with the turn opener, so its last occurrence opens the reply.
        let opener = donor.iter().rposition(|id| *id == donor[0]);
        ids.extend(&donor[opener.expect("a turn opener")..]);
    }
    ids
}

/// The fragment the door must refuse `row` with, or `None` where it must frame it.
fn door_refusal(row: &Value) -> Option<&str> {
    let listed = DOOR_REFUSALS.iter().find(|(c, _)| *c == case_name(row));
    let recorded = || match field(row, "expect") {
        "refusal" => field(row, "refusal_match"),
        _ => field(&row["outcome"], "message"),
    };
    let listed = listed.map(|(_, fragment)| *fragment);
    listed.or_else(|| refuses(row).then(recorded))
}

/// One encode row through the door: framed to the first-party ids, or refused as
/// [`door_refusal`] says with a request field named.
fn score_door(tok: &Tokenizer, row: &Value) -> Result<(), String> {
    let got = door_ids(tok, &request_body(row), true);
    let agrees = match (&got, door_refusal(row)) {
        (Ok(ids), None) => *ids == framed_ids(row),
        (Err(m), Some(fragment)) => m.contains(fragment) && FIELDS.iter().any(|f| m.contains(f)),
        _ => false,
    };
    let want = door_refusal(row).unwrap_or("the recorded ids");
    let differs = || format!("{}: want {want:?}, got {got:?}", case_name(row));
    agrees.then_some(()).ok_or_else(differs)
}

/// Every first-party encode case as a request to a server started with `--think`, whose default
/// is then the encoder's own. Every [`DOOR_REFUSALS`] row names a case.
#[test]
fn the_door_frames_every_first_party_encode_case_as_recorded() {
    let tok = reference_tokenizer();
    let rows = d3b_results().iter();
    let rows: Vec<&Value> = rows.filter(|r| field(r, "kind") != "reply").collect();
    for (case, _) in DOOR_REFUSALS {
        assert!(rows.contains(&encode_row(case)), "{case} is an encode case");
    }
    score_rows("encode door", &rows, |row| score_door(&tok, row));
}

/// The checkpoint README's prompt, whose user text holds a literal `<think>`, to the ids the
/// README prints, from the server's door and from the bench's.
#[test]
fn both_doors_frame_the_readme_prompt_to_its_printed_ids() {
    let tok = reference_tokenizer();
    let row = encode_row("readme_conversation");
    let printed: Vec<u32> =
        serde_json::from_value(row["request"]["expect_ids"].clone()).expect("the printed ids");
    let served = door_ids(&tok, &request_body(row), false);
    assert_eq!(served.as_ref(), Ok(&printed), "the server's door");
    let prompt = field(&row["request"]["messages"][0], "content");
    let benched = crate::bench::frame_prompt(&tok, Arch::Qwen4Moe, prompt);
    let benched = benched.map_err(|e| format!("{e:#}"));
    assert_eq!(benched.as_ref(), Ok(&printed), "the bench's door");
}

/// The rows of the thinking table that are the server's and not the encoder's: `--think` decides
/// where the request states nothing, and OpenAI's `"none"` is thinking off, except beside
/// `enable_thinking: true`, which is refused.
#[test]
fn the_server_default_and_effort_none_pick_a_recorded_effort() {
    let tok = reference_tokenizer();
    let (high, off) = ("mapping_none_high", "mapping_none_off");
    let messages = &encode_row(high)["request"]["messages"];
    for (fields, think, case) in [
        (json!({}), true, high),
        (json!({}), false, off),
        (json!({"enable_thinking": true}), false, high),
        (json!({"reasoning_effort": "none"}), true, off),
        (
            json!({"enable_thinking": false, "reasoning_effort": "none"}),
            true,
            off,
        ),
    ] {
        let mut body = fields.clone();
        body["messages"] = messages.clone();
        let want = Ok(prompt_ids(encode_row(case)));
        assert_eq!(door_ids(&tok, &body, think), want, "{fields} {think}");
    }
    let mut both = json!({"enable_thinking": true, "reasoning_effort": "none"});
    both["messages"] = messages.clone();
    let refused = door_ids(&tok, &both, true).expect_err("a contradiction");
    assert!(refused.contains("reasoning_effort"), "{refused}");
}
