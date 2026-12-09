//! `<tool_call>` parsing and streaming holdback for OpenAI chat completions.
//!
//! Extracted from `super::oai` to keep tool-call markup parsing cohesive as a single unit
//! alongside `oai`'s message flattening and SSE frame helpers. Supports both GLM's
//! `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` syntax and
//! Qwen's `<tool_call><function=NAME><parameter=k>v</parameter></function></tool_call>` syntax.

use serde_json::{Value, json};

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// One of the template's paired markup delimiters.
///
/// A named pair rather than two loose `&str` parameters: `take(s, open, close)` is one
/// transposed argument away from silently scanning backwards, and the two are never useful
/// apart.
#[derive(Clone, Copy)]
struct Tag {
    open: &'static str,
    close: &'static str,
}

const ARG_KEY: Tag = Tag {
    open: "<arg_key>",
    close: "</arg_key>",
};
const ARG_VALUE: Tag = Tag {
    open: "<arg_value>",
    close: "</arg_value>",
};
const QWEN_FUNC: Tag = Tag {
    open: "<function=",
    close: "</function>",
};
const QWEN_PARAM: Tag = Tag {
    open: "<parameter=",
    close: "</parameter>",
};

/// A parsed tool call before OpenAI envelope formatting. `pub` because every arch's parser
/// ends here — DeepSeek-V4.1's lives in `super::v41` — so the envelope and the id scheme a
/// client may key on are spelled once.
pub struct ParsedCall {
    pub name: String,
    /// OpenAI's `arguments` is a JSON STRING, not an object.
    pub arguments: String,
}

impl ParsedCall {
    /// Format as one OpenAI `tool_calls` entry with a deterministic completion-derived id.
    pub fn into_json(self, id: &str, index: usize) -> Value {
        json!({
            "id": format!("call_{id}_{index}"),
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments}
        })
    }
}

/// Cursor over a single `<tool_call>` block's markup.
#[derive(Clone, Copy)]
struct Scan<'a>(&'a str);

impl<'a> Scan<'a> {
    /// `(inner, rest)` for the first `open`…`close` pair, or `None`.
    fn take(self, t: Tag) -> Option<(&'a str, Self)> {
        let i = self.0.find(t.open)? + t.open.len();
        let j = self.0[i..].find(t.close)?;
        Some((&self.0[i..i + j], Self(&self.0[i + j + t.close.len()..])))
    }

    /// Parse one raw argument value: JSON first, falling back to the raw string.
    ///
    /// Mirrors both GLM's `v | tojson if v is not string else v` and Qwen's
    /// `v | string if v is string else v | tojson | safe`.
    fn parse_arg_value(self) -> Value {
        serde_json::from_str(self.0).unwrap_or_else(|_| Value::String(self.0.to_string()))
    }

    /// Strip the single framing newline Qwen's template places immediately after `<parameter=k>`
    /// and immediately before `</parameter>`, preserving interior newlines of multiline values.
    fn trim_qwen_param_value(self) -> Self {
        let s = self.0.strip_prefix('\n').unwrap_or(self.0);
        Self(s.strip_suffix('\n').unwrap_or(s))
    }

    /// Parse one GLM `<tool_call>` inner slice (`name<arg_key>k</arg_key><arg_value>v</arg_value>`).
    fn parse_glm_block(self) -> Option<ParsedCall> {
        let name_end = self.0.find(ARG_KEY.open).unwrap_or(self.0.len());
        Some(ParsedCall {
            name: self.0[..name_end].trim().to_string(),
            arguments: Value::Object(Self(&self.0[name_end..]).parse_glm_args()).to_string(),
        })
    }

    /// The `<arg_key>k</arg_key><arg_value>v</arg_value>` run inside one GLM call block.
    fn parse_glm_args(mut self) -> serde_json::Map<String, Value> {
        let mut args = serde_json::Map::new();
        while let Some((key, r)) = self.take(ARG_KEY) {
            let Some((raw, r2)) = r.take(ARG_VALUE) else {
                break;
            };
            args.insert(key.to_string(), Self(raw).parse_arg_value());
            self = r2;
        }
        args
    }

    /// Parse one Qwen `<function=NAME>…</function>` block (or a truncated `<function=NAME>…`
    /// prefix when the token budget ran out mid-call). Refuses blocks without `<function=NAME>`,
    /// with an empty name, with malformed `<parameter=…>` headers, or with unrecognised markup
    /// inside the function body.
    fn parse_qwen_block(self) -> Option<ParsedCall> {
        let trimmed = self.0.trim();
        let after_open = trimmed.strip_prefix(QWEN_FUNC.open)?;
        let gt = after_open.find('>')?;
        let name = after_open[..gt].trim();
        if name.is_empty() || name.contains('<') {
            return None;
        }
        let after_head = &after_open[gt + 1..];
        let body = match after_head.find(QWEN_FUNC.close) {
            Some(close_idx) => {
                if !after_head[close_idx + QWEN_FUNC.close.len()..]
                    .trim()
                    .is_empty()
                {
                    return None;
                }
                &after_head[..close_idx]
            }
            None => after_head,
        };
        let args = Self(body).parse_qwen_args()?;
        Some(ParsedCall {
            name: name.to_string(),
            arguments: Value::Object(args).to_string(),
        })
    }

    /// The `<parameter=k>v</parameter>` run inside one Qwen `<function=…>` block.
    ///
    /// Returns `None` if non-whitespace content appears outside `<parameter=k>…</parameter>` pairs
    /// (unsupported markup such as `<arg_key>`), or if a `<parameter=…>` header is malformed. A
    /// trailing unterminated `<parameter=k>` (budget hit mid-parameter) stops the loop and keeps
    /// the parameters that already completed.
    fn parse_qwen_args(mut self) -> Option<serde_json::Map<String, Value>> {
        let mut args = serde_json::Map::new();
        loop {
            let rest = self.0.trim_start();
            if rest.is_empty() {
                return Some(args);
            }
            let after_open = rest.strip_prefix(QWEN_PARAM.open)?;
            let Some(gt) = after_open.find('>') else {
                return Some(args);
            };
            let key = after_open[..gt].trim();
            if key.is_empty() || key.contains('<') {
                return None;
            }
            let Some((raw, next)) = Self(&after_open[gt..]).take(Tag {
                open: ">",
                close: QWEN_PARAM.close,
            }) else {
                return Some(args);
            };
            args.insert(
                key.to_string(),
                Self(raw).trim_qwen_param_value().parse_arg_value(),
            );
            self = next;
        }
    }

    /// Split `<tool_call>…</tool_call>` blocks out of `self`, feeding each block's inner slice
    /// to `parse_block`.
    ///
    /// A block left unterminated by the token budget is still handed to `parse_block` with
    /// whatever completed — a truncated call the client can see beats a silent drop. If
    /// `parse_block` rejects a block (`None`), the raw `<tool_call>…` slice stays in `prose`
    /// rather than emitting a corrupted call.
    fn extract(
        mut self,
        id: &str,
        mut parse_block: impl FnMut(Scan<'_>) -> Option<ParsedCall>,
    ) -> (String, Vec<Value>) {
        let (mut prose, mut calls) = (String::new(), Vec::new());
        while let Some(i) = self.0.find(TOOL_OPEN) {
            prose.push_str(&self.0[..i]);
            let after = &self.0[i + TOOL_OPEN.len()..];
            let (inner, raw_block, tail) = match after.find(TOOL_CLOSE) {
                Some(j) => {
                    let end = i + TOOL_OPEN.len() + j + TOOL_CLOSE.len();
                    (&after[..j], &self.0[i..end], &after[j + TOOL_CLOSE.len()..])
                }
                None => (after, &self.0[i..], ""),
            };
            match parse_block(Self(inner)) {
                Some(call) => calls.push(call.into_json(id, calls.len())),
                None => prose.push_str(raw_block),
            }
            self = Self(tail);
        }
        prose.push_str(self.0);
        (prose.trim().to_string(), calls)
    }
}

/// Pull the model's GLM `<tool_call>` blocks out of a reply, returning the prose that was left
/// and the calls in OpenAI shape.
///
/// The inverse of `tokenizer::tool_call_markup`, and deliberately its mirror: an argument is
/// parsed as JSON and falls back to the raw string, because that is exactly how the renderer
/// decides between the two. `id` is derived from the completion id rather than random, so a
/// greedy engine stays reproducible request to request.
///
/// A block left unterminated by the token budget is still reported, with whatever arguments
/// completed — a truncated call the client can see beats a silent drop.
pub fn parse_tool_calls(text: &str, id: &str) -> (String, Vec<Value>) {
    Scan(text).extract(id, |scan| scan.parse_glm_block())
}

/// Pull Qwen's `<tool_call><function=NAME><parameter=k>v</parameter></function></tool_call>`
/// blocks out of a reply, returning the prose that was left and the calls in OpenAI shape.
///
/// The inverse of `rivoli_artifact::qwen_encoding`'s `<tool_call>` renderer. Unlike GLM's
/// bare-name syntax, a Qwen block MUST open `<function=NAME>` with a non-empty name; blocks
/// carrying unsupported markup (such as GLM `<arg_key>` or malformed tags) are refused and left
/// in prose rather than returned with markup stuffed into `function.name` and `{}` arguments.
pub fn parse_qwen_tool_calls(text: &str, id: &str) -> (String, Vec<Value>) {
    Scan(text).extract(id, |scan| scan.parse_qwen_block())
}

/// The part of `text` that is safe to stream as `content` right now.
///
/// Everything before the first `<tool_call>` and not a byte more — a tool call is a protocol
/// message, not prose, and it goes out as a structured delta at the end instead. A trailing
/// PARTIAL marker is held back too: mid-generation the text can end `…<tool_ca`, and emitting
/// that would leak a fragment which the next token turns into a marker, after which `content`
/// would have to shrink. A delta stream cannot express shrinking.
pub fn streamable(text: &str) -> &str {
    Opener(TOOL_OPEN).streamable(text)
}

/// The marker a reply's tool calls open with — GLM's `<tool_call>`, DeepSeek-V4.1's
/// `\n\n<｜DSML｜ calls`. A newtype so the holdback below takes one string, not two that a
/// transposition would swap silently.
pub struct Opener(pub &'static str);

impl Opener {
    /// [`streamable`] for this marker.
    ///
    /// Prefix lengths are taken at the marker's CHAR boundaries, because V4.1's is not ASCII and
    /// a byte prefix of `｜` is not a `str`. Cutting `text` at `len - k` is then safe too: a
    /// valid UTF-8 string that ends with a valid UTF-8 suffix ends it on a char boundary.
    pub fn streamable<'a>(&self, text: &'a str) -> &'a str {
        let marker = self.0;
        if let Some(i) = text.find(marker) {
            return &text[..i];
        }
        // Longest suffix that is a proper prefix of the marker.
        marker
            .char_indices()
            .map(|(k, _)| k)
            .filter(|&k| k > 0)
            .rev()
            .find(|&k| text.ends_with(&marker[..k]))
            .map_or(text, |k| &text[..text.len() - k])
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // a test harness that cannot parse its own fixture should panic
mod tests {
    use super::*;

    /// Assert a `(prose, calls)` parse result against expected `(id, name, args)` entries,
    /// decoding each OpenAI JSON-string `arguments` payload back to a `Value`.
    fn assert_calls(
        (prose, calls): (String, Vec<Value>),
        expected_prose: &str,
        expected: &[(&str, &str, Value)],
    ) {
        assert_eq!(prose, expected_prose);
        assert_eq!(calls.len(), expected.len());
        for (call, (id, name, want_args)) in calls.iter().zip(expected) {
            assert_eq!(call["id"], *id);
            assert_eq!(call["type"], "function");
            assert_eq!(call["function"]["name"], *name);
            let decoded: Value =
                serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(&decoded, want_args);
        }
    }

    #[test]
    fn parse_tool_calls_mirrors_the_renderer() {
        // A string argument is rendered RAW and everything else as JSON, so the parse has to
        // try JSON first and fall back — that is what makes the two round-trip.
        assert_calls(
            parse_tool_calls(
                "Let me look.<tool_call>wx<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                 <arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
                "X",
            ),
            "Let me look.",
            &[("call_X_0", "wx", json!({"city": "Paris", "days": 3}))],
        );

        // Two calls, no prose.
        assert_calls(
            parse_tool_calls(
                "<tool_call>a</tool_call><tool_call>b<arg_key>k</arg_key><arg_value>v</arg_value>\
                 </tool_call>",
                "X",
            ),
            "",
            &[
                ("call_X_0", "a", json!({})),
                ("call_X_1", "b", json!({"k": "v"})),
            ],
        );

        // Budget ran out mid-call: report the truncated call rather than dropping it.
        assert_calls(
            parse_tool_calls("<tool_call>wx<arg_key>city</arg_key>", "X"),
            "",
            &[("call_X_0", "wx", json!({}))],
        );
    }

    /// The mirror claim stated as a round trip rather than as two hand-written literals:
    /// the renderer is the tokenizer's, so a change on either side that broke the pairing
    /// would pass both files' own tests and fail here.
    #[test]
    fn the_renderer_and_the_parser_round_trip() {
        let args = json!({"city": "Paris", "days": 3, "exact": false});
        let markup = rivoli_artifact::tokenizer::tool_call_markup("wx", &args);
        assert_calls(
            parse_tool_calls(&markup, "R"),
            "",
            &[("call_R_0", "wx", args)],
        );
    }

    #[test]
    fn parse_qwen_tool_calls_parses_raw_and_json_parameters() {
        let reply = "Let me look.\n\n<tool_call>\n<function=wx>\n\
                     <parameter=city>\nParis\n</parameter>\n\
                     <parameter=days>\n3\n</parameter>\n\
                     <parameter=exact>\nfalse\n</parameter>\n\
                     <parameter=opts>\n{\"unit\": \"c\", \"tags\": [1, 2]}\n</parameter>\n\
                     <parameter=note>\nline 1\nline 2\n</parameter>\n\
                     </function>\n</tool_call>";
        assert_calls(
            parse_qwen_tool_calls(reply, "Q"),
            "Let me look.",
            &[(
                "call_Q_0",
                "wx",
                json!({
                    "city": "Paris",
                    "days": 3,
                    "exact": false,
                    "opts": {"unit": "c", "tags": [1, 2]},
                    "note": "line 1\nline 2",
                }),
            )],
        );

        // Inline (no framing newlines) and zero-argument calls also parse.
        assert_calls(
            parse_qwen_tool_calls(
                "<tool_call><function=ping></function></tool_call>\
                 <tool_call><function=echo><parameter=msg>hi</parameter></function></tool_call>",
                "Q",
            ),
            "",
            &[
                ("call_Q_0", "ping", json!({})),
                ("call_Q_1", "echo", json!({"msg": "hi"})),
            ],
        );

        // Truncated call (token budget hit mid-parameter) keeps the completed arguments.
        assert_calls(
            parse_qwen_tool_calls(
                "<tool_call>\n<function=wx>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3",
                "Q",
            ),
            "",
            &[("call_Q_0", "wx", json!({"city": "Paris"}))],
        );
    }

    /// Round-trip against Qwen's own chat-template renderer (`qwen_encoding::render`), covering
    /// raw strings, numbers, booleans, arrays, and objects.
    #[test]
    fn qwen_renderer_and_parser_round_trip() {
        let args = json!({
            "location": "Tokyo",
            "limit": 5,
            "verbose": true,
            "tags": ["a", "b"],
            "meta": {"k": 1},
        });
        let msgs = vec![
            json!({"role": "user", "content": "weather?"}),
            json!({
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [{
                    "type": "function",
                    "function": {
                        "name": "forecast",
                        "arguments": args.to_string(),
                    }
                }]
            }),
        ];
        let rendered = rivoli_artifact::qwen_encoding::render(
            &msgs,
            &rivoli_artifact::qwen_encoding::QwenChatOpts {
                add_generation_prompt: false,
                enable_thinking: rivoli_artifact::qwen_encoding::JinjaFlag::False,
                ..rivoli_artifact::qwen_encoding::QwenChatOpts::default()
            },
        )
        .unwrap();
        let assistant_body = rendered
            .split("<|im_start|>assistant\n")
            .nth(1)
            .unwrap()
            .trim_end_matches("<|im_end|>\n");
        // A history assistant turn replays its think block even when the generation prompt has
        // thinking disabled; the tool parser consumes the content channel, as `read_back` does.
        let (_, content) = super::super::oai::split_think(assistant_body, true);
        assert_calls(
            parse_qwen_tool_calls(content, "RQ"),
            "Checking.",
            &[("call_RQ_0", "forecast", args)],
        );
    }

    /// Unsupported markup inside `<tool_call>` (e.g. GLM `<arg_key>` or bare function names)
    /// must be refused rather than returning a call whose `function.name` contains XML markup
    /// with empty `{}` arguments.
    #[test]
    fn parse_qwen_tool_calls_refuses_unsupported_markup() {
        for bad in [
            "<tool_call>wx<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "<tool_call><function=></function></tool_call>",
            "<tool_call><function=wx><arg_key>city</arg_key><arg_value>Paris</arg_value></function></tool_call>",
            "<tool_call><function=wx><parameter=>v</parameter></function></tool_call>",
            "<tool_call><function=wx></function>junk</tool_call>",
            "<tool_call><invoke name=\"wx\"></invoke></tool_call>",
        ] {
            let (prose, calls) = parse_qwen_tool_calls(bad, "BAD");
            assert!(
                calls.is_empty(),
                "unsupported markup {bad:?} must not parse as a tool call; got {calls:?}"
            );
            assert_eq!(prose, bad);
        }
    }

    #[test]
    fn streamable_holds_back_anything_that_could_become_a_tool_call() {
        assert_eq!(streamable("plain prose"), "plain prose");
        assert_eq!(streamable("before<tool_call>wx"), "before");
        // A partial marker must not leak: the next token completes it, and `content` cannot
        // shrink once sent.
        assert_eq!(streamable("ok <tool_c"), "ok ");
        assert_eq!(streamable("ok <"), "ok ");
        // A lone `<` in prose is held one step and emitted as soon as it cannot be a marker.
        assert_eq!(streamable("a <b"), "a <b");
        assert_eq!(streamable(""), "");
    }
}
