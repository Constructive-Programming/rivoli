//! The turn renderers: `encode`'s loop and generation prompt, `_render_system`, `_render_user`,
//! `_render_tool`, `_render_assistant`, `_render_content` and `_reasoning_to_text`.

use super::thinking::{ChatArgs, Effort};
use super::turns::{Role, Turn};
use super::{ChatSegment, Writer, checked_text, string_or_absent, tool_calls};
use crate::py_str;
use anyhow::{Result, bail};
use serde_json::{Map, Value};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// `_render_tool` closes with a newline before `<|im_end|>`; `_render_user` does not.
const TOOL_END_PAD: &str = "\n";

/// The part types upstream renders as vision and audio placeholders, refused here: v1 is
/// text-only (decision D5 of `docs/investigations/qwen4-35b-a3b-port.md` §5).
const MEDIA_PART_TYPES: [&str; 6] = [
    "image",
    "image_url",
    "video",
    "video_url",
    "audio",
    "audio_url",
];

/// `encode` after normalisation. The effort system turn always leads (every effort has an
/// instruction), so tools always attach to it: upstream's branch that synthesises an empty
/// system turn for tools is unreachable and is not ported.
pub(super) fn conversation(
    turns: &[Turn<'_>],
    tools: &[Value],
    args: &ChatArgs,
) -> Result<Vec<ChatSegment>> {
    let mut w = Writer::default();
    let instruction = Value::String(args.effort.instruction());
    w.system(Some(&instruction), tools)?;
    for turn in turns {
        w.turn(turn)?;
    }
    if args.add_generation_prompt {
        w.generation_prompt(args.effort);
    }
    Ok(w.segs)
}

impl Writer {
    fn turn(&mut self, turn: &Turn<'_>) -> Result<()> {
        match turn.role {
            Role::System => self.system(turn.content, &[]),
            Role::User | Role::Tool => self.wrapped(turn),
            Role::Assistant => self.assistant(turn),
        }
    }

    /// `_render_system`: content, then (on the turn tools attach to) a separator only if the
    /// content rendered text, then the tools block.
    fn system(&mut self, content: Option<&Value>, tools: &[Value]) -> Result<()> {
        self.open(Role::System);
        let mut body = Writer::default();
        body.content(content)?;
        let rendered = !body.segs.is_empty();
        self.segs.append(&mut body.segs);
        if !tools.is_empty() {
            if rendered {
                self.sp("\n\n");
            }
            tool_calls::tools_block(self, tools);
        }
        self.sp(format!("{IM_END}\n"));
        Ok(())
    }

    /// `<|im_start|>ROLE\n`, the opener every turn and the generation prompt share.
    fn open(&mut self, role: Role) {
        self.sp(format!("{IM_START}{}\n", role.wire()));
    }

    /// `_render_user` and `_render_tool`: the same frame, except for [`TOOL_END_PAD`].
    /// Association ids are not rendered.
    fn wrapped(&mut self, turn: &Turn<'_>) -> Result<()> {
        self.open(turn.role);
        self.content(turn.content)?;
        let pad = if turn.role == Role::Tool {
            TOOL_END_PAD
        } else {
            ""
        };
        self.sp(format!("{pad}{IM_END}\n"));
        Ok(())
    }

    /// `_render_assistant`: exactly one tight think block, then the trimmed content, then the
    /// calls, then `<|im_end|>` and its newline as two scaffolding segments.
    fn assistant(&mut self, turn: &Turn<'_>) -> Result<()> {
        let mut body = Writer::default();
        body.content(turn.content)?;
        trim_outer(&mut body.segs);
        let reasoning = reasoning_text(turn.reasoning)?;
        self.open(Role::Assistant);
        self.sp(THINK_OPEN);
        self.dt(py_str::strip(&reasoning));
        self.sp(THINK_CLOSE);
        self.segs.append(&mut body.segs);
        for call in tool_calls::calls(turn.tool_calls)? {
            tool_calls::call(self, call)?;
        }
        self.sp(IM_END);
        self.sp("\n");
        Ok(())
    }

    /// The generation prefix: adaptive by default (the next token may be `</think>`), and with
    /// effort `off` the empty think block pre-filled, with no padding newline.
    fn generation_prompt(&mut self, effort: Effort) {
        self.open(Role::Assistant);
        self.sp(THINK_OPEN);
        if effort == Effort::Off {
            self.sp(THINK_CLOSE);
        }
    }

    /// `_render_content`: nothing, a string, a list of parts, or anything else `json.dumps`'d —
    /// all as data.
    fn content(&mut self, content: Option<&Value>) -> Result<()> {
        match content {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => self.dt(s.as_str()),
            Some(Value::Array(parts)) => return parts.iter().try_for_each(|p| self.part(p)),
            Some(other) => self.dt(checked_text(other)?),
        }
        Ok(())
    }

    fn part(&mut self, part: &Value) -> Result<()> {
        match part {
            Value::String(s) => self.dt(s.as_str()),
            Value::Object(m) => self.typed_part(m)?,
            other => bail!("content part is neither a string nor an object: {other}"),
        }
        Ok(())
    }

    /// A typed part: text (a missing or null `text` renders nothing, as `_dt` skips a falsy
    /// one), a media type refused by name, anything else refused as upstream does.
    fn typed_part(&mut self, m: &Map<String, Value>) -> Result<()> {
        let kind = m.get("type");
        match kind.and_then(Value::as_str) {
            Some("text") => {
                let text = m.get("text").filter(|v| !v.is_null());
                self.dt(string_or_absent(text, "content part text")?);
            }
            Some(media) if MEDIA_PART_TYPES.contains(&media) => {
                bail!("unsupported media content part {media:?}: this engine is text-only")
            }
            _ => bail!(
                "unsupported content part type: {}",
                kind.map_or_else(|| "None".to_owned(), Value::to_string)
            ),
        }
        Ok(())
    }
}

/// Upstream canonicalises only the OUTER boundaries of the content: leading whitespace off the
/// first segments until one keeps text, trailing off the last likewise, so a regenerated
/// history re-encodes to the same prefix. Its stop at a control segment cannot fire here, since
/// media is refused and content is all data; segments the trim empties are dropped, which
/// changes no id.
fn trim_outer(segs: &mut Vec<ChatSegment>) {
    trim_until_text(segs.iter_mut(), py_str::lstrip);
    trim_until_text(segs.iter_mut().rev(), py_str::rstrip);
    segs.retain(|s| !s.text.is_empty());
}

/// Trim each segment in `order` until one keeps text.
fn trim_until_text<'s>(order: impl Iterator<Item = &'s mut ChatSegment>, trim: fn(&str) -> &str) {
    for s in order {
        s.text = trim(&s.text).to_owned();
        if !s.text.is_empty() {
            break;
        }
    }
}

/// `_reasoning_to_text`: a string verbatim, a list of parts concatenated (a text part, typed
/// `text` or untyped, gives its `text`; any other part is `json.dumps`'d), anything else
/// `json.dumps`'d. `None` is the empty think block.
fn reasoning_text(reasoning: Option<&Value>) -> Result<String> {
    match reasoning {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => parts.iter().map(reasoning_part).collect(),
        Some(other) => checked_text(other),
    }
}

fn reasoning_part(part: &Value) -> Result<String> {
    let text_typed = match part.get("type") {
        None | Some(Value::Null) => true,
        Some(t) => t == "text",
    };
    match part {
        Value::Object(m) if text_typed => {
            Ok(string_or_absent(m.get("text"), "reasoning part text")?.to_owned())
        }
        other => checked_text(other),
    }
}
