//! `normalize_messages` and `_reorder_tool_results`: messages read into borrowed turns, roles
//! checked and aliased, historical reasoning dropped on request, tool results reordered to their
//! calls. Nothing is copied: upstream deep-copies so it can mutate, and a borrowed view whose
//! rewrites are fields serves the same purpose.

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// `SUPPORTED_ROLES`, after `developer` is rendered as `system`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    const ALL: [Role; 4] = [Role::System, Role::User, Role::Assistant, Role::Tool];

    /// The spelling on the wire and in the rendered `<|im_start|>ROLE` header.
    pub(super) fn wire(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Upstream's one role alias, rendered as a system turn.
const DEVELOPER: &str = "developer";

/// One message as rendering reads it. `reasoning` already resolves the `reasoning` alias and
/// a tool turn's `call_id` the `id` fallback, each only when the primary key is ABSENT, as
/// Python's `"k" not in m` and `m.get(k, default)` decide (a present `null` wins). `call_id` is
/// the match key ([`call_key`]).
pub(super) struct Turn<'m> {
    pub role: Role,
    pub content: Option<&'m Value>,
    pub reasoning: Option<&'m Value>,
    pub tool_calls: Option<&'m Value>,
    call_id: Option<String>,
}

/// `normalize_messages`: read and check every turn, drop reasoning before the last user turn
/// when `preserve_thinking` is false, then reorder tool results.
pub(super) fn normalize(messages: &[Value], preserve_thinking: bool) -> Result<Vec<Turn<'_>>> {
    let mut turns = messages
        .iter()
        .map(Turn::read)
        .collect::<Result<Vec<_>>>()?;
    if !preserve_thinking {
        drop_history_reasoning(&mut turns);
    }
    reorder_tool_results(turns)
}

impl<'m> Turn<'m> {
    fn read(message: &'m Value) -> Result<Self> {
        let Value::Object(m) = message else {
            bail!("message is not an object: {message}");
        };
        let role = role(m.get("role"))?;
        let call_id = match role {
            Role::Tool => call_key(key_or_alias(m, "tool_call_id", "id"))?,
            _ => None,
        };
        Ok(Self {
            role,
            content: m.get("content"),
            reasoning: key_or_alias(m, "reasoning_content", "reasoning"),
            tool_calls: m.get("tool_calls"),
            call_id,
        })
    }
}

fn key_or_alias<'m>(m: &'m Map<String, Value>, key: &str, alias: &str) -> Option<&'m Value> {
    m.get(key).or_else(|| m.get(alias))
}

fn role(v: Option<&Value>) -> Result<Role> {
    let Some(v) = v else {
        bail!("message has no role");
    };
    v.as_str()
        .map(|r| {
            if r == DEVELOPER {
                Role::System.wire()
            } else {
                r
            }
        })
        .and_then(|r| Role::ALL.into_iter().find(|role| role.wire() == r))
        .ok_or_else(|| {
            anyhow!("unsupported message role: {v}, expected (system, user, assistant, tool)")
        })
}

/// A tool or system message does not begin a new user task, so the boundary is the last USER
/// turn; with none, all reasoning is kept (upstream's own comment).
fn drop_history_reasoning(turns: &mut [Turn<'_>]) {
    let Some(last_user) = turns.iter().rposition(|t| t.role == Role::User) else {
        return;
    };
    for t in &mut turns[..last_user] {
        if t.role == Role::Assistant {
            t.reasoning = None;
        }
    }
}

/// `_reorder_tool_results`: each run of consecutive tool turns is put in the order of the most
/// recent assistant's `tool_calls`, matched by id; a run with any unmatched member is left as
/// it came.
fn reorder_tool_results(turns: Vec<Turn<'_>>) -> Result<Vec<Turn<'_>>> {
    let mut out = Vec::with_capacity(turns.len());
    let mut index = HashMap::new();
    let mut rest = turns.into_iter().peekable();
    while let Some(turn) = rest.next() {
        if turn.role != Role::Tool {
            if turn.role == Role::Assistant {
                index = call_index(turn.tool_calls)?;
            }
            out.push(turn);
            continue;
        }
        let mut run = vec![turn];
        while let Some(next) = rest.next_if(|t| t.role == Role::Tool) {
            run.push(next);
        }
        out.extend(order_run(run, &index));
    }
    Ok(out)
}

/// `_tool_call_id_index`: call id to its position. Every list entry advances the position,
/// id-less entries are skipped, and a duplicate id keeps its first occurrence.
fn call_index(tool_calls: Option<&Value>) -> Result<HashMap<String, usize>> {
    let mut index = HashMap::new();
    let Some(Value::Array(calls)) = tool_calls else {
        return Ok(index);
    };
    for (position, call) in calls.iter().enumerate() {
        if let Some(key) = call_key(call.get("id"))? {
            index.entry(key).or_insert(position);
        }
    }
    Ok(index)
}

/// The key upstream matches a call id by, `str(id)`, for the two id types whose `str()` this
/// port reproduces exactly: a string is itself and an integer its decimal digits. Null and
/// absent are no id (upstream's `is None`). Anything else refuses: `str()` would equate `true`
/// with `"True"` and `1.0` with `"1.0"`, and keying by another rendering would reorder where
/// upstream does not, or not where it does.
fn call_key(id: Option<&Value>) -> Result<Option<String>> {
    match id {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => Ok(Some(n.to_string())),
        Some(other) => bail!("tool call id {other} is neither a string nor an integer"),
    }
}

/// One run, sorted by call position when every member matched. The sort is stable, which is
/// upstream's `(position, offset)` key: two results for one call keep their arrival order.
fn order_run<'m>(run: Vec<Turn<'m>>, index: &HashMap<String, usize>) -> Vec<Turn<'m>> {
    let position = |t: &Turn<'_>| t.call_id.as_ref().and_then(|id| index.get(id).copied());
    let positions: Option<Vec<usize>> = run.iter().map(position).collect();
    let Some(positions) = positions else {
        return run;
    };
    let mut keyed: Vec<_> = positions.into_iter().zip(run).collect();
    keyed.sort_by_key(|(p, _)| *p);
    keyed.into_iter().map(|(_, t)| t).collect()
}
