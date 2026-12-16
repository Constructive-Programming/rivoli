//! Tools and tool calls: `_normalize_tools`, `_render_tools_block`, `_tool_call_segments`,
//! `_tc_fields` and `_normalize_arguments`.

use super::{Writer, numbers, string_or_absent};
use crate::py_str;
use crate::tokenizer::{json_truthy, python_json};
use crate::tool_call_markup::function_block;
use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value, json};

const TOOL_CALL_OPEN: &str = "<tool_call>\n";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// `_render_tools_block`'s prose before the schemas.
const TOOLS_PREAMBLE: &str = "# Tools\n\n\
    You may call one or more functions to assist with the user query.\n\n\
    You are provided with function signatures within <tools></tools> XML tags:\n\
    <tools>\n";

/// `_render_tools_block`'s prose after the schemas.
const TOOLS_FORMAT_INTRO: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";

/// The call-format example. Data, not scaffolding: only `<tool_call>` has control ids, and the
/// function and parameter markup is plain text (upstream's comment).
const TOOL_CALL_EXAMPLE: &str = "<function={function-name}>\n\
    <parameter={parameter-name}>\n\
    {parameter-value}\n\
    </parameter>\n\
    </function>\n";

/// `_normalize_tools`: a falsy `tools` is none; otherwise each spec becomes
/// `{"type": "function", "function": …}`, an already-wrapped one kept whole.
pub(super) fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>> {
    let Some(tools) = tools.filter(|t| json_truthy(t)) else {
        return Ok(Vec::new());
    };
    // Python iterates whatever it was given; a truthy non-list yields keys or characters that
    // `_normalize_tools` then refuses, so refusing the container says the same thing sooner.
    let Value::Array(specs) = tools else {
        bail!("unsupported tool spec: {tools}");
    };
    specs.iter().map(tool_spec).collect()
}

fn tool_spec(spec: &Value) -> Result<Value> {
    let Value::Object(m) = spec else {
        bail!("unsupported tool spec: {spec}");
    };
    numbers::require_python_repr(spec)?;
    let wrapped = m.get("type").and_then(Value::as_str) == Some("function");
    Ok(match m.get("function") {
        Some(_) if wrapped => spec.clone(),
        Some(function) => json!({"type": "function", "function": function}),
        None => json!({"type": "function", "function": spec}),
    })
}

/// `_render_tools_block`: each schema is one data segment, so a control spelling in a
/// description stays text.
pub(super) fn tools_block(w: &mut Writer, tools: &[Value]) {
    w.sp(TOOLS_PREAMBLE);
    for tool in tools {
        w.dt(python_json(tool));
        w.sp("\n");
    }
    w.sp(TOOLS_FORMAT_INTRO);
    w.sp(TOOL_CALL_OPEN);
    w.dt(TOOL_CALL_EXAMPLE);
    w.sp(TOOL_CALL_CLOSE);
}

/// `m.get("tool_calls") or []`, refusing the truthy non-list Python would iterate by key.
pub(super) fn calls(tool_calls: Option<&Value>) -> Result<&[Value]> {
    match tool_calls {
        Some(v) if json_truthy(v) => v
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| anyhow!("tool_calls is not a list: {v}")),
        _ => Ok(&[]),
    }
}

/// `_tool_call_segments`: the whole body between the two control tokens is ONE data segment,
/// so its ids are those of the rendered text tokenized continuously (upstream's comment:
/// splitting `<function=` from the name would give `=` + `bash` where training saw `=b` +
/// `ash`).
pub(super) fn call(w: &mut Writer, call: &Value) -> Result<()> {
    let (name, arguments) = call_fields(call)?;
    let pairs = argument_pairs(arguments)?;
    pairs
        .iter()
        .try_for_each(|(_, v)| numbers::require_python_repr(v))?;
    let body = function_block(name, pairs.iter().map(|(k, v)| (k.as_str(), v)));
    w.sp(TOOL_CALL_OPEN);
    w.dt(body);
    w.sp(TOOL_CALL_CLOSE);
    Ok(())
}

/// `_tc_fields`: the OpenAI `function` envelope when it is an object, the bare call otherwise.
fn call_fields(call: &Value) -> Result<(&str, Option<&Value>)> {
    let Value::Object(m) = call else {
        bail!("tool call is not an object: {call}");
    };
    let source = match m.get("function") {
        Some(Value::Object(function)) => function,
        _ => m,
    };
    let name = string_or_absent(source.get("name"), "tool call name")?;
    Ok((name, source.get("arguments")))
}

/// `_normalize_arguments` with `strict_arguments` on (upstream's constructor sets it): a JSON
/// string is parsed and then judged like the value it holds, an object gives its items in
/// order, a list of objects gives every item of each, and anything else refuses.
fn argument_pairs(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    match arguments {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(raw)) => parsed_pairs(raw),
        Some(v) => value_pairs(v),
    }
}

fn parsed_pairs(raw: &str) -> Result<Vec<(String, Value)>> {
    let s = py_str::strip(raw);
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let v: Value =
        serde_json::from_str(s).map_err(|_| anyhow!("tool arguments not valid JSON: {raw:?}"))?;
    match v {
        Value::Number(_) if is_integer_literal(s) => Err(unsupported_type("int")),
        v => value_pairs(&v),
    }
}

/// A JSON number token with no fraction and no exponent, which `json.loads` makes an `int`
/// whatever `serde_json` made of it: `-0` is a float `-0.0` to `serde_json`, and so is an
/// integer literal past `u64`. Only a number reaches here, so the stripped text is its token.
fn is_integer_literal(token: &str) -> bool {
    !token.contains(['.', 'e', 'E'])
}

/// Upstream's `f"unsupported arguments type: {type(arguments)}"`, for a class name.
fn unsupported_type(class: &str) -> anyhow::Error {
    anyhow!("unsupported arguments type: <class '{class}'>")
}

fn value_pairs(v: &Value) -> Result<Vec<(String, Value)>> {
    match v {
        Value::Object(m) => Ok(object_pairs(m)),
        Value::Array(items) => {
            let per_item: Vec<_> = items
                .iter()
                .map(list_element_pairs)
                .collect::<Result<_>>()?;
            Ok(per_item.concat())
        }
        other => Err(unsupported_type(python_type(other))),
    }
}

/// The class name `type(v)` prints for a value. For arguments sent as a JSON string,
/// `parsed_pairs` has already named an integer literal from its token; for an already-parsed
/// `Value` the literal is gone, so an integer `serde_json` held as a float (`-0`, past `u64`)
/// is named `float` where Python's `json.loads` would have made it an `int`.
fn python_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn list_element_pairs(item: &Value) -> Result<Vec<(String, Value)>> {
    match item {
        Value::Object(m) => Ok(object_pairs(m)),
        other => bail!("list argument element must be dict, got {other}"),
    }
}

fn object_pairs(m: &Map<String, Value>) -> Vec<(String, Value)> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}
