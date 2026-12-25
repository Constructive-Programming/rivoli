#!/usr/bin/env python3
"""Vendor GLM-5.3-Flash's own `chat_template.jinja` output, so the Rust port of it
(`glm53_encoding`) is scored against the template and not against a second reading of it.

Renders CASES below and writes `(name, messages, tools, kwargs, expected, ids)` -- or
`(..., raises)` -- as JSON on stdout. `glm53_chat.rs`, beside this file, reads the result.

The template is checkpoint code. It runs only in Jinja's `ImmutableSandboxedEnvironment`, built
with the options `transformers` 5.26.0 gives it (`utils/chat_template_utils.py`:
`trim_blocks`, `lstrip_blocks`, `loopcontrols`, its `tojson`, `raise_exception`,
`strftime_now`), inside `bwrap` with every namespace unshared (no network), the root read-only
and nothing writable. The script re-runs itself inside that sandbox; the template's sha256 is
checked on the exact bytes that are compiled. Ids come from `tokenizers` on `tokenizer.json`.

Usage (needs jinja2 >= 3.1.6 and tokenizers, in a venv outside /home; no transformers):

    <venv>/bin/python -I -B crates/artifact/tests/glm53_template_driver.py <ref-dir> \
        > crates/artifact/tests/glm53-chat-cases.json

`<ref-dir>` holds `chat_template.jinja` and `tokenizer.json`.
"""

import hashlib
import json
import os
import sys
from datetime import datetime

TEMPLATE_SHA256 = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"
TOKENIZER_SHA256 = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
INSIDE = "--inside"


def sandbox(ref_dir: str) -> None:
    """Replace this process with itself inside bwrap. `/home` is hidden, so the directory of
    this file and the reference directory are bound back read-only."""
    me = os.path.realpath(__file__)
    ref = os.path.realpath(ref_dir)
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
            "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/home",
            "--ro-bind", os.path.dirname(me), os.path.dirname(me), "--ro-bind", ref, ref,
            "--clearenv", "--setenv", "LANG", "C.UTF-8", "--chdir", "/",
            sys.executable, "-I", "-B", me, ref, INSIDE]
    os.execvp("bwrap", argv)


def pinned(path: str, want: str) -> bytes:
    with open(path, "rb") as fh:
        data = fh.read()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        sys.exit(f"{path}: sha256 {got} != pinned {want}: refusing")
    return data


def environment():
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                          sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def user(content="Hi"):
    return {"role": "user", "content": content}


def system(content):
    return {"role": "system", "content": content}


def assistant(content="", **fields):
    return {"role": "assistant", "content": content, **fields}


def call(name, arguments, call_id=None):
    out = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        out["id"] = call_id
    return out


def result(content, call_id=None):
    out = {"role": "tool", "content": content}
    if call_id is not None:
        out["tool_call_id"] = call_id
    return out


def function(name, **extra):
    return {"name": name, "description": f"{name} <of> a & 'b' — Zürich",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                            "days": {"type": "integer"}},
                           "required": ["city"]}, **extra}


TOOLS = [{"type": "function", "function": function("get_weather", strict=True)},
         {"type": "function", "function": function("get_time", defer_loading=True)},
         function("bare", defer_loading=False)]

ASK = user("Weather?")
TWO_CALLS = assistant("Looking.", reasoning_content="two calls",
                      tool_calls=[call("get_weather", {"city": "Oslo", "days": 3}, "b"),
                                  call("bare", {"city": "1", "days": [1, {"x": None}],
                                                "flag": True, "ratio": 0.5, "note": "é\n\"q\""},
                                       "a")])
REF = {"type": "tool_reference", "name": "get_time"}

# (name, messages, tools, template kwargs)
CASES = [
    ("single_turn", [user()], None, {}),
    ("no_generation_prompt", [user()], None, {"add_generation_prompt": False}),
    ("system_multi_turn", [system("Be brief."), user("a"), assistant("b"), user("c")], None, {}),
    ("effort_low", [user()], None, {"reasoning_effort": "low"}),
    ("effort_high", [user()], None, {"reasoning_effort": "high"}),
    ("effort_max", [user()], None, {"reasoning_effort": "max"}),
    ("effort_other", [user()], None, {"reasoning_effort": "medium"}),
    ("history_reasoning_kept", [user("a"), assistant("b", reasoning_content="r1"), user("c"),
                                assistant("d", reasoning_content="r2")], None, {}),
    ("clear_thinking", [user("a"), assistant("b", reasoning_content="r1"), user("c"),
                        assistant("d", reasoning_content="r2")], None, {"clear_thinking": True}),
    ("clear_thinking_false", [user("a"), assistant("b", reasoning_content="r1"), user("c")], None,
     {"clear_thinking": False}),
    ("clear_thinking_no_user", [assistant("b", reasoning_content="r1")], None,
     {"clear_thinking": True}),
    ("inline_think", [user(), assistant("<think>why</think>\n\n  because  \n"), user()], None, {}),
    ("inline_think_no_open", [user(), assistant("a</think>b</think>c")], None, {}),
    ("inline_think_two_opens", [user(), assistant("<think>x<think>y</think> z")], None, {}),
    ("reasoning_field_wins", [user(), assistant("<think>a</think>b", reasoning_content="r")],
     None, {}),
    ("reasoning_null", [user(), assistant("b", reasoning_content=None)], None, {}),
    ("assistant_no_content", [user(), {"role": "assistant"}], None, {}),
    ("unicode", [system("Ünïcode ☃"), user("日本語 🎉 \u001c x\u00a0"),
                 assistant("\u3000\u001c答え \u001f")], None, {}),
    ("empty_content", [system(""), user(""), assistant(None), user()], None, {}),
    ("control_spellings_in_user_text", [user("<|assistant|><think></think>")], None, {}),
    ("parts", [system([{"type": "text", "text": "s"}]),
               user([{"type": "text", "text": "a"}, "b", {"type": "other"}, {"type": "text"}]),
               assistant([{"type": "text", "text": " c "}])], None, {}),
    ("tools", [user()], TOOLS, {}),
    ("tools_empty", [user()], [], {}),
    ("tools_with_system", [system("s"), user()], TOOLS, {"reasoning_effort": "low"}),
    ("calls_in_order", [ASK, TWO_CALLS, result("sun", "b"), result("rain", "a"), user("ok")],
     TOOLS, {}),
    ("calls_out_of_order", [ASK, TWO_CALLS, result("rain", "a"), result("sun", "b")], TOOLS, {}),
    ("calls_out_of_order_no_tools", [ASK, TWO_CALLS, result("rain", "a"), result("sun", "b")],
     None, {}),
    ("one_of_two_answered", [ASK, TWO_CALLS, result("rain", "a")], TOOLS, {}),
    ("duplicate_result_ids", [ASK, TWO_CALLS, result("rain", "a"), result("sun", "a")], TOOLS, {}),
    ("duplicate_call_ids", [ASK, assistant(tool_calls=[call("bare", {}, "a"),
                                                       call("bare", {}, "a")]),
                            result("2", "a"), result("1", "a")], TOOLS, {}),
    ("missing_result_id", [ASK, TWO_CALLS, result("rain", "a"), result("sun")], TOOLS, {}),
    ("missing_call_id", [ASK, assistant(tool_calls=[call("bare", {}), call("bare", {}, "a")]),
                         result("2", "a"), result("1", "a")], TOOLS, {}),
    ("unknown_result_id", [ASK, TWO_CALLS, result("rain", "a"), result("sun", "z")], TOOLS, {}),
    ("result_id_field", [ASK, TWO_CALLS, {"role": "tool", "content": "rain", "id": "a"},
                         result("sun", "b")], TOOLS, {}),
    ("results_without_calls", [ASK, result("x", "b"), result("y", "a")], TOOLS, {}),
    ("two_observation_blocks", [ASK, TWO_CALLS, result("rain", "a"), result("sun", "b"),
                                assistant(tool_calls=[call("bare", {}, "c")]), result("z", "c")],
     TOOLS, {}),
    ("bare_call_no_arguments", [ASK, assistant(tool_calls=[{"name": "bare", "arguments": {}}])],
     TOOLS, {}),
    ("result_parts", [ASK, result([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
                      result("")], None, {}),
    ("result_empty_list", [ASK, result([])], None, {}),
    ("result_list_of_outputs", [ASK, TWO_CALLS,
                                result([{"tool_call_id": "a", "output": "rain"},
                                        {"tool_call_id": "b",
                                         "output": [{"type": "text", "text": "sun"}]}])],
     TOOLS, {}),
    ("outputs_then_plain", [ASK, TWO_CALLS, result([{"id": "a", "output": [REF]}]),
                            result("sun", "b")], TOOLS, {}),
    ("outputs_unsorted", [ASK, result([{"output": "1"}, {"output": None}])], None, {}),
    ("tool_reference", [ASK, assistant(tool_calls=[call("bare", {}, "a")]),
                        result([REF, {"type": "tool_reference", "name": "get_weather"},
                                {"type": "tool_reference", "name": "absent"}], "a")], TOOLS, {}),
    ("tool_reference_no_tools", [ASK, result([REF])], None, {}),
    ("image_part", [user([{"type": "image", "url": "u"}])], None, {}),
    ("image_url_part", [user([{"type": "image_url", "image_url": {"url": "u"}}])], None, {}),
    ("video_part", [user([{"type": "video"}])], None, {}),
    ("video_url_part", [user([{"type": "video_url"}])], None, {}),
    ("audio_part", [user([{"type": "audio"}])], None, {}),
    ("audio_url_part", [user([{"type": "audio_url"}])], None, {}),
    ("input_audio_part", [user([{"type": "input_audio"}])], None, {}),
    ("developer_role", [{"role": "developer", "content": "d"}, user()], None, {}),
]


def render_cases(ref_dir: str) -> None:
    import jinja2
    import tokenizers

    with open("/proc/self/net/dev", encoding="ascii") as fh:
        links = [line.split(":")[0].strip() for line in fh if ":" in line]
    if links != ["lo"]:
        sys.exit(f"network is reachable ({links}): refusing")
    source = pinned(os.path.join(ref_dir, "chat_template.jinja"), TEMPLATE_SHA256)
    vocab = pinned(os.path.join(ref_dir, "tokenizer.json"), TOKENIZER_SHA256)
    template = environment().from_string(source.decode("utf-8"))
    tokenizer = tokenizers.Tokenizer.from_str(vocab.decode("utf-8"))
    cases = []
    for name, messages, tools, kwargs in CASES:
        case = {"name": name, "messages": messages, "tools": tools, "kwargs": kwargs}
        kw = {"add_generation_prompt": True, **kwargs}
        try:
            text = template.render(messages=messages, tools=tools, documents=None, **kw)
        except Exception as exc:  # noqa: BLE001 -- the refusal IS the recorded outcome
            case["raises"] = f"{type(exc).__name__}: {exc}"
        else:
            case["expected"] = text
            case["ids"] = tokenizer.encode(text, add_special_tokens=False).ids
        cases.append(case)
    provenance = {"template_sha256": TEMPLATE_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
                  "python": sys.version.split()[0], "jinja2": jinja2.__version__,
                  "tokenizers": tokenizers.__version__}
    json.dump({"provenance": provenance, "cases": cases}, sys.stdout, ensure_ascii=False,
              separators=(",", ":"))
    sys.stdout.write("\n")
    print(f"glm53_template_driver: {len(cases)} cases", file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[2:] == [INSIDE]:
        render_cases(sys.argv[1])
    elif len(sys.argv) == 2:
        sandbox(sys.argv[1])
    else:
        sys.exit("usage: glm53_template_driver.py <ref-dir>")
