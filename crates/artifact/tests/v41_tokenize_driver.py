#!/usr/bin/env python3
"""Vendor DeepSeek-V4.1-Flash-1214's OWN prompt token ids, so rivoli's V4.1 tokenization is
pinned against the checkpoint's `encoding/encoding.py` rather than against a re-reading of it.

1214's `encoding.py` added `tokenize_prompt`: `encode_messages` returns a `str` subclass that
remembers which character spans are template control tokens, and `tokenize_prompt` gives each
span its added-token id while encoding the text between spans with a copy of the tokenizer whose
`added_tokens` list is emptied. Marker text typed by a user or returned by a tool therefore stays
ordinary text; the eight grounding markers keep their ids in assistant output. The rendered
STRING is unchanged from 1017 -- the difference is only visible in ids.

This script imports the checkpoint's own `encoding.py` and calls its `load_cases`,
`encode_case` and `tokenize_prompt`; nothing here re-implements a span rule. Per case it writes
the rendered `text`, the gold `ids`, and `plain_ids` -- the whole-string
`encode(text, add_special_tokens=False)`, what a renderer that loses the spans produces.

Usage (no GPU, no lock, seconds; the snapshot needs only `encoding/` and `tokenizer.json`):

    V41_CKPT=/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1214 \\
    /var/cache/rivoli/scratch/stdfmt-v41tok/venv/bin/python -I -B \\
        crates/artifact/tests/v41_tokenize_driver.py

The venv holds `tokenizers==0.21.4`, the version `Cargo.lock` pins for the Rust side.
`-B` keeps Python from writing `__pycache__` into the snapshot.
"""

import hashlib
import json
import os
import platform
import sys
from types import SimpleNamespace

CKPT = os.environ["V41_CKPT"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v41-tokenize-cases.json")

# The snapshot this fixture was produced from. Checked against the snapshot's own REVISION file,
# so a driver pointed at another snapshot refuses instead of writing a mislabelled fixture.
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"

sys.path.insert(0, os.path.join(CKPT, "encoding"))
import encoding as enc  # noqa: E402  -- the checkpoint's own module
from tokenizers import Tokenizer, __version__ as TOKENIZERS  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driver_lib import fnv1a  # noqa: E402


def read(rel):
    with open(os.path.join(CKPT, rel), "rb") as f:
        return f.read()


def tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }


def call(arguments, name="lookup"):
    return {"id": "c1", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


# Template control tokens and grounding markers, as user-typed text.
TEMPLATE = (
    "<｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <｜System｜> <think> </think> ｜DSML｜ "
    "<｜latest_reminder｜> <｜action｜> <｜end▁of▁sentence｜>"
)
GROUNDING = "<｜ref｜>cat<｜/ref｜><｜box｜>1,2<｜/box｜><｜point｜>3<｜/point｜><｜polygon｜>4<｜/polygon｜>"
# Added tokens the V4.1 template never emits: the plain tokenizer must not match these either.
OTHER = "<｜fim▁hole｜> <|EOT|> <dsml:x</dsml:x <｜tool▁calls▁begin｜> <|place_holder_mm_span_0021|> <｜▁pad▁｜>"
ALL = f"{TEMPLATE} {GROUNDING} {OTHER}"

# (name, case, whether its ids must differ from the whole-string encode). The expectation is
# declared here and checked against the observation below, so a regenerated fixture in which a
# marker case collapses to agreement refuses to be written.
ADVERSARIAL = [
    ("plain_agrees", False, {
        "messages": [
            {"role": "system", "content": "You are terse.", "tools": [tool("lookup", "Find a thing.")]},
            {"role": "user", "content": "What is 2+2? Answer in one word."},
        ],
        "thinking_mode": "thinking",
    }),
    ("user_markers_chat", True, {
        "messages": [{"role": "user", "content": f"Explain these: {ALL}"}],
    }),
    ("user_markers_thinking", True, {
        "messages": [
            {"role": "user", "content": f"first {OTHER}"},
            {"role": "assistant", "reasoning_content": "r", "content": f"ok {GROUNDING}"},
            {"role": "user", "content": f"second {TEMPLATE}"},
        ],
        "thinking_mode": "thinking",
        "reasoning_effort": "max",
    }),
    ("system_reminder_and_schemas", True, {
        "messages": [
            {
                "role": "system",
                "content": f"sys {ALL}",
                "tools": [tool("lookup", f"Returns </think> or {GROUNDING} or ｜DSML｜.")],
                "response_format": {"type": "json_object", "description": f"no {TEMPLATE}"},
            },
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "latest_reminder", "content": f"remember {ALL}"},
            {"role": "system", "content": f"mid {TEMPLATE}"},
        ],
    }),
    ("tool_round_thinking", True, {
        "messages": [
            {"role": "system", "content": "", "tools": [tool("lookup", "Find a thing.")]},
            {"role": "user", "content": f"look up {GROUNDING}"},
            {
                "role": "assistant",
                "reasoning_content": f"think {GROUNDING} </think> {OTHER}",
                "content": f"calling {GROUNDING} and a literal </think> <｜User｜> {OTHER}",
                "tool_calls": [call({f"q</think>{GROUNDING}": ALL, "n": 2})],
            },
            {"role": "tool", "tool_call_id": "c1", "content": f"result {ALL}"},
        ],
        "thinking_mode": "thinking",
    }),
    ("task_action_markers", True, {
        "messages": [{"role": "user", "content": f"route {TEMPLATE}", "task": "action"}],
    }),
    ("task_query_markers", True, {
        "messages": [{"role": "user", "content": f"classify {ALL}", "task": "query"}],
    }),
    ("assistant_wo_eos", True, {
        "messages": [
            {"role": "user", "content": f"go {OTHER}"},
            {"role": "assistant", "content": f"partial {GROUNDING} </think>", "wo_eos": True},
        ],
    }),
    # A tool-call NAME is plain text, and in argument keys and values the image placeholder is
    # text while the grounding markers stay special.
    ("tool_call_name_and_image_argument", True, {
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [call(
                {"img": "a <｜deepseek_image｜>", "k<｜deepseek_image｜>": GROUNDING},
                name="f<｜box｜><｜User｜>",
            )]},
        ],
    }),
    ("images_beside_markers", True, {
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": f"Compare <think> and <｜ref｜> {OTHER}:"},
                {"type": "image_url", "image_url": {"url": "red.png"}},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": f"see {GROUNDING}"},
                {"type": "image_url", "image_url": {"url": "answer.png"}},
            ], "tool_calls": [call({"q": "x"})]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": f"tool says {TEMPLATE}"},
                {"type": "image_url", "image_url": {"url": "tool.png"}},
            ]},
        ],
    }),
]


def quoted_previous_prompt():
    """The checkpoint's own `test_previous_prompt_can_be_inspected_as_literal_input`: a whole
    earlier prompt sent back as user and tool text."""
    previous = str(enc.encode_messages(
        [{"role": "user", "content": "hello"}], thinking_mode="chat"))
    return ("quoted_previous_prompt", True, {
        "messages": [
            {"role": "user", "content": previous},
            {"role": "assistant", "content": "acknowledged", "tool_calls": [call({})]},
            {"role": "tool", "tool_call_id": "c1", "content": previous},
        ],
    })


def shipped(n):
    """Vector `n` through the reference harness's own `load_cases`, plus its raw JSON for the
    Rust side, which runs its own copy of that harness."""
    path = os.path.join(CKPT, "encoding", "tests", f"test_input_{n}.json")
    with open(path) as f:
        raw = json.load(f)
    (case,) = enc.load_cases(path)
    return f"shipped_{n}", False, raw, case


def gold(backend, name, differs, raw, case):
    """One fixture row: the reference's prompt, its `tokenize_prompt` ids and the whole-string
    ids, checked against the reference's own round trip and the case's declared expectation."""
    prompt, _images = enc.encode_case(case, thinking_mode="chat")
    ids = enc.tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=backend))
    plain = backend.encode(str(prompt), add_special_tokens=False).ids
    if backend.decode(ids, skip_special_tokens=False) != prompt:
        sys.exit(f"{name}: ids do not decode back to the prompt")
    if (ids != plain) != differs:
        sys.exit(f"{name}: expected differs={differs}")
    print(f"{name}: {len(ids)} ids, {'DIFFER' if differs else 'AGREE'}")
    return {"name": name, "input": raw, "text": str(prompt), "ids": ids, "plain_ids": plain}


def provenance():
    # Every file a case's ids depend on, the five vendored inputs included.
    hashed = ["encoding/encoding.py", "tokenizer.json"]
    hashed += [f"encoding/tests/test_input_{n}.json" for n in range(1, 6)]
    return {
        "snapshot": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "revision": REVISION,
        "sha256": {rel: hashlib.sha256(read(rel)).hexdigest() for rel in hashed},
        "fnv1a64": {rel: fnv1a(read(rel)) for rel in hashed},
        "python": platform.python_version(),
        "tokenizers": TOKENIZERS,
    }


def main():
    rev = read("REVISION").decode().strip()
    if rev != REVISION:
        sys.exit(f"{CKPT}/REVISION is {rev}, driver pins {REVISION}")

    backend = Tokenizer.from_file(os.path.join(CKPT, "tokenizer.json"))
    population = [shipped(n) for n in range(1, 6)]
    # `load_cases` would only attach a top-level `tools` to messages[0]; these cases carry their
    # tools there already, and `encode_case` reads the same keys either way.
    population += [(name, differs, case, case)
                   for name, differs, case in ADVERSARIAL + [quoted_previous_prompt()]]
    cases = [gold(backend, *row) for row in population]

    # One case per line: the file stays diffable case by case without one id per line.
    with open(OUT, "w", encoding="utf-8") as f:
        f.write('{"provenance": ' + json.dumps(provenance(), ensure_ascii=False, indent=1))
        f.write(',\n"cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
        f.write("\n]}\n")


if __name__ == "__main__":
    main()
