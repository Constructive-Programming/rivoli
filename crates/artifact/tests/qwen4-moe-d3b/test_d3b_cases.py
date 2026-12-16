"""Self-test for d3b_cases.py. Deviceless, and it never touches the checkpoint's encoder:

    <venv>/bin/python -I -B test_d3b_cases.py --work <abs scratch dir> --d3a-dir <abs dir of d3a_ids.py>

A FAKE encoder with the public surface of encoding_qwen4.py is written into --work, its sha256
passed as the pin for this test only, and driven through the driver's own load, adapter, case,
census and scoring code over a tiny tiktoken vocabulary. Plants are data: each is a broken variant
of the clean inputs that must redden with a SPECIFIC message fragment (the assertion the driver
added), so a plant that reddens for another reason is itself a failure. The clean variant must pass.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import tiktoken

HERE = Path(__file__).resolve().parent

FAKE_ENCODER = '''"""FAKE encoder for test_d3b_cases.py: the surface of encoding_qwen4.py the driver uses."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EncodeSegment:
    text: str
    allow_special: bool
    tag: str = ""


class Qwen4ChatEncoder:
    THINKING_MAPPING = {
        (None, None): "high", (None, "off"): "off", (None, "low"): "low", (None, "high"): "high",
        (None, "xhigh"): "xhigh", (False, None): "off", (False, "off"): "off", (False, "low"): None,
        (False, "high"): None, (False, "xhigh"): None, (True, None): "high", (True, "off"): None,
        (True, "low"): "low", (True, "high"): "high", (True, "xhigh"): "xhigh",
    }

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def encode(self, messages, tools=None, *, add_generation_prompt=False, enable_thinking=None,
               reasoning_effort=None, preserve_thinking=True):
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}")
        effort = self.THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if effort is None:
            raise ValueError("conflict thinking settings")
        segs = [EncodeSegment("<|im_start|>system\\n", True), EncodeSegment(f"effort {effort}", False),
                EncodeSegment("<|im_end|>\\n", True)]
        for m in messages:
            segs += [EncodeSegment(f"<|im_start|>{m['role']}\\n", True), EncodeSegment(str(m["content"]), False),
                     EncodeSegment("", False), EncodeSegment("<|im_end|>\\n", True)]
        if add_generation_prompt:
            segs.append(EncodeSegment("<|im_start|>assistant\\n<think>", True))
        return segs


def parse_assistant_response_ids(token_ids, tokenizer):
    controls = {}
    for tag in ("<think>", "</think>", "<|im_end|>"):
        encoded = tokenizer.tokenize_segment(tag, allow_special=True)
        if len(encoded) != 1:
            raise ValueError(f"{tag!r} must encode to one control token ID")
        controls[tag] = encoded[0]
    ids = list(token_ids)
    if controls["<|im_end|>"] in ids:
        ids = ids[: ids.index(controls["<|im_end|>"])]
    reasoning, start = None, 0
    if ids and ids[0] == controls["<think>"]:
        if controls["</think>"] not in ids:
            raise ValueError("incomplete assistant block: missing </think> control ID")
        close = ids.index(controls["</think>"])
        reasoning, start = tokenizer.decode(ids[1:close]), close + 1
    return {"reasoning_content": reasoning, "content": tokenizer.decode(ids[start:]) or None, "tool_calls": []}
'''

SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
USER = {"role": "user", "content": "hi <think> there"}
README_USER = "Write <think>"
OK = {"add_generation_prompt": True}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_encoding():
    ranks = {bytes([i]): i for i in range(256)}
    return tiktoken.Encoding(name="toy", pat_str=PAT, mergeable_ranks=ranks,
                             special_tokens={s: 256 + k for k, s in enumerate(SPECIALS)})


def expect_refusal(label, fn, fragment):
    try:
        fn()
    except (drv.Refusal, d3a.Refusal) as err:
        assert fragment in str(err), f"plant {label}: reddened with the wrong message: {err}"
        print(f"  red  {label}: {err}"[:200])
        return
    raise AssertionError(f"plant {label}: stayed GREEN, the check did not fire")


def expect_mismatch(label, rows, fragment):
    problems = [m for row in rows for m in drv.score(row)]
    assert problems, f"plant {label}: stayed GREEN, no mismatch scored"
    assert any(fragment in m for m in problems), f"plant {label}: reddened with the wrong message: {problems}"
    print(f"  red  {label}: {problems[0]}"[:200])


def chat(name, cls, expect="ids", **extra):
    request = {"messages": [USER], "options": dict(OK)}
    request.update(extra.pop("request", {}))
    return {"name": name, "class": cls, "kind": "chat", "expect": expect, "request": request, **extra}


def reply(name, parts, expect="parsed", **extra):
    return {"name": name, "class": "reply", "kind": "reply", "expect": expect, "reply": parts, **extra}


def mapping_cases(mapping):
    def one(key, value):
        options = {**OK, "enable_thinking": key[0], "reasoning_effort": key[1]}
        conflict = {"expect": "refusal", "refusal_match": "conflict"} if value is None else {}
        return chat(f"map_{key[0]}_{key[1]}", "mapping", request={"options": options}, **conflict)

    return [one(k, v) for k, v in mapping.items()]


def clean_cases(mapping):
    plain = [chat(f"c_{k}", k) for k in drv.REQUIRED_CLASSES if k not in ("mapping", "readme", "reply", "media", "validation_refusal", "off_long_user")]
    gen = {"gen": {"prefix": "x", "repeat": "ab ", "count": 4}, "expect_len": 13}
    return plain + mapping_cases(mapping) + [
        chat("c_media", "media", expect="observe"),
        chat("c_off_long", "off_long_user", request={"messages": [{"role": "user", "content": gen}], "options": {**OK, "reasoning_effort": "off"}}),
        chat("c_refuse_bool", "validation_refusal", expect="refusal", refusal_match="unsupported enable_thinking",
             request={"options": {**OK, "enable_thinking": "yes"}}),
        {"name": "c_readme", "class": "readme", "kind": "readme", "expect": "ids"},
        reply("r_think", [["<think>", True], ["why", False], ["</think>", True], ["ok", False], ["<|im_end|>", True]],
              expect_result={"reasoning_content": "why", "content": "ok", "tool_calls": []}),
        reply("r_strict", [["<think>", True], {"token_hex": "e2"}, ["</think>", True]], expect="refusal", refusal_match="can't decode"),
        reply("r_open_think", [["<think>", True], ["x", False]], expect="refusal", refusal_match="missing </think>"),
    ]


def make_readme(tok, ids):
    rows = "\r\n".join(f"{i:>6} {tok.decode([i])!r}" for i in ids)
    code = (f'messages = [\r\n    {{"role": "user", "content": "{README_USER}"}},\r\n]\r\ntools = []\r\n'
            'inputs = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, '
            'tokenize=True, reasoning_effort="high")\r\n')
    return f"## Chat Encoding\r\n```python\r\n{code}```\r\n\r\n{d3a.README_OPENER}\r\n```\r\n{rows}\r\n```\r\ntail\r\n"


def build_ctx(module, encode_segment):
    tok = drv.SegmentTokenizer(toy_encoding(), encode_segment)
    ctx = drv.Ctx(d3a, module, module.Qwen4ChatEncoder(tok), tok, "")
    request = {"messages": [{"role": "user", "content": README_USER}], "tools": [], "options": {**OK, "reasoning_effort": "high"}}
    ids = drv.run_chat(ctx, request)["ids"]
    return ctx._replace(readme=make_readme(tok, ids))


# --- clean ---------------------------------------------------------------------------------------


def encoder_checks(work):
    path = work / "encoding_fake.py.upstream"
    path.write_text(FAKE_ENCODER)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    module, data = drv.load_encoder(path, pin)
    assert module.__name__ == "encoding_qwen4" and hasattr(module, "parse_assistant_response_ids")
    assert str(work) not in sys.path and data == path.read_bytes()
    return path, pin, module


def adapter_checks(ctx):
    tok = ctx.tok
    assert tok.n_ranks == 256
    assert tok.tokenize_segment("<think>", allow_special=True) == [258]
    plain = tok.tokenize_segment("<think>", allow_special=False)
    assert len(plain) == 7 and max(plain) < 256, plain
    assert tok.tokenize_segment("", allow_special=True) == []
    assert tok.decode(tok.tokenize_segment("a <|im_end|> b", allow_special=True)) == "a <|im_end|> b"
    for bad, err in ((b"x", TypeError), (None, TypeError)):
        try:
            tok.tokenize_segment(bad, allow_special=True)
        except err:
            continue
        raise AssertionError(f"tokenize_segment accepted {bad!r}")
    try:
        tok.decode([0xE2])
    except UnicodeDecodeError:
        pass
    else:
        raise AssertionError("decode is not strict UTF-8")
    ids = tok.tokenize_segment("<think>r</think>c<|im_end|>", allow_special=True)
    assert ctx.module.parse_assistant_response_ids(ids, tok) == {"reasoning_content": "r", "content": "c", "tool_calls": []}


def run_checks(ctx, cases):
    got = drv.execute(ctx, cases)
    assert got.mismatches == [], got.mismatches
    assert got.census["parsed"] == got.census["scored"] == len(cases)
    kinds = {r["name"]: r["outcome"] for r in got.results}
    assert kinds["map_False_low"]["kind"] == "refusal" and "conflict" in kinds["map_False_low"]["message"]
    assert kinds["r_strict"]["kind"] == "refusal" and kinds["r_strict"]["type"] == "UnicodeDecodeError"
    assert kinds["c_readme"]["kind"] == "ids" and kinds["c_off_long"]["text"].count("ab ") == 4
    # the user's literal <think> stays plain: the only <think> id is the generation prompt's
    assert kinds["c_control_strings"]["data_specials"] == 0 and kinds["c_control_strings"]["ids"].count(258) == 1
    return got


def fake_proc(work, cmdline, interfaces):
    proc = work / f"proc-{len(list(work.glob('proc-*')))}"
    (proc / "1").mkdir(parents=True)
    (proc / "self" / "net").mkdir(parents=True)
    (proc / "1" / "cmdline").write_bytes(b"\0".join(a.encode() for a in cmdline) + b"\0")
    rows = "".join(f"  {i}: 0 0 0 0\n" for i in interfaces)
    (proc / "self" / "net" / "dev").write_text(f"Inter-|   Receive\n face |bytes\n{rows}")
    return proc


BWRAP = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "--tmpfs", "/home",
         "--ro-bind", "/home/u/wt", "/home/u/wt", "--bind", "/var/out", "/var/out", "/var/venv/bin/python", "-I", "-B"]


def sandbox_checks(work):
    proc = fake_proc(work, BWRAP, ["lo"])
    argv = drv.sandbox_argv(proc)
    drv.check_network(proc)
    drv.check_binds(argv, Path("/var/out"))
    # the environment bwrap actually leaves after --clearenv --setenv ... --chdir <out-dir>
    real_env = {"TIKTOKEN_CACHE_DIR": "", "LANG": "C.UTF-8", "PWD": "/var/out"}
    drv.check_interpreter(SimpleNamespace(isolated=1, dont_write_bytecode=1), real_env, Path("/var/out"))
    portable = drv.portable_sandbox_argv(argv)
    assert portable[4:6] == ["<root>", "<root>"] and "<home>" in portable and "<python>" in portable, portable
    d3a.check_portable({"inputs": {"x": {"path": "x"}}, "sandbox_argv": portable})


def vendored_data_checks(ref_dir):
    """Optional: the README parse and the wrapper facts against the VENDORED bytes, read as data.
    The vendored encoder is never read here; only the driver, in bwrap, executes it."""
    if ref_dir is None:
        print("  vendored data checks: SKIPPED (no --reference-dir)")
        return
    drv.check_not_checkpoint(ref_dir)
    drv.check_wrapper_facts((ref_dir / "tokenization_qwen4.py.upstream").read_text())
    request = drv.readme_request(d3a, (ref_dir / "README-tokenizer.md.upstream").read_text())
    assert request["messages"] == [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    assert request["options"] == {"add_generation_prompt": True, "reasoning_effort": "high", "preserve_thinking": True}, request["options"]
    assert request["tools"] == [] and request["wrapper_only_kwargs"] == ["return_dict", "return_tensors", "tokenize"]
    ids = request["expect_ids"]
    assert (len(ids), ids[0], ids[-1]) == (36, 248_045, 248_068), (len(ids), ids[0], ids[-1])
    print(f"  vendored data checks: README request {request['options']}, {len(ids)} printed ids; wrapper facts hold")


def real_cases_checks(mapping):
    cases, data_only = drv.load_cases((HERE / "cases.json").read_bytes())
    drv.check_mapping(cases, mapping)
    for case in cases:
        if case["kind"] == "chat":
            drv.chat_request(d3a, case)
    d3a.check_portable({"inputs": {}, "cases": cases, "data_only": data_only})
    counts = {k: sum(c["class"] == k for c in cases) for k in drv.REQUIRED_CLASSES}
    print(f"  real cases.json: {len(cases)} executed, {len(data_only)} data-only; {counts}")


# --- plants --------------------------------------------------------------------------------------


def sandbox_plants(work):
    flags = SimpleNamespace(isolated=1, dont_write_bytecode=1)
    env = {"TIKTOKEN_CACHE_DIR": "", "PWD": "/var/out"}
    out = Path("/var/out")
    rows = [
        ("outside bwrap", lambda: drv.sandbox_argv(fake_proc(work, ["/sbin/init"], ["lo"])), "not inside bwrap"),
        ("bwrap without --unshare-all", lambda: drv.sandbox_argv(fake_proc(work, ["bwrap", "--die-with-parent"], [])), "--unshare-all"),
        ("network shared", lambda: drv.check_network(fake_proc(work, BWRAP, ["lo", "eth0"])), "network not unshared"),
        ("second writable bind", lambda: drv.check_binds(BWRAP + ["--bind", "/x", "/x"], Path("/var/out")), "writable binds"),
        ("bind is not the out dir", lambda: drv.check_binds(BWRAP, Path("/var/other")), "writable binds"),
        ("not -I", lambda: drv.check_interpreter(SimpleNamespace(isolated=0, dont_write_bytecode=1), env, out), "-I -B"),
        ("TIKTOKEN_CACHE_DIR unset", lambda: drv.check_interpreter(flags, {"PWD": "/var/out"}, out), "TIKTOKEN_CACHE_DIR"),
        ("PWD is not the output directory", lambda: drv.check_interpreter(flags, {**env, "PWD": "/"}, out), "PWD '/' is not the output directory"),
        ("environment open", lambda: drv.check_interpreter(flags, {**env, "HOME": "/x"}, out), "environment not closed"),
        ("raw sandbox argv in the output", lambda: d3a.check_portable({"inputs": {}, "sandbox_argv": BWRAP}), "'/home'"),
    ]
    for row in rows:
        expect_refusal(*row)


def input_plants(work, path, pin):
    planted = work / "encoding_planted.py.upstream"
    data = bytearray(path.read_bytes())
    data[-2] ^= 0x01
    planted.write_bytes(bytes(data))
    ckpt = work / "ckpt"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "model-00001.safetensors").write_bytes(b"")
    lines = ["x"] * 400
    for number, text in drv.WRAPPER_FACTS:
        lines[number - 1] = "        " + text
    drv.check_wrapper_facts("\r\n".join(lines))
    lines[171] = '        return self.model.encode(text, allowed_special=set())'
    rows = [
        ("encoder one byte changed", lambda: drv.load_encoder(planted, pin), "encoder sha256"),
        ("reference dir is a checkpoint", lambda: drv.check_not_checkpoint(ckpt), "safetensors"),
        ("wrapper allow-special line altered", lambda: drv.check_wrapper_facts("\r\n".join(lines)), "tokenization_qwen4.py:172"),
        ("wrapper file truncated", lambda: drv.check_wrapper_facts("x\n"), "tokenization_qwen4.py:172"),
    ]
    for row in rows:
        expect_refusal(*row)


def case_plants(ctx, cases):
    mapping = ctx.module.Qwen4ChatEncoder.THINKING_MAPPING
    dump = lambda cs, extra=None: json.dumps({"cases": cs, **(extra or {})}).encode()
    no_agp = chat("p", "tools_one", request={"options": {"reasoning_effort": "high"}})
    conflict_as_ids = [{**c, "expect": "ids"} if c["name"] == "map_True_off" else c for c in cases]
    no_match = {**chat("p", "tools_one", expect="refusal")}
    rows = [
        ("zero cases", lambda: drv.load_cases(dump([])), "zero cases"),
        ("required class dropped", lambda: drv.load_cases(dump([c for c in cases if c["class"] != "multi_part"])), "required class absent"),
        ("duplicate case name", lambda: drv.load_cases(dump(cases + cases[:1])), "duplicate"),
        ("refusal case without refusal_match", lambda: drv.load_cases(dump(cases + [no_match])), "refusal_match"),
        ("reply kind with chat expect", lambda: drv.load_cases(dump(cases + [reply("p", [], expect="ids")])), "expect 'ids'"),
        ("data-only case without why_not_executed", lambda: drv.load_cases(dump(cases, {"data_only": [{"name": "d", "source": "s"}]})), "why_not_executed"),
        ("scored != parsed", lambda: drv.check_census(cases, [drv.run_case(ctx, c) for c in cases[:-1]]), "scored"),
        ("results lose a class", lambda: drv.check_census(cases[:1], [drv.run_case(ctx, cases[0])]), "required class absent"),
        ("mapping row without a case", lambda: drv.check_mapping([c for c in cases if c["name"] != "map_None_low"], mapping), "THINKING_MAPPING rows without a case"),
        ("mapping case outside the table", lambda: drv.check_mapping(cases + [chat("m", "mapping", request={"options": {**OK, "reasoning_effort": "medium"}})], mapping), "outside THINKING_MAPPING"),
        ("conflict row expected as ids", lambda: drv.check_mapping(conflict_as_ids, mapping), "disagrees"),
        ("add_generation_prompt omitted", lambda: drv.chat_request(d3a, no_agp), "add_generation_prompt must be stated"),
        ("add_generation_prompt not a bool", lambda: drv.chat_request(d3a, chat("p", "x", request={"options": {"add_generation_prompt": "yes"}})), "add_generation_prompt must be stated"),
        ("unknown option", lambda: drv.chat_request(d3a, chat("p", "x", request={"options": {**OK, "tokenize": True}})), "unknown options"),
        ("token_hex not one token", lambda: drv.run_case(ctx, reply("p", [{"token_hex": "e2e2"}])), "not one token"),
        ("README without its python block", lambda: drv.readme_request(d3a, ctx.readme.replace("```python", "```text")), "no python block"),
    ]
    for row in rows:
        expect_refusal(*row)


def output_name_checks():
    out = Path("/var/out")
    assert drv.output_path(out, {"mismatches": []}).name == "d3b_cases_out.json"
    got = drv.output_path(out, {"mismatches": ["x: expected refusal, got ids"]}).name
    assert got == "d3b_cases_out.MISMATCH.json", f"plant mismatch run took the clean name: {got}"
    print(f"  red  mismatch run renamed: {got}")


def score_plants(ctx, clean):
    rows = {r["name"]: r for r in clean.results}
    refusal_expected = {**rows["c_tools_one"], "expect": "refusal", "refusal_match": "x"}
    wrong_fragment = {**rows["c_refuse_bool"], "refusal_match": "conflict thinking settings"}
    wrong_result = {**rows["r_think"], "expect_result": {"reasoning_content": "why", "content": "OK", "tool_calls": []}}
    ids_expected = {**rows["r_open_think"], "expect": "parsed"}
    readme_req = rows["c_readme"]["request"]
    readme_altered = {**rows["c_readme"], "request": {**readme_req, "expect_ids": readme_req["expect_ids"][:-1] + [0]}}
    leaky = build_ctx(ctx.module, lambda enc, text, _allow: d3a.encode_segment(enc, text, True))
    leaked = [drv.run_case(leaky, chat("p", "control_strings"))]
    for label, plant_rows, fragment in (
        ("refusal expected, ids produced", [refusal_expected], "expected refusal, got ids"),
        ("refusal message fragment wrong", [wrong_fragment], "lacks"),
        ("reply parse result predicted wrong", [wrong_result], "parse result"),
        ("reply parse expected, refusal produced", [ids_expected], "expected parsed, got refusal"),
        ("README printed id altered", [readme_altered], "readme ids differ"),
        ("adapter ignores allow_special (control ids injected from data)", leaked, "control ids in data segments"),
    ):
        expect_mismatch(label, plant_rows, fragment)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--d3a-dir", required=True, type=Path)
    ap.add_argument("--reference-dir", type=Path)
    args = ap.parse_args()
    assert args.work.is_absolute() and args.d3a_dir.is_absolute(), "--work and --d3a-dir must be absolute"
    args.work.mkdir(parents=True, exist_ok=True)
    global drv, d3a
    drv = load("d3b_cases", HERE / "d3b_cases.py")
    d3a = drv.load_d3a(args.d3a_dir)
    print("clean:")
    path, pin, module = encoder_checks(args.work)
    ctx = build_ctx(module, d3a.encode_segment)
    adapter_checks(ctx)
    cases = clean_cases(module.Qwen4ChatEncoder.THINKING_MAPPING)
    clean = run_checks(ctx, cases)
    sandbox_checks(args.work)
    real_cases_checks(module.Qwen4ChatEncoder.THINKING_MAPPING)
    vendored_data_checks(args.reference_dir)
    print("plants:")
    sandbox_plants(args.work)
    input_plants(args.work, path, pin)
    case_plants(ctx, cases)
    score_plants(ctx, clean)
    output_name_checks()
    print("ALL PLANTS RED, CLEAN GREEN")


main()
