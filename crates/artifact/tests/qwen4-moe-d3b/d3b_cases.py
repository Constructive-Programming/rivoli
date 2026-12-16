"""D3b: chat-framing and reply-parsing goldens for Qwen4-35B-A3B from the FIRST-PARTY encoder.

This driver executes exactly one checkpoint file, `encoding_qwen4.py` (sha256 ENCODER_PIN), under
the owner's D3b consent of 2026-12-10 and only in the form that consent binds
(docs/investigations/qwen4-35b-a3b-port.md, section 5, "D3: narrowed to one file"):

  * sbx.sh checks the pin before bwrap starts; this driver checks it again on the very bytes it
    compiles, so the file cannot change between the check and the execution;
  * main() refuses outside that sandbox: pid 1 must be bwrap with --unshare-all, the network
    namespace must hold no interface but lo, the only writable bind must be --out-dir, the
    interpreter must run as -I -B with a closed environment and TIKTOKEN_CACHE_DIR empty;
  * the module is built with importlib from those bytes (no package import, no sys.path entry
    for its directory); `tokenization_qwen4.py` is never imported; the only names called in
    it are `Qwen4ChatEncoder(tokenizer)`, `.encode(...)` and `parse_assistant_response_ids`,
    plus one attribute read, `Qwen4ChatEncoder.THINKING_MAPPING`, for the census.

The ids come from feeding each segment to D3a's first-party tiktoken `Encoding` (imported from
the committed D3a driver), never from the encoder's own `to_tokens`. Run it only through sbx.sh:

    sbx.sh <worktree> <venv> <driver-dir> <out-dir>
"""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ENCODER_PIN = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
ENCODER_FILE = "encoding_qwen4.py.upstream"
OUT_NAME = "d3b_cases_out.json"
MISMATCH_NAME = "d3b_cases_out.MISMATCH.json"

# The wrapper facts this driver copies instead of importing the wrapper (plan D3), pinned by
# verbatim text against the vendored tokenization_qwen4.py: the allow-special rule the adapter
# implements, the empty-segment skip the id loop implements, and the wrapper's default that makes
# an implicit add_generation_prompt ambiguous (the encoder's own default is False, its :260).
WRAPPER_FACTS = (
    (172, 'return self.model.encode(text, allowed_special="all")'),
    (174, "return self.model.encode(text, disallowed_special=())"),
    (245, "if segment.text:"),
    (306, "add_generation_prompt: bool = True,"),
)

REQUIRED_CLASSES = (
    "effort_xhigh",
    "effort_high",
    "effort_low",
    "effort_off",
    "mapping",
    "validation_refusal",
    "off_long_user",
    "readme",
    "tools_one",
    "tools_several",
    "tool_calls_results",
    "turn_reordering",
    "history_reasoning",
    "multi_part",
    "media",
    "control_strings",
    "reply",
)
KIND_EXPECTS = {"chat": ("ids", "refusal", "observe"), "readme": ("ids",), "reply": ("parsed", "refusal")}
OPTION_KEYS = ("add_generation_prompt", "enable_thinking", "reasoning_effort", "preserve_thinking")
# What the encoder and the parser raise on bad input (encoding_qwen4.py:177-196, :226, :588,
# :684, :715, :756, :772, :803). UnicodeDecodeError, the adapter's strict decode, is a ValueError.
# Anything else is a crash and propagates.
REFUSAL_TYPES = (ValueError, TypeError, KeyError)
ALLOWED_ENV = frozenset({"TIKTOKEN_CACHE_DIR", "LANG", "LC_CTYPE"})
WRITABLE_BINDS = ("--bind", "--bind-try", "--dev-bind", "--dev-bind-try")


class Refusal(Exception):
    """A check of the driver failed; main() prints it and exits 2. Never an `assert`."""


def refuse(ok, message):
    if not ok:
        raise Refusal(message)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the sandbox, checked from inside ------------------------------------------------------------


def check_interpreter(flags, environ, out_dir: Path) -> None:
    """bwrap sets PWD after --clearenv (observed: `--clearenv --chdir /` leaves PWD=/), so PWD is
    accepted only as the --chdir target sbx.sh gives, the output directory."""
    refuse(flags.isolated and flags.dont_write_bytecode, "the interpreter was not started as python -I -B")
    refuse(environ.get("TIKTOKEN_CACHE_DIR") == "", "TIKTOKEN_CACHE_DIR must be set and empty (plan D3 form item 6)")
    refuse(environ.get("PWD", str(out_dir)) == str(out_dir), f"PWD {environ.get('PWD')!r} is not the output directory")
    extra = sorted(set(environ) - ALLOWED_ENV - {"PWD"})
    refuse(not extra, f"environment not closed: unexpected variables {extra}")


def sandbox_argv(proc: Path) -> list:
    """pid 1 of the sandbox's pid namespace is bwrap's init, whose argv is the launch command."""
    argv = [a.decode("utf-8") for a in (proc / "1" / "cmdline").read_bytes().split(b"\0") if a]
    refuse(argv and Path(argv[0]).name == "bwrap", f"not inside bwrap: pid 1 is {argv[:1]}")
    refuse("--unshare-all" in argv and "--die-with-parent" in argv, "bwrap was not given --unshare-all --die-with-parent")
    return argv


def check_network(proc: Path) -> None:
    rows = (proc / "self" / "net" / "dev").read_text().splitlines()[2:]
    interfaces = sorted(row.split(":")[0].strip() for row in rows)
    refuse(interfaces in ([], ["lo"]), f"network not unshared: interfaces {interfaces}")


def check_binds(argv: list, out_dir: Path) -> None:
    targets = [argv[i + 2] for i, a in enumerate(argv[:-2]) if a in WRITABLE_BINDS]
    refuse(targets == [str(out_dir)], f"writable binds {targets} are not exactly the output directory")


def portable_sandbox_argv(argv: list) -> list:
    """Every absolute path reduced to `<basename>` (the root to `<root>`): no user or machine path."""
    return ["<root>" if a == "/" else f"<{Path(a).name}>" if a.startswith("/") else a for a in argv]


def check_sandbox(out_dir: Path, proc: Path) -> list:
    check_interpreter(sys.flags, os.environ, out_dir)
    argv = sandbox_argv(proc)
    check_network(proc)
    check_binds(argv, out_dir)
    return portable_sandbox_argv(argv)


def check_not_checkpoint(ref_dir: Path) -> None:
    refuse(not any(ref_dir.glob("*.safetensors")), "--reference-dir holds safetensors: a checkpoint directory (plan D3 form item 5)")
    refuse(Path.cwd().resolve() != ref_dir.resolve(), "the working directory is the reference directory (plan D3 form item 5)")


# --- the two vendored Python files ---------------------------------------------------------------


def check_wrapper_facts(source: str) -> None:
    lines = source.splitlines()
    for number, text in WRAPPER_FACTS:
        got = lines[number - 1].strip() if number <= len(lines) else None
        refuse(got == text, f"tokenization_qwen4.py:{number} is {got!r}; the driver copies {text!r}")


def load_encoder(path: Path, pin: str):
    """Hash, then execute, the SAME bytes: read once, never re-opened by a loader."""
    data = path.read_bytes()
    got = sha256_hex(data)
    refuse(got == pin, f"encoder sha256 {got} != pinned {pin}: refusing to execute it")
    spec = importlib.util.spec_from_loader("encoding_qwen4", loader=None, origin=path.name)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve the file's string annotations (`from __future__ import annotations`)
    # through sys.modules[cls.__module__], so the module is registered before it executes.
    sys.modules[spec.name] = module
    exec(compile(data, path.name, "exec", dont_inherit=True), module.__dict__)  # noqa: S102 - the consented, hash-checked file
    return module, data


class SegmentTokenizer:
    """The `tokenizer` the encoder is given instead of the checkpoint's `Qwen4Tokenizer` class.

    The encoder calls two methods on it (its `TokenizerProtocol`, encoding_qwen4.py:87-91), and
    the driver calls nothing on the encoder that reaches any other:
      * tokenize_segment: the parser's control lookup (:754, one tag with allow_special=True, must
        be one id), and the driver's own segment loop (the wrapper's, tokenization_qwen4.py:245).
        The rule is the wrapper's :176-179 over :172/:174, and D3a's `encode_segment` is that rule.
      * decode: the parser's spans (:766, always a list slice, no kwargs). Strict UTF-8 by plan D3:
        the parser's docstring (:750) requires a lossless decode, and the wrapper's own decode
        (tokenization_qwen4.py:203, tiktoken's errors="replace") would substitute instead.
    """

    def __init__(self, enc, encode_segment):
        self.enc = enc
        self._encode_segment = encode_segment
        self.n_ranks = enc.n_vocab - len(enc.special_tokens_set)

    def tokenize_segment(self, text, *, allow_special=False):
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._encode_segment(self.enc, text, allow_special)

    def decode(self, token_ids):
        return self.enc.decode_bytes(list(token_ids)).decode("utf-8")


class Ctx(NamedTuple):
    d3a: object
    module: object
    encoder: object
    tok: SegmentTokenizer
    readme: str


# --- cases ---------------------------------------------------------------------------------------


def check_case_shape(case: dict) -> None:
    name = case.get("name")
    allowed = KIND_EXPECTS.get(case.get("kind"))
    refuse(allowed is not None, f"case {name}: kind {case.get('kind')!r} is not one of {sorted(KIND_EXPECTS)}")
    refuse(case.get("expect") in allowed, f"case {name}: expect {case.get('expect')!r} is not one of {allowed}")
    refuse(case.get("expect") != "refusal" or case.get("refusal_match"), f"case {name}: a refusal case states refusal_match")


def load_cases(raw: bytes) -> tuple:
    doc = json.loads(raw)
    cases, data_only = doc.get("cases", []), doc.get("data_only", [])
    refuse(cases, "zero cases: nothing would be scored")
    names = [c.get("name") for c in cases + data_only]
    refuse(all(names) and len(set(names)) == len(names), "case names missing or duplicate")
    for case in cases:
        refuse(case.get("class"), f"case {case['name']}: class is required")
        check_case_shape(case)
    for item in data_only:
        refuse(item.get("source") and item.get("why_not_executed"), f"data-only case {item['name']}: source and why_not_executed are required")
    missing = [k for k in REQUIRED_CLASSES if not any(c["class"] == k for c in cases)]
    refuse(not missing, f"required class absent from cases: {missing}")
    return cases, data_only


def mapping_key(case: dict) -> tuple:
    options = case.get("request", {}).get("options", {})
    return (options.get("enable_thinking"), options.get("reasoning_effort"))


def check_mapping(cases: list, mapping: dict) -> None:
    """Every THINKING_MAPPING row has a case, and a row that maps to None (conflict) expects a refusal."""
    rows = {mapping_key(c): c for c in cases if c["class"] == "mapping"}
    missing = [k for k in mapping if k not in rows]
    refuse(not missing, f"THINKING_MAPPING rows without a case: {missing}")
    extra = [k for k in rows if k not in mapping]
    refuse(not extra, f"mapping cases for keys outside THINKING_MAPPING: {extra}")
    wrong = [k for k, v in mapping.items() if (v is None) != (rows[k]["expect"] == "refusal")]
    refuse(not wrong, f"mapping cases whose expectation disagrees with the table (None means refusal): {wrong}")


def check_options(name: str, options) -> dict:
    refuse(isinstance(options, dict), f"case {name}: request.options must be an object")
    unknown = sorted(set(options) - set(OPTION_KEYS))
    refuse(not unknown, f"case {name}: unknown options {unknown}")
    refuse(isinstance(options.get("add_generation_prompt"), bool),
           f"case {name}: add_generation_prompt must be stated explicitly as a bool (wrapper default True, encoder default False)")
    return options


def expand_message(d3a, name: str, message):
    """A `content` of the form {"gen": ..., "expect_len": n} is D3a's long-text generator."""
    content = message.get("content") if isinstance(message, dict) else None
    if not (isinstance(content, dict) and "gen" in content):
        return message
    return {**message, "content": d3a.expand({"name": name, **content})}


def chat_request(d3a, case: dict) -> dict:
    request = case.get("request")
    refuse(isinstance(request, dict) and isinstance(request.get("messages"), list), f"case {case['name']}: request.messages is required")
    return {
        "messages": [expand_message(d3a, case["name"], m) for m in request["messages"]],
        "tools": request.get("tools"),
        "options": check_options(case["name"], request.get("options")),
    }


def _python_block_before(text: str, opener: str) -> str:
    lines = text.splitlines()
    at = next((i for i, line in enumerate(lines) if line.rstrip() == opener), None)
    refuse(at is not None, "README opener sentence not found")
    start = next((i for i in range(at, -1, -1) if lines[i].startswith("```python")), None)
    refuse(start is not None, "README has no python block before the printed ids")
    end = next((i for i in range(start + 1, at) if lines[i].startswith("```")), None)
    refuse(end is not None, "README python block is not closed")
    return "\n".join(lines[start + 1 : end])


def _literal_names(tree) -> dict:
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] in (["messages"], ["tools"]):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found


def _template_call(tree):
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "apply_chat_template"]
    refuse(len(calls) == 1, f"README python block: {len(calls)} apply_chat_template calls, need exactly one")
    return calls[0]


def readme_request(d3a, readme: str) -> dict:
    """The README's conversation, parsed (never executed) from its python block, and its printed ids."""
    tree = ast.parse(_python_block_before(readme, d3a.README_OPENER))
    names = _literal_names(tree)
    refuse("messages" in names, "README python block assigns no literal messages")
    keywords = {k.arg: k.value for k in _template_call(tree).keywords}
    options = {k: ast.literal_eval(v) for k, v in keywords.items() if k in OPTION_KEYS}
    return {
        "messages": names["messages"],
        "tools": names.get("tools"),
        "options": check_options("readme", options),
        "wrapper_only_kwargs": sorted(k for k in keywords if k not in OPTION_KEYS and k != "tools"),
        "expect_ids": [i for i, _ in d3a.readme_rows(readme)],
    }


def refusal(err: Exception) -> dict:
    return {"kind": "refusal", "type": type(err).__name__, "message": str(err)}


def human_text(tok: SegmentTokenizer, ids: list) -> str:
    """For the human record only; scoring decodes strictly through the adapter."""
    return tok.enc.decode_bytes(ids).decode("utf-8", "backslashreplace")


def run_chat(ctx: Ctx, request: dict) -> dict:
    try:
        segments = ctx.encoder.encode(request["messages"], request["tools"], **request["options"])
    except REFUSAL_TYPES as err:
        return refusal(err)
    ids, data_specials = [], 0
    for seg in segments:
        if seg.text:  # tokenization_qwen4.py:245
            seg_ids = ctx.tok.tokenize_segment(seg.text, allow_special=seg.allow_special)
            data_specials += 0 if seg.allow_special else sum(i >= ctx.tok.n_ranks for i in seg_ids)
            ids.extend(seg_ids)
    return {
        "kind": "ids",
        "n_ids": len(ids),
        "ids": ids,
        "data_specials": data_specials,
        "segments": [[s.text, s.allow_special, s.tag] for s in segments],
        "text": human_text(ctx.tok, ids),
    }


def single_token(tok: SegmentTokenizer, hex_bytes: str) -> int:
    try:
        return tok.enc.encode_single_token(bytes.fromhex(hex_bytes))
    except KeyError:
        raise Refusal(f"reply token_hex {hex_bytes!r} is not one token of the vocabulary") from None


def reply_ids(tok: SegmentTokenizer, parts: list) -> list:
    """[text, allow_special] segments, or {"token_hex": ...} for one raw byte-token."""
    ids = []
    for part in parts:
        if isinstance(part, dict):
            ids.append(single_token(tok, part["token_hex"]))
        else:
            ids.extend(tok.tokenize_segment(part[0], allow_special=part[1]))
    return ids


def run_reply(ctx: Ctx, parts: list) -> dict:
    ids = reply_ids(ctx.tok, parts)
    record = {"input_ids": ids, "input_text": human_text(ctx.tok, ids)}
    try:
        return {"kind": "parsed", "result": ctx.module.parse_assistant_response_ids(ids, ctx.tok), **record}
    except REFUSAL_TYPES as err:
        return {**refusal(err), **record}


def reply_row(ctx: Ctx, case: dict) -> dict:
    refuse(isinstance(case.get("reply"), list), f"case {case['name']}: reply segments are required")
    return {"reply": case["reply"], "outcome": run_reply(ctx, case["reply"])}


def encode_row(ctx: Ctx, case: dict) -> dict:
    """Chat and README cases; a chat row records its messages as given (generator specs unexpanded)."""
    if case["kind"] == "readme":
        request = readme_request(ctx.d3a, ctx.readme)
        return {"request": request, "outcome": run_chat(ctx, request)}
    request = chat_request(ctx.d3a, case)
    return {"request": {**request, "messages": case["request"]["messages"]}, "outcome": run_chat(ctx, request)}


def run_case(ctx: Ctx, case: dict) -> dict:
    keys = ("name", "class", "kind", "expect", "refusal_match", "expect_result", "note")
    row = {k: case[k] for k in keys if k in case}
    row.update(reply_row(ctx, case) if case["kind"] == "reply" else encode_row(ctx, case))
    return row


# --- scoring and census --------------------------------------------------------------------------


def _score_refusal(row: dict, outcome: dict) -> list:
    if outcome["kind"] != "refusal":
        return [f"{row['name']}: expected refusal, got {outcome['kind']}"]
    if row["refusal_match"] not in outcome["message"]:
        return [f"{row['name']}: refusal message {outcome['message']!r} lacks {row['refusal_match']!r}"]
    return []


def _score_success(row: dict, outcome: dict) -> list:
    if outcome["kind"] != row["expect"]:
        return [f"{row['name']}: expected {row['expect']}, got {outcome['kind']}: {outcome.get('message')}"]
    want_ids = row.get("request", {}).get("expect_ids")
    if want_ids is not None and want_ids != outcome["ids"]:
        return [f"{row['name']}: readme ids differ from the printed ids: got {outcome['ids']}, printed {want_ids}"]
    if "expect_result" in row and row["expect_result"] != outcome["result"]:
        return [f"{row['name']}: parse result {outcome['result']} != expect_result {row['expect_result']}"]
    return []


def score(row: dict) -> list:
    outcome = row["outcome"]
    problems = [f"{row['name']}: {outcome['data_specials']} control ids in data segments"] if outcome.get("data_specials") else []
    if row["expect"] == "observe":
        return problems
    scorer = _score_refusal if row["expect"] == "refusal" else _score_success
    return problems + scorer(row, outcome)


def check_census(cases: list, results: list) -> dict:
    refuse(cases, "zero cases: nothing would be scored")
    refuse(len(results) == len(cases), f"scored {len(results)} != parsed {len(cases)}")
    by_class = Counter(r["class"] for r in results)
    missing = [k for k in REQUIRED_CLASSES if not by_class[k]]
    refuse(not missing, f"required class absent from results: {missing}")
    return {"parsed": len(cases), "scored": len(results), "by_class": dict(sorted(by_class.items()))}


class Executed(NamedTuple):
    results: list
    census: dict
    mismatches: list


def execute(ctx: Ctx, cases: list) -> Executed:
    check_mapping(cases, ctx.module.Qwen4ChatEncoder.THINKING_MAPPING)
    results = [run_case(ctx, c) for c in cases]
    census = check_census(cases, results)
    return Executed(results, census, [m for row in results for m in score(row)])


# --- main ----------------------------------------------------------------------------------------


def load_d3a(d3a_dir: Path):
    """The committed D3a driver, imported by an explicit, temporary sys.path entry."""
    sys.path.insert(0, str(d3a_dir))
    try:
        import d3a_ids
    finally:
        sys.path.remove(str(d3a_dir))
    return d3a_ids


class Run(NamedTuple):
    raw: dict
    encoder_raw: bytes
    cases_raw: bytes
    facts: dict
    executed: Executed
    data_only: list


def generate(args, d3a) -> Run:
    for path in (args.reference_dir, args.cases, args.out_dir):
        refuse(path.is_absolute(), f"path arguments must be absolute: {path}")
    check_not_checkpoint(args.reference_dir)
    raw = d3a.read_inputs(args.reference_dir)
    check_wrapper_facts(raw["tokenization"].decode("utf-8"))
    cases_raw = args.cases.read_bytes()
    cases, data_only = load_cases(cases_raw)
    enc, facts = d3a.build(raw, d3a.REAL)
    module, encoder_raw = load_encoder(args.reference_dir / ENCODER_FILE, ENCODER_PIN)
    tok = SegmentTokenizer(enc, d3a.encode_segment)
    ctx = Ctx(d3a, module, module.Qwen4ChatEncoder(tok), tok, raw["readme"].decode("utf-8"))
    return Run(raw, encoder_raw, cases_raw, facts, execute(ctx, cases), data_only)


def stamps(args, d3a, run: Run) -> dict:
    inputs = {key: d3a.stamp(args.reference_dir / d3a.FILES[key], run.raw[key]) for key in d3a.FILES}
    inputs["encoder"] = d3a.stamp(args.reference_dir / ENCODER_FILE, run.encoder_raw)
    inputs["cases"] = d3a.stamp(args.cases, run.cases_raw)
    for key, path in (("driver", Path(__file__).resolve()), ("d3a_module", Path(d3a.__file__).resolve())):
        inputs[key] = d3a.stamp(path, path.read_bytes())
    return inputs


def document(args, d3a, run: Run, sandbox: list) -> dict:
    facts = {k: run.facts[k] for k in ("pat_str_sha256", "ranks", "specials", "n_vocab", "reserved_name_template")}
    return {
        "_comment": "GENERATED by d3b_cases.py: segments from the first-party encoding_qwen4.py (executed in bwrap, "
        "hash-pinned), ids from the first-party tiktoken engine over the vendored vocabulary. Do not hand-edit.",
        "argv": d3a.portable_argv(sys.argv),
        "sandbox_argv": sandbox,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "tiktoken": importlib.metadata.version("tiktoken"),
        "inputs": stamps(args, d3a, run),
        "pinned": {"encoder_sha256": ENCODER_PIN, "vocab_sha256": d3a.REAL.vocab_sha256},
        "wrapper_facts": [{"line": n, "text": t} for n, t in WRAPPER_FACTS],
        "construction": facts,
        "census": run.executed.census,
        "mismatches": run.executed.mismatches,
        "results": run.executed.results,
        "data_only": run.data_only,
    }


def output_path(out_dir: Path, doc: dict) -> Path:
    """A run with any expectation mismatch never takes the clean name a gate would vendor."""
    return out_dir / (MISMATCH_NAME if doc["mismatches"] else OUT_NAME)


def report(path: Path, doc: dict) -> int:
    """Exit 3 on any mismatch; main() has then written the MISMATCH name, never the clean one."""
    census = doc["census"]
    print(f"wrote {path.name}: scored {census['scored']} == parsed {census['parsed']}; data-only {len(doc['data_only'])}")
    for name, count in census["by_class"].items():
        print(f"  {name:<20} {count}")
    if not doc["mismatches"]:
        return 0
    print("EXPECTATION MISMATCH:", file=sys.stderr)
    for m in doc["mismatches"]:
        print(f"  {m}", file=sys.stderr)
    return 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("--reference-dir", "--d3a-dir", "--cases", "--out-dir"):
        ap.add_argument(flag, required=True, type=Path)
    args = ap.parse_args(argv)
    d3a = load_d3a(args.d3a_dir)
    try:
        sandbox = check_sandbox(args.out_dir, Path("/proc"))
        doc = document(args, d3a, generate(args, d3a), sandbox)
        d3a.check_portable(doc)
    except (Refusal, d3a.Refusal) as err:
        print(f"REFUSED: {err}", file=sys.stderr)
        return 2
    out = output_path(args.out_dir, doc)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=True) + "\n")
    return report(out, doc)


if __name__ == "__main__":
    sys.exit(main())
