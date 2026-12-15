"""D3a: string-to-ids goldens for Qwen4-35B-A3B from the first-party tokenizer ENGINE.

The engine is the `tiktoken` package; the data is the vendored vocabulary, and the pattern and the
special-token construction are READ AS DATA out of the vendored `tokenization_qwen4.py` with `ast`.
Nothing from the checkpoint or the Hub is imported or executed, and this script imports nothing
from the reference directory or the cwd. Run it as

    <venv>/bin/python -I -B d3a_ids.py --reference-dir <abs dir> --out <abs file.json>
                                       [--cases <abs cases.json>]

`--cases` defaults to the cases.json beside this script (stamped by sha256 like every input).

What the vendored file says (tokenization_qwen4.py.upstream, class Qwen4Tokenizer):
  * `num_reserved_special_tokens = 276` and `pat_str = (r"..." r"..." ...)`, class attributes;
  * `f"<|reserved_token_{token_id}|>"` names every special slot the config leaves unnamed, the
    names coming from `added_tokens_decoder` (tokenizer_config.json) and the ids positional from
    `len(mergeable_ranks)`;
  * `if self.n_words != 248320: raise` is the hardcoded vocabulary size;
  * `_encode_text_piece` is `encode(text, allowed_special="all")` or
    `encode(text, disallowed_special=())` with NO length caps, which is what the two modes below are.
The wrapper class itself (chat segmenting, HF base class) is not reproduced; the README self-test
therefore segments the README's conversation by hand, from the README's own note that the user's
`<think>` is ordinary text, and checks what that can check: the construction.

K3's two encode caps appear here only as a CONTROL that shows the cap cases separate a K3-shaped
tokenizer from this one; they never feed a golden.
"""

import argparse
import ast
import base64
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import NamedTuple

import tiktoken


class Refusal(Exception):
    """A check of the driver failed; main() prints it and exits non-zero. Never an `assert`
    (stripped by -O), never silently swallowed."""


def refuse(ok, message):
    if not ok:
        raise Refusal(message)


class Expect(NamedTuple):
    vocab_sha256: str | None
    vocab_bytes: int | None
    base: int
    reserved: int
    total: int


# Plan 2 identity table: `tiktoken.model`, LF form, 4,579,414 B, sha256 8dde...; 248,044 ranks +
# 276 positional specials = 248,320 ids (docs/investigations/qwen4-35b-a3b-port.md, section 2,
# and Q5 "Vocabulary half"). tiktoken skips its own expected_hash when the cache is disabled
# (plan D3 form item 6), so the pin is asserted here on the bytes that are then parsed.
REAL = Expect(
    vocab_sha256="8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
    vocab_bytes=4_579_414,
    base=248_044,
    reserved=276,
    total=248_320,
)

FILES = {
    "vocab": "tiktoken.model",
    "tokenization": "tokenization_qwen4.py.upstream",
    "config": "tokenizer_config.json",
    "readme": "README-tokenizer.md.upstream",
}

# The README block's anchor sentence, as the Rust gate uses it (qwen4_moe_tokenizer.rs).
README_OPENER = "The following content should be printed:"
USER_OPEN = "<|im_start|>user\n"
TURN_END = "<|im_end|>"

# K3's caps, crates/artifact/src/tiktoken.rs:57 and :73. Control only.
K3_INNER = 25_000
K3_OUTER = 400_000

REQUIRED_CLASSES = (
    "digit_run",
    "contraction",
    "mixed_script",
    "inner_cap_run",
    "outer_cap_text",
    "special_slot_256plus",
    "javascript",
    "user_think",
)

MODES = {
    "allowed_special_all": lambda enc, text: enc.encode(text, allowed_special="all"),
    "disallowed_special_empty": lambda enc, text: enc.encode(text, disallowed_special=()),
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the vocabulary file -------------------------------------------------------------------------


def parse_ranks(raw: bytes) -> dict:
    """`<base64 token> <rank>` per line, LF only. Ranks must be exactly 0..n-1 in file order."""
    refuse(b"\r" not in raw, "vocabulary has CR bytes: not the LF form the pin describes")
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    refuse(lines, "vocabulary is empty")
    ranks = {}
    for want, line in enumerate(lines):
        parts = line.split(b" ")
        refuse(len(parts) == 2 and parts[1].isdigit(), f"vocabulary line {want + 1}: not `<base64> <rank>`")
        token = base64.b64decode(parts[0], validate=True)
        refuse(int(parts[1]) == want, f"vocabulary line {want + 1}: rank {parts[1]!r} is not {want} (rank sequence broken)")
        refuse(token not in ranks, f"vocabulary line {want + 1}: duplicate token {token!r}")
        ranks[token] = want
    return ranks


# --- the tokenization file, read with ast, never imported ----------------------------------------


class Construction(NamedTuple):
    pat_str: str
    reserved: int
    total: int
    name_parts: tuple  # str literal pieces, None where the slot id goes

    def reserved_name(self, slot_id: int) -> str:
        return "".join(str(slot_id) if p is None else p for p in self.name_parts)


def _assigned(node):
    """(name, value node) of a simple or annotated class-level assignment to a name, else None."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, value = node.targets[0], node.value
    elif isinstance(node, ast.AnnAssign):
        target, value = node.target, node.value
    else:
        return None
    return (target.id, value) if isinstance(target, ast.Name) and value is not None else None


def _class_attr(cls, name):
    hits = [value for found, value in filter(None, map(_assigned, cls.body)) if found == name]
    refuse(len(hits) == 1, f"class attribute {name}: found {len(hits)} assignments, need exactly one")
    try:
        return ast.literal_eval(hits[0])
    except (ValueError, TypeError, SyntaxError):
        raise Refusal(f"class attribute {name} is not a literal: refusing to evaluate it") from None


def _find_class(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        raise Refusal(f"tokenization source does not parse: {err}") from None
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen4Tokenizer"]
    refuse(len(classes) == 1, f"class Qwen4Tokenizer: found {len(classes)}, need exactly one")
    return classes[0]


def _pat_str(cls) -> str:
    pat_str = _class_attr(cls, "pat_str")
    refuse(isinstance(pat_str, str) and pat_str, "pat_str is not a non-empty string")
    return pat_str


def _reserved_count(cls) -> int:
    reserved = _class_attr(cls, "num_reserved_special_tokens")
    refuse(isinstance(reserved, int) and not isinstance(reserved, bool), "num_reserved_special_tokens is not an int")
    return reserved


def _fstring_part(value):
    """The literal text of an f-string piece, or None for a plain `{expr}` slot."""
    if isinstance(value, ast.Constant):
        return value.value
    plain = isinstance(value, ast.FormattedValue) and value.conversion == -1 and value.format_spec is None
    refuse(plain, "reserved-name f-string has a conversion or format spec")
    return None


def _names_reserved_token(parts) -> bool:
    return any(isinstance(p, str) and "reserved_token_" in p for p in parts)


def _name_template(cls) -> tuple:
    joined = (tuple(_fstring_part(v) for v in n.values) for n in ast.walk(cls) if isinstance(n, ast.JoinedStr))
    templates = [parts for parts in joined if _names_reserved_token(parts)]
    refuse(len(templates) == 1, f"reserved-name f-string: found {len(templates)}, need exactly one")
    refuse(templates[0].count(None) == 1, "reserved-name f-string must hold exactly one slot id")
    return templates[0]


def _is_n_words_not_equal(node) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return False
    return isinstance(node.ops[0], ast.NotEq) and isinstance(node.left, ast.Attribute) and node.left.attr == "n_words"


def _int_constant(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int)


def _vocab_total(cls) -> int:
    compares = [n for n in ast.walk(cls) if _is_n_words_not_equal(n) and _int_constant(n.comparators[0])]
    refuse(len(compares) == 1, f"hardcoded n_words comparison: found {len(compares)}, need exactly one")
    return compares[0].comparators[0].value


def parse_tokenization(source: str) -> Construction:
    cls = _find_class(source)
    return Construction(_pat_str(cls), _reserved_count(cls), _vocab_total(cls), _name_template(cls))


# --- the construction ----------------------------------------------------------------------------


def build(raw: dict, expect: Expect):
    """Return (Encoding, facts). `raw` maps FILES keys to bytes."""
    vocab = raw["vocab"]
    got = sha256_hex(vocab)
    refuse(expect.vocab_sha256 is None or got == expect.vocab_sha256,
           f"vocabulary sha256 {got} != pinned {expect.vocab_sha256}")
    refuse(expect.vocab_bytes is None or len(vocab) == expect.vocab_bytes,
           f"vocabulary is {len(vocab)} bytes, pinned {expect.vocab_bytes}")
    ranks = parse_ranks(vocab)
    refuse(len(ranks) == expect.base, f"ranks count {len(ranks)} != expected {expect.base}")

    cons = parse_tokenization(raw["tokenization"].decode("utf-8"))
    refuse(cons.reserved == expect.reserved,
           f"specials count (num_reserved_special_tokens) {cons.reserved} != expected {expect.reserved}")
    refuse(cons.total == expect.total, f"total vocabulary size in the source {cons.total} != expected {expect.total}")
    refuse(expect.base + expect.reserved == expect.total,
           f"expectation is inconsistent: {expect.base} + {expect.reserved} != {expect.total}")

    config = json.loads(raw["config"])
    refuse(config.get("pretokenize_regex") == cons.pat_str,
           "tokenizer_config.json pretokenize_regex differs from the source's pat_str")
    named = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
    outside = [i for i in named if not expect.base <= i < expect.total]
    refuse(not outside, f"config names specials outside the special block: {sorted(outside)[:5]}")
    refuse(len(set(named.values())) == len(named), "config names the same special twice")

    special = {named.get(i, cons.reserved_name(i)): i for i in range(expect.base, expect.total)}
    refuse(len(special) == expect.reserved, "special names collide: fewer distinct names than slots")
    enc = tiktoken.Encoding(name="qwen4-d3a", pat_str=cons.pat_str, mergeable_ranks=ranks, special_tokens=special)
    refuse(enc.n_vocab == expect.total, f"Encoding.n_vocab {enc.n_vocab} != {expect.total}")
    facts = {
        "pat_str": cons.pat_str,
        "pat_str_sha256": sha256_hex(cons.pat_str.encode("utf-8")),
        "ranks": len(ranks),
        "specials": len(special),
        "n_vocab": enc.n_vocab,
        "reserved_name_template": "".join("{id}" if p is None else p for p in cons.name_parts),
        "named_specials": {str(i): named[i] for i in sorted(named)},
    }
    return enc, facts


# --- the README self-test ------------------------------------------------------------------------


def readme_rows(text: str) -> list:
    """The printed block as [(id, token_text)], parsed the way qwen4_moe_tokenizer.rs does."""
    lines = text.splitlines()
    at = next((i for i, line in enumerate(lines) if line.rstrip() == README_OPENER), None)
    refuse(at is not None, "README opener sentence not found")
    rows = []
    for line in lines[at + 2 :]:
        if line.startswith("```"):
            break
        parts = line.split(None, 1)
        refuse(len(parts) == 2 and parts[0].isdigit(), f"README block line is not `<id> <repr>`: {line!r}")
        try:
            token_text = ast.literal_eval(parts[1])
        except (ValueError, SyntaxError):
            raise Refusal(f"README block line has no string repr: {line!r}") from None
        refuse(isinstance(token_text, str), f"README block repr is not a str: {line!r}")
        rows.append((int(parts[0]), token_text))
    refuse(rows, "README block not found or empty")
    return rows


def encode_segment(enc, text: str, allow_special: bool) -> list:
    mode = "allowed_special_all" if allow_special else "disallowed_special_empty"
    return MODES[mode](enc, text) if text else []


class ReadmeExpect(NamedTuple):
    count: int
    first: int
    last: int


README_EXPECT = ReadmeExpect(count=36, first=248_045, last=248_068)


def _user_span(text: str) -> tuple:
    """Offsets of the user turn's content; refuses a text whose user turn holds no literal <think>."""
    start = text.find(USER_OPEN)
    refuse(start >= 0, "README text has no user turn")
    start += len(USER_OPEN)
    end = text.find(TURN_END, start)
    refuse(end >= 0, "README user turn is not closed")
    refuse("<think>" in text[start:end], "README user text holds no literal <think>: the self-test would be vacuous")
    return start, end


def _first_mismatch(got: list, ids: list) -> int:
    return next((k for k, (a, b) in enumerate(zip(got, ids)) if a != b), min(len(got), len(ids)))


def readme_selftest(enc, readme_text: str, want: ReadmeExpect) -> dict:
    rows = readme_rows(readme_text)
    ids = [i for i, _ in rows]
    text = "".join(t for _, t in rows)
    refuse(len(ids) == want.count, f"README id count {len(ids)} != {want.count}")
    refuse(ids[0] == want.first and ids[-1] == want.last, f"README first/last ids {ids[0]}/{ids[-1]} != {want.first}/{want.last}")
    for i, t in rows:
        refuse(enc.decode([i]) == t, f"README id {i}: decode {enc.decode([i])!r} != printed {t!r}")
    start, end = _user_span(text)
    segments = [(text[:start], True), (text[start:end], False), (text[end:], True)]
    got = [i for s, allow in segments for i in encode_segment(enc, s, allow)]
    mismatch = _first_mismatch(got, ids)
    refuse(got == ids, f"README ids mismatch at position {mismatch}: got {got[mismatch:mismatch + 3]}, printed {ids[mismatch:mismatch + 3]}")
    whole = enc.encode(text, allowed_special="all")
    refuse(whole != ids, "encoding the whole README text with allowed_special=all equals the README ids: the user <think> was not exercised")
    return {
        "ids": want.count,
        "reproduced": True,
        "segmentation": "[system+user-open: all] [user text: disallowed_special=()] [turn-end through generation prompt: all]",
        "whole_string_all_mode_differs": True,
        "not_covered": "the chat wrapper's own segmenting (D3b); only the construction is checked",
    }


# --- cases ---------------------------------------------------------------------------------------


def expand(case: dict) -> str:
    refuse(("text" in case) != ("gen" in case), f"case {case.get('name')}: exactly one of text or gen")
    if "text" in case:
        return case["text"]
    gen = case["gen"]
    refuse(set(gen) <= {"prefix", "repeat", "count", "suffix"}, f"case {case['name']}: unknown gen keys {sorted(gen)}")
    refuse(isinstance(gen.get("repeat"), str) and gen["repeat"], f"case {case['name']}: gen.repeat must be a non-empty string")
    refuse(isinstance(gen.get("count"), int) and gen["count"] > 0, f"case {case['name']}: gen.count must be a positive int")
    refuse("expect_len" in case, f"case {case['name']}: a gen case must state expect_len")
    text = gen.get("prefix", "") + gen["repeat"] * gen["count"] + gen.get("suffix", "")
    refuse(len(text) == case["expect_len"], f"case {case['name']}: expanded length {len(text)} != expect_len {case['expect_len']}")
    return text


def load_cases(raw: bytes) -> list:
    cases = json.loads(raw)["cases"]
    names = [c.get("name") for c in cases]
    refuse(all(names) and len(set(names)) == len(names), "case names missing or duplicate")
    for c in cases:
        refuse(c.get("class") and c.get("separates"), f"case {c['name']}: class and separates are required")
    missing = [k for k in REQUIRED_CLASSES if not any(c["class"] == k for c in cases)]
    refuse(not missing, f"required class absent from cases: {missing}")
    return cases


def split_runs(s: str, cap: int):
    """K3's inner slicer (whitespace versus non-whitespace runs, cap per slice); control only."""
    length, in_space, start = 0, s[0].isspace() if s else False, 0
    for i, ch in enumerate(s):
        now = ch.isspace()
        if in_space ^ now:
            length, in_space = 1, now
            continue
        length += 1
        if length > cap:
            yield s[start:i]
            start, length = i, 1
    yield s[start:]


def k3_ids(enc, text: str, inner: int, outer) -> list:
    pieces = [text] if outer is None else [text[i : i + outer] for i in range(0, len(text), outer)]
    return [i for p in pieces for s in split_runs(p, inner) for i in enc.encode(s, disallowed_special=())]


class K3Caps(NamedTuple):
    inner: int
    outer: int


K3_CAPS = K3Caps(K3_INNER, K3_OUTER)


def k3_control(enc, text: str, expect, caps: K3Caps = K3_CAPS) -> dict:
    """Record whether K3's caps change the ids of `text`; assert it against `expect` when given."""
    whole = enc.encode(text, disallowed_special=())
    inner_only = k3_ids(enc, text, caps.inner, None)
    full = k3_ids(enc, text, caps.inner, caps.outer)
    got = {"inner": whole != inner_only, "outer": inner_only != full}
    if expect is not None:
        want = {"inner": "inner" in expect, "outer": "outer" in expect}
        refuse(got == want, f"k3_expect {sorted(expect)} but the control measured differs={got}")
    return {"inner_cap_changes_ids": got["inner"], "outer_cap_changes_ids": got["outer"]}


def _encode_checked(enc, case: dict, text: str, mode: str) -> list:
    ids = MODES[mode](enc, text)
    refuse(enc.decode_bytes(ids) == text.encode("utf-8"), f"case {case['name']} {mode}: ids do not decode back to the text")
    return ids


def _row(case: dict, text: str, mode: str, ids: list) -> dict:
    row = {"name": case["name"], "class": case["class"], "separates": case["separates"], "mode": mode,
           "text_chars": len(text), "text_utf8_sha256": sha256_hex(text.encode("utf-8")), "n_ids": len(ids), "ids": ids}
    row.update({"gen": case["gen"]} if "gen" in case else {"text": text})
    return row


def _control_for(enc, case: dict, text: str, mismatches: list):
    """The K3 control of a flagged case, or None; a failed expectation is collected, not raised."""
    if not case.get("k3_control"):
        return None
    try:
        return k3_control(enc, text, case.get("k3_expect"))
    except Refusal as err:
        mismatches.append(f"{case['name']}: {err}")
        return None


def run_case(enc, case: dict, mismatches: list) -> list:
    text = expand(case)
    rows = [_row(case, text, mode, _encode_checked(enc, case, text, mode)) for mode in MODES]
    control = _control_for(enc, case, text, mismatches)
    for row in rows:
        row.update({} if control is None else {"k3_control": control})
    return rows


# --- main ----------------------------------------------------------------------------------------


def stamp(path: Path, data: bytes) -> dict:
    return {"path": path.name, "sha256": sha256_hex(data), "bytes": len(data)}


def portable_argv(argv: list) -> list:
    """Script basename plus the flags, every path-like argument reduced to its basename."""
    return [Path(a).name if "/" in a else a for a in argv]


def check_portable(doc: dict) -> None:
    """The output is vendored byte-for-byte: no stamp path with a directory part, no user or
    machine path anywhere in the serialised document."""
    for key, entry in doc["inputs"].items():
        refuse("/" not in entry["path"], f"input stamp {key}: path {entry['path']!r} has a directory part")
    text = json.dumps(doc, ensure_ascii=True)
    for needle in ("/home", "/var/"):
        refuse(needle not in text, f"output contains {needle!r}: machine- or user-specific text")


def read_inputs(ref_dir: Path) -> dict:
    refuse(ref_dir.is_absolute() and ref_dir.is_dir(), f"--reference-dir must be an absolute directory: {ref_dir}")
    return {key: (ref_dir / name).read_bytes() for key, name in FILES.items()}


class Run(NamedTuple):
    raw: dict
    cases_raw: bytes
    facts: dict
    selftest: dict
    results: list
    mismatches: list


def generate(args) -> Run:
    """Everything that can refuse: validate paths, build the encoding, self-test, encode the cases."""
    refuse(args.out.is_absolute() and args.out.parent.is_dir(), f"--out must be an absolute path in an existing directory: {args.out}")
    refuse(args.cases.is_absolute(), "--cases must be absolute")
    raw = read_inputs(args.reference_dir)
    cases_raw = args.cases.read_bytes()
    enc, facts = build(raw, REAL)
    selftest = readme_selftest(enc, raw["readme"].decode("utf-8"), README_EXPECT)
    mismatches = []
    results = [row for case in load_cases(cases_raw) for row in run_case(enc, case, mismatches)]
    return Run(raw, cases_raw, facts, selftest, results, mismatches)


def document(args, run: Run) -> dict:
    driver = Path(__file__).resolve()
    inputs = {key: stamp(args.reference_dir / FILES[key], run.raw[key]) for key in FILES}
    inputs["cases"] = stamp(args.cases, run.cases_raw)
    inputs["driver"] = stamp(driver, driver.read_bytes())
    return {
        "_comment": "GENERATED by d3a_ids.py from the first-party tiktoken engine over the vendored vocabulary. Do not hand-edit: a Rust gate scores against these ids.",
        "argv": portable_argv(sys.argv),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "tiktoken": importlib.metadata.version("tiktoken"),
        "regex": importlib.metadata.version("regex"),
        "inputs": inputs,
        "pinned": {"vocab_sha256": REAL.vocab_sha256, "vocab_bytes": REAL.vocab_bytes, "base": REAL.base,
                   "reserved": REAL.reserved, "total": REAL.total},
        "construction": run.facts,
        "readme_selftest": run.selftest,
        "k3_control_mismatches": run.mismatches,
        "results": run.results,
    }


def report(args, doc: dict) -> int:
    results = doc["results"]
    classes = sorted({r["class"] for r in results})
    print(f"wrote {args.out}: {len(results)} rows, {len(results) // len(MODES)} cases, classes {classes}")
    print(f"README self-test: {doc['readme_selftest']['ids']} ids reproduced; tiktoken {doc['tiktoken']}")
    if not doc["k3_control_mismatches"]:
        return 0
    print("K3 CONTROL MISMATCH (the case does not separate as stated):", file=sys.stderr)
    for m in doc["k3_control_mismatches"]:
        print(f"  {m}", file=sys.stderr)
    return 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cases", type=Path, default=Path(__file__).resolve().with_name("cases.json"))
    args = ap.parse_args(argv)
    try:
        doc = document(args, generate(args))
        check_portable(doc)
    except Refusal as err:
        print(f"REFUSED: {err}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=True) + "\n")
    return report(args, doc)


if __name__ == "__main__":
    sys.exit(main())
