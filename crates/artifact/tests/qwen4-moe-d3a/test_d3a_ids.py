"""Self-test for d3a_ids.py. Run with the venv python:  <venv>/bin/python -I test_d3a_ids.py

Deviceless, no reference directory: a tiny synthetic vocabulary is built here and pushed through
the driver's own build/parse/README/case code paths. Plants are data: each is a broken variant of
the clean inputs that must be refused with a SPECIFIC message fragment (the assertion the driver
added), so a plant that reddens for another reason is itself a failure. The clean variant must pass.
"""

import base64
import importlib.util
import json
import re
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("d3a_ids", HERE / "d3a_ids.py")
d3a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d3a)

PIECES = [
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
]
MERGES = [b" t", b"he", b"the", b"in", b"ing", b" the"]
BASE = 256 + len(MERGES)
RESERVED = 8
TOTAL = BASE + RESERVED
EXPECT = d3a.Expect(None, None, BASE, RESERVED, TOTAL)
README_TEXT_USER = "hi <think>"


def make_source(reserved=RESERVED, total=TOTAL, pat_expr=None, template='f"<|reserved_token_{i}|>"', cls="Qwen4Tokenizer"):
    pat = pat_expr or "(\n" + "\n".join('        r"%s"' % p for p in PIECES) + "\n    )"
    return (
        f"class {cls}(Base):\n"
        f"    num_reserved_special_tokens = {reserved}\n"
        f"    pat_str = {pat}\n"
        "    def __init__(self):\n"
        f"        self.s = {{known.get(i, {template}): i for i in range(a, b)}}\n"
        f"        if self.n_words != {total}:\n"
        "            raise ValueError('x')\n"
    )


def make_vocab(tokens=None, ranks=None):
    tokens = tokens or [bytes([i]) for i in range(256)] + MERGES
    ranks = ranks or range(len(tokens))
    return "".join(f"{base64.b64encode(t).decode()} {r}\n" for t, r in zip(tokens, ranks)).encode()


def make_config(regex="".join(PIECES), named=None):
    named = named or {BASE: "<|im_start|>", BASE + 1: "<|im_end|>", BASE + 2: "<think>"}
    return json.dumps({"pretokenize_regex": regex, "added_tokens_decoder": {str(k): {"content": v} for k, v in named.items()}}).encode()


def make_raw():
    return {"vocab": make_vocab(), "tokenization": make_source().encode(), "config": make_config(), "readme": b""}


def make_readme(enc, user=README_TEXT_USER):
    text = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
    a = text.index(user)
    b = a + len(user)
    ids = d3a.encode_segment(enc, text[:a], True) + d3a.encode_segment(enc, text[a:b], False) + d3a.encode_segment(enc, text[b:], True)
    rows = "\r\n".join(f"{i:>6} {enc.decode([i])!r}" for i in ids)
    return f"intro\r\n{d3a.README_OPENER}\r\n```\r\n{rows}\r\n```\r\ntail\r\n", ids


def check_modes(enc):
    """The two modes must differ on a special: honoured in one, split into ordinary ids in the other."""
    sp = "<|im_start|>"
    on = d3a.MODES["allowed_special_all"](enc, sp)
    off = d3a.MODES["disallowed_special_empty"](enc, sp)
    assert on == [BASE], f"special not honoured in allowed_special=all mode: {on}"
    assert len(off) > 1 and all(i < BASE for i in off), f"special not split in disallowed_special=() mode: {off}"


class Fake:
    """An encoder that ignores the mode kwargs: always one mode, whatever was asked."""

    def __init__(self, real, **fixed):
        self.real, self.fixed = real, fixed

    def encode(self, text, **_ignored):
        return self.real.encode(text, **self.fixed)


def expect_refusal(label, fn, fragment):
    try:
        fn()
    except (d3a.Refusal, AssertionError) as err:
        assert fragment in str(err), f"plant {label}: reddened with the wrong message: {err}"
        print(f"  red  {label}: {err}"[:200])
        return
    raise AssertionError(f"plant {label}: stayed GREEN, the check did not fire")


def clean_checks():
    raw = make_raw()
    enc, facts = d3a.build(raw, EXPECT)
    assert facts["specials"] == RESERVED and facts["n_vocab"] == TOTAL
    assert facts["named_specials"] == {str(BASE): "<|im_start|>", str(BASE + 1): "<|im_end|>", str(BASE + 2): "<think>"}
    assert facts["reserved_name_template"] == "<|reserved_token_{id}|>", facts["reserved_name_template"]
    assert facts["pat_str"] == "".join(PIECES), "ast read of the implicit-concatenated pattern"
    check_modes(enc)
    # reserved spelling is positional: an unnamed slot is special, a named slot's reserved spelling is not,
    # and one past the block is plain text.
    allow = d3a.MODES["allowed_special_all"]
    assert allow(enc, f"<|reserved_token_{BASE + 3}|>") == [BASE + 3]
    assert allow(enc, f"<|reserved_token_{TOTAL - 1}|>") == [TOTAL - 1]
    assert allow(enc, f"<|reserved_token_{BASE}|>") != [BASE]
    assert all(i < BASE for i in allow(enc, f"<|reserved_token_{TOTAL}|>"))
    for text in ["", "the thing", "in the thing 2024!", "it's  fine\r\n", "你好 hello", f"x<|im_end|>y", "\U0001f680"]:
        for mode, fn in d3a.MODES.items():
            assert enc.decode_bytes(fn(enc, text)) == text.encode(), f"round trip {mode} {text!r}"
    readme, ids = make_readme(enc)
    got = d3a.readme_selftest(enc, readme, d3a.ReadmeExpect(len(ids), BASE, BASE + 2))
    assert got["reproduced"] and got["whole_string_all_mode_differs"]
    return raw, enc, readme, ids


def case_checks():
    gen = {"name": "g", "gen": {"prefix": " ", "repeat": "*", "count": 420_000}, "expect_len": 420_001}
    text = d3a.expand(gen)
    assert len(text) == 420_001 and text[0] == " " and text[1] == text[-1] == "*"
    assert d3a.expand({"name": "t", "text": "abc"}) == "abc"
    assert d3a.expand({"name": "s", "gen": {"prefix": "x", "repeat": "ab", "count": 3, "suffix": "y"}, "expect_len": 8}) == "xabababy"
    base_cases = [
        {"name": f"case_{k}", "class": k, "text": "x", "separates": "s"} for k in d3a.REQUIRED_CLASSES
    ]
    assert len(d3a.load_cases(json.dumps({"cases": base_cases}).encode())) == len(base_cases)
    return base_cases


def by_class(cases, name):
    return [c for c in cases if c["class"] == name]


def outer_cap_checks(texts):
    cap, grid = d3a.K3_OUTER, d3a.K3_INNER
    outer = texts["outer_cap_space_star_420000"]
    first_run = len(outer) - len(outer.lstrip())
    assert len(outer) > cap and outer[cap - 1] == outer[cap] == "*", "outer case: char at the cap is not mid-run"
    assert (cap - first_run) % grid != 0, "outer case: the cap lands on the inner grid"
    assert len(texts["outer_cap_grid_hold_400001"]) == 400_001 and cap % grid == 0


def inner_cap_checks(cases, texts):
    longest = max(len(m) for c in by_class(cases, "inner_cap_run") for m in re.findall(r"\s+|\S+", texts[c["name"]]))
    assert longest > d3a.K3_INNER, f"no inner-cap case has a same-class run over {d3a.K3_INNER}"


def special_slot_checks(cases, texts):
    ids = [int(m) for c in by_class(cases, "special_slot_256plus") for m in re.findall(r"<\|reserved_token_(\d+)\|>", texts[c["name"]])]
    assert ids and all(i >= d3a.REAL.base + 256 for i in ids), f"slot-256 ids {ids}"


def presence_checks(cases, texts):
    assert any(texts[c["name"]] == "JavaScript" for c in by_class(cases, "javascript"))
    assert any("<think>" in texts[c["name"]] for c in by_class(cases, "user_think"))
    assert any(c["name"] == "user_think_readme_user_text" for c in cases)
    assert not [c for c in cases if "gen" in c and "text" in c]


def real_cases_checks():
    cases = d3a.load_cases((HERE / "cases.json").read_bytes())
    texts = {c["name"]: d3a.expand(c) for c in cases}
    outer_cap_checks(texts)
    inner_cap_checks(cases, texts)
    special_slot_checks(cases, texts)
    presence_checks(cases, texts)
    print(f"  real cases.json: {len(cases)} cases, classes {sorted({c['class'] for c in cases})}")


class Clean(NamedTuple):
    raw: dict
    enc: object
    readme: str
    ids: list
    base_cases: list


def build_plants(c: Clean):
    def broken(**fields):
        return lambda: d3a.build({**c.raw, **fields}, EXPECT)

    src = lambda **kw: make_source(**kw).encode()
    vocab_missing_line = "".join(make_vocab().decode().splitlines(True)[:-1]).encode()
    vocab_bad_rank = make_vocab().replace(b" 7\n", b" 8\n", 1)
    rows = [
        ("specials count 8 -> 7", broken(tokenization=src(reserved=7)), "specials count"),
        ("total vocabulary constant +1", broken(tokenization=src(total=TOTAL + 1)), "total vocabulary size"),
        ("one rank line dropped", broken(vocab=vocab_missing_line), "ranks count"),
        ("rank sequence broken", broken(vocab=vocab_bad_rank), "rank sequence broken"),
        ("pat_str is a call, not a literal", broken(tokenization=src(pat_expr="build_pattern()")), "not a literal"),
        ("tokenization source is a syntax error", broken(tokenization=b"class Qwen4Tokenizer(:\n"), "does not parse"),
        ("class renamed, pattern not found", broken(tokenization=src(cls="Other")), "class Qwen4Tokenizer"),
        ("reserved-name f-string renamed away", broken(tokenization=src(template='f"<|r_{i}|>"')), "reserved-name f-string: found 0"),
        ("config pretokenize_regex differs", broken(config=make_config(regex="".join(PIECES[:-1]))), "pretokenize_regex"),
        ("config names a special outside the block", broken(config=make_config(named={5: "<x>"})), "outside the special block"),
        ("vocabulary sha256 pin wrong", lambda: d3a.build(c.raw, EXPECT._replace(vocab_sha256="0" * 64)), "sha256"),
        ("vocabulary byte-length pin wrong", lambda: d3a.build(c.raw, EXPECT._replace(vocab_bytes=1)), "bytes"),
        ("expected total off by one", lambda: d3a.build(c.raw, EXPECT._replace(total=TOTAL + 1)), "total vocabulary size"),
    ]
    for row in rows:
        expect_refusal(*row)


def mode_plants(c: Clean):
    """A wrapper that ignores the mode must redden check_modes on the matching half."""
    expect_refusal("mode ignored: always disallowed", lambda: check_modes(Fake(c.enc, disallowed_special=())), "not honoured")
    expect_refusal("mode ignored: always allowed", lambda: check_modes(Fake(c.enc, allowed_special="all")), "not split")


def readme_plants(c: Clean):
    n = len(c.ids)
    good = d3a.ReadmeExpect(n, BASE, BASE + 2)
    bad_id = c.readme.replace(f"{c.ids[3]:>6} ", f"{c.ids[3] + 1:>6} ", 1)
    no_think, no_think_ids = make_readme(c.enc, user="hi there")
    rows = [
        ("README id altered", bad_id, good, "README id"),
        ("README count wrong", c.readme, good._replace(count=n + 1), "README id count"),
        ("README first id wrong", c.readme, good._replace(first=BASE + 1), "first/last"),
        ("README opener missing", c.readme.replace(d3a.README_OPENER, "x"), good, "opener"),
        ("README user text without <think> is vacuous", no_think, good._replace(count=len(no_think_ids)), "vacuous"),
    ]
    for label, text, want, fragment in rows:
        expect_refusal(label, lambda text=text, want=want: d3a.readme_selftest(c.enc, text, want), fragment)


def case_plants(c: Clean):
    first = c.base_cases[0]
    gen = {"name": "g", "class": "digit_run", "separates": "s", "gen": {"repeat": "*", "count": 5}}
    lists = [
        ("duplicate case name", [first, dict(first)], "duplicate"),
        ("required class dropped", c.base_cases[1:], "required class absent"),
        ("case lacks separates", [{k: v for k, v in first.items() if k != "separates"}, *c.base_cases[1:]], "separates are required"),
    ]
    for label, cases, fragment in lists:
        expect_refusal(label, lambda cases=cases: d3a.load_cases(json.dumps({"cases": cases}).encode()), fragment)
    expansions = [
        ("gen without expect_len", gen, "must state expect_len"),
        ("gen with wrong expect_len", {**gen, "expect_len": 6}, "expanded length"),
        ("text and gen together", {**gen, "text": "x"}, "exactly one of text or gen"),
        ("gen with unknown key", {**gen, "expect_len": 5, "gen": {"repeat": "*", "count": 5, "pad": 1}}, "unknown gen keys"),
    ]
    for label, case, fragment in expansions:
        expect_refusal(label, lambda case=case: d3a.expand(case), fragment)


def k3_plants(c: Clean):
    """The K3 control, with tiny caps so the synthetic vocabulary shows the effect."""
    caps = d3a.K3Caps(inner=5, outer=12)
    long_text = "the" * 20
    got = d3a.k3_control(c.enc, long_text, ["inner", "outer"], caps)
    assert got == {"inner_cap_changes_ids": True, "outer_cap_changes_ids": True}, got
    short = d3a.k3_control(c.enc, "the", [], caps)
    assert short == {"inner_cap_changes_ids": False, "outer_cap_changes_ids": False}, short
    expect_refusal("k3 control: outer claimed absent but present", lambda: d3a.k3_control(c.enc, long_text, ["inner"], caps), "k3_expect")
    expect_refusal("k3 control: short text claimed to differ", lambda: d3a.k3_control(c.enc, "the", ["inner"], caps), "k3_expect")


def plants(c: Clean):
    for group in (build_plants, mode_plants, readme_plants, case_plants, k3_plants):
        group(c)


def portable_checks():
    doc = {"inputs": {"vocab": {"path": "tiktoken.model"}}, "argv": d3a.portable_argv(["/a/b/d3a_ids.py", "--out", "/x/y/o.json"])}
    assert doc["argv"] == ["d3a_ids.py", "--out", "o.json"], doc["argv"]
    d3a.check_portable(doc)
    expect_refusal("stamp path with a directory part", lambda: d3a.check_portable({**doc, "inputs": {"vocab": {"path": "/x/tiktoken.model"}}}), "directory part")
    expect_refusal("/home anywhere in the output", lambda: d3a.check_portable({**doc, "argv": ["/home/u/x"]}), "'/home'")
    expect_refusal("/var/ anywhere in the output", lambda: d3a.check_portable({**doc, "note": "see /var/cache"}), "'/var/'")


def main():
    print("clean:")
    clean = clean_checks()
    base_cases = case_checks()
    real_cases_checks()
    print("plants:")
    plants(Clean(*clean, base_cases))
    portable_checks()
    print("ALL PLANTS RED, CLEAN GREEN")


main()
