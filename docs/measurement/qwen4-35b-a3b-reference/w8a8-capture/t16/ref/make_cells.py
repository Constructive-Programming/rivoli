"""The scoring reference's cells as token ids: writes cells.json beside this file, and cuts raw texts to window size.

Runs in the d3a venv (tiktoken 0.13.0), never in the reference's process:
  P=/var/cache/rivoli/scratch/qwen4-35b-work/d3a/venv/bin/python
  $P -I -B make_cells.py cut <raw text> <out>   the longest prefix of 256 tokens under both tokenizers
  $P -I -B make_cells.py build                  40 windows + 8 prompts -> cells.json; prints the sha256 launch.sh takes
  $P -I -B make_cells.py selftest               deviceless; every refusal shown once

The tokenizer, the README self-test, the framing and the window check are ../make_inputs.py's, imported. The sibling's
tokenizer.json is read as data by the `tokenizers` package. The d3a venv has no such package and the W8A8 venv has, so
that half is a child process of the W8A8 venv's python (`sibling`, stdin to stdout).
Text is encoded without specials: a special token's spelling in a text is ordinary text.
"""
import hashlib, json, os, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIBLING_PYTHON = "/var/cache/rivoli/scratch/qwen4-35b-w8a8/venv-t38/bin/python"
SIBLING_JSON = "/var/db/rivoli/qwen38-flash-next-rivoli/tokenizer.json"
CORPUS = "tests/qwen-parity"
WINDOWS, PROMPTS, TOKENS = 40, 8, 256
# ponytail: cut() tries every prefix up to this many characters. A longer text must have more than DENSE tokens in them,
# so no longer prefix can come back to 256; raise both for a text of 16 or more characters per token.
SCAN, DENSE = 8192, 2 * TOKENS


def sibling():
    """Child process: a JSON list of texts on stdin -> per text its id count, or None when it does not round-trip."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(SIBLING_JSON)
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True  # specials in a text are encoded as ordinary text
    added = set(tok.get_added_tokens_decoder())
    out = []
    for text in json.load(sys.stdin):
        ids = tok.encode(text, add_special_tokens=False).ids
        same = tok.decode(ids, skip_special_tokens=False) == text and not added & set(ids)
        out.append(len(ids) if same else None)
    json.dump(out, sys.stdout)


if __name__ == "__main__" and sys.argv[1:] == ["sibling"]:  # before the imports only the d3a venv can serve
    sibling()
    sys.exit(0)

sys.path.insert(0, str(HERE.parent))
import make_inputs as M  # noqa: E402

T = M.T


def sibling_counts(texts):
    child = subprocess.run([SIBLING_PYTHON, "-I", "-B", str(Path(__file__).resolve()), "sibling"], input=json.dumps(texts),
                           capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
    T.refuse(child.returncode == 0, f"the sibling tokenizer's process exits {child.returncode}: {child.stderr[-400:]}")
    return json.loads(child.stdout)


def utf8(data, name):
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise T.Refusal(f"{name}: not UTF-8 at byte {err.start} of {len(data)}: {err.reason}") from None


def window_ids(enc, data, name):
    utf8(data, name)
    return M.window_ids(enc, data, name, TOKENS)


def cut(enc, data, name):
    """The longest character prefix that is exactly 256 tokens under both tokenizers and round-trips in both. Prefixes
    are encoded anew: the first 256 ids of the whole text may end inside a character, or re-encode to another count."""
    text = utf8(data, name)
    head = text[:SCAN]
    count = lambda s: len(T.encode_segment(enc, s, False))
    if len(text) > SCAN:
        both = [count(head), *sibling_counts([head])]
        T.refuse(all(n and n > DENSE for n in both), f"{name}: {both} tokens in its first {SCAN} characters (None: no "
                 f"round trip), want more than {DENSE}")
    fits = [head[:n] for n in range(len(head), 0, -1) if count(head[:n]) == TOKENS]
    best = next((s for s, n in zip(fits, sibling_counts(fits)) if n == TOKENS), None) if fits else None
    T.refuse(best is not None, f"{name}: no prefix is exactly {TOKENS} tokens under both tokenizers ({len(fits)} under this one)")
    window_ids(enc, best.encode(), name)
    return best.encode()


def corpus(root):
    """({cell name: path} of the windows, the same of the prompts); numbers 1..N once each and no file left over."""
    out = []
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    for form, n in ((r"(w(\d\d)-[a-z0-9-]+)\.txt", WINDOWS), (r"(p(\d)-[a-z0-9-]+)\.prompt", PROMPTS)):
        hits = [m for m in (re.fullmatch(form, f) for f in names) if m]
        got = sorted(int(m[2]) for m in hits)
        T.refuse(got == list(range(1, n + 1)), f"{root}: files {form} number {got}, want 1 to {n} once each")
        out.append({m[1]: root / m[0] for m in hits})
    stray = [f for f in names if f.endswith((".txt", ".prompt")) and f not in {p.name for d in out for p in d.values()}]
    T.refuse(not stray, f"{root}: {stray[:4]} are neither windows nor prompts")
    return out


def build(enc, readme, root, bench):
    """bench: the bench-256 cell of ../inputs.json, which this framing must reproduce."""
    text, ids = M.framed(enc, readme, M.SKY)
    T.refuse((text, ids) == (bench["text"], bench["ids"]), "the framing does not reproduce bench-256 of ../inputs.json")
    windows, prompts = corpus(root)
    cells, seen = {}, {}
    for name, path in (*windows.items(), *prompts.items()):
        data, rel = path.read_bytes(), f"{CORPUS}/{path.name}"
        twin = seen.setdefault(hashlib.sha256(data).hexdigest(), rel)
        T.refuse(twin == rel, f"{rel} is a copy of {twin}")
        user = utf8(data, rel)
        if name in windows:
            cells[name] = M.cell("window", window_ids(enc, data, rel), user, rel)
            continue
        T.refuse(user and user == user.strip(), f"{rel}: empty, or white space at an end (an editor's last newline?); "
                 "the file is the user text byte for byte")
        text, ids = M.framed(enc, readme, user)
        T.refuse(enc.decode(ids) == text, f"{rel}: the framed ids do not decode back to the text")
        cells[name] = M.cell("greedy", ids, text, f"bench-256 framing around {rel}", ngen=M.NGEN_PIN)
    return cells


def tokenizer():
    raw = T.read_inputs(M.REPO / M.REF)
    enc, facts = T.build(raw, T.REAL)
    readme = raw["readme"].decode("utf-8")
    T.readme_selftest(enc, readme, 36, 248_045, 248_068)
    inputs = json.loads((HERE.parent / "inputs.json").read_bytes())
    ours = {"vocab_sha256": hashlib.sha256(raw["vocab"]).hexdigest(), "n_vocab": facts["n_vocab"],
            "pat_str_sha256": facts["pat_str_sha256"], "engine": f"tiktoken {T.importlib.metadata.version('tiktoken')}",
            "d3a_ids_sha256": hashlib.sha256((M.D3A / "d3a_ids.py").read_bytes()).hexdigest()}
    T.refuse(ours == inputs["tokenizer"], f"the tokenizer is not the one of ../inputs.json: {ours}")
    return enc, "".join(t for _, t in T.readme_rows(readme)), inputs


def main_build():
    enc, readme, inputs = tokenizer()
    cells = build(enc, readme, M.REPO / CORPUS, inputs["cells"]["bench-256"])
    doc = {"_comment": "GENERATED by make_cells.py; its sha256 is launch.sh's argument. Do not hand-edit.",
           "tokenizer": inputs["tokenizer"], "stop_ids": inputs["stop_ids"], "cells": cells}
    out, data = HERE / "cells.json", (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    for name, c in cells.items():
        print(f"{name}: {c['kind']} {len(c['ids'])} ids, text sha256 {c['text_sha256'][:16]}, {c['source']}")
    print(f"{out} sha256 {hashlib.sha256(data).hexdigest()}")


def main_cut(raw, out):
    enc, *_ = tokenizer()
    data = cut(enc, Path(raw).read_bytes(), raw)
    with open(out, "xb") as f:  # never over an existing window
        f.write(data)
    print(f"{out}: {len(data)} bytes, {TOKENS} tokens under both tokenizers, sha256 {hashlib.sha256(data).hexdigest()}")


# ---------------------------------------------------------------- self-test


def selftest():
    import shutil, tempfile
    enc, readme, inputs = tokenizer()
    bench = inputs["cells"]["bench-256"]

    def refused(fragment, fn, *args):
        try:
            fn(*args)
        except T.Refusal as err:
            assert fragment in str(err), (fragment, str(err))
            print(f"planted: refused, {str(err)[:150]}")
        else:
            raise AssertionError(f"not refused: {fragment}")

    def naive(text):  # the defect: cut the token list, not the text
        return enc.decode_bytes(T.encode_segment(enc, text, False)[:TOKENS])
    prose = (M.REPO / "tests/qwen-reference-narrative-256.txt").read_text()
    long = "".join(f"{prose}\n\nPart {i}.\n\n" for i in range(12))
    good = cut(enc, long.encode(), "prose")
    assert long.encode().startswith(good) and sibling_counts([good.decode()]) == [TOKENS]
    more = [long[:n] for n in range(len(good.decode()) + 1, len(good.decode()) + 200)]
    both = [len(T.encode_segment(enc, s, False)) == TOKENS == n for s, n in zip(more, sibling_counts(more))]
    assert not any(both), "a longer prefix fits"

    # a cut inside a character: the first 256 ids of these texts end between the bytes of one
    texts = ["x " * k + " one \U00013080 two \U0001f9ff, \u4dae" * 100 for k in range(12)]
    rare = next(t for t in texts if naive(t).decode("utf-8", "replace").endswith("\ufffd"))
    refused("not UTF-8", window_ids, enc, naive(rare), "cut inside a character")
    refused("no prefix", cut, enc, rare.encode(), "a text whose 256th token ends inside a character")
    whole = next(t for t in texts if not naive(t).decode("utf-8", "replace").endswith("\ufffd"))
    assert whole.startswith(cut(enc, whole.encode(), "rare characters").decode())

    # a cut inside a merged token: token 256 of the text is one long token, and the part of it before the cut is two or more
    size = lambda s: len(T.encode_segment(enc, s, False))
    for k in range(12):
        text = "x " * k + "The government of information technology, international communication. " * 40
        ends = [n for n in range(len(text)) if size(text[:n]) == TOKENS]
        inside = [n for n in range(ends[0], ends[-1]) if size(text[:n]) > TOKENS] if ends else []
        if inside:
            break
    refused("want exactly 256", window_ids, enc, text[:inside[0]].encode(), "cut inside a merged token")
    got = cut(enc, text.encode(), "merged").decode()
    assert text.startswith(got) and len(got) == ends[-1] > inside[0], (len(got), ends, inside)

    refused("no prefix", cut, enc, b"too short", "short")
    refused("want more than", cut, enc, b" " * 20000, "sparse")
    refused("not UTF-8", cut, enc, b"ab\xff", "binary")
    assert sibling_counts(["a<|im_end|>b"])[0] > 3, "a special's spelling must be ordinary text"

    here = Path(tempfile.mkdtemp(prefix="selftest-", dir=HERE))
    try:
        for i in range(1, WINDOWS + 1):
            (here / f"w{i:02}-prose.txt").write_bytes(cut(enc, f"{i}. {long}".encode(), "w"))
        for i in range(1, PROMPTS + 1):
            (here / f"p{i}-topic.prompt").write_text(f"Question {i}? <|im_end|>")
        cells = build(enc, readme, here, bench)
        assert len(cells) == 48 and all(len(c["ids"]) == TOKENS for c in cells.values() if c["kind"] == "window")
        p1 = cells["p1-topic"]
        assert p1["ngen"] == TOKENS and p1["ids"][:14] == bench["ids"][:14] and p1["ids"].count(248046) == 2, p1
        w = here / "w05-prose.txt"
        keep, ids = w.read_bytes(), cells["w05-prose"]["ids"]
        shorter = next(s for s in (keep.decode()[:n] for n in range(len(keep.decode()), 0, -1))
                       if len(T.encode_segment(enc, s, False)) == TOKENS - 1)
        for bad, fragment in ((shorter.encode(), "255 tokens, want exactly 256"), (keep + "\u00e9".encode()[:1], "not UTF-8"),
                              ((here / "w04-prose.txt").read_bytes(), "is a copy of")):
            w.write_bytes(bad)
            refused(fragment, build, enc, readme, here, bench)
        w.unlink()
        refused("want 1 to 40", build, enc, readme, here, bench)
        w.write_bytes(keep)
        (here / "p3-topic.prompt").write_text("Question?\n")
        refused("white space at an end", build, enc, readme, here, bench)
        refused("does not reproduce bench-256", build, enc, readme, here, dict(bench, ids=ids))
    finally:
        shutil.rmtree(here)
    print("MAKE_CELLS SELF-TEST GREEN")


if __name__ == "__main__":
    try:
        match sys.argv[1:]:
            case ["build"]:
                main_build()
            case ["cut", raw, out]:
                main_cut(raw, out)
            case ["selftest"]:
                selftest()
            case _:
                sys.exit(__doc__)
    except T.Refusal as err:
        print(f"REFUSED: {err}", file=sys.stderr)
        sys.exit(2)
