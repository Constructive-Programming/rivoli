"""Red/green proof for qwen4_moe_anchor_provenance. Stdlib only.

    python -I test_qwen4_moe_anchor_provenance.py --work /abs/scratch/dir

Plants and clean checks are both DATA: every plant must redden the check it targets (a wrong
message is not red) AND every clean check must hold.
"""

import argparse
import hashlib
import pathlib
import shutil
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen4_moe_anchor_provenance as P  # noqa: E402

NATURAL = '''
def dot_natural_key(s):
    parts = []
    for part in s.split("."):
        if part.isdigit():
            parts.append((0, int(part)))
        else:
            text = part.rstrip("0123456789")
            tail = part[len(text):]
            parts.append((1, text, int(tail)) if tail else (1, text))
    return parts

def load(sd):
    return sorted(sd.items(), key=lambda kv: dot_natural_key(kv[0]))
'''
BODY = NATURAL.replace("parts.append((1, text, int(tail)) if tail else (1, text))", "parts.append((1, part))")
USE = "sorted(sd.items(), key=lambda kv: dot_natural_key(kv[0]))"
VARIANTS = {
    "plain": NATURAL.replace("key=lambda kv: dot_natural_key(kv[0])", "key=lambda kv: kv[0]"),
    "defined_not_used": NATURAL.replace(USE, "sorted(sd.items())"),
    "isdigit_only": BODY,  # has int( and a split, sorts a digit part numerically, shard_N lexically
    "absent": "def other():\n    return 1\n",
}
LOCK_PINS = [("torch", "2.13.0+cpu"), ("transformers", "5.27.0"), ("numpy", "2.5.5"),
             ("tokenizers", "0.23.3"), ("huggingface-hub", "2.6.0"), ("kernels", "0.19.1")]
LOCK = "".join(f"{p}=={v}\n" for p, v in LOCK_PINS)
GOOD_ENV = {"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"}
GOOD_VERS = {p.replace("-", "_"): v for p, v in LOCK_PINS}
ALL_BLOBS = [*P.DIFFED_BLOBS.values(), P.LOADING_BLOB[1]]


def build_tree(base, loading=NATURAL, drop=None):
    for rel in ALL_BLOBS:
        f = base / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(loading if rel == P.LOADING_BLOB[1] else f"x {rel}\n")
    if drop:
        (base / P.DIFFED_BLOBS.get(drop, drop)).unlink()
    return base


def raises(fn, *fragments):
    """True iff fn exits with a message containing every fragment."""
    try:
        fn()
    except SystemExit as e:
        return all(f in str(e) for f in fragments)
    return False


def setup(work):
    t = SimpleNamespace(work=work)
    t.clean = build_tree(work / "clean")
    t.same = build_tree(work / "same")
    t.changed = build_tree(work / "changed")
    (t.changed / P.DIFFED_BLOBS["masking_utils"]).write_text("different\n")
    t.absent = build_tree(work / "absent", drop="integrations_moe")
    t.no_conv = build_tree(work / "no_conv", drop="conversion_mapping")
    t.lock = work / "venv.lock"
    t.lock.write_text(LOCK)
    t.fla = work / "fakefla"
    (t.fla / "fla").mkdir(parents=True)
    (t.fla / "fla" / "__init__.py").write_text("")
    t.diff = P.diff_against_release(t.changed, t.clean)
    t.diff_absent = P.diff_against_release(t.absent, t.clean)
    return t


def with_fla(t):
    sys.path.insert(0, str(t.fla))
    try:
        return P.preflight(GOOD_ENV)
    finally:
        sys.path.remove(str(t.fla))


def hdr(t, **kw):
    base = dict(lock_path=str(t.lock), root=str(t.clean), env=GOOD_ENV, installed=GOOD_VERS.get,
                module_version=lambda p: None)
    return P.header(P.HeaderArgs(**{**base, **kw}))


def preflight_problem(env, word):
    return any(word in p for p in P.preflight(env)["problems"])


def variant_tree_red(t, name):
    return not P.shard_order_is_numeric(build_tree(t.work / f"v_{name}", VARIANTS[name]))


def stale_dist(t):
    mods = {"torch": "2.13.0+cpu", "transformers": "5.27.0", "numpy": "2.5.5"}
    return raises(lambda: P.cross_check_modules({**GOOD_VERS, "numpy": "2.5.4"}.get, mods.get), "stale dist-info", "numpy")


def not_run_header(t):
    h = hdr(t, allow_missing_release_diff=True)
    return h["release_diff"] == P.NOT_RUN and list(h)[-2:] == ["release_diff", "golden_glob"]


def header_has_no_paths(t):
    text = repr(hdr(t, other_root=str(t.same)))
    return str(t.work) not in text and sys.executable not in text and "release_diff" in text


def tables():
    CLEAN = {
        "blobs ordered, conversion_mapping stamped, full sha": lambda t: all([
            list(P.stamp_blobs(t.clean)) == [*P.DIFFED_BLOBS, P.LOADING_BLOB[0]],
            P.stamp_blobs(t.clean)["masking_utils"] == hashlib.sha256((t.clean / "masking_utils.py").read_bytes()).hexdigest(),
        ]),
        "lock sha returned, kernels accepted": lambda t: all([
            P.check_versions(t.lock, GOOD_VERS.get) == hashlib.sha256(LOCK.encode()).hexdigest(),
            P.locked_versions(t.lock, GOOD_VERS.get)["kernels"] == "0.19.1",
        ]),
        "kernels absent (option A) accepted": lambda t: "kernels" not in P.locked_versions(t.lock, {**GOOD_VERS, "kernels": None}.get),
        "module cross-check agrees": lambda t: P.cross_check_modules(GOOD_VERS.get, GOOD_VERS.get) == {k: GOOD_VERS[k] for k in P.CROSS_CHECKED},
        "identical trees equal": lambda t: all(v["equal"] for v in P.diff_against_release(t.same, t.clean).values()),
        "natural key orders shards 2,10,11": lambda t: P.source_sorts_shards_numerically(NATURAL),
        "natural-key tree accepted": lambda t: P.shard_order_is_numeric(t.clean),
        "preflight ok": lambda t: all([P.preflight(GOOD_ENV)["ok"], P.require(GOOD_ENV)["ok"]]),
        "kernels reported, not failed": lambda t: P.preflight(GOOD_ENV)["kernels_option"] in ("A", "B"),
        "header with diff carries it, no abs path": header_has_no_paths,
    }

    PLANTS = {
        "missing blob named": lambda t: raises(lambda: P.stamp_blobs(t.absent), "integrations/moe.py"),
        "missing conversion_mapping named": lambda t: raises(lambda: P.stamp_blobs(t.no_conv), "conversion_mapping.py"),
        "version mismatch names pkg and both": lambda t: raises(lambda: P.check_versions(t.lock, {**GOOD_VERS, "numpy": "2.5.4"}.get), "numpy", "2.5.5", "2.5.4"),
        "installed kernels off the lock reddens": lambda t: raises(lambda: P.check_versions(t.lock, {**GOOD_VERS, "kernels": "0.19.0"}.get), "kernels", "0.19.1"),
        "stale dist-info reddens": stale_dist,
        "changed file unequal, others equal": lambda t: all([
            not t.diff["masking_utils"]["equal"],
            t.diff["cache_utils"]["equal"],
            t.diff["masking_utils"]["sha_a"] != t.diff["masking_utils"]["sha_b"],
        ]),
        "absent counterpart reported, not skipped": lambda t: all([
            t.diff_absent["integrations_moe"]["sha_b"] is None,
            not t.diff_absent["integrations_moe"]["equal"],
            len(t.diff_absent) == len(P.DIFFED_BLOBS),
        ]),
        "conversion_mapping is diffed": lambda t: not P.diff_against_release(t.no_conv, t.clean)["conversion_mapping"]["equal"],
        "no key= use of the natural key": lambda t: variant_tree_red(t, "plain"),
        "key defined but unused": lambda t: variant_tree_red(t, "defined_not_used"),
        "isdigit-only key sorts shard_11 before shard_2": lambda t: variant_tree_red(t, "isdigit_only"),
        "key function absent": lambda t: variant_tree_red(t, "absent"),
        "HF_HUB_OFFLINE unset reddens": lambda t: preflight_problem({"USE_HUB_KERNELS": "NO"}, "HF_HUB_OFFLINE"),
        "USE_HUB_KERNELS unset reddens": lambda t: preflight_problem({"HF_HUB_OFFLINE": "1"}, "USE_HUB_KERNELS"),
        "require raises joined problems": lambda t: raises(lambda: P.require({}), "HF_HUB_OFFLINE", "USE_HUB_KERNELS"),
        "importable fla reddens": lambda t: any(p.startswith("fla ") for p in with_fla(t)["problems"]),
        "header without diff refuses by default": lambda t: raises(lambda: hdr(t), "NOT RUN"),
        "header NOT RUN marker when allowed": not_run_header,
    }
    return CLEAN, PLANTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    work = pathlib.Path(ap.parse_args().work)
    assert work.is_absolute() and not str(work).startswith("/tmp"), "--work must be an absolute non-/tmp path"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t = setup(work)
    clean, plants = tables()
    results = [("GREEN", "clean", n, f(t)) for n, f in clean.items()] + [("RED", "plant", n, f(t)) for n, f in plants.items()]
    for word, kind, name, ok in results:
        print(f"{word if ok else 'NOT ' + word}  {kind}: {name}")
    assert all(r[3] for r in results), "a check failed to hold or a plant failed to go red"
    print("ALL PLANTS RED, CLEAN GREEN")


if __name__ == "__main__":
    main()
