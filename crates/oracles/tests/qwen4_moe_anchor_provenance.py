"""What the qwen4_moe CPU anchor run WAS: file hashes, versions, environment, shard order.

Stdlib only at import time. The installed package is read as DATA (bytes and source text); the one
thing executed from it is the pure function `dot_natural_key`, extracted by `ast` and run alone, so
the behaviour tested is that of the very bytes that get stamped, with no transformers import.

Nothing here decides what a difference means: `diff_against_release` reports, the caller judges.
The member's golden files are named `qwen4-moe-anchor-*`, which must never match the sibling's
`qwen-anchor-decode-*.bin` glob (the sibling's version-drift check reads the first match).

The checkpoint was written by transformers 5.26.0.dev0. That is a dev build identified by a git
commit, NOT a release: there is no PyPI artifact, so the second tree for the release diff has to be
a source checkout at the commit that set `__version__` to 5.26.0.dev0.
"""

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import re
import sys
from typing import Callable, NamedTuple, Optional

GOLDEN_GLOB = "qwen4-moe-anchor-*"

# Blobs that hold arithmetic or the order it is assembled in, relative to the transformers package
# directory. All are stamped and all are diffed against the checkpoint-writing release.
DIFFED_BLOBS = {
    "modeling_qwen4_moe": "models/qwen4_moe/modeling_qwen4_moe.py",
    "masking_utils": "masking_utils.py",
    "cache_utils": "cache_utils.py",
    "integrations_moe": "integrations/moe.py",
    "integrations_finegrained_fp8": "integrations/finegrained_fp8.py",
    # Holds the `Concatenate` that consumes the n-gram shard order.
    "conversion_mapping": "conversion_mapping.py",
}
# Stamped, not diffed: it decides load ORDER (`dot_natural_key`), it holds no arithmetic.
LOADING_BLOB = ("core_model_loading", "core_model_loading.py")

LOCKED_PACKAGES = ("torch", "transformers", "numpy", "tokenizers", "huggingface_hub")
# Pinned in the lock; imported by transformers under option B, absent under option A.
OPTIONAL_LOCKED = ("kernels",)
# Modules whose `__version__` is cross-checked against dist-info (stale dist-info must redden).
CROSS_CHECKED = ("torch", "transformers", "numpy")
REQUIRED_ENV = {"HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"}
# Importable => a body is replaced under the same call. `kernels` is reported, not forbidden.
FORBIDDEN_PACKAGES = ("fla", "causal_conv1d")

# Shards are `ngram_embedding.shard_N.weight`; only the trailing-digits branch of the key orders
# them numerically, so the probe is exactly that shape.
SHARD_PROBE = ["ngram_embedding.shard_11.weight", "ngram_embedding.shard_2.weight", "ngram_embedding.shard_10.weight"]
SHARD_EXPECT = ["ngram_embedding.shard_2.weight", "ngram_embedding.shard_10.weight", "ngram_embedding.shard_11.weight"]
NOT_RUN = {"status": "NOT RUN", "reason": "no 5.26.0.dev0 tree supplied"}


class HeaderArgs(NamedTuple):
    lock_path: str
    other_root: Optional[str] = None
    root: Optional[str] = None
    env: Optional[dict] = None
    installed: Optional[Callable] = None  # pkg -> version or None; default importlib.metadata
    module_version: Optional[Callable] = None  # pkg -> imported __version__ or None
    allow_missing_release_diff: bool = False


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def package_root():
    """The installed transformers package directory, found without importing it."""
    spec = importlib.util.find_spec("transformers")
    if spec is None or spec.origin is None:
        raise SystemExit("qwen4-moe-anchor: transformers is not installed in this interpreter")
    return pathlib.Path(spec.origin).parent


def relative_root(root):
    """`root` relative to the interpreter's prefix, so a vendored header carries no user path."""
    try:
        return root.relative_to(sys.prefix).as_posix()
    except ValueError:
        return f"<outside-prefix>/{root.name}"


def _read(root, rel):
    p = pathlib.Path(root) / rel
    if not p.is_file():
        raise SystemExit(f"qwen4-moe-anchor: required blob missing: {p}")
    return p.read_bytes()


def stamp_blobs(root=None):
    """Ordered name -> sha256 (full hex) of the diffed blobs, then core_model_loading."""
    root = package_root() if root is None else pathlib.Path(root)
    rels = {**DIFFED_BLOBS, LOADING_BLOB[0]: LOADING_BLOB[1]}
    return {name: _sha(_read(root, rel)) for name, rel in rels.items()}


def _parse_lock(lock_path):
    pins = {}
    for line in pathlib.Path(lock_path).read_text().splitlines():
        name, sep, ver = line.strip().partition("==")
        if sep:
            pins[name.lower().replace("-", "_")] = ver.strip()
    return pins


def _dist_version(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _expect_version(pkg, want, have):
    if have != want:
        raise SystemExit(f"qwen4-moe-anchor: version mismatch for {pkg}: lock says {want!r}, running {have!r}")


def _optional_versions(pins, get):
    """Each optional package that is installed, checked against the lock (absent = option A)."""
    found = {pkg: get(pkg) for pkg in OPTIONAL_LOCKED if get(pkg) is not None}
    for pkg, have in found.items():
        _expect_version(pkg, pins.get(pkg), have)
    return found


def locked_versions(lock_path, installed=None):
    """pkg -> version for the required packages, plus each optional one that is installed."""
    pins, get = _parse_lock(lock_path), installed or _dist_version
    missing = [pkg for pkg in LOCKED_PACKAGES if pkg not in pins]
    if missing:
        raise SystemExit(f"qwen4-moe-anchor: {missing} have no pin in lock {lock_path}")
    out = {pkg: get(pkg) for pkg in LOCKED_PACKAGES}
    for pkg, have in out.items():
        _expect_version(pkg, pins[pkg], have)
    return {**out, **_optional_versions(pins, get)}


def check_versions(lock_path, installed=None):
    """Assert the running interpreter's versions equal the lock's; return the lock's sha256."""
    locked_versions(lock_path, installed)
    return _sha(pathlib.Path(lock_path).read_bytes())


def _imported_version(pkg):
    """`__version__` of the module as actually imported (torch included: a header is stamped once)."""
    return getattr(importlib.import_module(pkg), "__version__", None)


def cross_check_modules(installed=None, module_version=None):
    """Each cross-checked package's imported `__version__` must equal its dist-info version."""
    get, mod_ver = installed or _dist_version, module_version or _imported_version
    seen = {}
    for pkg in CROSS_CHECKED:
        imported = mod_ver(pkg)
        if imported is None:
            continue
        dist = get(pkg)
        if imported != dist:
            raise SystemExit(f"qwen4-moe-anchor: stale dist-info for {pkg}: metadata says {dist!r}, module says {imported!r}")
        seen[pkg] = imported
    return seen


def diff_against_release(other_root, root=None):
    """Per diffed blob {equal, sha_a, sha_b} against another unpacked transformers tree.

    `other_root` may be the package directory or a source checkout (`src/transformers` is used when
    present). An absent counterpart is `sha_b: None` and `equal: False` -- reported, never skipped."""
    root = package_root() if root is None else pathlib.Path(root)
    other = pathlib.Path(other_root)
    if (other / "src" / "transformers").is_dir():
        other = other / "src" / "transformers"
    out = {}
    for name, rel in DIFFED_BLOBS.items():
        a, p = _sha(_read(root, rel)), other / rel
        b = _sha(p.read_bytes()) if p.is_file() else None
        out[name] = {"equal": a == b, "sha_a": a, "sha_b": b}
    return out


def extract_natural_key(source):
    """The `dot_natural_key` function of `source`, executed alone, or None if it is not defined.

    Exec of the extracted definition only (the function is pure and imports nothing), from the
    first-party package of the pinned venv, whose bytes this module also hashes."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "dot_natural_key":
            ns = {}
            exec(ast.get_source_segment(source, node), ns)  # noqa: S102
            return ns["dot_natural_key"]
    return None


def source_sorts_shards_numerically(source):
    """True iff `source`'s `dot_natural_key` orders shard_2 < shard_10 < shard_11 AND the source
    passes it as a `key=` somewhere."""
    key = extract_natural_key(source)
    if key is None or not re.search(r"key\s*=[^\n]*dot_natural_key", source):
        return False
    try:
        return sorted(SHARD_PROBE, key=key) == SHARD_EXPECT
    except (TypeError, ValueError):
        return False


def shard_order_is_numeric(root=None):
    """Behavioural check on the installed core_model_loading.py bytes.

    Sufficient for the ORDER the key function produces on the shard names; only indicative that the
    sort which feeds the n-gram Concatenate is the one using it (the regex asserts some `key=` use,
    not which one). The stamped hash of core_model_loading.py and conversion_mapping.py pins the
    rest."""
    root = package_root() if root is None else pathlib.Path(root)
    return source_sorts_shards_numerically(_read(root, LOADING_BLOB[1]).decode("utf-8"))


def preflight(env=None):
    """Environment assertions of Q2. Returns {ok, problems, ...}; never raises on `kernels`, which
    is option A (absent) or B (present, with these assertions). Stable signature: see `require`."""
    env = os.environ if env is None else env
    importlib.invalidate_caches()
    problems = [f"{k} must be {v!r}, is {env.get(k)!r}" for k, v in REQUIRED_ENV.items() if env.get(k) != v]
    problems += [
        f"{p} is importable; it would replace a torch body under the same call"
        for p in FORBIDDEN_PACKAGES
        if importlib.util.find_spec(p) is not None
    ]
    kernels = importlib.util.find_spec("kernels") is not None
    return {
        "ok": not problems,
        "problems": problems,
        "env": {k: env.get(k) for k in REQUIRED_ENV},
        "forbidden_absent": list(FORBIDDEN_PACKAGES),
        "kernels_installed": kernels,
        "kernels_option": "B" if kernels else "A",
    }


def require(env=None):
    """`preflight`, raising with the problems joined when it is not ok; returns the report."""
    report = preflight(env)
    if not report["ok"]:
        raise SystemExit("qwen4-moe-anchor: preflight red: " + "; ".join(report["problems"]))
    return report


def _release_diff(a):
    if a.other_root is not None:
        return diff_against_release(a.other_root, a.root)
    if not a.allow_missing_release_diff:
        raise SystemExit("qwen4-moe-anchor: release diff NOT RUN (no 5.26.0.dev0 tree); pass allow_missing_release_diff to stamp anyway")
    return dict(NOT_RUN)


def header(a):
    """One dict for the golden header, deterministic key order. No absolute paths, no executable."""
    versions = locked_versions(a.lock_path, a.installed)
    return {
        "lock_sha256": check_versions(a.lock_path, a.installed),
        "python": ".".join(str(v) for v in sys.version_info[:3]),
        "versions": versions,
        "module_cross_check": cross_check_modules(a.installed, a.module_version),
        "package_root": relative_root(package_root() if a.root is None else pathlib.Path(a.root)),
        "blobs_sha256": stamp_blobs(a.root),
        "shard_order_numeric": shard_order_is_numeric(a.root),
        "preflight": preflight(a.env),
        "release_diff": _release_diff(a),
        "golden_glob": GOLDEN_GLOB,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True)
    ap.add_argument("--other-root")
    ap.add_argument("--allow-missing-release-diff", action="store_true")
    ns = ap.parse_args()
    print(json.dumps(header(HeaderArgs(ns.lock, ns.other_root, allow_missing_release_diff=ns.allow_missing_release_diff)), indent=2))
