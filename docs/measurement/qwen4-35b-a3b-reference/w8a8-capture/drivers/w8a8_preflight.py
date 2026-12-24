"""Consent preflight of the W8A8 oracle route (plan docs/investigations/qwen4-35b-a3b-port.md, section 14 O1).

Stdlib only, no network, no imports of anything heavy. Each check returns a list of failure strings
(empty = pass). Paths come from arguments. main() exits 0 when every check passes, 2 on any failure.
Usage: w8a8_preflight.py --kernel-dir D --list L --run-dir R [--census-json F]
  environment is read from os.environ; HF_HOME / KERNELS_CACHE must be empty dirs (run before AND after the arm).
The runtime census (check 4) is a function the driver calls after its imports; --census-json lets the
CLI score a {module: file} mapping too.
"""
import hashlib, json, os, sys

PINNED_ENTRIES = 38  # plan O1: "the pinned 38-entry list"
KERNEL_REPO = "kernels-community/finegrained-fp8"
# plan O1 "Run environment" table: variables with a literal required value
REQUIRED = {
    "HIP_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "DISABLE_KERNEL_MAPPING": "1", "TRITON_KERNEL_DUMP": "1", "TRITON_PRINT_AUTOTUNING": "1",
    "TRITON_CACHE_AUTOTUNING": "1", "CC": "/usr/bin/gcc", "PATH": "/usr/bin:/bin",
}  # plus LOCAL_KERNELS = "<repo>=<kernel_dir>", computed from the argument
UNDER_RUN_DIR = ("HF_HOME", "KERNELS_CACHE", "TRITON_HOME", "TRITON_CACHE_DIR", "TRITON_DUMP_DIR",
                 "TMPDIR", "HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME")
MUST_BE_UNSET = ("USE_HUB_KERNELS", "UNSTABLE_KERNELS_ALL_LATEST", "TRITON_DEFAULT_FP_FUSION", "TRITON_LIBHIP_PATH",
                 "TRITON_OVERRIDE_ARCH", "TRITON_INTERPRET", "TRITON_KERNEL_OVERRIDE", "TRITON_ALWAYS_COMPILE",
                 "ROCM_PATH", "HIP_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "HSA_OVERRIDE_GFX_VERSION",
                 "ROCR_VISIBLE_DEVICES", "PYTHONPATH")
UNSET_PREFIXES = ("TRITON_HIP_",)  # "every TRITON_HIP_*"
# Before the arm all three are empty. TRITON_CACHE_DIR included because the driver's census admits Triton's hip_utils
# by its slot path alone: a pre-filled cache holding a file at that path would be admitted whatever its bytes.
CACHE_VARS = ("HF_HOME", "KERNELS_CACHE", "TRITON_CACHE_DIR")
HUB_CACHE_VARS = ("HF_HOME", "KERNELS_CACHE")  # after the arm: the Triton cache holds this arm's compiles by design
# Exact tree-relative paths; the tree also carries torch-cuda/ and torch-xpu/ copies that must never load.
CENSUS_NEEDS = ("build/torch-rocm/batched.py", "build/torch-rocm/utils.py")
CENSUS_FORBIDDEN = ("build/torch-cuda/", "build/torch-xpu/")
# sha256 of the pinned list sha256-3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8.txt (kernels-community/finegrained-fp8
# commit 3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8), from `sha256sum`. Always checked. There is NO command-line
# override: the only way to pin another list is main(..., list_pin=...) from Python, which the real run
# (`python w8a8_preflight.py ...` -> main() with defaults) cannot reach; main() prints OVERRIDE when it is used.
LIST_SHA256 = "912ea8e2e89b31fae23544336724ccb8ea2675042eb3bf4eff32f7936f46f529"
# Closed environment: anything not in REQUIRED, LOCAL_KERNELS, UNDER_RUN_DIR or here is a failure. The real arm is
# probes/sbx.sh (bwrap --clearenv), which sets only the names above plus LANG, so each candidate is argued:
#   LANG=C.UTF-8  kept, value pinned: sbx.sh sets it itself; it picks a locale, no path or behaviour switch.
#   LC_ALL, TERM  dropped: sbx.sh never sets them (LC_ALL would override LANG; TERM is a login-shell leak).
#   PWD, SHLVL, _, OLDPWD, HOSTNAME  dropped: shell-created; --clearenv removes them and python -I adds none.
ALLOWED = {"LANG": "C.UTF-8"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_list(list_path):
    """Pinned list: '<sha256>  <bytes>  <path>' per line -> {path: (sha, size)}; raises on a malformed line."""
    pins = {}
    with open(list_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                h, size, path = ln.rstrip("\n").split(None, 2)
                if path in pins:
                    raise ValueError(f"duplicate path in list: {path}")
                pins[path] = (h, int(size))
    return pins


def check_dirs(named, canonical=()):
    """named: {label: path}; each must be non-empty, absolute, an existing directory (canonical: also realpath == path)."""
    fails = []
    for label, d in named.items():
        if not d or not os.path.isabs(d) or not os.path.isdir(d):
            fails.append(f"{label}={d!r} is not a non-empty absolute existing directory")
        elif label in canonical and os.path.realpath(d) != d:
            fails.append(f"{label}={d!r} is not canonical (symlink or non-normal path; realpath {os.path.realpath(d)!r})")
    return fails


def _under(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def check_list_pin(list_path, want_sha):
    """The list's own sha256 (the Rust gate pins it; here an optional cross-check)."""
    got = sha256_file(list_path)
    return [] if got == want_sha else [f"list sha256 {got} != pinned {want_sha}"]


def _score_file(root, rel, pins, fails):
    p = os.path.join(root, rel)
    want_h, want_n = pins[rel]
    if not os.path.isfile(p) or os.path.islink(p):
        fails.append(f"MISSING {rel}")
    elif os.path.getsize(p) != want_n:
        fails.append(f"SIZE {rel}")
    elif sha256_file(p) != want_h:
        fails.append(f"SHA256 {rel}")


def check_kernel_hash(kernel_dir, pins, expect_entries=PINNED_ENTRIES):
    """Every listed file present with pinned size+sha256; file set equal at both ends (no extra file, link or empty dir)."""
    fails = check_dirs({"kernel-dir": kernel_dir}, canonical=("kernel-dir",))
    if fails:
        return fails
    if len(pins) != expect_entries:
        fails.append(f"list has {len(pins)} entries, pinned {expect_entries}")
    have = set()
    for d, dirs, files in os.walk(kernel_dir):
        for n in dirs + files:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, kernel_dir)
            if os.path.islink(p):
                fails.append(f"EXTRA (symlink) {rel}")
            elif os.path.isfile(p):
                have.add(rel)
            elif not os.path.isdir(p):
                fails.append(f"EXTRA (special file) {rel}")
        for n in dirs:
            p = os.path.join(d, n)
            if not os.path.islink(p) and not os.listdir(p):
                fails.append(f"EXTRA (empty dir) {os.path.relpath(p, kernel_dir)}")
    fails += [f"EXTRA {r}" for r in sorted(have - set(pins))]
    for rel in sorted(pins):
        _score_file(kernel_dir, rel, pins, fails)
    if not pins or not have:
        fails.append(f"examined 0 files (list {len(pins)}, directory {len(have)})")
    return fails


def check_environment(env, kernel_dir, run_dir):
    fails = []
    want = dict(REQUIRED, LOCAL_KERNELS=f"{KERNEL_REPO}={kernel_dir}")
    for k, v in want.items():
        if env.get(k) != v:
            fails.append(f"{k}={env.get(k)!r}, required {v!r}")
    for k in UNDER_RUN_DIR:
        v = env.get(k)
        if not v or not _under(v, run_dir):
            fails.append(f"{k}={v!r} not under {run_dir}")
    for k in sorted(env):
        if k in MUST_BE_UNSET or k.startswith(UNSET_PREFIXES):
            fails.append(f"{k} must be unset (is {env[k]!r})")
        elif k in ALLOWED:
            if env[k] != ALLOWED[k]:
                fails.append(f"{k}={env[k]!r}, allowed only {ALLOWED[k]!r}")
        elif k not in want and k not in UNDER_RUN_DIR:
            fails.append(f"{k} is not in the closed environment set (is {env[k]!r})")
    return fails


def check_empty_cache(env, cache_vars=CACHE_VARS):
    fails, examined = [], 0
    for k in cache_vars:
        v = env.get(k)
        if not v or not os.path.isdir(v):
            fails.append(f"{k}={v!r} is not a directory")
            continue
        examined += 1
        left = sorted(os.listdir(v))
        if left:
            fails.append(f"{k} not empty: {left[:5]}")
    if examined == 0:
        fails.append("examined 0 cache dirs")
    return fails


def check_census(modules, stdlib_roots, site_roots, driver_dir, kernel_dir, pins):
    """modules: {name: file path or None}. Every module with a file lies under stdlib, site-packages, the driver dir
    or the pinned kernel tree; kernel-tree modules re-hash to the list; >0 kernel modules incl. batched.py, utils.py."""
    fails = check_dirs({f"stdlib[{i}]": d for i, d in enumerate(stdlib_roots)})
    fails += check_dirs({f"site[{i}]": d for i, d in enumerate(site_roots)})
    fails += check_dirs({"driver-dir": driver_dir, "kernel-dir": kernel_dir}, canonical=("kernel-dir",))
    if not stdlib_roots or not site_roots:
        fails.append("census needs at least one --stdlib and one --site root")
    if fails:
        return fails
    kmods, examined = {}, 0
    roots = list(stdlib_roots) + list(site_roots) + [driver_dir]
    for name, path in sorted(modules.items()):
        if not path:
            continue
        examined += 1
        if _under(path, kernel_dir):
            kmods[name] = os.path.relpath(os.path.realpath(path), os.path.realpath(kernel_dir))
        elif not any(_under(path, r) for r in roots):
            fails.append(f"module {name} loaded from outside the pinned roots: {path}")
    for name, rel in kmods.items():
        if rel not in pins:
            fails.append(f"kernel module {name}: {rel} not in the pinned list")
        else:
            _score_file(kernel_dir, rel, pins, fails)
    if examined == 0:
        fails.append("examined 0 modules")
    if not kmods:
        fails.append("VACUOUS: zero kernel-tree modules loaded")
    fails += [f"kernel module {n}: {r} is a forbidden build variant" for n, r in kmods.items()
              if r.startswith(CENSUS_FORBIDDEN)]
    for need in CENSUS_NEEDS:
        if kmods and need not in kmods.values():
            fails.append(f"kernel module {need} not loaded")
    return fails


def _report(name, fails, detail):
    print(("FAIL " if fails else "PASS ") + f"{name}: " + ("; ".join(fails) if fails else detail))
    return bool(fails)


def main(argv=None, env=None, list_pin=LIST_SHA256):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-dir", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--census-json", help="JSON {module: file}; roots via --stdlib/--site/--driver-dir")
    ap.add_argument("--stdlib", action="append", default=[])
    ap.add_argument("--site", action="append", default=[])
    ap.add_argument("--driver-dir")
    a = ap.parse_args(argv)
    env = os.environ if env is None else env
    if list_pin != LIST_SHA256:
        print(f"OVERRIDE list sha256 pin {list_pin} replaces the embedded {LIST_SHA256}: self-check use only")
    try:
        pins = read_list(a.list)
    except (ValueError, OSError) as e:
        print(f"FAIL list: {type(e).__name__}: {e}")
        return 2
    bad = _report("kernel-hash", check_list_pin(a.list, list_pin) + check_kernel_hash(a.kernel_dir, pins),
                  f"examined {len(pins)} listed files")
    bad |= _report("environment", check_dirs({"run-dir": a.run_dir}) + check_environment(env, a.kernel_dir, a.run_dir),
                   f"examined {len(REQUIRED) + 1 + len(UNDER_RUN_DIR)} required, {len(MUST_BE_UNSET)}+TRITON_HIP_* unset")
    bad |= _report("empty-cache", check_empty_cache(env), f"examined {len(CACHE_VARS)} dirs, all empty")
    if a.census_json:
        with open(a.census_json) as f:
            mods = json.load(f)
        bad |= _report("census", check_census(mods, a.stdlib, a.site, a.driver_dir, a.kernel_dir, pins),
                       f"examined {len(mods)} modules")
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
