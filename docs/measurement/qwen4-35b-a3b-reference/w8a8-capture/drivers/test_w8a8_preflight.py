"""Self-check: python3 -I test_w8a8_preflight.py  (stdlib, CPU only). Plants live under plant-tmp/, removed at exit."""
import contextlib, io, json, os, shutil, subprocess, sys
sys.dont_write_bytecode = True  # no __pycache__ in drivers/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script dir from sys.path
import w8a8_preflight as P

W = "/var/cache/rivoli/scratch/qwen4-35b-w8a8"
SHA = "3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8"
ORIG = f"{W}/hub-kernel/{SHA}"
LIST = f"{W}/hub-kernel/sha256-{SHA}.txt"
TMP = f"{HERE}/plant-tmp"
RUN = f"{TMP}/run"
PREFLIGHT = f"{HERE}/w8a8_preflight.py"
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP)
copy = f"{TMP}/tree"
shutil.copytree(ORIG, copy)
BATCHED = "build/torch-rocm/batched.py"


def clean_env(kdir):
    e = {k: v for k, v in P.REQUIRED.items()}
    e["LOCAL_KERNELS"] = f"{P.KERNEL_REPO}={kdir}"
    e.update(P.ALLOWED)  # what sbx.sh adds beyond the tables
    for k in P.UNDER_RUN_DIR:
        e[k] = f"{RUN}/{k}"
        os.makedirs(e[k], exist_ok=True)
    return e


def run(kdir=None, env=None, extra=()):
    kdir = kdir or copy
    r = subprocess.run([sys.executable, "-I", PREFLIGHT, "--kernel-dir", kdir, "--list", LIST, "--run-dir", RUN, *extra],
                       env=env if env is not None else clean_env(kdir), capture_output=True, text=True)
    return r.returncode, r.stdout


def red(label, rc_out, fragment):
    rc, out = rc_out
    assert rc == 2 and "FAIL" in out and fragment in out, f"{label}: rc={rc}\n{out}"
    print(f"plant {label}: FAIL observed, exit {rc}  [{fragment}]")


try:
    rc, out = run()
    assert rc == 0 and out.count("PASS") == 3 and "FAIL" not in out and "examined 38 listed" in out, (rc, out)
    print("clean tree: exit 0\n" + out, end="")
    assert run(ORIG, clean_env(ORIG))[0] == 0  # the original itself is clean too (read-only use)

    # check 1
    p = f"{copy}/{BATCHED}"
    b = bytearray(open(p, "rb").read()); b[100] ^= 1; open(p, "wb").write(b)
    red("flip one byte of batched.py", run(), "SHA256 " + BATCHED)
    shutil.copy(f"{ORIG}/{BATCHED}", p)
    open(f"{copy}/extra.py", "w").write("x")
    red("extra file", run(), "EXTRA extra.py")
    os.remove(f"{copy}/extra.py")
    os.remove(p)
    red("listed file missing", run(), "MISSING " + BATCHED)
    shutil.copy(f"{ORIG}/{BATCHED}", p)
    short = f"{TMP}/short.txt"
    open(short, "w").writelines(open(LIST).readlines()[:-1])
    rc, out = subprocess.run([sys.executable, "-I", PREFLIGHT, "--kernel-dir", copy, "--list", short, "--run-dir", RUN],
                             env=clean_env(copy), capture_output=True, text=True).returncode, ""
    assert rc == 2, rc
    print("plant list line deleted: exit 2")
    assert run()[0] == 0  # restored copy is clean again

    # H1: tampered file + list edited to match -> the embedded pin of the list itself reddens (no flag to skip it)
    assert P.sha256_file(LIST) == P.LIST_SHA256
    open(p, "ab").write(b"#")
    edited = f"{TMP}/edited.txt"
    open(edited, "w").writelines(
        f"{P.sha256_file(p)}  {os.path.getsize(p)}  {BATCHED}\n" if l.endswith(f"  {BATCHED}\n") else l for l in open(LIST))
    rc, out = subprocess.run([sys.executable, "-I", PREFLIGHT, "--kernel-dir", copy, "--list", edited, "--run-dir", RUN],
                             env=clean_env(copy), capture_output=True, text=True).returncode, ""
    assert rc == 2, rc
    out = subprocess.run([sys.executable, "-I", PREFLIGHT, "--kernel-dir", copy, "--list", edited, "--run-dir", RUN],
                         env=clean_env(copy), capture_output=True, text=True).stdout
    assert "list sha256" in out and "SHA256 " not in out, out  # only the list pin catches it
    buf = io.StringIO()  # the in-process override is loud and is the only way past the pin
    with contextlib.redirect_stdout(buf):
        rc = P.main(["--kernel-dir", copy, "--list", edited, "--run-dir", RUN], clean_env(copy), list_pin=P.sha256_file(edited))
    assert rc == 0 and "OVERRIDE" in buf.getvalue(), buf.getvalue()
    print("plant H1 edited list + tampered file: FAIL via embedded pin, exit 2; override prints OVERRIDE")
    shutil.copy(f"{ORIG}/{BATCHED}", p)

    # L1 / L4: list problems exit 2 with FAIL, no traceback
    for label, line in [("L1 duplicate path", open(LIST).readlines()[0]), ("L4 malformed line", "garbage\n"),
                        ("L4 non-integer size", "ab  xx  f\n")]:
        bad_list = f"{TMP}/bad.txt"
        open(bad_list, "w").writelines(open(LIST).readlines() + [line])
        r = subprocess.run([sys.executable, "-I", PREFLIGHT, "--kernel-dir", copy, "--list", bad_list, "--run-dir", RUN],
                           env=clean_env(copy), capture_output=True, text=True)
        assert r.returncode == 2 and "FAIL list" in r.stdout and "Traceback" not in r.stderr, (label, r)
        print(f"plant {label}: exit 2  [{r.stdout.strip()[:60]}]")

    # L2: special file in the tree
    os.mkfifo(f"{copy}/fifo")
    red("L2 fifo in tree", run(), "EXTRA (special file) fifo")
    os.remove(f"{copy}/fifo")

    # L3: kernel dir a symlink, or relative
    os.symlink(copy, f"{TMP}/link")
    red("L3 symlinked kernel dir", run(f"{TMP}/link"), "not canonical")
    red("L3 relative kernel dir", run("plant-tmp/tree"), "not a non-empty absolute")
    assert run()[0] == 0

    # check 2
    for k, v, frag in [("USE_HUB_KERNELS", "0", "USE_HUB_KERNELS must be unset"),
                       ("TRITON_DEFAULT_FP_FUSION", "0", "TRITON_DEFAULT_FP_FUSION must be unset"),
                       ("LOCAL_KERNELS", f"{P.KERNEL_REPO}={TMP}", "LOCAL_KERNELS="),
                       ("LD_LIBRARY_PATH", "/usr/lib/rocm", "LD_LIBRARY_PATH must be unset"),
                       ("TRITON_HIP_FOO", "1", "TRITON_HIP_FOO must be unset"),
                       ("HF_HUB_OFFLINE", "0", "HF_HUB_OFFLINE='0'")]:
        e = clean_env(copy); e[k] = v
        red(f"env {k}={v}", run(env=e), frag)
    e = clean_env(copy); e["HF_TOKEN"] = "x"  # M2: not in the closed set
    red("env HF_TOKEN (closed set)", run(env=e), "HF_TOKEN is not in the closed environment set")
    e = clean_env(copy); e["LANG"] = "de_DE"
    red("env LANG other value", run(env=e), "LANG='de_DE'")
    e = clean_env(copy); del e["HF_HOME"]
    red("HF_HOME unset", run(env=e), "HF_HOME=None")
    red("empty environment", run(env={}), "examined 0 cache dirs")

    # check 3
    e = clean_env(copy)
    open(f"{e['HF_HOME']}/junk", "w").write("x")
    red("file in HF_HOME", run(env=e), "HF_HOME not empty")
    os.remove(f"{e['HF_HOME']}/junk")
    open(f"{e['TRITON_CACHE_DIR']}/hip_utils.so", "w").write("x")
    red("file in TRITON_CACHE_DIR (pre-filled shim slot)", run(env=e), "TRITON_CACHE_DIR not empty")
    os.remove(f"{e['TRITON_CACHE_DIR']}/hip_utils.so")
    open(f"{e['KERNELS_CACHE']}/.hidden", "w").write("x")
    red("hidden file in KERNELS_CACHE", run(env=e), "KERNELS_CACHE not empty")
    os.remove(f"{e['KERNELS_CACHE']}/.hidden")

    # check 4 (function, and through --census-json for the exit code)
    pins = P.read_list(LIST)
    stdlib, site, drv = f"{TMP}/stdlib", f"{TMP}/site", f"{TMP}/drv"
    outside = f"{TMP}/fifth"
    for d in (stdlib, site, drv, outside):
        os.makedirs(d)
    mods = {"os": f"{stdlib}/os.py", "torch": f"{site}/torch/__init__.py", "drv": f"{drv}/d.py", "builtin": None,
            "kb": f"{copy}/{BATCHED}", "ku": f"{copy}/build/torch-rocm/utils.py"}
    args = (mods, [stdlib], [site], drv, copy, pins)
    assert P.check_census(*args) == [], P.check_census(*args)
    print("census clean mapping: pass")

    def census_red(label, m, frag):
        fails = P.check_census(m, [stdlib], [site], drv, copy, pins)
        assert any(frag in f for f in fails), (label, fails)
        jf = f"{TMP}/census.json"
        json.dump(m, open(jf, "w"))
        rc, out = run(extra=["--census-json", jf, "--stdlib", stdlib, "--site", site, "--driver-dir", drv])
        red("census: " + label, (rc, out), frag)

    census_red("module from a fifth root", dict(mods, evil=f"{outside}/evil.py"), "outside the pinned roots")
    census_red("zero kernel modules (VACUOUS)", {k: v for k, v in mods.items() if k not in ("kb", "ku")}, "VACUOUS")
    census_red("utils.py not loaded", {k: v for k, v in mods.items() if k != "ku"}, "utils.py not loaded")
    census_red("batched.py not loaded", {k: v for k, v in mods.items() if k != "kb"}, "batched.py not loaded")
    census_red("M1 torch-cuda utils.py instead of torch-rocm", dict(mods, ku=f"{copy}/build/torch-cuda/utils.py"),
               "forbidden build variant")
    census_red("empty mapping", {}, "examined 0 modules")
    for label, kw in [("H2 empty driver dir", dict(drv="")), ("H2 relative site root", dict(site="plant-tmp/site")),
                      ("H2 empty stdlib list", dict(stdlib=None))]:
        r = dict(stdlib=stdlib, site=site, drv=drv)
        r.update(kw)
        argv = ["--census-json", f"{TMP}/census.json", "--site", r["site"], "--driver-dir", r["drv"]]
        argv += ["--stdlib", r["stdlib"]] if r["stdlib"] is not None else []
        json.dump(mods, open(f"{TMP}/census.json", "w"))
        red(label, run(extra=argv), "non-empty absolute existing directory" if label != "H2 empty stdlib list" else "at least one --stdlib")
    census_red("kernel-tree file not in list", dict(mods, kx=f"{copy}/build/not-listed.py"), "not in the pinned list")
    b = bytearray(open(p, "rb").read()); b[7] ^= 1; open(p, "wb").write(b)
    census_red("kernel module re-hash mismatch", mods, "SHA256 " + BATCHED)
    print("ALL PLANTS RED, CLEAN GREEN")
finally:
    shutil.rmtree(TMP, ignore_errors=True)
    assert not os.path.exists(TMP)
