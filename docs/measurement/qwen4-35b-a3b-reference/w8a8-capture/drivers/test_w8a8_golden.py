"""CPU self-check of w8a8_golden's deviceless half: python3 -I -B test_w8a8_golden.py  (stdlib + numpy, no torch).

Held: the container round trip against the repo's independent layout reader (qwen4_moe_anchor_golden_parse.py,
which shares no code with the writer), the out-dir refusals, the inputs pin, and the cast sweep's construction.
Each plant must redden the named check with its fragment; scratch under /var/cache/rivoli/scratch, removed at exit.
"""
import importlib.util, json, os, shutil, struct, subprocess, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import w8a8_draws as D  # noqa: E402
import w8a8_golden as GD  # noqa: E402

GD.np, GD.D = np, D  # what heavy_imports binds on the device, minus torch
REPO = "/home/rhansen/orca/workspaces/rivoli/noddy"
W = "/var/cache/rivoli/scratch/qwen4-35b-w8a8"
KDIR = f"{W}/hub-kernel/3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8"
LIST = f"{W}/hub-kernel/sha256-3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8.txt"
TMP = "/var/cache/rivoli/scratch/qwen4-35b-w8a8/agent-scripts/golden/selftest-tmp"
spec = importlib.util.spec_from_file_location("parse", f"{REPO}/crates/oracles/tests/qwen4_moe_anchor_golden_parse.py")
parse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parse)


def records():
    r = GD.Records()
    r.floats.append(("a.f", [2, 3], np.arange(6, dtype="<f4").tobytes()))
    r.floats.append(("nan.bits", [2], np.array([0x7FC00001, 0x80000000], "<u4").tobytes()))  # payload NaN, -0
    r.ints.append(("c.i", [4], np.array([0, 0x7E, 0x80, 0xFE], "<i8").tobytes()))
    return r


def red(label, fn, fragment):
    try:
        fn()
    except (ValueError, SystemExit, AssertionError) as e:
        text = str(e) if not isinstance(e, SystemExit) else OUT.pop() if OUT else ""
        assert fragment in text, f"{label}: red for another reason: {text!r}"
        print(f"plant {label}: red  [{fragment}]")
        return
    raise AssertionError(f"{label}: stayed green")


OUT = []
GD.refuse = lambda msg, code=2: (OUT.append(msg), sys.exit(code))


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    meta = [("defect", "None"), ("k", "vé")]
    blob = GD.encode(meta, records())
    m, t = GD.read_back(blob)
    g = parse.parse(blob)
    assert m == meta == g.meta and [x.name for x in g.tensors] == ["a.f", "nan.bits", "c.i"], (m, g.meta)
    assert t["nan.bits"][1] == g.tensors[1].raw and struct.unpack("<2I", g.tensors[1].raw) == (0x7FC00001, 0x80000000)
    print("clean: round trip equal under both readers, NaN payload and -0 kept")
    red("trailing byte", lambda: GD.read_back(blob + b"\0"), "trailing")
    red("wrong magic", lambda: GD.read_back(b"RIVQWGLD" + blob[8:]), "magic")
    bad = records()
    bad.ints[0] = ("c.i", [5], bad.ints[0][2])
    red("count/shape mismatch", lambda: GD.encode(meta, bad), "bytes for 5 elements")

    empty = f"{TMP}/empty"
    os.makedirs(empty)
    GD.check_out_dir(empty)  # an empty dir is accepted
    GD.check_out_dir(f"{TMP}/new")  # an absent dir with a parent is accepted
    open(f"{empty}/x", "w").write("x")
    red("out dir not empty", lambda: GD.check_out_dir(empty), "not an empty directory")
    red("out dir parent missing", lambda: GD.check_out_dir(f"{TMP}/no/such"), "does not exist")
    red("out dir in the git tree", lambda: GD.check_out_dir(f"{REPO}/crates/oracles/tests/w8a8-out"), "git work tree")

    assert GD.pinned_inputs()["gauss_table_sha256"] == D.table_sha256()
    tampered = f"{TMP}/inputs.json"
    open(tampered, "wb").write(open(GD.INPUTS_JSON, "rb").read() + b" ")
    real, GD.INPUTS_JSON = GD.INPUTS_JSON, tampered
    red("inputs JSON edited", GD.pinned_inputs, "!= pinned")
    GD.INPUTS_JSON = real
    print("clean: the pinned inputs JSON matches its sha256 and the draw module's Gaussian table")

    a, count = GD.cast_sweep()
    flat = a[:, 1:].reshape(-1)[:count]
    vals = {float(D.UNITS[m]) * 2.0 ** -9 for m in range(127)}
    assert (a[:, 0] == 448).all() and np.abs(a).max() == 448, "every tile's amax must be 448: scale 1"
    assert vals <= set(np.abs(flat).astype(float).tolist()) and count == 2 * (127 + 3 * 126), count
    assert (np.signbit(flat) & (flat == 0)).sum() == 1, "one -0 in the sweep"
    print(f"clean: cast sweep {count} inputs in {a.shape[0]} tiles, every e4m3 value, both signs, one -0")
    # The plant judge: the clean column holds, each wrong column reddens (N2, N6).
    assert GD.judge_plant("eager", {"4", "8"})[0] and GD.judge_plant("eager", {"4", "8", "5r"})[0]
    assert GD.judge_plant("capability", {"2", "9", "5r"})[0]
    for plant, red_set, why in (("eager", {"4"}, "missing ['8']"), ("grouped_mm", {"8"}, "missing ['4']"),
                                ("eager", {"4", "8", "3"}, "unexpected red ['3']"),
                                ("capability", {"2"}, "missing ['9']"),
                                ("capability", {"2", "9", "6r"}, "unexpected red ['6r']")):
        ok, msg = GD.judge_plant(plant, red_set)
        assert not ok and why in msg, (plant, red_set, msg)
        print(f"plant judge {plant} red {sorted(red_set)}: red  [{why}]")
    # Owner item 6: the unpatched arms never assign an attribute of torch; the capability arm patches and restores.
    import types

    class Cuda(types.SimpleNamespace):
        def __setattr__(self, k, v):
            writes.append(k)
            super().__setattr__(k, v)

    writes, seen = [], []
    real = lambda *a, **k: (11, 5)  # noqa: E731
    cuda = Cuda()
    object.__setattr__(cuda, "get_device_capability", real)

    class Quantizer:
        def __init__(self, qc, pre_quantized):
            self.qc = qc

        def validate_environment(self, device_map):
            seen.append(GD.torch.cuda.get_device_capability())

    GD.torch = types.SimpleNamespace(cuda=cuda)
    GD.QZ = types.SimpleNamespace(FineGrainedFP8HfQuantizer=Quantizer)
    qc = types.SimpleNamespace(dequantize=False)
    GD.quantizer_environment(qc)
    assert writes == [] and seen == [(11, 5)], (writes, seen)
    GD.quantizer_environment(qc, (8, 0))
    assert writes == ["get_device_capability"] * 2 and seen[-1] == (8, 0), (writes, seen)
    assert cuda.get_device_capability is real, "capability not restored"
    print("clean: unpatched arms assign nothing on torch; the capability arm patches, then restores")
    census_checks()
    print("ALL PLANTS RED, CLEAN GREEN")


def census_checks():
    """The runtime census over fabricated module tables: Triton's hip_utils admitted only in this arm's own cache
    slot, torch.classes/torch.ops resolved through their owner module, and each wrong row red with its fragment."""
    import types
    from importlib import metadata
    site = os.path.realpath(f"{W}/venv-t38/lib/python3.12/site-packages")
    amd = f"{site}/triton/backends/amd"
    td = types.SimpleNamespace(dirname=amd, include_dirs=[f"{amd}/include"],
                               _get_path_to_hip_runtime_dylib=lambda: f"{site}/torch/lib/libamdhip64.so")
    facts = GD.shim_facts(td, next(metadata.distributions(name="triton-rocm", path=[site])))
    observed = os.listdir(f"{W}/run/w8a8-gold2-B/triton-cache")
    assert facts["driver_c_sha256"] == facts["record_sha256"] and observed == [facts["slot"]], (facts, observed)
    raw = open(f"{amd}/driver.c", "rb").read()
    assert GD.shim_slot(raw + b" ", td._get_path_to_hip_runtime_dylib(), td.include_dirs, facts["platform"]) != \
        facts["slot"], "a one-byte source change must move the slot"
    print(f"clean: driver.c matches the wheel RECORD; the recomputed slot is the one w8a8-gold2-B filled ({observed})")
    run, drv, std = f"{TMP}/run", f"{TMP}/drv", f"{TMP}/stdlib"
    for d in (f"{run}/triton-cache", drv, std):
        os.makedirs(d)
    roots = {"stdlib": [std], "site": [site], "driver": drv, "kernel": KDIR, "cache": f"{run}/triton-cache",
             "run": run}
    slot = f"{roots['cache']}/{facts['slot']}/{facts['file']}"

    def mod(name, file):
        m = types.ModuleType(name)
        m.__file__ = file
        return m

    def handle(owner, file):  # what torch.classes is: an instance whose type lives in `owner`
        return type("Handle", (), {"__module__": owner, "__file__": file})()

    base = {"os": mod("os", f"{std}/os.py"), "torch": mod("torch", f"{site}/torch/__init__.py"),
            "kb": mod("kb", f"{KDIR}/build/torch-rocm/batched.py"), "ku": mod("ku", f"{KDIR}/build/torch-rocm/utils.py"),
            "torch._classes": mod("torch._classes", f"{site}/torch/_classes.py"),
            "torch._ops": mod("torch._ops", f"{site}/torch/_ops.py"),
            "torch.classes": handle("torch._classes", "_classes.py"), "torch.ops": handle("torch._ops", "_ops.py"),
            GD.SHIM: mod(GD.SHIM, slot)}
    pins = GD.P.read_list(LIST)
    fails, files = GD.census(base, roots, pins, facts)
    assert fails == [] and GD.SHIM not in files and files["torch.classes"] == f"{site}/torch/_classes.py", fails
    print("clean: hip_utils admitted in its slot; torch.classes and torch.ops resolved to torch/_classes.py, _ops.py")

    def census_red(label, frag, table=None, r=None, f=None):
        got = GD.census(dict(base, **(table or {})), dict(roots, **(r or {})), pins, dict(facts, **(f or {})))[0]
        assert any(frag in x for x in got), (label, got)
        print(f"plant census {label}: red  [{frag}]")

    census_red("hip_utils outside the arm's cache", "outside this arm's Triton cache",
               {GD.SHIM: mod(GD.SHIM, f"{run}/elsewhere/{facts['slot']}/{facts['file']}")})
    census_red("hip_utils in another slot", "is not Triton's slot",
               {GD.SHIM: mod(GD.SHIM, f"{roots['cache']}/{'A' * 52}/{facts['file']}")})
    census_red("driver.c not the RECORD's bytes", "!= wheel RECORD", f={"record_sha256": "0" * 64})
    census_red("driver.c not the pinned bytes (RECORD agrees)", "!= pinned DRIVER_C_SHA256",
               f={"driver_c_sha256": "1" * 64, "record_sha256": "1" * 64})
    census_red("driver.c not the RECORD's file", "is not the RECORD's file", f={"record_path": f"{TMP}/driver.c"})
    census_red("libhip outside site-packages", "outside site", f={"libhip": "/opt/rocm/lib/libamdhip64.so"})
    census_red("Triton cache outside the run dir", "outside the run dir", r={"cache": f"{TMP}/other-cache"})
    census_red("another module in the cache slot", "evil loaded from outside the pinned roots",
               {"evil": mod("evil", slot)})
    census_red("relative file, owner not loaded", "relative file", {"torch.classes": handle("nowhere", "_classes.py")})
    census_red("relative file, owner basename differs", "relative file",
               {"torch.classes": handle("torch._ops", "_classes.py")})
    census_red("relative file, owner file missing", "relative file",
               {"torch._classes": mod("torch._classes", f"{site}/torch/_no_such.py"),
                "torch.classes": handle("torch._classes", "_no_such.py")})
    red = GD.census(base, roots, pins, None)[0]
    assert any("triton.backends.amd.driver is not loaded" in x for x in red), red
    print("plant census hip_utils without Triton's driver module: red  [not loaded]")


try:
    main()
finally:
    shutil.rmtree(TMP, ignore_errors=True)
