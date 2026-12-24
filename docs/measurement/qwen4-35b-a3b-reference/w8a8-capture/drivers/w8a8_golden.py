"""W8A8 operator goldens through the pinned Hub kernel (port doc section 14: O3 operator mode, O4(a), X1 arms 2-3).

GOLDEN-PRODUCING PATH NEEDS NEITHER OWNER-ITEM-6 DEVICE. No counting pass-through is installed on transformers'
`_FINEGRAINED_FP8` handle and no torch function is patched. Instead the path is proven from inside the run by:
  6r  identity: the handle transformers' own loader returns (FG:141-143, read, never replaced) holds entries whose
      code objects live in the pinned tree (build/torch-rocm/batched.py and utils.py, each re-hashed to the list),
      and FP8Experts' `batched_mm` interface resolves to `fp8_batched_mm_experts_forward` (FG:538);
  5r  recomposition: every module return `out` is reproduced BYTE FOR BYTE by composing kernel-entry calls of that
      batched entry with the module's own `_apply_gate`, bf16 weighting and slot sum (FG:557-614). A dequantised,
      eager (matmul_2d) or CPU path does not produce those bytes; the grouped kernel may (P2: 0 differing outputs
      in 8/8 cells), so it is carried by checks 4 (experts_implementation) and 8 (the fresh Triton cache holds the
      batched kernel and nothing outside {batched, _fp8_act_quant_kernel});
  and checks 1, 2, 3, 4, 8, 9 of w8a8_pathgate (reviewed, sha256 db3338f4...cb5f) in operator mode (7, 10 NOT
  APPLICABLE). Checks 2 and 9 are exercised for real: inside the dequantise capture, the quantizer's own
  `FineGrainedFP8HfQuantizer(qc, pre_quantized=True).validate_environment(device_map={"": 0})` (QZ:31-62) runs
  UNPATCHED on the operator's config object, so a device it judges unfit flips `qc.dequantize` (check 2) and emits
  the warning (check 9). Check 4 reads the `_experts_implementation` build_module wrote, so it cannot tell dispatch
  apart; dispatch is proven by 5r, 6r and check 8. Any red check, a recomposition mismatch, or zero examined
  recompositions refuses: no file is written.
The plant arms (`--plant grouped_mm|eager`) never write a golden; they are red proofs of check 8 (check 4 reddens
by construction and is not evidence). `--plant capability` patches torch.cuda.get_device_capability for the
quantizer's environment check only: OWNER ITEM 6, its own arm, withheld unless the coordinator lists it.
Exit codes: 0 done (or a plant judged as declared), 1 a plant judged wrong, 2 a refusal, 5 an uncaught exception.
Exit 1 is not unique to a plant verdict: a failure before the try in `__main__` (an import of this module's own
dependencies) or in the launcher's bwrap setup also exits 1. `<run-dir>/plant-verdict.json` is written only by a
judged plant, so it is what tells them apart.

Record classes (the Rust gate crates/oracles/tests/w8a8_anchor.rs scores each; O5):
  bitwise  up.codes up.scale qdq.up down.codes down.scale qdq.down adv.*.codes adv.*.scale adv.*.qdq cast.codes
           act_fn: one correctly rounded fp32 op or a cast, plus the one-hot probe, which is exact by construction
           (weight code 1.0 on the diagonal, weight scale 1.0, fp32 output: every output is fl(q*a_s) + exact zeros);
  bound    up.acc down.acc (T1), up.out down.out adv.*.out cancel.*.out (T2): the dot is the device's;
  exact-under-measured-rule  h (T3, under the act_fn table and the product check), weighted (T4), out (T5, under
           the slot-sum host model the slot table selects), prod.out, slot.out (the tables themselves).
Every float record is stored as fp32 bit patterns (bf16 widened by a 16-bit shift), codes and indices as int64.

  run through crates/oracles/tests/w8a8-anchor.sh (bwrap, preflight, run_arm); by hand:
  python -I -B w8a8_golden.py --kernel-dir D --list L --run-dir R --lock F --out O
  (--plant P instead of --out for a plant arm; --preflight-only for the launcher's deviceless sandbox check)
The runtime census admits one module outside the pinned roots, Triton's hip_utils, and only in this arm's own
Triton cache, in the slot recomputed from the wheel-RECORD-pinned driver.c (admit_shim); torch.classes and
torch.ops resolve through their owner modules (module_file). Nothing else is exempt. The admission does NOT prove
the .so is the compile of driver.c: the slot key does not cover the compiler, its flags, the Python include dir or
the build knobs. Census scope: modules with no __file__ are skipped, and only modules in sys.modules are seen
(Triton's _load_module_from_path does not register what it loads).
"""
import argparse, base64, csv, hashlib, json, os, struct, sys, sysconfig, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script dir
import w8a8_preflight as P  # noqa: E402  stdlib only: runs before torch is imported

MAGIC = b"RIVQ4GLD"  # the member's container magic (crates/oracles/src/golden.rs MAGIC_QWEN4_MOE)
HUB_COMMIT = "3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8"
INPUTS_JSON = os.path.join(HERE, "w8a8_golden_inputs.json")
INPUTS_SHA256 = "df4c8cabd0a06b0490aee2ca51a1f92fb22cb4f764aedf0fb742ae4cdbeb272f"
SIBLINGS = ("w8a8_preflight.py", "w8a8_draws.py", "w8a8_pathgate.py")
# The batched kernel's autotune key is ["N", "K", "S"]. Padding the DRIVER'S OWN kernel-entry calls to S = 40 rows
# gives them one key per (N, K); the module's own forward calls key on their own S (tokens x top_k routed rows).
S_FIX = 40
BLOCK = [128, 128]
TABLE_N = {"prod": 1 << 18, "slot_tokens": 32}
# Per plant: (the checks whose red is the proof, the checks that redden by construction). The plant passes when
# every proof check and every by-construction check is red and nothing else is, 5r aside (recorded, see doc).
PLANTS = {"grouped_mm": ({8}, {4}), "eager": ({8}, {4}), "capability": ({2, 9}, set())}
EXIT_UNCAUGHT = 5
SHIM = "hip_utils"  # Triton's AMD driver shim: the backend's only in-process C build (backends/amd/driver.py:179)
SHIM_SRC = "triton/backends/amd/driver.c"  # its source, as the triton-rocm wheel's RECORD names it
# sha256 of that driver.c in triton-rocm 3.8.0, pinned here so the check is not only against the RECORD beside it:
# the wheel RECORD's entry (sha256=khrILwFwtUBcExOVspAMb9q4RITalsmM8daIYQAH_Hw) decoded, equal to `sha256sum` of
# venv-t38's file, both read 2026-12-16.
DRIVER_C_SHA256 = "921ac82f0170b5405c131395b2900c6fdab84484da96c98cf1d688610007fc7c"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def refuse(msg, code=2):
    print(f"REFUSED: {msg}", flush=True)
    sys.exit(code)


def in_git_tree(path):
    p = os.path.realpath(path)
    while True:
        if os.path.exists(os.path.join(p, ".git")):
            return p
        if os.path.dirname(p) == p:
            return None
        p = os.path.dirname(p)


def check_out_dir(out):
    parent = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(parent):
        refuse(f"--out parent {parent} does not exist (not created)")
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        refuse(f"--out {out} exists and is not an empty directory")
    if in_git_tree(parent):
        refuse(f"--out {out} lies inside the git work tree {in_git_tree(parent)}")


def static_preflight(a):
    """O1 checks 1-3 in the process that runs the arm (the authoritative environment)."""
    pins = P.read_list(a.list)
    fails = {"kernel-hash": P.check_list_pin(a.list, P.LIST_SHA256) + P.check_kernel_hash(a.kernel_dir, pins),
             "environment": P.check_dirs({"run-dir": a.run_dir}) + P.check_environment(os.environ, a.kernel_dir,
                                                                                         a.run_dir),
             "empty-cache": P.check_empty_cache(os.environ)}
    for k, v in fails.items():
        print(("FAIL " if v else "PASS ") + f"preflight {k}: " + ("; ".join(v) if v else "ok"), flush=True)
    if any(fails.values()):
        refuse("consent preflight")
    return pins


def pinned_inputs():
    raw = open(INPUTS_JSON, "rb").read()
    if sha256_bytes(raw) != INPUTS_SHA256:
        refuse(f"{INPUTS_JSON} sha256 {sha256_bytes(raw)} != pinned {INPUTS_SHA256}")
    return json.loads(raw)


# ---------------------------------------------------------------- after the preflight: the heavy imports


def heavy_imports():
    global np, torch, FG, G, D, QZ
    import numpy as np
    import torch
    from transformers.integrations import finegrained_fp8 as FG
    from transformers.quantizers import quantizer_finegrained_fp8 as QZ
    import w8a8_draws as D
    import w8a8_pathgate as G


def module_file(m, modules):
    """A module's file. torch.classes and torch.ops are instances (_Classes, _Ops) whose __file__ is a bare basename,
    '_classes.py' and '_ops.py' (reproduced on CPU in venv-t38 2026-12-16; the only two after `import torch`): they
    resolve through the module that defines their type, and only when that module's file is absolute, carries the
    same basename and exists. Anything else comes back unchanged, and census() refuses a relative file."""
    f = getattr(m, "__file__", None)
    if not f or os.path.isabs(f):
        return f
    owner = getattr(modules.get(type(m).__module__), "__file__", None)
    ok = owner and os.path.isabs(owner) and os.path.basename(owner) == f and os.path.isfile(owner)
    return owner if ok else f


def shim_slot(driver_c, libhip, include_dirs, platform_key):
    """hip_utils' Triton cache slot, recomputed here rather than asked of Triton (triton-rocm 3.8.0): HIPUtils puts
    the libhip path into driver.c once (backends/amd/driver.py:178); runtime/build.py _compile_so keys the cache on
    sha256(src + platform_key + each non-None config entry as name, then value + ':'), and cache.py names the
    directory the digest's base32. The digest covers the exact source text handed to the compiler. Checked
    deviceless 2026-12-16: venv-t38's driver.c with its torch/lib/libamdhip64.so gives FXUFZC5O..., the slot
    w8a8-gold2-B filled."""
    src = driver_c.replace(b"/*py_libhip_search_path*/", libhip.encode(), 1)
    cfg = b"languagec:include_dirs" + b"".join(d.encode() + b":" for d in include_dirs)
    return base64.b32encode(hashlib.sha256(src + platform_key.encode() + cfg).digest()).decode().rstrip("=")


def record_sha256(record, rel):
    """The hex sha256 a wheel RECORD (csv rows: path, sha256=<urlsafe base64>, size) gives `rel`, or None."""
    for row in csv.reader(record.splitlines()):
        if len(row) == 3 and row[0] == rel and row[1].startswith("sha256="):
            b = row[1][len("sha256="):]
            return base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).hex()
    return None


def shim_facts(td, dist):
    """What hip_utils is admitted against, read from Triton's own AMD driver module `td` and its wheel `dist`."""
    import platform
    raw = open(os.path.join(td.dirname, "driver.c"), "rb").read()
    libhip = td._get_path_to_hip_runtime_dylib()  # lru_cache: the value HIPUtils substituted
    pk = ",".join([platform.machine(), platform.system(), *platform.architecture()])  # build.py platform_key
    return {"module": SHIM, "driver_c": os.path.realpath(os.path.join(td.dirname, "driver.c")),
            "driver_c_sha256": sha256_bytes(raw), "record": SHIM_SRC,
            "record_sha256": record_sha256(dist.read_text("RECORD") or "", SHIM_SRC),
            "record_path": os.path.realpath(dist.locate_file(SHIM_SRC)), "libhip": libhip,
            "include_dirs": list(td.include_dirs), "platform": pk, "slot": shim_slot(raw, libhip, td.include_dirs, pk),
            "file": SHIM + sysconfig.get_config_var("EXT_SUFFIX")}


def admit_shim(path, facts, roots):
    """Why `path` is not this arm's Triton hip_utils ([] admits it): inside this arm's own Triton cache (empty at the
    preflight), in the slot shim_slot derives from a driver.c equal to DRIVER_C_SHA256 and to the wheel RECORD,
    against a libhip inside site-packages. NOT PROVEN: that the .so is the compile of that driver.c. The slot key
    covers the source text, platform and include dirs only; it does not cover the compiler, its flags, the Python
    include dir or the build knobs, and the .so bytes are not compared with any rebuild."""
    want = os.path.join(roots["cache"], facts["slot"], facts["file"])
    absolute = os.path.isabs(path)
    checks = ((facts["driver_c_sha256"] == DRIVER_C_SHA256,
               f"driver.c sha256 {facts['driver_c_sha256']} != pinned DRIVER_C_SHA256 {DRIVER_C_SHA256}"),
              (facts["driver_c_sha256"] == facts["record_sha256"],
               f"driver.c sha256 {facts['driver_c_sha256']} != wheel RECORD {facts['record_sha256']}"),
              (facts["driver_c"] == facts["record_path"], f"driver.c {facts['driver_c']} is not the RECORD's file"),
              (any(P._under(facts["libhip"], r) for r in roots["site"]), f"libhip {facts['libhip']} outside site"),
              (P._under(roots["cache"], roots["run"]), f"Triton cache {roots['cache']} outside the run dir"),
              (absolute and P._under(path, roots["cache"]), f"{path} outside this arm's Triton cache"),
              (absolute and os.path.realpath(path) == os.path.realpath(want), f"{path} is not Triton's slot {want}"))
    return [msg for ok, msg in checks if not ok]


def census(modules, roots, pins, facts):
    """(fails, files) over {name: module}: files resolved by module_file, hip_utils admitted by admit_shim and then
    left out of the table, and every other file scored by w8a8_preflight's census (reviewed, pinned)."""
    files = {n: module_file(m, modules) for n, m in modules.items()}
    fails = [f"module {n}: relative file {f!r} with no resolvable owner" for n, f in sorted(files.items())
             if f and not os.path.isabs(f)]
    if files.get(SHIM):
        why = admit_shim(files[SHIM], facts, roots) if facts else ["triton.backends.amd.driver is not loaded"]
        fails += [f"module {SHIM}: {w}" for w in why]
        if not why:
            del files[SHIM]
    return fails + P.check_census(files, roots["stdlib"], roots["site"], roots["driver"], roots["kernel"], pins), files


def runtime_census(a, pins):
    """O1 check 4: every loaded module file under stdlib, site-packages, this directory or the pinned tree, except
    Triton's hip_utils, admitted by admit_shim. Scope: a module with no __file__ (builtins, namespace packages) is
    skipped, and only modules registered in sys.modules are seen. Triton's _load_module_from_path does not register
    what it loads; hip_utils is seen only because CPython's extension loader registered it (w8a8-gold2-B's census
    named it), and anything else loaded that way would be invisible here. Returns the stamp: kernel-tree paths, the
    shim's run-independent facts (bins) and its .so digest (run.json: gcc output is not claimed reproducible)."""
    from importlib import metadata
    kdir, modules = a.kernel_dir, dict(sys.modules)
    paths = sysconfig.get_paths()
    roots = {"stdlib": sorted({paths[k] for k in ("stdlib", "platstdlib")}),
             "site": sorted({paths[k] for k in ("purelib", "platlib")}), "driver": HERE, "kernel": kdir,
             "cache": os.environ["TRITON_CACHE_DIR"], "run": a.run_dir}
    td = modules.get("triton.backends.amd.driver")
    facts = shim_facts(td, metadata.distribution("triton-rocm")) if td else None
    fails, files = census(modules, roots, pins, facts)
    print(("FAIL " if fails else "PASS ") + f"preflight census: examined {len(modules)} modules"
          + (": " + "; ".join(fails) if fails else f"; {SHIM} " + (f"admitted, slot {facts['slot']}" if SHIM in modules
                                                                 else "not loaded")), flush=True)
    if fails:
        refuse("runtime module census")
    so = getattr(modules.get(SHIM), "__file__", None)
    return {"kernel_modules": sorted({os.path.relpath(os.path.realpath(f), os.path.realpath(kdir))
                                      for f in files.values() if f and P._under(f, kdir)}),
            "triton_shim": facts,
            "triton_shim_so": so and {"path": so, "bytes": os.path.getsize(so), "sha256": P.sha256_file(so)}}


class Hub:
    """The entries transformers' own loader returns, read (never wrapped), plus the package's standalone tap."""

    def __init__(self, kdir, pins):
        self.handle = FG.load_finegrained_fp8_kernel()
        self.batched = self.handle.batched_matmul
        self.pkg = sys.modules[sys.modules[self.batched.__module__].__package__]
        self.act_quant = self.pkg.fp8_act_quant
        self.files = {"batched_matmul": self.batched.__code__.co_filename,
                      "fp8_act_quant": self.act_quant.__code__.co_filename}
        self.kdir, self.pins = kdir, pins

    def identity_faults(self):
        want = {"batched_matmul": "build/torch-rocm/batched.py", "fp8_act_quant": "build/torch-rocm/utils.py"}
        faults = []
        for k, rel in want.items():
            got = os.path.relpath(os.path.realpath(self.files[k]), os.path.realpath(self.kdir))
            if got != rel:
                faults.append(f"{k} code file {got}, want {rel}")
            elif P.sha256_file(os.path.join(self.kdir, rel)) != self.pins[rel][0]:
                faults.append(f"{rel} re-hash differs from the list")
        iface = FG.ALL_FP8_EXPERTS_FUNCTIONS.get_interface(G.IMPL, None)
        if iface is not FG.fp8_batched_mm_experts_forward:
            faults.append(f"interface {G.IMPL} resolves to {getattr(iface, '__name__', iface)}")
        return faults

    def entry(self, a, w, s, eids, out_dtype=None):
        """Kernel-entry batched calls, padded to S_FIX rows (rows are independent: grid (S, N/128), M = 1)."""
        outs = []
        for i in range(0, a.shape[0], S_FIX):
            k = min(S_FIX, a.shape[0] - i)
            A = torch.zeros(S_FIX, a.shape[1], dtype=a.dtype, device=a.device)
            E = torch.zeros(S_FIX, dtype=torch.int64, device=a.device)
            A[:k], E[:k] = a[i:i + k], eids[i:i + k]
            outs.append(self.batched(A, w, s, expert_ids=E, block_size=BLOCK, output_dtype=out_dtype)[:k])
        return torch.cat(outs)

    def quant(self, a):
        codes, scale = self.act_quant(a.contiguous(), BLOCK[1])
        return codes.view(torch.uint8), scale

    def one_hot(self, a):
        """fl(q * a_s) per element: weight code 1.0 (0x38) on the diagonal, weight scale 1.0, fp32 output."""
        k = a.shape[1]
        w = torch.zeros(1, k, k, dtype=torch.uint8, device=a.device)
        w[0].fill_diagonal_(0x38)
        s = torch.ones(1, k // BLOCK[0], k // BLOCK[1], dtype=torch.float32, device=a.device)
        return self.entry(a, w.view(torch.float8_e4m3fn), s, torch.zeros(a.shape[0], dtype=torch.int64,
                                                                          device=a.device), torch.float32)


# ---------------------------------------------------------------- tensors <-> records


def dev_tensor(arr, kind):
    view = {"bf16": (np.int16, torch.bfloat16), "e4m3": (np.uint8, torch.float8_e4m3fn),
            "fp32": (np.int32, torch.float32), "int64": (np.int64, None)}[kind]
    t = torch.from_numpy(np.ascontiguousarray(arr).view(view[0]))
    return (t.view(view[1]) if view[1] is not None else t).cuda()


def f32_record(t):
    """Bit patterns of an fp32 or bf16 tensor as fp32 LE bytes (bf16 widened by a 16-bit shift: exact, NaN kept)."""
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        u = t.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << 16
    elif t.dtype == torch.float32:
        u = t.view(torch.int32).numpy().view(np.uint32)
    else:
        raise TypeError(f"float record of dtype {t.dtype}")
    return list(t.shape), u.astype("<u4").tobytes()


def int_record(t):
    t = t.detach().contiguous().cpu()
    return list(t.shape), t.numpy().astype("<i8").tobytes()


class Records:
    def __init__(self):
        self.floats, self.ints, self.classes = [], [], {}

    def f(self, name, t, klass):
        self.floats.append((name, *f32_record(t)))
        self.classes[name] = klass

    def i(self, name, t, klass):
        self.ints.append((name, *int_record(t)))
        self.classes[name] = klass


def _s(b):
    return struct.pack("<Q", len(b)) + b


def encode(meta, recs):
    out = [MAGIC, struct.pack("<Q", len(meta))]
    out += [_s(k.encode()) + _s(v.encode()) for k, v in meta]
    for section, width in ((recs.floats, 4), (recs.ints, 8)):
        out.append(struct.pack("<Q", len(section)))
        for name, shape, raw in section:
            count = 1
            for d in shape:
                count *= d
            if len(raw) != count * width:
                raise ValueError(f"{name}: {len(raw)} bytes for {count} elements of {width}")
            out += [_s(name.encode()), struct.pack("<Q", len(shape))] + [struct.pack("<Q", d) for d in shape]
            out += [struct.pack("<Q", count), raw]
    return b"".join(out)


def read_back(blob):
    """Independent of `encode`: magic, meta pairs, both sections, no trailing byte -> (meta, {name: (shape, raw)})."""
    at = [0]

    def take(n):
        if at[0] + n > len(blob):
            raise ValueError(f"truncated at {at[0]}")
        at[0] += n
        return blob[at[0] - n:at[0]]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    if take(8) != MAGIC:
        raise ValueError("magic")
    meta = [(take(u64()).decode(), take(u64()).decode()) for _ in range(u64())]
    tensors = {}
    for width in (4, 8):
        for _ in range(u64()):
            name = take(u64()).decode()
            shape = [u64() for _ in range(u64())]
            tensors[name] = (shape, take(u64() * width))
    if at[0] != len(blob):
        raise ValueError(f"{len(blob) - at[0]} trailing bytes")
    return meta, tensors


# ---------------------------------------------------------------- the module and its taps


def build_module(impl, weights, draw, qc):
    from transformers.integrations.moe import use_experts_implementation
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    cfg = Qwen4MoeTextConfig(hidden_size=D.HIDDEN, moe_intermediate_size=D.INTER, num_experts=D.E,
                             num_experts_per_tok=D.TOPK, hidden_act="silu")
    cfg._experts_implementation = impl
    cls = use_experts_implementation(experts_class=FG.FP8Experts, experts_interface=FG.ALL_FP8_EXPERTS_FUNCTIONS)
    m = cls(config=cfg, block_size=qc.weight_block_size, activation_scheme=qc.activation_scheme)
    off = [k for k in ("gate_softcap", "swiglu_alpha", "limit") if getattr(m, k) is not None]
    if off or m.has_bias or not m.has_gate:
        refuse(f"FP8Experts built with a gate branch on: {off} bias {m.has_bias} gate {m.has_gate}")
    with torch.no_grad():
        for p, name in (("gate_up_proj", f"up.w.{draw}"), ("gate_up_proj_scale_inv", "up.s"),
                        ("down_proj", f"down.w.{draw}"), ("down_proj_scale_inv", "down.s")):
            kind = "fp32" if name.endswith(".s") else "e4m3"
            getattr(m, p).data = dev_tensor(weights[name], kind)
    return m.eval()


def module_taps(hub, m, x, idx, wts, recs, prefix):
    """The module's return plus every tap of O4(a)'s table, and the recomposition verdict (5r)."""
    t, k = x.shape[0], idx.shape[1]
    with torch.no_grad():
        out = m(x, idx, wts)
        sel, eids = x.repeat_interleave(k, dim=0), idx.reshape(-1)
        up_w, up_s = m.gate_up_proj, m.gate_up_proj_scale_inv
        dn_w, dn_s = m.down_proj, m.down_proj_scale_inv
        up_out = hub.entry(sel, up_w, up_s, eids)
        h = m._apply_gate(up_out)
        dn_out = hub.entry(h, dn_w, dn_s, eids)
        w_bf16 = wts.reshape(-1).to(dn_out.dtype)
        weighted = dn_out * w_bf16.unsqueeze(-1)
        rec = weighted.view(t, k, -1).sum(dim=1).to(x.dtype)
        dn_codes, dn_scale = hub.quant(h)
        recs.f(f"{prefix}.up.acc", hub.entry(sel, up_w, up_s, eids, torch.float32), "bound")
        recs.f(f"{prefix}.up.out", up_out, "bound")
        recs.f(f"{prefix}.h", h, "exact-under-measured-rule")
        recs.i(f"{prefix}.down.codes", dn_codes, "bitwise")
        recs.f(f"{prefix}.down.scale", dn_scale, "bitwise")
        recs.f(f"{prefix}.qdq.down", hub.one_hot(h), "bitwise")
        recs.f(f"{prefix}.down.acc", hub.entry(h, dn_w, dn_s, eids, torch.float32), "bound")
        recs.f(f"{prefix}.down.out", dn_out, "bound")
        recs.f(f"{prefix}.weighted", weighted, "exact-under-measured-rule")
        recs.f(f"{prefix}.out", out, "exact-under-measured-rule")
    same = out.dtype == rec.dtype and out.shape == rec.shape and torch.equal(out.view(torch.int16),
                                                                            rec.view(torch.int16))
    seen = {"input": x.dtype, "weight": up_w.dtype, "weight_itemsize": up_w.element_size(), "scale": up_s.dtype,
            "output": out.dtype}
    return same, seen


def adversarial_taps(hub, recs, salt_set, mods, labels):
    """Kernel-entry rows (O4 *Adversarial rows*): codes, scales, one-hot qdq, and per draw acc and out."""
    with torch.no_grad():
        for tensor, proj in (("adv.x", "up"), ("adv.h", "down")):
            rows = dev_tensor(salt_set[tensor], "bf16")
            eids = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int64) % D.E
            _row_taps(hub, recs, tensor, rows, eids, proj, mods)
        for name, lab in labels.items():
            if not name.startswith("cancel."):
                continue
            tensor, proj = lab["tensor"], lab["tensor"].split(".")[1]
            draw = lab["tensor"].split(".")[2]
            rows = dev_tensor(salt_set[tensor], "bf16")
            eids = torch.tensor([e for e, _ in lab["targets"]], device=rows.device, dtype=torch.int64)
            _row_taps(hub, recs, tensor, rows, eids, proj, {draw: mods[draw]})


def _row_taps(hub, recs, tensor, rows, eids, proj, mods):
    codes, scale = hub.quant(rows)
    recs.f(f"{tensor}.rows", rows, "input")
    recs.i(f"{tensor}.experts", eids, "input")
    recs.i(f"{tensor}.codes", codes, "bitwise")
    recs.f(f"{tensor}.scale", scale, "bitwise")
    recs.f(f"{tensor}.qdq", hub.one_hot(rows), "bitwise")
    for draw, m in mods.items():
        w, s = (m.gate_up_proj, m.gate_up_proj_scale_inv) if proj == "up" else (m.down_proj, m.down_proj_scale_inv)
        recs.f(f"{tensor}.{draw}.acc", hub.entry(rows, w, s, eids, torch.float32), "bound")
        recs.f(f"{tensor}.{draw}.out", hub.entry(rows, w, s, eids), "bound")


def cast_sweep():
    """fp32 inputs whose quotient IS the input: each 128-tile holds 448 at index 0 (scale 448/448 = 1, divisor 1).
    Every e4m3 magnitude, every midpoint, each midpoint +- one fp32 ulp, both signs, signed zeros: the whole range
    the first-party quantiser can reach (its quotient is at most 448*(1+2^-23), O4)."""
    vals = [D.UNITS[m] * 2.0 ** -9 for m in range(127)]
    mids = [(D.UNITS[m] + D.UNITS[m + 1]) * 2.0 ** -10 for m in range(126)]
    xs = np.array(vals + mids, np.float32)
    up = np.nextafter(np.array(mids, np.float32), np.float32(np.inf))
    dn = np.nextafter(np.array(mids, np.float32), np.float32(0))
    pos = np.concatenate([xs, up, dn])  # xs holds +0 (magnitude code 0), so -pos holds the one -0
    sweep = np.concatenate([pos, -pos])
    per = BLOCK[1] - 1
    tiles = -(-sweep.size // per)
    a = np.zeros((tiles, BLOCK[1]), np.float32)
    a[:, 0] = 448.0
    flat = np.zeros(tiles * per, np.float32)
    flat[:sweep.size] = sweep
    a[:, 1:] = flat.reshape(tiles, per)
    return a, sweep.size


def tables(hub, recs, salt, act_fn):
    """act_fn over every bf16 pattern; bf16 products and 8-slot sums as the module computes them; the cast sweep."""
    with torch.no_grad():
        allbf = dev_tensor(np.arange(1 << 16, dtype=np.uint32).astype(np.uint16), "bf16")  # index i = pattern i
        recs.f("act_fn.out", act_fn(allbf), "bitwise")
        a = dev_tensor(D.bf16_row(f"{salt}/tables/prod.a", TABLE_N["prod"], D.ACT_EXP), "bf16")
        b = dev_tensor(D.bf16_row(f"{salt}/tables/prod.b", TABLE_N["prod"], (-8, -1)), "bf16")
        recs.f("prod.out", a * b, "exact-under-measured-rule")
        n = TABLE_N["slot_tokens"] * D.TOPK * D.HIDDEN
        terms = dev_tensor(D.bf16_row(f"{salt}/tables/slot.terms", n, D.ACT_EXP), "bf16")
        recs.f("slot.out", terms.view(TABLE_N["slot_tokens"], D.TOPK, D.HIDDEN).sum(dim=1), "exact-under-measured-rule")
        sweep, count = cast_sweep()
        codes, scale = hub.quant(torch.from_numpy(sweep).cuda())
        recs.f("cast.in", torch.from_numpy(sweep), "input")
        recs.i("cast.codes", codes, "bitwise")
        recs.f("cast.scale", scale, "bitwise")
    return {"prod.a": f"{salt}/tables/prod.a", "prod.b": f"{salt}/tables/prod.b",
            "slot.terms": f"{salt}/tables/slot.terms", "prod_n": TABLE_N["prod"], "slot_shape":
            [TABLE_N["slot_tokens"], D.TOPK, D.HIDDEN], "prod_exp": {"a": list(D.ACT_EXP), "b": [-8, -1]},
            "slot_exp": list(D.ACT_EXP), "cast_count": count}


# ---------------------------------------------------------------- the gate (operator mode, no counters)


def gate_verdict(mods, qc, cap, recomp, seen, hub, allowed):
    ev = G.Evidence(triton_cache=G.triton_cache_census(os.environ["TRITON_CACHE_DIR"]), dequant=cap,
                    allowed_extra_kernels=allowed,
                    operator=G.Operator(experts=tuple(mods), quantization_config=qc, expected_batched=2))
    inputs = G._Inputs(None, None, ev)
    verdict = {str(n): G._run(n, fn, inputs) for n, fn in G.CHECKS if n not in (5, 6)}
    bad = [r for r in recomp if not r[1]]
    ok5 = bool(recomp) and not bad
    verdict["5r"] = {"status": "GREEN" if ok5 else "RED", "ok": ok5, "counts": {"recomposed": len(recomp)},
                     "detail": ("VACUOUS: zero recompositions" if not recomp else
                                f"{len(recomp) - len(bad)}/{len(recomp)} module returns reproduced bytewise"
                                + (f"; differ: {[r[0] for r in bad]}" if bad else ""))}
    def norm(v):
        return G._dtype_name(v) if isinstance(v, torch.dtype) else v
    wrong = [s for s in seen if any(norm(s[k]) != v for k, v in G.SEEN_WANT.items())]
    faults = hub.identity_faults() + ([f"{len(wrong)} module calls off dtype"] if wrong else [])
    faults += ["VACUOUS: zero module calls"] if not seen else []
    verdict["6r"] = {"status": "RED" if faults else "GREEN", "ok": not faults, "counts": {"calls": len(seen)},
                     "detail": "; ".join(faults) or f"entries in the pinned tree: {hub.files}"}
    for n, v in sorted(verdict.items()):
        print(f"path gate {n}: {v['status']}  {v['detail'][:300]}", flush=True)
    return verdict


def statuses(verdict):
    return {n: v["status"] for n, v in sorted(verdict.items())}


# ---------------------------------------------------------------- arms


def salt_inputs(pins_doc, salt):
    """Both cases' draw sets, each manifest held to the pinned one; the weights are one set per salt."""
    sets = {}
    for case in D.CASES:
        t, meta = D.draw_set(salt, case, {p: tuple(v) for p, v in pins_doc["scale_exp"].items()})
        got = {m["name"]: m["sha256"] for m in meta["tensors"]}
        want = {n: v["sha256"] for n, v in pins_doc["inputs"][salt][case].items()}
        if got != want:
            refuse(f"{salt} {case}: drawn manifest differs from the pinned inputs at "
                   f"{sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}")
        sets[case] = (t, meta)
    return sets


def golden_arm(a, pins, pins_doc, hub):
    from transformers import FineGrainedFP8Config
    qc = FineGrainedFP8Config()
    t0, files, all_mods, recomp, seen, extras = time.time(), {}, [], [], [], {}
    with G.DequantCapture() as cap:
        quantizer_environment(qc)
        for salt in D.SALTS:
            sets = salt_inputs(pins_doc, salt)
            weights = sets["prefill"][0]
            mods = {draw: build_module(G.IMPL, weights, draw, qc) for draw in D.DRAWS}
            all_mods += [(f"{salt}.{d}.experts", m) for d, m in mods.items()]
            for case, (t, meta) in sets.items():
                recs = Records()
                x, idx = dev_tensor(t["x"], "bf16"), dev_tensor(t["route.index"], "int64")
                wts = dev_tensor(t["route.weight"], "fp32")
                codes, scale = hub.quant(x)
                recs.i("up.codes", codes, "bitwise")
                recs.f("up.scale", scale, "bitwise")
                recs.f("qdq.up", hub.one_hot(x), "bitwise")
                recs.f("w.bf16", wts.reshape(-1).to(torch.bfloat16), "bitwise")
                for draw, m in mods.items():
                    same, s = module_taps(hub, m, x, idx, wts, recs, draw)
                    recomp.append((f"{salt}/{case}/{draw}", same))
                    seen.append(s)
                files[(case, salt)] = (recs, meta)
            recs = Records()
            adversarial_taps(hub, recs, sets["prefill"][0], mods, sets["prefill"][1]["adversarial"])
            extras[salt] = tables(hub, recs, salt, mods[D.DRAWS[0]].act_fn)
            files[("tables", salt)] = (recs, sets["prefill"][1])
        torch.cuda.synchronize()
    verdict = gate_verdict(all_mods, qc, cap, recomp, seen, hub, frozenset({G.ACT_QUANT_KERNEL}))
    if any(v["ok"] is False for v in verdict.values()):
        refuse("path gate: " + ", ".join(n for n, v in verdict.items() if v["ok"] is False))
    post = P.check_empty_cache(os.environ, P.HUB_CACHE_VARS)
    if post:
        refuse("empty-cache after the run: " + "; ".join(post))
    stamp = runtime_census(a, pins)  # again: modules imported during the run are checked too
    write_all(a, files, verdict, extras, stamp, time.time() - t0)


def common_meta(a, stamp, verdict):
    lock = open(a.lock, "rb").read()
    facts = G.device_facts()
    facts["name"] = torch.cuda.get_device_name(0)
    return [("defect", "None"), ("member", "qwen4_moe"), ("anchor", "w8a8-operator"),
            ("hub_commit", HUB_COMMIT), ("kernel_list_sha256", P.LIST_SHA256),
            ("kernel_modules", json.dumps(stamp["kernel_modules"])),  # tree paths: module names are the loader's
            ("triton_shim", json.dumps(stamp["triton_shim"], sort_keys=True)),
            ("venv_lock_sha256", sha256_bytes(lock)), ("device", json.dumps(facts, sort_keys=True, default=str)),
            ("load_flags", json.dumps({"experts_implementation": G.IMPL, "block_size": BLOCK,
                                       "activation_scheme": "dynamic", "s_fix": S_FIX}, sort_keys=True)),
            ("versions", json.dumps({"torch": torch.__version__, "hip": torch.version.hip,
                                     "triton": __import__("triton").__version__,
                                     "transformers": __import__("transformers").__version__}, sort_keys=True)),
            ("path_gate", json.dumps(statuses(verdict), sort_keys=True)),
            ("preflight", json.dumps({"kernel-hash": "PASS", "environment": "PASS", "empty-cache": "PASS",
                                      "census": "PASS", "empty-cache-after": "PASS"}, sort_keys=True)),
            ("driver_sha256", json.dumps({f: P.sha256_file(os.path.join(HERE, f))
                                          for f in (os.path.basename(__file__),) + SIBLINGS}, sort_keys=True)),
            ("inputs_sha256", INPUTS_SHA256)]


def write_all(a, files, verdict, extras, stamp, wall):
    base = common_meta(a, stamp, verdict)
    tmp = a.out.rstrip("/") + ".partial"
    if os.path.exists(tmp):
        refuse(f"{tmp} exists")
    os.makedirs(tmp)
    run = {"wall_s": round(wall, 1), "verdict": verdict, "files": {}, "ir": ir_stats(os.environ["TRITON_CACHE_DIR"]),
           "autotune": autotune_winners(os.environ["TRITON_CACHE_DIR"]),
           "triton_shim_so": stamp["triton_shim_so"]}
    for (case, salt), (recs, meta) in sorted(files.items()):
        m = base + [("salt", salt), ("case", case), ("record_classes", json.dumps(recs.classes, sort_keys=True)),
                    ("inputs", json.dumps(meta["tensors"], sort_keys=True)),
                    ("adversarial", json.dumps(meta["adversarial"], sort_keys=True, default=str)),
                    ("div_hits", json.dumps(meta["div_hits"], sort_keys=True)),
                    ("geometry", json.dumps(meta["geometry"], sort_keys=True)),
                    ("scale_exp", json.dumps(meta["scale_exp"], sort_keys=True))]
        if case == "tables":
            m.append(("tables", json.dumps(extras[salt], sort_keys=True)))
        else:
            m += [("tokens", str(meta["tokens"])), ("routed_rows", str(meta["routed_rows"]))]
        blob = encode(m, recs)
        meta_back, tensors = read_back(blob)
        if meta_back != m or {n: (s, r) for n, s, r in recs.floats + recs.ints} != tensors:
            refuse(f"{case} {salt}: the file does not read back to what was encoded")
        name = f"w8a8-anchor-{case}-{salt}.bin"
        open(os.path.join(tmp, name), "wb").write(blob)
        run["files"][name] = {"bytes": len(blob), "sha256": sha256_bytes(blob), "records": len(tensors)}
        print(f"wrote {name}: {len(blob)} bytes, {len(tensors)} records, sha256 {sha256_bytes(blob)}", flush=True)
    json.dump(run, open(os.path.join(tmp, "run.json"), "w"), indent=1, sort_keys=True, default=str)
    os.rename(tmp, a.out) if not os.path.exists(a.out) else (os.rmdir(a.out), os.rename(tmp, a.out))


def ir_stats(cache):
    """The batched kernel's kept IR: instruction counts the FMA and division questions read (record 2 of O2)."""
    pats = {"amdgcn": ("v_wmma", "v_fma_f32", "v_fmac_f32", "v_rcp_f32", "v_div_scale_f32", "v_div_fixup_f32"),
            "llir": ("@llvm.amdgcn.wmma", "@llvm.fma.f32", "fdiv", "fmul contract", "@llvm.fmuladd")}
    out = []
    for root, _, fs in os.walk(cache):
        for f in fs:
            stem, ext = os.path.splitext(f)
            if stem == G.BATCHED_KERNEL and ext[1:] in pats:
                text = open(os.path.join(root, f), errors="replace").read()
                out.append({"entry": os.path.basename(root), "file": f, "sha256": sha256_bytes(text.encode()),
                            "counts": {p: text.count(p) for p in pats[ext[1:]]}})
    return sorted(out, key=lambda r: (r["entry"], r["file"]))


def autotune_winners(cache):
    out = {}
    for root, _, fs in os.walk(cache):
        for f in fs:
            if f.endswith(".autotune.json"):
                out[f"{os.path.basename(root)}/{f}"] = json.load(open(os.path.join(root, f)))
    return out


def quantizer_environment(qc, capability=None):
    """The quantizer's own environment check on `qc` (QZ:31-62), unpatched unless `capability` is given (OWNER ITEM 6:
    the capability plant only; restored before any forward)."""
    check = QZ.FineGrainedFP8HfQuantizer(qc, pre_quantized=True).validate_environment
    if capability is None:
        check(device_map={"": 0})  # the golden and grouped_mm/eager arms: no attribute of torch is assigned
    else:
        real = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *args, **kw: capability
        try:
            check(device_map={"": 0})
        finally:
            torch.cuda.get_device_capability = real
    print(f"quantizer environment: dequantize = {qc.dequantize!r}"
          + (f" (capability patched to {capability})" if capability is not None else " (unpatched)"), flush=True)


def plant_arm(a, pins_doc, hub):
    """Device path-gate plants of O3 (operator mode). Never writes a golden. Judged: declared reds all observed."""
    from transformers import FineGrainedFP8Config
    qc = FineGrainedFP8Config()
    impl = a.plant if a.plant in ("grouped_mm", "eager") else G.IMPL
    with G.DequantCapture() as cap:
        quantizer_environment(qc, (8, 0) if a.plant == "capability" else None)
        salt = D.SALTS[0]
        t, _ = salt_inputs(pins_doc, salt)["decode"]
        m = build_module(impl, t, D.DRAWS[0], qc)
        x, idx = dev_tensor(t["x"], "bf16"), dev_tensor(t["route.index"], "int64")
        same, seen = module_taps(hub, m, x, idx, dev_tensor(t["route.weight"], "fp32"), Records(), D.DRAWS[0])
        torch.cuda.synchronize()
    verdict = gate_verdict([(f"plant.{a.plant}.experts", m)], qc, cap, [(f"{salt}/decode", same)], [seen], hub,
                           frozenset({G.ACT_QUANT_KERNEL}))
    red = {n for n, v in verdict.items() if v["ok"] is False}
    ok, judged = judge_plant(a.plant, red)
    print(f"plant {a.plant}: red {sorted(red)}; {judged}; 5r {verdict['5r']['status']} (recorded, not declared); "
          f"no golden written", flush=True)
    proof, constructed = PLANTS[a.plant]
    json.dump({"plant": a.plant, "red": sorted(red), "proof": sorted(map(str, proof)),
               "by_construction": sorted(map(str, constructed)), "judged": judged, "ok": ok, "verdict": verdict},
              open(os.path.join(a.run_dir, "plant-verdict.json"), "w"), indent=1, sort_keys=True, default=str)
    sys.exit(0 if ok else 1)


def judge_plant(plant, red):
    """(ok, message): every proof and by-construction check red, and no other red but 5r."""
    proof, constructed = ({str(n) for n in s} for s in PLANTS[plant])
    missing = (proof | constructed) - red
    extra = red - proof - constructed - {"5r"}
    msg = (f"proof {sorted(proof)} by construction {sorted(constructed)}; missing {sorted(missing)}; "
           f"unexpected red {sorted(extra)}")
    return not missing and not extra, msg


def preflight_only():
    """The launcher's deviceless check of its own sandbox line: the preflight passed in the closed environment, and
    no device node is visible (bwrap's --dev /dev is a fresh minimal /dev; kfd and dri exist only when bound)."""
    seen = [d for d in ("/dev/kfd", "/dev/dri") if os.path.exists(d)]
    if seen:
        refuse(f"--preflight-only sees device nodes {seen}: this sandbox line binds the device")
    print("PREFLIGHT ONLY: in-sandbox preflight passed, no device node visible; torch never imported", flush=True)
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--kernel-dir", "--list", "--run-dir", "--lock"):
        ap.add_argument(k, required=True)
    ap.add_argument("--out")
    ap.add_argument("--plant", choices=sorted(PLANTS))
    ap.add_argument("--preflight-only", action="store_true", help="deviceless: the in-sandbox preflight, then exit")
    a = ap.parse_args()
    if [a.out is not None, a.plant is not None, a.preflight_only].count(True) != 1:
        refuse("exactly one of --out (golden arm), --plant (plant arm) or --preflight-only")
    if a.out:
        check_out_dir(a.out)
    pins = static_preflight(a)
    pins_doc = pinned_inputs()
    for f in SIBLINGS:
        print(f"driver module {f} sha256 {P.sha256_file(os.path.join(HERE, f))}", flush=True)
    if a.preflight_only:
        preflight_only()
    heavy_imports()
    hub = Hub(a.kernel_dir, pins)
    runtime_census(a, pins)
    if a.plant:
        plant_arm(a, pins_doc, hub)
    golden_arm(a, pins, pins_doc, hub)
    print("GOLDEN ARM COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        print(f"UNCAUGHT EXCEPTION: exit {EXIT_UNCAUGHT} (not a plant verdict, not a refusal)", flush=True)
        sys.exit(EXIT_UNCAUGHT)
