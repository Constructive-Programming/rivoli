"""Path gate of the W8A8 oracle (plan docs/investigations/qwen4-35b-a3b-port.md, section 14 O3, checks 1-10).

One function, `assert_w8a8_path(model, counters, evidence)`, runs every check, returns the verdict
{check number: {status, ok, detail, counts}} and raises PathGateError naming every failed check number. A check that
counts things and examined nothing is VACUOUS and fails. Checks 8-10 need evidence the model cannot carry (the
Triton cache, the log capture, the checkpoint header), so it arrives as one explicit `Evidence` value.

MODES. Model mode (the model-level cells): `model` is the loaded model; the experts are every module named
`*.experts` and their count must equal `num_hidden_layers` (the class builds no MTP tower: modeling_qwen4_moe.py
lists `mtp` only in `_keys_to_ignore_on_load_unexpected`, :1002, :2491, so `mtp.` is a header skip prefix);
batched calls per forward must be 2 x num_hidden_layers. Operator mode (X1 arm 2, standalone FP8Experts):
`model` is None and `evidence.operator` names the experts modules, their quantization config and the batched
calls per forward the caller expects. Checks 7 and 10 (model-level facts) are then NOT APPLICABLE, stamped as
such with ok None: never green, never red. Every other check runs.

Citations are transformers 5.27.0 as installed in both venvs: FG = integrations/finegrained_fp8.py, MOE =
integrations/moe.py, HK = integrations/hub_kernels.py, QZ = quantizers/quantizer_finegrained_fp8.py. Hub kernel
files (kernels-community/finegrained-fp8 @ 3c8fcc86, build/torch-rocm) are cited as text only: this module
never imports, executes or opens anything under the pinned kernel tree.

THE HANDLE AND WHERE IT IS RESOLVED (checks 5, 6). `_FINEGRAINED_FP8` (FG:83) is a module global holding a
frozen dataclass `FineGrainedFP8(matmul, batched_matmul, grouped_matmul)` (FG:71-77). It is None at import and
is populated LAZILY, on the first call of `load_finegrained_fp8_kernel()` (FG:141-143 -> FG:86-138), from
`lazy_load_kernel("finegrained-fp8")` (FG:109; HK:458-505) with the Hub module's `matmul_2d`, `matmul_batched`
and `matmul_grouped` (FG:116-118). Every dispatch site calls `load_finegrained_fp8_kernel()` AT CALL TIME and
reads the entry off what it returns: batched FG:550 then FG:573/590, grouped FG:326 (via FG:325-333, from
FG:667/687), tensor 2-D FG:194-195 (FP8Linear and the eager FP8Experts loop, FG:844/854 -> FG:875 -> FG:282).
No other transformers code reads the handle or calls its loader (grep of the package: FG only; mxfp4.py:462
names `_FINEGRAINED_FP8` in a comment). The resolution
point is therefore the module global itself: `install_counters` swaps the global for a new FineGrainedFP8 whose
fields are counting pass-throughs of the original callables, and `uninstall` puts the ORIGINAL object back
(identity-checked). The loader early-returns on a non-None global (FG:103-104), so the wrapper is never
replaced by a reload. Counters can be installed only after the handle exists: on the device the driver calls
`finegrained_fp8.load_finegrained_fp8_kernel()` once after the load and before the first counted forward (the
same call every forward makes). The Hub module's `moe_fused_batched`, `moe_fused_grouped` and `fp8_act_quant`
are not on the handle (FG:116-118), so transformers cannot reach them through it; check 8 sees them if anything
else launched them.

OWNER ITEM 6 (open): the counting pass-through is `Counters._counting`, one bounded function. Nothing here
patches torch, Triton or a Hub file; the capability plant of the device arm is plant code, not gate code.
"""
import dataclasses, hashlib, json, logging, math, os, struct

PIN_ARCH = "gfx1151"
MIN_CAPABILITY = (8, 9)  # QZ:51, the quantizer's own W8A8 threshold
BLOCK = [128, 128]
IMPL = "batched_mm"
KERNEL_KEY = "finegrained-fp8"  # HK:358, the one key _KERNEL_MODULE_MAPPING may hold
FP8_MODULE = "transformers.integrations.finegrained_fp8"
# handle field -> Hub entry it holds (FG:116-118) and the positional index of `block_size` in that entry's
# signature (hub matmul.py:780-786, batched.py:596-603, grouped.py:725-733); transformers passes it by keyword
# for batched/grouped (FG:577, FG:332) and positionally for the 2-D entry (FG:199).
ENTRIES = {"matmul": ("matmul_2d", 3), "batched_matmul": ("matmul_batched", 4), "grouped_matmul": ("matmul_grouped", 5)}
# Triton cache names (hub source, text): the one kernel the batched_mm path compiles ...
BATCHED_KERNEL = "w8a8_block_dynamic_fp8_matmul_batched_kernel"  # batched.py:102
# ... and every other kernel the Hub tree defines: grouped, tensor-wide, MX, fused, and their helpers.
FORBIDDEN_KERNELS = frozenset({
    "w8a8_tensor_dynamic_fp8_matmul_batched_kernel", "mxfp_dynamic_matmul_batched_kernel",  # batched.py:168,231
    "w8a8_block_dynamic_fp8_matmul_grouped_kernel", "w8a8_tensor_dynamic_fp8_matmul_grouped_kernel",  # grouped.py:143,229
    "mxfp_dynamic_matmul_grouped_kernel",  # grouped.py:317
    "w8a8_block_dynamic_fp8_matmul_kernel", "w8a8_tensor_dynamic_fp8_matmul_kernel",  # matmul.py:101,173
    "w8a8_block_static_fp8_matmul_kernel", "mxfp_dynamic_matmul_kernel",  # matmul.py:243,322
    "w8a8_block_dynamic_fp8_moe_batched_gate_up_kernel", "w8a8_block_dynamic_fp8_moe_batched_down_kernel",  # fused_batched.py:72,193
    "mxfp_dynamic_moe_batched_gate_up_kernel", "mxfp_dynamic_moe_batched_down_kernel",  # fused_batched.py:437,585
    "_exclusive_offsets_kernel", "_scatter_kernel", "_count_kernel",  # fused_grouped.py:112,125,152
    "w8a8_block_dynamic_fp8_moe_grouped_gate_up_kernel", "w8a8_block_dynamic_fp8_moe_grouped_down_kernel",  # fused_grouped.py:227,353
    "mxfp_dynamic_moe_grouped_gate_up_kernel", "mxfp_dynamic_moe_grouped_down_kernel",  # fused_grouped.py:612,811
    "topk_reduce_kernel",  # utils.py:80, the fused paths' reduce
})
ACT_QUANT_KERNEL = "_fp8_act_quant_kernel"  # utils.py:784: the operator arm's standalone tap, allowed only on request
# Triton 3.8.0 file cache (venv-t38 triton/runtime/cache.py:73-100, autotuner.py:197), confirmed against the 94
# entry directories of triton-cache-venv-t38: one directory per compile key holding <name>.{source,ttir,ttgir,
# llir,amdgcn,hsaco,json} and __grp__<name>.json; the launcher directory holds hip_utils.*.so; autotune winners
# are <fn>.autotune.json. Every name the cache shows enters check 8's name set: metadata names, autotune stems
# and stage-file stems; a stage file whose <stem>.json is not in its directory is an orphan and fails, as does
# any file of another kind.
CACHE_STAGES = (".source", ".ttir", ".ttgir", ".llir", ".amdgcn", ".hsaco")
# The quantizer's dequantise warnings, both on logger QZ:15: no GPU (QZ:40-42) and capability < 8.9 (QZ:52-56).
DEQUANT_LOGGER = "transformers.quantizers.quantizer_finegrained_fp8"
DEQUANT_FRAGMENT = "default to dequantizing the model to bf16"
# Check 10's named exception (plan O3 "dtype not passed", E6): the n-gram scale is stored BF16 in the checkpoint
# and declared fp32 by FP8Embedding (FG:466). Its loaded dtype decides E6: BF16 -> an n-gram golden is taken.
NAMED_EXCEPTIONS = {"ngram_embedding.weight_scale": ("BF16", ("BF16", "F32"))}
# Check 10's per-tensor rule: every loaded entry outside these is BF16 (the checkpoint stores no F32 outside the
# expert scales: F32 elements 2,015,232 = 41 x 256 x 192, every one an expert scale), I64 buffers excepted.
BF16_EXEMPT = (".experts.", "ngram_embedding.")
NOT_APPLICABLE = "NOT APPLICABLE (operator mode)"
SAFETENSORS_DTYPE = {
    "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2", "float8_e8m0fnu": "F8_E8M0", "float32": "F32",
    "float16": "F16", "bfloat16": "BF16", "float64": "F64", "int64": "I64", "int32": "I32", "int16": "I16",
    "int8": "I8", "uint8": "U8", "bool": "BOOL",
}
MAX_HEADER = 1 << 28  # refuse a header length no real shard has (the 33 real headers total under 8 MiB)


class PathGateError(AssertionError):
    def __init__(self, verdict):
        self.verdict = verdict
        self.failed = sorted(n for n, v in verdict.items() if v["ok"] is False)
        super().__init__(f"W8A8 path gate FAIL checks {self.failed}: "
                         + "; ".join(f"{n}: {verdict[n]['detail']}" for n in self.failed))


def _dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def _st_dtype(dtype):
    return SAFETENSORS_DTYPE.get(_dtype_name(dtype), _dtype_name(dtype))


# ---- check 1: device facts, injectable --------------------------------------------------------------------


def device_facts():
    """The real provider (O1, P0: device 0 is gfx1151, capability (11, 5), count 1 under HIP_VISIBLE_DEVICES=0)."""
    import torch
    count = torch.cuda.device_count()
    facts = {"hip": torch.version.hip, "device_count": count, "arch": None, "capability": None}
    if count:
        facts["arch"] = torch.cuda.get_device_properties(0).gcnArchName
        facts["capability"] = list(torch.cuda.get_device_capability(0))
    return facts


def _check_device(ev):
    f = ev.facts
    bad = [k for k, ok in (("hip", bool(f.get("hip"))), ("device_count", f.get("device_count") == 1),
                           ("arch", str(f.get("arch") or "").startswith(PIN_ARCH)),
                           ("capability", tuple(f.get("capability") or ()) >= MIN_CAPABILITY)) if not ok]
    return not bad, f"facts {f}" + (f"; wrong: {bad}" if bad else ""), {"facts": 1}


# ---- checks 2-4, 7: configuration ------------------------------------------------------------------------


def _quant_config(ev):
    if ev.operator:
        return ev.operator.quantization_config
    return getattr(ev.model.config, "quantization_config", None)  # deleted by a dequantised load (base.py:219-237)


def _check_dequantize(ev):
    qc = _quant_config(ev)
    deq = qc.get("dequantize") if isinstance(qc, dict) else getattr(qc, "dequantize", None)
    return deq is False, f"quantization_config.dequantize = {deq!r} ({type(qc).__name__})", {}


def experts_modules(model):
    return [(n, m) for n, m in model.named_modules() if n.rsplit(".", 1)[-1] == "experts"]


def _experts(ev):
    return list(ev.operator.experts) if ev.operator else experts_modules(ev.model)


def _expected_experts(ev):
    return len(ev.operator.experts) if ev.operator else ev.model.config.get_text_config().num_hidden_layers


def _expected_shapes(m):
    c = m.config
    e, h, i = c.num_experts, c.hidden_size, c.moe_intermediate_size
    return {"gate_up_proj": (e, 2 * i, h), "down_proj": (e, h, i),
            "gate_up_proj_scale_inv": (e, 2 * i // BLOCK[0], h // BLOCK[1]),
            "down_proj_scale_inv": (e, h // BLOCK[0], i // BLOCK[1])}


ITEMSIZE = {"float32": 4, "float8_e4m3fn": 1}


def _dtype_of(p):
    return None if p is None else (_dtype_name(p.dtype), p.element_size())


def _param_faults(name, m):
    out = []
    for pname, shape in _expected_shapes(m).items():
        p = getattr(m, pname, None)
        want = "float32" if pname.endswith("_scale_inv") else "float8_e4m3fn"
        if _dtype_of(p) != (want, ITEMSIZE[want]):
            out.append(f"{name}.{pname} dtype/itemsize {_dtype_of(p)}, want {want}")
        elif tuple(p.shape) != shape:
            out.append(f"{name}.{pname} shape {tuple(p.shape)}, want {shape}")
    return out


def _experts_faults(name, m):
    from transformers.integrations.finegrained_fp8 import FP8Experts
    if not isinstance(m, FP8Experts):
        return [f"{name} is {type(m).__name__}, not FP8Experts"]
    out = _param_faults(name, m)
    if list(m.block_size or ()) != BLOCK:
        out.append(f"{name}.block_size {m.block_size}")
    if m.activation_scheme != "dynamic":
        out.append(f"{name}.activation_scheme {m.activation_scheme!r}")
    return out


def _check_experts(ev):
    mods, want = _experts(ev), _expected_experts(ev)
    faults = [f for n, m in mods for f in _experts_faults(n, m)]
    faults += [f"count {len(mods)} != {want}"] if len(mods) != want else []
    if not mods:
        return False, "VACUOUS: zero experts modules", {"experts": 0}
    return not faults, f"{len(mods)} experts modules" + (f"; {faults[:6]}" if faults else ", all FP8Experts"), \
        {"experts": len(mods)}


def _model_configs(ev):
    if ev.operator:
        return {}
    cfg = ev.model.config
    return {"config": cfg._experts_implementation, "text_config": cfg.get_text_config()._experts_implementation}


def _check_impl(ev):
    seen = _model_configs(ev)
    # what the dispatch actually reads (MOE:780) is each experts module's own config
    seen.update({f"{n}.config": m.config._experts_implementation for n, m in _experts(ev) if hasattr(m, "config")})
    if not seen:
        return False, "VACUOUS: zero configs read", {"configs": 0}
    bad = {k: v for k, v in seen.items() if v != IMPL}
    return not bad, f"{len(seen)} configs read" + (f"; not {IMPL}: {bad}" if bad else f", all {IMPL}"), \
        {"configs": len(seen)}


def _check_kernels(ev):
    import types
    use = getattr(ev.model, "use_kernels", None)  # property, modeling_utils.py:4858-4859
    keys = sorted(ev.kernel_mapping)
    loaded = isinstance(ev.kernel_mapping.get(KERNEL_KEY), types.ModuleType)
    ok = use is False and keys == [KERNEL_KEY] and loaded
    return ok, f"use_kernels {use!r}; _KERNEL_MODULE_MAPPING keys {keys}; {KERNEL_KEY} is a module: {loaded}", \
        {"mapping_keys": len(keys)}


# ---- checks 5, 6: counting pass-throughs on the handle ---------------------------------------------------


def _route(entry, args, kwargs):
    """Which kernel family the Hub dispatcher selects: tensor-wide when block_size is None or spans the whole
    (N, K) (hub utils.py:186-192, routed at batched.py:619, matmul.py:812); a non-fp32 scale (UE8M0 MX scales,
    utils.py:139-183) is reported apart; otherwise the per-128-block kernel."""
    pos = ENTRIES[entry][1]
    block = kwargs.get("block_size", args[pos] if len(args) > pos else None)
    weight, scale = args[1], args[2]
    if block is None or list(block) == list(weight.shape[-2:]):
        return "tensor_wide"
    return "block" if _dtype_name(scale.dtype) == "float32" else "non_fp32_scale"


def _call_record(entry, args, kwargs, out):
    a, w, s = args[0], args[1], args[2]
    return {"entry": ENTRIES[entry][0], "route": _route(entry, args, kwargs), "rows": int(a.shape[0]),
            "input": _dtype_name(a.dtype), "weight": _dtype_name(w.dtype), "weight_itemsize": w.element_size(),
            "scale": _dtype_name(s.dtype), "output": _dtype_name(out.dtype)}


def _tally(records):
    t = {"batched": 0, "grouped": 0, "matmul_2d": 0, "tensor_wide": 0, "non_fp32_scale": 0, "batched_rows": 0}
    for r in records:
        if r["route"] != "block":
            t[r["route"]] += 1
        elif r["entry"] == "matmul_batched":
            t["batched"] += 1
            t["batched_rows"] += r["rows"]
        t["grouped"] += r["entry"] == "matmul_grouped"
        t["matmul_2d"] += r["entry"] == "matmul_2d"
    return t


class Counters:
    """Counting pass-throughs on transformers' own handle. Records every call; forwards are bracketed."""

    def __init__(self, fp8_module):
        self.module, self.original = fp8_module, fp8_module._FINEGRAINED_FP8
        self.calls, self.forwards, self.unbracketed = [], [], 0
        self._open, self.installed, self.wrapper = None, False, None

    def _counting(self, field):
        """THE pass-through (owner item 6): call the original entry unchanged, then record what it saw and made."""
        original = getattr(self.original, field)

        def counted(*args, **kwargs):
            out = original(*args, **kwargs)
            self._record(_call_record(field, args, kwargs, out))
            return out
        return counted

    def _record(self, rec):
        self.calls.append(rec)
        if self._open is None:
            self.unbracketed += 1
        else:
            self._open.append(rec)

    def begin_forward(self):
        if self._open is not None:
            raise RuntimeError("begin_forward inside an open forward")
        self._open = []

    def end_forward(self):
        if self._open is None:
            raise RuntimeError("end_forward without begin_forward")
        self.forwards.append(_tally(self._open))
        self._open = None

    def uninstall(self):
        if self.module._FINEGRAINED_FP8 is not self.wrapper:
            raise RuntimeError("handle global is not this Counters' wrapper; refusing to restore over it")
        self.module._FINEGRAINED_FP8 = self.original
        self.installed = False
        if self.module._FINEGRAINED_FP8 is not self.original:
            raise RuntimeError("restore did not take")


def install_counters(fp8_module):
    """Wrap the populated `_FINEGRAINED_FP8` of `fp8_module` (transformers.integrations.finegrained_fp8)."""
    c = Counters(fp8_module)
    if c.original is None:
        raise RuntimeError("_FINEGRAINED_FP8 is None: call load_finegrained_fp8_kernel() first (FG:141-143)")
    c.wrapper = dataclasses.replace(c.original, **{f: c._counting(f) for f in ENTRIES})
    fp8_module._FINEGRAINED_FP8 = c.wrapper
    c.installed = True
    return c


def _restored(c):
    return not c.installed and c.module._FINEGRAINED_FP8 is c.original and c.original is not None


def _forward_faults(i, t, want):
    bad = [f"batched {t['batched']} != {want}"] if t["batched"] != want else []
    bad += [f"{k} {t[k]}" for k in ("grouped", "matmul_2d", "tensor_wide", "non_fp32_scale") if t[k]]
    bad += ["VACUOUS: zero routed rows"] if t["batched"] and not t["batched_rows"] else []
    return [f"forward {i}: {b}" for b in bad]


def _check_counts(ev):
    c = ev.counters
    want = ev.operator.expected_batched if ev.operator else 2 * ev.model.config.get_text_config().num_hidden_layers
    counts = {"forwards": len(c.forwards), "calls": len(c.calls), "expected_batched": want}
    faults = [] if _restored(c) else ["counters not uninstalled (handle global is not the original object)"]
    faults += [f"{c.unbracketed} calls outside begin/end_forward"] if c.unbracketed else []
    faults += [f for i, t in enumerate(c.forwards) for f in _forward_faults(i, t, want)]
    if not any(t["batched"] for t in c.forwards):
        faults.append("VACUOUS: no forward made a batched call")
    return not faults, "; ".join(faults) if faults else f"per forward {c.forwards}", counts


SEEN_WANT = {"input": "bfloat16", "weight": "float8_e4m3fn", "weight_itemsize": 1, "scale": "float32",
             "output": "bfloat16"}


def _check_call_dtypes(ev):
    calls = ev.counters.calls
    bad = [r for r in calls if any(r[k] != v for k, v in SEEN_WANT.items())]
    if not calls:
        return False, "VACUOUS: zero counted calls", {"calls": 0}
    return not bad, f"{len(calls)} calls" + (f"; {len(bad)} off {SEEN_WANT}, first {bad[0]}" if bad else
                                              f" all {SEEN_WANT}"), {"calls": len(calls), "bad": len(bad)}


# ---- check 8: Triton cache census ------------------------------------------------------------------------


def _file_kind(fname):
    for suffix, kind in ((".autotune.json", "autotune"), (".json", "meta")) + tuple((s, "stage") for s in CACHE_STAGES):
        if fname.endswith(suffix):
            return kind, fname[: -len(suffix)]
    return ("launcher", fname) if fname.startswith("hip_utils") and fname.endswith(".so") else ("unknown", fname)


def _count(table, key):
    table[key] = table.get(key, 0) + 1


def _census_stage(census, entry_dir, fname, stem):
    _count(census["stages"], stem)
    if not os.path.exists(os.path.join(entry_dir, stem + ".json")):
        census["orphans"].append(f"{os.path.basename(entry_dir)}/{fname}")


def _census_file(census, entry_dir, fname):
    kind, stem = _file_kind(fname)
    if kind == "stage":
        _census_stage(census, entry_dir, fname, stem)
    elif kind == "meta" and not stem.startswith("__grp__"):
        with open(os.path.join(entry_dir, fname), encoding="utf-8") as f:
            meta = json.load(f)
        _count(census["kernels"], meta["name"])
        census["arch"].add(meta["target"]["arch"])
        if meta["name"] != stem:
            census["unknown"].append(f"{fname}: metadata name {meta['name']!r}")
    elif kind == "autotune":
        _count(census["autotune"], stem)
    elif kind in ("launcher", "unknown"):
        census[kind + "s" if kind == "launcher" else kind].append(fname)


def triton_cache_census(cache_dir):
    """Directory listing plus each compiled entry's <name>.json metadata (its "name" and "target.arch"); nothing
    is executed or loaded. Cannot be known without the device: whether the Hub's bayesian autotuner persists
    winners here, and the cache KEY of a compile (hash of source, options and target); names and arch can."""
    census = {"dir": cache_dir, "entries": 0, "kernels": {}, "autotune": {}, "stages": {}, "arch": set(),
              "launchers": [], "unknown": [], "orphans": []}
    for entry in sorted(os.listdir(cache_dir)):
        entry_dir = os.path.join(cache_dir, entry)
        if not os.path.isdir(entry_dir):
            census["unknown"].append(entry)
            continue
        census["entries"] += 1
        for fname in sorted(os.listdir(entry_dir)):
            _census_file(census, entry_dir, fname)
    census["arch"] = sorted(census["arch"])
    return census


def _cache_faults(t, allowed):
    names = set(t["kernels"]) | set(t["autotune"]) | set(t["stages"])
    faults = [f"forbidden kernels {sorted(names & FORBIDDEN_KERNELS)}"] if names & FORBIDDEN_KERNELS else []
    other = names - FORBIDDEN_KERNELS - {BATCHED_KERNEL} - (allowed & {ACT_QUANT_KERNEL})
    faults += [f"kernels outside the closed set {sorted(other)}"] if other else []
    faults += [f"allowed_extra_kernels {sorted(allowed - {ACT_QUANT_KERNEL})} refused: only {ACT_QUANT_KERNEL} "
               "may be allowed"] if allowed - {ACT_QUANT_KERNEL} else []
    faults += [f"stage files without their json {t['orphans'][:4]}"] if t["orphans"] else []
    return faults + ([f"unknown files {t['unknown'][:4]}"] if t["unknown"] else [])


def _check_cache(ev):
    t = ev.triton_cache
    faults = _cache_faults(t, frozenset(ev.allowed_extra_kernels))
    faults += [f"arch {t['arch']}"] if t["arch"] != [PIN_ARCH] else []
    if BATCHED_KERNEL not in t["kernels"]:
        faults.append(("VACUOUS: empty cache" if not t["entries"] else "batched kernel absent") + f" ({t['dir']})")
    return not faults, "; ".join(faults) or f"kernels {t['kernels']} arch {t['arch']}", \
        {"entries": t["entries"], "batched_entries": t["kernels"].get(BATCHED_KERNEL, 0)}


# ---- check 9: the dequantise warning ---------------------------------------------------------------------


class DequantCapture(logging.Handler):
    """Open BEFORE from_pretrained. warning_once is lru-cached per message for the whole process
    (transformers/utils/logging.py:331-343), so a warning emitted before the capture opened is never re-emitted:
    each plant that should emit it runs in its own process or before any other load."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.hits, self.audible, self.opened, self.closed = [], None, False, False

    @staticmethod
    def _audible():
        lg = logging.getLogger(DEQUANT_LOGGER)
        return lg.isEnabledFor(logging.WARNING) and not lg.disabled

    def emit(self, record):
        if DEQUANT_FRAGMENT in record.getMessage():
            self.hits.append(record.getMessage())

    def __enter__(self):
        self.audible = self._audible()
        logging.getLogger(DEQUANT_LOGGER).addHandler(self)
        self.opened = True
        return self

    def __exit__(self, *exc):
        logging.getLogger(DEQUANT_LOGGER).removeHandler(self)
        self.audible = self.audible and self._audible()  # audible at open AND at close
        self.closed = True
        return False


def _check_warning(ev):
    cap = ev.dequant
    if not all((cap.opened, cap.closed, cap.audible)):
        return False, f"capture cannot vouch: opened {cap.opened} closed {cap.closed} audible {cap.audible}", {}
    return not cap.hits, f"{len(cap.hits)} dequantise warnings" + (f": {cap.hits[0]!r}" if cap.hits else ""), \
        {"hits": len(cap.hits)}


# ---- check 10: dtype census ------------------------------------------------------------------------------


def _census_add(census, name, dtype, numel):
    for suffix in NAMED_EXCEPTIONS:
        if name.endswith(suffix):
            census["named"].setdefault(suffix, []).append([name, dtype])
            return
    census["elements"][dtype] = census["elements"].get(dtype, 0) + numel


def _bf16_faults(model):
    buffers = {n for n, b in model.named_buffers() if _st_dtype(b.dtype) == "I64"}
    return [f"{n} loaded {_st_dtype(t.dtype)}, want BF16" for n, t in model.state_dict().items()
            if _st_dtype(t.dtype) != "BF16" and n not in buffers and not any(e in n for e in BF16_EXEMPT)]


def dtype_census(model):
    """Loaded parameters and persistent buffers (state_dict): elements per safetensors dtype name. Element counts
    are invariant under the load's fusions (per-expert gate/up/down -> gate_up_proj; n-gram shards -> one table),
    so they compare against the header without a name map. Blind spot: a dtype swap between two equal-sized
    tensors; check 3 holds the expert tensors' dtypes individually."""
    census = {"elements": {}, "named": {}}
    for name, t in model.state_dict().items():
        _census_add(census, name, _st_dtype(t.dtype), t.numel())
    return census


def _read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if not 0 < n <= MAX_HEADER:
            raise ValueError(f"{path}: header length {n}")
        return json.loads(f.read(n))


def _shard_files(safetensors_dir):
    index = os.path.join(safetensors_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(set(weight_map.values())), set(weight_map)
    return sorted(n for n in os.listdir(safetensors_dir) if n.endswith(".safetensors")), None


def _header_tensor(census, name, info, skip_prefixes):
    numel = math.prod(info["shape"])
    skip = next((p for p in skip_prefixes if name.startswith(p)), None)
    if skip:
        census["skipped"][skip] = census["skipped"].get(skip, 0) + numel
    else:
        _census_add(census, name, info["dtype"], numel)


def header_census(safetensors_dir, skip_prefixes=()):
    """Header-only read of every shard (8-byte little-endian length + JSON; no tensor byte is read). Tensors
    under `skip_prefixes` (modules the loaded class does not build, argued by the driver) are counted apart."""
    files, listed = _shard_files(safetensors_dir)
    census = {"elements": {}, "named": {}, "skipped": {}, "files": len(files), "tensors": 0, "faults": []}
    names = set()
    for fname in files:
        header = _read_header(os.path.join(safetensors_dir, fname))
        header.pop("__metadata__", None)
        names.update(header)
        for name, info in header.items():
            _header_tensor(census, name, info, skip_prefixes)
    census["tensors"] = len(names)
    if listed is not None and listed != names:
        census["faults"].append(f"index lists {len(listed)} tensors, headers hold {len(names)}")
    return census


def _named_faults(suffix, stored, loaded):
    want_stored, allowed = NAMED_EXCEPTIONS[suffix]
    out = [] if [d for _, d in stored] == [want_stored] else [f"{suffix} stored {stored}, want one {want_stored}"]
    if len(loaded) != 1 or loaded[0][1] not in allowed:
        out.append(f"{suffix} loaded {loaded}, want one of {allowed}")
    return out


def _check_census(ev):
    loaded, header = dtype_census(ev.model), ev.header
    faults = list(header["faults"])
    bf16 = _bf16_faults(ev.model)
    faults += [f"{len(bf16)} non-expert tensors not BF16: {bf16[:3]}"] if bf16 else []
    for suffix in NAMED_EXCEPTIONS:
        faults += _named_faults(suffix, header["named"].get(suffix, []), loaded["named"].get(suffix, []))
    if loaded["elements"] != header["elements"]:
        faults.append(f"elements per dtype loaded {loaded['elements']} != header {header['elements']}")
    total = sum(header["elements"].values())
    if not total:
        faults.append("VACUOUS: zero header elements")
    ngram = [d for _, d in loaded["named"].get("ngram_embedding.weight_scale", [])]
    detail = f"{total} elements over {sorted(header['elements'])}; n-gram scale loaded {ngram} " \
             f"(E6: n-gram golden taken iff BF16); skipped {header['skipped']}"
    return not faults, "; ".join(faults) or detail, {"elements": total, "tensors": header["tensors"]}


# ---- the gate --------------------------------------------------------------------------------------------


def _live_mapping():
    from transformers.integrations import hub_kernels
    return hub_kernels._KERNEL_MODULE_MAPPING  # HK:365


@dataclasses.dataclass(frozen=True)
class Operator:
    experts: tuple  # ((name, FP8Experts module), ...) as the operator driver built them
    quantization_config: object  # the FineGrainedFP8Config they were built from
    expected_batched: int  # batched calls the caller's forward makes (2 per module call)


@dataclasses.dataclass(frozen=True)
class Evidence:
    triton_cache: dict  # triton_cache_census(<the arm's TRITON_CACHE_DIR>) taken after the last forward
    dequant: DequantCapture  # opened before from_pretrained, closed after the last forward
    header: dict = None  # header_census(<checkpoint dir>, skip_prefixes); model mode only
    facts: dict = dataclasses.field(default_factory=device_facts)
    kernel_mapping: dict = dataclasses.field(default_factory=_live_mapping)
    allowed_extra_kernels: frozenset = frozenset()  # a subset of {ACT_QUANT_KERNEL}; anything else refused
    operator: Operator = None


MODEL_ONLY = (7, 10)
CHECKS = ((1, _check_device), (2, _check_dequantize), (3, _check_experts), (4, _check_impl), (5, _check_counts),
          (6, _check_call_dtypes), (7, _check_kernels), (8, _check_cache), (9, _check_warning), (10, _check_census))


@dataclasses.dataclass(frozen=True)
class _Inputs:
    model: object
    counters: Counters
    evidence: Evidence

    def __getattr__(self, name):
        return getattr(self.evidence, name)


def _run(n, fn, inputs):
    if inputs.operator and n in MODEL_ONLY:
        return {"status": NOT_APPLICABLE, "ok": None, "detail": NOT_APPLICABLE, "counts": {}}
    try:
        ok, detail, counts = fn(inputs)
    except Exception as e:  # a check that cannot read its input fails; it never passes by default
        ok, detail, counts = False, f"raised {type(e).__name__}: {e}", {}
    return {"status": "GREEN" if ok else "RED", "ok": bool(ok), "detail": detail, "counts": counts}


def assert_w8a8_path(model, counters, evidence):
    """Checks 1-10 of O3 (model mode) or 1-6, 8, 9 (operator mode: model None, evidence.operator set); returns
    the verdict, raises PathGateError (verdict attached) on any failure."""
    inputs = _Inputs(model, counters, evidence)
    verdict = {n: _run(n, fn, inputs) for n, fn in CHECKS}
    if any(v["ok"] is False for v in verdict.values()):
        raise PathGateError(verdict)
    return verdict


def stamp(verdict):
    """O4(d)'s stamp: canonical JSON (sorted keys, no whitespace, string check numbers) and its sha256."""
    text = json.dumps({str(n): v for n, v in verdict.items()}, sort_keys=True, separators=(",", ":"), default=str)
    return text, hashlib.sha256(text.encode()).hexdigest()
