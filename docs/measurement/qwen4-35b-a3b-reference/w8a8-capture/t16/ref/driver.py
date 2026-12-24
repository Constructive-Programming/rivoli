"""Scoring reference of Qwen4-35B-A3B (owner ruling 2026-12-22): the first-party W8A8 experts with everything outside
them in fp32. The checkpoint's dtype is bf16, so every fixture header says pipeline=fp32.

A thin driver over ../w8a8_model.py (B, hash-pinned): its preflight, hashes, loader, stepper, counters, module census,
tenant guard and text formats are used unchanged. Differences:
  - B loads the model as the checkpoint stores it, and path-gate check 10 holds that load against the shard headers.
    Then to_fp32 casts every bf16 parameter and buffer (bf16 -> fp32 is exact). The e4m3 tensors (routed experts, n-gram
    table), the experts' own fp32 scales and the integer buffers are not touched.
  - The bf16 forms of checks 6 (kernel call dtypes) and 10 (dtype census) must then be RED, and only they; their fp32
    forms here must be green. A run in which check 6 or 10 stays green was not cast, and is refused.
  - One process and one load for every cell of cells.json the arm does not hold yet. A cell is written, by one rename,
    as soon as its own gate and post checks are green, so a later crash does not cost it.

ARM AND RUN. This process writes only its run directory, <arm>.run.<epoch>, and only reads the arm's. The launcher moves
a run's cells (and a fresh arm's Triton cache) into the arm after a clean witness. A run starts on a copy of the arm's
cache. missing() refuses an arm whose cells are not of this driver, this cells.json and this cache's autotune winners.

  through launch.sh. Exit: 0 done, 2 refusal, 3 foreign GTT tenant (the run is void), 5 uncaught exception,
  10 --preflight-only found every cell in the arm.
"""
import argparse, collections, hashlib, importlib.util, os, re, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "w8a8_model.py")
BASE_SHA256 = "1d374d4b5ca58e32af08ab2236efe062a61adcaf40e74fbb7b02c4f975b4d1e0"
OUT = os.path.join(os.path.dirname(HERE), "run-ref")  # never ../run or ../run-fp32
CELLS = os.path.join(HERE, "cells.json")  # make_cells.py build; its sha256 is an argument, stamped as inputs_sha256
COUNTS = {"window": 40, "greedy": 8}
TOKENS = 256  # ids of a window, and the length asked of a greedy cell
STOP_IDS = [248046, 248044]
PROVENANCE = "first-party W8A8 experts, fp32 pipeline, scoring reference (owner ruling 2026-12-22)"
PIPELINE = "fp32"
ARITHMETIC = ("first-party W8A8: e4m3 dynamic activations (amax/448 per 128) x e4m3 weights (128x128 scales), "
              "finegrained-fp8 batched_mm, fp32 in and fp32 out; everything outside the routed experts fp32, cast from "
              "bf16 after the load; n-gram table e4m3, its scale fp32")
# MemAvailable needed. Largest fall any bf16 cell showed: 92.4 GiB (A.load32, the arm that autotuned; 113.7 -> 21.3).
# The cast adds at most 4 bytes for each of the 3,271,923,569 bf16 elements, 12.2 GiB, if no freed bf16 byte is reused.
# Plus the 4 GiB at which B's sampler stops the process: 108.6.
NEED = 109 << 30
WAIVED = {6, 10}
# B measured GTT outside torch over one cell a process; four windows and the tuning left 638 MiB (F32a), and whether 48
# cells add to it is unmeasured. Past B's 1 GiB margin no_tenant voids the run, so the run ends itself before that.
GTT_STOP = 800 << 20


def load_base():
    with open(BASE, "rb") as f:
        text = f.read()
    got = hashlib.sha256(text).hexdigest()
    if got != BASE_SHA256:
        print(f"REFUSED: {BASE} sha256 {got} != pinned {BASE_SHA256}", flush=True)
        sys.exit(2)
    spec = importlib.util.spec_from_file_location("w8a8_model", BASE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["w8a8_model"] = mod  # registered, so the runtime module census sees it
    exec(compile(text, BASE, "exec"), mod.__dict__)  # the bytes that were hashed
    mod.ARITHMETIC, mod.BACKEND = ARITHMETIC, "transformers-rocm-w8a8-fp32"  # header text only
    return mod


B = load_base()


# ---------------------------------------------------------------- the cast and its censuses


def tensors(model):
    """Every parameter and buffer, non-persistent buffers included, tied ones once."""
    yield from model.named_parameters()
    yield from model.named_buffers()


def to_fp32(model):
    """bf16 -> fp32 in place, one tensor at a time. Not model.to(fp32): that would also cast the e4m3 tensors."""
    import torch
    n = 0
    for _, t in tensors(model):
        if t.dtype == torch.bfloat16:
            t.data = t.data.to(torch.float32)
            n += t.numel()
    return n


def census_faults(model, header):
    """Check 10 in its fp32 form: what may be loaded, by name, and the header's element counts with BF16 read as F32."""
    G, faults, kinds = B.G, [], collections.Counter()
    for name, t in tensors(model):
        dtype = G._st_dtype(t.dtype)
        kinds[dtype] += 1
        quantised = (".experts." in name and not name.endswith("_scale_inv")) or name.endswith("ngram_embedding.weight")
        ok = dtype == "F8_E4M3" if quantised else dtype == "F32" or not t.is_floating_point()
        faults += [] if ok else [f"{name} is {dtype}"]
    if not kinds["F8_E4M3"] or not kinds["F32"]:
        faults.append(f"VACUOUS: {dict(kinds)}")
    loaded, want = G.dtype_census(model), collections.Counter()
    for dtype, n in header["elements"].items():
        want["F32" if dtype == "BF16" else dtype] += n
    if loaded["elements"] != dict(want):
        faults.append(f"elements {loaded['elements']} != header with BF16 as F32 {dict(want)}")
    scale = [d for _, d in loaded["named"].get("ngram_embedding.weight_scale", [])]
    if scale != ["F32"]:
        faults.append(f"n-gram scale {scale}")
    return faults, dict(kinds)


class OutputCensus:
    """Forward hooks on every module: the dtypes of the floating tensors each module returns."""

    def __init__(self, model):
        self.seen = collections.defaultdict(set)
        self.hooks = [m.register_forward_hook(self._hook(n)) for n, m in model.named_modules()]

    def _hook(self, name):
        return lambda _m, _args, out: self._walk(name, out)

    def _walk(self, name, out):
        import torch
        if torch.is_tensor(out):
            if out.is_floating_point():
                self.seen[str(out.dtype)].add(name)
        elif isinstance(out, (tuple, list)):
            for x in out:
                self._walk(name, x)
        elif isinstance(out, dict):  # ModelOutput
            for x in out.values():
                self._walk(name, x)

    def close(self):
        for h in self.hooks:
            h.remove()
        return {k: sorted(v) for k, v in self.seen.items()}


def output_faults(seen):
    other = {k: v[:4] for k, v in seen.items() if k != "torch.float32"}
    return ([f"modules returned {other}"] if other else []) + ([] if seen.get("torch.float32") else ["VACUOUS: no output"])


def call_faults(calls):
    """Check 6 in its fp32 form."""
    want = dict(B.G.SEEN_WANT, input="float32", output="float32")
    bad = [r for r in calls if any(r[k] != v for k, v in want.items())]
    return ([] if calls else ["VACUOUS: zero counted calls"]) + ([f"{len(bad)} calls off {want}, first {bad[0]}"] if bad else [])


def tuned_faults(winners):
    """The two kernels that ran were tuned and compiled for an fp32 input. Triton's key ends with the argument dtypes."""
    dtypes = [tuple(v["key"][i] for i in (3, 5)) for v in winners.values()]
    n = dtypes.count(("torch.float32",) * 2)
    return [] if n == 2 else [f"{n} autotune entries for fp32 in and out, want 2: {dtypes}"]


def full_gate(where, model, counters, cap, header):
    """Checks 1-10 of the reviewed gate. 6 and 10 must be red in their bf16 form and green in the fp32 form above."""
    G, cache = B.G, os.environ["TRITON_CACHE_DIR"]
    ev = G.Evidence(triton_cache=G.triton_cache_census(cache), dequant=cap, header=header)
    verdict = {n: G._run(n, fn, G._Inputs(model, counters, ev)) for n, fn in G.CHECKS}
    red = {n for n, v in verdict.items() if v["ok"] is not True}
    if red != WAIVED:
        B.print_verdict(where, verdict)
        B.refuse(f"path gate [{where}]: red {sorted(red)}, want exactly {sorted(WAIVED)}; nothing written")
    census, kinds = census_faults(model, header)
    for n, faults, detail in ((6, call_faults(counters.calls) + tuned_faults(B.GG.autotune_winners(cache)),
                               f"{len(counters.calls)} calls, fp32 in and out"),
                              (10, census, f"tensors by dtype {kinds}")):
        verdict[n] = {"status": "RED" if faults else "GREEN(fp32 form)", "ok": not faults, "counts": {},
                      "detail": "; ".join(faults[:6]) or detail, "bf16_form": verdict[n]}
    B.print_verdict(where, verdict)
    if not all(v["ok"] for v in verdict.values()):
        B.refuse(f"path gate [{where}]: the fp32 forms of checks 6 and 10; nothing written")
    return verdict


# ---------------------------------------------------------------- the run


def winners_sha():
    return B.sha_text(B.canon(B.GG.autotune_winners(os.environ["TRITON_CACHE_DIR"])))


def identity(a, name):
    """What every cell of one arm must share, plus the cell's name. missing() compares all of it."""
    return {"cell": name, "arm": a.arm, "tap": False, "pipeline": PIPELINE, "revision": B.REVISION,
            "driver_sha256": B.sha_file(os.path.abspath(__file__)), "base_driver_sha256": BASE_SHA256,
            "inputs_sha256": a.cells_sha256, "autotune_sha256": winners_sha()}


def check_cells(inputs):
    """cells.json is the 40 windows and 8 prompts, whatever its hash says."""
    faults, kinds = [], collections.Counter()
    for name, c in inputs["cells"].items():
        kinds[c["kind"]] += 1
        form = re.fullmatch(r"w\d\d-[a-z0-9-]+" if c["kind"] == "window" else r"p\d-[a-z0-9-]+", name)
        size = len(c["ids"]) if c["kind"] == "window" else c.get("ngen")
        if not form or size != TOKENS or len(c["ids"]) < 2 or B.sha_text(c["text"]) != c["text_sha256"]:
            faults.append(f"{name}: {c['kind']}, {len(c['ids'])} ids, ngen {c.get('ngen')}")
    if dict(kinds) != COUNTS or inputs["stop_ids"] != STOP_IDS:
        faults.append(f"{dict(kinds)} cells and stop ids {inputs['stop_ids']}, want {COUNTS} and {STOP_IDS}")
    if faults:
        B.refuse(f"{CELLS}: {faults[:4]}")


def order(inputs):
    return sorted(inputs["cells"], key=lambda n: (inputs["cells"][n]["kind"] != "window", n))


def missing(a, inputs):
    """The cells the arm does not hold, in run order. Every held one is re-hashed and must be a cell of THIS run's
    driver, cells.json and winners (the run's cache is a copy of the arm's): else nothing runs."""
    root = os.path.join(a.arm_dir, "cells")
    held = sorted(os.listdir(root))
    strange = [n for n in held if n not in inputs["cells"]]
    if strange:
        B.refuse(f"{root} holds {strange[:4]}, not cells of this cells.json")
    for name in held:
        done, want = os.path.join(root, name), identity(a, name)
        witness, record = (os.path.join(done, n) for n in ("witness.txt", "cell.json"))
        if not all(os.path.isfile(p) and os.path.getsize(p) for p in (witness, record)):
            B.refuse(f"{done} has no witness.txt or no cell.json: not a vouched cell")
        with open(record) as f:
            doc = B.json.load(f)
        other = sorted(k for k in want.keys() | doc["identity"].keys() if doc["identity"].get(k) != want.get(k))
        if other:
            B.refuse(f"mixed arm: {done} was made with another {other}; use a new arm name")
        B.hold({os.path.join(done, n): s for n, s in doc["files"].items()})
    todo = [n for n in order(inputs) if n not in held]
    print(f"arm {a.arm}: {len(held)} cells held and re-hashed, {len(todo)} to run", flush=True)
    return todo


def no_tenant(phases, where):
    """B's guard with its own exit code: a tenant voids the whole run, any other refusal only the cell in hand."""
    try:
        phases.no_tenant(where)
    except SystemExit:
        sys.exit(3)


def write_cell(run_dir, name, ident, files, text, stamp):
    """B.write_cell under this fixture's file names: all into .partial, read back, then one rename."""
    done = B.cell_dir(run_dir, name)
    tmp = done + ".partial"
    os.makedirs(tmp)
    for suffix, (prefix, header, rows) in files.items():
        path = os.path.join(tmp, name + suffix)
        B.write_text(path, prefix, header, rows)
        first, fields, back = B.read_text(path)
        lines = [first] + [k + (" " if k == B.PROMPT_KEY else "=") + v for k, v in fields.items()]
        if lines != header or back != [str(r) for r in rows] or not back:
            B.refuse(f"{path} does not read back to what was written")
    for fname, blob in ((name + ".txt", text), ("stamp.json", stamp)):
        with open(os.path.join(tmp, fname), "wb") as f:
            f.write(blob.encode())
    doc = {"identity": ident, "files": {n: B.sha_file(os.path.join(tmp, n)) for n in sorted(os.listdir(tmp))}}
    with open(os.path.join(tmp, "cell.json"), "w") as f:
        B.json.dump(doc, f, indent=1, sort_keys=True)
    os.rename(tmp, done)
    print(f"wrote {name}: {len(files['.ids'][2])} ids, .nll sha256 {doc['files'][name + '.nll']}", flush=True)


def emit(a, name, cell, model, verdict, evidence, result):
    """One cell's files, in B's own text formats, with the header marked."""
    a.cell = name
    evidence = dict(evidence, identity=identity(a, name), stop=result.get("stop"))
    fields, _ = B.stamps_of(a, cell, model, verdict, evidence, result)
    fields = dict(fields, PROVENANCE=PROVENANCE, base_driver_sha256=BASE_SHA256, run=os.path.basename(a.run_dir))
    if fields["logit_dtype"] != "torch.float32":
        B.refuse(f"logits are {fields['logit_dtype']}")
    # B's stamp text names no pipeline, so it is rebuilt here, and its hash with it
    full = dict(evidence, pipeline=PIPELINE, verdict=verdict, autotune=B.GG.autotune_winners(os.environ["TRITON_CACHE_DIR"]),
                ir=B.GG.ir_stats(os.environ["TRITON_CACHE_DIR"]), argv=sys.argv)
    stamp = B.json.dumps(full, indent=1, sort_keys=True, default=str)
    fields = [("pipeline", PIPELINE)] + list(dict(fields, stamp_sha256=B.sha_text(stamp)).items())
    write_cell(a.run_dir, name, evidence["identity"], B.text_files(cell, name, a.arm, result, fields), cell["text"], stamp)


def run(a, pins, kpins, inputs, manifest, todo, phases):
    phases.under_lock(NEED)
    with phases("hash checkpoint"):
        print(f"checkpoint: {B.hold(B.checkpoint_files(pins))} files equal their pins", flush=True)
    B.heavy(phases)
    G, GG = B.G, B.GG
    header = G.header_census(pins["checkpoint"], B.SKIP_PREFIXES)
    cap = G.DequantCapture()
    with cap, phases("load"):
        model = B.load_model(pins["checkpoint"], B.LOAD_FLAGS["device_map"])
    no_tenant(phases, "after load")
    red = [n for n, v in B.config_gate(model, cap).items() if not v["ok"]]
    stored = G._run(10, G._check_census, G._Inputs(model, None, G.Evidence(triton_cache=None, dequant=cap, header=header)))
    B.print_verdict("as loaded, bf16", {10: stored})
    if red or not stored["ok"]:
        B.refuse(f"path gate [config]: {red}, as-loaded census {stored['status']}; no forward run, nothing written")
    # A computed table (a rotary one, say) that the loader rounded to bf16 would stay rounded after the cast.
    kept = model.state_dict().keys()
    rounded = {n: list(t.shape) for n, t in model.named_buffers() if t.dtype == GG.torch.bfloat16 and n not in kept}
    print(f"bf16 buffers that are not in the checkpoint: {rounded}", flush=True)
    if any(shape and shape != [1] for shape in rounded.values()):
        B.refuse(f"computed tables loaded as bf16: {rounded}; no forward run, nothing written")
    with phases("cast to fp32"):
        print(f"cast {to_fp32(model)} elements bf16 -> fp32", flush=True)
        GG.torch.cuda.empty_cache()
    faults, _ = census_faults(model, header)
    if faults:
        B.refuse(f"fp32 census: {faults[:6]}; no forward run, nothing written")
    no_tenant(phases, "after cast")
    ids = inputs["cells"][todo[0]]["ids"]
    with cap:
        hub = GG.Hub(a.kernel_dir, kpins)
        if hub.identity_faults():
            B.refuse(f"kernel identity: {hub.identity_faults()}")
        census = OutputCensus(model)
        with B.counted() as counters:
            step = B.Stepper(model, counters)
            with phases("probe forward 1 (autotune when the cache is fresh)", 1):
                step(ids[0])
            with phases("probe forward 2", 1):
                step(ids[1])
    seen = census.close()
    print("module outputs: " + ", ".join(f"{len(v)} modules {k}" for k, v in seen.items()), flush=True)
    if output_faults(seen):
        B.refuse(f"module outputs: {output_faults(seen)}; nothing written")
    full_gate("before capture", model, counters, cap, header)
    kernel_modules = B.module_census(a, kpins)
    # Tuning is over. From here the cache may not change: every cell of the arm has the same kernels.
    cache = os.environ["TRITON_CACHE_DIR"]
    tuned = {"files": B.cache_files(cache), "arms": [a.arm], "kinds": sorted(COUNTS)}
    if manifest and manifest["files"] != tuned["files"]:
        B.refuse("the probe forwards changed the arm's Triton cache (a retune); nothing written")
    with open(os.path.join(a.run_dir, "cache-manifest.json.new"), "w") as f:
        B.json.dump(tuned, f, indent=1, sort_keys=True)
    cuda = GG.torch.cuda
    for i, name in enumerate(todo):
        a.cell, cell = name, inputs["cells"][name]
        with cap:
            result, counters, _ = B.capture(a, cell, model, inputs["stop_ids"], phases)
        verdict = full_gate(f"after {name}", model, counters, cap, header)
        left = B.P.check_empty_cache(os.environ, B.P.HUB_CACHE_VARS)
        if left:
            B.refuse("hub cache after the capture: " + "; ".join(left))
        if B.module_census(a, kpins) != kernel_modules:
            B.refuse("the kernel module set changed during the capture")
        if B.cache_files(cache) != tuned["files"]:
            B.refuse(f"the Triton cache changed during {name}")
        no_tenant(phases, "before write")
        peaks = dict(phases.peaks(), device_allocated=cuda.max_memory_allocated(), device_reserved=cuda.max_memory_reserved())
        evidence = {"device": dict(G.device_facts(), name=cuda.get_device_name(0)), "cache_origin": tuned["arms"],
                    "kernel_modules": kernel_modules, "header_census": header, "timing": phases.rows, "peaks": peaks,
                    "as_loaded_census": stored, "module_outputs": {k: len(v) for k, v in seen.items()}}
        emit(a, name, cell, model, verdict, evidence, result)
        print(f"CELL {i + 1} of {len(todo)} {name}", flush=True)
        if phases.excess > GTT_STOP and i + 1 < len(todo):
            B.refuse(f"{phases.excess >> 20} MiB of GTT outside torch, near the {B.GTT_MARGIN >> 20} MiB that void a run; "
                     "stopped with every finished cell written, run again for the rest")
    print(f"PEAKS {B.canon(peaks)}", flush=True)
    print(f"REFERENCE COMPLETE {len(todo)} cells written, arm {a.arm}", flush=True)


# ---------------------------------------------------------------- deviceless self-check


def self_test(a, phases):
    """CPU, no kernel: the first-party modeling code on the pinned tiny checkpoint. Without a device its experts load
    dequantised (bf16), so they are put back to e4m3 for the census only. Every check is shown red once."""
    import torch
    B.heavy(phases)
    tiny = os.path.join(B.HERE, "tiny-fp8")
    B.hold({os.path.join(tiny, n): s for n, s in B.PINS["plant"].items()})
    model = B.load_model(tiny, {"": "cpu"})

    def forward(model):
        census, step = OutputCensus(model), B.Stepper(model)
        rows = [step(t) for t in (3, 5, 8)]
        return rows, census.close(), step.logit_dtype
    low, seen, dtype = forward(model)
    assert dtype == "torch.bfloat16" and output_faults(seen), "the bf16 model must redden the output census"
    table = next(p for n, p in model.named_parameters() if n.endswith("ngram_embedding.weight"))
    assert table.dtype == torch.float8_e4m3fn
    before = {n: t.clone() for n, t in tensors(model)}
    assert to_fp32(model) > 0 and to_fp32(model) == 0
    assert all(torch.equal(t.float(), before[n].float()) for n, t in tensors(model)), "the cast must be exact"
    assert table.dtype == torch.float8_e4m3fn, "the n-gram table must stay quantised"
    high, seen, dtype = forward(model)
    assert dtype == "torch.float32" and not output_faults(seen), output_faults(seen)
    gap = max((x - y).abs().max().item() for x, y in zip(low, high))
    assert 0 < gap < 1, gap
    print(f"tiny model: {len(seen['torch.float32'])} modules return fp32 only; largest logit change {gap:.4f}")

    for n, p in model.named_parameters():
        if ".experts." in n:
            p.data = p.data.to(torch.float8_e4m3fn)
    loaded = B.G.dtype_census(model)["elements"]
    bf16 = 1000  # any split: the header form folds BF16 into F32
    header = {"elements": dict(loaded, F32=loaded["F32"] - bf16, BF16=bf16)}
    assert census_faults(model, header)[0] == [], census_faults(model, header)[0]
    for victim, dtype in (("lm_head.weight", torch.bfloat16), ("experts.down_proj", torch.float32),
                          ("ngram_embedding.weight", torch.float32), ("ngram_embedding.weight_scale", torch.bfloat16)):
        p = next(p for n, p in model.named_parameters() if n.endswith(victim))
        keep, p.data = p.data, p.data.to(dtype)
        assert census_faults(model, header)[0], f"{victim} as {dtype} must redden"
        p.data = keep
    assert not census_faults(model, header)[0]

    call = dict(B.G.SEEN_WANT, input="float32", output="float32")
    assert not call_faults([call]) and call_faults([]) and call_faults([call, dict(call, output="bfloat16")])
    fp, bf = ({"key": [1, 2, 8, d, "torch.float8_e4m3fn", d]} for d in ("torch.float32", "torch.bfloat16"))
    assert not tuned_faults({1: fp, 2: fp, 3: bf, 4: bf}) and tuned_faults({3: bf, 4: bf})

    ids = [(7 * i + 3) % 509 for i in range(24)]
    cell = {"ids": ids, "text": "tiny", "text_sha256": B.sha_text("tiny"), "source": "selftest", "kind": "window"}
    step = B.Stepper(model.eval())
    for n, p in model.named_parameters():  # eager experts again
        if ".experts." in n:
            p.data = p.data.float()
    result = dict(B.run_window(step, ids), logit_dtype=step.logit_dtype)
    evidence = {"device": {}, "cache_origin": [a.arm]}
    emit(a, "w01-tiny", cell, model, {1: {"status": "GREEN"}}, evidence, result)
    for x, n in ((".ids", 24), (".nll", 23), (".top2", 23)):
        path = os.path.join(a.run_dir, "cells/w01-tiny", f"w01-tiny{x}")
        first, fields, rows = B.read_text(path)
        assert fields["pipeline"] == "fp32" and fields["PROVENANCE"] == PROVENANCE and len(rows) == n, (x, fields)
        assert "bf16;" not in fields["expert_arithmetic"] and fields["logit_dtype"] == "torch.float32"
        print(first)
    try:
        emit(a, "w02-tiny", cell, model, {1: {"status": "GREEN"}}, evidence, dict(result, logit_dtype="torch.bfloat16"))
    except SystemExit as e:
        assert e.code == 2 and not os.path.exists(os.path.join(a.run_dir, "cells/w02-tiny"))
    else:
        raise AssertionError("a bf16 logit must be refused")
    B.shutil.rmtree(os.path.join(a.run_dir, "cells/w01-tiny"))
    dry_run(a, tiny)
    print("SELF-TEST GREEN", flush=True)


def dry_run(a, tiny):
    """run() end to end on the CPU through ../selftest.py's stand-ins (zero kernel, device facts, module census): wiring,
    never arithmetic. Then once per defect, each of which must be refused with nothing written; then a run that dies at
    its last cell, the arm it leaves, and that arm resumed and mixed."""
    sys.path.insert(0, B.HERE)
    import selftest as S  # its `w8a8_model` is B, registered above
    idle = lambda: (20 << 20, 120 << 30)  # an idle box: no result may depend on the live one
    ids = [(7 * i + 3) % 509 for i in range(24)]
    cell = {"ids": ids, "text": "tiny", "text_sha256": B.sha_text("tiny"), "source": "selftest", "kind": "window"}
    names = ["w01-a", "w02-b", "p1-c"]
    inputs = {"stop_ids": [1], "cells": {"p1-c": dict(cell, kind="greedy", ngen=5), "w02-b": dict(cell), "w01-a": dict(cell)}}
    pins = dict(B.PINS, checkpoint=tiny, files=B.PINS["plant"], shards=None)
    winners, cells = B.GG.autotune_winners, os.path.join(a.run_dir, "cells")
    key = lambda d: {"key": [1, 2, 8, d, "torch.float8_e4m3fn", d], "configs_timings": []}
    cast, gate, real_identity = to_fp32, B.capture, identity
    captured = []

    def one(plant, manifest=None, todo=names):
        S.fp8_on_cpu.cache_clear()
        captured.clear()
        B.sensors = idle
        B.GG.autotune_winners = lambda _: {i: key("torch.bfloat16" if plant == "bf16 kernel" else "torch.float32") for i in "ab"}
        globals()["to_fp32"] = {"no cast": lambda m: 0, "one left": one_left}.get(plant, cast)
        B.capture = capture_with(plant)
        with S.dry():
            stand_in = B.load_model
            B.load_model = stand_in if plant == "rounded table" else lambda *x: tables_fp32(stand_in(*x))
            return S.outcome(run, a, pins, {}, inputs, manifest or {}, todo, B.Phases())

    def capture_with(plant):
        def capture(*x):
            captured.append(x[0].cell)
            out = gate(*x)
            if plant == "bf16 call":
                out[1].calls[0]["input"] = "bfloat16"
            if len(captured) == 3 and plant == "crash":
                raise S.Reached("the planted crash")
            if len(captured) == 2 and plant == "tenant":
                B.sensors = lambda: (20 << 30, 120 << 30)
            if len(captured) == 2 and plant == "own growth":
                B.sensors = lambda: (900 << 20, 120 << 30)
            if len(captured) == 2 and plant == "retune":
                cache = os.environ["TRITON_CACHE_DIR"]
                with open(os.path.join(cache, min(B.cache_files(cache))), "ab") as f:
                    f.write(b"\n")
            return out
        return capture

    def tables_fp32(m):  # the stand-in loader casts whole modules to bf16; the real one is judged in run()
        for n, t in m.named_buffers():
            if n.endswith("inv_freq"):
                t.data = t.data.float()
        return m

    def one_left(m):
        n = cast(m)
        p = m.get_parameter("lm_head.weight")
        p.data = p.data.to(B.GG.torch.bfloat16)
        return n

    def clear():
        B.shutil.rmtree(cells)
        os.makedirs(cells)

    for plant, fragment in (("rounded table", "computed tables loaded as bf16"), ("no cast", "fp32 census"), ("one left", "lm_head.weight is BF16"),
                            ("bf16 kernel", "autotune entries for fp32"), ("bf16 call", "fp32 forms of checks 6")):
        code, out = one(plant)
        assert code == 2 and fragment in out and not os.listdir(cells), (plant, code, out[-1500:])
        print(f"planted {plant!r}: refused, nothing written")

    code, out = one("tenant")
    assert code == 3 and "foreign GTT tenant" in out and os.listdir(cells) == ["w01-a"], (code, out[-1500:])
    print("planted 'tenant' at cell 2: exit 3, which the launcher answers by keeping nothing of the run")
    clear()

    code, out = one("own growth")
    assert code == 2 and "near the 1024 MiB" in out and sorted(os.listdir(cells)) == ["w01-a", "w02-b"], (code, out[-1500:])
    print("planted 'own growth' at cell 2: stopped, cells 1 and 2 are written")
    clear()

    code, out = one("crash")
    assert str(code).startswith("reached") and sorted(os.listdir(cells)) == ["w01-a", "w02-b"], (code, out[-3000:])
    for w in ("w01-a", "w02-b"):
        for x, n in ((".ids", 24), (".nll", 23), (".top2", 23)):
            _, fields, rows = B.read_text(os.path.join(cells, w, w + x))
            assert fields["pipeline"] == "fp32" and fields["PROVENANCE"] == PROVENANCE and len(rows) == n, fields
            assert "RED" not in fields["path_gate"] and (x != ".ids" or fields["prompt-ids"].split() == [str(i) for i in ids])
        with open(os.path.join(cells, w, "stamp.json"), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == fields["stamp_sha256"]
    print("planted 'crash' at cell 3: cells 1 and 2 are written, headers and stamps hold")

    B.shutil.rmtree(a.arm_dir, ignore_errors=True)  # the launcher's merge, which launch.sh selftest tests itself
    held = os.path.join(a.arm_dir, "cells")
    B.shutil.copytree(cells, held)
    with open(os.path.join(a.run_dir, "cache-manifest.json.new")) as f:
        manifest = B.json.load(f)
    clear()

    def mixed(fragment, undo=lambda: None):
        code, out = S.outcome(missing, a, inputs)
        assert code == 2 and fragment in out, (fragment, code, out)
        undo()
        print(f"planted mix: refused, {fragment}")
    mixed("not a vouched cell")
    for w in ("w01-a", "w02-b"):
        with open(os.path.join(held, w, "witness.txt"), "w") as f:
            f.write("witness CLEAN\n")
    assert missing(a, inputs) == ["p1-c"]

    keep, a.cells_sha256 = a.cells_sha256, "another cells.json"
    mixed("another ['inputs_sha256']")
    a.cells_sha256 = keep
    globals()["identity"] = lambda a, name: dict(real_identity(a, name), driver_sha256="another driver")
    mixed("another ['driver_sha256']")
    globals()["identity"] = real_identity
    same, B.GG.autotune_winners = B.GG.autotune_winners, lambda _: {"a": key("torch.float32")}
    mixed("another ['autotune_sha256']")
    B.GG.autotune_winners = same
    nll = os.path.join(held, "w02-b", "w02-b.nll")
    with open(nll, "ab") as f:
        f.write(b"0.5\n")
    mixed("pinned hash", lambda: os.truncate(nll, os.path.getsize(nll) - 4))
    os.makedirs(os.path.join(held, "w99-z"))
    mixed("not cells of this cells.json", lambda: os.rmdir(os.path.join(held, "w99-z")))

    todo = missing(a, inputs)
    code, out = one(None, dict(manifest, files={}), todo)
    assert code == 2 and "(a retune)" in out and not os.listdir(cells), (code, out[-1500:])
    code, out = one(None, manifest, todo)
    assert code is None and captured == ["p1-c"] == os.listdir(cells) and "REFERENCE COMPLETE 1 cells" in out, (code, out[-3000:])
    _, fields, rows = B.read_text(os.path.join(cells, "p1-c", "p1-c.ids"))
    assert len(rows) == 5 and fields["requested_tokens"] == "5" and fields["stop_position"] == "none", fields
    print("second run: only the missing cell ran, on the arm's cache; a retuned cache is refused")
    clear()
    code, out = one("retune")
    assert code == 2 and "cache changed during w02-b" in out and os.listdir(cells) == ["w01-a"], (code, out[-1500:])
    print("planted 'retune' at cell 2: refused, cell 1 stays")
    clear()

    good = {"stop_ids": STOP_IDS, "cells": {f"w{i:02}-g": dict(cell, ids=[5] * TOKENS) for i in range(1, 41)}
            | {f"p{i}-t": dict(cell, kind="greedy", ngen=TOKENS) for i in range(1, 9)}}
    check_cells(good)
    short = dict(good, cells=dict(good["cells"], **{"w07-g": dict(cell, ids=[5] * 255)}))
    few = dict(good, cells={k: v for k, v in good["cells"].items() if k != "p8-t"})
    for bad, fragment in ((short, "w07-g: window, 255 ids"), (few, "'greedy': 7")):
        code, out = S.outcome(check_cells, bad)
        assert code == 2 and fragment in out, (code, out)
        print(f"planted cells.json: refused, {fragment}")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--kernel-dir", "--list", "--run-dir", "--lock", "--arm", "--arm-dir", "--cells-sha256"):
        ap.add_argument(k, required=True)
    ap.add_argument("--preflight-only", action="store_true", help="deviceless: every check before torch, then exit")
    ap.add_argument("--self-test", action="store_true", help="deviceless: the driver's own checks on the tiny model")
    a = ap.parse_args()
    a.tap = False
    if os.path.dirname(os.path.realpath(a.run_dir)) != OUT:
        B.refuse(f"--run-dir {a.run_dir} is not directly under {OUT}")
    phases = B.Phases()
    B.import_reviewed()
    if a.self_test:
        a.cell, a.arm_dir = "none", os.path.join(a.run_dir, "arm")  # inside the sandbox's one writable root
        B.preflight(a, {"cells": {"none": {"kind": "window"}}}, phases)
        return self_test(a, phases)
    if os.path.realpath(a.arm_dir) != os.path.join(OUT, a.arm):
        B.refuse(f"--arm-dir {a.arm_dir} is not {os.path.join(OUT, a.arm)}")
    B.hold({CELLS: a.cells_sha256})
    with open(CELLS) as f:
        inputs = B.json.load(f)
    check_cells(inputs)
    a.cell = order(inputs)[0]
    kpins, manifest = B.preflight(a, inputs, phases)
    todo = missing(a, inputs)
    if not todo:
        print(f"REFERENCE COMPLETE: arm {a.arm} holds every cell", flush=True)
        sys.exit(B.EXIT_COMPLETE if a.preflight_only else 0)
    if a.preflight_only:
        with phases("hash checkpoint"):
            print(f"checkpoint: {B.hold(B.checkpoint_files(B.PINS))} files equal their pins", flush=True)
        B.GG.preflight_only()
    run(a, B.PINS, kpins, inputs, manifest, todo, phases)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        print("UNCAUGHT EXCEPTION: exit 5 (not a verdict, not a refusal)", flush=True)
        sys.exit(5)
