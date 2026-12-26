"""First-party full-model reference of GLM-5.3-Flash: transformers' own glm5_next text model over the real checkpoint,
every FP8 module through the pinned Hub kernel, everything else in fp32, one layer in memory at a time.

layer_major.py holds the model; this file holds the runs and what they are held to. The rules, the text formats, the
kernel counters, the consent preflight and the fp32 cast are the Qwen4-35B-A3B reference's own files, imported by hash.

  windows  the 40 shared texts, teacher-forced, each whole: .ids (argmax), .nll, .top2
  greedy   replies the ENGINE generated (its --dump-ids files): prompt + reply scored in one pass. Row i of .ids and .top2
           is the reference's choice after the engine's first i ids, so up to the first difference it is what the
           reference's own greedy run would give. A reply shorter than NGEN also gets the choice after its last id: a
           stop id goes to the header field `stop`, any other id is one more row, so that an early end shows as a split.
  tap      one short text: every operator of the first layers, the residual streams, routing and selection of all layers

DEVIATIONS from the first party, each bounded: fp32 pipeline (the Qwen4 rule; the cast is exact and checked); one pass
over the sequence without a cache (the anchor's `path` floor); layer-major order (selftest.py, bitwise).

Through launch.sh. Exit: 0 done, 2 refusal, 5 uncaught."""
import argparse, collections, contextlib, glob, hashlib, inspect, json, os, sys, sysconfig, time, types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # -I leaves the script's directory out
REPO = "/home/rhansen/orca/workspaces/rivoli/noddy"
QWEN = f"{REPO}/docs/measurement/qwen4-35b-a3b-reference/w8a8-capture/t16"
ORACLES = f"{REPO}/crates/oracles/tests"
CHECKPOINT = "/var/db/rivoli/glm-5.3-flash"
MODEL, REVISION = "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
LOCK_SHA256 = "717380b86b49ef5194f308565717074ffe90f33f880452f185b1164f9673417a"
STACK = {"torch": "2.14.1+rocm7.2", "triton-rocm": "3.8.0", "transformers": "5.26.0"}
SHARDS = (f"{REPO}/docs/measurement/glm53-flash-reference/shard-headers.tsv",
          "b056c871db805211005c1c750425c8b99e49d0647da557a7e2463a1eb3ecb3e8")
FILES = {"config.json": "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
         "generation_config.json": "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
         "tokenizer.json": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
         "model.safetensors.index.json": "3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05"}
# The Qwen4 reference's flags. device_map and batched_mm are what put the FP8 modules on the Hub kernel.
LOAD_FLAGS = dict(device_map={"": 0}, use_kernels=False, experts_implementation="batched_mm",
                  attn_implementation="eager", local_files_only=True)
DEVICE = "cuda:0"
SWIGLU_LIMIT, BLOCK = 10.0, [128, 128]
EXECUTION = "layer-major use_cache=False, each sequence whole in one forward per layer, batch 1"
ARITHMETIC = ("first-party W8A8: e4m3 dynamic activations (amax/448 per 128) x e4m3 weights (128x128 scales), "
              "finegrained-fp8 batched_mm for the routed experts and matmul_2d for the FP8 linears, fp32 in and fp32 out; "
              "everything else fp32, cast from bf16 after the load")
PROVENANCE = "first-party W8A8, fp32 pipeline, layer-major scoring reference"
WINDOWS, NGEN = 40, 256
TAP_TEXT, TAP_TOKENS, TAP_FULL = "w01-narrative", 35, 5  # 8 whole groups and a tail of 3; layer 4 is the first KDA with experts
TAP_ALWAYS = ("layer_out", "attn.out", "mlp.out", "router.ids", "router.weights", "indexer.selected")
KERNELS = {"w8a8_block_dynamic_fp8_matmul_batched_kernel", "w8a8_block_dynamic_fp8_matmul_kernel"}
# The batched kernel's tuner times 12 launch configurations again for every distinct row count S, some 12 minutes each, and
# the texts have hundreds. S is not in the compiled code and the configurations differ in loop scheduling alone, so one of
# the kernel's own 12 is used for all. That it does not choose the bits is measured: `tap` once with each of two of them.
BATCHED, LAUNCH = "w8a8_block_dynamic_fp8_matmul_batched_kernel", "4x2"
# MemAvailable a run needs: one layer (7.3 GB) and its conversion copies, embedding or head in fp32 (2.5 GB), the runtime
# and B's 4 GiB floor come to about 30; UNMEASURED until the first tap run prints PEAKS, hence the spare.
NEED = 48 << 30

Cell = collections.namedtuple("Cell", "name kind ids text source prompt engine_sha256")  # prompt: ids before the reply


def pinned_module(name, path, sha256):
    """Import `path` from the very bytes that were hashed."""
    with open(path, "rb") as f:
        text = f.read()
    got = hashlib.sha256(text).hexdigest()
    if got != sha256:
        print(f"REFUSED: {path} sha256 {got} != pinned {sha256}", flush=True)
        sys.exit(2)
    module = types.ModuleType(name)
    module.__file__ = path
    sys.modules[name] = module
    exec(compile(text, path, "exec"), module.__dict__)
    return module


D = pinned_module("qwen4_reference", f"{QWEN}/ref/driver.py",
                  "6fe0f1da6ecf19b414ccafefe2b25f947be3029fbfd4fc9eedcbfc878efcca9a")
B = D.B
B.MODEL, B.REVISION, B.STACK, B.LOCK_SHA256 = MODEL, REVISION, STACK, LOCK_SHA256  # header text and the lock it checks
CONTAINER = pinned_module("glm_anchor_lib", f"{ORACLES}/glm_anchor_lib.py",
                          "2b2071e84b4a367626a6e353e71137f7a429b69f53fbd4b4cc4fa4e8ffdbcf59")
CONTAINER.MAGIC = b"RIVG5GLD"


# ---------------------------------------------------------------- what is scored


def stop_ids():
    with open(os.path.join(CHECKPOINT, "generation_config.json"), encoding="utf-8") as f:
        return set(json.load(f)["eos_token_id"])


def window_cells():
    """Each text whole, no prefix, as the engine's --ppl tokenises it. At 200 to 256 GLM tokens none needs a crop."""
    from tokenizers import Tokenizer
    tokenizer, cells = Tokenizer.from_file(os.path.join(CHECKPOINT, "tokenizer.json")), []
    tokenizer.encode_special_tokens = True  # a marker inside a text is text
    for path in sorted(glob.glob(f"{REPO}/tests/qwen-parity/w??-*.txt")):
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(ids, skip_special_tokens=False) != text or not 2 <= len(ids) <= NGEN:
            B.refuse(f"{path}: {len(ids)} ids, or they do not decode to the text")
        cells.append(Cell(os.path.basename(path).removesuffix(".txt"), "window", ids, text, path, 0, ""))
    if len(cells) != WINDOWS:
        B.refuse(f"{len(cells)} texts, want {WINDOWS}")
    return cells


def greedy_cell(path):
    """An engine --dump-ids file: its prompt ids and the ids it generated."""
    first, fields, rows = B.read_text(path)
    prompt, reply = [int(t) for t in fields[B.PROMPT_KEY].split()], [int(r) for r in rows]
    if not first.startswith("rivoli-ids v1 ") or f"tokens={len(reply)}" not in first.split() or not 0 < len(reply) <= NGEN:
        B.refuse(f"{path}: not an engine reply of 1 to {NGEN} ids: {first!r}, {len(reply)} rows")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return Cell(os.path.basename(path).removesuffix(".ids"), "greedy", prompt + reply, text, path, len(prompt), B.sha_file(path))


def cells_of(a):
    if a.mode == "greedy":
        cells = [greedy_cell(p) for p in sorted(glob.glob(os.path.join(a.engine_ids, "*.ids")))]
        return cells or B.refuse(f"no .ids file in {a.engine_ids}")
    cells = window_cells()
    if a.mode == "tap":
        cell = next(c for c in cells if c.name == TAP_TEXT)
        return [cell._replace(name=f"tap-{TAP_TEXT}", ids=cell.ids[:TAP_TOKENS])]
    return cells


def score(cell, logits, stops):
    """The rows of one cell from its logits; see the module text."""
    rows = range(max(cell.prompt - 1, 0), len(cell.ids))
    tops = [B.pick(logits[i]) for i in rows]
    nll = [B.nll_of(logits[i], cell.ids[i + 1]) for i in rows[:-1]]
    if cell.kind == "window":
        return dict(B.scored(tops, nll), stop=None)
    last, stop, reply = tops.pop(), None, len(cell.ids) - cell.prompt
    if reply < NGEN and last[0] in stops:
        stop = {"position": reply, "id": last[0], "nll": B.nll_of(logits[-1], last[0]), "top2": last}
    elif reply < NGEN:
        tops.append(last)
        nll.append(B.nll_of(logits[-1], last[0]))
    return dict(B.scored(tops, nll), stop=stop)


def cell_fields(cell, result):
    count = f"{result['zero_margin']} of {len(result['ids'])}; the smaller id is id1 and argmax"
    fields = [("corpus", f"{cell.source} sha256={B.sha_text(cell.text)} tokens={len(cell.ids)}"), ("zero_margin_positions", count)]
    if cell.kind == "greedy":
        stop = result["stop"]
        fields += [("engine_ids_sha256", cell.engine_sha256), ("requested_tokens", NGEN),
                   ("scored", "teacher-forced on the engine's ids: row i is the reference's choice after i of them"),
                   ("stop", B.canon(stop) if stop else "none: the reference does not end the reply where the engine did")]
    return fields


def write(run_dir, cell, result, fields, stamp):
    shown = {"kind": cell.kind, "ids": cell.ids[:cell.prompt] if cell.kind == "greedy" else cell.ids}
    files = B.text_files(shown, cell.name, os.path.basename(run_dir), result, fields + cell_fields(cell, result))
    D.write_cell(run_dir, cell.name, {"cell": cell.name, "driver_sha256": own_hashes()["driver.py"]}, files, cell.text, stamp)


def own_hashes():
    return {n: B.sha_file(os.path.join(HERE, n)) for n in ("driver.py", "layer_major.py")}


# ---------------------------------------------------------------- the tap


def tapped_run(model, part, ids, device):
    """(records, logits) of one sequence, tapped by the anchor's own profile hook. With a cache, like the anchor's prefill:
    the KDA state is a tap, and without a cache the first party does not return it."""
    import layer_major as LM
    taps_file = pinned_module("glm53_flash_anchor_taps", f"{ORACLES}/glm53_flash_anchor_taps.py",
                              "4f9fb16f8dd91f8cabfdca5215eab9d37ac8ad11e10e96501f46636c02da861f")
    with taps_file.tapped(model, inspect.getfile(LM.glm)) as taps:
        # FP8Experts is not in the model's file, where the profile hook looks.
        hooks = [m.register_forward_hook(lambda _m, _args, out: taps.put("moe.routed", out))
                 for n, m in model.named_modules() if type(m).__name__ == "FP8Experts"]
        logits, = LM.run(model, part, [ids], device, cached=True)
    for hook in hooks:
        hook.remove()
    taps.put("logits", logits)

    def kept(name):
        layer, family = taps_file.split_name(name)
        return layer is None or layer < TAP_FULL or family in TAP_ALWAYS
    return {n: t.cpu() for n, t in taps.ordered() if kept(n)}, logits


def write_tap(path, meta, records):
    capture = CONTAINER.Capture()
    for name, t in records.items():
        if t.is_floating_point():
            capture.add(name, t)
        else:  # the container keeps integers flat; the shape follows from the token count
            capture.add_ints(name, t.flatten().tolist())
    size = CONTAINER.write_golden(path, meta, capture)
    if len(CONTAINER.read_golden(path)[1]) != len(records) or not records:
        B.refuse(f"{path} does not read back")
    print(f"wrote {path}: {len(records)} tensors, {size} bytes, sha256 {B.sha_file(path)}", flush=True)


# ---------------------------------------------------------------- what a device run is held to


def check_config(model):
    """The settings the arithmetic hangs on, read where the forward reads them."""
    import layer_major as LM
    text, quant = model.config.text_config, model.config.quantization_config
    experts = [m for m in model.modules() if type(m).__name__ == "FP8Experts"]
    linears = [m for n, m in model.named_modules() if type(m).__name__ == "FP8Linear"]
    seen = {"dequantize": quant.dequantize, "attention": text._attn_implementation, "experts": text._experts_implementation,
            "use_kernels": model.use_kernels, "limit": {m.limit for m in experts},
            "block": {tuple(m.block_size) for m in experts + linears},
            "scheme": {m.activation_scheme for m in experts + linears}}
    want = {"dequantize": False, "attention": "eager", "experts": "batched_mm", "use_kernels": False,
            "limit": {SWIGLU_LIMIT}, "block": {tuple(BLOCK)}, "scheme": {"dynamic"}}
    LM.demand(seen == want and experts and linears, f"configuration {seen}, want {want}")
    return len(experts), len(linears)


def check_device():
    from transformers.integrations.deepgemm import is_deepgemm_loadable
    facts = B.G.device_facts()
    good = (facts["hip"] and facts["device_count"] == 1 and str(facts["arch"]).startswith(B.G.PIN_ARCH)
            and tuple(facts["capability"]) >= B.G.MIN_CAPABILITY and not is_deepgemm_loadable())
    if not good:
        B.refuse(f"device facts {facts}, or DeepGEMM is loadable")
    return facts


def check_hub(a, kpins):
    """The handle transformers' own loader returns points at the pinned files."""
    hub = B.GG.Hub(a.kernel_dir, kpins)
    rel = "build/torch-rocm/matmul.py"
    where = os.path.realpath(hub.handle.matmul.__code__.co_filename)
    faults = hub.identity_faults()
    if where != os.path.realpath(os.path.join(a.kernel_dir, rel)) or B.sha_file(where) != kpins[rel][0]:
        faults.append(f"matmul_2d comes from {where}")
    if faults:
        B.refuse(f"kernel identity: {faults}")


def fix_launch(choice):
    """The batched kernel runs `<warps>x<stages>`, one of its own launch configurations, without timing the others."""
    warps, stages = map(int, choice.split("x"))
    tuners = {id(v): v for m in list(sys.modules.values()) if (v := vars(m).get(BATCHED)) is not None}
    if len(tuners) != 1:
        B.refuse(f"{len(tuners)} objects named {BATCHED}, want 1")
    tuner, = tuners.values()
    chosen = [c for c in tuner.configs if (c.num_warps, c.num_stages) == (warps, stages)]
    if len(tuner.configs) != 12 or len(chosen) != 1 or chosen[0].kwargs or tuner.cache:
        B.refuse(f"launch {choice}: {len(chosen)} of the kernel's {len(tuner.configs)} configurations, want 1 of 12")
    tuner.configs = chosen
    return f"{BATCHED} {chosen[0]}"


def check_calls(tally, layer, sequences):
    """Every FP8 module of the layer reached the kernel once per sequence, on the per-128-block route."""
    kinds = collections.Counter(type(m).__name__ for m in layer.modules())
    want = {"batched": 2 * kinds["FP8Experts"] * sequences, "matmul_2d": kinds["FP8Linear"] * sequences,
            "grouped": 0, "tensor_wide": 0, "non_fp32_scale": 0}
    seen = {k: tally[k] for k in want}
    if seen != want or not any(want.values()) and kinds["Glm5NextTextMoE"]:
        B.refuse(f"kernel calls {seen}, want {want}")


def check_cache():
    """Only the two block kernels were compiled, for this GPU."""
    t = B.G.triton_cache_census(os.environ["TRITON_CACHE_DIR"])
    names = set(t["kernels"]) | set(t["autotune"]) | set(t["stages"])
    if not names or names - KERNELS or t["unknown"] or t["orphans"] or t["arch"] != [B.G.PIN_ARCH]:
        B.refuse(f"Triton cache: kernels {sorted(names)}, want {sorted(KERNELS)}; {t['unknown'][:3]} {t['orphans'][:3]} {t['arch']}")
    return t["kernels"]


def check_modules(a, kpins):
    """Every module file loaded is of the standard library, the environment, the reviewed files or the pinned kernel."""
    from importlib import metadata
    modules, paths = dict(sys.modules), sysconfig.get_paths()
    reviewed = [B.W8, QWEN, f"{REPO}/crates/oracles/tests"]  # each file in them this process loads is imported by hash
    roots = {"stdlib": sorted({paths[k] for k in ("stdlib", "platstdlib")}) + reviewed,
             "site": sorted({paths[k] for k in ("purelib", "platlib")}), "driver": HERE, "kernel": a.kernel_dir,
             "cache": os.environ["TRITON_CACHE_DIR"], "run": a.run_dir}
    shim = B.GG.shim_facts(modules["triton.backends.amd.driver"], metadata.distribution("triton-rocm"))
    faults, _ = B.GG.census(modules, roots, kpins, shim)
    faults += B.P.check_empty_cache(os.environ, B.P.HUB_CACHE_VARS)
    if faults:
        B.refuse(f"module census or hub cache: {faults[:4]}")
    return len(modules)


# ---------------------------------------------------------------- the runs


def checkpoint_files():
    table, sha256 = SHARDS
    B.hold({table: sha256})
    with open(table, encoding="utf-8") as f:
        rows = [ln.rstrip("\n").split("\t") for ln in f if ln.startswith("model-")]
    files = dict(FILES, **{r[0]: r[6] for r in rows})
    have = {n for n in os.listdir(CHECKPOINT) if n.endswith(".safetensors")}
    if have != {r[0] for r in rows} or not have:
        B.refuse("the shards on disk are not the pinned table's")
    return {os.path.join(CHECKPOINT, n): s for n, s in files.items()}


def file_marks(paths):
    return {p: [s.st_size, s.st_mtime_ns, s.st_ino] for p, s in ((p, os.stat(p)) for p in sorted(paths))}


def preflight(a, phases):
    """Everything that needs no device. The step before the lock also hashes the checkpoint (328 GB) and leaves each
    file's size, time and inode in the run directory; the step under the lock compares those instead of hashing again."""
    B.import_reviewed()
    with phases("preflight"):
        print(f"stack of record: {B.check_stack(a.lock)} distributions equal the lock", flush=True)
        kpins, env = B.P.read_list(a.list), os.environ
        faults = (B.P.check_list_pin(a.list, B.P.LIST_SHA256) + B.P.check_kernel_hash(a.kernel_dir, kpins)
                  + B.P.check_dirs({"run-dir": a.run_dir}) + B.P.check_environment(env, a.kernel_dir, a.run_dir)
                  + B.P.check_empty_cache(env, B.P.HUB_CACHE_VARS))
        if faults:
            B.refuse(f"consent preflight: {faults}")
    receipt = os.path.join(a.run_dir, "checkpoint-receipt.json")
    files = checkpoint_files()
    if a.preflight_only:
        marks = file_marks(files)
        with phases("hash checkpoint"):
            print(f"checkpoint: {B.hold(files)} files equal their pins", flush=True)
        with open(receipt, "w", encoding="utf-8") as f:
            json.dump(marks, f)
        print(f"cells: {[(c.name, len(c.ids)) for c in cells_of(a)]}", flush=True)
        B.GG.preflight_only()
    with open(receipt, encoding="utf-8") as f:
        if json.load(f) != file_marks(files):
            B.refuse("the checkpoint changed after it was hashed")
    return kpins


class DeviceRun:
    """Parts on the device, with the kernel calls of every layer counted and its time printed."""

    def __init__(self, a, kpins, sequences):
        import layer_major as LM
        self.LM, self.sequences, self.layers, self.kinds = LM, sequences, [], collections.Counter()
        os.environ[B.SYNC_LOAD[0]] = B.SYNC_LOAD[1]  # no read-ahead of tensors beyond the module being converted
        LM.check_fallbacks()
        self.facts = check_device()
        self.warned = B.G.DequantCapture()
        with self.warned:
            self.model, self.config = LM.plan(CHECKPOINT, LOAD_FLAGS)
        if self.warned.hits or not self.warned.audible:
            B.refuse(f"the quantiser fell back, or its warning is muted: {self.warned.hits}")
        self.checkpoint = LM.Checkpoint(CHECKPOINT, self.model.config.text_config.num_hidden_layers)
        print(f"plan: {LM.check_fp8_plan(self.model, self.checkpoint)} FP8 modules, as stored; {check_config(self.model)}", flush=True)
        check_hub(a, kpins)
        self.launch = fix_launch(a.batched_launch)
        self.counters = B.G.install_counters(B.GG.FG)
        self.outputs = D.OutputCensus(self.model.model.language_model)

    @contextlib.contextmanager
    def part(self, name):
        cuda, start = B.GG.torch.cuda, time.perf_counter()
        part = self.LM.Part(self.model, self.config, self.checkpoint, name, D.to_fp32)
        with part as module:
            cuda.synchronize()
            self.kinds.update(part.kinds)
            loaded = time.perf_counter()
            if ".layers." in name:
                self.counters.begin_forward()
                yield module
                self.counters.end_forward()
                check_calls(self.counters.forwards[-1], module, self.sequences)
            else:  # the norm and the head are open together, and neither calls the kernel
                yield module
            cuda.synchronize()
            row = {"part": name, "load_s": round(loaded - start, 2), "run_s": round(time.perf_counter() - loaded, 2),
                   "reserved_gib": round(cuda.max_memory_reserved() / B.GIB, 2)}
        self.layers.append(row)
        print(f"PART {B.canon(row)}", flush=True)
        cuda.empty_cache()

    def verdict(self, a, kpins, phases):
        """The checks after the last forward. Returns the stamp of the run; any fault refuses before a file exists."""
        seen = self.outputs.close()
        faults = D.call_faults(self.counters.calls) + D.output_faults(seen)
        faults += [f"{self.counters.unbracketed} kernel calls outside a layer"] if self.counters.unbracketed else []
        self.counters.uninstall()
        if faults:
            B.refuse(f"fp32 pipeline: {faults}")
        cuda, cache = B.GG.torch.cuda, os.environ["TRITON_CACHE_DIR"]
        gtt = phases.peak_gtt - phases.base_gtt - cuda.max_memory_reserved()
        print(f"PEAKS gtt {phases.peak_gtt >> 20} MiB, torch reserved {cuda.max_memory_reserved() >> 20} MiB, outside torch "
              f"{gtt >> 20} MiB, least MemAvailable {phases.min_avail >> 20} MiB", flush=True)
        return {"device": self.facts, "load_flags": LOAD_FLAGS, "loaded_dtypes": self.kinds, "kernels": check_cache(),
                "modules": check_modules(a, kpins), "calls": len(self.counters.calls), "layers": self.layers,
                "launch": self.launch, "autotune": B.GG.autotune_winners(cache), "ir": B.GG.ir_stats(cache), "timing": phases.rows,
                "outputs_fp32": len(seen["torch.float32"]), "sources": own_hashes(), "argv": sys.argv}


def stamp_fields(stamp, text):
    return [("PROVENANCE", PROVENANCE), ("model", f"{MODEL} rev={REVISION}"), ("pipeline", "fp32"), ("execution", EXECUTION),
            ("expert_arithmetic", ARITHMETIC),
            ("stack", " ".join(f"{k}={v}" for k, v in STACK.items()) + f" lock_sha256={LOCK_SHA256}"),
            ("kernel", f"{B.P.KERNEL_REPO}@{B.GG.HUB_COMMIT} list_sha256={B.P.LIST_SHA256}"),
            ("launch", stamp["launch"]), ("device", B.canon(stamp["device"])), ("load_flags", B.canon(LOAD_FLAGS)), ("load_env", "=".join(B.SYNC_LOAD)),
            ("checkpoint", f"{len(FILES)} files and every shard of {os.path.basename(SHARDS[0])} sha256={SHARDS[1]}"),
            ("driver_sha256", stamp["sources"]["driver.py"]), ("layer_major_sha256", stamp["sources"]["layer_major.py"]),
            ("qwen4_driver_sha256", B.sha_file(f"{QWEN}/ref/driver.py")), ("autotune_sha256", B.sha_text(B.canon(stamp["autotune"]))),
            ("stamp_sha256", B.sha_text(text)), ("witness", "witness.txt beside this file, written by the launcher")]


def run(a, kpins, phases):
    cells, stops = cells_of(a), stop_ids()
    phases.under_lock(NEED)
    B.heavy(phases)
    with phases("plan"):
        device = DeviceRun(a, kpins, len(cells))
    with phases(f"{a.mode}: all parts"):
        if a.mode == "tap":
            records, _ = tapped_run(device.model, device.part, cells[0].ids, DEVICE)
        else:
            logits = device.LM.run(device.model, device.part, [c.ids for c in cells], DEVICE)
            results = [score(cell, rows, stops) for cell, rows in zip(cells, logits, strict=True)]
    stamp = device.verdict(a, kpins, phases)
    text = json.dumps(stamp, indent=1, sort_keys=True, default=str)
    fields = stamp_fields(stamp, text)
    if a.mode == "tap":
        out = os.path.join(a.run_dir, "cells", cells[0].name)
        os.makedirs(out)
        write_tap(os.path.join(out, cells[0].name + ".bin"), fields + [("ids", " ".join(map(str, cells[0].ids)))], records)
        with open(os.path.join(out, "stamp.json"), "w", encoding="utf-8") as f:
            f.write(text)
    else:
        for cell, result in zip(cells, results):
            write(a.run_dir, cell, result, fields, text)
    print(f"REFERENCE COMPLETE: {len(cells)} cells", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("windows", "greedy", "tap"))
    for name in ("--kernel-dir", "--list", "--lock", "--run-dir"):
        parser.add_argument(name, required=True)
    parser.add_argument("--engine-ids", help="greedy: a directory of the engine's --dump-ids files")
    parser.add_argument("--batched-launch", default=LAUNCH, help="<warps>x<stages> of the batched kernel")
    parser.add_argument("--preflight-only", action="store_true")
    a = parser.parse_args()
    if (a.mode == "greedy") != bool(a.engine_ids):
        parser.error("--engine-ids goes with greedy, and only with it")
    phases = B.Phases()
    kpins = preflight(a, phases)
    try:
        run(a, kpins, phases)
    except sys.modules["layer_major"].Refused as why:
        B.refuse(str(why))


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
