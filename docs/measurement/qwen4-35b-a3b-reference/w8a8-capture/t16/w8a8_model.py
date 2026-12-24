"""Model-level first-party W8A8 oracle of Qwen4-35B-A3B: one cell per process (port doc section 14, O3-O5, stage QR,
X1 arms 4-6 = GW4 run A, GW5 replay, GW6 run A').

The model is transformers' own Qwen4MoeForConditionalGeneration over the pinned FP8 checkpoint, its routed experts
dispatched to the consented Hub kernel (`batched_mm`). Nothing is transliterated and nothing is patched, except
torch.cuda.get_device_capability inside --plant-capability (owner item 6, answered 2026-12-16), which never writes a
golden. The reviewed operator drivers are imported from W8 (hash-pinned): the path gate (G), the consent preflight
(P), and the module census, kernel entries, container and taps of w8a8_golden (GG).

WHY ConditionalGeneration. It is the checkpoint's `architectures`, and `quantization_config` sits at the top level
of config.json: the config Qwen4MoeForCausalLM extracts has none (checked 2026-12-22), so that class would load an
unquantised model. The composite also builds the vision tower (0.83 GiB, never run). Its loaded dtype census equals
the checkpoint header's minus `mtp.` (checked on the meta device, 2026-12-22), which is check 10's rule.

EXECUTION. Every cell, prompts included, feeds ONE token per forward with a cache, as the sibling's
tests/qwen-reference/sequential_golden.py does. So every expert call has S = 8 routed rows and the arm has two
autotune keys (N, K, S). Only `real-rows` adds keys (S = 40).

ORDER in one process: preflight and every pinned hash -> resume check -> load -> config checks 1 2 3 4 9 -> a counted
probe forward -> the FULL path gate -> capture (counted) -> the full path gate again -> post checks -> write. No
output file exists before the second gate is green; a cell appears by one rename.

TRITON CACHE. An arm's cells share the arm's cache. Without <run>/cache-manifest.json the cache must be empty (first
cell of a fresh arm). With it the cache must equal the manifest file for file. The driver writes
cache-manifest.json.new; the launcher promotes it only after exit 0 with a clean witness, so a discarded cell that
changed the cache ends the arm. A replay arm starts from a copy of another arm's cache and manifest, and refuses to
write a cell that changed that cache (a retune), real-rows excepted.

TENANTS AND MEMORY. run_arm reads GTT before it waits for the lock, and its witness sees KFD holders only. So
run_cell reads GTT and MemAvailable again under the lock, a sampler stops the process below MEM_FLOOR, and no cell is
written when the GTT peak is more than this process can account for (Phases.no_tenant).

  through w8a8-model.sh (bwrap, run_arm). Exit: 0 done, 1 a plant judged wrong, 2 refusal, 5 uncaught exception,
  10 --preflight-only found the cell complete; with --compare-with: 0 equal, 4 different.
"""
import argparse, concurrent.futures, contextlib, glob, hashlib, importlib.metadata, json, os, resource, shutil, sys
import threading, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
W8 = "/var/cache/rivoli/scratch/qwen4-35b-w8a8/drivers"
REF = "/home/rhansen/orca/workspaces/rivoli/noddy/docs/measurement/qwen4-35b-a3b-reference"
MODEL, REVISION = "Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e"
BACKEND = "transformers-rocm-w8a8"
DRIVERS = {  # the reviewed modules this driver imports, hashed before the import
    "w8a8_preflight.py": "c0eb84fc2919bb3299fe0ea5d23cf63b3f20ace0ed2d3c32dcae19abee741ae3",
    "w8a8_pathgate.py": "db3338f460f2160bdb80796efdf0902647386a502b492f312cda7410437ccb5f",
    "w8a8_draws.py": "34450aecbae3f8b6777f0296fdd19f7dccd13eb9d307cdb08ecae322c17d920f",
    "w8a8_golden.py": "739d51fb06bc1dbc50e7911d9dd5c6fe528923941cac464626b2e2d0d006409e"}
LOCK_SHA256 = "53a1791ac197c8ba88e1f25aec325b2f94fb2a4feaffc34314f45f546ea406e6"
STACK = {"torch": "2.14.1+rocm7.2", "triton-rocm": "3.8.0", "transformers": "5.27.0"}
# What a run is held to. main() takes it as a Python argument for the self-tests; no command-line flag reaches it.
PINS = {
    "inputs": (os.path.join(HERE, "inputs.json"), "f2b0b61213d2315e6ddc0c0594f6d96bb2308ec740e944b01ef51f7ea5e0a4e5"),
    "checkpoint": "/var/db/rivoli/qwen4-35b-a3b-fp8-src",
    # sha256 of files whose git blob ids equal the Hub tree listing at REVISION (checked 2026-12-22)
    "files": {"config.json": "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f",
              "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
              "model.safetensors.index.json": "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"},
    # the vendored table whose last column is each shard's LFS oid, the sha256 of the whole file
    "shards": (os.path.join(REF, "shard-headers.tsv"), "2896c5c125b757eb9c46f5b9e4eb1908f1e9949b2eb3b852cc206614ff9d65ae"),
    # the self-test's tiny checkpoint (selftest.py make_tiny), the capability plant's only model
    "plant": {"config.json": "177086ca279760de9e2ea86bc1af23af5992513444be97ed5c72279132049136",
              "model.safetensors": "94e34284e397093edfcb308f95a10928ae9a82bec22eeac9c8feea624acaf625"},
}
EXECUTION = "sequential use_cache=True past_key_values, one input token per forward"  # the line qwen-parity.sh greps
ARITHMETIC = ("first-party W8A8: e4m3 dynamic activations (amax/448 per 128) x e4m3 weights (128x128 scales), "
              "finegrained-fp8 batched_mm, bf16 out; everything outside the routed experts bf16")
LOAD_FLAGS = dict(device_map={"": 0}, use_kernels=False, experts_implementation="batched_mm",
                  attn_implementation="eager", local_files_only=True)
# transformers 5.27.0 core_model_loading.py:1868 reads this at load time and then makes no thread pool, so a tensor is
# read only when its own module is converted. With the default 4 workers the experts' 1 MiB tensors pile up ahead of
# the conversion, outside the reserved block. load_model sets it: the closed environment refuses it from outside.
SYNC_LOAD = ("HF_DEACTIVATE_ASYNC_LOAD", "1")
SKIP_PREFIXES = ("mtp.",)  # the class builds no MTP tower
CONFIG_CHECKS = (1, 2, 3, 4, 9)  # what is known before any kernel is loaded
PLANT_RED = {2, 3, 9}  # 2 and 9 are the proof; 3 (experts not FP8Experts) follows from the dequantised load
NLL = "# rivoli-nll v1 "  # bin/ppl skips exactly the lines with this prefix, so every .nll header line carries it
EXIT_COMPLETE, EXIT_DIFFERS = 10, 4
IDENTITY = ("cell", "arm", "tap", "driver_sha256", "inputs_sha256", "revision")
SAME = ("cell", "driver_sha256", "inputs_sha256", "revision")  # what two compared cells must share

GIB = 1 << 30
# MemAvailable a cell needs: 55.2 GiB on the device + 19.1 for one host copy of the n-gram table (torch.cat; the
# shards themselves stay in reclaimable page cache, measured on the CPU 2026-12-22) + about 4 of runtime = 78, and 7
# spare. The launcher asks for the same before the lock; the plant's tiny model needs 8.
NEED_CELL, NEED_PLANT = 85 * GIB, 8 * GIB
# Below the 7 GiB a cell that starts at NEED_CELL should still leave, and above what one sampler period can take: 0.25 s
# at an assumed 10 GiB/s of host copy is 2.5 GiB.
MEM_FLOOR, SAMPLE_S = 4 * GIB, 0.25
# gpu-witness.sh arm_guards' own bound: 57x this box's idle reading, below the one ghost tenant on record (1.6 GB).
GTT_BASELINE_MAX = 1 * GIB
# What this process may hold in GTT outside torch's allocator (HIP queues, code objects, pinned staging): UNMEASURED,
# so it takes the same 1 GiB, the largest round bound that still catches the 1.6 GB tenant. The GTT lines of the plant
# and of the first cell measure it.
GTT_MARGIN = 1 * GIB
hard_exit = os._exit  # sys.exit in the sampler thread would end only the thread


def refuse(msg):
    print(f"REFUSED: {msg}", flush=True)
    sys.exit(2)


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def hold(files):
    """{path: sha256}: every file present and equal, hashed in parallel; refuses naming every bad one."""
    if not files:
        refuse("zero files to hash")

    def score(item):
        path, want = item
        got = sha_file(path) if os.path.isfile(path) else "ABSENT"
        return None if got == want else f"{path} sha256 {got} != pinned {want}"
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        bad = [b for b in pool.map(score, files.items()) if b]
    if bad:
        refuse("pinned hash: " + "; ".join(bad))
    return len(files)


def sensors():
    """(GTT bytes in use on the box, MemAvailable bytes). Raises OSError when no card reports GTT."""
    cards = glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")
    if not cards:
        raise OSError("no mem_info_gtt_used under /sys/class/drm/card*/device")
    with open("/proc/meminfo") as f:
        avail = next(int(ln.split()[1]) * 1024 for ln in f if ln.startswith("MemAvailable"))
    return sum(int(open(p).read()) for p in cards), avail


class Phases:
    """One timing line per phase, the peaks a sampler thread saw, and the refusals that rest on them."""

    def __init__(self):
        self.rows, self.peak_gtt, self.min_avail, self.base_gtt, self.blind, self.excess = [], 0, None, None, 0, None
        threading.Thread(target=self._sample, daemon=True).start()

    def _sample(self):
        while True:
            self.tick()
            time.sleep(SAMPLE_S)

    def tick(self):
        try:
            gtt, avail = sensors()
        except Exception:  # counted, never ignored: no_tenant refuses a run with a blind sample
            self.blind += 1
            return
        self.peak_gtt = max(self.peak_gtt, gtt)
        self.min_avail = avail if self.min_avail is None else min(self.min_avail, avail)
        if avail < MEM_FLOOR:
            print(f"REFUSED: MemAvailable {avail / GIB:.2f} GiB is below the {MEM_FLOOR / GIB:.0f} GiB floor; stopped "
                  "by the sampler, nothing written", flush=True)
            hard_exit(2)

    def under_lock(self, need):
        """The launcher's two readings again, now that the lock is held; the baseline no_tenant subtracts."""
        try:
            gtt, avail = sensors()
        except (OSError, ValueError) as e:
            refuse(f"GTT or MemAvailable is unreadable, so the tenant guard is unarmed: {e}")
        print(f"under the lock: GTT {gtt} bytes, MemAvailable {avail / GIB:.1f} GiB", flush=True)
        if gtt > GTT_BASELINE_MAX:
            refuse(f"GTT under the lock: {gtt >> 20} MiB already held by another tenant")
        if avail < need:
            refuse(f"MemAvailable under the lock: {avail / GIB:.1f} GiB < {need / GIB:.0f} GiB")
        self.base_gtt = self.peak_gtt = gtt
        self.blind = 0

    def no_tenant(self, where):
        """Refuses when GTT peaked above baseline + torch's reserved peak + GTT_MARGIN: someone else allocated.
        # ponytail: peak against peak, so a tenant that came and went while torch held less than its own peak is
        # hidden by the difference. The loader reserves the whole model first, so that window is the first seconds;
        # sample torch's reserve beside each GTT reading if it must close."""
        self.tick()
        reserved = GG.torch.cuda.max_memory_reserved()
        self.excess = self.peak_gtt - self.base_gtt - reserved
        print(f"GTT [{where}]: peak {self.peak_gtt}, baseline {self.base_gtt}, torch reserved peak {reserved}, "
              f"unaccounted {self.excess}, margin {GTT_MARGIN}, blind samples {self.blind}", flush=True)
        if self.blind:
            refuse(f"{self.blind} samples could not read GTT or MemAvailable, so a tenant may have been missed")
        if self.excess > GTT_MARGIN:
            refuse(f"foreign GTT tenant [{where}]: {self.excess >> 20} MiB above this process's own; nothing written")

    @contextlib.contextmanager
    def __call__(self, name, forwards=0):
        """forwards: a count, or a callable read when the phase ends."""
        t = time.perf_counter()
        yield
        s = time.perf_counter() - t
        forwards = forwards() if callable(forwards) else forwards
        self.rows.append({"phase": name, "s": round(s, 3), "forwards": forwards})
        print(f"TIMING {name}: {s:.3f} s" + (f", {forwards} forwards, {forwards / s:.3f} forward/s" if forwards else ""),
              flush=True)

    def peaks(self):
        return {"gtt_bytes": self.peak_gtt, "gtt_baseline_bytes": self.base_gtt, "gtt_unaccounted_bytes": self.excess,
                "min_mem_available_bytes": self.min_avail,
                "rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


# ---------------------------------------------------------------- preflight: stdlib only, before torch


def import_reviewed():
    global P, GG
    hold({os.path.join(W8, n): s for n, s in DRIVERS.items()})
    sys.path.insert(0, W8)  # -I drops the script directory; this one holds only the pinned modules and data
    import w8a8_golden as GG
    import w8a8_preflight as P


def check_stack(lock):
    hold({lock: LOCK_SHA256})
    want = dict(ln.strip().split("==") for ln in open(lock) if ln.strip())
    bad = [f"{k} pinned {v}, lock has {want.get(k)}" for k, v in STACK.items() if want.get(k) != v]
    for name, version in want.items():
        try:
            got = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            got = "ABSENT"
        bad += [f"{name} installed {got}, lock {version}"] if got != version else []
    if bad:
        refuse("stack of record: " + "; ".join(bad))
    return len(want)


def checkpoint_files(pins):
    files = dict(pins["files"])
    if pins["shards"]:
        table, sha = pins["shards"]
        hold({table: sha})
        rows = [ln.rstrip("\n").split("\t") for ln in open(table) if ln.strip() and not ln.startswith("#")]
        files.update({r[0]: r[5] for r in rows})
    root = pins["checkpoint"]
    have = {n for n in os.listdir(root) if n.endswith(".safetensors")}
    want = {n for n in files if n.endswith(".safetensors")}
    if have != want or not want:
        refuse(f"shards on disk and in the pins differ: {sorted(have ^ want)[:4]} ({len(want)} pinned)")
    return {os.path.join(root, n): s for n, s in files.items()}


def cache_files(cache):
    return {os.path.relpath(os.path.join(d, f), cache): sha_file(os.path.join(d, f))
            for d, _, fs in os.walk(cache) for f in fs}


def check_cache(run_dir, cache, cell_kind):
    """The arm's cache state -> its manifest ({} for a fresh arm). See TRITON CACHE in the module text."""
    path = os.path.join(run_dir, "cache-manifest.json")
    have = cache_files(cache)
    if not os.path.exists(path):
        if have or os.listdir(cache):
            refuse(f"Triton cache {cache} is not empty and has no manifest: the arm's first cell did not finish "
                   "clean; use a new arm name")
        return {}
    with open(path) as f:
        manifest = json.load(f)
    diff = sorted(k for k in set(have) | set(manifest["files"]) if have.get(k) != manifest["files"].get(k))
    if diff or not have:
        refuse(f"Triton cache differs from its manifest at {len(diff)} of {len(have)} files: {diff[:4]}")
    if cell_kind != "rows" and "rows" in manifest["kinds"]:
        refuse("this arm's cache holds real-rows' extra kernels, which check 8 refuses in every other cell; run "
               "real-rows in its own copy of the arm")
    return manifest


def preflight(a, inputs, phases):
    """The stack, the consent preflight and the arm's cache state. Returns (kernel pins, cache manifest)."""
    with phases("preflight"):
        print(f"stack of record: {check_stack(a.lock)} distributions equal the lock", flush=True)
        kpins = P.read_list(a.list)
        env = os.environ
        fails = {"kernel-hash": P.check_list_pin(a.list, P.LIST_SHA256) + P.check_kernel_hash(a.kernel_dir, kpins),
                 "environment": P.check_dirs({"run-dir": a.run_dir}) + P.check_environment(env, a.kernel_dir, a.run_dir),
                 "empty-hub-cache": P.check_empty_cache(env, P.HUB_CACHE_VARS)}
        for k, v in fails.items():
            print(("FAIL " if v else "PASS ") + f"preflight {k}: " + ("; ".join(v) or "ok"), flush=True)
        if any(fails.values()):
            refuse("consent preflight")
        kind = inputs["cells"][a.cell]["kind"] if a.cell else "plant"
        manifest = check_cache(a.run_dir, env["TRITON_CACHE_DIR"], kind)
    return kpins, manifest


# ---------------------------------------------------------------- cell files: header, write, read back, resume


PROMPT_KEY = "prompt-ids"  # the one header field written "key value"; every other is "key=value"


def header_lines(first, stamps):
    for k, v in stamps:
        if "\n" in f"{k}{v}" or "=" in k:
            raise ValueError(f"header field {k!r} would not read back")
    return [first] + [f"{k}={v}" for k, v in stamps]


def write_text(path, prefix, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(f"{prefix}{h}\n" for h in header) + "".join(f"{r}\n" for r in rows))


def read_text(path):
    """(first header line, {key: value}, rows), independent of the writer's inputs: what a consumer sees."""
    lines = open(path, encoding="utf-8").read().splitlines()
    head = [ln for ln in lines if ln.startswith("#")]
    prefix = NLL if path.endswith(".nll") else "# "
    if not head or lines[:len(head)] != head or not all(h.startswith(prefix) for h in head):
        raise ValueError(f"{path}: no header, or header lines after data")
    body = [h.removeprefix(prefix) for h in head]
    pairs = [h.split(" " if h.startswith(PROMPT_KEY + " ") else "=", 1) for h in body[1:]]
    return body[0], dict(pairs), lines[len(head):]


def prompt_lines(ids):
    """The engine's own second header line (crates/cli/src/bench.rs write_ids), byte for byte: the smoke compares it."""
    return [f"{PROMPT_KEY} {' '.join(map(str, ids))}"]


def text_files(cell, name, arm, result, stamps):
    """{suffix: (prefix, header, rows)}. Formats: `rivoli-ids v1` (crates/cli/src/bench.rs write_ids), `.nll` v1
    (bin/ppl), `rivoli-tf-top2 v1` (crates/cli/src/nll.rs write_top2_file)."""
    who = f"backend={BACKEND} model={MODEL} rev={REVISION}"
    ids, nll, top2 = result["ids"], result["nll"], result["top2"]
    mode = name if cell["kind"] == "greedy" else "teacher-forced"
    top_rows = [f"{i} {a} {x} {b} {y} {x - y}" for i, (a, x, b, y) in enumerate(top2)]
    first, *rest = header_lines(f"rivoli-ids v1 {who} mode={mode} tokens={len(ids)}", stamps)
    return {".ids": ("# ", [first, *prompt_lines(cell["ids"]), *rest], ids),
            ".nll": (NLL, header_lines(f"backend={BACKEND} cell={name} arm={arm} tokens={len(nll)}", stamps),
                     [repr(v) for v in nll]),
            ".top2": ("# ", header_lines(f"rivoli-tf-top2 v1 tokens={len(top2)}", stamps), top_rows)}


def cell_dir(run_dir, name):
    return os.path.join(run_dir, "cells", name)


def resume(run_dir, name, identity):
    """True: the cell is complete and is THIS cell (every file re-hashed). False: absent (a .partial left by a
    killed process is removed). A complete cell of another identity, or a damaged one, is refused, never redone."""
    done = cell_dir(run_dir, name)
    if os.path.isdir(done + ".partial"):
        print(f"resume: removing the unfinished {done}.partial", flush=True)
        shutil.rmtree(done + ".partial")
    if not os.path.isdir(done):
        return False
    record = os.path.join(done, "cell.json")
    if not os.path.isfile(record):
        refuse(f"{done} exists without cell.json")
    with open(record) as f:
        doc = json.load(f)
    other = [k for k in IDENTITY if doc["identity"].get(k) != identity[k]]
    if other:
        refuse(f"{done} is complete for another run: {other} differ")
    hold({os.path.join(done, n): s for n, s in doc["files"].items()})
    print(f"resume: {name} is complete in {done}, {len(doc['files'])} files re-hashed", flush=True)
    return True


def write_cell(run_dir, name, identity, files, blobs, stamp):
    """files: text_files(); blobs: {file name: bytes}. All into .partial, read back, then one rename."""
    done = cell_dir(run_dir, name)
    tmp = done + ".partial"
    os.makedirs(tmp)
    for suffix, (prefix, header, rows) in files.items():
        path = os.path.join(tmp, f"qwen4-moe-reference-{name}{suffix}")
        write_text(path, prefix, header, rows)
        first, fields, back = read_text(path)
        if [first] + [k + (" " if k == PROMPT_KEY else "=") + v for k, v in fields.items()] != header or back != [str(r) for r in rows] or not back:
            refuse(f"{path} does not read back to what was written")
    for fname, blob in {**blobs, "stamp.json": stamp.encode()}.items():
        with open(os.path.join(tmp, fname), "wb") as f:
            f.write(blob)
    doc = {"identity": identity, "files": {n: sha_file(os.path.join(tmp, n)) for n in sorted(os.listdir(tmp))}}
    with open(os.path.join(tmp, "cell.json"), "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.rename(tmp, done)
    for n, s in doc["files"].items():
        print(f"wrote {os.path.join(done, n)} sha256 {s}", flush=True)


# ---------------------------------------------------------------- the model, its forwards and its taps


def load_model(checkpoint, device_map):
    os.environ[SYNC_LOAD[0]] = SYNC_LOAD[1]
    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint, output_loading_info=True, **dict(LOAD_FLAGS, device_map=device_map))
    stray = [k for k in info["unexpected_keys"] if not k.startswith(SKIP_PREFIXES)]
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"] or stray:
        refuse(f"load report: missing {sorted(info['missing_keys'])[:4]}, mismatched "
               f"{sorted(info['mismatched_keys'])[:4]}, unexpected {stray[:4]}, errors {info['error_msgs'][:2]}")
    return model.eval()


class Stepper:
    """One token per forward with a cache; brackets the counters when it has them. Logits come back as host fp32."""

    def __init__(self, model, counters=None):
        self.model, self.counters, self.cache, self.forwards = model, counters, None, 0
        self.logit_dtype = None  # as the head returned them, before .float()

    def __call__(self, token):
        import torch
        if self.counters:
            self.counters.begin_forward()
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([[token]], device=self.model.device), cache=self.cache,
                             use_cache=True)
        if self.counters:
            self.counters.end_forward()
        self.cache, self.forwards = out.cache, self.forwards + 1
        self.logit_dtype = str(out.logits.dtype)
        logits = out.logits[0, -1].float().cpu()
        if not torch.isfinite(logits).all():
            refuse(f"non-finite logits at forward {self.forwards}")
        return logits


def pick(logits):
    """(id1, logit1, id2, logit2), a tie resolved to the smaller id: the engine's own rule (kernels/src/fwd.rs
    amax_combine). torch.argmax and torch.topk each leave a tie open, and may name different ids."""
    import torch
    x, y = torch.topk(logits, 2).values
    first, second = ((logits == v).nonzero()[:2, 0].tolist() for v in (x, y))
    return first[0], x.item(), second[1] if x == y else second[0], y.item()


def nll_of(logits, target):
    import torch
    return -torch.log_softmax(logits, dim=-1)[target].item()


def scored(tops, nll):
    """.ids and .top2 come from the same pick(), so they name the same token. zero_margin counts over every id."""
    return {"ids": [t[0] for t in tops], "nll": nll, "top2": tops[:len(nll)],
            "zero_margin": sum(t[1] == t[3] for t in tops)}


def run_window(step, ids):
    """Teacher forcing: 256 argmax ids; 255 NLL and top-2 rows, row i scoring ids[i + 1]."""
    tops, nll = [], []
    for i, t in enumerate(ids):
        logits = step(t)
        tops.append(pick(logits))
        nll += [nll_of(logits, ids[i + 1])] if i + 1 < len(ids) else []
    return scored(tops, nll)


def run_greedy(step, ids, ngen, stop_ids):
    """Up to ngen greedy ids. A stop id ends the run and is NOT one of them, the engine's rule (engine/src/greedy.rs
    Emit::offer); its own row goes to `stop`, for the header. The NLL is the chosen token's own."""
    for t in ids[:-1]:
        step(t)
    token, tops, nll, stop = ids[-1], [], [], None
    for _ in range(ngen):
        logits = step(token)
        top = pick(logits)
        token = top[0]
        if token in stop_ids:
            stop = {"position": len(tops), "id": token, "nll": nll_of(logits, token), "top2": top}
            break
        tops.append(top)
        nll.append(nll_of(logits, token))
    return dict(scored(tops, nll), stop=stop)


class MoeTap:
    """Forward pre-hooks on every routed-experts module: the MoE input as the experts receive it (first-party bf16,
    before the first quantiser; DE6's tap), and the routing. Reads only."""

    def __init__(self, model):
        self.seen = {}
        self.hooks = [m.register_forward_pre_hook(self._hook(i))
                      for i, (_, m) in enumerate(G.experts_modules(model))]

    def _hook(self, layer):
        def hook(_module, args):
            self.seen.setdefault(layer, []).append([t.detach().clone() for t in args])
        return hook

    def close(self):
        """{layer: (hidden (tokens, 2048), index (tokens, 8), weights (tokens, 8))}"""
        import torch
        for h in self.hooks:
            h.remove()
        return {layer: [torch.cat(ts) for ts in zip(*calls)] for layer, calls in self.seen.items()}


def container(meta, recs):
    blob = GG.encode(meta, recs)
    back, tensors = GG.read_back(blob)
    if back != meta or {n: (s, r) for n, s, r in recs.floats + recs.ints} != tensors or not tensors:
        refuse("the tap container does not read back to what was encoded")
    return blob


def tap_records(taps):
    recs = GG.Records()
    for layer, (x, index, weights) in sorted(taps.items()):
        recs.f(f"moe_in.{layer}", x, "input")
        recs.i(f"route.index.{layer}", index, "input")
        recs.f(f"route.weight.{layer}", weights, "input")
    return recs


def expert_rows(model, hub, taps, layers):
    """O5's real-weight rows: at each layer the two most-routed experts of these tokens, driven by the tokens' real
    MoE inputs through module_taps (every O4(a) tap plus the bytewise recomposition). 20 tokens x 2 experts = 40 rows,
    the entry's S_FIX, so the module and the entry share their autotune keys. The weights are not stored: the stamp
    names the experts and hashes their weights and scales."""
    import torch
    recs, facts, recomposed = GG.Records(), {}, []
    mods = [m for _, m in G.experts_modules(model)]
    for layer in layers:
        x, index, weights = taps[layer]
        ids, counts = torch.unique(index.cpu(), return_counts=True)
        order = sorted(zip((-counts).tolist(), ids.tolist()))[:2]
        chosen = [e for _, e in order]
        idx = torch.tensor([chosen] * x.shape[0], device=x.device)
        wts = weights[:, :2].contiguous()  # the router's own two largest weights of each token
        m, pre = mods[layer], f"L{layer}"
        codes, scale = hub.quant(x)
        for name, t, put in (("x", x, recs.f), ("index", idx, recs.i), ("weight", wts, recs.f),
                             ("up.codes", codes, recs.i), ("up.scale", scale, recs.f), ("qdq.up", hub.one_hot(x), recs.f)):
            put(f"{pre}.{name}", t, "input" if name in ("x", "index", "weight") else "bitwise")
        same, seen = GG.module_taps(hub, m, x, idx, wts, recs, pre)
        recomposed.append(same)
        facts[layer] = {"experts": chosen, "routed_counts": [-c for c, _ in order], "recomposed": same,
                        "seen": {k: str(v) for k, v in seen.items()},
                        "sha256": {f"{e}.{p}": tensor_sha(getattr(m, p)[e]) for e in chosen for p in
                                   ("gate_up_proj", "gate_up_proj_scale_inv", "down_proj", "down_proj_scale_inv")}}
    if not recomposed or not all(recomposed):
        refuse(f"real-expert rows: module return not reproduced bytewise from the kernel entries: {facts}")
    return recs, facts


def tensor_sha(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


# ---------------------------------------------------------------- the path gate, three times


def print_verdict(where, verdict):
    for n, v in sorted(verdict.items()):
        print(f"path gate [{where}] {n}: {v['status']}  {v['detail'][:300]}", flush=True)


def config_gate(model, cap):
    """The checks that need no kernel, run before one is loaded: a dequantised model never reaches a forward."""
    inputs = G._Inputs(model, None, G.Evidence(triton_cache=None, dequant=cap))
    verdict = {n: G._run(n, fn, inputs) for n, fn in G.CHECKS if n in CONFIG_CHECKS}
    print_verdict("config", verdict)
    return verdict


def full_gate(where, model, counters, cap, header, extra=frozenset()):
    evidence = G.Evidence(triton_cache=G.triton_cache_census(os.environ["TRITON_CACHE_DIR"]), dequant=cap,
                          header=header, allowed_extra_kernels=extra)
    try:
        verdict = G.assert_w8a8_path(model, counters, evidence)
    except G.PathGateError as err:
        print_verdict(where, err.verdict)
        refuse(f"path gate [{where}]: checks {err.failed} are red; nothing written")
    print_verdict(where, verdict)
    return verdict


@contextlib.contextmanager
def counted():
    counters = G.install_counters(GG.FG)
    try:
        yield counters
    finally:
        counters.uninstall()


def module_census(a, kpins):
    """O1 check 4 through the reviewed census, with this driver's directory admitted beside W8."""
    import sysconfig
    modules, paths = dict(sys.modules), sysconfig.get_paths()
    roots = {"stdlib": sorted({paths[k] for k in ("stdlib", "platstdlib")}) + [W8],
             "site": sorted({paths[k] for k in ("purelib", "platlib")}), "driver": HERE, "kernel": a.kernel_dir,
             "cache": os.environ["TRITON_CACHE_DIR"], "run": a.run_dir}
    td = modules.get("triton.backends.amd.driver")
    facts = GG.shim_facts(td, importlib.metadata.distribution("triton-rocm")) if td else None
    fails, files = GG.census(modules, roots, kpins, facts)
    print(("FAIL " if fails else "PASS ") + f"module census: {len(modules)} modules " + "; ".join(fails), flush=True)
    if fails:
        refuse("runtime module census")
    return sorted(os.path.relpath(os.path.realpath(f), os.path.realpath(a.kernel_dir))
                  for f in files.values() if f and P._under(f, a.kernel_dir))


# ---------------------------------------------------------------- one cell


def stamps_of(a, cell, model, verdict, evidence, result):
    """Header fields, by value where short, by sha256 of stamp.json where long."""
    ngram = [d for _, d in G.dtype_census(model)["named"]["ngram_embedding.weight_scale"]]
    print(f"E6.1: n-gram weight_scale stored BF16, loaded {ngram}; an n-gram golden is taken iff BF16", flush=True)
    cache = os.environ["TRITON_CACHE_DIR"]
    ir, winners = GG.ir_stats(cache), GG.autotune_winners(cache)
    full = dict(evidence, ir=ir, autotune=winners, verdict=verdict, ngram_scale_dtype=ngram, argv=sys.argv)
    stamp = json.dumps(full, indent=1, sort_keys=True, default=str)
    fields = [
        ("PROVENANCE", "first-party model-level W8A8 oracle"), ("model", f"{MODEL} rev={REVISION}"),
        ("execution", EXECUTION), ("expert_arithmetic", ARITHMETIC),
        ("stack", " ".join(f"{k}={v}" for k, v in STACK.items()) + f" lock_sha256={LOCK_SHA256}"),
        ("kernel", f"{P.KERNEL_REPO}@{GG.HUB_COMMIT} list_sha256={P.LIST_SHA256}"),
        ("device", canon(evidence["device"])), ("load_flags", canon(LOAD_FLAGS)),
        ("load_env", "=".join(SYNC_LOAD)), ("logit_dtype", result["logit_dtype"]),
        ("zero_margin_positions", f"{result['zero_margin']} of {len(result['ids'])}; the smaller id is id1 and argmax"),
        ("corpus", f"{cell['source']} sha256={cell['text_sha256']} tokens={len(cell['ids'])}"),
        ("prompt_ids_sha256", sha_text(canon(cell["ids"]))), ("arm", a.arm),
        ("triton_cache_origin", canon(evidence["cache_origin"])),
        ("path_gate", canon({n: v["status"] for n, v in verdict.items()})),
        ("preflight", "kernel-hash,environment,hub-cache-before-and-after,module-census PASS"),
        ("ngram_scale_dtype", ",".join(ngram)), ("autotune", canon(winners)), ("ir_sha256", sha_text(canon(ir))),
        ("driver_sha256", evidence["identity"]["driver_sha256"]), ("inputs_sha256", evidence["identity"]["inputs_sha256"]),
        ("stamp_sha256", sha_text(stamp)), ("witness", "witness.txt beside this file, written by the launcher"),
        ("generator", " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:]))]
    if cell["kind"] == "greedy":
        stop = evidence["stop"]
        fields += [("requested_tokens", cell["ngen"]),
                   ("stop_position", stop["position"] if stop else "none"),  # 0-based among the generated ids
                   ("stop", canon(stop) if stop else "none: the requested length ended the run")]
    return fields, stamp


def capture(a, cell, model, stop_ids, phases):
    """The cell's forwards with the counters on -> (result, counters, taps)."""
    tap = MoeTap(model) if a.tap or cell["kind"] == "rows" else None
    greedy = cell["kind"] == "greedy"
    with counted() as counters:
        step = Stepper(model, counters)
        with phases("capture", lambda: step.forwards):
            result = run_greedy(step, cell["ids"], cell["ngen"], stop_ids) if greedy else run_window(step, cell["ids"])
    # the last prompt token's forward yields the first id, and a stop id costs its forward too
    forwards = len(cell["ids"]) + (len(result["ids"]) - 1 + bool(result["stop"]) if greedy else 0)
    if step.forwards != forwards:
        refuse(f"{step.forwards} forwards, expected {forwards}")
    return dict(result, logit_dtype=step.logit_dtype), counters, tap.close() if tap else None


def retuned(manifest, origin, files, kind):
    """The cache files a copied arm changed, [] when it may be written. real-rows compiles two more key sets."""
    was = manifest.get("files", {})
    return [] if len(origin) == 1 or kind == "rows" else sorted(
        k for k in set(was) | set(files) if was.get(k) != files.get(k))


def run_cell(a, pins, kpins, inputs, manifest, identity, phases):
    cell = inputs["cells"][a.cell]
    phases.under_lock(NEED_CELL)
    with phases("hash checkpoint"):
        print(f"checkpoint: {hold(checkpoint_files(pins))} files equal their pins", flush=True)
    heavy(phases)
    header = G.header_census(pins["checkpoint"], SKIP_PREFIXES)
    cap = G.DequantCapture()
    with cap:
        with phases("load"):
            model = load_model(pins["checkpoint"], LOAD_FLAGS["device_map"])
    phases.no_tenant("after load")
    red = [n for n, v in config_gate(model, cap).items() if not v["ok"]]
    if red:
        refuse(f"path gate [config]: checks {red} are red; no kernel loaded, no forward run, nothing written")
    with cap:
        hub = GG.Hub(a.kernel_dir, kpins)
        if hub.identity_faults():
            refuse(f"kernel identity: {hub.identity_faults()}")
        with counted() as counters:
            step = Stepper(model, counters)
            with phases("probe forward 1 (autotune when the cache is fresh)", 1):
                step(cell["ids"][0])
            with phases("probe forward 2", 1):
                step(cell["ids"][1])
    # real-rows launches the package's standalone quantiser as a tap; check 8 refuses that kernel in any other cell
    extra = frozenset({G.ACT_QUANT_KERNEL}) if cell["kind"] == "rows" else frozenset()
    full_gate("before capture", model, counters, cap, header, extra)
    kernel_modules = module_census(a, kpins)
    with cap:
        result, counters, taps = capture(a, cell, model, inputs["stop_ids"], phases)
        rows = facts = None
        if cell["kind"] == "rows":
            with phases("real-expert rows"):
                rows, facts = expert_rows(model, hub, taps, cell["layers"])
    verdict = full_gate("after capture", model, counters, cap, header, extra)
    left = P.check_empty_cache(os.environ, P.HUB_CACHE_VARS)
    if left:
        refuse("hub cache after the run: " + "; ".join(left))
    if module_census(a, kpins) != kernel_modules:
        refuse("the kernel module set changed during the capture")
    origin = [x for x in manifest.get("arms", []) if x != a.arm] + [a.arm]
    after = {"files": cache_files(os.environ["TRITON_CACHE_DIR"]), "arms": origin,
             "kinds": sorted(set(manifest.get("kinds", [])) | {cell["kind"]})}
    moved = retuned(manifest, origin, after["files"], cell["kind"])
    if moved:
        refuse(f"copied arm {a.arm} (origin {origin}) changed {len(moved)} Triton cache files, so it is no replay: "
               f"{moved[:4]}; nothing written")
    phases.no_tenant("before write")
    evidence = {"identity": identity, "device": dict(G.device_facts(), name=GG.torch.cuda.get_device_name(0)),
                "cache_origin": origin,
                "kernel_modules": kernel_modules,
                "stop": result.get("stop"), "header_census": header,
                "timing": phases.rows, "peaks": dict(phases.peaks(), device_allocated=GG.torch.cuda.max_memory_allocated(),
                              device_reserved=GG.torch.cuda.max_memory_reserved()),
                "real_rows": facts}
    fields, stamp = stamps_of(a, cell, model, verdict, evidence, result)
    with phases("write"):
        texts = {} if rows else text_files(cell, a.cell, a.arm, result, fields)
        blobs = {f"qwen4-moe-reference-{a.cell}.txt": cell["text"].encode()}
        meta = [("defect", "None"), ("member", "qwen4_moe"), ("cell", a.cell)] + [(k, str(v)) for k, v in fields]
        if a.tap:
            blobs[f"qwen4-moe-reference-{a.cell}.tap.bin"] = container(meta + [("anchor", "w8a8-moe-input")],
                                                                       tap_records(taps))
        if rows:
            blobs["w8a8-anchor-real-rows.bin"] = container(
                meta + [("anchor", "w8a8-real-rows"), ("real_rows", canon(facts)),
                        ("record_classes", canon(rows.classes))], rows)
        write_cell(a.run_dir, a.cell, identity, texts, blobs, stamp)
        with open(os.path.join(a.run_dir, "cache-manifest.json.new"), "w") as f:
            json.dump(after, f, indent=1, sort_keys=True)
    changed = set(after["files"].items()) ^ set(manifest.get("files", {}).items())
    print(f"triton cache: {len(after['files'])} files, {len(changed)} changed by this cell", flush=True)
    print(f"PEAKS {canon(evidence['peaks'])}", flush=True)
    print(f"CELL COMPLETE {a.cell} arm {a.arm}", flush=True)


# ---------------------------------------------------------------- comparing two arms' cells


def witnessed_cell(run_dir, name):
    """(cell.json, stamp.json, {suffix: rows}) of a cell whose files still hash to cell.json."""
    done = cell_dir(run_dir, name)
    for n in ("cell.json", "witness.txt"):
        if not os.path.isfile(os.path.join(done, n)) or not os.path.getsize(os.path.join(done, n)):
            refuse(f"{done} has no {n}: not a complete, witnessed cell")
    with open(os.path.join(done, "cell.json")) as f:
        doc = json.load(f)
    hold({os.path.join(done, n): s for n, s in doc["files"].items()})
    texts = {x: f"qwen4-moe-reference-{name}{x}" for x in (".ids", ".nll", ".top2")}
    gone = [n for n in (*texts.values(), "stamp.json") if n not in doc["files"]]
    if gone:
        refuse(f"{done}: cell.json does not list {gone}, so there is nothing to compare")
    with open(os.path.join(done, "stamp.json")) as f:
        stamp = json.load(f)
    return doc, stamp, {x: read_text(os.path.join(done, n))[2] for x, n in texts.items()}


def origin_fault(control, one, two):
    """What makes these two cache origins the wrong pair for the control, or None."""
    if control == "fresh" and (len(one) != 1 or len(two) != 1 or one == two):
        return "an A' control needs two arms that each tuned their own fresh cache"
    if control == "replay" and two != one + two[-1:]:
        return "a replay control needs the second arm on a copy of the first arm's cache"
    return None


def best(autotune):
    """{cache file: the winning config}, by Triton's own rule (autotuner.py:203, the least timing list)."""
    return {k: canon(min(v["configs_timings"], key=lambda ct: ct[1])[0]) for k, v in autotune.items()}


def first_difference(one, two):
    """The first row where two lists part, the shorter one's end included; None when they are equal."""
    return next((i for i, (p, q) in enumerate(zip(one, two)) if p != q),
                None if len(one) == len(two) else min(len(one), len(two)))


def compare(control, run_a, run_b, name):
    """Data rows of two cells; exits 0 equal, EXIT_DIFFERS different, 2 when the pair is no such control."""
    (doc_a, stamp_a, rows_a), (doc_b, stamp_b, rows_b) = (witnessed_cell(r, name) for r in (run_a, run_b))
    other = [k for k in SAME if doc_a["identity"][k] != doc_b["identity"][k]]
    if other:
        refuse(f"the two cells were not made alike: {other} differ")
    origins, winners = [s["cache_origin"] for s in (stamp_a, stamp_b)], [best(s["autotune"]) for s in (stamp_a, stamp_b)]
    for run, origin, won in zip((run_a, run_b), origins, winners):
        print(f"{os.path.basename(run)}: cache origin {origin}, {len(won)} autotune keys")
        for k, v in sorted(won.items()):
            print(f"  {k}: {v}")
    fault = origin_fault(control, *origins)
    if fault:
        refuse(f"{control} control: {fault}")
    if not winners[0]:
        refuse("no autotune winners in the first cell's stamp")
    alike = winners[0] == winners[1]
    if control == "replay" and not alike:
        refuse("replay control: the winners differ, so the second arm did not reuse the first arm's tuning")
    if control == "fresh":
        print("winners: " + ("equal, so winner sensitivity is NOT EXAMINED" if alike else "different"))
    differ = False
    for x, one in rows_a.items():
        two = rows_b[x]
        if not one or not two:  # different counts are a result, not a fault: one arm may have stopped earlier
            refuse(f"{x}: {len(one)} and {len(two)} rows, so there is nothing to compare")
        at = first_difference(one, two)
        print(f"{x}: {len(one)} and {len(two)} rows, " + ("equal" if at is None else
              f"DIFFER, first at {at}: {(one[at:] or ['ended'])[0]!r} against {(two[at:] or ['ended'])[0]!r}"))
        differ |= at is not None
    stops = [s.get("stop") for s in (stamp_a, stamp_b)]
    print(f"stop: {canon(stops[0])} and {canon(stops[1])}, " + ("equal" if stops[0] == stops[1] else "DIFFER"))
    differ |= stops[0] != stops[1]
    sys.exit(EXIT_DIFFERS if differ else 0)


def heavy(phases):
    """torch, triton, transformers and the path gate: after every refusal that does not need them."""
    global G
    with phases("import"):
        GG.heavy_imports()
        G = GG.G


@contextlib.contextmanager
def planted_capability(value):
    import torch
    real = torch.cuda.get_device_capability
    torch.cuda.get_device_capability = lambda *args, **kw: value
    try:
        yield
    finally:
        torch.cuda.get_device_capability = real


def plant_capability(a, phases):
    """The real loader on the TINY checkpoint, on the device, under a planted capability (8, 0): the quantizer must
    fall back and the config gate must redden exactly PLANT_RED. Tiny because a dequantised real model is about
    90 GiB. Writes a verdict only."""
    import torch
    phases.under_lock(NEED_PLANT)
    heavy(phases)
    if not torch.cuda.is_available():
        refuse("the capability plant needs the device: without one the quantizer takes its no-GPU branch instead")
    cap = G.DequantCapture()
    with planted_capability((8, 0)), cap, phases("load"):
        model = load_model(a.plant_capability, LOAD_FLAGS["device_map"])
    verdict = config_gate(model, cap)
    red = {n for n, v in verdict.items() if not v["ok"]}
    ok = red == PLANT_RED and "actual = `8.0`" in "".join(cap.hits)
    with open(os.path.join(a.run_dir, "plant-verdict.json"), "w") as f:
        json.dump({"plant": "capability", "red": sorted(red), "want": sorted(PLANT_RED), "ok": ok, "verdict": verdict},
                  f, indent=1, sort_keys=True, default=str)
    print(f"plant capability: red {sorted(red)}, want {sorted(PLANT_RED)}, warning {cap.hits}: "
          f"{'as declared' if ok else 'WRONG'}; no golden written", flush=True)
    # The verdict is on disk; this forward is a smoke of everything outside the FP8 experts on the live device, the
    # e4m3 n-gram lookup included, for seconds instead of a full load. An exception here exits 5.
    with phases("tiny dequantised forward on the device", 2):
        step = Stepper(model)
        step(3), step(5)
    phases.no_tenant("plant")
    sys.exit(0 if ok else 1)


def main(argv=None, pins=PINS):
    ap = argparse.ArgumentParser()
    for k in ("--kernel-dir", "--list", "--run-dir", "--lock", "--arm"):
        ap.add_argument(k, required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--cell")
    what.add_argument("--plant-capability", metavar="TINY_DIR", help="owner item 6; writes no golden")
    ap.add_argument("--tap", action="store_true", help="also write every layer's MoE input and routing")
    ap.add_argument("--preflight-only", action="store_true", help="deviceless: every check before torch, then exit")
    ap.add_argument("--compare-with", nargs=2, metavar=("CONTROL", "RUN_DIR"),
                    help="deviceless: replay|fresh and the control arm's run directory; --run-dir is the first arm")
    a = ap.parse_args(argv)
    if a.compare_with:
        if a.compare_with[0] not in ("replay", "fresh") or not a.cell:
            refuse("--compare-with takes replay or fresh, a run directory, and --cell")
        compare(a.compare_with[0], a.run_dir, a.compare_with[1], a.cell)
    phases = Phases()
    import_reviewed()
    path, sha = pins["inputs"]
    hold({path: sha})
    with open(path) as f:
        inputs = json.load(f)
    known = inputs["cells"]
    if a.cell and a.cell not in known:
        refuse(f"unknown cell {a.cell!r}; cells are {sorted(known)}")
    if a.tap and (not a.cell or known[a.cell]["kind"] != "window"):
        refuse("--tap is for the window cells")
    kpins, manifest = preflight(a, inputs, phases)
    if a.plant_capability:
        hold({os.path.join(a.plant_capability, n): s for n, s in pins["plant"].items()})
        if a.preflight_only:
            GG.preflight_only()
        plant_capability(a, phases)
    identity = {"cell": a.cell, "arm": a.arm, "tap": a.tap, "driver_sha256": sha_file(os.path.abspath(__file__)),
                "inputs_sha256": pins["inputs"][1], "revision": REVISION}
    if resume(a.run_dir, a.cell, identity):
        sys.exit(EXIT_COMPLETE if a.preflight_only else 0)
    if a.preflight_only:
        with phases("hash checkpoint"):
            print(f"checkpoint: {hold(checkpoint_files(pins))} files equal their pins", flush=True)
        GG.preflight_only()
    run_cell(a, pins, kpins, inputs, manifest, identity, phases)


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
