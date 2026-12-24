"""Deviceless self-tests of w8a8_model.py. Run through `w8a8-model.sh selftest`: the driver's own sandbox line minus
the device binds, so no device node exists and the lock is not needed.

Every test runs once per named defect with that defect planted (must fail, on the test's own assertion), then once on
the driver as it is (must pass). The Hub kernel is never loaded:
`Hub` is replaced wherever the driver would build it.

The dry run drives the real run_cell over real transformers classes built from the tiny checkpoint. Its stand-ins:
the kernel handle (zeros), the device facts, the module census and the Triton cache content (real metadata copied
from an earlier run). It proves wiring, never arithmetic.
"""
import contextlib, functools, io, json, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w8a8_model as D  # noqa: E402

ENV = dict(os.environ)  # as the launcher set it: `import torch` adds a variable the closed environment refuses
RUN = os.environ["HOME"].rsplit("/", 1)[0]
TINY = f"{RUN}/tiny-fp8"
THIS = sys.modules[__name__]
ROOMY = (20 << 20, 90 << 30)  # GTT and MemAvailable of an idle box, so no test depends on the live one
REAL_FLAGS, CPU = dict(D.LOAD_FLAGS), {"": "cpu"}


class Reached(Exception):
    """The driver got to a step it had to refuse before."""


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def outcome(fn, *args, **kw):
    """(exit code or None, everything printed)."""
    os.environ.clear()
    os.environ.update(ENV)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            fn(*args, **kw)
            code = None
        except SystemExit as e:
            code = e.code
        except Reached as e:
            code = f"reached {e}"
    return code, out.getvalue()


def refused(where, fragment, fn, *args, **kw):
    code, out = outcome(fn, *args, **kw)
    check(code == 2 and fragment in out, f"{where}: exit {code}, wanted a refusal naming {fragment!r}; got {out[-300:]!r}")


def argv(run, *extra):
    base = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    return [x for k in ("--kernel-dir", "--list", "--lock") for x in (k, base[k])] + ["--run-dir", run, "--arm", "T", *extra]


# ---------------------------------------------------------------- the tiny checkpoint


def make_tiny(root):
    """The real config shrunk, random bf16 weights, experts and n-gram shards as e4m3 with scales, in the real
    checkpoint's names. Deterministic: the driver pins its bytes for the capability plant."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    with open(f"{D.PINS['checkpoint']}/config.json") as f:
        doc = json.load(f)
    text = doc["text_config"]
    text.update(hidden_size=256, moe_intermediate_size=128, shared_expert_intermediate_size=128, num_experts=4,
                num_experts_per_tok=2, num_hidden_layers=4, layer_types=text["layer_types"][:4], vocab_size=512,
                num_attention_heads=2, num_key_value_heads=1, head_dim=128, linear_num_key_heads=2,
                linear_num_value_heads=2, hc_lowrank=16, ple_embed_dim=256, ngram_vocab_size_base=50,
                make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2, indexer_head_dim=64, bos_token_id=1,
                eos_token_id=1)
    doc["vision_config"].update(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=256,
                                num_position_embeddings=16)
    doc.update({k: 510 for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")})
    torch.manual_seed(0)
    model = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(**{k: v for k, v in json.loads(json.dumps(doc)).items()
                                                               if k != "quantization_config"})).to(torch.bfloat16)
    model.save_pretrained(f"{root}.bf16")  # writes the checkpoint's names: per-expert tensors, n-gram shards
    from safetensors.torch import load_file
    out, f8 = {}, torch.float8_e4m3fn
    for k, v in load_file(f"{root}.bf16/model.safetensors").items():
        if ".experts." in k:
            out[k] = (v.float() * 2000).clamp(-448, 448).to(f8)
            out[k + "_scale_inv"] = torch.full((v.shape[0] // 128, v.shape[1] // 128), 1 / 2000)
        elif "ngram_embedding.shard_" in k:
            out[k] = (v.float() * 100).clamp(-448, 448).to(f8)
            out[k.split("shard_")[0] + "weight_scale"] = torch.tensor([0.01], dtype=torch.bfloat16)
        else:
            out[k] = v
    os.makedirs(root)
    save_file(out, f"{root}/model.safetensors", metadata={"format": "pt"})
    with open(f"{root}/config.json", "w") as f:
        json.dump(doc, f, sort_keys=True)
    shutil.rmtree(f"{root}.bf16")
    return {n: D.sha_file(f"{root}/{n}") for n in ("config.json", "model.safetensors")}


def tiny_pins(files):
    ids = [(7 * i + 3) % 509 for i in range(24)]
    base = {"ids": ids, "text": "tiny", "text_sha256": D.sha_text("tiny"), "source": "selftest"}
    doc = {"stop_ids": [1], "cells": {"load32": dict(base, kind="greedy", ngen=5), "code-256": dict(base, kind="window"),
                                      "real-rows": dict(base, kind="rows", ids=ids[:20], layers=[0, 3])}}
    path = f"{RUN}/tiny-inputs.json"
    with open(path, "w") as f:
        json.dump(doc, f)
    return dict(D.PINS, inputs=(path, D.sha_file(path)), checkpoint=TINY, files=files, shards=None, plant=files)


def fresh(name):
    """A run directory under the sandbox's one writable root, whose cache directories the environment names."""
    for d in ("cells", "triton-cache"):
        shutil.rmtree(f"{RUN}/{d}", ignore_errors=True)
        os.makedirs(f"{RUN}/{d}")
    for f in ("cache-manifest.json", "cache-manifest.json.new"):
        with contextlib.suppress(FileNotFoundError):
            os.remove(f"{RUN}/{f}")
    print(f"-- {name}", flush=True)


# ---------------------------------------------------------------- the tests


def synthetic(pins):
    n = 7
    result = {"ids": list(range(n + 1)), "nll": [0.1 * i + 1e-9 for i in range(n)],
              "top2": [(i, 2.5, i + 1, 2.25) for i in range(n)]}
    cell = {"kind": "window", "ids": [5, 6]}
    stamps = [("model", "m rev=r"), ("path_gate", '{"1":"GREEN"}'), ("corpus", "c sha256=s tokens=8")]
    ident = {k: "x" for k in D.IDENTITY}
    D.write_cell(RUN, "code-256", ident, D.text_files(cell, "code-256", "A", result, stamps), {}, "{}")
    return result, dict(stamps), ident


def test_header(pins):
    fresh("header round trip")
    result, stamps, _ = synthetic(pins)
    base = f"{RUN}/cells/code-256/qwen4-moe-reference-code-256"
    for suffix, want in ((".ids", result["ids"]), (".nll", result["nll"])):
        first, fields, rows = D.read_text(base + suffix)
        fields.pop(D.PROMPT_KEY, None)  # test_prompt_line's
        check(fields == stamps, f"{suffix} header fields {fields}")
        check([type(want[0])(r) for r in rows] == want, f"{suffix} rows do not round trip")
    lines = open(base + ".nll").read().splitlines()  # bin/ppl's rule, restated: this prefix or one f64, nothing else
    data = [ln for ln in lines if not ln.startswith("# rivoli-nll v1 ")]
    check(not [ln for ln in data if ln.startswith("#")], "a .nll header line that bin/ppl would parse as a number")
    check([float(x) for x in data] == result["nll"], "bin/ppl's samples differ from the NLLs")
    check(lines[0].split()[3:6] == ["backend=" + D.BACKEND, "cell=code-256", "arm=A"], f"ppl's cell label {lines[0]}")
    check(open(base + ".top2").read().splitlines()[-1] == "6 6 2.5 7 2.25 0.25", "top2 row format")


def test_resume(pins):
    fresh("resume")
    _, _, ident = synthetic(pins)
    done = f"{RUN}/cells/code-256"
    code, out = outcome(lambda: check(D.resume(RUN, "code-256", ident) is True, "a complete cell is not resumed"))
    check(code is None and "4 files re-hashed" in out, f"resume of a complete cell: {code} {out}")
    refused("another arm's cell", "['arm'] differ", D.resume, RUN, "code-256", dict(ident, arm="B"))
    with open(f"{done}/qwen4-moe-reference-code-256.nll", "a") as f:
        f.write("1.0\n")
    refused("a damaged cell", "pinned hash", D.resume, RUN, "code-256", ident)
    os.rename(done, done + ".partial")
    code, out = outcome(lambda: check(D.resume(RUN, "code-256", ident) is False, "a .partial counted as complete"))
    check(code is None and not os.path.exists(done + ".partial"), "the .partial survived")


def no_load(*_):
    raise Reached("load")


def test_wrong_hash(pins):
    fresh("refusal on a wrong hash")
    bad = "0" * 64
    real, D.load_model = D.load_model, no_load
    try:
        cases = {"checkpoint shard": dict(pins, files=dict(pins["files"], **{"model.safetensors": bad})),
                 "checkpoint config": dict(pins, files=dict(pins["files"], **{"config.json": bad})),
                 "inputs": dict(pins, inputs=(pins["inputs"][0], bad)), 
                 "shard table": dict(pins, shards=(pins["inputs"][0], bad))}
        for name, planted in cases.items():
            refused(name, "pinned hash", D.main, argv(RUN, "--cell", "code-256"), planted)
        lock, D.LOCK_SHA256 = D.LOCK_SHA256, bad
        refused("lock", "pinned hash", D.main, argv(RUN, "--cell", "code-256"), pins)
        D.LOCK_SHA256 = lock
        code, _ = outcome(D.main, argv(RUN, "--cell", "code-256"), pins)
        check(code == "reached load", f"control: with right hashes the driver must reach the load, got {code}")
    finally:
        D.load_model = real


def no_hub(*_):
    raise Reached("kernel load")


def test_wrong_path(pins):
    """The real quantizer on a box without a visible device takes its real dequantise fallback."""
    fresh("refusal on a wrong path")
    real, D.GG.Hub = D.GG.Hub, no_hub
    D.LOAD_FLAGS = dict(REAL_FLAGS, device_map=CPU)
    # warning_once is lru-cached for the process (G.DequantCapture's note): clear it so each run hears its own
    __import__("transformers").utils.logging.warning_once.cache_clear()
    try:
        refused("dequantised load", "checks [1, 2, 3, 9] are red", D.main, argv(RUN, "--cell", "code-256"), pins)
        check(os.listdir(f"{RUN}/cells") == [], "a refused path left a cell")
        check(D.GG.FG._FINEGRAINED_FP8 is None, "a refused path loaded a kernel")
        refused("plant without a device", "needs the device", D.main, argv(RUN, "--plant-capability", TINY), pins)
    finally:
        D.GG.Hub, D.LOAD_FLAGS = real, dict(REAL_FLAGS)


def test_scoring(pins):
    """The per-token loop against one full forward of the same first-party model (tiny, dequantised, CPU)."""
    import torch
    fresh("sequential scoring against a full forward")
    ids = json.load(open(pins["inputs"][0]))["cells"]["code-256"]["ids"]
    model = D.load_model(TINY, CPU)
    got = D.run_window(D.Stepper(model), ids)
    with torch.no_grad():
        full = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
    want = -torch.log_softmax(full, -1)[range(len(ids) - 1), ids[1:]]
    err = (torch.tensor(got["nll"]) - want).abs().max().item()
    shifted = (want[1:] - want[:-1]).abs().max().item()
    check(len(got["ids"]) == len(ids) and len(got["nll"]) == len(got["top2"]) == len(ids) - 1, "row counts")
    check(err < shifted / 20, f"NLL differs from the full forward by {err:.4f} (neighbour spread {shifted:.4f})")
    greedy = D.run_greedy(D.Stepper(model), ids, 4, ())
    again = D.run_window(D.Stepper(model), ids + greedy["ids"])
    check(greedy["ids"] == again["ids"][len(ids) - 1:-1], "greedy ids are not the argmax of their own prefix")


def test_cache(pins):
    fresh("the arm's Triton cache")
    cache = f"{RUN}/triton-cache"
    check(D.check_cache(RUN, cache, "window") == {}, "an empty cache is a fresh arm")
    os.makedirs(f"{cache}/k")
    with open(f"{cache}/k/a", "w") as f:
        f.write("1")
    refused("cache without manifest", "has no manifest", D.check_cache, RUN, cache, "window")
    with open(f"{RUN}/cache-manifest.json", "w") as f:
        json.dump({"files": D.cache_files(cache), "arms": ["A"], "kinds": ["rows"]}, f)
    check(D.check_cache(RUN, cache, "rows")["arms"] == ["A"], "a cache equal to its manifest is accepted")
    refused("window after real-rows", "real-rows", D.check_cache, RUN, cache, "window")
    with open(f"{cache}/k/a", "w") as f:
        f.write("2")
    refused("changed cache", "differs from its manifest", D.check_cache, RUN, cache, "rows")


class DryHub:
    """Stands for GG.Hub: installs a zero-returning handle, never opens the Hub tree."""
    kernel = None  # the Triton cache entry the "run" leaves

    def __init__(self, *_):
        import w8a8_pathgate_fixtures as F
        D.GG.FG._FINEGRAINED_FP8 = F.STUB_HANDLE
        if not os.listdir(f"{RUN}/triton-cache"):
            F._op_copy(f"{RUN}/triton-cache", self.kernel or D.G.BATCHED_KERNEL)

    def identity_faults(self):
        return []

    def entry(self, a, w, s, eids, out_dtype=None):
        return a.new_zeros(a.shape[0], w.shape[-2], dtype=out_dtype or a.dtype)

    def quant(self, a):
        import torch
        return torch.zeros(a.shape, dtype=torch.uint8), torch.zeros(a.shape[0], a.shape[1] // 128)

    def one_hot(self, a):
        return a.float()


@functools.cache  # one model for every dry run: nothing in a run changes it
def fp8_on_cpu(checkpoint, _map):
    """The FP8 module tree the device load yields: the quantizer's own replacement step, then zeros or ones."""
    import torch
    from transformers import FineGrainedFP8Config
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    real = D.load_model_real(checkpoint, CPU)  # bf16 weights outside the experts, the real I64 buffers
    cfg = Qwen4MoeConfig.from_pretrained(checkpoint)
    qc = FineGrainedFP8Config(**{k: v for k, v in cfg.quantization_config.items() if k != "quant_method"})
    cfg._experts_implementation, cfg._attn_implementation = D.G.IMPL, "eager"
    model = Qwen4MoeForConditionalGeneration(cfg).to(torch.bfloat16)
    D.GG.QZ.FineGrainedFP8HfQuantizer(qc, pre_quantized=True)._process_model_before_weight_loading(model)
    state = real.state_dict()
    for name, p in list(model.named_parameters()):
        module = model.get_submodule(name.rpartition(".")[0])
        value = state[name] if ".experts." not in name else torch.zeros(p.shape, dtype=p.dtype)
        setattr(module, name.rpartition(".")[2], torch.nn.Parameter(value, requires_grad=False))
    model.config.quantization_config = qc
    return model.eval()


@contextlib.contextmanager
def dry():
    """run_cell's stand-ins (module text)."""
    import w8a8_pathgate_fixtures as F
    from transformers.integrations import hub_kernels
    cuda, saved = D.GG.torch.cuda, (D.GG.Hub, D.load_model, D.module_census, D.G.device_facts)
    names = (cuda.get_device_name, cuda.max_memory_allocated, cuda.max_memory_reserved)
    D.load_model_real, D.load_model, D.GG.Hub = D.load_model, lambda path, _: fp8_on_cpu(path, None), DryHub
    D.module_census = lambda *_: ["dry"]
    cuda.get_device_name, cuda.max_memory_allocated, cuda.max_memory_reserved = (lambda *_: "dry"), *[lambda *_: 0] * 2
    fields = D.G.Evidence.__dataclass_fields__
    init, facts = D.G.Evidence.__init__, dict(F.CLEAN_FACTS)
    D.G.device_facts = lambda: dict(facts)
    D.G.Evidence.__init__ = lambda self, **kw: init(self, **{"facts": dict(facts), **kw})
    mapping = dict(hub_kernels._KERNEL_MODULE_MAPPING)
    hub_kernels._KERNEL_MODULE_MAPPING.clear()
    hub_kernels._KERNEL_MODULE_MAPPING[D.G.KERNEL_KEY] = F
    check("facts" in fields, "Evidence lost its facts field")
    try:
        yield
    finally:
        D.GG.Hub, D.load_model, D.module_census, D.G.device_facts = saved
        D.G.Evidence.__init__ = init
        cuda.get_device_name, cuda.max_memory_allocated, cuda.max_memory_reserved = names
        hub_kernels._KERNEL_MODULE_MAPPING.clear()
        hub_kernels._KERNEL_MODULE_MAPPING.update(mapping)
        D.GG.FG._FINEGRAINED_FP8 = None


def promote():
    os.rename(f"{RUN}/cache-manifest.json.new", f"{RUN}/cache-manifest.json")  # the launcher's step


def test_dry_run(pins):
    """run_cell end to end: two cells of one arm, a tap, resume by main, then real-rows on the same cache."""
    fresh("dry run")
    with dry():
        for extra, want in ((["load32"], [".ids", ".nll", ".top2", ".txt"]), (["code-256", "--tap"], [".ids", ".tap.bin"]),
                            (["real-rows"], [])):
            code, out = outcome(D.main, argv(RUN, "--cell", *extra), pins)
            check(code is None and "CELL COMPLETE" in out, f"dry run {extra}: exit {code}: {out[-600:]}")
            have = os.listdir(f"{RUN}/cells/{extra[0]}")
            missing = [s for s in want if f"qwen4-moe-reference-{extra[0]}{s}" not in have]
            check(not missing and "cell.json" in have, f"dry run {extra}: missing {missing} in {have}")
            promote()
        code, out = outcome(D.main, argv(RUN, "--cell", "real-rows"), pins)
        check(code == 0 and "is complete" in out, f"second call of a complete cell: {code}")
        _, h, ids = D.read_text(f"{RUN}/cells/load32/qwen4-moe-reference-load32.ids")
        check(len(ids) == 5 and h["arm"] == "T" and '"10":"GREEN"' in h["path_gate"], f"load32 header {h}")
        _, tensors = D.GG.read_back(open(f"{RUN}/cells/code-256/qwen4-moe-reference-code-256.tap.bin", "rb").read())
        check(tensors["moe_in.3"][0] == [24, 256] and len(tensors) == 12, f"tap records {sorted(tensors)}")
        meta, rows = D.GG.read_back(open(f"{RUN}/cells/real-rows/w8a8-anchor-real-rows.bin", "rb").read())
        check({"L0.x", "L0.down.acc", "L3.out"} <= set(rows) and "experts" in dict(meta)["real_rows"], "real rows")
        check(h["load_env"] == "HF_DEACTIVATE_ASYNC_LOAD=1" and h["logit_dtype"] == "torch.bfloat16"
              and h["zero_margin_positions"].split()[1:3] == ["of", "5;"], f"load32 stamps {h}")
        check(h["requested_tokens"] == "5" and h["stop_position"] == "none", f"load32 stop fields {h}")


def test_prompt_line(pins):
    """The smoke's own check: exactly one `^# prompt-ids [0-9]` line, equal to what bench.rs writes for this prompt."""
    fresh("the engine's prompt-ids line")
    with dry():
        code, out = outcome(D.main, argv(RUN, "--cell", "load32"), pins)
    check(code is None, f"exit {code} {out[-300:]}")
    with open(f"{RUN}/cells/load32/qwen4-moe-reference-load32.ids") as f:
        lines = [ln for ln in f.read().split("\n") if ln.startswith("# prompt-ids")]
    want = "# prompt-ids " + " ".join(str((7 * i + 3) % 509) for i in range(24))
    check(len(lines) == 1, f"prompt line missing or repeated: {len(lines)}")
    check(lines[0] == want, f"prompt line altered: {lines[0]!r}")


def test_stop(pins):
    """Through main, the third greedy id forced to the stop id: two ids out, the stop in the header, no forward after."""
    fresh("a stop id ends the run")
    real, seen = D.pick, []

    def third_stops(logits):
        seen.append(1)
        return (1, 9.0, 2, 8.0) if len(seen) == 3 else (len(seen) + 4, 9.0, 2, 8.0)
    D.pick = third_stops
    try:
        with dry():
            code, out = outcome(D.main, argv(RUN, "--cell", "load32"), pins)
    finally:
        D.pick = real
    check(code is None, f"exit {code} {out[-300:]}")
    base = f"{RUN}/cells/load32/qwen4-moe-reference-load32"
    _, h, ids = D.read_text(base + ".ids")
    check(ids == ["5", "6"], f"a stop id must end the run and stay out of .ids; got {ids}")
    check((h["requested_tokens"], h["stop_position"], json.loads(h["stop"])["id"]) == ("5", "2", 1), f"stop fields {h}")
    check([len(D.read_text(base + s)[2]) for s in (".nll", ".top2")] == [2, 2], "one NLL and top-2 row per id")
    check("26 forwards" in out, "24 prompt forwards and 2 more were expected")


# ---------------------------------------------------------------- the refusals added after the 2026-12-22 review


def test_sync_load(_pins):
    """What the real loader does with the variable: no thread pool, so no tensor is read ahead of its conversion."""
    fresh("synchronous load")
    from transformers import core_model_loading as L
    real, pools = L.spawn_materialize, []
    L.spawn_materialize = lambda pool, *args, **kw: (pools.append(pool), real(pool, *args, **kw))[1]
    try:
        code, _ = outcome(D.load_model, TINY, CPU)
    finally:
        L.spawn_materialize = real
    check(code is None and len(pools) > 50, f"the loader read {len(pools)} tensors through spawn_materialize")
    check(set(pools) == {None}, "the load is asynchronous")


def in_child(fn):
    """fn's exit code in a forked child: hard_exit would end the self-test itself."""
    pid = os.fork()
    if pid == 0:
        os.dup2(os.open(f"{RUN}/child.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC), 1)
        fn()
        os._exit(0)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def test_under_lock(pins):
    fresh("readings under the lock, and the sampler's floor")
    real, D.load_model = (D.load_model, D.sensors), no_load
    try:
        for name, seen, fragment in (("a tenant that came during the wait", (3 << 29, 90 << 30), "GTT under the lock"),
                                     ("memory taken during the wait", (0, 60 << 30), "MemAvailable under the lock")):
            D.sensors = lambda seen=seen: seen
            refused(name, fragment, D.main, argv(RUN, "--cell", "code-256"), pins)
        D.sensors = lambda: ROOMY  # low in the child only: this process has samplers of its own by now
        code = in_child(lambda: (setattr(D, "sensors", lambda: (0, 3 << 30)), D.Phases(), time.sleep(1)))
        check(code == 2 and "floor" in open(f"{RUN}/child.log").read(), f"sampler below the floor: exit {code}")
    finally:
        D.load_model, D.sensors = real


def test_unarmed(pins):
    fresh("no readable GTT sensor under the lock")

    def gone():
        raise OSError("no card")
    real, D.load_model, D.sensors = (D.load_model, D.sensors), no_load, gone
    try:
        refused("no GTT sensor", "guard is unarmed", D.main, argv(RUN, "--cell", "code-256"), pins)
    finally:
        D.load_model, D.sensors = real


def test_tenant(pins):
    """A tenant without a KFD entry takes 1.6 GB (the one on record) after the load; then a sensor goes blind."""
    fresh("a tenant during the run")
    real = D.sensors
    state = {"up": None}

    def seen():
        if state["up"] == "blind":
            raise OSError("gone")
        return ROOMY[0] + (state["up"] or 0), ROOMY[1]

    class Late(DryHub):
        def __init__(self, *args):
            super().__init__(*args)
            state["up"] = self.arrives
    try:
        with dry():
            D.sensors, D.GG.Hub = seen, Late
            for name, arrives, fragment in (("late tenant", 1_600_000_000, "foreign GTT tenant [before write]"),
                                            ("blind sensor", "blind", "could not read GTT")):
                fresh(name)
                state["up"], Late.arrives = None, arrives
                refused(name, fragment, D.main, argv(RUN, "--cell", "load32"), pins)
                check(not os.listdir(f"{RUN}/cells"), f"{name}: a cell was written")
    finally:
        D.sensors = real


def test_retune(pins):
    """A copied arm that leaves another cache than it was given: refused for a window, allowed for real-rows."""
    fresh("a copied arm that retunes")
    with dry():
        code, out = outcome(D.main, argv(RUN, "--cell", "load32"), pins)
        check(code is None, f"first cell: exit {code} {out[-300:]}")
        promote()
        with open(f"{RUN}/cache-manifest.json") as f:
            manifest = json.load(f)
        with open(f"{RUN}/cache-manifest.json", "w") as f:
            json.dump(dict(manifest, arms=["A"]), f)

        tuned = f"{RUN}/triton-cache/{sorted(os.listdir(f'{RUN}/triton-cache'))[0]}/{D.G.BATCHED_KERNEL}.autotune.json"

        class Retunes(DryHub):
            def __init__(self, *args):
                super().__init__(*args)
                with open(tuned, "w") as f:  # what Triton leaves when it tunes a key again
                    json.dump({"key": [8], "configs_timings": [[{}, [1.0]]]}, f)
        D.GG.Hub = Retunes
        refused("copied arm retuned", "so it is no replay", D.main, argv(RUN, "--cell", "code-256"), pins)
        check(os.listdir(f"{RUN}/cells") == ["load32"], "the retuned cell was written")
        os.remove(tuned)
        code, out = outcome(D.main, argv(RUN, "--cell", "real-rows"), pins)
        check(code is None and "CELL COMPLETE" in out, f"real-rows may compile: exit {code}")


def arm_cell(arm, origin, winner="fast", nll=(0.5,), stop=None, **identity):
    """A witnessed cell of a synthetic arm."""
    run = f"{RUN}/cmp/{arm}"
    shutil.rmtree(run, ignore_errors=True)
    tune = {"k/x.autotune.json": {"key": [8], "configs_timings": [[{"num_warps": w}, [t]] for w, t in
                                                                (("fast", 1.0 if winner == "fast" else 3.0), ("slow", 2.0))]}}
    result = {"ids": [1, 2, 3], "nll": [0.25, *nll], "top2": [(1, 2.0, 4, 1.0), (2, 2.0, 5, 1.0)]}
    ident = dict({k: "same" for k in D.IDENTITY}, arm=arm, cell="bench32", **identity)
    D.write_cell(run, "bench32", ident, D.text_files({"kind": "window", "ids": [1]}, "bench32", arm, result, [("arm", arm)]), {},
                 json.dumps({"cache_origin": origin, "autotune": tune if winner else {}, "stop": stop}))
    with open(f"{run}/cells/bench32/witness.txt", "w") as f:
        f.write("witness CLEAN\n")
    return run


def test_compare(pins):
    """Through main, as the launcher calls it."""
    fresh("compare")

    def go(control, run):
        return D.main, argv(a, "--cell", "bench32", "--compare-with", control, run), pins

    def ends(name, want, fragment, control, run):
        code, out = outcome(*go(control, run))
        check(code == want and fragment in out, f"{name}: exit {code}, wanted {want} with {fragment!r}: {out[-300:]!r}")
    a = arm_cell("A", ["A"])
    copy, own = arm_cell("Copy", ["A", "Copy"]), arm_cell("Own", ["Own"], winner="slow")
    ends("replay equal", 0, "cache origin ['A', 'Copy']", "replay", copy)
    ends("fresh equal, other winner", 0, "winners: different", "fresh", own)
    ends("same winners", 0, "NOT EXAMINED", "fresh", arm_cell("Twin", ["Twin"]))
    ends("an NLL differs", 4, "first at 1", "replay", arm_cell("Off", ["A", "Off"], nll=(0.75,)))
    refused("a copied cache as A'", "fresh control", *go("fresh", copy))
    refused("a fresh cache as the replay", "replay control", *go("replay", own))
    refused("a retuned replay", "the winners differ", *go("replay", arm_cell("Re", ["A", "Re"], winner="slow")))
    for key in ("driver_sha256", "inputs_sha256", "revision"):
        refused(f"another {key}", f"['{key}'] differ", *go("replay", arm_cell("Odd", ["A", "Odd"], **{key: "other"})))
    ends("fewer rows", 4, "2 and 1 rows, DIFFER, first at 1", "replay", arm_cell("Short", ["A", "Short"], nll=()))
    ends("another stop", 4, "stop: null and {", "replay", arm_cell("Stop", ["A", "Stop"], stop={"position": 3, "id": 1}))
    part = arm_cell("Part", ["A", "Part"])
    with open(f"{part}/cells/bench32/cell.json") as f:
        doc = json.load(f)
    del doc["files"]["qwen4-moe-reference-bench32.top2"]
    with open(f"{part}/cells/bench32/cell.json", "w") as f:
        json.dump(doc, f)
    refused("a file cell.json does not list", "nothing to compare", *go("replay", part))
    path = f"{copy}/cells/bench32/qwen4-moe-reference-bench32.nll"
    text = open(path).read()
    with open(path, "w") as f:
        f.write(text.replace("\n0.25\n", "\n0.26\n"))
    refused("a file edited after the run", "pinned hash", *go("replay", copy))
    os.remove(f"{own}/cells/bench32/witness.txt")
    refused("no witness", "no witness.txt", *go("fresh", own))
    arm_cell("A", ["A"], winner=None)
    refused("no winners", "no autotune winners", *go("fresh", arm_cell("None", ["None"], winner=None)))


def test_tie(_pins):
    """Two equal maxima: .ids and .top2 must name the smaller id, greedy must feed it, and the stamp counts it."""
    import torch
    fresh("ties")
    fed = []

    def step(token):
        fed.append(token)
        logits = torch.zeros(4096)
        logits[[4000, 7, 300]] = torch.tensor([5.0, 5.0, 5.0 if len(fed) % 2 else 4.0])
        return logits if len(fed) != 3 else logits + torch.arange(4096) / 10
    got = D.run_greedy(step, [1], 4, ())
    check(got["ids"][:2] == [7, 7] and fed[1] == 7, f"tie: greedy ids {got['ids']}, fed {fed}")
    check([t[0] for t in got["top2"]] == got["ids"], f"tie: .ids {got['ids']} and .top2 {got['top2']} disagree")
    check(got["top2"][0] == (7, 5.0, 300, 5.0) and got["top2"][1][2] == 4000, f"tie: second ids {got['top2']}")
    check(got["zero_margin"] == 3, f"tie: {got['zero_margin']} counted, 3 planted")


def launcher():
    with open(f"{D.HERE}/w8a8-model.sh") as f:
        return f.read()


def test_arm_lock(_pins):
    """The launcher's own text in a scratch tree, against a held arm: refused before any check. `preflight` and `copy`
    only: neither can reach the device, planted or not."""
    fresh("one launcher per arm")
    import fcntl
    root = f"{RUN}/launch"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(f"{root}/run/A/triton-cache")
    with open(f"{root}/w8a8-model.sh", "w") as f:
        f.write(launcher().replace("flock -w 10 ", "flock -w 1 "))  # the wait is not under test
    with open(f"{root}/run/A/cache-manifest.json", "w") as f:
        f.write("{}")

    def call(*args):
        p = subprocess.run(["bash", f"{root}/w8a8-model.sh", *args], capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr
    with open(f"{root}/run/A.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        for args in (("preflight", "A", "load32"), ("copy", "B", "A")):
            code, out = call(*args)
            check(code == 2 and "arm A is in use" in out, f"{args} on a held arm: exit {code} {out[-300:]!r}")
    code, out = call("copy", "B", "A")
    check(code == 0 and "copied from" in out, f"control, a free arm: exit {code} {out[-300:]!r}")


# ---------------------------------------------------------------- each test's defect, and the run


def shifted_window(step, ids):
    logits = [step(t) for t in ids]  # scores the token just fed, not the next one
    return D.scored([D.pick(x) for x in logits], [D.nll_of(x, t) for x, t in zip(logits, ids)][:-1])


def larger_id(logits):
    a, x, b, y = REAL_PICK(logits)
    return (b, y, a, x) if x == y else (a, x, b, y)


def silent_tick(self):
    with contextlib.suppress(OSError):
        gtt, _ = D.sensors()
        self.peak_gtt = max(self.peak_gtt, gtt)


def ignoring(fragment):
    """refuse() with one refusal taken out."""
    return lambda msg: None if fragment in msg else REAL_REFUSE(msg)


def trusting(self, _need):
    try:
        self.base_gtt, _ = D.sensors()
    except OSError:
        self.base_gtt = 0  # the unarmed guard that reads like a clean box


def unlocked():
    lines = REAL_LAUNCHER().splitlines(True)
    text = [ln for ln in lines if '/usr/bin/flock -w 10 "$fd"' not in ln]
    if len(text) != len(lines) - 1:
        raise RuntimeError("the launcher's lock line is not where this plant removes it")
    return "".join(text)


def deaf(step, ids, ngen, _stop_ids):
    return REAL_GREEDY(step, ids, ngen, ())


def common_rows(one, two):
    return next((i for i, (p, q) in enumerate(zip(one, two)) if p != q), None)


REAL_PICK, REAL_LAUNCHER, REAL_REFUSE, REAL_GREEDY = D.pick, launcher, D.refuse, D.run_greedy


def names_only(cache):
    return {os.path.relpath(os.path.join(d, f), cache): "same" for d, _, fs in os.walk(cache) for f in fs}


# (test, object, attribute, planted value, fragment of the assertion that must fail)
DEFECTS = [
    (test_header, D, "NLL", "# ", "bin/ppl"),
    (test_resume, D, "IDENTITY", (), "another arm's cell"),
    (test_wrong_hash, D, "hold", lambda files: len(files), "checkpoint shard: exit reached load"),
    (test_wrong_path, D, "CONFIG_CHECKS", (), "dequantised load: exit reached kernel load"),
    (test_scoring, D, "run_window", shifted_window, "NLL differs"),
    (test_cache, D, "cache_files", names_only, "changed cache: exit None"),
    (test_dry_run, DryHub, "kernel", "w8a8_block_dynamic_fp8_matmul_grouped_kernel", "path gate"),
    (test_prompt_line, D, "prompt_lines", lambda _: [], "prompt line missing"),
    (test_prompt_line, D, "prompt_lines", lambda ids: ["prompt-ids " + " ".join(map(str, ids[:-1]))], "line altered"),
    (test_prompt_line, D, "prompt_lines", lambda ids: ["prompt-ids " + "  ".join(map(str, ids))], "line altered"),
    (test_stop, D, "run_greedy", deaf, "a stop id must end the run"),
    (test_sync_load, D, "SYNC_LOAD", ("HF_DEACTIVATE_ASYNC_LOAD", "0"), "the load is asynchronous"),
    (test_under_lock, D, "GTT_BASELINE_MAX", 1 << 50, "came during the wait: exit reached load"),
    (test_under_lock, D, "NEED_CELL", 0, "taken during the wait: exit reached load"),
    (test_under_lock, D, "MEM_FLOOR", 0, "sampler below the floor: exit 0"),
    (test_unarmed, D.Phases, "under_lock", trusting, "no GTT sensor: exit reached load"),
    (test_tenant, D, "GTT_MARGIN", 1 << 50, "late tenant: exit None"),
    (test_tenant, D.Phases, "tick", silent_tick, "blind sensor: exit None"),
    (test_retune, D, "retuned", lambda *_: [], "copied arm retuned: exit None"),
    (test_compare, D, "origin_fault", lambda *_: None, "a copied cache as A': exit 0"),
    (test_compare, D, "best", lambda _: {"k": "same"}, "winners: different"),
    (test_compare, D, "SAME", (), "another driver_sha256: exit 0"),
    (test_compare, D, "hold", lambda files: len(files), "edited after the run: exit 4"),
    (test_compare, D, "refuse", ignoring("the winners differ"), "a retuned replay: exit 0"),
    (test_compare, D, "first_difference", common_rows, "fewer rows: exit 0"),
    (test_compare, D, "refuse", ignoring("nothing to compare"), "does not list: exit 0"),
    (test_compare, D, "refuse", ignoring("no witness.txt"), "no witness: exit 0"),
    (test_compare, D, "refuse", ignoring("no autotune winners"), "no winners: exit 0"),
    (test_tie, D, "pick", larger_id, "tie: greedy ids"),
    (test_arm_lock, THIS, "launcher", unlocked, "on a held arm"),
]


def attempt(test, pins):
    t = time.time()
    try:
        test(pins)
    except AssertionError as e:
        return str(e)
    finally:
        print(f"   {time.time() - t:.1f} s", flush=True)
    return None


def main():
    t0 = time.time()
    seen = [d for d in ("/dev/kfd", "/dev/dri") if os.path.exists(d)]
    if seen:
        sys.exit(f"selftest: device nodes {seen} are visible; run it through w8a8-model.sh selftest")
    D.sensors = lambda: ROOMY
    D.import_reviewed()
    D.heavy(D.Phases())
    files = make_tiny(TINY)
    print(f"tiny checkpoint {json.dumps(files, sort_keys=True)}", flush=True)
    failures = [] if files == D.PINS["plant"] else ["the tiny checkpoint's bytes are not PINS['plant']"]
    pins = tiny_pins(files)
    for test, owner, name, planted, fragment in DEFECTS:
        real = getattr(owner, name)
        setattr(owner, name, planted)
        try:
            err = attempt(test, pins)
        finally:
            setattr(owner, name, real)
        ok = err is not None and fragment in err
        failures += [] if ok else [f"{test.__name__} with {name}"]
        print(f"{test.__name__}, {name} planted: " + (f"red: {err[:230]}" if ok else f"NOT RED AS DECLARED: {err}"),
              flush=True)
    tests = list(dict.fromkeys(d[0] for d in DEFECTS))
    for test in tests:
        err = attempt(test, pins)
        failures += [test.__name__] if err else []
        print(f"{test.__name__}: " + (f"FAILED: {err}" if err else "green"), flush=True)
    print(f"selftest: {len(tests)} tests, {len(DEFECTS)} defects, failures {failures}, {time.time() - t0:.1f} s", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
