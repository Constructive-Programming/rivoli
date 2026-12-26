"""CPU self-test of the GLM-5.3-Flash reference driver on the vendored tiny snapshot and on real checkpoint tensors. No
device, no Hub kernel.

THE STAND-IN IS NOT THE KERNEL. The Hub kernel needs a GPU, so here `Dequantising` takes its place in transformers' own
handle: weight = code x scale in fp32, activations NOT quantised. It lets the first party's FP8Linear and FP8Experts run
on a CPU, so what this file proves is the loading, the cast, the loop and the files, never the W8A8 arithmetic. The path
checks of the device run (driver.py check_calls, check_cache) are what holds that.

Each comparison is shown red by a plant before its green counts. `selftest.py real` reads /var/db/rivoli/glm-5.3-flash
and needs about 6 GB of free memory; without an argument only the vendored snapshot is read."""
import contextlib, copy, dataclasses, importlib.util, json, os, sys, tempfile, types
from unittest import mock

import torch
from transformers.integrations import finegrained_fp8 as FG
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory out
import driver
import layer_major as LM

TINY = os.path.join(driver.ORACLES, "glm53-flash-tiny", "fp8-1")
GOLDEN = os.path.join(driver.ORACLES, "glm53-flash-anchor-fp8-1.bin")
CPU_FLAGS = dict(driver.LOAD_FLAGS, device_map={"": "cpu"})
IDS = [[int(t) for t in torch.randint(1, 61, (n,), generator=torch.Generator().manual_seed(n))] for n in (35, 23, 8)]


def dequantised(weight, scale, block):
    spread = scale.repeat_interleave(block[0], -2).repeat_interleave(block[1], -1)
    return weight.float() * spread[..., :weight.shape[-2], :weight.shape[-1]]


class Dequantising:
    """CPU STAND-IN, self-test only: see the module text."""

    @staticmethod
    def matmul(a, weight, scale, block_size, output_dtype, activation_scale=None):
        return (a.float() @ dequantised(weight, scale, block_size).T).to(output_dtype)

    @staticmethod
    def batched_matmul(a, weight, scale, block_size=None, expert_ids=None):
        w = dequantised(weight, scale, block_size)
        return torch.stack([row.float() @ w[e].T for row, e in zip(a, expert_ids.tolist())]).to(a.dtype)

    @staticmethod
    def grouped_matmul(*_, **__):
        raise AssertionError("the grouped kernel is not on this path")


@contextlib.contextmanager
def stand_in():
    handle = FG.FineGrainedFP8(Dequantising.matmul, Dequantising.batched_matmul, Dequantising.grouped_matmul)
    with mock.patch.object(FG, "_FINEGRAINED_FP8", handle), \
            mock.patch.object(FineGrainedFP8HfQuantizer, "validate_environment", lambda *_, **__: None):
        yield


def refuses(what, call):
    """`call` must raise Refused; a plant that is accepted ends the self-test."""
    try:
        call()
    except LM.Refused as why:
        print(f"RED as wanted, {what}: {str(why)[:150]}")
        return
    raise AssertionError(f"accepted: {what}")


def own_forward(sequences):
    """The first party's whole load and its own forward, after the same cast."""
    cls = LM.glm.Glm5NextForConditionalGeneration
    # The snapshot has no vision tower, and torch cannot draw random FP8 weights for it. It never runs.
    with mock.patch.object(cls, "_initialize_missing_keys", lambda *_: None):
        model, info = cls.from_pretrained(TINY, output_loading_info=True, **CPU_FLAGS)
    assert all(k.startswith("model.visual.") for k in info["missing_keys"]), info
    driver.D.to_fp32(model)
    with torch.no_grad():
        return [model(input_ids=torch.tensor([ids]), use_cache=False).logits[0] for ids in sequences]


def layer_major(sequences, spoil=lambda model: None):
    model, config = LM.plan(TINY, CPU_FLAGS)
    checkpoint = LM.Checkpoint(TINY, model.config.text_config.num_hidden_layers)
    LM.check_fp8_plan(model, checkpoint)
    spoil(model)

    def part(name):
        return LM.Part(model, config, checkpoint, name, driver.D.to_fp32)
    out = list(LM.run(model, part, sequences, "cpu"))
    assert all(p.is_meta for p in model.parameters()), "a part was not freed"
    return out


def equal(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


def test_layer_major():
    with stand_in():
        want, got = own_forward(IDS), layer_major(IDS)
        assert equal(got, want), "layer-major differs from the model's own forward"
        print(f"layer-major == own forward, bitwise: {sum(w.numel() for w in want)} logits of {len(IDS)} sequences")
        real = LM.Loop.step

        def unmasked(loop, layer, kind, device):  # one unit in the last place of one residual value, after layer 0
            real(loop, layer, kind, device)
            loop.hidden[0, 0, 0, 0] = torch.nextafter(loop.hidden[0, 0, 0, 0], torch.tensor(9e9))
        with mock.patch.object(LM.Loop, "step", unmasked):
            assert not equal(layer_major(IDS), want), "one ulp per layer was not seen"
        print("RED as wanted: one ulp on one residual value per layer")

        def drop_layer(model):
            model.model.language_model.config.num_hidden_layers = 1
        assert not equal(layer_major(IDS, drop_layer), want), "a missing layer was not seen"
        print("RED as wanted: the last layer left out")
    return want


def test_golden():
    """Against the vendored anchor: the first party's dequantised load, another arithmetic path to the same numbers."""
    meta, tensors = driver.CONTAINER.read_golden(GOLDEN)
    shape, values = tensors["prefill.logits"]
    want = torch.tensor(values).view(shape)
    ids = json.loads(meta["tokens"])[:shape[0]]
    with stand_in():
        got, = layer_major([ids])
        other, = layer_major([ids[1:] + ids[:1]])
    gaps = [((x - want).abs().max() / want.abs().max()).item() for x in (got, other)]
    assert gaps[0] < 1e-5 < gaps[1], gaps
    print(f"vendored fp8-1 prefill logits: relative gap {gaps[0]:.2e}; rotated ids give {gaps[1]:.2e}")


def test_deep_loop():
    """The tiny snapshot has one indexed layer. Random weights with three, one of them "shared", hold that `run` hands the selection on."""
    with open(os.path.join(TINY, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    del raw["quantization_config"]
    kinds = ["linear_attention"] * 2 + ["deepseek_sparse_attention"] * 2 + ["linear_attention", "deepseek_sparse_attention"]
    raw["text_config"].update(num_hidden_layers=len(kinds), layer_types=kinds, mlp_layer_types=["dense"] + ["sparse"] * 5,
                              indexer_types=["full"] * 3 + ["shared"] + ["full"] * 2)
    config = LM.glm.Glm5NextConfig.from_dict(raw)
    config._attn_implementation = "eager"
    torch.manual_seed(5)
    model = LM.glm.Glm5NextForConditionalGeneration(config).float().eval()
    with torch.no_grad():
        want = [model(input_ids=torch.tensor([ids]), use_cache=False).logits[0] for ids in IDS]

    def part(name):
        return contextlib.nullcontext(model.get_submodule(name))
    assert equal(list(LM.run(model, part, IDS, "cpu")), want), "six layers: layer-major differs"
    real = LM.Loop.step

    def forgetful(loop, *args):
        loop.topk = None
        real(loop, *args)
    with mock.patch.object(LM.Loop, "step", forgetful):
        try:
            red = not equal(list(LM.run(model, part, IDS, "cpu")), want)
        except (ValueError, TypeError, AttributeError) as why:
            red = str(why)
    assert red, "a lost selection was not seen"
    print(f"RED as wanted: the selection not handed on ({red})")
    print("six random layers, three indexed: layer-major == own forward, bitwise")


def test_known_issues():
    """transformers 50347 and 50381, planted; and a tensor the checkpoint lacks."""
    with stand_in():
        model, config = LM.plan(TINY, CPU_FLAGS)
        checkpoint = LM.Checkpoint(TINY, model.config.text_config.num_hidden_layers)
        layer = LM.TEXT + "layers.0"
        LM.check_fp8_plan(model, checkpoint)
        gate = model.get_submodule(layer + ".self_attn.forget_gate")
        kept, gate.f_a_proj = gate.f_a_proj, copy.deepcopy(model.get_submodule(layer + ".mlp.gate_proj"))
        refuses("50347, f_a_proj planned as FP8", lambda: LM.check_fp8_plan(model, checkpoint))
        gate.f_a_proj = kept
        kinds = LM.Part(model, config, checkpoint, layer, driver.D.to_fp32).load()
        print(f"layer 0 as loaded: {dict(kinds)}")

        model, config = LM.plan(TINY, CPU_FLAGS)
        strict = {k: v for k, v in config.dtype_plan.items() if "_hc" not in k}
        assert len(strict) < len(config.dtype_plan), config.dtype_plan
        config = dataclasses.replace(config, dtype_plan=strict)
        hc = model.get_submodule(layer).attn_hc
        for name in ("base", "scale"):
            setattr(hc, name, torch.nn.Parameter(getattr(hc, name).to(torch.bfloat16)))
        refuses("50381, hc base and scale loaded bf16", LM.Part(model, config, checkpoint, layer, driver.D.to_fp32).load)

        model, config = LM.plan(TINY, CPU_FLAGS)
        part = LM.Part(model, config, checkpoint, layer, driver.D.to_fp32)
        part.stored.pop(layer + ".input_layernorm.weight")
        refuses("a tensor missing from the checkpoint", part.load)
        part = LM.Part(model, config, checkpoint, layer, lambda module: None)
        refuses("the cast left out", part.load)


def test_files():
    """Every file reads back through the parity gate's own readers, and a reply keeps its meaning."""
    spec = importlib.util.spec_from_file_location("score", os.path.join(driver.REPO, "tests", "qwen-parity-score.py"))
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    import pathlib
    torch.manual_seed(3)
    logits = torch.randn(12, 40)
    stop = driver.stop_ids()
    fields = [("execution", driver.EXECUTION), ("pipeline", "fp32")]
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        cell = driver.Cell("w01-x", "window", list(range(12)), "text", "t.txt", 0, "")
        driver.write(tmp, cell, driver.score(cell, logits, stop), fields, "{}")
        out = pathlib.Path(tmp) / "cells" / "w01-x"
        ids = score.ids_of(out / "w01-x.ids")
        assert ids == logits.argmax(-1).tolist() and len(score.column(out / "w01-x.nll", float)) == 11
        nll = torch.nn.functional.cross_entropy(logits[:-1], torch.arange(1, 12), reduction="none").tolist()
        assert max(abs(a - b) for a, b in zip(nll, score.column(out / "w01-x.nll", float))) < 1e-5

        reply = logits[3:8].argmax(-1).tolist()  # prompt of 4 ids, reply of 5, then the reference's next choice
        engine = os.path.join(tmp, "p1-x.ids")
        ids = [1, 2, 3, 4] + reply
        with open(engine, "w") as f:
            f.write("# rivoli-ids v1 backend=rocm mode=x tokens=5\n# prompt-ids 1 2 3 4\n" + "".join(f"{i}\n" for i in reply))
        cell = driver.greedy_cell(engine)
        assert (cell.ids, cell.prompt) == (ids, 4)
        for stops, rows in (({logits[8].argmax().item()}, 5), (set(), 6)):
            result = driver.score(cell, logits[:9], stops)
            assert result["ids"][:5] == reply and len(result["ids"]) == rows and bool(result["stop"]) == (rows == 5)
        cell = cell._replace(name="p2-x")
        driver.write(tmp, cell, driver.score(cell, logits[:9], {logits[8].argmax().item()}), fields, "{}")
        out = pathlib.Path(tmp) / "cells" / "p2-x"
        assert score.prompt_ids(out / "p2-x.ids") == ["1", "2", "3", "4"]
        assert len(score.margins(score.MEMBERS["glm53-flash"], out, "p2-x")) == 6
        wrong = [(i + 1) % 40 for i in reply]
        split = driver.score(cell._replace(ids=[1, 2, 3, 4] + wrong), logits[:9], set())
        assert split["ids"][:5] == reply != wrong, "the rows are the reference's choice, not the engine's"
    print("files: window and reply read back through tests/qwen-parity-score.py; a wrong reply shows as a split")


def tap_gaps(records, golden):
    """{name: relative gap} of every tap the vendored anchor also holds; integers must be equal."""
    gaps = {}
    for name, got in records.items():
        if "prefill." + name in golden:
            shape, values = golden["prefill." + name]
            want = torch.tensor(values, dtype=torch.float64).view(got.shape)
            finite = want.isfinite()
            gap = ((got.double() - want)[finite].abs().max() / want[finite].abs().max().clamp_min(1e-30)).item()
            gaps[name] = gap if got.is_floating_point() else float(gap > 0)
    return gaps


def test_tap():
    """The tap on the anchor's own prompt: every tap both hold agrees, and the file reads back to the bit."""
    meta, golden = driver.CONTAINER.read_golden(GOLDEN)
    ids = json.loads(meta["tokens"])[:int(meta["prompt"])]
    with stand_in(), tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        model, config = LM.plan(TINY, CPU_FLAGS)
        checkpoint = LM.Checkpoint(TINY, model.config.text_config.num_hidden_layers)

        def tap(tokens):
            return driver.tapped_run(
                model, lambda n: LM.Part(model, config, checkpoint, n, driver.D.to_fp32), tokens, "cpu")
        records, logits = tap(ids)
        assert equal([logits], layer_major([ids])), "tapping moves the logits"
        path = os.path.join(tmp, "tap.bin")
        driver.write_tap(path, [("ids", " ".join(map(str, ids)))], records)
        back = driver.CONTAINER.read_golden(path)[1]
        for name, t in records.items():
            assert torch.equal(torch.tensor(back[name][1], dtype=t.dtype).view(t.shape), t.contiguous()), name
        wanted = {f"layers.{i}.{f}" for i, fs in ((0, driver.TAP_ALWAYS[:3]), (1, driver.TAP_ALWAYS)) for f in fs}
        assert wanted | {"layers.1.moe.routed", "logits"} <= records.keys(), sorted(records)
        gaps, planted = tap_gaps(records, golden), tap_gaps(tap(ids[::-1])[0], golden)
    worst = max(gaps, key=gaps.get)
    seen = min(planted[n] for n in ("layers.1.layer_out", "logits"))
    assert len(gaps) == 14 and gaps[worst] < 1e-4 < seen, (len(gaps), worst, gaps[worst], seen)
    print(f"tap: {len(records)} tensors read back bitwise; {len(gaps)} also in the vendored anchor, worst gap {worst} {gaps[worst]:.2e}; "
          "reversed ids are seen")


def test_fix_launch():
    """One of twelve configurations is kept, on the one object, before anything was tuned; anything else is refused."""
    def tuner(stages=(2, 3, 4), cache=()):
        return types.SimpleNamespace(cache=dict(cache), configs=[types.SimpleNamespace(num_warps=w, num_stages=s, kwargs={})
                                                                  for w in (2, 4, 8, 16) for s in stages])

    def fix(*tuners, choice=driver.LAUNCH):
        fakes = {f"fake{i}": types.SimpleNamespace(**{driver.BATCHED: t}) for i, t in enumerate(tuners)}
        with mock.patch.dict(sys.modules, fakes):
            driver.fix_launch(choice)
    one = tuner()
    fix(one, one)  # the same object under two modules
    assert [(c.num_warps, c.num_stages) for c in one.configs] == [(4, 2)]
    for plant, call in (("a configuration the kernel lacks", lambda: fix(tuner(), choice="4x5")), ("no kernel", fix),
                        ("two kernels", lambda: fix(tuner(), tuner())), ("another list", lambda: fix(tuner(stages=(2, 3)))),
                        ("a kernel already tuned", lambda: fix(tuner(cache={1: 2}.items())))):
        try:
            call()
        except SystemExit as stop:
            assert stop.code == 2
        else:
            raise AssertionError(f"accepted: {plant}")
    print("launch: one configuration kept; five faults refused")


def test_run():
    """driver.run from the plan to the files, with the device facts, the Hub handle, the caches and torch.cuda replaced.
    The counters are the real ones, so a call that is missed or narrowed is refused."""
    driver.B.import_reviewed()
    phases = driver.B.Phases()
    phases.base_gtt = phases.peak_gtt = 0
    cells = [driver.Cell("w01-x", "window", IDS[0], "a", "a.txt", 0, ""), driver.Cell("w02-x", "window", IDS[1], "b", "b.txt", 0, "")]
    a = types.SimpleNamespace(mode="windows", kernel_dir=None, batched_launch=driver.LAUNCH)
    cuda = {n: mock.Mock(return_value=0) for n in ("synchronize", "max_memory_reserved", "empty_cache")}
    with stand_in(), tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp, \
            mock.patch.multiple(driver, CHECKPOINT=TINY, LOAD_FLAGS=CPU_FLAGS, DEVICE="cpu", check_device=dict, check_hub=lambda *_: None,
                                fix_launch=lambda choice: choice,
                                check_cache=dict, check_modules=lambda *_: 0, cells_of=lambda _a: cells, stop_ids=set), \
            mock.patch.multiple(torch.cuda, **cuda), mock.patch.object(phases, "under_lock", lambda _need: None), \
            mock.patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
        driver.B.heavy(phases)
        # The snapshot's 128 x 128 weights span one block, which the real kernel would send down its tensor-wide route.
        with mock.patch.object(driver.B.G, "_route", lambda *_: "block"):
            a.run_dir = os.path.join(tmp, "run")
            driver.run(a, None, phases)
            made = sorted(os.listdir(os.path.join(a.run_dir, "cells", "w02-x")))
            assert made == ["cell.json", "stamp.json", "w02-x.ids", "w02-x.nll", "w02-x.top2", "w02-x.txt"], made
            rows = driver.B.read_text(os.path.join(a.run_dir, "cells", "w01-x", "w01-x.nll"))[2]
            want = driver.score(cells[0], layer_major(IDS[:1])[0], set())["nll"]
            assert [float(r) for r in rows] == want
            a.run_dir, a.mode = os.path.join(tmp, "tap"), "tap"
            with mock.patch.object(driver, "cells_of", lambda _a: cells[:1]):
                driver.run(a, None, phases)
            a.run_dir, a.mode = os.path.join(tmp, "red"), "windows"
            narrowed = mock.patch.object(driver.D, "to_fp32", lambda module: None)
            with narrowed:
                refuses("a run without the cast", lambda: driver.run(a, None, phases))
        for plant, route in (("tensor-wide calls", lambda *_: "tensor_wide"),):
            with mock.patch.object(driver.B.G, "_route", route):
                try:
                    driver.run(a, None, phases)
                    raise AssertionError(f"accepted: {plant}")
                except SystemExit as stop:
                    assert stop.code == 2
        assert not os.path.exists(a.run_dir), "a refused run wrote a file"
    print("run: windows and tap end to end on the stand-in; a narrowed or misrouted run is refused and writes nothing")


def test_real_checkpoint():
    """The real checkpoint, on the CPU: the FP8 plan of all layers, then small layers loaded for real."""
    with stand_in():
        model, config = LM.plan(driver.CHECKPOINT, CPU_FLAGS)
        checkpoint = LM.Checkpoint(driver.CHECKPOINT, model.config.text_config.num_hidden_layers)
        print(f"real checkpoint: {LM.check_fp8_plan(model, checkpoint)} FP8 modules planned == stored")
        driver.check_config(model)
        for name in ("layers.0", "norm"):
            part = LM.Part(model, config, checkpoint, LM.TEXT + name, driver.D.to_fp32)
            print(f"real {name} as loaded: {dict(part.load())}")
            part.free()
        # A layer with experts is 7 GB: its other tensors carry the indexer and the gate, so only the experts are left out.
        part = LM.Part(model, config, checkpoint, LM.TEXT + "layers.3", driver.D.to_fp32)
        part.stored = {k: s for k, s in part.stored.items() if ".experts." not in k or "shared_experts" in k}
        del part.module.mlp.experts
        print(f"real layers.3 without its experts, as loaded: {dict(part.load())}")


def main():
    LM.check_fallbacks()
    if sys.argv[1:] == ["real"]:
        test_real_checkpoint()
    else:
        for test in (test_layer_major, test_golden, test_deep_loop, test_known_issues, test_files, test_tap,
                     test_fix_launch, test_run):
            test()
    print("SELF-TEST GREEN")


if __name__ == "__main__":
    main()
