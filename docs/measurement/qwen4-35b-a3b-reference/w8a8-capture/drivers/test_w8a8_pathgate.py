"""CPU self-check of w8a8_pathgate (plan section 14 O3). Every check is shown green on clean runs and red under
each CPU-reachable plant. Each plant declares {check: fault-text fragment(s)}; the observed red set must equal
the declared checks AND every fragment must appear in that check's detail, so a plant that reddens the right
check for the wrong reason fails. Fixtures (tiny model, header, caches, scenario) are w8a8_pathgate_fixtures.py.

  HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \
      test_w8a8_pathgate.py

Scratch lives under plant-tmp-pathgate/, removed at exit.
"""
import os, shutil, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script dir from sys.path
import torch  # noqa: E402
from transformers.integrations import finegrained_fp8 as FG  # noqa: E402
import w8a8_pathgate as G  # noqa: E402
import w8a8_pathgate_fixtures as X  # noqa: E402
from w8a8_pathgate_fixtures import Plant  # noqa: E402

CKPT = "/var/db/rivoli/qwen4-35b-a3b-fp8-src"  # headers only
TMP = f"{HERE}/plant-tmp-pathgate"
WANT = 2 * X.LAYERS  # batched calls per forward
BATCHED_EXTRA = {"entry": "batched_matmul", "inside": True}


def _wrong_scale_shape(model):
    m = model.layers[0].mlp.experts
    m.down_proj_scale_inv = torch.nn.Parameter(torch.zeros(4, 1, 1), requires_grad=False)


def _wrong_block(model):
    model.layers[0].mlp.experts.block_size = [64, 64]


def _static_scheme(model):  # set after the run: the batched path refuses 'static' at call time (FG:544-548)
    model.layers[0].mlp.experts.activation_scheme = "static"


CLEAN = (("clean", Plant()),
         ("clean, n-gram scale loaded BF16", Plant(loaded_dtypes={X.NGRAM: torch.bfloat16})),
         ("clean, unbuilt tower in the header, skipped by prefix", Plant(visual=True, skip=("mtp.", "visual."))),
         ("clean, operator tap kernel present and allowed", Plant(cache="clean_act", allowed=frozenset({X.ACT}))))
PLANTS = (
    ("real device_facts() on the CPU venv", {1: "wrong: ['hip', 'device_count', 'arch', 'capability']"},
     Plant(real_facts=True)),
    ("torch.version.hip None only", {1: "wrong: ['hip']"}, Plant(facts={"hip": None})),
    ("arch gfx1010", {1: "wrong: ['arch']"}, Plant(facts={"arch": "gfx1010"})),
    ("capability (8, 0)", {1: "wrong: ['capability']"}, Plant(facts={"capability": [8, 0]})),
    ("two devices visible", {1: "wrong: ['device_count']"}, Plant(facts={"device_count": 2})),
    # O3's CPU row says 2, 3; with no FP8Experts no kernel entry can be called, so 5 and 6 are VACUOUS as well.
    # The dequantize is explicit, so the quantizer warns nothing (QZ:35-36) and 9 holds.
    ("FineGrainedFP8Config(dequantize=True) [O3 CPU row]",
     {2: "dequantize = True", 3: "not FP8Experts", 5: "VACUOUS", 6: "VACUOUS"}, Plant(dequantize=True)),
    ("zero experts modules [O3 CPU row]", {3: "VACUOUS: zero experts modules", 5: "VACUOUS", 6: "VACUOUS"},
     Plant(experts=False)),
    ("one experts module beyond num_hidden_layers", {3: f"count {X.LAYERS + 1} != {X.LAYERS}"},
     Plant(extra_experts=True)),
    ("an expert scale of the wrong shape", {3: "down_proj_scale_inv shape (4, 1, 1)"},
     Plant(mutate=_wrong_scale_shape)),
    ("block_size [64, 64]", {3: "block_size [64, 64]"}, Plant(mutate=_wrong_block)),
    ("activation_scheme 'static'", {3: "activation_scheme 'static'"}, Plant(after=_static_scheme)),
    ("experts_implementation grouped_mm (CPU half; 8 is the device half)",
     {4: "not batched_mm", 5: (f"batched 0 != {WANT}", f"grouped {WANT}")}, Plant(impl="grouped_mm")),
    ("experts_implementation eager (CPU half)", {4: "not batched_mm", 5: (f"batched 0 != {WANT}", "matmul_2d")},
     Plant(impl="eager")),
    ("a forward that routes nothing [O3 CPU row]", {5: "VACUOUS: zero routed rows"}, Plant(tokens=0)),
    ("counters bound where the model does not look",
     {5: "VACUOUS: no forward made a batched call", 6: "VACUOUS: zero counted calls"}, Plant(stale=True)),
    ("counters not uninstalled", {5: "counters not uninstalled"}, Plant(keep_installed=True)),
    ("one grouped call beside a full batched count", {5: "forward 0: grouped 1"},
     Plant(extra={"entry": "grouped_matmul", "inside": True})),
    ("one batched call with block_size None (tensor-wide)", {5: "forward 0: tensor_wide 1"},
     Plant(extra=dict(BATCHED_EXTRA, block=None))),
    ("one batched call with a BF16 scale", {5: "forward 0: non_fp32_scale 1", 6: "'scale': 'bfloat16'"},
     Plant(extra=dict(BATCHED_EXTRA, scale=torch.bfloat16))),
    ("one batched call with e5m2 weights", {5: f"forward 0: batched {WANT + 1} != {WANT}",
                                            6: "'weight': 'float8_e5m2'"},
     Plant(extra=dict(BATCHED_EXTRA, weight=torch.float8_e5m2))),
    ("one batched call outside the forward brackets", {5: "1 calls outside begin/end_forward"},
     Plant(extra={"entry": "batched_matmul", "inside": False})),
    ("fp16 input seen by the batched entry", {6: "'input': 'float16'"}, Plant(dtype=torch.float16)),
    ("use_kernels True", {7: "use_kernels True"}, Plant(use_kernels=True)),
    ("extra kernel-mapping key", {7: "'deep-gemm'"}, Plant(mapping={"deep-gemm": None})),
    ("kernel-mapping value is not a module", {7: "is a module: False"}, Plant(mapping={G.KERNEL_KEY: None})),
    ("cache holds a grouped kernel", {8: f"forbidden kernels ['{X.GROUPED}']"}, Plant(cache="grouped")),
    ("lone grouped .hsaco beside the clean batched entry", {8: (f"forbidden kernels ['{X.GROUPED}']",
                                                                "stage files without their json")},
     Plant(cache="lone_hsaco")),
    ("the probes' real cache (grouped + driver kernels)", {8: ("forbidden kernels", "outside the closed set")},
     Plant(cache="real")),
    ("empty cache", {8: "VACUOUS: empty cache"}, Plant(cache="empty")),
    ("unknown file in an entry", {8: "unknown files ['notes.txt']"}, Plant(cache="unknown_file")),
    ("batched kernel compiled for gfx1010", {8: "arch ['gfx1010']"}, Plant(cache="wrong_arch")),
    ("metadata name differs from its file", {8: "metadata name"}, Plant(cache="name_mismatch")),
    ("batched kernel absent from a non-empty cache", {8: "batched kernel absent"},
     Plant(cache="act_only", allowed=frozenset({X.ACT}))),
    ("driver kernel in the cache", {8: "kernels outside the closed set ['dot_kernel']"}, Plant(cache="dot")),
    ("allowed_extra_kernels beyond the act-quant tap", {8: "refused"}, Plant(allowed=frozenset({"dot_kernel"}))),
    ("dequantise warning emitted on the quantizer's logger", {9: "1 dequantise warnings"}, Plant(warn=True)),
    ("quantizer logger disabled while the capture is open", {9: "capture cannot vouch"}, Plant(deaf=True)),
    ("one expert scale stored BF16 in the header", {10: "elements per dtype"},
     Plant(header_dtypes={"layers.0.mlp.experts.0.down_proj.weight_scale_inv": torch.bfloat16})),
    ("n-gram scale loaded F16", {10: "ngram_embedding.weight_scale loaded"},
     Plant(loaded_dtypes={X.NGRAM: torch.float16})),
    ("n-gram scale stored F32", {10: "ngram_embedding.weight_scale stored"},
     Plant(header_dtypes={X.NGRAM: torch.float32})),
    ("balanced reassignment: 1000 F32->BF16, 600+400 BF16->F32", {10: "2 non-expert tensors not BF16"},
     Plant(header_dtypes={"norm_a": torch.float32}, loaded_dtypes={"norm_b": torch.float32,
                                                                   "norm_c": torch.float32})),
    ("index lists a tensor no header holds", {10: "index lists"}, Plant(index_extra=True)),
    ("unbuilt tower in the header, not skipped", {10: "elements per dtype"}, Plant(visual=True)),
    ("unbuilt MTP tower not skipped", {10: "elements per dtype"}, Plant(skip=())),
    ("a built module skipped by prefix", {10: "elements per dtype"}, Plant(skip=("mtp.", "norm_a"))),
)
# operator mode: (label, experts modules, expected batched calls per forward, {check: fragment})
OPERATOR_PLANTS = (
    ("operator mode: expected batched count wrong", 2, 5, {5: "batched 4 != 5"}),
    ("operator mode: zero experts modules", 0, 4, {3: "VACUOUS: zero experts modules", 4: "VACUOUS",
                                                   5: "VACUOUS", 6: "VACUOUS"}),
)
DEVICE_OWED = (
    "torch.cuda.get_device_capability patched to (8, 0) during a tiny load -> 2, with 9 catching the warning",
    "experts_implementation='grouped_mm' on the device -> 4, 5, 8 (8 needs the real compile)",
    "experts_implementation='eager' on the device -> 5",
    "check 8 green on a real fresh cache (batched kernel compiled for gfx1151, nothing else)",
    "check 5 batched == 2 x 40 and check 3 count == 40 on the real model",
    "check 10 on the real loaded model against the real headers (skip mtp.), n-gram scale dtype recorded (E6)",
    "operator mode on the operator-golden arm (X1 arm 2)",
)


def _judge(label, declared, observed, verdict):
    assert observed == set(declared), (label, sorted(declared), sorted(observed),
                                       {n: v["detail"] for n, v in verdict.items() if v["ok"] is False})
    for n, frags in declared.items():
        for frag in (frags,) if isinstance(frags, str) else frags:
            assert frag in verdict[n]["detail"], (label, n, frag, verdict[n]["detail"])
    shown = verdict[min(declared)]["detail"]
    print(f"plant {label}: RED {sorted(observed)} == declared, text matched  [{shown[:80]}]")


def run_clean(caches):
    stamps = []
    for label, plant in CLEAN:
        observed, verdict, counters = X.scenario(plant, caches, TMP)
        assert observed == set(), (label, {n: v["detail"] for n, v in verdict.items() if v["ok"] is False})
        assert [t["batched"] for t in counters.forwards] == [WANT] * X.FORWARDS, counters.forwards
        assert FG._FINEGRAINED_FP8 is X.STUB_HANDLE  # uninstall restored the original object
        stamps.append(G.stamp(verdict))
        print(f"{label}: GREEN 10/10  stamp {stamps[-1][1][:16]}  check 3: {verdict[3]['counts']}")
    assert len({s for _, s in stamps}) == len(CLEAN)  # n-gram dtype, skips and cache contents are stamped
    assert G.stamp(X.scenario(Plant(), caches, TMP)[1]) == stamps[0], "stamp not deterministic"
    print("stamp deterministic across two clean runs")


def run_operator(caches):
    observed, verdict, _ = X.operator_scenario(2, WANT, caches)
    assert observed == set(), {n: v["detail"] for n, v in verdict.items() if v["ok"] is False}
    assert [n for n, v in verdict.items() if v["ok"] is None] == list(G.MODEL_ONLY)
    assert all(verdict[n]["status"] == G.NOT_APPLICABLE for n in G.MODEL_ONLY)
    assert G.NOT_APPLICABLE in G.stamp(verdict)[0]
    print(f"operator mode clean: GREEN on 1-6, 8, 9; 7 and 10 stamped {G.NOT_APPLICABLE!r}")
    for label, count, expected, declared in OPERATOR_PLANTS:
        observed, verdict, _ = X.operator_scenario(count, expected, caches)
        _judge(label, declared, observed, verdict)


def run_plants(caches):
    for label, declared, plant in PLANTS:
        observed, verdict, _ = X.scenario(plant, caches, TMP)
        _judge(label, declared, observed, verdict)


def _refused(fn, what):
    try:
        fn()
    except RuntimeError as e:
        print(f"{what} refused: {e}")
        return
    raise AssertionError(f"{what} accepted")


def run_handle_contract():
    FG._FINEGRAINED_FP8 = None
    _refused(lambda: G.install_counters(FG), "install before the lazy load")
    FG._FINEGRAINED_FP8 = X.STUB_HANDLE
    c = G.install_counters(FG)
    assert FG._FINEGRAINED_FP8 is c.wrapper and c.wrapper is not X.STUB_HANDLE
    c.uninstall()
    assert FG._FINEGRAINED_FP8 is X.STUB_HANDLE
    _refused(c.uninstall, "second uninstall")


def run_real_data(caches):
    real = caches["real"]
    print(f"real cache census: {real['entries']} entries, kernels {real['kernels']}, orphans {len(real['orphans'])}, "
          f"arch {real['arch']}")
    if not os.path.isdir(CKPT):
        print(f"real checkpoint header: NOT EXAMINED ({CKPT} absent)")
        return
    h = G.header_census(CKPT, ("mtp.",))
    assert h["tensors"] == 64361 and not h["faults"] and h["named"]["ngram_embedding.weight_scale"][0][1] == "BF16", h
    print(f"real checkpoint header (mtp. skipped): {h['files']} files, {h['tensors']} tensors, elements "
          f"{h['elements']}, skipped {h['skipped']}")


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    try:
        caches = X.make_caches(TMP)
        run_handle_contract()
        run_clean(caches)
        run_operator(caches)
        run_plants(caches)
        run_real_data(caches)
        print("DEVICE-ONLY plants owed to the golden arm:\n  " + "\n  ".join(DEVICE_OWED))
        print(f"{len(PLANTS) + len(OPERATOR_PLANTS)} plants, {len(CLEAN) + 1} clean runs")
        print("ALL PLANTS RED, CLEAN GREEN")
    finally:
        FG._FINEGRAINED_FP8 = None
        shutil.rmtree(TMP, ignore_errors=True)
        assert not os.path.exists(TMP)


if __name__ == "__main__":
    main()
