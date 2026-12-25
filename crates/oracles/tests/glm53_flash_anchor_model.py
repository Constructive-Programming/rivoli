#!/usr/bin/env python3
"""**Loading and running the first-party GLM-5.3-Flash (transformers 5.26.0) on CPU**: the
environment pins, the checks on how 5.26.0 loads this checkpoint, and the captured runs.

A clean capture runs the installed module untouched. A defect, and the float64 twin, run the same
source text with exact replacements: each states how often its text occurs, so an edit that no longer
matches refuses instead of leaving the reference as it was."""

import importlib.util
import inspect
import json
import pathlib
import re
import sys
import types

import torch
from safetensors.torch import load_file

import glm53_flash_anchor_tiny as tiny
from glm53_flash_anchor_taps import tapped
from qwen4_moe_anchor_env import PINNED_ENV, cpu_capability_fault, pin_threads
from redproof_lib import check

PINS = {"transformers": "5.26.0", "torch": "2.13.0+cpu"}
MODULE = "transformers.models.glm5_next.modeling_glm5_next"
# Importable, any of these can take over a function under the same call.
REPLACERS = ("kernels", "fla", "causal_conv1d", "triton")
FALLBACKS = ("causal_conv1d_update", "causal_conv1d_fn", "recurrent_kimi_delta_attention", "chunk_kimi_delta_attention")
# Stored F32 upstream, and listed in the reference's `_keep_in_fp32_modules_strict`.
STORED_FP32 = r"_hc\.(base|scale)$|\.(A_log|dt_bias|e_score_correction_bias)$"

# 23 prompt tokens: 5 whole groups against a budget of 4, and a tail of 3. The splits end at every
# residue of 4 but 0. Six decode steps close groups at 24 and at 28.
PROMPT, STEPS = 23, 6
SPLITS = {"split_a": (13, 10), "split_b": (6, 9, 8)}
TOKENS = [int(t) for t in torch.randint(1, 61, (PROMPT + STEPS,), generator=torch.Generator().manual_seed(53))]


def preflight():
    """Versions, thread and ISA pins, and that no Hub kernel or replacement package can be reached."""
    import os

    import transformers

    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    pin_threads()
    fault = cpu_capability_fault()
    check(fault is None, f"{fault}: run with {' '.join(f'{k}={v}' for k, v in PINNED_ENV.items())}")
    for key, want in (("HF_HUB_OFFLINE", "1"), ("USE_HUB_KERNELS", "NO")):
        check(os.environ.get(key) == want, f"{key} must be {want}")
    seen = {"transformers": transformers.__version__, "torch": torch.__version__}
    check(seen == PINS, f"running {seen}, pinned to {PINS}")
    reachable = [p for p in REPLACERS if importlib.util.find_spec(p)]
    check(not reachable, f"{reachable} importable: a first-party torch body could be replaced")
    check(not torch.cuda.is_available(), "a GPU is visible; this anchor is CPU only")
    module = reference()
    for name in FALLBACKS:
        hold_fallback(getattr(module, name))


def hold_fallback(function):
    """`use_kernel_func_from_hub_with_fallback` kept the torch body, read out of its own closure."""
    cells = dict(zip(function.__code__.co_freevars, (c.cell_contents for c in function.__closure__)))
    check(cells["is_new_implementation"] is False, f"{function.__name__} runs a replacement, not the torch body")


def reference():
    return importlib.import_module(MODULE)


def edited(edits):
    """The reference module with `edits` `(old, new, count)` applied to its source text."""
    if not edits:
        return reference()
    clean = reference()
    source = pathlib.Path(clean.__file__).read_text()
    for old, new, count in edits:
        check(source.count(old) == count, f"{old!r} occurs {source.count(old)} times, expected {count}")
        source = source.replace(old, new)
    module = types.ModuleType(f"{MODULE}_edited")
    module.__file__, module.__package__ = clean.__file__, clean.__package__
    sys.modules[module.__name__] = module
    exec(compile(source, clean.__file__, "exec"), module.__dict__)  # noqa: S102
    return module


# The whole reference at double precision: every in-forward fp32 cast becomes an fp64 one.
FLOAT64 = (("torch.float32", "torch.float64", 24), (".float()", ".double()", 19))


def load(directory, edits=(), dtype=torch.float32):
    """The first party's own loader on a snapshot directory, eager attention and eager experts."""
    cls = edited(edits).Glm5NextForConditionalGeneration
    model, info = cls.from_pretrained(
        directory, dtype=dtype, attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True, local_files_only=True)
    foreign = [k for k in info["missing_keys"] if not k.startswith("model.visual.")]
    check(not foreign and not info["unexpected_keys"] and not info["mismatched_keys"],
          f"load: missing {foreign}, unexpected {info['unexpected_keys']}, mismatched {info['mismatched_keys']}")
    text = model.config.text_config
    ran = (text._attn_implementation, text._experts_implementation)
    check(ran == ("eager", "eager"), f"the reference chose {ran}")
    if dtype == torch.float32:
        model = model.float()  # an fp32 load of an FP8 checkpoint leaves conv1d.weight BF16, and the convolution follows it
    return model.eval()


# How 5.26.0 loads this checkpoint.
def hold_stored_fp32(directory):
    """In a bf16 load every tensor stored F32 stays F32 and holds its stored bits. transformers issue
    50381 loaded the hyper-connection base and scale as BF16. Returns the census of held tensors and
    the dtype `conv1d.weight` got: stored BF16, listed strict, so its value is safe either way."""
    model, stored = load(directory, dtype=torch.bfloat16), load_file(pathlib.Path(directory) / tiny.SHARD)
    state = {n: p for n, p in model.state_dict().items() if "visual" not in n}
    held = {n: p for n, p in state.items() if re.search(STORED_FP32, n)}
    wanted = {upstream_name(n): p for n, p in held.items()}
    check(set(wanted) == {n for n, t in stored.items() if t.dtype == torch.float32 and "scale_inv" not in n},
          f"the reference's fp32 tensors {sorted(wanted)} are not the checkpoint's")
    lossy = [n for n, p in wanted.items() if not same_tensor(p, stored[n])]
    check(not lossy, f"stored F32 but not loaded as stored: {lossy}")
    conv = {str(p.dtype) for n, p in state.items() if n.endswith("conv1d.weight")}
    return {"stored_fp32_held": len(wanted), "conv1d_loaded_as": sorted(conv)}


def same_tensor(a, b):
    return a.dtype == b.dtype and torch.equal(a, b)


def upstream_name(name):
    name = re.sub(r"\.(attn|ffn)_hc\.(base|scale)$", r".hc_\1_\2", name)
    return name.replace(".forget_gate.", ".")


def fp8_conversion_plan(config_json, scaled):
    """The modules 5.26.0 makes FP8 for a GPU load of `config_json`, decided by its own quantizer on a
    meta model, held to `scaled`: the modules the checkpoint stores a `weight_scale_inv` for.
    transformers issue 50347 quantized `f_a_proj` and `f_b_proj`, which the checkpoint stores BF16."""
    from transformers import FineGrainedFP8Config
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

    config = reference().Glm5NextConfig.from_dict(config_json)
    quant = {k: v for k, v in config_json["quantization_config"].items() if k != "quant_method"}
    with torch.device("meta"):
        model = reference().Glm5NextForConditionalGeneration(config)
    quantizer = FineGrainedFP8HfQuantizer(FineGrainedFP8Config(**quant), pre_quantized=True)
    quantizer._process_model_before_weight_loading(model)
    made = {n for n, m in model.named_modules() if type(m).__name__.startswith("FP8") and "visual" not in n}
    check(made == scaled, f"FP8 in 5.26.0 only: {sorted(made - scaled)[:4]}; in the checkpoint only: {sorted(scaled - made)[:4]}")
    return len(made)


def scaled_modules(names):
    """The reference's module names for the stored `weight_scale_inv` tensors; experts are one module."""
    stems = (n.removesuffix(".weight_scale_inv") for n in names if n.endswith(".weight_scale_inv"))
    return {re.sub(r"\.experts\..*", ".experts", s) for s in stems}


# Runs.
def forward(model, tokens, cache):
    with torch.no_grad(), tapped(model, inspect.getfile(reference())) as taps:
        out = model(input_ids=torch.tensor([tokens]), cache=cache, use_cache=True)
    taps.put("logits", out.logits[0])
    return taps, out.cache


def runs(model):
    """Every run of one model: name -> `Taps`. Each split and the decode chain own their cache."""
    out = {}
    out["prefill"], cache = forward(model, TOKENS[:PROMPT], None)
    for step in range(STEPS):
        out[f"decode{step}"], cache = forward(model, [TOKENS[PROMPT + step]], cache)
    for name, parts in SPLITS.items():
        at, cache = 0, None
        for i, part in enumerate(parts):
            out[f"{name}{i}"], cache = forward(model, TOKENS[at:at + part], cache)
            at += part
    out["oneshot"], _ = forward(model, TOKENS, None)
    return out


def read_config(directory):
    return json.loads((pathlib.Path(directory) / "config.json").read_text())
