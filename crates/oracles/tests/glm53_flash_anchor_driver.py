#!/usr/bin/env python3
"""**Captures the GLM-5.3-Flash anchor**: per variant and weight draw a tiny snapshot directory and one
golden, and one JSON pin with the fp32 floors, the defect matrix and the policy they imply.
`glm53-flash-anchor.sh` is the command line; `docs/measurement/glm53-flash-reference/anchor.md` the record.

Floor per tap family, the larger of two measurements over draws, variants and runs:

* `fp64` - the captured fp32 run against the same source at double precision;
* `path` - a cached run (decode, or a split prefill) against the one-shot run of the same tokens. For
  the recurrence these are two implementations, the chunked and the per-token one.

Both are whole-model distances, so they carry upstream drift: an upper bound on what a correct kernel
fed the golden's own inputs needs. `bf16` is not a floor: it is how far the first party's own
bf16 run, the real model's dtype, lands from the fp32 one."""

import argparse
import hashlib
import inspect
import json
import pathlib

import torch
from safetensors import safe_open

import glm53_flash_anchor_model as model_lib
import glm53_flash_anchor_tiny as tiny
import glm_anchor_lib as container
from glm53_flash_anchor_defects import DEFECTS, distance, judge
from glm53_flash_anchor_taps import split_name
from redproof_lib import check

container.MAGIC = b"RIVG5GLD"  # the container is model-agnostic, the magic is not
# Two draws per variant, searched among salts 1..240 on three conditions: no expert or group choice sits
# closer to a tie than `MIN_GAP`; the first party's bf16 run chooses as its fp32 run does, so a correct
# engine that rounds to bf16 is not failed by a coin toss; every planted defect reaches the logits.
SALTS = {
    "bf16": ("glm53-flash-anchor-155", "glm53-flash-anchor-4"),
    "fp8": ("glm53-flash-anchor-191", "glm53-flash-anchor-145"),
}
FLOOR_MULT, REL_MARGIN = 10.0, 297.0  # `common/tolerance.rs`'s rule
MIN_GAP = 4e-3
WIDEST_FLOOR = 1e-4  # a wider one means a run was not at its stated precision, not rounding
GOLDEN_STEM = "glm53-flash-anchor"
# What a golden keeps. Everything is captured and scored; the files hold what a later test reads.
OUTPUTS = (
    "attn.out", "dense.gate", "dense.up", "mlp.out", "layer_out", "indexer.selected", "router.ids", "router.weights",
    "hc_head", "norm", "logits",
)
FULL_LAYERS = (1, 2)
LAST_PARTS = tuple(f"{name}{len(parts) - 1}" for name, parts in model_lib.SPLITS.items())
CROSS_RUN_SHAPED = ("kda.state", "indexer.keys", "indexer.scores")
W8A8 = (
    "NOT CAPTURED: 5.26.0 has no CPU path for the dynamic activation quantiser. It lives only inside the Triton kernel "
    "kernels-community/finegrained-fp8, and without a GPU the FP8 loader switches itself to dequantize=True"
)


def keeps(variant, salt, run, name):
    """Whether golden `(variant, salt)` holds tap `name` of `run`."""
    layer, family = split_name(name)
    if run.startswith("split_"):
        return family == "logits" or (family == "kda.state" and run in LAST_PARTS)
    if family in OUTPUTS:
        return True
    if variant == "fp8":
        return run == "decode0"
    return layer in FULL_LAYERS and (run.startswith("decode") or salt == SALTS[variant][0])


# Preconditions on the draws: without them a tap could not show its defect, or a selection could tie.
def topk_gap(scores, k):
    """The smallest gap, over rows, between the k-th and the next score, relative to the row's largest."""
    finite = [row[torch.isfinite(row)].sort(descending=True).values for row in scores.double()]
    return min(float((r[k - 1] - r[k]) / r.abs().max()) for r in finite if len(r) > k)


def hold_draw(cfg, captured):
    text = cfg["text_config"]
    limits = {"indexer.scores": text["index_topk"] // text["index_kpool"], "router.choice": text["num_experts_per_tok"]}
    gaps = {f: min(topk_gap(v, k) for n, v in captured["oneshot"].ordered() if n.endswith(f)) for f, k in limits.items()}
    check(min(gaps.values()) >= MIN_GAP, f"a selection is close to a tie: {gaps}")
    clamped = captured["prefill"].clamped
    check(min(clamped.values()) > 0, f"the SwiGLU limit is never hit: {clamped}")
    taps = captured["prefill"].records
    k = limits["router.choice"]
    turned = sum(int((taps[n].topk(k).indices.sort().values != taps[n.replace("logits", "ids")]).any(-1).sum())
                 for n in taps if n.endswith("router.logits"))
    check(turned > 0, "the choice bias never changes which experts run")
    return {"clamped_in_prefill": clamped, "min_gap": gaps, "tokens_rerouted_by_bias": turned}


def hold_dt_bias(state, cfg):
    """`dt_bias` differs per channel inside every head, so a per-head reading of it is visible."""
    dim = cfg["text_config"]["linear_attn_config"]["head_dim"]
    for name in (n for n in state if n.endswith("dt_bias")):
        check(bool((state[name].view(-1, dim).std(dim=-1) > 0.1).all()), f"{name} is flat inside a head")


# Floors.
def widest(into, pairs):
    for name, got, want in pairs:
        family = split_name(name)[1]
        into[family] = max(into.get(family, 0.0), distance(got, want))


def dtype_pairs(captured, other):
    for run, taps in captured.items():
        for name, value in taps.ordered():
            yield name, value, other[run].records[name]


def path_pairs(captured):
    whole = captured["oneshot"].records
    starts = {"prefill": 0} | {f"decode{i}": model_lib.PROMPT + i for i in range(model_lib.STEPS)}
    for split, parts in model_lib.SPLITS.items():
        starts |= {f"{split}{i}": sum(parts[:i]) for i in range(len(parts))}
    for run, start in starts.items():
        for name, value in captured[run].ordered():
            if split_name(name)[1] not in CROSS_RUN_SHAPED:
                yield name, value, whole[name][start:start + len(value)]
    last = captured[f"decode{model_lib.STEPS - 1}"].records
    yield from ((n, v, whole[n]) for n, v in last.items() if n.endswith("kda.state"))


def selections_changed(captured, other):
    return sum(int((a != b).any(-1).sum()) for n, a, b in dtype_pairs(captured, other) if not a.is_floating_point())


def measure(directory, captured, floors):
    """Widens `floors` by this cell; the fp64 twin and the cached paths must select the same tokens and experts."""
    twin = model_lib.runs(model_lib.load(directory, model_lib.FLOAT64).double())
    check(twin["prefill"].records["logits"].dtype == torch.float64, "the twin is not a float64 run")
    check(selections_changed(captured, twin) == 0, "the float64 twin selects differently")
    widest(floors["fp64"], dtype_pairs(captured, twin))
    paths = list(path_pairs(captured))
    check(all(torch.equal(a, b) for _, a, b in paths if not a.is_floating_point()), "a cached run selects differently")
    widest(floors["path"], paths)
    narrow = model_lib.runs(model_lib.load(directory, dtype=torch.bfloat16))
    widest(floors["bf16"], dtype_pairs(captured, narrow))
    check(selections_changed(captured, narrow) == 0, "the bf16 run selects differently")


# Goldens.
def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_golden(cell, captured, facts):
    variant, salt, directory, path = cell
    cap = container.Capture()
    kept = ((f"{run}.{name}", value) for run, taps in captured.items() if run != "oneshot"
            for name, value in taps.ordered() if keeps(variant, salt, run, name))
    for name, value in kept:
        put(cap, name, value)
    meta = [
        ("defect", "None"), ("variant", variant), ("salt", salt), *container.environment(),
        ("modeling_sha256", sha256(inspect.getfile(model_lib.reference()))),
        *((f"{f}_sha256", sha256(directory / f)) for f in ("config.json", tiny.SHARD)),
        ("dtype", "float32"), ("attn_implementation", "eager"), ("experts_implementation", "eager"),
        ("hub_kernels", "none importable; the torch fallback is asserted per function"),
        ("activation_quantisation", W8A8), ("tokens", json.dumps(model_lib.TOKENS)),
        ("prompt", str(model_lib.PROMPT)), ("steps", str(model_lib.STEPS)), ("splits", json.dumps(model_lib.SPLITS)),
        ("facts", json.dumps(facts, sort_keys=True)),
    ]
    return container.write_golden(path, meta, cap)


def put(cap, name, value):
    if value.is_floating_point():
        cap.add(name, value)
    else:
        cap.add_ints(name, value.flatten().tolist())


# The pin.
def policy(floor, weakest):
    if weakest is None:
        return None
    return {"rel": float(f"{FLOOR_MULT * floor:.4g}")} if floor > 0 and weakest["signal"] >= REL_MARGIN * floor else "exact"


def weakest_defect(family, matrix):
    rows = [(min(s[family] for s in signals.values()), name) for name, signals in matrix.items() if DEFECTS[name].first == family]
    return dict(zip(("signal", "defect"), min(rows))) if rows else None


def finite_json(x):
    return x if x != float("inf") else "inf"


def tolerance_rows(floors, matrix):
    out = {}
    for family, fp64 in floors["fp64"].items():
        path, weakest = floors["path"].get(family), weakest_defect(family, matrix)
        floor = max(fp64, path or 0.0)
        out[family] = {"floor": floor, "fp64": fp64, "path": path, "bf16": finite_json(floors["bf16"][family]),
                       "weakest": weakest and {**weakest, "signal": finite_json(weakest["signal"])}, "policy": policy(floor, weakest)}
    return out


def defect_rows(matrix):
    return {name: {"first": DEFECTS[name].first, "silent": list(DEFECTS[name].silent), "rows_held": DEFECTS[name].rows is not None,
                   "draws": {salt: {"first_signal": finite_json(s[DEFECTS[name].first]), "logits": finite_json(s["logits"])}
                             for salt, s in signals.items()}}
            for name, signals in matrix.items()}


# Stages.
def cell_directory(out, variant, salt):
    return out / f"{variant}-{SALTS[variant].index(salt) + 1}"


def capture_cell(variant, salt, out, floors):
    directory = cell_directory(out, variant, salt)
    state, cfg = tiny.write_snapshot(variant, salt, directory), model_lib.read_config(directory)
    hold_dt_bias(state, cfg)
    facts = model_lib.hold_stored_fp32(directory)
    if variant == "fp8":
        facts["fp8_modules_planned_as_stored"] = model_lib.fp8_conversion_plan(cfg, model_lib.scaled_modules(state))
    captured = model_lib.runs(model_lib.load(directory))
    facts |= hold_draw(cfg, captured)
    measure(directory, captured, floors)
    size = write_golden((variant, salt, directory, out / f"{GOLDEN_STEM}-{directory.name}.bin"), captured, facts)
    print(f"{variant} {salt}: golden {size} B; {json.dumps(facts, sort_keys=True)}", flush=True)
    return captured


def run_defect(name, directory):
    model = model_lib.load(directory, DEFECTS[name].edits)
    return model_lib.forward(model, model_lib.TOKENS[:model_lib.PROMPT], None)[0]


def run_matrix(out, clean, floors):
    worst = {f: max(v, floors["path"].get(f, 0.0)) for f, v in floors["fp64"].items()}
    matrix = {}
    for name in DEFECTS:
        matrix[name] = {salt: judge(name, taps, run_defect(name, cell_directory(out, "bf16", salt)), worst) for salt, taps in clean.items()}
        shown = ", ".join(f"{s[DEFECTS[name].first]:.3e} (logits {s['logits']:.3e})" for s in matrix[name].values())
        print(f"  {name:32s} first {DEFECTS[name].first:24s} {shown}", flush=True)
    return matrix


def real_plan():
    """The FP8 plan of the REAL config against the real checkpoint's vendored tensor census."""
    rows = [r.split("\t") for r in (tiny.REFERENCE.parent / "tensor-families.tsv").read_text().splitlines() if not r.startswith("#")]
    cfg = json.loads(tiny.REFERENCE.read_text())
    names = (n for status, pattern, *_ in rows if status == "v1" for n in expand(pattern, cfg["text_config"]))
    return model_lib.fp8_conversion_plan(cfg, model_lib.scaled_modules(names))


def expand(pattern, text):
    """A family pattern's names, one per layer that has the family (its experts as one)."""
    stem = pattern.rsplit("layers.{L}.", 1)[-1]
    dense = text["first_k_dense_replace"]
    dsa = [i for i, kind in enumerate(text["layer_types"]) if kind == tiny.DSA]
    if stem.startswith("self_attn."):
        layers = dsa
    elif ".experts." in stem or "shared_experts" in stem:
        layers = range(dense, text["num_hidden_layers"])
    else:
        layers = range(dense)
    return [pattern.replace("{L}", str(i)) for i in layers] if pattern.endswith("weight_scale_inv") else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    out = ap.parse_args().out
    model_lib.preflight()
    planned = real_plan()
    print(f"real config: {planned} FP8 modules planned, exactly the checkpoint's scaled ones", flush=True)
    floors = {"fp64": {}, "path": {}, "bf16": {}}
    cells = {(v, s): capture_cell(v, s, out, floors) for v in tiny.TINY for s in SALTS[v]}
    wide = {f: v for name in ("fp64", "path") for f, v in floors[name].items() if v > WIDEST_FLOOR}
    check(not wide, f"floors too wide for fp32 rounding: {wide}")
    matrix = run_matrix(out, {s: cells["bf16", s]["prefill"] for s in SALTS["bf16"]}, floors)
    pin = {
        "salts": SALTS, "rule": {"floor_mult": FLOOR_MULT, "rel_margin": REL_MARGIN}, "real_config_fp8_modules": planned,
        "goldens": {p.name: sha256(p) for p in sorted(out.glob(f"{GOLDEN_STEM}-*.bin"))},
        "families": tolerance_rows(floors, matrix), "defects": defect_rows(matrix),
    }
    (out / f"{GOLDEN_STEM}-tolerance.json").write_text(json.dumps(pin, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
