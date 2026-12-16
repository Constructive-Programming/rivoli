#!/usr/bin/env python3
"""**The Qwen4-MoE tolerance floors and weakest defects** (Q2's CPU half, the tolerance slice): one
row per record family that holds `report` records in the vendored goldens, each row's two numbers
measured on BOTH weight draws, prefill and decode, and written to one self-describing JSON pin that
`common/tolerance.rs`'s `QWEN4_MOE` table is held to by `qwen4_moe_anchor_tolerance.rs`.

**Floor** (the sibling's method, `qwen_anchor_driver.py --dtype float64`, with its hole closed):
the same tiny model and draw run twice, once as captured and once as a float64 twin, and every
kept report record scored `max|a - b| / max|b|` (finite pairs only, the sibling's `_score`). The
row's floor is the max over its records, both draws and both runs. A whole-model floor, so it
carries upstream drift: an upper bound on what a correct kernel fed the golden inputs can need.
The hole: `model.double()` alone is NOT a float64 run of this file. Twelve sites cast to float32
inside the forward (`LIFTS`; the norms, the delta rule, softplus, both softmaxes, the indexer
scores, the rotary table), so a plain `.double()` twin computes them in float32. Measured
2026-12-16 on both draws: whole-model floors move by 0.8x to 1.3x with the lifts (upstream drift
dominates), except `rope_table`, which a plain twin scores at exactly 0 (the table is an fp32
island end to end) and the lifted twin at 4.27e-7. `lifted` keeps float64 through those casts and
counts each lift by its source line; the set of lines that lifted must be exactly `LIFTS`, both
ends. The twin's `inv_freq` is recomputed by the first-party `compute_default_rope_parameters` in
float64, after the float32 one is checked bit-equal to the buffer the captured model used.

**Weakest defect:** per row, one plausible kernel defect of the operator that produces the row's
values (`DEFECTS`), planted into the first-party model for one fp32 capture and scored against the
clean capture record by record. The row's signal at one draw and run is the MAX over its records,
i.e. the record the defect moves most; the weakest defect is the MIN of that over draws and runs.
So the margin it gives is the margin of the most-moved record, not of every record: the pin also
records, per draw and run, how many of the row's records the defect moves at all (`moved`). A
defect that moves nothing it targets refuses, and so does a model whose drawn weights differ after
a defect ran.

The clean capture is held bit for bit to the vendored goldens' kept records before anything is
scored, so the pin measures those bytes. The table rule (10x the floor, Rel only at 297x margin) is
`tolerance.rs`'s; this script records the measurements, `tolerance.rs` the policy.

    cd crates/oracles/tests && HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 \\
        MKL_CBWR=AVX2 /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \\
        qwen4_moe_anchor_floors.py --out DIR
"""

import argparse
import collections
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import json
import os
import pathlib
import re
import sys
import types
from typing import Callable

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_golden as golden  # noqa: E402
import qwen4_moe_anchor_golden_class as klass  # noqa: E402
import qwen4_moe_anchor_golden_parse as parse  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
from redproof_lib import check  # noqa: E402

PIN_NAME = "qwen4-moe-anchor-tolerance.json"
MODELING = "modeling_qwen4_moe.py"
RUNS = ("prefill", "decode")
# The in-forward float32 casts of the pinned modeling file, by line (`grep -n float32\|.float()`).
LIFTS = frozenset({92, 95, 113, 118, 286, 411, 561, 719, 1085, 1348, 1359, 1394})
FLOOR_MULT, REL_MARGIN = 10.0, 297.0
# The record's site: everything before its first `.in` / `.out` part segment.
PART = re.compile(r"\.(in|out)(\.|#)")


# Float64 twin.
def _caller_line():
    frame = sys._getframe(2)
    return os.path.basename(frame.f_code.co_filename), frame.f_lineno


def _lift(dtype):
    return torch.float64 if dtype is torch.float32 else dtype


# Each lifting wrapper calls `_caller_line` itself: the frame two up is the modeling line.
def _lifting_to(census, to0):
    def to(self, *args, **kwargs):
        if self.dtype == torch.float64 and torch.float32 in (*args, kwargs.get("dtype")):
            census[_caller_line()] += 1
            args, kwargs = tuple(_lift(a) for a in args), {k: _lift(v) for k, v in kwargs.items()}
        return to0(self, *args, **kwargs)
    return to


def _lifting_float(census, float0):
    def to_float(self):
        if self.dtype != torch.float64:
            return float0(self)
        census[_caller_line()] += 1
        return self
    return to_float


def _lifting_softmax(census, softmax0):
    def softmax(x, *args, dtype=None, **kwargs):
        if x.dtype == torch.float64 and dtype is torch.float32:
            census[_caller_line()] += 1
            dtype = torch.float64
        return softmax0(x, *args, dtype=dtype, **kwargs)
    return softmax


def _patch_casts(to, to_float, softmax):
    torch.Tensor.to, torch.Tensor.float, F.softmax = to, to_float, softmax


@contextlib.contextmanager
def lifted(census, enabled=True):
    """float64 kept through `Tensor.to(float32)`, `Tensor.float()` and `softmax(dtype=float32)`
    while active; each lift counted in `census` by `(file, line)`. float32 tensors are untouched."""
    to0, float0, softmax0 = torch.Tensor.to, torch.Tensor.float, F.softmax
    if enabled:
        _patch_casts(_lifting_to(census, to0), _lifting_float(census, float0), _lifting_softmax(census, softmax0))
    try:
        yield census
    finally:
        _patch_casts(to0, float0, softmax0)


def hold_census(census):
    lines = {line for (file, line) in census if file == MODELING}
    foreign = sorted(k for k in census if k[0] != MODELING)
    check(not foreign and lines == LIFTS,
          f"float64 lifts at {sorted(lines)} (+ foreign {foreign}), the float32 casts are {sorted(LIFTS)}")


def _rope64(rotary, config):
    """`compute_default_rope_parameters` in float64, after its float32 result is held to the buffer."""
    f32, _ = type(rotary).compute_default_rope_parameters(config)
    check(rotary.rope_type == "default" and torch.equal(f32, rotary.inv_freq.float()),
          f"{rotary.rope_type} rope: the default init does not give the captured inv_freq")
    saved, torch.float = torch.float, torch.float64
    try:
        return type(rotary).compute_default_rope_parameters(config)[0]
    finally:
        torch.float = saved


def _rotary(model):
    rotaries = [m for m in model.modules() if type(m).__name__ == "Qwen4MoeTextRotaryEmbedding"]
    check(len(rotaries) == 1, f"{len(rotaries)} rotary modules, want 1")
    return rotaries[0]


def float64_twin(model):
    """The float64 twin and the float64 `inv_freq` it is given, which must be more than the float32
    table widened (if it were not, the twin's rotary table would be the fp32 island the lift is for)."""
    twin = copy.deepcopy(model)
    inv = _rope64(_rotary(twin), twin.config)
    check(not torch.equal(inv, inv.float().double()), "the float64 inv_freq is the float32 table widened")
    twin.double()
    _rotary(twin).inv_freq = inv
    return twin, inv


def _hold_rope64(twin, inv):
    """After the twin's captures: what it rotated by is the float64 recompute."""
    got = _rotary(twin).inv_freq
    check(got.dtype == torch.float64 and torch.equal(got, inv),
          f"the twin's inv_freq is {got.dtype}, not the float64 recompute")


# Captures.
def captures(model):
    return {"prefill": taps.prefill_capture(model, taps.SEQUENCE, taps.Plan()),
            "decode": taps.decode_capture(model, taps.SEQUENCE, taps.Plan())}


def twin_captures(model, census, lift=True):
    twin, inv = float64_twin(model)
    with lifted(census, lift):
        caps = captures(twin)
    hold_census(census)
    _hold_rope64(twin, inv)
    return caps


def site_of(name):
    found = PART.search(name)
    check(found is not None, f"{name}: no .in/.out part")
    return name[:found.start()]


def role_of(site):
    return re.sub(r"layers\.\d+", "layers.*", site)


def report_rows(model, meta, cap):
    """`{family: [kept report record names]}`, the site rule held to the capture's own site."""
    kept, _ = golden.selection(types.SimpleNamespace(model=model, meta=meta), cap)
    cls, _ = klass.classes(model, cap)
    rows = collections.defaultdict(list)
    for n in kept:
        r = cap.records[n]
        check(site_of(n) == r["site"], f"{n}: the name rule gives site {site_of(n)}, captured {r['site']}")
        if cls[n] == klass.REPORT:
            rows[r["family"]].append(n)
    return dict(rows)


def golden_path(run, salt):
    return HERE / f"qwen4-moe-anchor-{run}-{salt}.bin"


def hold_to_golden(cap, path):
    """Every vendored record bit-equal to the recapture: the measurement is of the vendored bytes."""
    vendored = parse.parse(path.read_bytes()).tensors
    check(vendored, f"{path.name}: no tensors")
    for t in vendored:
        got = golden._values_equal(t, cap.records[t.name]["tensor"]) if t.name in cap.records else False
        check(got, f"{path.name}: {t.name} recaptured is not the vendored bytes")
    return len(vendored)


# Scores.
def rel(got, want):
    """`max|a - b| / max|b|` in float64 over finite pairs, scaled by the golden side (`want`, the
    captured fp32 run), as the sibling's `_score`. The Rust oracle that scores under the resulting
    rows (`common/qwen4_moe_report.rs`, `Scored::score`) is stricter in three places: a non-finite
    candidate value scores infinity there (here the pair is dropped), an all-zero golden is held
    exactly there (here its scale is floored at 1e-30), and an empty record is refused there (here it
    scores 0). On the measured records the two agree, because every value scored here must be
    finite (checked)."""
    a, b = got.detach().double().reshape(-1), want.detach().double().reshape(-1)
    check(a.shape == b.shape, f"shapes {list(got.shape)} vs {list(want.shape)}")
    check(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "a non-finite value scored")
    fin = torch.isfinite(a) & torch.isfinite(b)
    scale = b[fin].abs().max().item() if fin.any() else 0.0
    diff = (a[fin] - b[fin]).abs().max().item() if fin.any() else 0.0
    return diff / (scale or 1e-30)


def record_scores(rows, cap, other):
    """`{row: [(score, record) for each of its records]}`."""
    return {row: [(rel(other.records[n]["tensor"], cap.records[n]["tensor"]), n) for n in names]
            for row, names in rows.items()}


def row_scores(rows, cap, other):
    """`{row: (worst score, the record that sets it)}`."""
    return {row: max(scored) for row, scored in record_scores(rows, cap, other).items()}


# Defects: each a context manager over the fp32 model, planted for one capture.
@dataclasses.dataclass(frozen=True)
class Defect:
    rows: tuple
    what: str
    plant: Callable


def _modules(model, cls_name):
    found = [m for m in model.modules() if type(m).__name__ == cls_name]
    check(found, f"no {cls_name} module to plant into")
    return found


@contextlib.contextmanager
def _hooks(model, cls_name, hook, pre=False):
    register = "register_forward_pre_hook" if pre else "register_forward_hook"
    handles = [getattr(m, register)(hook) for m in _modules(model, cls_name)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def _edited(params, edit):
    """`edit(p)` applied in place to each parameter, then every one restored bit for bit."""
    saved = [(p, p.detach().clone()) for p in params]
    try:
        with torch.no_grad():
            for p, _ in saved:
                edit(p)
        yield
    finally:
        with torch.no_grad():
            for p, w in saved:
                p.copy_(w)


@contextlib.contextmanager
def _attr(objs, name, value):
    saved = [(o, getattr(o, name)) for o in objs]
    try:
        for o, _ in saved:
            setattr(o, name, value)
        yield
    finally:
        for o, v in saved:
            setattr(o, name, v)


def _same(out, _bound):
    return out


@contextlib.contextmanager
def _functional(names, rewrite, post=_same):
    """Each named modeling function replaced by one whose bound arguments `rewrite(bound)` edits and
    whose result `post(out, bound)` replaces; the signature is the reference body's, so the taps
    (which wrap this replacement) file the parts under their own names."""
    mdl = env.reference_module()
    saved = {n: getattr(mdl, n) for n in names}
    for n, original in saved.items():
        signature = inspect.signature(taps.body_of(original)[0])

        def planted(*args, _original=original, _signature=signature, **kwargs):
            bound = _signature.bind(*args, **kwargs)
            rewrite(bound.arguments)
            return post(_original(*bound.args, **bound.kwargs), bound.arguments)

        planted.__signature__ = signature
        setattr(mdl, n, planted)
    try:
        yield
    finally:
        for n, original in saved.items():
            setattr(mdl, n, original)


@contextlib.contextmanager
def _at_line(owner, name, line, replace):
    """`owner.name` replaced, for calls from `MODELING:line` only, by `replace(original, *args)`;
    refuses on exit when no call came from that line."""
    original, fired = getattr(owner, name), []

    def planted(*args, **kwargs):
        if _caller_line() != (MODELING, line):
            return original(*args, **kwargs)
        fired.append(line)
        return replace(original, *args, **kwargs)

    setattr(owner, name, planted)
    try:
        yield
    finally:
        setattr(owner, name, original)
    check(fired, f"{owner.__name__}.{name}: no call from {MODELING}:{line}")


def _gate_ones(_original, x):
    return torch.ones_like(x)


def _axis_order(module, args, _out):
    w = module.weight
    out = args[0] @ w.reshape(w.shape[1], w.shape[0])
    return out if module.bias is None else out + module.bias


def _times_streams(module, _args, out):
    if isinstance(out, tuple):
        return (out[0] * module.hc_count, *out[1:])
    return out * module.hc_count


def _swap_halves(p):
    gate, up = p.detach().clone().chunk(2, dim=-2)
    p.copy_(torch.cat((up, gate), dim=-2))


@contextlib.contextmanager
def _swapped(pairs):
    """Each `(a, b)` parameter pair exchanged, then restored."""
    with _edited([p for pair in pairs for p in pair], lambda p: None):
        with torch.no_grad():
            for a, b in pairs:
                w = a.detach().clone()
                a.copy_(b)
                b.copy_(w)
        yield


def _pairs_first(bound):
    """The lane order that puts each interleaved pair (2i, 2i+1) of the rotary lanes where the
    half-split body pairs (i, i + r/2); lanes past the rotary width keep their place."""
    r, d = bound["cos"].shape[-1], bound["q"].shape[-1]
    return torch.cat((torch.arange(0, r, 2), torch.arange(1, r, 2), torch.arange(r, d)))


def _interleave_in(bound):
    perm = _pairs_first(bound)
    for k in ("q", "k"):
        if bound.get(k) is not None:
            bound[k] = bound[k][..., perm]


def _interleave_out(out, bound):
    """Back to natural lane order: an interleaved kernel writes lane 2i where it read it."""
    inv = torch.argsort(_pairs_first(bound))
    return tuple(t[..., inv] for t in out) if isinstance(out, tuple) else out[..., inv]


def _slots_rotated(out, _bound):
    groups, tail = out
    return groups.roll(1, dims=2), tail


def _plant_projection(m):
    return _hooks(m, "Linear", _axis_order)


def _plant_rmsnorm(m):
    return _edited([x.weight for x in _modules(m, "Qwen4MoeTextRMSNorm")], lambda p: p.sub_(1.0))


def _plant_gated_norm(m):
    return _hooks(m, "Qwen4MoeTextRMSNormGated", lambda _m, args: (args[0], F.silu(args[1])), pre=True)


def _plant_activation(m):
    return _hooks(m, "SiLUActivation", lambda _m, args, _o: torch.sigmoid(args[0]))


def _plant_rope_table(m):
    return _hooks(m, "Qwen4MoeTextRotaryEmbedding", lambda _m, args: (args[0], args[1] + 1), pre=True)


def _plant_shared(m):
    mlps = _modules(m, "Qwen4MoeTextMLP")
    return _swapped([(x.gate_proj.weight, x.up_proj.weight) for x in mlps])


def _plant_experts(m):
    return _edited([x.gate_up_proj for x in _modules(m, "Qwen4MoeTextExperts")], _swap_halves)


def _plant_gdn(m):
    return _edited([x.dt_bias for x in _modules(m, "Qwen4MoeTextGatedDeltaNet")], lambda p: p.zero_())


def _plant_router(m):
    return _attr(_modules(m, "Qwen4MoeTextTopKRouter"), "norm_topk_prob", False)


def _plant_conv(_m):
    def flip(b):
        b["weight"] = b["weight"].flip(-1)

    return _functional(("causal_conv1d_fn", "causal_conv1d_update"), flip)


def _plant_delta_rule(_m):
    return _functional(("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
                       lambda b: b.update(use_qk_l2norm_in_kernel=False))


def _plant_attention(_m):
    return _functional(("eager_attention_forward",), lambda b: b.update(scaling=b["scaling"] ** 2))


def _plant_rope(_m):
    return _functional(("apply_rotary_pos_emb",), _interleave_in, _interleave_out)


def _plant_groups(_m):
    return _functional(("prepare_compression_groups",), lambda b: None, _slots_rotated)


def _plant_scores(_m):
    return _at_line(torch.Tensor, "relu", 1360, lambda _o, x: x)


def _plant_attn_gate(_m):
    return _at_line(torch, "sigmoid", 1489, _gate_ones)


def _plant_ple_gate(_m):
    return _at_line(torch, "sigmoid", 984, _gate_ones)


def _plant_shared_gate(_m):
    return _at_line(F, "sigmoid", 743, _gate_ones)


def _plant_injection(_m):
    return _at_line(torch.Tensor, "flatten", 1568, lambda o, x, *a: torch.zeros_like(o(x, *a)))


def _plant_hc(m):
    return _hooks(m, "Qwen4MoeTextGatedResidual", _times_streams)


DEFECTS = {
    "weight_axis_order": Defect(("projection",), "[out, in] weight read as [in, out] (MOD nn.Linear)",
                                _plant_projection),
    "norm_uncentered": Defect(("rmsnorm",), "x*w for x*(1+w) (MOD:95)", _plant_rmsnorm),
    "gate_activated_twice": Defect(("rmsnorm_gated",), "silu applied to an already-silu gate (MOD:118)",
                                   _plant_gated_norm),
    "silu_as_sigmoid": Defect(("activation",), "sigmoid(x) for x*sigmoid(x)", _plant_activation),
    "position_off_by_one": Defect(("rope_table", "indexer"), "rotary table at position + 1 (MOD:1085)",
                                  _plant_rope_table),
    "shared_gate_up_swapped": Defect(("shared_expert",), "gate_proj and up_proj exchanged (MOD:662)",
                                     _plant_shared),
    "expert_gate_up_swapped": Defect(("experts",), "fused gate_up halves exchanged (MOD:697)", _plant_experts),
    "dt_bias_dropped": Defect(("gdn",), "softplus(a) for softplus(a + dt_bias) (MOD:561)", _plant_gdn),
    "renorm_dropped": Defect(("router",), "top-k weights not renormalised, norm_topk_prob (MOD:721)",
                             _plant_router),
    "conv_taps_reversed": Defect(("conv",), "causal conv taps in reverse order (MOD:221, 227)", _plant_conv),
    "qk_l2norm_dropped": Defect(("gated_delta_rule",), "q/k not l2-normalised in the delta rule (MOD:564, 592)",
                                _plant_delta_rule),
    "attention_scale_squared": Defect(("attention",), "scores scaled 1/d for 1/sqrt(d) (MOD:1390)",
                                      _plant_attention),
    "rope_interleaved": Defect(("rope", "topk_mask"), "lane pairs (2i, 2i+1) for (i, i + d/2)", _plant_rope),
    "group_slot_shifted": Defect(("compress_groups",), "each compression group's slots rotated by one (MOD:1343)",
                                 _plant_groups),
    "score_relu_dropped": Defect(("select",), "indexer scores summed without relu (MOD:1360)", _plant_scores),
    "attention_gate_dropped": Defect(("attention_module",), "output gate sigmoid(gate) taken as 1 (MOD:1489)",
                                     _plant_attn_gate),
    "ple_gate_dropped": Defect(("ple",), "PLE gate sigmoid taken as 1 (MOD:984)", _plant_ple_gate),
    "shared_gate_dropped": Defect(("moe_block",), "shared-expert gate sigmoid taken as 1 (MOD:743)",
                                  _plant_shared_gate),
    "attention_injection_dropped": Defect(("decoder_layer",), "the attention branch's injection not added "
                                          "(MOD:1568)", _plant_injection),
    "stream_mean_as_sum": Defect(("hyper_connection",), "the stream mix summed, not averaged (MOD:1517)",
                                 _plant_hc),
}


def defect_of(row):
    found = [n for n, d in DEFECTS.items() if row in d.rows]
    check(len(found) == 1, f"row {row} is targeted by {found}: want exactly one defect")
    return found[0]


def defect_signals(model, rows_by_run, clean, defect):
    """`{"signal": {run: {row: max score over its records}}, "moved": {run: {row: records with a
    nonzero score}}}` over the rows `defect` targets; a targeted row it leaves still refuses."""
    with defect.plant(model):
        caps = captures(model)
    out = {"signal": {}, "moved": {}}
    for run in RUNS:
        targeted = {r: rows_by_run[run][r] for r in defect.rows}
        scored = record_scores(targeted, clean[run], caps[run])
        out["signal"][run] = {r: max(s for s, _n in v) for r, v in scored.items()}
        out["moved"][run] = {r: sum(s > 0.0 for s, _n in v) for r, v in scored.items()}
        still = sorted(r for r, n in out["moved"][run].items() if n == 0)
        check(not still, f"{defect.what}: {run} leaves {still} bit-equal: a defect that targets nothing")
    return out


# One draw.
def _held_and_rows(model, meta, clean):
    """Every vendored record held to the recapture, and each run's report rows (the same rows)."""
    held = {run: hold_to_golden(clean[run], golden_path(run, meta["salt"])) for run in RUNS}
    rows = {run: report_rows(model, meta, clean[run]) for run in RUNS}
    check(rows["prefill"].keys() == rows["decode"].keys(),
          f"report families differ by run: {sorted(rows['prefill'].keys() ^ rows['decode'].keys())}")
    return held, rows


def _floors(model, rows, clean):
    """Each row's floor against the lifted twin, and the lift census the twin ran under."""
    census = collections.Counter()
    twin = twin_captures(model, census)
    floors = {run: row_scores(rows[run], clean[run], twin[run]) for run in RUNS}
    return floors, {f"{f}:{ln}": c for (f, ln), c in sorted(census.items())}


def _signals(model, rows, clean, defects):
    return {n: defect_signals(model, rows, clean, d) for n, d in defects.items()}


def _roles(rows, clean):
    """`{role: row}`, each role in exactly one row (a dict would keep the last silently)."""
    found = collections.defaultdict(set)
    for run in RUNS:
        for row, names in rows[run].items():
            for n in names:
                found[role_of(clean[run].records[n]["site"])].add(row)
    split = sorted(role for role, rs in found.items() if len(rs) != 1)
    check(not split, f"roles in more than one row: {split}")
    return {role: rs.pop() for role, rs in found.items()}


def measure_draw(draw, defects=None):
    model, meta = tiny.build(draw)
    clean = captures(model)
    held, rows = _held_and_rows(model, meta, clean)
    floors, lifts = _floors(model, rows, clean)
    signals = _signals(model, rows, clean, defects or DEFECTS)
    check(draws.digest(draws.tensor_meta(model)) == meta["digest"], "a defect left the drawn weights changed")
    return {"salt": meta["salt"], "digest": meta["digest"], "held": held, "rows": rows,
            "roles": _roles(rows, clean), "floors": floors, "signals": signals, "lifts": lifts}


# The pin.
def _per_draw(draws_, pick):
    return {d["salt"]: {run: pick(d, run) for run in RUNS} for d in draws_}


def _row(row, draws_, defect):
    floors = _per_draw(draws_, lambda d, run: d["floors"][run][row][0])
    signal = _per_draw(draws_, lambda d, run: d["signals"][defect]["signal"][run][row])
    moved = _per_draw(draws_, lambda d, run: d["signals"][defect]["moved"][run][row])
    floor = max(v for per in floors.values() for v in per.values())
    weakest = min(v for per in signal.values() for v in per.values())
    return {"records": _per_draw(draws_, lambda d, run: len(d["rows"][run][row])),
            "floor": floors, "floor_max": floor,
            "floor_record": _per_draw(draws_, lambda d, run: d["floors"][run][row][1]),
            "defect": {"name": defect, "what": DEFECTS[defect].what, "signal": signal, "weakest": weakest,
                       "moved": moved},
            "margin": weakest / floor, "tolerance_at_10x": float(f"{FLOOR_MULT * floor:.3g}"),
            "policy": "rel" if weakest / floor >= REL_MARGIN else "exact_only"}


def _sha_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _agreed(draws_, key):
    first = draws_[0][key]
    check(all(d[key] == first for d in draws_), f"the draws disagree on {key}")
    return first


def pin(draws_):
    check(len(draws_) >= 2, f"{len(draws_)} draw: a floor is a max and a weakest defect a min over the draws")
    roles = _agreed(draws_, "roles")
    rows = sorted(set(roles.values()))
    targeted = {r for d in DEFECTS.values() for r in d.rows}
    check(targeted == set(rows), f"defect rows {sorted(targeted ^ set(rows))} on one side only")
    return {
        "what": "Qwen4-MoE CPU anchor: per report family, the fp32-vs-lifted-fp64 floor and the weakest "
                "targeting defect, both draws, prefill and decode; common/tolerance.rs QWEN4_MOE is held to it",
        "script": pathlib.Path(__file__).name, "script_sha256": _sha_of(pathlib.Path(__file__)),
        "method": {"floor": "max over a row's kept report records, draws and runs of max|a-b|/max|b|, the "
                            "captured fp32 run against its float64 twin with the in-forward float32 casts lifted",
                   "defect": "per draw and run, the max over a row's kept report records of the same score, "
                             "a planted defect's fp32 run against the clean one (the record the defect moves "
                             "most); weakest is the min of that over draws and runs; moved counts the row's "
                             "records the defect changes at all",
                   "lifts": sorted(LIFTS), "rule": {"floor_mult": FLOOR_MULT, "rel_margin": REL_MARGIN}},
        "environment": {"torch": torch.__version__, "transformers": env.PINNED_TRANSFORMERS,
                        "threads": env.THREADS, "env": dict(env.PINNED_ENV)},
        "goldens": {golden_path(run, d["salt"]).name: _sha_of(golden_path(run, d["salt"]))
                    for d in draws_ for run in RUNS},
        "draws": {d["salt"]: {"digest": d["digest"], "lifts": d["lifts"], "vendored_records_held": d["held"]}
                  for d in draws_},
        "roles": dict(sorted(roles.items())),
        "rows": {r: _row(r, draws_, defect_of(r)) for r in rows},
    }


def render(p):
    return json.dumps(p, sort_keys=True, indent=1) + "\n"


def table(p):
    print("row\tfloor\tweakest\tmargin\tpolicy\tdefect")
    for r, v in p["rows"].items():
        print(f"{r}\t{v['floor_max']:.4e}\t{v['defect']['weakest']:.4e}\t{v['margin']:.0f}\t{v['policy']}\t"
              f"{v['defect']['name']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    env.preflight()
    golden.refuse_out(args.out)
    with contextlib.redirect_stdout(sys.stderr):
        measured = [measure_draw(d) for d in draws.DRAWS]
    p = pin(measured)
    golden.emit(args.out, {PIN_NAME: render(p).encode()})
    table(p)


if __name__ == "__main__":
    main()
