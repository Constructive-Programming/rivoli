#!/usr/bin/env python3
"""**The red proofs of the Qwen4-MoE taps capture** (`qwen4_moe_anchor_taps` records,
`qwen4_moe_anchor_stages` judges). Both weight draws must capture CLEAN (prefill and decode, every
check green: the hold column); then each plant in `PLANTS` must redden EXACTLY its declared checks
on draw 1, each fault carrying its declared text fragment (`redproof_lib.judge`), and must show the
change it claims to make before its red counts. A plant's docstring says what it changes.

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \\
        crates/oracles/tests/test_qwen4_moe_anchor_taps.py
"""

import collections
import contextlib
import os
import copy
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_stages as stages  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_judges as judges  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
import redproof_lib  # noqa: E402
from redproof_lib import check  # noqa: E402

GDN = "model.layers.0.linear_attn"
QKV, CONV, A_PROJ, B_PROJ = (f"{GDN}.{n}" for n in ("in_proj_qkv", "conv1d", "in_proj_a", "in_proj_b"))
B_ROLE = "model.layers.*.linear_attn.in_proj_b.weight"
STATE_PARTS = frozenset({("gated_delta_rule", "in.initial_state"), ("gated_delta_rule", "out.1")})
# The last linear-attention layer, the last indexed layer, and the decode step whose cached state
# the rewind plants roll back.
REWOUND_LAYER, REWOUND_QSA_LAYER, REWOUND_STEP = 6, 7, 7


@contextlib.contextmanager
def hooked(register, hook):
    """A hook registered for the block's life, then removed."""
    handle = register(hook)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def assigned(obj, name, value):
    """`obj.name = value` for the block's life, then restored."""
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def prefill_failures(model, plan=taps.Plan(), ids=tuple(taps.SEQUENCE)):
    cap, failures, _evidence = stages.prefill_stage(model, ids, plan)
    return cap, failures


def decode_failures(prefill, model, plan):
    cap, failures, _evidence = stages.decode_stage(model, prefill, plan)
    return cap, failures


def plant_threads(model, _prefill):
    """Two intra-op threads instead of one."""
    with assigned_threads(2) as seen:
        cap, failures = prefill_failures(model)
    check(seen == 2 and cap is None, f"threads {seen}, capture {cap}")
    return failures, f"torch.get_num_threads() was {seen} during the capture"


@contextlib.contextmanager
def assigned_threads(n):
    torch.set_num_threads(n)
    try:
        yield torch.get_num_threads()
    finally:
        torch.set_num_threads(env.THREADS)


def plant_cpu_capability(model, _prefill):
    """torch reporting AVX512 dispatch, what this box gives without `ATEN_CPU_CAPABILITY=avx2`.
    The variable is read once at start-up, so the plant replaces the reading the pin consults."""
    with assigned(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512"):
        seen = env.cpu_capability()
        cap, failures = prefill_failures(model)
    check(seen[-1] == "AVX512" and cap is None, f"capability {seen}, capture {cap}")
    return failures, f"cpu capability read as {seen}"


@contextlib.contextmanager
def assigned_env(name, value):
    """`os.environ[name] = value` for the block's life, then restored."""
    saved = os.environ[name]
    os.environ[name] = value
    try:
        yield
    finally:
        os.environ[name] = saved


def plant_mkl_cbwr(model, _prefill):
    """`MKL_CBWR=COMPATIBLE` in place of the pinned AVX2. MKL reads the variable once at start-up,
    so the plant changes what the pin consults, not MKL's path."""
    with assigned_env("MKL_CBWR", "COMPATIBLE"):
        seen = env.cpu_capability()
        cap, failures = prefill_failures(model)
    check(seen[1] == "COMPATIBLE" and cap is None, f"capability {seen}, capture {cap}")
    return failures, f"cpu capability read as {seen}"


def plant_router_tag(model, _prefill):
    """Every router's logits (`out.0`, discarded at 740) replaced by a string, from a forward hook
    registered before the capture's: a non-tensor OUTPUT leaf and nothing else changed."""
    def tag(_module, _args, out):
        return ("tag",) + tuple(out[1:])

    gates = [m for n, m in model.named_modules() if n.endswith("mlp.gate")]
    with contextlib.ExitStack() as stack:
        for g in gates:
            stack.enter_context(hooked(g.register_forward_hook, tag))
        cap, failures = prefill_failures(model)
    check(not cap.by_site("model.layers.0.mlp.gate", "out.0"), "the logits were still recorded")
    return failures, f"out.0 of {len(gates)} routers replaced by 'tag'"


def plant_zero_fire(model, _prefill):
    """A module site on layer 0's `conv1d`, an `nn.Conv1d` the forward never calls (221, 227)."""
    cap, failures = prefill_failures(model, taps.Plan(extra=lambda m: [(m.get_submodule(CONV), CONV, "plant")]))
    fires = next(s.fires for s in cap.sites if s.name == CONV)
    check(fires == 0, f"the planted site fired {fires} times")
    return failures, f"extra site on {CONV} registered, fired {fires} times"


def plant_duplicate(model, _prefill):
    """A second site on layer 0's `in_proj_qkv` under the same name."""
    cap, failures = prefill_failures(model, taps.Plan(extra=lambda m: [(m.get_submodule(QKV), QKV, "projection")]))
    check(cap is None, "the capture completed despite two sites under one name")
    return failures, f"second site on {QKV}; refused mid-forward"


def _weight_shape(module):
    weight = getattr(module, "weight", None)
    return list(weight.shape) if isinstance(weight, torch.Tensor) else None


def plant_by_shape(model, _prefill):
    """Layer 0's `in_proj_b` captured by its WEIGHT SHAPE (from `tiny.shared_shape_groups`): one site
    on both in_proj_a and in_proj_b, which take the same input in the same forward."""
    group = [g for g in tiny.shared_shape_groups(model) if B_ROLE in g["roles"]]
    check(len(group) == 1, f"{B_ROLE} is in {len(group)} shared-shape groups")
    gdn = model.get_submodule(GDN)
    matches = [(m, B_PROJ, "projection") for _n, m in gdn.named_modules() if _weight_shape(m) == group[0]["shape"]]
    check(len(matches) == 2, f"{len(matches)} modules share the shape, want the in_proj_a/b pair")
    _cap, failures = prefill_failures(model, taps.Plan(drop=frozenset({B_PROJ}), extra=lambda _m: matches))
    return failures, f"one site on {len(matches)} modules of shape {group[0]['shape']}"


def plant_census(model, _prefill):
    """Layer 0's `in_proj_a` left untapped: one projection short, nothing else moves."""
    cap, failures = prefill_failures(model, taps.Plan(drop=frozenset({A_PROJ})))
    check(not cap.by_site(A_PROJ, "out"), "the dropped site still recorded")
    return failures, f"{A_PROJ} dropped"


def plant_renamed(model, _prefill):
    """Layer 0's `in_proj_a` filed under a name no list holds: every count still fits."""
    cap, failures = prefill_failures(model, taps.Plan(rename=((A_PROJ, f"{GDN}.in_proj_x"),)))
    check(cap.by_site(f"{GDN}.in_proj_x", "out") and not cap.by_site(A_PROJ, "out"), "the rename did not file")
    return failures, f"{A_PROJ} filed as {GDN}.in_proj_x"


def plant_uncited(model, _prefill):
    """An extra site of a family with no cited line ('plant'), on layer 0's `in_proj_qkv`."""
    plan = taps.Plan(extra=lambda m: [(m.get_submodule(QKV), "plant.qkv", "plant")])
    cap, failures = prefill_failures(model, plan)
    check(cap.by_site("plant.qkv", "out"), "the uncited site did not fire")
    return failures, "plant.qkv (family 'plant') fired"


def plant_rope_scaled(model, prefill):
    """Decode's rotary tables scaled by 1 + 2**-20 (`attention_scaling`, 1086-1087): a stream-free
    float that must be bit-equal to the prefill's is not; too small to move routing or selection."""
    with assigned(model.model.rotary_emb, "attention_scaling", 1.0 + 2.0 ** -20):
        _cap, failures = decode_failures(prefill, model, taps.Plan())
    return failures, "attention_scaling 1 + 2**-20 during the decode"


def plant_swap(model, _prefill):
    """in_proj_a and in_proj_b filed under each other's names: every count and shape still fits."""
    cap, failures = prefill_failures(model, taps.Plan(rename=((A_PROJ, B_PROJ), (B_PROJ, A_PROJ))))
    beta = cap.by_site(f"{GDN}.gated_delta_rule", "in.beta")[0]["tensor"]
    filed = cap.by_site(B_PROJ, "out")[0]["tensor"].sigmoid().reshape(beta.shape)
    check(not torch.equal(beta, filed), "the swap left in_proj_b's record in place")
    return failures, f"{A_PROJ} <-> {B_PROJ}"


def plant_unknown_module(model, _prefill):
    """An `nn.Identity` child added to layer 0, a type with no family."""
    layer = model.model.layers[0]
    layer.add_module("stray", torch.nn.Identity())
    try:
        cap, failures = prefill_failures(model)
    finally:
        del layer.stray
    check(cap is None, "the capture completed with an unfamilied module")
    return failures, "model.layers.0.stray (nn.Identity) added"


def _rope_call(_module, _args):
    zeros = torch.zeros(1, 1, 1, 8)
    env.reference_module().apply_rotary_pos_emb(zeros, zeros, torch.zeros(1, 1, 8), torch.zeros(1, 1, 8))


def plant_call_outside(model, _prefill):
    """`apply_rotary_pos_emb` called from a pre-hook on the whole model, before any owner module."""
    with hooked(model.register_forward_pre_hook, _rope_call):
        cap, failures = prefill_failures(model)
    check(cap is None, "the stray call was not refused")
    return failures, "apply_rotary_pos_emb called before the text model's forward"


def plant_call_stray(model, _prefill):
    """The same call from layer 0's pre-hook: inside the text model, whose ops do not list it."""
    with hooked(model.model.layers[0].register_forward_pre_hook, _rope_call):
        cap, failures = prefill_failures(model)
    check(cap is None, "the stray call was not refused")
    return failures, "apply_rotary_pos_emb called inside the text model, before layer 0"


def plant_keep_states(model, _prefill):
    """A prefill cache recording the past with `recurrent_states_to_keep=1`: the GDN splits its body
    into the chunk rule plus one recurrent step (595-640), two delta-rule calls in one forward."""
    cache = taps.new_cache(model)
    cache.activate_past_recording(recurrent_states_to_keep=1)
    keep = cache.get_recurrent_states_to_keep(0)
    cap, failures, _ev = stages.prefill_stage(model, taps.SEQUENCE, taps.Plan(), cache)
    check(keep == 1 and cap is None, f"keep {keep}, capture {cap}")
    return failures, f"recurrent_states_to_keep {keep}"


def plant_reprefill(model, prefill):
    """Each decode step replaced by an uncached prefill of the sequence so far: no cached state, no
    decode-only role, and no cache handle among the keywords."""
    cap, failures = decode_failures(prefill, model, taps.Plan(reprefill=True))
    bodies = sorted({b for s in cap.sites if s.family == "gated_delta_rule" for b in s.bodies})
    check(bodies == ["torch_chunk_gated_delta_rule"], bodies)
    return failures, f"decode steps ran {bodies}"


def _seam_plant(model, plan, name):
    cap, failures = prefill_failures(model, plan)
    return failures, f"{name} records marked {sorted({r['mark'] for r in cap.records.values() if r['site'] == name})}"


def plant_seam_unmarked(model, _prefill):
    """Layer 1's `out_proj` (downstream of layer 0's experts) forced claimed."""
    name = "model.layers.1.linear_attn.out_proj"
    return _seam_plant(model, taps.Plan(force_claimed=frozenset({name})), name)


def plant_seam_overmarked(model, _prefill):
    """Layer 0's `out_proj` (upstream of its experts) forced unclaimed."""
    name = f"{GDN}.out_proj"
    return _seam_plant(model, taps.Plan(force_unclaimed=frozenset({name})), name)


def plant_short(model, _prefill):
    """A prefill of 8 positions: under MIN_SELECTIVE_LEN, and its position axes meet the rotary width
    8, making squares no role owns."""
    ids = taps.SEQUENCE[:8]
    cap, failures = prefill_failures(model, ids=ids)
    check(len(cap.meta["ids"]) == 8 < tiny.MIN_SELECTIVE_LEN, cap.meta["ids"])
    return failures, f"{len(ids)} positions"


def plant_budget(model, _prefill):
    """Every indexer's token budget raised to 12 for the capture: fewer groups dropped than the config
    predicts, yet some still are."""
    indexers = tiny.modules_of(model, env.reference_module().Qwen4MoeTextQSAIndexer)
    with contextlib.ExitStack() as stack:
        for ix in indexers:
            stack.enter_context(assigned(ix, "token_budget", 12))
        cap, failures = prefill_failures(model)
    selects = [s.name for s in cap.sites if s.family == "select"]
    budgets = {r["scalars"]["budget"] for name in selects for r in cap.by_site(name, "in.scores")}
    check(budgets == {12}, f"captured budgets {budgets}")
    return failures, f"captured select budget {budgets}, config {model.config.indexer_budget}"


def plant_state_transposed(model, prefill):
    """Decode records every recurrent state with its last two axes swapped. Step 0's state input no
    longer equals the untransposed cache read after the prefix, so the chain reddens too."""
    cap, failures = decode_failures(prefill, model, taps.Plan(transpose=STATE_PARTS))
    check(cap is not None, "the transposed capture was refused")
    return failures, f"{sorted(STATE_PARTS)} recorded transposed"


def plant_prefill_state_transposed(model, _prefill):
    """The prefill records its final recurrent state (`out.1`) with its last two axes swapped."""
    cap, failures = prefill_failures(model, taps.Plan(transpose=STATE_PARTS))
    finals = [r for r in cap.records.values() if (r["family"], r["part"]) in STATE_PARTS]
    check(len(finals) == 6 and all(r["part"] == "out.1" for r in finals), f"{len(finals)} state records")
    return failures, f"{len(finals)} prefill final states recorded transposed"


def _judged_prefill(model, edit):
    """A clean prefill capture changed by `edit(capture)` after the fact, then judged. The seam's
    perturbed second capture does not carry the edit, so an edited claimed record reads as moved."""
    cap = taps.prefill_capture(model, list(taps.SEQUENCE), taps.Plan())
    evidence = edit(cap)
    failures, _ev = stages.Stage(model, list(taps.SEQUENCE), cap).run(stages.PREFILL_CHECKS)
    return failures, evidence


def _final_state(cap, layer):
    return cap.records[f"model.layers.{layer}.linear_attn.gated_delta_rule.out.1#0"]


def plant_state_swap(model, _prefill):
    """Layer 0's prefill final state replaced by layer 2's: same shape, right orientation."""
    def edit(cap):
        _final_state(cap, 0)["tensor"] = _final_state(cap, 2)["tensor"].clone()
        return "layer 0 gated_delta_rule.out.1#0 := layer 2's"

    return _judged_prefill(model, edit)


def plant_state_scale(model, _prefill):
    """Layer 0's prefill final state scaled by 1.5."""
    def edit(cap):
        _final_state(cap, 0)["tensor"] = _final_state(cap, 0)["tensor"] * 1.5
        return "layer 0 gated_delta_rule.out.1#0 scaled 1.5"

    return _judged_prefill(model, edit)


def plant_identity_size(model, _prefill):
    """The router's `out.0` (logits, one per expert) and `out.1` (top-k weights) filed under each
    other's names: the weights identity now compares tensors of different element counts."""
    cap, failures = prefill_failures(model, taps.Plan(swap_parts=frozenset({("router", "out.0", "out.1")})))
    sizes = {p: cap.by_site("model.layers.0.mlp.gate", p)[0]["tensor"].numel() for p in ("out.0", "out.1")}
    check(sizes["out.0"] != sizes["out.1"], sizes)
    return failures, f"router out.0 <-> out.1, element counts {sizes}"


def _judged_decode(model, prefill, edit):
    """A clean decode capture and a shallow copy of the prefill, changed after the fact by
    `edit(decode, prefill copy)` (which returns the evidence), then judged."""
    cap = taps.decode_capture(model, prefill.meta["ids"], taps.Plan())
    pre = copy.copy(prefill)
    pre.records = collections.OrderedDict(prefill.records)
    evidence = edit(cap, pre)
    failures, _ev = stages.DecodeStage(model, prefill.meta["ids"], cap, pre).run(stages.DECODE_CHECKS)
    return failures, evidence


def _first_sin_pair(cap, pre, model):
    """The first decode step's rotary sin record and its aligned prefill slice, the prefill record
    cloned into `pre` first so the shared prefill is untouched."""
    d = next(r for r in cap.records.values() if (r["family"], r["part"], r["call"]) == ("rope_table", "out.1", 0))
    name = f"{d['site']}.{d['part']}#0"
    pre.records[name] = dict(pre.records[name], tensor=pre.records[name]["tensor"].clone())
    step = judges.Step(t=cap.meta["prefix"], n=len(pre.meta["ids"]), ratio=model.config.indexer_compress_ratio)
    return judges.aligned(pre.records[name]["tensor"], d["tensor"], step)


def plant_nan(model, prefill):
    """One element of the first decode step's rotary sin table set to NaN."""
    def edit(cap, pre):
        _a, b = _first_sin_pair(cap, pre, model)
        b[..., 0] = float("nan")
        check(bool(b.isnan().any()), "no NaN planted")
        return "rope_table out.1#0 element 0 = NaN"

    return _judged_decode(model, prefill, edit)


def plant_signed_zero(model, prefill):
    """At the first decode step's rotary sin table, one aligned pair set to +0.0 in the prefill and
    -0.0 in the decode: equal by value (`torch.equal` holds, so the old `max_abs == 0` judge passed
    it), unequal by raw bits."""
    def edit(cap, pre):
        a, b = _first_sin_pair(cap, pre, model)
        a[..., 0], b[..., 0] = 0.0, -0.0
        check(torch.equal(a, b) and not judges.same(a, b), "the pair is not value-equal and bit-unequal")
        return "rope_table out.1 element 0 at the first step: +0.0 (prefill) vs -0.0 (decode)"

    return _judged_decode(model, prefill, edit)


def plant_uncompared(model, prefill):
    """The embedding family left out of the decode-against-prefill comparison: its row compares 0."""
    _cap, failures = decode_failures(prefill, model, taps.Plan(uncompared=frozenset({"embedding"})))
    return failures, "embedding uncompared"


def plant_experts_swap(model, _prefill):
    """The experts' `in.1` (top-k indices) and `in.2` (top-k weights) filed under each other's names."""
    cap, failures = prefill_failures(model, taps.Plan(swap_parts=frozenset({("experts", "in.1", "in.2")})))
    indices = cap.by_site("model.layers.0.mlp.experts", "in.2")[0]["tensor"]
    check(not indices.is_floating_point(), f"experts in.2 is {indices.dtype}, the swap did not file")
    return failures, f"experts in.1 <-> in.2 (in.2 now {indices.dtype})"


def plant_conv_module(model, _prefill):
    """Layer 0's `conv1d` module called directly from a pre-hook on its GDN."""
    conv = model.get_submodule(CONV)
    calls = []

    def call_conv(_module, _args):
        calls.append(conv(torch.zeros(1, conv.in_channels, conv.kernel_size[0])))

    with hooked(model.get_submodule(GDN).register_forward_pre_hook, call_conv):
        _cap, failures = prefill_failures(model)
    check(len(calls) >= 1, "the conv module was never called")
    return failures, f"{CONV} called {len(calls)} times"


def plant_partial_fires(model, prefill):
    """A standalone `nn.Linear` site ('plant.stray') called in the first captured decode forward only
    (the model's second forward: the first is the uncaptured prefix)."""
    stray = torch.nn.Linear(4, 4)
    forwards, calls = [], []

    def first_only(_module, _args):
        forwards.append(len(forwards))
        if len(forwards) == 2:
            calls.append(stray(torch.zeros(1, 4)))

    plan = taps.Plan(extra=lambda _m: [(stray, "plant.stray", "projection")])
    with hooked(model.register_forward_pre_hook, first_only):
        cap, failures = decode_failures(prefill, model, plan)
    check(len(calls) == 1 and cap.forwards > 1, f"{len(calls)} calls over {cap.forwards} forwards")
    return failures, f"plant.stray fired once over {cap.forwards} forwards"


def plant_align_shift(model, prefill):
    """Decode step t read against prefill position t - 1."""
    _cap, failures = decode_failures(prefill, model, taps.Plan(align_shift=-1))
    return failures, "align_shift -1"


def plant_group_align(model, prefill):
    """The compression-group alignment dropped: group-axis records meet the position rules."""
    _cap, failures = decode_failures(prefill, model, taps.Plan(group_align=False))
    return failures, "group_align False"


def _rewound(model, prefill, read, write):
    """Before decode step `REWOUND_STEP`, one cached state put back to what it was before the step
    before. Decode step k is the model's forward k + 2 (the first is the uncaptured prefix)."""
    snapshot, seen = [], []

    def rewind(_module, _args, kwargs):
        seen.append(len(seen))
        if len(seen) == REWOUND_STEP + 1:
            snapshot.append(read(kwargs["cache"]))
        if len(seen) == REWOUND_STEP + 2:
            check(not judges.same(read(kwargs["cache"]), snapshot[0]), "the rewound state had not moved")
            write(kwargs["cache"], snapshot[0])

    with hooked(lambda h: model.register_forward_pre_hook(h, with_kwargs=True), rewind):
        _cap, failures = decode_failures(prefill, model, taps.Plan())
    check(len(snapshot) == 1 and len(seen) == REWOUND_STEP + 2, f"{len(seen)} forwards, {len(snapshot)} snapshots")
    return failures


def plant_rewind(model, prefill):
    """Layer 6's recurrent state rewound before the last step. The stale state also moves that step's
    routing and selection, so exact rows redden too."""
    failures = _rewound(model, prefill, lambda c: c.layers[REWOUND_LAYER].recurrent_states[0].clone(),
                        lambda c, s: c.layers[REWOUND_LAYER].recurrent_states[0].copy_(s))
    return failures, f"layer {REWOUND_LAYER}'s recurrent state rewound before step {REWOUND_STEP}"


def plant_conv_rewind(model, prefill):
    """Layer 6's conv window (updated in place, 221) rewound before the last step."""
    failures = _rewound(model, prefill, lambda c: c.layers[REWOUND_LAYER].conv_states[0].clone(),
                        lambda c, s: c.layers[REWOUND_LAYER].conv_states[0].copy_(s))
    return failures, f"layer {REWOUND_LAYER}'s conv window rewound before step {REWOUND_STEP}"


def plant_tail_rewind(model, prefill):
    """Layer 7's indexer compression tail (reassigned each step) rewound before the last step."""
    tails = (lambda c: c.layers[REWOUND_QSA_LAYER].compression_tails)
    failures = _rewound(model, prefill, lambda c: tails(c)["indexer"].clone(),
                        lambda c, s: tails(c).__setitem__("indexer", s))
    return failures, f"layer {REWOUND_QSA_LAYER}'s compression tail rewound before step {REWOUND_STEP}"


def plant_ple_rewind(model, prefill):
    """Layer 1's PLE short-conv window (conv slot 1, 956) rewound before the last step."""
    window = (lambda c: c.layers[1].conv_states)
    failures = _rewound(model, prefill, lambda c: window(c)[1].clone(), lambda c, s: window(c)[1].copy_(s))
    return failures, f"layer 1's PLE conv window rewound before step {REWOUND_STEP}"


def plant_span(model, prefill):
    """Decode capture starting at position 13, past the first query that excludes a group."""
    cap, failures = decode_failures(prefill, model, taps.Plan(decode_prefix=13))
    check(cap is None, "the short span was captured")
    return failures, "decode_prefix 13"


def plant_keyword(model, _prefill):
    """A boolean keyword added to every indexer call by a pre-hook."""
    def add_flag(_module, args, kwargs):
        return args, dict(kwargs, plant_flag=True)

    indexer = model.get_submodule("model.layers.3.self_attn.indexer")
    with hooked(lambda h: indexer.register_forward_pre_hook(h, with_kwargs=True), add_flag):
        _cap, failures = prefill_failures(model)
    return failures, "plant_flag=True on model.layers.3.self_attn.indexer"


# The post-hoc final-state plants: orientation still holds, exactness against the re-run does not,
# and the seam's unedited second capture reads the edited claimed record as moved.
FINAL_0 = "['model.layers.0.linear_attn.gated_delta_rule.out.1#0']"
FINAL_0_REDDENED = f"final states not bit-equal to their body re-run {FINAL_0}"
FINAL_0_MOVED = f"claimed records moved by the experts: {FINAL_0}"
# Each fragment names the site, row or count its plant targets; a tuple's fragments must all appear.
PLANTS = (
    ("cpu-capability", plant_cpu_capability, {
        "cpu-capability": "(ATEN_CPU_CAPABILITY, MKL_CBWR, dispatched) ('avx2', 'AVX2', 'AVX512'), "
                          "pinned to ('avx2', 'AVX2', 'AVX2')"}),
    # new in the fourth review:
    ("mkl-cbwr", plant_mkl_cbwr, {
        "cpu-capability": "('avx2', 'COMPATIBLE', 'AVX2'), pinned to ('avx2', 'AVX2', 'AVX2')"}),
    ("router-tag", plant_router_tag, {"non-tensor": "'router': ['out.0']"}),
    ("threads", plant_threads, {"threads": "torch threads (2, 1), the capture is pinned to 1"}),
    ("zero-fire", plant_zero_fire, {"zero-fire": "1 sites never fired: ['model.layers.0.linear_attn.conv1d']"}),
    ("duplicate-name", plant_duplicate, {
        "duplicate-name": "model.layers.0.linear_attn.in_proj_qkv.in.0#0 is already captured"}),
    ("by-shape", plant_by_shape, {"call-count": "model.layers.0.linear_attn.in_proj_b fired twice in forward 1"}),
    ("census", plant_census, {"census": "'projection@linear_attention': (91, 92)"}),
    ("renamed", plant_renamed, {"census": "off the named lists: ['model.layers.0.linear_attn.in_proj_a', "
                                          "'model.layers.0.linear_attn.in_proj_x']"}),
    ("uncited", plant_uncited, {"census": "without a cited line in FAMILY_LINES: ['plant']"}),
    ("rope-scaled", plant_rope_scaled, {"decode-vs-prefill": ("not bit-equal", "'rope_table:claimed:exact': 128")}),
    ("swap", plant_swap, {"identity": "'beta = sigmoid(in_proj_b) (559)': "
                                      "['model.layers.0.linear_attn.gated_delta_rule.in.beta#0']"}),
    ("unknown-module", plant_unknown_module, {"unknown-module": "Identity has no family"}),
    ("call-outside", plant_call_outside, {"unexpected-call": "apply_rotary_pos_emb called outside every owner module"}),
    ("call-stray", plant_call_stray, {"unexpected-call": "model called apply_rotary_pos_emb 1 times"}),
    ("keep-states", plant_keep_states, {
        "call-count": "model.layers.0.linear_attn.gated_delta_rule fired twice in forward 1"}),
    ("reprefill", plant_reprefill, {
        "recurrent-body": "'gated_delta_rule': ['torch_chunk_gated_delta_rule']",
        "recurrent-state": "without a cached initial_state: ['model.layers.0.linear_attn.gated_delta_rule'",
        "recurrent-query": "query lengths [10, 11, 12, 13, 14, 15, 16, 17]",
        "square": ("off the expected set", "'gated_delta_rule.in.initial_state': []"),
        "unmatched": "without a prefill counterpart [], declared",
        "state-chain": "'linear_attn.gated_delta_rule.in.initial_state <- out.1': (0, 48)",
        "non-tensor": "non-tensor parts {}, declared"}),
    ("seam-unmarked", plant_seam_unmarked, {
        "seam": "claimed records moved by the experts: ['model.layers.1.linear_attn.out_proj.in.0#0'"}),
    ("seam-overmarked", plant_seam_overmarked, {
        "seam": "do not reach: ['model.layers.0.linear_attn.out_proj.in.0#0'"}),
    ("short", plant_short, {"exclusion": "{3: (0, 0), 7: (0, 0)} over 8 positions: the indexer is dense",
                            "square": ("off the expected set", "'rope.in.cos': ['unjudged']")}),
    ("budget", plant_budget, {"exclusion": "excluded (runtime, predicted) {3: (2, 8), 7: (2, 8)}"}),
    ("state-transposed", plant_state_transposed, {
        "square": ("'value,key': 0.0}",
                   "from the captured outputs under both readings against the constructed key,value"),
        "state-chain": "['model.layers.0.linear_attn.gated_delta_rule.in.initial_state#0'"}),
    # new in the second review:
    ("prefill-state-transposed", plant_prefill_state_transposed, {
        "square": ("'value,key': 0.0}", "from the chunk body re-run from the captured inputs")}),
    ("nan", plant_nan, {"decode-vs-prefill": "NaN elements {'rope_table:claimed:exact': 1}"}),
    ("signed-zero", plant_signed_zero, {
        "decode-vs-prefill": "not bit-equal (unequal elements) {'rope_table:claimed:exact': 1}"}),
    ("uncompared", plant_uncompared, {"decode-vs-prefill": "compared nothing ['embedding:claimed:exact']"}),
    ("experts-swap", plant_experts_swap, {"identity": ("filing: experts in.1 is router out.2",
                                                      "['model.layers.0.mlp.experts.in.1#0'",
                                                      "filing: experts in.2 is router out.1")}),
    ("conv-module", plant_conv_module, {"conv-functional": ("{'model.layers.0.linear_attn.conv1d': 1,",
                                                            "called directly")}),
    ("partial-fires", plant_partial_fires, {
        "call-count": "over 8 forwards: {'plant.stray': 1}", "census": "'projection@model': (25, 24)",
        "unmatched": "('projection', 'in.0'), ('projection', 'out')], declared"}),
    ("align-shift", plant_align_shift, {"decode-vs-prefill": ("not bit-equal", "'embedding:claimed:exact': 1672")}),
    ("group-align", plant_group_align, {
        "unmatched": "unaligned decode records: ['model.layers.*.self_attn.indexer.compress_groups.out.0'",
        "decode-vs-prefill": "in-flight group records 0, derived 84"}),
    ("rewind", plant_rewind, {
        "state-chain": "['model.layers.6.linear_attn.gated_delta_rule.in.initial_state#7']",
        "decode-vs-prefill": ("not bit-equal", "'router:unclaimed_downstream_of_experts:exact': 2")}),
    ("conv-rewind", plant_conv_rewind, {
        "state-chain": "['model.layers.6.linear_attn.conv.in.conv_state#7']",
        "decode-vs-prefill": ("not bit-equal", "'router:unclaimed_downstream_of_experts:exact': 6")}),
    ("tail-rewind", plant_tail_rewind, {
        "state-chain": "['model.layers.7.self_attn.indexer.compress_groups.in.tail#7']"}),
    # new in the third review:
    ("state-swap", plant_state_swap, {"square": FINAL_0_REDDENED, "seam": FINAL_0_MOVED}),
    ("state-scale", plant_state_scale, {"square": FINAL_0_REDDENED, "seam": FINAL_0_MOVED}),
    ("identity-size", plant_identity_size, {
        "identity": "'filing: experts in.2 is router out.1, the top-k weights (740-741)': "
                    "['model.layers.0.mlp.experts.in.2#0'"}),
    ("ple-rewind", plant_ple_rewind, {
        "state-chain": "['model.layers.1.ple.conv.in.hidden_states#7']",
        "decode-vs-prefill": ("not bit-equal", "'router:unclaimed_downstream_of_experts:exact': 13")}),
    ("span", plant_span, {
        "decode-span": "miss the first excluding query 11 or complete only the groups ending at [15]"}),
    ("keyword", plant_keyword, {"non-tensor": "'indexer': ['in.cache', 'in.plant_flag']"}),
)


def clean(draw):
    """The hold column: both stages green on this draw; `(model, prefill capture)`."""
    model, (prefill, pre_ev), (decode, dec_ev) = stages.capture_draw(draw)
    print(f"clean draw {draw}: prefill {len(prefill.records)} records, decode {len(decode.records)}, "
          f"seam claimed held {pre_ev['seam']['claimed_held']} / unclaimed moved {pre_ev['seam']['unclaimed_moved']}, "
          f"excluded {pre_ev['exclusion']}, chains {[v['links'] for v in dec_ev['state-chain'].values()]}")
    return model, prefill


def main():
    env.preflight()
    bases = {draw: clean(draw) for draw in draws.DRAWS}
    redproof_lib.run_plants(PLANTS, bases[1])


if __name__ == "__main__":
    main()
