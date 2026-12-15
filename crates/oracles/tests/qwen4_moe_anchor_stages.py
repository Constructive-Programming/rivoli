#!/usr/bin/env python3
"""**The checks over a Qwen4-MoE taps capture, and the driver** (Q2's CPU half, second slice).
`qwen4_moe_anchor_taps` records; this module measures and judges. Every measure is a function of a
capture (and the model) returning evidence; every check calls one measure and raises through
`check`, returning the evidence it judged, so the golden writer can call the measures alone.

Per draw: a PREFILL over `taps.SEQUENCE` and a DECODE of cached single-token steps. What is
checked is the `CHECKS` table; the decode-against-prefill, state-chain and data-flow checks live in
`qwen4_moe_anchor_compare`. stdout is the JSON summary alone.

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \\
        crates/oracles/tests/qwen4_moe_anchor_stages.py
"""

import collections
import hashlib
import contextlib
import dataclasses
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_compare as compare  # noqa: E402
import qwen4_moe_anchor_judges as judges  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_probe as probe  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
from redproof_lib import check  # noqa: E402

# Census: fires per forward by family, from the layer pattern. Projections are named, so the count
# is the list's length and the names are checked too.
HC = ("block_inject_weight", "input_mix_weight_down", "input_mix_weight_up")
SHARED = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
          "mlp.shared_expert_gate")
LAYER_PROJECTIONS = {
    "linear_attention": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                         "linear_attn.in_proj_a", "linear_attn.out_proj"),
    "indexed_attention": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                          "self_attn.indexer.index_qk_proj"),
}
PLE_PROJECTIONS = ("ple.key_proj", "ple.value_proj")
MODEL_PROJECTIONS = ("model.hyper_connection_mixer.input_mix_weight_down",
                     "model.hyper_connection_mixer.input_mix_weight_up", "lm_head")
# Norms: two hc_norm per layer; QSA adds q/k_norm and the indexer's q/k layernorms; the PLE host
# norm_query/norm_key/norm_conv; the model's final norm.
_COMMON = {"decoder_layer": 1, "hyper_connection": 2, "router": 1, "experts": 1, "moe_block": 1,
           "shared_expert": 1, "activation": 1}
PER_LAYER_TYPE = {
    "linear_attention": dict(_COMMON, rmsnorm=2, gdn=1, conv=1, gated_delta_rule=1, rmsnorm_gated=1),
    "indexed_attention": dict(_COMMON, rmsnorm=6, attention_module=1, indexer=1, rope=3,
                              compress_groups=1, select=1, topk_mask=1, attention=1),
}
PER_PLE_HOST = {"ple": 1, "ngram": 1, "embedding": 1, "rmsnorm": 3, "conv": 1}
PER_MODEL = {"embedding": 1, "rope_table": 1, "compression_mask": 1, "recurrent_mask": 1,
             "hyper_connection": 1, "rmsnorm": 1, "projection": len(MODEL_PROJECTIONS)}
# tiny's declared pattern, not the built config, so the census cannot follow a moved config.
LAYER_COUNTS = dict(collections.Counter(tiny.INTENDED_LAYER_TYPES))
# Families with a non-tensor input or output leaf (positional or keyword, at any depth), and its
# parts. Inputs: always the cache handle, by keyword or positionally (978 hands it to the n-gram as
# `in.1`, 1551 to the PLE layer as `in.2`).
NON_TENSOR_PARTS = dict({f: ["in.cache"] for f in ("attention_module", "decoder_layer", "gdn", "indexer")},
                        ngram=["in.1"], ple=["in.2"])

_EAGER = {"attention": {"eager_attention_forward"}, "experts": {"eager"}, "ple_conv": {"causal_conv1d_fn"}}
BODY_WANT = {
    "prefill": dict(_EAGER, gated_delta_rule={"torch_chunk_gated_delta_rule"}, gdn_conv={"causal_conv1d_fn"}),
    "decode": dict(_EAGER, gated_delta_rule={"torch_recurrent_gated_delta_rule"},
                   gdn_conv={"causal_conv1d_update"}),
}

# Square records (last two axes equal): the judge of each `(family, part)`, and the full expected
# set of square roles with their verdicts per run.
SQUARE_JUDGES = {
    ("gated_delta_rule", "out.1"): "state", ("gated_delta_rule", "in.initial_state"): "state",
    ("attention", "out.1"): "causal_weights", ("attention_module", "out.1"): "causal_weights",
    ("attention", "in.attention_mask"): "causal_mask", ("topk_mask", "out"): "causal_mask",
}
EXPECTED_SQUARES = {
    "prefill": {("gated_delta_rule", "out.1"): "key,value", ("attention", "in.attention_mask"): "query,key",
                ("attention", "out.1"): "query,key", ("attention_module", "out.1"): "query,key",
                ("topk_mask", "out"): "query,key"},
    "decode": {("gated_delta_rule", "in.initial_state"): "key,value", ("gated_delta_rule", "out.1"): "key,value"},
}

SEAM_FACTOR = 1.01


# Measures.
def layer_projections(layer):
    """The projection names of one decoder layer, relative to it."""
    own = LAYER_PROJECTIONS[layer.layer_type] + SHARED
    own += tuple(f"{h}_hyper_connection.{p}" for h in ("attn", "mlp") for p in HC)
    return own + (PLE_PROJECTIONS if layer.ple is not None else ())


def expected_census(model):
    """Fires per forward by `(family, layer type)`, and the projection names, from the layer pattern."""
    layers = model.model.layers
    types = collections.Counter(layer.layer_type for layer in layers)
    check(dict(types) == LAYER_COUNTS, f"layer pattern {dict(types)}, want {LAYER_COUNTS}")
    want = collections.Counter({(f, "model"): n for f, n in PER_MODEL.items()})
    names = set(MODEL_PROJECTIONS)
    for i, layer in enumerate(layers):
        own = layer_projections(layer)
        per = collections.Counter(PER_LAYER_TYPE[layer.layer_type], projection=len(own))
        per.update(PER_PLE_HOST if layer.ple is not None else {})
        want.update({(f, layer.layer_type): n for f, n in per.items()})
        names.update(f"model.layers.{i}.{s}" for s in own)
    return want, names


def measure_census(model, cap):
    want, names = expected_census(model)
    want = collections.Counter({k: n * cap.forwards for k, n in want.items()})
    got = cap.census()["pairs"]
    projections = {s.name for s in cap.sites if s.family == "projection" and s.fires}
    keys = set(got) | set(want)
    return {
        "diff": {f"{f}@{t}": (got[(f, t)], want[(f, t)]) for f, t in keys if got[(f, t)] != want[(f, t)]},
        "projection_names_off": sorted(projections ^ names),
        "uncited": sorted({s.family for s in cap.sites if s.fires} - set(taps.FAMILY_LINES)),
        "per_forward": {k: v for k, v in cap.census().items() if k != "pairs"},
    }


def body_group(site):
    if site.family == "conv":
        return "gdn_conv" if site.name.endswith("linear_attn.conv") else "ple_conv"
    return site.family


def measure_bodies(cap, run):
    seen = collections.defaultdict(set)
    for s in cap.sites:
        seen[body_group(s)].update(s.bodies)
    return {group: sorted(seen[group]) for group, bodies in BODY_WANT[run].items() if seen[group] != bodies}


def measure_exclusion(model, cap):
    """`{layer: (runtime, predicted)}`: groups each selection dropped, counted by the reference's own
    selection on the captured scores at the captured budget, against the host prediction from the
    config (`tiny.excluded_per_query`)."""
    cfg, out = model.config, {}
    real = env.reference_module().select_compression_indices
    predicted = sum(tiny.excluded_per_query(cfg.indexer_budget, cfg.indexer_compress_ratio, len(cap.meta["ids"])))
    for site in (s for s in cap.sites if s.family == "select"):
        sink = []
        counting = probe.counting_selection(real, sink)
        for scores, mask in zip(cap.by_site(site.name, "in.scores"), cap.by_site(site.name, "in.attention_mask")):
            budget, group = scores["scalars"]["budget"], scores["scalars"]["group_size"]
            counting(scores["tensor"], mask["tensor"], budget, group_size=group)
        out[site.layer] = (sum(sink), predicted)
    return out


def constructed_state_orders(cap):
    mdl = env.reference_module()
    bodies = {taps.body_of(fn)[0].__name__: fn
              for fn in (mdl.torch_recurrent_gated_delta_rule, mdl.torch_chunk_gated_delta_rule)}
    dims = {r["tensor"].shape[-1] for r in cap.records.values()
            if SQUARE_JUDGES.get((r["family"], r["part"])) == "state"}
    return {d: judges.state_axis_order(d, bodies) for d in dims}


_RERUN_INPUTS = ("in.query", "in.key", "in.value", "in.g", "in.beta")


def rerun_states(cap):
    """`[(record name, captured final state, re-run final state)]`: each delta-rule call's body (the
    chunk rule in a prefill, the recurrent rule in a decode) re-run from its captured inputs,
    initial state and keywords. Same function, same bits in: the re-run must match bit for bit."""
    mdl, decode = env.reference_module(), cap.meta["run"] == "decode"
    body = taps.body_of(mdl.torch_recurrent_gated_delta_rule if decode else mdl.torch_chunk_gated_delta_rule)[0]
    parts = _RERUN_INPUTS + (("in.initial_state",) if decode else ()) + ("out.1",)
    out = []
    for site in _rule_sites(cap):
        for recs in zip(*(cap.by_site(site.name, p) for p in parts)):
            t = {r["part"]: r["tensor"] for r in recs}
            state = {"initial_state": t["in.initial_state"]} if decode else {}
            _o, rerun = body(t["in.query"], t["in.key"], t["in.value"], g=t["in.g"], beta=t["in.beta"],
                             **state, **recs[0]["scalars"])
            out.append((f"{site.name}.out.1#{recs[-1]['call']}", t["out.1"], rerun))
    return out


def _max_error(pairs):
    return max((float((a.double() - b.double()).abs().max()) for a, b in pairs), default=0.0)


def _scored(cap, state, reruns):
    """`(how, {order: max error})`: a prefill's final state against its re-run as-is (the
    constructed order) and transposed; a decode's state against its captured outputs."""
    if cap.meta["run"] == "prefill":
        other = {"key,value": "value,key", "value,key": "key,value"}.get(state, "other")
        return "the chunk body re-run from the captured inputs", {
            state: _max_error((c, r) for _n, c, r in reruns),
            other: _max_error((c, r.transpose(-1, -2)) for _n, c, r in reruns)}
    return "the captured outputs under both readings", judges.state_order_errors(
        state_triples(cap), env.reference_module().l2norm)


def _verdict(record, state):
    judge = SQUARE_JUDGES.get((record["family"], record["part"]))
    if judge == "state":
        return state
    return judges.causal_order(record["tensor"], judge) if judge else "unjudged"


def state_triples(cap):
    """`(query, output, state)` of every single-position delta-rule call."""
    out = []
    for site in (s for s in cap.sites if s.family == "gated_delta_rule"):
        triples = zip(*(cap.by_site(site.name, p) for p in ("in.query", "out.0", "out.1")))
        out += [tuple(x["tensor"] for x in t) for t in triples if t[0]["tensor"].shape[1] == 1]
    return out


def _single(constructed):
    verdicts = {o for per in constructed.values() for o in per.values()}
    return next(iter(verdicts)) if len(verdicts) == 1 else f"undetermined({sorted(verdicts)})"


def _is_square(t):
    return t.dim() >= 2 and t.shape[-1] == t.shape[-2] > 1


def _roles_off(roles, expected):
    keys = set(roles) | set(expected)
    return {f"{f}.{p}": sorted(roles.get((f, p), ())) for f, p in keys if roles.get((f, p)) != {expected.get((f, p))}}


def measure_squares(cap):
    """Every square record's verdict by role, against the run's expected roles; the constructed state
    order of both bodies; and both readings of the state scored against the captured outputs."""
    constructed = constructed_state_orders(cap)
    state = _single(constructed)
    squares = [r for r in cap.records.values() if _is_square(r["tensor"])]
    roles = collections.defaultdict(set)
    for r in squares:
        roles[(r["family"], r["part"])].add(_verdict(r, state))
    expected = EXPECTED_SQUARES[cap.meta["run"]]
    reruns = rerun_states(cap)
    scored_by, scored = _scored(cap, state, reruns)
    return {
        "constructed": constructed, "state": state, "count": len(squares), "off": _roles_off(roles, expected),
        "roles": {f"{f}.{p}": sorted(v) for (f, p), v in sorted(roles.items())},
        "of_expected_roles": sum((r["family"], r["part"]) in expected for r in cap.records.values()),
        "scored_by": scored_by, "scored": scored,
        "rerun": {"calls": len(reruns), "of_fires": sum(s.fires for s in _rule_sites(cap)),
                  "not_bit_equal": [n for n, c, r in reruns if not judges.same(c, r)]},
    }


def _moved(rec, other):
    return {n for n in rec if not judges.same(rec[n]["tensor"], other[n]["tensor"])}


def _excused(rec, moved, still):
    """The unmoved unclaimed selection records whose call moved a float record."""
    calls = {(rec[n]["site"], rec[n]["call"]) for n in moved if rec[n]["tensor"].is_floating_point()}
    return [n for n in still if judges.is_selection(rec[n]["tensor"]) and (rec[n]["site"], rec[n]["call"]) in calls]


def _claimed_counts(rec, moved):
    claimed = [n for n, r in rec.items() if r["claimed"]]
    return {
        "claimed_held": sum(n not in moved for n in claimed),
        "claimed_moved": sorted(n for n in claimed if n in moved),
        "claimed_selection_held": sum(judges.is_selection(rec[n]["tensor"]) for n in claimed if n not in moved),
    }


def measure_seam(model, cap):
    """A second prefill with every routed expert's `down_proj` scaled by `SEAM_FACTOR`: which records
    moved. An unmoved unclaimed selection record (discrete, so blind to a 1% change) is accepted only
    when a float record of the same call moved, and is listed."""
    with taps.scaled_experts(model, SEAM_FACTOR):
        other = taps.prefill_capture(model, cap.meta["ids"], cap.plan).records
    rec = cap.records
    check(rec.keys() == other.keys(), "the perturbed prefill captured a different record set")
    moved = _moved(rec, other)
    still = [n for n, r in rec.items() if not r["claimed"] and n not in moved]
    excused = _excused(rec, moved, still)
    return dict(_claimed_counts(rec, moved), **{
        "unclaimed_moved": sum(not rec[n]["claimed"] for n in moved),
        "unclaimed_still": sorted(set(still) - set(excused)),
        "selection_unmoved_with_moved_call": sorted({rec[n]["role"] + "." + rec[n]["part"] for n in excused}),
    })


# Checks: one per tag, each returning the evidence it judged.
def check_zero_fire(stage):
    silent = [s.name for s in stage.capture.sites if s.fires == 0]
    check(not silent, f"{len(silent)} sites never fired: {silent[:6]}")
    return {"sites": len(stage.capture.sites)}


def check_call_count(stage):
    cap = stage.capture
    off = {s.name: s.fires for s in cap.sites if s.fires and s.fires != cap.forwards}
    check(not off, f"sites fired other than once per forward over {cap.forwards} forwards: {off}")
    return {"forwards": cap.forwards}


def check_census(stage):
    ev = measure_census(stage.model, stage.capture)
    check(not ev["uncited"], f"families without a cited line in FAMILY_LINES: {ev['uncited']}")
    check(not ev["diff"], f"fires (got, want) per family@layer-type: {ev['diff']}")
    check(not ev["projection_names_off"], f"projection sites off the named lists: {ev['projection_names_off']}")
    return ev


def check_non_tensor(stage):
    seen = {f: sorted(v) for f, v in sorted(stage.capture.non_tensor_parts.items()) if v}
    check(seen == NON_TENSOR_PARTS, f"non-tensor parts {seen}, declared {NON_TENSOR_PARTS}")
    return seen


def check_body(stage):
    off = measure_bodies(stage.capture, "prefill")
    check(not off, f"bodies that ran, where they differ from the prefill bodies: {off}")
    return {"recurrent_states_to_keep": stage.capture.meta["recurrent_states_to_keep"]}


def check_recurrent_body(stage):
    off = measure_bodies(stage.capture, "decode")
    check(not off, f"bodies that ran, where they differ from the cached-decode bodies: {off}")
    return {}


def _rule_sites(cap):
    return [s for s in cap.sites if s.family == "gated_delta_rule"]


def check_recurrent_state(stage):
    cap = stage.capture
    stateless = [s.name for s in _rule_sites(cap) if len(cap.by_site(s.name, "in.initial_state")) != s.fires]
    check(not stateless, f"delta-rule calls without a cached initial_state: {stateless}")
    return {}


def check_recurrent_query(stage):
    cap = stage.capture
    lengths = {r["tensor"].shape[1] for s in _rule_sites(cap) for r in cap.by_site(s.name, "in.query")}
    check(lengths == {1}, f"delta-rule query lengths {sorted(lengths)}, want one position per step")
    return {}


def check_conv_functional(stage):
    fires = stage.capture.conv_module_fires
    loud = {n: c for n, c in fires.items() if c}
    check(fires and not loud, f"nn.Conv1d modules {fires}: called directly, a functional tap double-counts")
    return dict(fires)


def check_exclusion(stage):
    seen = measure_exclusion(stage.model, stage.capture)
    check(seen and all(got == want for got, want in seen.values()), f"excluded (runtime, predicted) {seen}")
    check(all(got > 0 for got, _ in seen.values()),
          f"excluded groups {seen} over {len(stage.ids)} positions: the indexer is dense by construction")
    return seen


def check_square(stage):
    ev = measure_squares(stage.capture)
    check(not ev["off"], f"square roles and verdicts off the expected set: {ev['off']}")
    check(0 < ev["count"] == ev["of_expected_roles"],
          f"{ev['count']} square records, {ev['of_expected_roles']} records of the expected square roles")
    scored, state, rerun = ev["scored"], ev["state"], ev["rerun"]
    oriented = scored[state] < min(v for k, v in scored.items() if k != state)
    check(oriented and not rerun["not_bit_equal"] and rerun["calls"] == rerun["of_fires"] > 0,
          f"state order scores {scored} from {ev['scored_by']} against the constructed {state}; final states "
          f"not bit-equal to their body re-run {rerun['not_bit_equal'][:6]}; {rerun['calls']} of "
          f"{rerun['of_fires']} delta-rule calls re-run")
    return ev


def check_seam(stage):
    ev = measure_seam(stage.model, stage.capture)
    check(not ev["claimed_moved"], f"claimed records moved by the experts: {ev['claimed_moved'][:6]}")
    check(not ev["unclaimed_still"], f"unclaimed records the experts do not reach: {ev['unclaimed_still'][:6]}")
    return ev


CHECKS = {
    "zero-fire": check_zero_fire, "call-count": check_call_count, "census": check_census,
    "non-tensor": check_non_tensor, "body": check_body, "recurrent-body": check_recurrent_body,
    "recurrent-state": check_recurrent_state, "recurrent-query": check_recurrent_query,
    "conv-functional": check_conv_functional, "exclusion": check_exclusion, "square": check_square,
    "seam": check_seam, "decode-vs-prefill": compare.check_decode_vs_prefill, "unmatched": compare.check_unmatched,
    "state-chain": compare.check_state_chain, "identity": compare.check_identity,
}
PREFILL_CHECKS = ("zero-fire", "call-count", "census", "non-tensor", "body", "conv-functional", "exclusion", "square",
                  "seam", "identity")
DECODE_CHECKS = ("zero-fire", "call-count", "census", "non-tensor", "recurrent-body", "recurrent-state",
                 "recurrent-query", "conv-functional", "square", "decode-vs-prefill", "unmatched", "state-chain",
                 "identity")


@dataclasses.dataclass(frozen=True)
class Stage:
    """One finished capture with what it is judged against."""

    model: torch.nn.Module
    ids: list
    capture: taps.Capture

    def run(self, tags):
        """`(failures, evidence)`: `{tag: message}` for every check that reddens (AssertionError only),
        `{tag: evidence}` for every one that held."""
        failures, evidence = {}, {}
        for tag in tags:
            try:
                evidence[tag] = CHECKS[tag](self)
            except AssertionError as e:
                failures[tag] = str(e)
        return failures, evidence


@dataclasses.dataclass(frozen=True)
class DecodeStage(Stage):
    prefill: taps.Capture


def _captured(capture_fn, *args):
    try:
        return capture_fn(*args), {}
    except taps.Refusal as e:
        return None, {e.tag: str(e)}


def prefill_stage(model, ids=tuple(taps.SEQUENCE), plan=taps.Plan(), cache=None):
    """`(capture, failures, evidence)`; a refusal is the only failure of a capture that did not finish."""
    cap, refused = _captured(taps.prefill_capture, model, list(ids), plan, cache)
    if refused:
        return None, refused, {}
    return (cap, *Stage(model, list(ids), cap).run(PREFILL_CHECKS))


def decode_stage(model, prefill, plan=taps.Plan()):
    ids = prefill.meta["ids"]
    cap, refused = _captured(taps.decode_capture, model, ids, plan)
    if refused:
        return None, refused, {}
    return (cap, *DecodeStage(model, ids, cap, prefill).run(DECODE_CHECKS))


def capture_draw(draw):
    """`(model, prefill run, decode run)` of one draw, each run `(capture, evidence)`, pre-golden and
    every check green, else AssertionError naming every failing check."""
    model, _meta = tiny.build(draw)
    tiny.assert_pre_golden(model, model.config)
    prefill, failures, pre_ev = prefill_stage(model)
    check(not failures, "prefill:\n" + json.dumps(failures, indent=1))
    decode, failures, dec_ev = decode_stage(model, prefill)
    check(not failures, "decode:\n" + json.dumps(failures, indent=1))
    return model, (prefill, pre_ev), (decode, dec_ev)


def capture_digest(cap):
    """sha256 over every record's name, dtype, shape and bytes in capture order: the identity two
    runs are compared by to say whether a capture repeats."""
    h = hashlib.sha256()
    for name, r in cap.records.items():
        h.update(f"{name}|{r['dtype']}|{tuple(r['tensor'].shape)}|{draws.tensor_sha(r['tensor'])}\n".encode())
    return h.hexdigest()


def _run_report(cap, evidence):
    return {
        "records": len(cap.records), "digest": capture_digest(cap),
        "marks": dict(collections.Counter(r["mark"] for r in cap.records.values())),
        "bodies": sorted({(body_group(s), b) for s in cap.sites for b in s.bodies}),
        "squares": evidence["square"]["roles"],
        "census_per_forward": evidence["census"]["per_forward"],
    }


def summary(prefill_run, decode_run):
    """Per run (records, marks, bodies, squares, census), then the prefill's and the decode's evidence;
    the decode-against-prefill float rows are labelled REPORT."""
    (pre, pre_ev), (dec, dec_ev) = prefill_run, decode_run
    check(set(pre_ev) == set(PREFILL_CHECKS) and set(dec_ev) == set(DECODE_CHECKS), "summary of a failing run")
    return {
        "threads": pre.meta["threads"], "cpu_capability": pre.meta["cpu_capability"],
        "runs": {"prefill": _run_report(pre, pre_ev), "decode": _run_report(dec, dec_ev)},
        "prefill": {k: pre_ev[k] for k in ("body", "conv-functional", "exclusion", "seam", "identity", "non-tensor")},
        "decode": {k: dec_ev[k] for k in ("unmatched", "state-chain", "identity")},
        "state_order": {"constructed": dec_ev["square"]["constructed"], "scored": dec_ev["square"]["scored"]},
        "decode_vs_prefill": {"checked_exact_and_integer": {k: v for k, v in dec_ev["decode-vs-prefill"].items()
                                                            if k.endswith(":exact")},
                              "REPORT_float_not_judged": {k: v for k, v in dec_ev["decode-vs-prefill"].items()
                                                          if k.endswith(":report")}},
        "not_tapped": taps.NOT_TAPPED,
        "family_lines": taps.FAMILY_LINES,
    }


def main():
    env.preflight()
    out = {}
    # stdout carries the JSON alone; what the model build prints goes to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        for draw in draws.DRAWS:
            _model, prefill_run, decode_run = capture_draw(draw)
            out[draws.salt_of(draw)] = summary(prefill_run, decode_run)
    print(json.dumps(out, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
