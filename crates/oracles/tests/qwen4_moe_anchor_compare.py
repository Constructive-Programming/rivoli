#!/usr/bin/env python3
"""**The decode-against-prefill, state-chain and data-flow checks of a Qwen4-MoE taps capture**
(`qwen4_moe_anchor_stages` runs them; bare line numbers as in `qwen4_moe_anchor_taps`). Each
`check_*` takes a stage, calls one measure and raises through `check`, returning its evidence.

Decode against prefill: decode step t is read against prefill position t. A row is
`family:mark:verdict`; an `exact` row (integers, stream-free parts, lookups) is judged by RAW BITS,
a `report` row is reported only (tolerances come from measured fp32 floors, later). Every declared
row must compare at least one record, and the group records skipped while their group is in flight
must number what the span and the compression ratio say."""

import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_judges as judges  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
from redproof_lib import check  # noqa: E402

# Exact families: lookups and position-only functions, bit-equal whatever the batch; a stream-free
# part and every integer record is exact too.
EXACT_FAMILIES = frozenset({"embedding", "rope_table", "compression_mask", "recurrent_mask", "ngram"})
# Records over compression groups, by `(site suffix, part)`: the axis the groups lie on.
GROUP_AXIS = {("indexer.compress_groups", "out.0"): 1, ("indexer.k_layernorm", "in.0"): 1,
              ("indexer.k_layernorm", "out"): 1, **{("indexer.rope_group_k", p): 1
                                                    for p in ("in.q", "in.cos", "in.sin", "out")}}
SCORE_PARTS = {("indexer.select", "in.scores"): "groups on the last axis"}
# Every row the clean decode compares, each at least once (the clean capture's rows, both draws):
# per family, its cells as mark (Claimed / Unclaimed) and verdict (Exact / Report).
_ROW_CELLS = {
    "activation": "CR UR", "attention": "UR", "attention_module": "CE UR", "compress_groups": "CE UR",
    "compression_mask": "CE", "conv": "CE CR UR", "decoder_layer": "CE CR UR", "embedding": "CE",
    "experts": "CE CR UE UR", "gated_delta_rule": "CR UR", "gdn": "CR UR", "hyper_connection": "CR UR",
    "indexer": "CE UE UR", "moe_block": "CR UR", "ngram": "CE", "ple": "CE UR", "projection": "CR UR",
    "recurrent_mask": "CE", "rmsnorm": "CR UR", "rmsnorm_gated": "CR UR", "rope": "CE UR", "rope_table": "CE",
    "router": "CE CR UE UR", "select": "CE UE UR", "shared_expert": "CR UR", "topk_mask": "UE UR",
}
_MARK, _VERDICT = {"C": taps.CLAIMED, "U": taps.UNCLAIMED}, {"E": "exact", "R": "report"}
EXPECTED_ROWS = frozenset(f"{family}:{_MARK[m]}:{_VERDICT[v]}"
                          for family, cells in _ROW_CELLS.items() for m, v in cells.split())
# Roles only a cached decode step has, each chained to the previous step by `STATE_CHAINS`.
DECODE_ONLY = {
    ("conv", "in.conv_state"): "the fused decode conv's cached window (221)",
    ("conv", "out.conv_state"): "the same window after the in-place update (221)",
    ("gated_delta_rule", "in.initial_state"): "the cached recurrent state (564)",
    ("compress_groups", "in.tail"): "the cached incomplete group (1343)",
}
# `(site suffix, state input, state left, view of the input, view of what is left)`: one chain per
# site. The PLE short conv has no state part of its own: its decode input is the cached window with
# the new position appended (956, cache_utils.py `update_conv_state`), so the window a step reads
# is all of its input but the last position, and the window it leaves is all but the first.
_WHOLE = (lambda t: t, lambda t: t)
STATE_CHAINS = (("linear_attn.conv", "in.conv_state", "out.conv_state", *_WHOLE),
                ("linear_attn.gated_delta_rule", "in.initial_state", "out.1", *_WHOLE),
                ("self_attn.indexer.compress_groups", "in.tail", "out.1", *_WHOLE),
                ("ple.conv", "in.hidden_states", "in.hidden_states", lambda t: t[..., :-1], lambda t: t[..., 1:]))

# `(label, consumer suffix, part, producer suffix, part, map)`. The first is a data-flow identity;
# the two experts rows are FILING checks: 740 unpacks the router's tuple and 741 hands the same
# tensors on, so each compares one object captured at two sites.
IDENTITIES = (
    ("beta = sigmoid(in_proj_b) (559)", "linear_attn.gated_delta_rule", "in.beta", "linear_attn.in_proj_b",
     "out", torch.sigmoid),
    ("filing: experts in.1 is router out.2, the top-k indices (740-741)", "mlp.experts", "in.1", "mlp.gate",
     "out.2", None),
    ("filing: experts in.2 is router out.1, the top-k weights (740-741)", "mlp.experts", "in.2", "mlp.gate",
     "out.1", None),
)


def _role_entry(table, record):
    """`table`'s value for the record's `(site suffix, part)`, or None."""
    site, part = record["site"], record["part"]
    return next((v for (suffix, p), v in table.items() if p == part and site.endswith(suffix)), None)


def _pair(record, prefill_t, step, group_align):
    """`(grouped, pair)`: whether a group alignment read the record, and its aligned pair."""
    axis = _role_entry(GROUP_AXIS, record) if group_align else None
    if axis is not None:
        return True, judges.group_aligned(prefill_t, record["tensor"], step, axis)
    if group_align and _role_entry(SCORE_PARTS, record):
        return True, judges.score_aligned(prefill_t, record["tensor"], step)
    return False, judges.aligned(prefill_t, record["tensor"], step)


def is_exact(record):
    t = record["tensor"]
    return not t.is_floating_point() or record["family"] in EXACT_FAMILIES or taps.stream_free_part(
        record["family"], record["part"])


def _new_row():
    return {"compared": 0, "in_flight": 0, "deferred": 0, "max_abs": 0.0, "unequal": 0, "nan": 0}


def _score(row, a, b, exact):
    """One compared pair: NaN elements of both sides, the largest finite difference, and for an
    exact row the elements whose raw bits differ."""
    row["compared"] += 1
    if a.is_floating_point():
        row["nan"] += int(a.isnan().sum() + b.isnan().sum())
        diff = (a.double() - b.double()).abs().nan_to_num(0.0)
        row["max_abs"] = max(row["max_abs"], float(diff.max()) if diff.numel() else 0.0)
    if exact:
        row["unequal"] += judges.unequal_bits(a, b)


def measure_decode_vs_prefill(decode, prefill, ratio):
    """Rows per `family:mark:verdict`, plus the roles with no prefill counterpart and the records no
    alignment fits. `in_flight` counts group records whose group is incomplete at the step,
    `deferred` non-positional records before the last step."""
    n, plan = len(prefill.meta["ids"]), decode.plan
    rows = collections.defaultdict(_new_row)
    absent, unaligned = set(), set()
    for r in (r for r in decode.records.values() if r["family"] not in plan.uncompared):
        p = prefill.records.get(f"{r['site']}.{r['part']}#0")
        if p is None:
            absent.add((r["family"], r["part"]))
            continue
        step = judges.Step(t=decode.meta["prefix"] + r["call"], n=n, ratio=ratio, shift=plan.align_shift)
        grouped, pair = _pair(r, p["tensor"], step, plan.group_align)
        row = rows[f"{r['family']}:{r['mark']}:{'exact' if is_exact(r) else 'report'}"]
        if pair is None:
            unaligned.add(f"{r['role']}.{r['part']}")
        elif pair:
            _score(row, *pair, is_exact(r))
        else:
            row["in_flight" if grouped else "deferred"] += 1
    return {"rows": dict(sorted(rows.items())), "absent": absent, "unaligned": sorted(unaligned)}


def expected_in_flight(decode, ratio):
    """Group records skipped in flight: one per group role and indexed layer at every captured step
    whose group is incomplete."""
    steps = range(decode.meta["prefix"], len(decode.meta["ids"]))
    incomplete = sum(1 for t in steps if (t + 1) % ratio)
    return len(GROUP_AXIS) * tiny.INTENDED_LAYER_TYPES.count("indexed_attention") * incomplete


def _row_faults(rows):
    return {
        "unequal": {k: v["unequal"] for k, v in rows.items() if v["unequal"]},
        "nan": {k: v["nan"] for k, v in rows.items() if v["nan"]},
        "idle": sorted(k for k in EXPECTED_ROWS if not rows.get(k, {}).get("compared")),
        "undeclared": sorted(set(rows) - EXPECTED_ROWS),
    }


def check_decode_vs_prefill(stage):
    ratio = stage.model.config.indexer_compress_ratio
    rows = measure_decode_vs_prefill(stage.capture, stage.prefill, ratio)["rows"]
    f = _row_faults(rows)
    in_flight, want = sum(v["in_flight"] for v in rows.values()), expected_in_flight(stage.capture, ratio)
    check(not any(f.values()) and in_flight == want,
          f"decode against prefill: exact rows not bit-equal (unequal elements) {f['unequal']}; NaN elements "
          f"{f['nan']}; declared rows that compared nothing {f['idle']}; rows off the declared set "
          f"{f['undeclared']}; in-flight group records {in_flight}, derived {want}")
    return rows


def check_unmatched(stage):
    ratio = stage.model.config.indexer_compress_ratio
    ev = measure_decode_vs_prefill(stage.capture, stage.prefill, ratio)
    check(ev["absent"] == set(DECODE_ONLY), f"decode roles without a prefill counterpart {sorted(ev['absent'])}, "
                                            f"declared {sorted(DECODE_ONLY)}")
    check(not ev["unaligned"], f"unaligned decode records: {ev['unaligned']}")
    return {"decode_only": {f"{f}.{p}": why for (f, p), why in DECODE_ONLY.items()}}


def measure_state_chains(model, cap):
    """Per chain: each step's state input against the state the previous CALL left, and step 0's
    against the cache read after the uncaptured prefix (`taps.prefix_states`), bit for bit. Links
    wanted: one per step at every site whose owner module the model has."""
    owners, layers = {n for n, _m in model.named_modules()}, range(len(model.model.layers))
    out = {}
    for chain in STATE_CHAINS:
        suffix, into, left = chain[:3]
        links = [link for s in cap.sites if s.name.endswith(suffix) for link in _chain_links(cap, s.name, chain)]
        sites = sum(f"model.layers.{i}.{suffix}".rsplit(".", 1)[0] in owners for i in layers)
        out[f"{suffix}.{into} <- {left}"] = {"links": len(links), "unequal": [n for n, held in links if not held],
                                             "want": sites * cap.forwards}
    return out


def _chain_links(cap, site, chain):
    """`[(record name, held)]` for each state input of one site."""
    _suffix, into, left, into_view, left_view = chain
    left_by_call = {r["call"]: left_view(r["tensor"]) for r in cap.by_site(site, left)}
    links = []
    for r in cap.by_site(site, into):
        prev = cap.meta["prefix_states"].get(site) if r["call"] == 0 else left_by_call.get(r["call"] - 1)
        links.append((f"{site}.{into}#{r['call']}", prev is not None and judges.same(into_view(r["tensor"]), prev)))
    return links


def check_state_chain(stage):
    ev = measure_state_chains(stage.model, stage.capture)
    short = {k: (v["links"], v["want"]) for k, v in ev.items() if v["links"] != v["want"]}
    check(not short, f"state chains whose links (got, want = sites x steps) are off: {short}")
    broken = {k: v["unequal"] for k, v in ev.items() if v["unequal"]}
    check(not broken, f"a step's state input is not the state the previous step left: {broken}")
    return ev


def measure_identities(cap):
    """Per identity: calls compared, the consumer sites whose call counts differ from the producer's,
    and the calls whose consumer input is not the producer's output."""
    out = {}
    for label, consumer, c_part, producer, p_part, fn in IDENTITIES:
        compared, counts_off, broken = 0, [], []
        for site in (s for s in cap.sites if s.name.endswith(consumer)):
            c_recs, p_recs = cap.by_site(site.name, c_part), cap.by_site(site.name[: -len(consumer)] + producer, p_part)
            counts_off += [] if len(c_recs) == len(p_recs) else [f"{site.name}: {len(c_recs)} vs {len(p_recs)}"]
            for c, p in zip(c_recs, p_recs):
                compared += 1
                broken += [] if _identity_holds(c["tensor"], p["tensor"], fn) else [f"{site.name}.{c_part}#{c['call']}"]
        out[label] = {"compared": compared, "counts_off": counts_off, "broken": broken}
    return out


def _identity_holds(consumed, produced, fn):
    """The consumer's input equals the mapped producer output, read in the consumer's shape; a
    different element count is a broken identity, not an error."""
    want = fn(produced) if fn else produced
    return want.numel() == consumed.numel() and judges.same(consumed, want.reshape(consumed.shape))


def check_identity(stage):
    ev = measure_identities(stage.capture)
    check(all(v["compared"] and not v["counts_off"] for v in ev.values()),
          f"an identity compared no call, or unequal call counts: {ev}")
    broken = {k: v["broken"][:4] for k, v in ev.items() if v["broken"]}
    check(not broken, f"data-flow identities and filing checks broken: {broken}")
    return ev
