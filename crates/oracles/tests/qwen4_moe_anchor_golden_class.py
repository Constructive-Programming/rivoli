#!/usr/bin/env python3
"""**Reproducibility class of each Qwen4-MoE golden record**: `exact` (a kernel is held to it bit for
bit), `ordered_selection` (integer ids in the order of fp scores: two ids whose scores lie inside a
tolerance may legitimately swap, so the record carries its measured score gaps), `selection_mask`
(a float mask built from an ordered selection: bit-equal exactly when the selected SET is equal, so it
carries its selection's boundary gap) or `report` (fp arithmetic: scoreable only under a measured
tolerance row). Declared in `CLASS_TABLE`, measured on the capture; any disagreement refuses, and so
does a family or an integer part the table omits.

Measured, never computed:
  * an integer part is declared either plumbing (`exact`: ids, positions, cumulative-count masks) or
    `ordered_selection`. For integer parts the capture side of the table check is a lookup in
    `ORDERED_SOURCES`, two tables agreeing; the measurement is the order check: the ids must be the
    distinct, strictly score-ordered top-k of the cited captured score record (same call), and a tie
    (gap 0) among the selected or at the boundary refuses, since no tie was observed and none is
    recorded. The minimum gaps are recorded with their unit (`GAP_NOTE`). For a grouped selection the
    whole cited cumulative mask must be `arange` from 0 (so ranks are KV indices), and the
    `group_size - 1` tail columns after the budget are held to the first-party construction from the
    captured mask (`select_compression_indices`, MOD:1237-1240): plumbing-exact;
  * a float part is `exact` only when it is a row-gather of a stored parameter (every row of its last
    axis, in chunks of a parameter's row width, byte-equal to a row of that parameter) or a byte copy
    of an earlier exact record. A declared `selection_mask` holds at most two values, both in
    {0, fp32 min} (all zero is legitimate when nothing is masked), and must equal, bit for bit, the
    first-party `build_selection_mask` of its cited ordered record (`MASK_SOURCES`); the capture side
    of its table check is that lookup, the measurement is the rebuild.

The layer-0 `SITE_EXACT` rows hold only while layer 0 is not a PLE host: a PLE host's residual
passes through its PLE block first, and the capture check refuses the rows then. `MOD:n` is
`modeling_qwen4_moe.py` at the pinned tag."""

import collections
import pathlib
import sys
from typing import NamedTuple

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from transformers import masking_utils  # noqa: E402

import qwen4_moe_anchor_draws as draws  # noqa: E402
from redproof_lib import check  # noqa: E402

EXACT, REPORT, MASK, ORDERED = "exact", "report", "selection_mask", "ordered_selection"
_MASK_INTS = ("in.attention_mask",)  # cumulative valid-token counts (MOD:1653, 1213-1216)
# Per family, every integer part and the float parts that are not arithmetic; every other float part
# is REPORT. A family missing here refuses, and so does an integer part missing from its row.
CLASS_TABLE = {
    "embedding": {"in.0": EXACT, "out": EXACT},  # ids; nn.Embedding lookup (MOD:1623)
    "ngram": {"in.0": EXACT, "out": EXACT},  # ids; lookup of the integer hash ids, flatten(-2) (MOD:908)
    "ple": {"in.1": EXACT},  # the PLE ids (MOD:978)
    "compression_mask": {"in.inputs_embeds": EXACT, "out": EXACT},  # embedding output; integer mask (MOD:1653)
    "recurrent_mask": {"in.inputs_embeds": EXACT},  # (MOD:1654)
    "rope_table": {"in.0": EXACT, "in.1": EXACT},  # x; position ids. out.0/out.1 are fp32 cos/sin (MOD:1086-1094)
    "decoder_layer": {"in.attention_mask": EXACT, "in.ple_input_ids": EXACT},
    "attention_module": dict.fromkeys(_MASK_INTS, EXACT), "compress_groups": dict.fromkeys(_MASK_INTS, EXACT),
    "conv": {"in.weight": EXACT},  # the stored conv1d weight handed to the functional conv (MOD:227, 959)
    "attention": {"in.attention_mask": MASK},  # the top-k mask (MOD:1465, 1476)
    "topk_mask": {"out": MASK, "in.topk_indices": ORDERED},  # (MOD:1458-1465)
    "router": {"out.2": ORDERED},  # torch.topk over softmax(logits) (MOD:718-720)
    "experts": {"in.1": ORDERED},  # the router's indices handed on (MOD:740-741)
    "indexer": {"in.attention_mask": EXACT, "out": ORDERED},  # select's return (MOD:1362)
    "select": {"in.attention_mask": EXACT, "out": ORDERED},  # select_topk_indices, groups expanded (MOD:1105-1246)
    **{f: {} for f in ("activation", "gated_delta_rule", "gdn", "hyper_connection", "moe_block", "projection",
                       "rmsnorm", "rmsnorm_gated", "rope", "shared_expert")},
}
# Sites whose float part is a copy of an exact record although its family's part is arithmetic
# elsewhere. Layer 0's residual is `inputs_embeds.repeat(hc_count)` (MOD:1663-1665) and its attention
# hyper-connection returns that input unchanged as out.1 (MOD:1521); the PLE host's two projections
# read the n-gram embedding's output (MOD:978-980).
_LAYER0_HC = "model.layers.0.attn_hyper_connection"
SITE_EXACT = frozenset({
    ("model.layers.0", "in.0"), (_LAYER0_HC, "in.0"), (_LAYER0_HC, "out.1"), (f"{_LAYER0_HC}.hc_norm", "in.0"),
    ("model.layers.1.ple.key_proj", "in.0"), ("model.layers.1.ple.value_proj", "in.0"),
})
FLOAT_MIN = torch.finfo(torch.float32).min


class Source(NamedTuple):
    """The score record an ordered selection is read against: the record's site with `site_from`
    replaced by `site_to`, part `part`, the same call; `kind` says how ids map onto scores."""

    site_from: str
    site_to: str
    part: str
    kind: str


# `logits`: ids index the scores' last axis directly; topk runs over softmax(logits), a monotone map,
# so the absolute logit gap is the log-ratio of the two probabilities. `groups`: the first `budget`
# ids are complete groups expanded to `group_size` consecutive KV indices, -1 padded; the candidates
# are the complete groups of each query (the cited mask's counts // group_size).
ORDERED_SOURCES = {
    ("router", "out.2"): Source("", "", "out.0", "logits"),
    ("experts", "in.1"): Source("mlp.experts", "mlp.gate", "out.0", "logits"),
    ("select", "out"): Source("", "", "in.scores", "groups"),
    ("indexer", "out"): Source("self_attn.indexer", "self_attn.indexer.select", "in.scores", "groups"),
    ("topk_mask", "in.topk_indices"): Source("self_attn.topk_mask", "self_attn.indexer.select", "in.scores", "groups"),
}
# The ordered record each selection mask is `build_attention_mask_from_topk` of (MOD:1465-1470).
MASK_SOURCES = {
    ("topk_mask", "out"): Source("", "", "in.topk_indices", "set"),
    ("attention", "in.attention_mask"): Source("self_attn.attention", "self_attn.topk_mask", "in.topk_indices", "set"),
}
UNIT = {
    "logits": "router logit before softmax: a gap is the log of the two probabilities' ratio",
    "groups": "indexer group score, relu(q.k) summed over heads / sqrt(index_head_dim): not a logit",
}
GAP_NOTE = {
    "selected": "adjacent pairs in selection order, each pair's score difference",
    "boundary": "the last selected score minus the best valid unselected score, per row",
    "min_abs": "the minimum over all rows of one record and call",
    "min_rel": "groups only, the minimum of (a - b) / max(|a|, |b|) over the same pairs",
    "ties": "a zero gap refuses the golden; none was observed, so no tie is recorded",
    "margins": "per-row margins are recomputable from the score record named `source` (vendored when "
               "`source_vendored`); these goldens promise no margin-conditional compare",
    "tail_columns": "groups: the group_size - 1 columns after the budget, held to the first-party "
                    "construction from the captured mask (select_compression_indices, MOD:1237-1240): "
                    "plumbing-exact",
    "derived_from": "selection_mask: the ordered record it is rebuilt from bit for bit; it carries that "
                    "record's boundary gap only, since a mask is the selected set",
}


def parameter_rows(model):
    """`{row width: set of row bytes}` over every parameter, each viewed as rows of its last axis."""
    rows = collections.defaultdict(set)
    for _name, p in model.named_parameters():
        t = p.detach().contiguous()
        width = t.shape[-1] if t.dim() else 1
        rows[width].update(r.tobytes() for r in t.reshape(-1, width).numpy())
    return rows


def _gathered(t, rows):
    flat = t.detach().contiguous()
    if flat.numel() == 0 or not flat.dim():
        return False
    widths = [w for w in rows if flat.shape[-1] % w == 0]
    return any(all(c.tobytes() in rows[w] for c in flat.reshape(-1, w).numpy()) for w in widths)


def two_valued(t):
    """At most two values, both in {0, fp32 min}: all zero is a mask that masks nothing."""
    return t.numel() > 0 and bool(((t == 0) | (t == FLOAT_MIN)).all())


def declared(record):
    row = CLASS_TABLE.get(record["family"])
    check(row is not None, f"family {record['family']} has no class row in CLASS_TABLE")
    if not record["tensor"].is_floating_point():
        check(row.get(record["part"]) in (EXACT, ORDERED),
              f"undeclared integer record {record['family']}.{record['part']}: declare it plumbing or ordered_selection")
    if (record["site"], record["part"]) in SITE_EXACT:
        return EXACT
    return row.get(record["part"], REPORT)


def _name(record):
    return f"{record['site']}.{record['part']}#{record['call']}"


def source_name(record, src):
    check(record["site"].endswith(src.site_from), f"{record['site']} does not end with {src.site_from!r}")
    return f"{record['site'].removesuffix(src.site_from)}{src.site_to}.{src.part}#{record['call']}"


def _cited(cap, table, record, what):
    src = table.get((record["family"], record["part"]))
    check(src is not None, f"{record['family']}.{record['part']} is {what} with no source row")
    name = source_name(record, src)
    check(name in cap.records, f"{what} source {name} was not captured")
    return src, name, cap.records[name]


# Ordered selections: rows of (selected scores in selection order, valid unselected scores).
def _logit_rows(scores, ids):
    width = scores.shape[-1]
    for srow, irow in zip(scores.reshape(-1, width).tolist(), ids.reshape(-1, ids.shape[-1]).tolist()):
        check(len(set(irow)) == len(irow) and all(0 <= i < width for i in irow), f"ids {irow} are not distinct in range")
        yield [srow[i] for i in irow], [srow[c] for c in range(width) if c not in irow]


def _block_group(block, group_size):
    """The group one block of expanded ids names, or None for an all -1 block."""
    if block == [-1] * group_size:
        return None
    g = block[0] // group_size
    check(block == list(range(g * group_size, (g + 1) * group_size)), f"ids {block} are not one expanded group")
    return g


def _selected_groups(ids, group_size, valid):
    blocks = [_block_group(ids[i:i + group_size], group_size) for i in range(0, len(ids), group_size)]
    groups = [g for g in blocks if g is not None]
    want = min(len(blocks), valid)
    check(blocks[:len(groups)] == groups and len(groups) == want and max(groups, default=-1) < valid,
          f"selected groups {blocks} are not the first {want} slots of {valid} complete groups, -1 after")
    check(len(set(groups)) == len(groups), f"selected groups {groups} are not distinct")
    return groups


def _query_counts(mask, queries, where):
    """Each query's valid-token count; the whole mask must be arange from 0, so ranks are KV indices."""
    check(mask.dim() == 2 and mask.shape[0] == 1 and mask[0].tolist() == list(range(mask.shape[-1])),
          f"{where}: the cited mask is not arange from 0 (packed, padded or static prefix)")
    return mask[0, -queries:].tolist()


def _tail(row, count, group_size, where):
    """MOD:1237-1240: the unfinished group's ranks after the budget, -1 at or past the query's count."""
    base = count // group_size * group_size
    want = [base + j if base + j < count else -1 for j in range(group_size - 1)]
    check(row == want, f"{where}: tail columns {row}, the first-party construction gives {want}")


def _group_rows(scores_rec, ids, where, mask):
    s, scalars = scores_rec["tensor"], scores_rec["scalars"]
    group_size, budget = scalars["group_size"], scalars["budget"]
    check(s.shape[0] == 1 and budget % group_size == 0 and ids.shape[-1] == budget + group_size - 1,
          f"{where}: ids width {ids.shape[-1]} is not budget {budget} + group_size {group_size} - 1, batch 1")
    for srow, irow, count in zip(s[0].tolist(), ids[0].tolist(), _query_counts(mask, s.shape[-2], where)):
        _tail(irow[budget:], count, group_size, where)
        groups = _selected_groups(irow[:budget], group_size, count // group_size)
        yield [srow[g] for g in groups], [srow[c] for c in range(count // group_size) if c not in groups]


def _gap(a, b, where):
    check(a > b, f"{where}: {'a tie' if a == b else 'not the score-ordered top-k'} (score {b} after {a})")
    return a - b, (a - b) / max(abs(a), abs(b))


def _mins(gaps, kind):
    out = {"pairs": len(gaps), "min_abs": min((g[0] for g in gaps), default=None)}
    if kind == "groups":
        out["min_rel"] = min((g[1] for g in gaps), default=None)
    return out


def ordered_gaps(record, cap):
    """The cited score record, and the minimum gaps between adjacent selected scores and at the
    boundary (last selected against the best valid unselected), after checking the order."""
    src, name, scores = _cited(cap, ORDERED_SOURCES, record, ORDERED)
    if src.kind == "logits":
        rows = list(_logit_rows(scores["tensor"], record["tensor"]))
    else:
        mask = cap.records[name.replace(f".{src.part}#", ".in.attention_mask#")]["tensor"]
        rows = list(_group_rows(scores, record["tensor"], _name(record), mask))
    selected = [_gap(a, b, name) for sel, _ in rows for a, b in zip(sel, sel[1:])]
    boundary = [_gap(sel[-1], max(rest), name) for sel, rest in rows if sel and rest]
    out = {"source": name, "kind": src.kind, "unit": UNIT[src.kind], "rows": len(rows),
           "selected": _mins(selected, src.kind), "boundary": _mins(boundary, src.kind)}
    if src.kind == "groups":
        out["tail_columns"] = scores["scalars"]["group_size"] - 1
    return out


def mask_gaps(record, cap):
    """A selection mask, held to two values and to the first-party rebuild from its cited ordered
    record, carries that record's score source and boundary gap."""
    t, where = record["tensor"], _name(record)
    check(two_valued(t), f"declared selection mask {where} holds a value outside {{0, fp32 min}}")
    _src, name, ids = _cited(cap, MASK_SOURCES, record, MASK)
    built = masking_utils.build_selection_mask(ids["tensor"], t.shape[-1])
    check(built.numel() == t.numel() and torch.equal(built.reshape(t.shape), t == 0),
          f"{where} is not build_selection_mask of {name}")
    g = ordered_gaps(ids, cap)
    return {"derived_from": name, **{k: g[k] for k in ("source", "kind", "unit", "rows", "boundary")}}


def _measured(record, rows, exact_shas):
    """For integer parts and masks the capture side is the source-table lookup; `classes` then runs
    the measurement (`ordered_gaps`, `mask_gaps`)."""
    t = record["tensor"]
    if not t.is_floating_point():
        return ORDERED if (record["family"], record["part"]) in ORDERED_SOURCES else EXACT
    if (record["family"], record["part"]) in MASK_SOURCES:
        return MASK
    return EXACT if draws.tensor_sha(t) in exact_shas or _gathered(t, rows) else REPORT


EVIDENCE = {ORDERED: ordered_gaps, MASK: mask_gaps}


def classes(model, cap):
    """`({record name: class}, {ordered or mask record name: its gaps})` over the whole capture,
    refusing any record whose declared class is not what the capture shows."""
    rows, exact_shas, out, gaps = parameter_rows(model), set(), {}, {}
    for name, r in cap.records.items():
        decl = declared(r)
        got = _measured(r, rows, exact_shas)
        check(decl == got, f"{name}: CLASS_TABLE says {decl}, the capture shows {got}")
        if got in EVIDENCE:
            gaps[name] = EVIDENCE[got](r, cap)
        if got == EXACT and r["tensor"].is_floating_point():
            exact_shas.add(draws.tensor_sha(r["tensor"]))
        out[name] = got
    return out, gaps
