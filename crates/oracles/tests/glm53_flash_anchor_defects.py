#!/usr/bin/env python3
"""**The GLM-5.3-Flash anchor's defect matrix.** Each row plants one plausible port mistake into the
first-party source and is held on both sides, on every weight draw:

* **reddens where it should** - the first tap that moves, in dataflow order, is the declared one;
* **holds where it should** - every tap before it is bit-identical, a row that declares `rows` moves
  exactly those tokens of its tap, and a row that declares `silent` leaves those taps inside ten
  floors."""

from typing import Callable, NamedTuple, Optional

import torch

from glm53_flash_anchor_taps import split_name
from redproof_lib import check


class Defect(NamedTuple):
    first: str  # the family that must move first
    edits: tuple  # (old, new, count) on the reference's source
    rows: Optional[Callable] = None  # token index -> must its row of `first` move, at its first layer
    silent: tuple = ()  # downstream families the defect cannot be seen in


COLUMNS = "comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)\n"
ROWS = "comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)\n"
SINKHORN = (f"        {COLUMNS}        for _ in range(self.hc_sinkhorn_iters - 1):\n            {ROWS}            {COLUMNS}")
SWAPPED = SINKHORN.replace("dim=-2", "dim=X").replace("dim=-1", "dim=-2").replace("dim=X", "dim=-1")
GATE_BIAS = "(forget_gate.float() + self.dt_bias.float().view(1, 1, -1))"
PER_HEAD = "self.dt_bias.float().view(-1, self.head_dim).mean(-1, keepdim=True).expand(-1, self.head_dim).reshape(1, 1, -1)"
NORMALISE = "topk_weights = scores.gather(1, topk_indices)"
# The vision MLP holds the same two lines; no text run reaches it.
CLAMPS = (
    ("gate = gate.clamp(min=None, max=self.swiglu_limit)", 4),
    ("up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)", 4),
)
KPOOL, BUDGET_GROUPS = 4, 4

DEFECTS = {
    "hc_sinkhorn_order": Defect("attn_hc.comb", ((SINKHORN, SWAPPED, 1),)),
    "hc_sinkhorn_one_short": Defect("attn_hc.comb", (("range(self.hc_sinkhorn_iters - 1)", "range(self.hc_sinkhorn_iters - 2)", 1),)),
    "hc_post_not_doubled": Defect("attn_hc.post", (("post = 2 * torch", "post = torch", 1),)),
    "hc_comb_not_transposed": Defect(
        "ffn_hc.hidden_streams", (("comb.to(dtype).transpose(-1, -2), residual", "comb.to(dtype), residual", 2),)),
    # The final RMSNorm divides the factor of four out again: only the collapse itself can show it.
    "hc_mean_as_sum": Defect("hc_head", (("hidden_streams.mean(dim=2)", "hidden_streams.sum(dim=2)", 1),), silent=("norm", "logits")),
    "rms_eps_1e6": Defect("attn.in", (("rsqrt(variance + self.variance_epsilon)\n        return self.weight * hidden",
                                       "rsqrt(variance + 1e-6)\n        return self.weight * hidden", 2),)),
    "kda_conv_taps_reversed": Defect("kda.q", (("weight = conv1d.weight.squeeze(1)", "weight = conv1d.weight.squeeze(1).flip(-1)", 1),)),
    "kda_dt_bias_missing": Defect("kda.decay", ((GATE_BIAS, "(forget_gate.float())", 1),)),
    "kda_dt_bias_per_head": Defect("kda.decay", ((GATE_BIAS, f"(forget_gate.float() + {PER_HEAD})", 1),)),
    "kda_decay_rate_dropped": Defect("kda.decay", (("decay_rate = torch.exp(A_log)", "decay_rate = torch.ones_like(A_log)", 1),)),
    "kda_lower_bound_sign": Defect("kda.decay", (("return self.safe_gate_lower_bound * ", "return -self.safe_gate_lower_bound * ", 1),)),
    "kda_beta_no_sigmoid": Defect("kda.beta", (("torch.sigmoid(self.b_proj(hidden_states))", "self.b_proj(hidden_states)", 1),)),
    "kda_no_l2norm": Defect("kda.core", (("use_qk_l2norm_in_kernel=True", "use_qk_l2norm_in_kernel=False", 3),)),
    "kda_query_unscaled": Defect("kda.core", (("pad_size)) * scale", "pad_size))", 1), ("query = query * scale", "query = query", 1))),
    "kda_gate_no_sigmoid": Defect("kda.gated_norm", (("ACT2FN[self.activation](gate.to(torch.float32))", "gate.to(torch.float32)", 1),)),
    "pool_ape_dropped": Defect("indexer.keys", ((" + self.index_kpool_compress_ape.float()", "", 1),)),
    "pool_gate_dropped": Defect("indexer.keys", (("(gates.float() + self", "(0 * gates.float() + self", 1),)),
    "score_relu_dropped": Defect("indexer.scores", (("F.relu(scores * self.softmax_scale)", "scores * self.softmax_scale", 1),)),
    "tail_dropped": Defect(
        "indexer.selected", (("include_tail=self.index_kpool_always_select_tail", "include_tail=False", 1),),
        rows=lambda t: (t + 1) % KPOOL != 0),
    "topk_one_group_more": Defect(
        "indexer.selected", (("group_budget = budget // group_size", "group_budget = budget // group_size + 1", 1),),
        rows=lambda t: (t + 1) // KPOOL > BUDGET_GROUPS),
    "topk_one_group_less": Defect(
        "indexer.selected", (("group_budget = budget // group_size", "group_budget = budget // group_size - 1", 1),),
        rows=lambda t: (t + 1) // KPOOL >= BUDGET_GROUPS),
    "dsa_unscaled": Defect("dsa.heads", (("self.scaling = self.qk_head_dim ** (-0.5)", "self.scaling = 1.0", 1),)),
    "dsa_kv_halves_swapped": Defect("dsa.heads", (("k_nope, value_states = torch.split(", "value_states, k_nope = torch.split(", 1),)),
    "router_bias_ignored": Defect("router.choice", (("scores_for_choice = scores + self.e_score_correction_bias", "scores_for_choice = scores + 0.0", 1),)),
    "router_bias_in_weights": Defect("router.weights", ((NORMALISE, "topk_weights = scores_for_choice.gather(1, topk_indices)", 1),)),
    "router_scale_before_normalise": Defect("router.weights", (
        (NORMALISE, f"{NORMALISE} * self.routed_scaling_factor", 1), ("topk_weights = topk_weights * self.routed_scaling_factor", "", 1))),
    "swiglu_clamp_removed": Defect("dense.gate", tuple((old, "pass", n) for old, n in CLAMPS)),
    "swiglu_gate_clamped_below": Defect("dense.gate", ((CLAMPS[0][0], CLAMPS[0][0].replace("None", "-self.swiglu_limit"), 4),)),
    "swiglu_up_unclamped": Defect("dense.up", ((CLAMPS[1][0], "pass", 4),)),
    "expert_gate_up_swapped": Defect("moe.expert_act", (("gate, up = gate_up.chunk(2, dim=-1)", "up, gate = gate_up.chunk(2, dim=-1)", 1),)),
    "shared_expert_dropped": Defect("mlp.out", (("hidden_states + self.shared_experts(residuals)", "hidden_states + 0 * self.shared_experts(residuals)", 1),)),
}


def distance(got, want):
    """`max|got - want| / max|want|`; a differing shape or non-finite pattern is infinite."""
    if got.shape != want.shape:
        return float("inf")
    got, want = got.double(), want.double()
    finite = torch.isfinite(want)
    if not torch.equal(finite, torch.isfinite(got)) or not finite.any():
        return 0.0 if torch.equal(got, want) else float("inf")
    return float((got[finite] - want[finite]).abs().max() / want[finite].abs().max().clamp_min(1e-30))


def identical(a, b):
    return a.shape == b.shape and torch.equal(a.nan_to_num(7.0), b.nan_to_num(7.0))


def moved_rows(got, want):
    width = max(got.shape[-1], want.shape[-1])
    pad = [torch.nn.functional.pad(x, (0, width - x.shape[-1]), value=-1) for x in (got, want)]
    return (pad[0] != pad[1]).any(dim=-1).tolist()


def judge(name, clean, broken, floors):
    """Scores one defect's prefill taps against the clean ones; returns family -> signal."""
    row, pairs = DEFECTS[name], list(zip(clean.ordered(), broken.ordered(), strict=True))
    check(all(a[0] == b[0] for a, b in pairs), f"{name}: the two runs hold different taps")
    moved = [(tap, got, want) for (tap, want), (_, got) in pairs if not identical(got, want)]
    check(moved, f"{name}: moved nothing")
    tap, got, want = moved[0]
    check(split_name(tap)[1] == row.first, f"{name}: first moved {tap}, declared {row.first}")
    if row.rows:
        declared = [row.rows(t) for t in range(len(want))]
        check(moved_rows(got, want) == declared, f"{name}: rows of {tap} moved {moved_rows(got, want)}, declared {declared}")
    signals = {}
    for (tap, want), (_, got) in pairs:
        family = split_name(tap)[1]
        signals[family] = max(signals.get(family, 0.0), distance(got, want))
    loud = {f: signals[f] for f in row.silent if signals[f] > 10 * floors[f]}
    check(not loud, f"{name}: declared silent, but {loud}")
    check(row.silent or signals["logits"] > 0, f"{name}: never reached the logits")
    return signals
