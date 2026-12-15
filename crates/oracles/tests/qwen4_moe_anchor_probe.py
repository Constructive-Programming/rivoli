#!/usr/bin/env python3
"""**Runtime probes of the built tiny Qwen4-MoE model, and their bars** (`qwen4_moe_anchor_tiny`
judges them): the groups the reference's own selection drops in one forward, the router's top-k
boundary gap on a fixed input, and the GDN heads' memory regimes. `MOD:n` as in the tiny module."""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from glimmer_anchor_lib import _gen  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402

# `memory`: both GDN regimes present in every draw. The real checkpoint has 88.7% of heads above
# 0.5 and 1.9% below 1e-3 (above); half the heads open is the bar, and at least one closed head.
MEMORY_OPEN = 0.5
MEMORY_OPEN_FRACTION = 0.5
MEMORY_CLOSED = 1e-3

# `router-gap`: the smallest k-th minus (k+1)-th router LOG-probability over the probe, which is
# the logit difference that decides the top-k boundary. Stated in log space, not as a probability
# difference: an absolute probability gap SHRINKS as the router sharpens (measured: +-1.5 gives
# 4e-8, +-3.0 gives 6e-14, while their logit gaps grow), so it would reward the near-uniform
# router this check exists to refuse. A 96-term fp32 dot product of O(1) logits rounds at
# ~1e-6; 1e-3 is three orders above it, so a routing decision here is made by the weights, not
# by the order of a sum.
ROUTER_GAP_MIN = 1e-3
# The fixed router probe: 16 rows (the probe's token count) of uniform(-1, 1), a pure function of
# a fixed name and salt, independent of the weight draw.
ROUTER_PROBE_ROWS = 16


def modules_of(model, cls):
    return [m for m in model.modules() if isinstance(m, cls)]


def _valid(indices, width):
    return int((indices[..., :width] >= 0).sum())


def counting_selection(real_select, sink):
    """`select_compression_indices` (MOD:1184-1247) wrapped: each call is repeated with a budget
    covering every candidate group, and the groups the real budget drops are counted. Both counts
    come from the reference's own mask; nothing here re-implements it."""

    def counting(scores, attention_mask, budget, group_size, **kwargs):
        out = real_select(scores, attention_mask, budget, group_size=group_size, **kwargs)
        every = group_size * scores.shape[-1]
        full = real_select(scores, attention_mask, every, group_size=group_size, **kwargs)
        sink.append((_valid(full, every) - _valid(out, budget)) // group_size)
        return out

    return counting


def runtime_probe(model, ids):
    """`{excluded, logits, cache}` of one no-grad forward over `ids`."""
    from transformers.cache_utils import DynamicCache

    _, mdl = env.reference()
    excluded = []
    real_select = mdl.select_compression_indices
    mdl.select_compression_indices = counting_selection(real_select, excluded)
    cache = DynamicCache(config=model.config)
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids]), cache=cache, use_cache=True).logits
    finally:
        mdl.select_compression_indices = real_select
    return {"excluded": excluded, "logits": logits, "cache": cache}


def router_probe_gap(model):
    """The smallest gap between the k-th and (k+1)-th router probability, over every router and
    every row of a FIXED probe input, in log space: log p_k - log p_(k+1), which is exactly the
    logit difference since the softmax (MOD:719) shares one normaliser per row. The probe is fed
    to each router module directly, so the gap is a property of the router weights alone and no
    upstream change moves it."""
    _, mdl = env.reference()
    rows, hidden = ROUTER_PROBE_ROWS, model.config.hidden_size
    gen = _gen("router-probe", "qwen4-moe-anchor-probe")
    probe = torch.empty(rows * hidden).uniform_(-1.0, 1.0, generator=gen).view(rows, hidden)
    with torch.no_grad():
        routers = modules_of(model, mdl.Qwen4MoeTextTopKRouter)
        logp = torch.cat([F.log_softmax(g(probe)[0].float(), dim=-1) for g in routers])
    top = logp.sort(dim=-1, descending=True).values
    k = model.config.num_experts_per_tok
    return float((top[:, k - 1] - top[:, k]).min())


def memory_regimes(model):
    """Per-step decay exp(-exp(A_log) * softplus(dt_bias)) of every GDN head at a = 0 (MOD:561):
    `(fraction above MEMORY_OPEN, count below MEMORY_CLOSED, heads)`."""
    _, mdl = env.reference()
    decay = torch.cat([
        torch.exp(-g.A_log.detach().exp() * F.softplus(g.dt_bias.detach()))
        for g in modules_of(model, mdl.Qwen4MoeTextGatedDeltaNet)
    ])
    return float((decay > MEMORY_OPEN).float().mean()), int((decay < MEMORY_CLOSED).sum()), decay.numel()
