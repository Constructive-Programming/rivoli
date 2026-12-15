#!/usr/bin/env python3
"""**Pure tensor judges of the Qwen4-MoE taps capture**: axis orders of square records, the decode
against prefill alignment, and raw-bit equality. Functions of tensors and shapes only -- no model, no
capture -- so the golden writer can call them on vendored bytes."""

import dataclasses
import math

import torch


def is_selection(t):
    """Integer or boolean, or a float holding only 0 and its dtype's minimum (the eager mask)."""
    return not t.is_floating_point() or bool(((t == 0) | (t == torch.finfo(t.dtype).min)).all())


def causal_order(t, judge):
    """`query,key` when every entry above the diagonal of the last two axes is blocked and the
    transposed reading is not (blocked: weight exactly 0, or the eager mask's dtype minimum)."""
    blocked = t == (0 if judge == "causal_weights" else torch.finfo(t.dtype).min)
    upper = torch.ones(t.shape[-1], t.shape[-1], dtype=torch.bool).triu(1)
    above, below = bool(blocked[..., upper].all()), bool(blocked[..., upper.T].all())
    return "query,key" if above and not below else f"undetermined(above {above}, below {below})"


def state_axis_order(dim, bodies):
    """The recurrent state's axis order read off each delta-rule body in `bodies` (`{name: fn}`) by a
    constructed asymmetric case: `S0 = E[0,1] + 2 E[2,0]`, query `e_0`, no decay, no update.
    Contracting the query on axis -2 returns `S0[0, :]`, peaked at 1; on axis -1, `S0[:, 0]`, at 2."""
    s0, q = torch.zeros(1, 1, dim, dim), torch.zeros(1, 1, 1, dim)
    zero, flat = torch.zeros(1, 1, 1, dim), torch.zeros(1, 1, 1)
    s0[0, 0, 0, 1], s0[0, 0, 2, 0], q[..., 0] = 1.0, 2.0, 1.0
    orders = {}
    for name, fn in bodies.items():
        o, _ = fn(q, zero, zero, g=flat, beta=flat, initial_state=s0, output_final_state=True,
                  use_qk_l2norm_in_kernel=True)
        peak = int(o.abs().reshape(-1).argmax())
        orders[name] = {1: "key,value", 2: "value,key"}.get(peak, f"undetermined(peak {peak})")
    return orders


def state_order_errors(triples, l2norm):
    """Both readings of each single-position call's state `s` scored against its captured output `o`:
    `o = S^T q` with q l2-normed by the reference's `l2norm`, scaled by 1/sqrt(d_k) and repeated onto
    the value heads (MOD:405-443). `triples` holds `(q, o, s)`; returns the max abs error per order."""
    errors = {"key,value": 0.0, "value,key": 0.0}
    for q, o, s in triples:
        qn = l2norm(q.float()) / math.sqrt(s.shape[-1])
        qn = qn.repeat_interleave(s.shape[1] // qn.shape[2], dim=2)[:, 0]
        target = o[:, 0].double()
        readings = {"key,value": (s * qn[..., :, None]).sum(-2), "value,key": (s * qn[..., None, :]).sum(-1)}
        for order, pred in readings.items():
            errors[order] = max(errors[order], float((pred.double() - target).abs().max()))
    return errors


@dataclasses.dataclass(frozen=True)
class Step:
    """Decode step `t` of a sequence of `n` positions, read against prefill position `t + shift`."""

    t: int
    n: int
    ratio: int
    shift: int = 0


def _axis(p, d, step):
    """Prefill and decode index of one axis: equal lengths keep the axis; a key axis (n + e against
    t + 1 + e, e in {0, 1}: keys, or cumulative counts with a leading zero) keeps its first t + 1 + e;
    a flattened `[positions x heads]` axis keeps position t's block; otherwise a position axis of n
    current positions after p - n prefix slots, against the last of d. `shift` moves the position
    reading only."""
    t = step.t + step.shift
    if p == d:
        return slice(None), slice(None)
    for extra in (0, 1):
        if p == step.n + extra and d == step.t + 1 + extra:
            return slice(0, step.t + 1 + extra), slice(None)
    if p == step.n * d:
        return slice(t * d, (t + 1) * d), slice(None)
    if p >= step.n:
        return slice(p - step.n + t, p - step.n + t + 1), slice(d - 1, d)
    return None


def aligned(prefill_t, decode_t, step):
    """`(prefill slice, decode slice)`; `()` for a non-positional record before the last step; None
    when no alignment exists."""
    if prefill_t.dim() != decode_t.dim():
        return None
    pairs = [_axis(p, d, step) for p, d in zip(prefill_t.shape, decode_t.shape)]
    if None in pairs:
        return None
    if prefill_t.shape == decode_t.shape and step.t != step.n - 1:
        return ()
    a, b = prefill_t[tuple(p for p, _ in pairs)], decode_t[tuple(d for _, d in pairs)]
    return (a, b) if a.shape == b.shape else None


def group_aligned(prefill_t, decode_t, step, axis):
    """A record over compression groups on `axis`: decode holds the one group in flight, prefill
    group `t // ratio`; compared only once that group is complete, else `()`."""
    if (step.t + 1) % step.ratio:
        return ()
    g = (step.t + step.shift) // step.ratio
    a = prefill_t.narrow(axis, g, 1) if g < prefill_t.shape[axis] else None
    return (a, decode_t) if a is not None and a.shape == decode_t.shape else None


def score_aligned(prefill_t, decode_t, step):
    """Indexer scores `[.., positions, groups]`: decode row against prefill row t, over the groups
    complete at t (a partial group's key differs by construction); `()` when none is complete."""
    complete = (step.t + 1) // step.ratio
    if not complete:
        return ()
    a, b = prefill_t[..., step.t + step.shift, :complete], decode_t[..., -1, :complete]
    return (a, b) if a.shape == b.shape else None


# The integer dtype of each float width, for reading a float's raw bits.
_BITS_OF_WIDTH = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def bits(t):
    """The raw bits of `t`: a float viewed as the integer of its width, so -0.0 and +0.0 differ and a
    NaN equals only the same NaN pattern; any other dtype is its own bits."""
    t = t.contiguous()
    return t.view(_BITS_OF_WIDTH[t.element_size()]) if t.is_floating_point() else t


def unequal_bits(a, b):
    """Elements of two tensors of one shape and dtype whose raw bits differ."""
    return int((bits(a) != bits(b)).sum())


def same(a, b):
    """Raw-bit equality of two tensors, shape and dtype included."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))
