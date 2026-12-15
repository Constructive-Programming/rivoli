#!/usr/bin/env python3
"""**The Qwen4-MoE anchor's weight draws**: the family of every parameter, the bounds of each
family, the named draws that fill the tiny model, and the per-tensor sha256 rows and digest a
draw is pinned by.

**Weights.** Every parameter is drawn from `torch.Generator().manual_seed(seed)` with the seed
keyed by its NAME, through `glimmer_anchor_lib._gen` -- the function `crates/oracles/src/
torchdraw.rs` names as its Python twin (torchdraw.rs:3-5). Every family is one fused
`uniform_(lo, hi)` and nothing else, so the Rust twin needs only a bounds row per family; there
is deliberately no `log_` (torch's CPU log is not correctly rounded, so a drawn-then-logged
tensor cannot be re-derived bit-exactly). Family is chosen by the TYPE of the owning module.
Buffers are NOT drawn: the five this model has are first-party derivations (the rotary
`inv_freq` pair, MOD:1053-1056, and the three I64 n-gram hash buffers, MOD:821-825, which ARE the
hash facts section 3 pins); the census holds each equal to the reference's derivation, and the
test holds the hash buffers to an independent one.
"""

import collections
import hashlib
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_env as env  # noqa: E402
from glimmer_anchor_lib import _gen  # noqa: E402
from redproof_lib import check  # noqa: E402

DRAWS = (1, 2)

# Draw ranges: one fused uniform per family, chosen by how the owning module applies the weight.
FAMILY_BOUNDS = {
    "projection": (-0.08, 0.08),
    "norm": (0.8, 1.2),  # Qwen4MoeTextRMSNormGated applies a bare w (MOD:107, :117)
    "centered_norm": (-0.2, 0.2),  # Qwen4MoeTextRMSNorm applies (1 + w) (MOD:80, :95)
    # The 1%..99% span of THIS checkpoint, measured 2026-12-15 by the coordinator over all 30
    # gated-delta layers x 32 heads (960 bf16 values each, hot source;
    # /var/cache/rivoli/scratch/qwen4-35b-work/measure/gdn_ranges.py): dt_bias min -10.50, max
    # 5.78, mean -4.22, 1/50/99% = -8.40/-4.41/2.13; A_log min -5.34, max 5.47, mean 0.51,
    # 1/50/99% = -3.08/0.67/4.40. Real per-step decay exp(-exp(A_log) * softplus(dt_bias)) at
    # a = 0: 1.9% of heads below 1e-3, 88.7% above 0.5, median 0.970. A_log is drawn as itself,
    # never as log(uniform): see the module header.
    "dt_bias": (-8.4, 2.1),
    "a_log": (-3.1, 4.4),
    # The router is drawn ten times wider than the projections. Measured 2026-12-15 on the fixed
    # router probe (min over 16 rows x 8 routers of the k-th/(k+1)-th log-probability gap, draws
    # 1/2): +-0.08 gives 1.9e-4 / 1.3e-4, under the tiny module's ROUTER_GAP_MIN; +-0.8 gives 1.85e-3 / 1.30e-3;
    # +-2.0 gives 4.6e-3 / 3.3e-3. Not wider: a router that sharp puts almost all top-k mass on
    # one expert, and the renormalisation row of the later defect matrix (norm_topk_prob off)
    # would then move the weights by almost nothing.
    "router": (-0.8, 0.8),
}


def salt_of(draw):
    check(draw in DRAWS, f"draw {draw} not in {DRAWS}")
    return f"qwen4-moe-anchor-{draw}"


def _family(param_name, owner_type, mdl):
    by_name = {"A_log": "a_log", "dt_bias": "dt_bias"}
    by_owner = {
        mdl.Qwen4MoeTextRMSNormGated: "norm",
        mdl.Qwen4MoeTextRMSNorm: "centered_norm",
        mdl.Qwen4MoeTextTopKRouter: "router",
    }
    return by_name.get(param_name) or by_owner.get(owner_type, "projection")


def parameter_families(model):
    """Every parameter's draw family, by the TYPE of the module that owns it."""
    _, mdl = env.reference()
    families = {}
    for mod_name, mod in model.named_modules(remove_duplicate=False):
        for p_name, _ in mod.named_parameters(recurse=False):
            families[f"{mod_name}.{p_name}" if mod_name else p_name] = _family(p_name, type(mod), mdl)
    return families


def draw_values(name, family, salt, shape):
    """One named draw: torchdraw.rs's `draw` with this family's bounds."""
    lo, hi = FAMILY_BOUNDS[family]
    flat = torch.empty(math.prod(shape), dtype=torch.float32).uniform_(lo, hi, generator=_gen(name, salt))
    return flat.view(shape)


def draw_weights(model, draw, skip=frozenset()):
    """Fill every parameter (minus `skip`, which only a planted violation passes) and record
    what was drawn, so the census can re-derive it."""
    salt = salt_of(draw)
    families = parameter_families(model)
    order = []
    with torch.no_grad():
        for name, p in model.named_parameters(remove_duplicate=False):
            if name in skip:
                continue
            p.copy_(draw_values(name, families[name], salt, p.shape))
            order.append(name)
    model._anchor_draw = {"salt": salt, "order": order, "families": families}


def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def tensor_meta(model):
    """Name, shape, dtype, sha256, kind and family of every parameter and buffer."""
    families = model._anchor_draw["families"]
    rows = []
    for kind, items in (("drawn", model.named_parameters()), ("derived", model.named_buffers())):
        for name, t in items:
            rows.append({
                "name": name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "sha256": tensor_sha(t),
                "kind": kind,
                "family": families.get(name) if kind == "drawn" else None,
            })
    return rows


def digest(rows):
    return hashlib.sha256("\n".join(f"{r['name']}:{r['sha256']}" for r in rows).encode()).hexdigest()


def _rows_where(a, b, kind, same):
    """Names of `kind` rows whose sha256 equality across the two metas is `same`."""
    return sorted(n for n, r in a.items() if r["kind"] == kind and (r["sha256"] == b[n]["sha256"]) == same)


def draw_separation(meta_a, meta_b):
    """Two draws differ in EVERY drawn tensor, and agree on every derived buffer."""
    a = {r["name"]: r for r in meta_a["tensors"]}
    b = {r["name"]: r for r in meta_b["tensors"]}
    check(a.keys() == b.keys(), sorted(a.keys() ^ b.keys()))
    same = _rows_where(a, b, "drawn", True)
    moved = _rows_where(a, b, "derived", False)
    check(not same, f"drawn tensors identical across draws: {same}")
    check(not moved, f"derived buffers differ across draws: {moved}")
    kinds = collections.Counter(r["kind"] for r in a.values())
    return {"drawn_differ": kinds["drawn"], "derived_equal": kinds["derived"]}
