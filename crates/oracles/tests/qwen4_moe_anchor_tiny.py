#!/usr/bin/env python3
"""**Q2's CPU half, first slice: the tiny config, the model build, the weight draws and the
pre-golden assertions for Qwen4-35B-A3B (`qwen4_moe`).** No capture, no golden, no tolerance:
those are later slices, and each of them scores THIS model, so its structure is asserted here
against the BUILT modules rather than trusted from the config.

Plan: `docs/investigations/qwen4-35b-a3b-port.md` Q2 "The CPU half", section 1 (what is new
for this member), section 3 (the class defaults) and section 14 O4(b) (the seam).

Citations: `CFG:n` is `transformers/models/qwen4_moe/configuration_qwen4_moe.py` line n and
`MOD:n` is `modeling_qwen4_moe.py` line n, both as installed in the anchor venv (transformers
5.27.0, the pinned tag of section 2). Every config field this file sets carries its CFG line,
and `tiny_config` re-reads the installed file and refuses a citation that has drifted.

**The seam (section 14 O4(b)).** The tiny model is plain fp32: the real `quantization_config`
(FP8 W8A8, root of `config.json`) is not carried, so the routed experts are fp32
`Qwen4MoeTextExperts` parameters run by the class's own eager body, which is NOT this member's
W8A8 arithmetic. This half claims every operator outside the routed-expert arithmetic, through
the router's outputs (`top_k_index`, fp32 renormalised `top_k_weights`, MOD:716-725). The
marking a later slice applies must therefore cover EVERY hidden state and logit downstream of
layer 0's MoE -- each of them has passed through eager fp32 experts -- not only the
expert-value rows: such a value is scored here as the reference's composition at fp32 experts,
never as a claim about the member's expert arithmetic, which is the device W8A8 anchor's.

**RoPE.** `rope_theta` is 10 here (TINY_ROPE), so this tiny config cannot serve Q2's
near-ceiling `inv_freq` row: that row needs the real theta and the real rotary width, and is a
separate run.

**Option B (section Q2, environment).** `kernels` is a hard requirement of transformers 5.27.0
(`Requires-Dist: kernels<0.20,>=0.19.1`) and is installed. Read, not run: its import sites are
guarded (`integrations/hub_kernels.py:110`, `modeling_utils.py:144` is TYPE_CHECKING-only, the
rest are function-local), so option A may well build; it is not proven here. The environment
assertions are `qwen4_moe_anchor_provenance.preflight` (`HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=NO`,
`fla` and `causal_conv1d` absent so the `use_kernel_func_from_hub_with_fallback` sites, MOD:135,
:155, :242, :384, take the pure-torch bodies); this file adds only the version pins it lacks.
`model.use_kernels is False` is asserted too, but it is near-vacuous on a model built directly
from its class: only `from_pretrained` (`modeling_utils.py:4417-4496`) or an explicit
`set_use_kernels` turns it on, and neither runs here.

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

**Invocation.** `-I` drops the script's directory from `sys.path`, so this file inserts its own
directory (`crates/oracles/tests`, a repository directory) and nothing else.

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I \\
        crates/oracles/tests/qwen4_moe_anchor_tiny.py
"""

import collections
import functools
import hashlib
import itertools
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from glimmer_anchor_lib import _gen  # noqa: E402
from qwen4_moe_anchor_provenance import preflight as environment_preflight  # noqa: E402

REAL_CONFIG = HERE.parents[2] / "docs/measurement/qwen4-35b-a3b-reference/config.json"

PINNED_TRANSFORMERS = "5.27.0"
PINNED_TORCH = "2.13.0+cpu"

DRAWS = (1, 2)

# Section 1's member facts, each held equal to the vendored real config in `tiny_config` so a
# constant here cannot drift from the checkpoint (the sibling's ratios are 3 and 12).
GDN_VALUE_PER_KEY = 2
GQA_GROUP = 8
STREAMS = 4
GDN_GATE = "sigmoid"
PERIOD = ["linear_attention"] * 3 + ["indexed_attention"]
INTENDED_LAYER_TYPES = PERIOD * 2

# Real `text_config` keys carried with their checkpoint value: key -> CFG line of the field.
CARRIED = {
    "hidden_act": 114,
    "num_attention_heads": 112,
    "num_key_value_heads": 113,
    "max_position_embeddings": 115,  # read only as the rotary cache length, MOD:1044-1045
    "initializer_range": 116,  # inert: every parameter is overwritten by the draw
    "rms_norm_eps": 117,
    "use_cache": 118,
    "tie_word_embeddings": 119,
    "attention_bias": 121,
    "attention_dropout": 122,
    "linear_conv_kernel_dim": 124,
    "output_router_logits": 133,
    "router_aux_loss_coef": 134,
    "pad_token_id": 136,  # null: no padding row is zeroed by nn.Embedding
    "hc_count": 147,
    "ple_layer_ids": 149,  # [2], ONE-indexed: the host is layer index 1 (MOD:1534)
    "ple_conv_kernel_size": 151,
    "ngram_size": 152,
    "heads_per_ngram": 153,
    "make_ngram_vocab_size_divisible_by": 155,
    "split_ngram_parts": 157,  # load-time sharding only; modeling_qwen4_moe.py never reads it
    "indexer_n_heads": 159,
    "indexer_kv_heads": 160,
    "indexer_compress_ratio": 163,
    "output_gate_type": 165,
}

# Tiny overrides: key -> (value, CFG line of the field).
TINY = {
    # Holds the eos id and the probe ids; n-gram rows are hashed, not vocabulary-sized.
    "vocab_size": (512, 109),
    # 96 / 16 heads = 6: an integer that is NOT head_dim (Q2 anti-vacuity), and 96 is divisible
    # by the 16 n-gram heads as CFG:250-256 demands.
    "hidden_size": (96, 110),
    # Two periods of 3 gated-delta + 1 QSA, so both kinds repeat.
    "num_hidden_layers": (8, 111),
    # rotary_dim = int(32 * 0.25) = 8, the width TINY_ROPE is argued at.
    "head_dim": (32, 123),
    "linear_key_head_dim": (20, 125),
    # Equal to the key head dim: the real [128][128] square state is carried, not hidden.
    "linear_value_head_dim": (20, 126),
    "linear_num_key_heads": (3, 127),
    # 6 / 3 = GDN_VALUE_PER_KEY.
    "linear_num_value_heads": (6, 128),
    "moe_intermediate_size": (28, 129),
    # Equal to the routed width, as in the real config (512 == 512).
    "shared_expert_intermediate_size": (28, 130),
    # Below E, and distinct from the counts 4 (hc_count, indexer heads) and 3 (ngram_size, GDN
    # key heads), so a top-k tensor shares no shape with those.
    "num_experts_per_tok": (5, 131),
    # Not a power of two, so an expert index computed by masking shows.
    "num_experts": (10, 132),
    # Real bos == eos (248044), kept equal. eos is load-bearing: it pads and resets the n-gram
    # history (MOD:837-852, :866), and CFG:273-274 refuses PLE without it.
    "bos_token_id": (500, 137),
    "eos_token_id": (500, 138),
    # hidden / 8, the real ratio (2048 / 8 = 256).
    "hc_lowrank": (12, 148),
    # == hidden_size, kept and said: the engine's dimension-generic claim rests on this one
    # equality (section 1) and the PLE check asserts it on the built module.
    "ple_embed_dim": (96, 150),
    # Keeps the rule (16 primes strictly after base - 1, exclusive-prefix offsets, MOD:814-819)
    # at a table that fits; the real 10,000,000 space is the n-gram real-parameter slice's.
    "ngram_vocab_size_base": (1024, 154),
    # >= rotary 8 (CFG:242-248); != head_dim / 2 and != 2 * rotary (both 16), and the fused
    # indexer width (4 + 1) * 26 = 130 differs from the GDN value width 120.
    "indexer_head_dim": (26, 161),
    # budget // ratio = 2 selected groups (MOD:1227); divisible by the ratio as CFG:240 demands.
    "indexer_budget": (8, 162),
}

# Derived from the real config rather than typed: key -> CFG line.
DERIVED_FIELDS = {"layer_types": 135, "rope_parameters": 120}

# `rope_theta` 1e7 is inert at 8 rotary dims (three of four frequency pairs do not turn over 16
# positions) and `mrope_section` must sum to rotary_dim // 2; the sibling measured both at this
# rotary width (qwen_anchor_lib.py:111-123). mRoPE is inert for text either way.
TINY_ROPE = {"rope_theta": 10.0, "mrope_section": [2, 1, 1]}

# The two class defaults section 3 names that `config.json` does not state.
DEFAULTED = {"seed": (1234, 156), "norm_topk_prob": (True, 164)}

# The implementation selectors, pinned to the model file's own bodies (defaults sdpa / auto):
# configuration_utils.py line that pops each kwarg.
SELECTORS = {"attn_implementation": 493, "experts_implementation": 494}

NOT_CARRIED = {
    "dtype": "checkpoint storage dtype (bf16); the tiny reference runs fp32 so its tolerance "
    "floors are fp32 against fp64 (Q2 Tolerances)",
    "full_attention_interval": "not a field of Qwen4MoeTextConfig; read only when layer_types is "
    "None (CFG:191-192). layer_types is passed, and tiny_config asserts this interval's rule "
    "reproduces it",
    "mamba_ssm_dtype": "not a field of the class and not read by modeling_qwen4_moe.py",
    "model_type": "a class attribute (CFG:84), not an init field",
    "mtp": "v1 excludes MTP by name; Qwen4MoeForCausalLM builds no MTP module (MOD:2491)",
    "mtp_num_hidden_layers": "would set num_mtp_layers (CFG:172-178); MTP excluded as above",
    "mtp_use_dedicated_embeddings": "MTP excluded as above",
    "partial_rotary_factor": "a top-level duplicate; the code reads "
    "rope_parameters['partial_rotary_factor'] (MOD:1071, CFG:242), carried inside rope_parameters",
}

_WRAPPER = (
    "multimodal wrapper or metadata: the entry point is Qwen4MoeForCausalLM on the text config "
    "(MOD:2485-2495), and v1 is text-only"
)
ROOT_NOT_CARRIED = {
    "architectures": _WRAPPER,
    "image_token_id": _WRAPPER,
    "language_model_only": _WRAPPER,
    "model_type": _WRAPPER,
    "tie_word_embeddings": _WRAPPER + "; the text config's own key is carried",
    "transformers_version": _WRAPPER,
    "video_token_id": _WRAPPER,
    "vision_config": _WRAPPER,
    "vision_end_token_id": _WRAPPER,
    "vision_start_token_id": _WRAPPER,
    "quantization_config": "FP8 W8A8 load path; the tiny model is plain fp32 and the routed "
    "experts' W8A8 arithmetic is the device anchor's (section 14 O4(b))",
}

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
    # 1/2): +-0.08 gives 1.9e-4 / 1.3e-4, under ROUTER_GAP_MIN; +-0.8 gives 1.85e-3 / 1.30e-3;
    # +-2.0 gives 4.6e-3 / 3.3e-3. Not wider: a router that sharp puts almost all top-k mass on
    # one expert, and the renormalisation row of the later defect matrix (norm_topk_prob off)
    # would then move the weights by almost nothing.
    "router": (-0.8, 0.8),
}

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

# The probe: 16 positions with one eos (so the n-gram reset branch runs). MIN_SELECTIVE_LEN is
# the shortest sequence in which a QSA query excludes a complete group: (budget // ratio + 1)
# complete groups of `ratio` tokens. Measured by the reviewer at the reference's own mask:
# 0 excluded at 8 and 11 positions, 1 at 12, 6 at 16. Capture code must use at least this.
MIN_SELECTIVE_LEN = 12
PROBE_IDS = [1, 2, 3, TINY["eos_token_id"][0], 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
assert MIN_SELECTIVE_LEN == (TINY["indexer_budget"][0] // 4 + 1) * 4 <= len(PROBE_IDS)


# ---------------------------------------------------------------------------------------------
# Environment and reference.


def preflight():
    """The shared environment assertions, plus the version pins they do not make."""
    report = environment_preflight()
    assert report["ok"], report["problems"]
    import transformers

    assert transformers.__version__ == PINNED_TRANSFORMERS, transformers.__version__
    assert torch.__version__ == PINNED_TORCH, torch.__version__


def _reference():
    """The first-party configuration and modeling modules, after the preflight."""
    preflight()
    from transformers.models.qwen4_moe import configuration_qwen4_moe as cfg_mod
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mdl

    return cfg_mod, mdl


def salt_of(draw):
    assert draw in DRAWS, f"draw {draw} not in {DRAWS}"
    return f"qwen4-moe-anchor-{draw}"


# ---------------------------------------------------------------------------------------------
# The tiny config.


@functools.lru_cache(maxsize=1)
def _vendored():
    return REAL_CONFIG.read_text()


def real_config():
    """A fresh parse of the vendored real config, so a caller may edit its copy."""
    return json.loads(_vendored())


def _guard(tag, fn, *args):
    """Run one config guard; its refusal names the guard."""
    try:
        fn(*args)
    except AssertionError as e:
        raise AssertionError(f"[{tag}] {e}") from e


def _assert_accounting(real):
    """Every real key is carried, overridden, derived or argued out: both ends, so a key the
    vendored config gains or loses stops the build."""
    text = set(real["text_config"])
    groups = [set(CARRIED), set(TINY), set(DERIVED_FIELDS), set(NOT_CARRIED)]
    union = set().union(*groups)
    assert sum(map(len, groups)) == len(union), "a key is in two groups"
    assert text == union, f"unaccounted real keys {sorted(text - union)}, stale entries {sorted(union - text)}"
    assert set(real) == set(ROOT_NOT_CARRIED) | {"text_config"}, sorted(set(real) ^ set(ROOT_NOT_CARRIED))


def _assert_citations(cfg_mod):
    """Each cited line of the installed source still defines what it is cited for."""
    import transformers.configuration_utils as cu

    lines = pathlib.Path(cfg_mod.__file__).read_text().splitlines()
    cited = {**CARRIED, **{k: v[1] for k, v in TINY.items()}, **DERIVED_FIELDS}
    cited.update({k: v[1] for k, v in DEFAULTED.items()})
    for key, line in cited.items():
        assert lines[line - 1].lstrip().startswith(f"{key}:"), f"CFG:{line} no longer defines {key}"
    cu_lines = pathlib.Path(cu.__file__).read_text().splitlines()
    for key, line in SELECTORS.items():
        assert f'kwargs.pop("{key}"' in cu_lines[line - 1], f"configuration_utils.py:{line} moved ({key})"


def _assert_member_ratios(text):
    """The member constants above, against the checkpoint's own numbers."""
    assert text["linear_num_value_heads"] // text["linear_num_key_heads"] == GDN_VALUE_PER_KEY, "GDN value:key"
    assert text["num_attention_heads"] // text["num_key_value_heads"] == GQA_GROUP, "GQA group"
    assert text["hc_count"] == STREAMS, "streams"
    assert text["output_gate_type"] == GDN_GATE, "GDN output gate"
    assert text["ple_embed_dim"] == text["hidden_size"], "the real config keeps ple_embed_dim == hidden"
    assert text["hidden_size"] // text["num_attention_heads"] != text["head_dim"], "hidden / heads"


def _tiny_layer_types(text):
    """The first two periods of the real `layer_types`, in the checkpoint's own `full_attention`
    spelling so the alias rewrite (CFG:197-201) runs, checked against the interval rule
    (CFG:193-196) at the real interval."""
    n = TINY["num_hidden_layers"][0]
    types = text["layer_types"][:n]
    aliased = ["indexed_attention" if t == "full_attention" else t for t in types]
    interval = text["full_attention_interval"]
    by_rule = ["linear_attention" if (i + 1) % interval else "indexed_attention" for i in range(n)]
    assert aliased == by_rule == INTENDED_LAYER_TYPES, (aliased, by_rule)
    return types


def _assert_class_defaults(cfg_cls, text, kwargs, cfg):
    """Section 3: the hash seed and `norm_topk_prob` are absent from config.json and come from
    the class. A port reading only the file finds nothing to honour; the default is on."""
    for key, (want, _line) in DEFAULTED.items():
        assert key not in text, f"{key} is now in config.json; it is no longer a class default"
        assert key not in kwargs, f"{key} must come from the class default, not from this file"
        assert getattr(cfg_cls, key) == want, f"class default {key} is {getattr(cfg_cls, key)!r}"
        assert getattr(cfg, key) == want, f"effective {key} is {getattr(cfg, key)!r}"


def _tiny_kwargs(text):
    kwargs = {k: text[k] for k in CARRIED}
    kwargs.update({k: v for k, (v, _line) in TINY.items()})
    kwargs["rope_parameters"] = dict(text["rope_parameters"], **TINY_ROPE)
    return kwargs


def tiny_config(draw, overrides=None, real=None):
    """The first-party `Qwen4MoeTextConfig` with this member's structure at tiny widths.

    `draw` names the weight draw the config is for; the config does not depend on it (`main`
    asserts the two draws' configs are equal). `overrides` and `real` exist for the planted
    violations in the test; a guard's refusal is prefixed with its tag.
    """
    salt_of(draw)
    cfg_mod, _ = _reference()
    real = real_config() if real is None else real
    text = real["text_config"]
    _guard("accounting", _assert_accounting, real)
    _guard("citations", _assert_citations, cfg_mod)
    _guard("member-ratios", _assert_member_ratios, text)
    kwargs = _tiny_kwargs(text)
    try:
        kwargs["layer_types"] = _tiny_layer_types(text)
    except AssertionError as e:
        raise AssertionError(f"[layer-types] {e}") from e
    kwargs.update(overrides or {})
    cfg_cls = cfg_mod.Qwen4MoeTextConfig
    cfg = cfg_cls(**kwargs, attn_implementation="eager", experts_implementation="eager")
    # The reference's own validation, explicit: QSA group, budget % ratio, rotary fits the
    # index head, PLE heads divide ple_embed_dim, one-indexed linear host, eos set (CFG:205-274).
    cfg.validate_architecture()
    _guard("class-defaults", _assert_class_defaults, cfg_cls, text, kwargs, cfg)
    return cfg


# ---------------------------------------------------------------------------------------------
# Build and draws.


def construct(cfg):
    """The first-party causal-LM class on the text config, no Auto class, no Hub."""
    _, mdl = _reference()
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = mdl.Qwen4MoeForCausalLM(cfg)
    assert model.use_kernels is False, "hub kernels are active"
    return model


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
    _, mdl = _reference()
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


def _sha(t):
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
                "sha256": _sha(t),
                "kind": kind,
                "family": families.get(name) if kind == "drawn" else None,
            })
    return rows


def digest(rows):
    return hashlib.sha256("\n".join(f"{r['name']}:{r['sha256']}" for r in rows).encode()).hexdigest()


def build(draw, overrides=None):
    """`(model, meta)`: the tiny model, every parameter drawn under `draw`'s salt, in eval."""
    cfg = tiny_config(draw, overrides)
    model = construct(cfg)
    draw_weights(model, draw)
    model.eval()
    rows = tensor_meta(model)
    meta = {
        "draw": draw,
        "salt": salt_of(draw),
        "entry_point": "Qwen4MoeForCausalLM",
        "tensors": rows,
        "digest": digest(rows),
    }
    return model, meta


def _rows_where(a, b, kind, same):
    """Names of `kind` rows whose sha256 equality across the two metas is `same`."""
    return sorted(n for n, r in a.items() if r["kind"] == kind and (r["sha256"] == b[n]["sha256"]) == same)


def draw_separation(meta_a, meta_b):
    """Two draws differ in EVERY drawn tensor, and agree on every derived buffer."""
    a = {r["name"]: r for r in meta_a["tensors"]}
    b = {r["name"]: r for r in meta_b["tensors"]}
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    same = _rows_where(a, b, "drawn", True)
    moved = _rows_where(a, b, "derived", False)
    assert not same, f"drawn tensors identical across draws: {same}"
    assert not moved, f"derived buffers differ across draws: {moved}"
    kinds = collections.Counter(r["kind"] for r in a.values())
    return {"drawn_differ": kinds["drawn"], "derived_equal": kinds["derived"]}


# ---------------------------------------------------------------------------------------------
# The runtime probe: one forward over PROBE_IDS, watching the reference's own selection and router.


def _valid(indices, width):
    return int((indices[..., :width] >= 0).sum())


def _counting_selection(real_select, sink):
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


def runtime_probe(model, ids=PROBE_IDS):
    """`{excluded, logits, cache}` of one no-grad forward over `ids`."""
    from transformers.cache_utils import DynamicCache

    _, mdl = _reference()
    excluded = []
    real_select = mdl.select_compression_indices
    mdl.select_compression_indices = _counting_selection(real_select, excluded)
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
    _, mdl = _reference()
    rows, hidden = ROUTER_PROBE_ROWS, model.config.hidden_size
    gen = _gen("router-probe", "qwen4-moe-anchor-probe")
    probe = torch.empty(rows * hidden).uniform_(-1.0, 1.0, generator=gen).view(rows, hidden)
    with torch.no_grad():
        logp = torch.cat([F.log_softmax(g(probe)[0].float(), dim=-1) for g in _of(model, mdl.Qwen4MoeTextTopKRouter)])
    top = logp.sort(dim=-1, descending=True).values
    k = model.config.num_experts_per_tok
    return float((top[:, k - 1] - top[:, k]).min())


def memory_regimes(model):
    """Per-step decay exp(-exp(A_log) * softplus(dt_bias)) of every GDN head at a = 0 (MOD:561):
    `(fraction above MEMORY_OPEN, count below MEMORY_CLOSED, heads)`."""
    _, mdl = _reference()
    decay = torch.cat([
        torch.exp(-g.A_log.detach().exp() * F.softplus(g.dt_bias.detach()))
        for g in _of(model, mdl.Qwen4MoeTextGatedDeltaNet)
    ])
    return float((decay > MEMORY_OPEN).float().mean()), int((decay < MEMORY_CLOSED).sum()), decay.numel()


# ---------------------------------------------------------------------------------------------
# Pre-golden checks. Each takes (model, cfg, mdl) and raises AssertionError naming what it saw.
# Each compares the built modules with a member constant or the real config, never with `cfg`
# alone, so an override that moves both config and module still reddens.


def _of(model, cls):
    return [m for m in model.modules() if isinstance(m, cls)]


def _text():
    return real_config()["text_config"]


def check_layer_pattern(model, cfg, mdl):
    layers = model.model.layers
    types = [layer.layer_type for layer in layers]
    assert types == INTENDED_LAYER_TYPES, f"built layer types {types}"
    for i, layer in enumerate(layers):
        gdn = isinstance(getattr(layer, "linear_attn", None), mdl.Qwen4MoeTextGatedDeltaNet)
        qsa = isinstance(getattr(layer, "self_attn", None), mdl.Qwen4MoeTextAttention)
        assert (gdn, qsa) == (types[i] == "linear_attention", types[i] == "indexed_attention"), i


def check_head_ratios(model, cfg, mdl):
    gdn, attn = _of(model, mdl.Qwen4MoeTextGatedDeltaNet), _of(model, mdl.Qwen4MoeTextAttention)
    assert gdn and attn, "no GDN or no attention module to examine"
    bad = [(g.num_v_heads, g.num_k_heads) for g in gdn if g.num_v_heads != GDN_VALUE_PER_KEY * g.num_k_heads]
    assert not bad, f"GDN value:key is not {GDN_VALUE_PER_KEY}: {bad}"
    groups = sorted({a.num_key_value_groups for a in attn})
    assert groups == [GQA_GROUP], f"GQA group {groups}, want {GQA_GROUP}"


def check_head_dim(model, cfg, mdl):
    assert cfg.hidden_size % cfg.num_attention_heads == 0, "hidden / heads is not an integer"
    per_head = cfg.hidden_size // cfg.num_attention_heads
    for a in _of(model, mdl.Qwen4MoeTextAttention):
        assert a.head_dim == cfg.head_dim, (a.head_dim, cfg.head_dim)
        assert a.head_dim != per_head, (
            f"hidden / heads == head_dim == {per_head}: a port reading either passes (MOD:1409, :1072)"
        )
        assert a.q_proj.out_features == cfg.num_attention_heads * a.head_dim * 2


def check_indexer(model, cfg, mdl):
    text = _text()
    want = (text["indexer_n_heads"], text["indexer_kv_heads"], TINY["indexer_head_dim"][0], text["indexer_compress_ratio"])
    indexers = _of(model, mdl.Qwen4MoeTextQSAIndexer)
    assert len(indexers) == INTENDED_LAYER_TYPES.count("indexed_attention"), len(indexers)
    for ix in indexers:
        got = (ix.index_n_heads, ix.index_kv_heads, ix.index_head_dim, ix.compress_ratio)
        assert got == want, f"indexer (heads, kv heads, head dim, ratio) {got}, want {want}"
        assert ix.index_qk_proj.out_features == (ix.index_n_heads + ix.index_kv_heads) * ix.index_head_dim


def check_rope(model, cfg, mdl):
    rot = model.model.rotary_emb
    params = rot.config.rope_parameters
    assert rot.mrope_section == TINY_ROPE["mrope_section"], rot.mrope_section
    assert params["rope_theta"] == TINY_ROPE["rope_theta"], params["rope_theta"]
    assert params["partial_rotary_factor"] == _text()["rope_parameters"]["partial_rotary_factor"]
    assert sum(rot.mrope_section) == rot.inv_freq.numel(), (
        f"mrope_section {rot.mrope_section} does not cover the {rot.inv_freq.numel()} rotary frequencies"
    )


def check_gdn_gate(model, cfg, mdl):
    gates = {g.norm.activation for g in _of(model, mdl.Qwen4MoeTextGatedDeltaNet)}
    assert gates == {GDN_GATE}, f"GDN output-gate activation {gates}, want {GDN_GATE} (MOD:495-497)"


def check_ple(model, cfg, mdl):
    layers = model.model.layers
    hosts = [i for i, layer in enumerate(layers) if layer.ple is not None]
    assert hosts == [1], f"PLE hosts {hosts}, want layer index 1 (ple_layer_ids [2] is one-indexed)"
    ple = layers[1].ple
    assert isinstance(ple, mdl.Qwen4MoeTextPLELayer) and layers[1].layer_type == "linear_attention"
    assert ple.ple_embedding.ple_layer_index == 0
    assert ple.value_proj.in_features == cfg.ple_embed_dim == cfg.hidden_size, "ple_embed_dim != hidden"
    assert ple.key_proj.out_features == cfg.hc_count * cfg.hidden_size
    assert ple.conv1d.dilation == (cfg.ngram_size,) and ple.conv1d.kernel_size == (cfg.ple_conv_kernel_size,)
    assert cfg.number_of_conv_states == 3, "PLE implies three conv states (CFG:189)"


def check_streams(model, cfg, mdl):
    layers = model.model.layers
    residuals = _of(model, mdl.Qwen4MoeTextGatedResidual)
    assert len(residuals) == 2 * len(layers) + 1, len(residuals)
    assert {r.hc_count for r in residuals} == {STREAMS}, {r.hc_count for r in residuals}
    assert {r.hc_norm.group_size for r in residuals} == {cfg.hidden_size}
    for layer in layers:
        for r in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            assert r.block_inject_weight.out_features == STREAMS
    assert model.model.hyper_connection_mixer.block_inject_weight is None


def _assert_hash_layout(e, cfg, mdl):
    sizes, offsets = e.ngram_heads_vocab_sizes.tolist(), e.ngram_heads_offsets.tolist()
    assert sizes == sorted(set(sizes)), f"head vocabularies not in ascending prime order: {sizes}"
    assert all(mdl._is_prime(s) and s >= cfg.ngram_vocab_size_base for s in sizes), sizes
    assert offsets == list(itertools.accumulate([0] + sizes[:-1])), offsets
    multipliers = e.layer_multipliers.tolist()
    assert len(multipliers) == cfg.ngram_size and all(m % 2 == 1 for m in multipliers), multipliers
    div = cfg.make_ngram_vocab_size_divisible_by
    assert e.ngram_embedding.num_embeddings == math.ceil(sum(sizes) / div) * div


def check_ngram(model, cfg, mdl):
    hosts = [layer.ple.ple_embedding for layer in model.model.layers if layer.ple is not None]
    assert hosts, "no n-gram embedding to examine"
    for e in hosts:
        assert e.ngram_heads == (cfg.ngram_size - 1) * cfg.heads_per_ngram
        assert e.seed == DEFAULTED["seed"][0] and e.eos_token_id == cfg.eos_token_id
        _assert_hash_layout(e, cfg, mdl)
        assert e.ngram_embedding.embedding_dim == cfg.ple_embed_dim // e.ngram_heads


def check_moe(model, cfg, mdl):
    blocks = _of(model, mdl.Qwen4MoeTextSparseMoeBlock)
    assert len(blocks) == len(model.model.layers), len(blocks)
    e, k = TINY["num_experts"][0], TINY["num_experts_per_tok"][0]
    assert 0 < k < e and e & (e - 1) != 0, (e, k)
    for b in blocks:
        assert (b.gate.num_experts, b.gate.top_k) == (e, k)
        assert b.gate.norm_topk_prob is True, "renormalisation off (section 3 class default)"
        assert b.experts.num_experts == e and b.experts.gate_up_proj.shape[0] == e


def check_selectors(model, cfg, mdl):
    """What the model ENDED UP with, not what was asked for; and `eager` must name the model
    file's own bodies, so it must be registered in neither interface."""
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    experts = {b.config._experts_implementation for b in _of(model, mdl.Qwen4MoeTextExperts)}
    assert {model.config._experts_implementation} | experts == {"eager"}, experts
    assert "eager" not in ALL_ATTENTION_FUNCTIONS.valid_keys(), "eager is a registered attention override"
    assert "eager" not in ALL_EXPERTS_FUNCTIONS.valid_keys(), "eager is a registered experts override"
    assert model.use_kernels is False
    assert getattr(model.config, "quantization_config", None) is None
    dtypes = {p.dtype for p in model.parameters()}
    assert dtypes == {torch.float32}, dtypes


def check_memory(model, cfg, mdl):
    open_fraction, closed, heads = memory_regimes(model)
    assert open_fraction >= MEMORY_OPEN_FRACTION, (
        f"{open_fraction:.3f} of {heads} heads decay above {MEMORY_OPEN}, want >= {MEMORY_OPEN_FRACTION}"
    )
    assert closed > 0, f"no head of {heads} decays below {MEMORY_CLOSED}: the forgetting regime is absent"


def check_router_gap(model, cfg, mdl):
    gap = router_probe_gap(model)
    assert gap > ROUTER_GAP_MIN, f"router top-k boundary gap {gap:.3e} <= {ROUTER_GAP_MIN}"


def excluded_per_query(budget, ratio, window):
    """Complete groups a query cannot select, the way the indexer counts: a query at count c
    sees c // ratio complete groups (MOD:1221-1225) and keeps the top budget // ratio of them
    (MOD:1227-1228, k = min(...) at MOD:1107, masked groups dropped at MOD:1114)."""
    keep = budget // ratio
    return [max(0, (q + 1) // ratio - keep) for q in range(window)]


def check_excluded_blocks(model, cfg, mdl):
    """Host prediction from the built indexers, against the count read off the reference's
    own selection at runtime; both must agree and be above zero."""
    seen = runtime_probe(model)["excluded"]
    predicted = [
        sum(excluded_per_query(ix.token_budget, ix.compress_ratio, len(PROBE_IDS)))
        for ix in _of(model, mdl.Qwen4MoeTextQSAIndexer)
    ]
    assert seen == predicted, f"excluded groups at runtime {seen}, predicted {predicted}"
    assert seen and all(c > 0 for c in seen), (
        f"excluded groups per indexer call {seen} over {len(PROBE_IDS)} positions: dense by construction"
    )


def check_nonzero_init(model, cfg, mdl):
    """RMSNorm gains (MOD:80, MOD:1022) and the PLE conv weight (MOD:1038) are zero-initialised;
    a golden taken over them scores a norm without its gain and a PLE without its conv."""
    gains = [(n, m.weight) for n, m in model.named_modules() if isinstance(m, mdl.Qwen4MoeTextRMSNorm)]
    convs = [(f"{n}.conv1d", m.conv1d.weight) for n, m in model.named_modules() if isinstance(m, mdl.Qwen4MoeTextPLELayer)]
    assert gains and convs, "nothing examined"
    zero = [n for n, w in gains + convs if int(w.count_nonzero()) == 0]
    assert not zero, f"still zero after the draw: {zero}"


def ngram_expected(cfg, mdl, ple_layer_index):
    """The three hash buffers as the reference's own helpers derive them (MOD:764-793, :814-825).
    These are the functions the model itself calls; the test adds an independent derivation."""
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    base = cfg.ngram_vocab_size_base - 1
    sizes = [mdl._find_nth_prime_after(base, ple_layer_index * heads + h + 1) for h in range(heads)]
    return {
        "layer_multipliers": mdl._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed),
        "ngram_heads_vocab_sizes": torch.tensor(sizes, dtype=torch.long),
        "ngram_heads_offsets": torch.tensor(list(itertools.accumulate([0] + sizes[:-1])), dtype=torch.long),
    }


def _expected_buffer(model, cfg, mdl, name):
    owner_name, leaf = name.rsplit(".", 1)
    owner = model.get_submodule(owner_name)
    rope = isinstance(owner, mdl.Qwen4MoeTextRotaryEmbedding) and owner.rope_type == "default"
    if rope and leaf in ("inv_freq", "original_inv_freq"):
        return mdl.Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(cfg)[0]
    if isinstance(owner, mdl.Qwen4MoeTextNGramEmbedding):
        return ngram_expected(cfg, mdl, cfg.ple_layer_ids.index(owner.layer_idx + 1)).get(leaf)
    return None


def _buffer_census(model, cfg, mdl):
    unaccounted, moved = [], []
    for name, buf in model.named_buffers(remove_duplicate=False):
        want = _expected_buffer(model, cfg, mdl, name)
        if want is None:
            unaccounted.append(name)
        elif not torch.equal(buf, want):
            moved.append(name)
    return {"buffers_unaccounted": unaccounted, "buffers_moved": moved}


def _not_equal_to_draw(params, record, counts):
    def redrawn(n):
        return draw_values(n, record["families"][n], record["salt"], params[n].shape)

    return sorted(n for n in counts if n in params and not torch.equal(params[n].detach(), redrawn(n)))


def _parameter_census(model, record):
    params = dict(model.named_parameters(remove_duplicate=False))
    counts = collections.Counter(record["order"])
    return {
        "drawn_twice": sorted(n for n, c in counts.items() if c > 1),
        "never_drawn": sorted(set(params) - set(counts)),
        "drawn_unknown": sorted(set(counts) - set(params)),
        "not_equal_to_draw": _not_equal_to_draw(params, record, counts),
        "aliased": len({p.data_ptr() for p in params.values()}) != len(params),
    }


def check_census(model, cfg, mdl):
    """Every parameter drawn exactly once and still equal to its draw; no aliasing; every buffer
    a known derivation and equal to it. The message is the JSON of every finding."""
    record = getattr(model, "_anchor_draw", None)
    assert record is not None, "no draw record: the model was not filled by draw_weights"
    findings = {**_parameter_census(model, record), **_buffer_census(model, cfg, mdl)}
    assert not any(findings.values()), json.dumps(findings)


CHECKS = (
    ("layer-pattern", check_layer_pattern),
    ("head-ratios", check_head_ratios),
    ("head-dim", check_head_dim),
    ("indexer", check_indexer),
    ("rope", check_rope),
    ("gdn-gate", check_gdn_gate),
    ("ple", check_ple),
    ("streams", check_streams),
    ("ngram", check_ngram),
    ("moe", check_moe),
    ("selectors", check_selectors),
    ("memory", check_memory),
    ("router-gap", check_router_gap),
    ("excluded-blocks", check_excluded_blocks),
    ("nonzero-init", check_nonzero_init),
    ("census", check_census),
)


def pre_golden_failures(model, cfg):
    """`{tag: message}` for every check that reddens; empty when all hold. Only AssertionError
    is collected: anything else is a broken check and propagates."""
    _, mdl = _reference()
    failures = {}
    for tag, check in CHECKS:
        try:
            check(model, cfg, mdl)
        except AssertionError as e:
            failures[tag] = str(e)
    return failures


def shared_shape_groups(model):
    """Shapes held by more than one ROLE (layer index folded out): a later tap is matched by
    name, never by one of these shapes."""
    roles = collections.defaultdict(set)
    for name, t in itertools.chain(model.named_parameters(), model.named_buffers()):
        roles[tuple(t.shape)].add(re.sub(r"\.layers\.\d+\.", ".layers.*.", name))
    return [{"shape": list(s), "roles": sorted(r)} for s, r in sorted(roles.items()) if len(r) > 1]


def assert_pre_golden(model, cfg):
    """Every assertion Q2 can make before a golden is taken; a summary when all hold."""
    failures = pre_golden_failures(model, cfg)
    assert not failures, "pre-golden assertions failed:\n" + json.dumps(failures, indent=1)
    params = list(model.named_parameters())
    probe = runtime_probe(model)
    open_fraction, closed, heads = memory_regimes(model)
    summary = {
        "parameters_drawn_once": len(params),
        "parameter_elements": sum(p.numel() for _, p in params),
        "buffers_derived": len(list(model.named_buffers())),
        "excluded_groups_per_indexer_call": probe["excluded"],
        "router_gap_min": router_probe_gap(model),
        "memory": {"open_fraction": open_fraction, "closed_heads": closed, "heads": heads},
        "shared_shape_groups": shared_shape_groups(model),
    }
    print(
        f"census: {summary['parameters_drawn_once']} parameters drawn once "
        f"({summary['parameter_elements']} elements), {summary['buffers_derived']} buffers derived"
    )
    return summary


def main():
    preflight()
    configs = {d: tiny_config(d) for d in DRAWS}
    assert configs[1].to_dict() == configs[2].to_dict(), "the config must not depend on the draw"
    built = {d: build(d) for d in DRAWS}
    summaries = {built[d][1]["salt"]: assert_pre_golden(built[d][0], built[d][0].config) for d in DRAWS}
    print(json.dumps({
        "config": configs[1].to_dict(),
        "not_carried": NOT_CARRIED,
        "root_not_carried": sorted(ROOT_NOT_CARRIED),
        "summary": summaries,
        "draw_separation": draw_separation(built[1][1], built[2][1]),
        "tensor_digest": {built[d][1]["salt"]: built[d][1]["digest"] for d in DRAWS},
    }, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
