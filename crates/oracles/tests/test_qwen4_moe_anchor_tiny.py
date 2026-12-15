#!/usr/bin/env python3
"""**The red proofs of `qwen4_moe_anchor_tiny.py`, and its smoke forward.**

Three tables. MODEL_PLANTS: each plant is first OBSERVED to have changed the model, then scored
by `pre_golden_failures`, whose whole red set must equal the declared one (the target check
reddens, every other holds); census plants also name the census finding that must fire, and the
bundled `assert_pre_golden` must redden too. GUARD_PLANTS: a config guard's refusal, identified
by its tag. Separation plants: `draw_separation` refuses a shared drawn tensor and a moved
derived buffer. Plus the clean column, determinism, the layer census, an independent derivation
of the n-gram hash buffers, and one forward. Plain asserts; the same invocation as the driver:

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I \\
        crates/oracles/tests/test_qwen4_moe_anchor_tiny.py

`-I` drops this file's directory from `sys.path`; it is inserted explicitly (a repository
directory) so the driver beside it imports.
"""

import contextlib
import copy
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_probe as probe  # noqa: E402
from redproof_lib import check  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Model plants: each a context manager yielding (model, observed).


@contextlib.contextmanager
def built(overrides=None, edit=None):
    """A clean build of draw 1 with `overrides`, then `edit(model) -> observed` applied."""
    model, _ = tiny.build(1, overrides)
    with torch.no_grad():
        observed = edit(model) if edit else True
    yield model, observed


@contextlib.contextmanager
def patched(table, key, value, observe):
    """`table[key] = value` for the build AND the scoring, so the draw record and the values agree."""
    old = table[key]
    table[key] = value
    try:
        model, _ = tiny.build(1)
        yield model, observe(model)
    finally:
        table[key] = old


@contextlib.contextmanager
def undrawn(name, observe):
    """A model whose fill loop skipped `name`, which therefore holds its class init."""
    model = tiny.construct(tiny.tiny_config(1))
    draws.draw_weights(model, 1, skip=frozenset({name}))
    model.eval()
    yield model, observe(dict(model.named_parameters())[name])


@contextlib.contextmanager
def zero_centred_draw():
    """The draw itself maps every (1 + w) gain to zero; the record agrees with the values."""
    real = draws.draw_values

    def zeroing(name, family, salt, shape):
        values = real(name, family, salt, shape)
        return torch.zeros_like(values) if family == "centered_norm" else values

    draws.draw_values = zeroing
    try:
        model, _ = tiny.build(1)
        gains = [m.weight for m in model.modules() if type(m).__name__ == "Qwen4MoeTextRMSNorm"]
        yield model, bool(gains) and all(int(g.count_nonzero()) == 0 for g in gains)
    finally:
        draws.draw_values = real


@contextlib.contextmanager
def eager_registered():
    """`eager` registered as an attention override, so the name would no longer select the
    model file's own body."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen4_moe.modeling_qwen4_moe import eager_attention_forward

    model, _ = tiny.build(1)
    ALL_ATTENTION_FUNCTIONS["eager"] = eager_attention_forward
    try:
        yield model, "eager" in ALL_ATTENTION_FUNCTIONS.valid_keys()
    finally:
        del ALL_ATTENTION_FUNCTIONS["eager"]


def _qsa(model):
    return [layer.self_attn for layer in model.model.layers if layer.layer_type == "indexed_attention"]


def _gdn(model):
    return [layer.linear_attn for layer in model.model.layers if layer.layer_type == "linear_attention"]


def _swap_types():
    types = tiny.real_config()["text_config"]["layer_types"][:8]
    types[2], types[3] = types[3], types[2]
    return types


def zero_hc_gain(model):
    w = model.model.layers[0].attn_hyper_connection.hc_norm.weight
    before = int(w.count_nonzero())
    w.zero_()
    return before > 0 and int(w.count_nonzero()) == 0


def swap_hash_heads(model):
    sizes = model.model.layers[1].ple.ple_embedding.ngram_heads_vocab_sizes
    before = sizes.tolist()
    sizes[0], sizes[1] = before[1], before[0]
    return sizes.tolist() != before


def double_inv_freq(model):
    inv = model.model.rotary_emb.inv_freq
    before = inv.clone()
    inv.mul_(2)
    return not torch.equal(inv, before)


def stray_buffer(model):
    model.model.layers[0].linear_attn.register_buffer("stray", torch.zeros(1))
    return "model.layers.0.linear_attn.stray" in dict(model.named_buffers())


def alias_shared_expert(model):
    mlp = model.model.layers[0].mlp.shared_expert
    mlp.gate_proj.weight = mlp.up_proj.weight
    return mlp.gate_proj.weight.data_ptr() == mlp.up_proj.weight.data_ptr()


def record_twice(model):
    model._anchor_draw["order"].append("lm_head.weight")
    return model._anchor_draw["order"].count("lm_head.weight") == 2


def record_unknown(model):
    model._anchor_draw["order"].append("model.no_such.weight")
    return "model.no_such.weight" in model._anchor_draw["order"]


def renorm_off(model):
    for b in (layer.mlp for layer in model.model.layers):
        b.gate.norm_topk_prob = False
    return all(layer.mlp.gate.norm_topk_prob is False for layer in model.model.layers)


def batched_experts(model):
    model.config._experts_implementation = "batched_mm"
    return model.config._experts_implementation == "batched_mm"


def lm_head_not_its_draw(w):
    return not torch.equal(w.detach(), draws.draw_values("lm_head.weight", "projection", draws.salt_of(1), w.shape))


def mostly_forgetting(model):
    return probe.memory_regimes(model)[0] < probe.MEMORY_OPEN_FRACTION


def none_forgetting(model):
    return probe.memory_regimes(model)[1] == 0


def router_gap_below(model):
    return probe.router_probe_gap(model) <= probe.ROUTER_GAP_MIN


# (label, plant, declared red set, census findings that must fire)
MODEL_PLANTS = [
    ("layer-type-swapped", lambda: built({"layer_types": _swap_types()},
                                         lambda m: m.model.layers[2].layer_type == "indexed_attention"),
     {"layer-pattern"}, ()),
    # The sibling's ratios, the plant that matters most: a member that silently kept them.
    ("gdn-value-per-key-3", lambda: built({"linear_num_value_heads": 9}, lambda m: _gdn(m)[0].num_v_heads == 9),
     {"head-ratios"}, ()),
    ("gqa-group-4", lambda: built({"num_key_value_heads": 4}, lambda m: _qsa(m)[0].num_key_value_groups == 4),
     {"head-ratios"}, ()),
    # head_dim 6 also leaves one rotary frequency, which mrope_section [2, 1, 1] no longer fits.
    ("head-dim-is-hidden-over-heads", lambda: built({"head_dim": 6}, lambda m: _qsa(m)[0].head_dim == 96 // 16),
     {"head-dim", "rope"}, ()),
    ("indexer-heads-2", lambda: built({"indexer_n_heads": 2}, lambda m: _qsa(m)[0].indexer.index_n_heads == 2),
     {"indexer"}, ()),
    ("mrope-section-moved", lambda: built({"rope_parameters": dict(
        tiny.real_config()["text_config"]["rope_parameters"], rope_theta=10.0, mrope_section=[1, 1, 2])},
        lambda m: m.model.rotary_emb.mrope_section == [1, 1, 2]),
     {"rope"}, ()),
    ("gdn-gate-silu", lambda: built({"output_gate_type": "silu"}, lambda m: _gdn(m)[0].norm.activation == "silu"),
     {"gdn-gate"}, ()),
    ("ple-on-layer-2", lambda: built({"ple_layer_ids": [3]}, lambda m: m.model.layers[2].ple is not None),
     {"ple"}, ()),
    ("two-streams", lambda: built({"hc_count": 2}, lambda m: m.model.hyper_connection_mixer.hc_count == 2),
     {"streams"}, ()),
    ("hash-heads-swapped", lambda: built(edit=swap_hash_heads), {"ngram", "census"}, ("buffers_moved",)),
    ("renormalisation-off", lambda: built(edit=renorm_off), {"moe"}, ()),
    ("experts-batched-mm", lambda: built(edit=batched_experts), {"selectors"}, ()),
    ("eager-registered", eager_registered, {"selectors"}, ()),
    ("memory-mostly-forgetting", lambda: patched(draws.FAMILY_BOUNDS, "a_log", (4.0, 4.4), mostly_forgetting),
     {"memory"}, ()),
    ("memory-none-forgetting", lambda: patched(draws.FAMILY_BOUNDS, "a_log", (-3.1, -2.0), none_forgetting),
     {"memory"}, ()),
    ("router-near-uniform", lambda: patched(draws.FAMILY_BOUNDS, "router", (-0.08, 0.08), router_gap_below),
     {"router-gap"}, ()),
    ("budget-excludes-nothing", lambda: built({"indexer_budget": 16}, lambda m: _qsa(m)[0].indexer.token_budget == 16),
     {"excluded-blocks"}, ()),
    ("zero-centred-draw", zero_centred_draw, {"nonzero-init"}, ()),
    # Zeroed AFTER the draw, so the value is also no longer its draw.
    ("zero-gain", lambda: built(edit=zero_hc_gain), {"nonzero-init", "census"}, ("not_equal_to_draw",)),
    ("ple-conv-undrawn", lambda: undrawn("model.layers.1.ple.conv1d.weight", lambda w: int(w.count_nonzero()) == 0),
     {"nonzero-init", "census"}, ("never_drawn",)),
    ("lm-head-undrawn", lambda: undrawn("lm_head.weight", lm_head_not_its_draw), {"census"}, ("never_drawn",)),
    ("inv-freq-doubled", lambda: built(edit=double_inv_freq), {"census"}, ("buffers_moved",)),
    ("stray-buffer", lambda: built(edit=stray_buffer), {"census"}, ("buffers_unaccounted",)),
    ("aliased-parameters", lambda: built(edit=alias_shared_expert), {"census"}, ("aliased",)),
    ("drawn-twice", lambda: built(edit=record_twice), {"census"}, ("drawn_twice",)),
    ("drawn-unknown", lambda: built(edit=record_unknown), {"census"}, ("drawn_unknown",)),
]


def score_model_plant(label, plant, want, findings):
    with plant() as (model, observed):
        check(observed, f"{label}: the plant did not change the model; the proof would be vacuous")
        got = tiny.pre_golden_failures(model, model.config)
        print(f"{label}: declared {sorted(want)}, observed {sorted(got)}")
        check(set(got) == want, f"{label}: red set {sorted(got)} != declared {sorted(want)}: {got}")
        if findings:
            census = json.loads(got["census"])
            check(all(census[f] for f in findings), f"{label}: census findings {census}, want {findings}")
        try:
            tiny.assert_pre_golden(model, model.config)
        except AssertionError:
            return
        raise AssertionError(f"{label}: assert_pre_golden stayed green on a planted violation")


# ---------------------------------------------------------------------------------------------
# Config-guard plants: (tag, call that must be refused by that guard).


def real_with(**text_edits):
    real = tiny.real_config()
    real["text_config"].update(text_edits)
    check(real != tiny.real_config(), "the edit did not change the config")
    return real


def moved_citation():
    old = tiny.CARRIED["hidden_act"]
    tiny.CARRIED["hidden_act"] = old + 1
    try:
        tiny.tiny_config(1)
    finally:
        tiny.CARRIED["hidden_act"] = old


def swapped_real_types():
    real = tiny.real_config()
    real["text_config"]["layer_types"] = _swap_types() + real["text_config"]["layer_types"][8:]
    tiny.tiny_config(1, real=real)


GUARD_PLANTS = [
    ("accounting", lambda: tiny.tiny_config(1, real=real_with(new_key=1))),
    ("citations", moved_citation),
    ("member-ratios", lambda: tiny.tiny_config(1, real=real_with(linear_num_value_heads=48))),
    ("layer-types", swapped_real_types),
    ("class-defaults", lambda: tiny.tiny_config(1, overrides={"norm_topk_prob": True})),
]


def score_guard_plant(tag, call):
    try:
        call()
    except AssertionError as e:
        message = str(e)
    else:
        raise AssertionError(f"guard {tag}: the planted config was accepted")
    print(f"guard {tag}: refused by {message.split(']')[0]}]")
    check(message.startswith(f"[{tag}]"), f"guard {tag}: refused by another guard: {message[:200]}")


# ---------------------------------------------------------------------------------------------
# The rest.


def separation_plants(meta1, meta2):
    """Draw 2 with one drawn tensor's hash set to draw 1's, and with one derived buffer's moved."""
    shared = {r["name"]: r["sha256"] for r in meta1["tensors"]}
    for label, kind in (("shared-drawn", "drawn"), ("moved-derived", "derived")):
        other = copy.deepcopy(meta2)
        row = next(r for r in other["tensors"] if r["kind"] == kind)
        row["sha256"] = shared[row["name"]] if kind == "drawn" else "0" * 64
        try:
            draws.draw_separation(meta1, other)
        except AssertionError as e:
            print(f"separation {label}: refused ({str(e)[:80]})")
            continue
        raise AssertionError(f"separation {label}: accepted")


_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(v):
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _primes_after(start, count):
    out, n = [], start
    while len(out) < count:
        n += 1
        if n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1)):
            out.append(n)
    return out


def independent_hash_buffers(cfg, seed):
    """splitmix64 multipliers and trial-division primes, written here, not imported. The tiny
    config has one PLE layer, so its index in the PLE list is 0."""
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    half = max(1, ((1 << 63) - 1) // cfg.vocab_size // 2)
    multipliers = [2 * (_splitmix64((seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(cfg.ngram_size)]
    sizes = _primes_after(cfg.ngram_vocab_size_base - 1, heads)
    offsets = [sum(sizes[:h]) for h in range(heads)]
    return multipliers, sizes, offsets


def test_hash_derivation(model):
    cfg = model.config
    check(len(cfg.ple_layer_ids) == 1, cfg.ple_layer_ids)
    e = model.model.layers[1].ple.ple_embedding
    built_buffers = (e.layer_multipliers.tolist(), e.ngram_heads_vocab_sizes.tolist(), e.ngram_heads_offsets.tolist())
    check(built_buffers[1][:2] == [1031, 1033], built_buffers[1][:2])
    check(built_buffers == independent_hash_buffers(cfg, 1234), "hash buffers != independent derivation")
    check(built_buffers[0] != independent_hash_buffers(cfg, 1235)[0], "the derivation cannot tell seeds apart")
    print(f"hash buffers: equal to the independent derivation; multipliers {built_buffers[0]}")


def test_clean(model, meta):
    got = tiny.pre_golden_failures(model, model.config)
    print(f"clean: declared [], observed {sorted(got)}")
    check(not got, got)
    summary = tiny.assert_pre_golden(model, model.config)
    roles = [g["roles"] for g in summary["shared_shape_groups"]]
    check(["lm_head.weight", "model.embed_tokens.weight"] in roles, roles)
    check(meta["tensors"] and all(r["sha256"] for r in meta["tensors"]),
          'meta["tensors"] and all(r["sha256"] for r in meta["tensors"])')
    types = [layer.layer_type for layer in model.model.layers]
    check(types == tiny.INTENDED_LAYER_TYPES and (types.count("linear_attention"), len(types)) == (6, 8), types)
    print(f"memory {summary['memory']}, router gap {summary['router_gap_min']:.3e}")


def test_smoke_forward(model):
    """The forward over the 16-position probe (one eos, so the n-gram reset runs); no golden."""
    ran = probe.runtime_probe(model, tiny.PROBE_IDS)
    logits = ran["logits"]
    check(len(tiny.PROBE_IDS) >= tiny.MIN_SELECTIVE_LEN, 'len(tiny.PROBE_IDS) >= tiny.MIN_SELECTIVE_LEN')
    check(tuple(logits.shape) == (1, len(tiny.PROBE_IDS), model.config.vocab_size), tuple(logits.shape))
    check(bool(torch.isfinite(logits).all()), "non-finite logits")
    check(ran["cache"].get_recurrent_states_to_keep() == 0, "recurrent_states_to_keep is not 0")
    check(ran["excluded"] and all(c > 0 for c in ran["excluded"]), ran["excluded"])
    print(f"smoke forward: logits {tuple(logits.shape)}, finite, excluded groups {ran['excluded']}")


def main():
    env.preflight()
    model, meta1 = tiny.build(1)
    test_clean(model, meta1)
    again, meta2 = tiny.build(1)[1], tiny.build(2)[1]
    check(again["tensors"] == meta1["tensors"], "build(1) is not deterministic")
    print(f"determinism: equal digests {meta1['digest'][:16]}; separation {draws.draw_separation(meta1, meta2)}")
    separation_plants(meta1, meta2)
    test_hash_derivation(model)
    test_smoke_forward(model)
    for plant in MODEL_PLANTS:
        score_model_plant(*plant)
    for plant in GUARD_PLANTS:
        score_guard_plant(*plant)
    print("ALL PLANTS RED, CLEAN GREEN")


if __name__ == "__main__":
    main()
