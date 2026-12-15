#!/usr/bin/env python3
"""**Taps and capture over the first-party tiny Qwen4-MoE model** (Q2's CPU half, second slice; plan
`docs/investigations/qwen4-35b-a3b-port.md` Q2 and section 14 O4(b)). Bare line numbers are of the
anchor venv's `modeling_qwen4_moe.py` at `env.PINNED_TRANSFORMERS`. The checks over a capture live in
`qwen4_moe_anchor_stages`; this module only records. What it enforces, each a `Refusal`:

  * a record is `<site>.<part>#<call>`; a site is a module matched by its NAME (never a shape) or a
    functional call filed under the owner module in flight. A name taken twice (`duplicate-name`), a
    site firing twice in one forward (`call-count`), a functional call outside its owner's declared
    ops (`unexpected-call`), a module type without a family (`unknown-module`), a torch thread
    count other than `env.THREADS` (`threads`) and a CPU capability other than the pinned one
    (`cpu-capability`) are refused;
  * module hooks record positional AND keyword tensors, tuples and lists flattened at every depth
    (`in.1.0` is the first tensor of the second positional argument); every input or output leaf
    that is not a tensor is named on the capture, so the stages can hold the names to the declared
    `NON_TENSOR_PARTS`;
  * every family has a cited line in `FAMILY_LINES`; `NOT_TAPPED` says what is left out and why.
"""

import collections
import contextlib
import dataclasses
import inspect
import pathlib
import re
import sys
from typing import Callable, Optional, Sequence

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
from redproof_lib import check  # noqa: E402

CLAIMED = "claimed"
UNCLAIMED = "unclaimed_downstream_of_experts"

# One past the 16-position probe: at 16 a position axis meets the 16 attention and n-gram heads and
# makes squares no role owns; the stages' expected square set refuses any such coincidence.
SEQUENCE = tiny.PROBE_IDS + [len(tiny.PROBE_IDS) + 1]
# Decode prefills this many ids uncaptured; `decode_capture` refuses a span that misses the first
# excluded query position or completes fewer than two compression groups.
DECODE_PREFIX = 9
MIN_SPAN_BOUNDARIES = 2

NOT_HOOKED_NAMES = ("", "model", "model.layers")
NOT_HOOKED_SUFFIXES = ("linear_attn.conv1d", "ple.conv1d", "mlp.experts.act_fn")
TAIL_PREFIXES = ("model.hyper_connection_mixer", "lm_head")
# Sites reading token ids only (978-980).
STREAM_FREE_SUFFIXES = ("ple.ple_embedding", "ple.ple_embedding.ngram_embedding", "ple.key_proj",
                        "ple.norm_key", "ple.value_proj")
# Parts that never read the residual stream: weights, rotary tables, position-only masks and ids.
# `family:part` binds one family; a bare part binds every family. `attention_module:in.1.*` are the
# rotary tables the attention module takes positionally (1431). `attention:in.attention_mask` is
# NOT here: the eager attention's mask is the top-k selection (1465), downstream of the stream.
STREAM_FREE_PARTS = frozenset({
    "in.weight", "in.cos", "in.sin", "in.position_embeddings.0", "in.position_embeddings.1",
    "attention_module:in.1.0", "attention_module:in.1.1",
    "in.conv_mask", "in.ple_input_ids", "ple:in.1", "select:in.attention_mask",
    "compress_groups:in.attention_mask", "decoder_layer:in.attention_mask",
    "attention_module:in.attention_mask", "gdn:in.attention_mask", "indexer:in.attention_mask",
})

MODULE_FAMILY = {
    "Qwen4MoeTextRMSNorm": "rmsnorm", "Qwen4MoeTextRMSNormGated": "rmsnorm_gated",
    "Qwen4MoeTextGatedResidual": "hyper_connection", "Qwen4MoeTextTopKRouter": "router",
    "Qwen4MoeTextExperts": "experts", "Qwen4MoeTextSparseMoeBlock": "moe_block",
    "Qwen4MoeTextMLP": "shared_expert", "Qwen4MoeTextNGramEmbedding": "ngram",
    "Qwen4MoeTextPLELayer": "ple", "Qwen4MoeTextRotaryEmbedding": "rope_table",
    "Qwen4MoeTextDecoderLayer": "decoder_layer", "Qwen4MoeTextGatedDeltaNet": "gdn",
    "Qwen4MoeTextAttention": "attention_module", "Qwen4MoeTextQSAIndexer": "indexer",
    "Linear": "projection", "Embedding": "embedding", "SiLUActivation": "activation",
}
# A module site's OUTPUT stage: the decoder output and the MoE sum contain the experts' result.
OUT_STAGE = {"decoder_layer": "post", "moe_block": "post", "experts": "expert"}

# Owner class -> (op, functions it is reached through), in call order within one owner forward:
# the k-th call of a function is the k-th op listing it; a call past the list is refused.
FUNCTIONAL_OPS = {
    "Qwen4MoeTextModel": (("compression_mask", ("create_compression_mask",)),
                          ("recurrent_mask", ("create_recurrent_attention_mask",))),
    "Qwen4MoeTextGatedDeltaNet": (
        ("conv", ("causal_conv1d_fn", "causal_conv1d_update")),
        ("gated_delta_rule", ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"))),
    "Qwen4MoeTextPLELayer": (("conv", ("causal_conv1d_fn",)),),
    "Qwen4MoeTextQSAIndexer": (
        ("rope_q", ("apply_rotary_pos_emb",)), ("compress_groups", ("prepare_compression_groups",)),
        ("rope_group_k", ("apply_rotary_pos_emb",)), ("select", ("select_compression_indices",))),
    "Qwen4MoeTextAttention": (
        ("rope_qk", ("apply_rotary_pos_emb",)), ("topk_mask", ("build_attention_mask_from_topk",)),
        ("attention", ("eager_attention_forward",))),
}
OP_FAMILY = {"rope_q": "rope", "rope_group_k": "rope", "rope_qk": "rope"}
WRAPPED = sorted({fn for ops in FUNCTIONAL_OPS.values() for _op, fns in ops for fn in fns})
# Inputs a function updates in place (221: the fused decode conv): recorded again after the call
# as `out.<name>`, the state the next step must receive.
MUTATED_INPUTS = {"causal_conv1d_update": ("conv_state",)}
# The cache read each cached decode step's state input comes from (cache_utils.py), by site suffix:
# the stages compare step 0's input with this read taken after the uncaptured prefix. The PLE short
# conv keeps its window in conv slot 1 (956).
CACHE_READS = {
    "linear_attn.conv": lambda cache, i: cache.get_conv_state(i),
    "linear_attn.gated_delta_rule": lambda cache, i: cache.get_recurrent_state(i),
    "self_attn.indexer.compress_groups": lambda cache, i: cache.get_compression_tail(i),
    "ple.conv": lambda cache, i: cache.get_conv_state(i, state_idx=1),
}
# The owner name of the top-level module, distinct from the text model's `model`.
ROOT = "<root>"

# Every family with the lines that compute it; `census` refuses a fired family missing here.
FAMILY_LINES = {
    "embedding": "1623", "rope_table": "1081-1102, 1664", "compression_mask": "1653",
    "recurrent_mask": "1654", "hyper_connection": "1505-1521, 1555, 1570, 1678",
    "rmsnorm": "91", "rmsnorm_gated": "111, 644", "ple": "970-990, 1551", "ngram": "855-908",
    "conv": "221 (causal_conv1d_update), 227 (causal_conv1d_fn), 959",
    "gdn": "509-647", "gated_delta_rule": "564 (recurrent), 592 (chunk)", "projection": "nn.Linear sites",
    "indexer": "1315-1362", "rope": "1335, 1349, 1452", "compress_groups": "1118-1181, 1343",
    "select": "1184-1230, 1362", "attention_module": "1431-1489", "topk_mask": "1465",
    "attention": "1476", "router": "716-725", "experts": "680-702, 741", "shared_expert": "662, 739",
    "moe_block": "736-745", "decoder_layer": "1540-1574", "activation": "SiLU inside the MLPs",
}
NOT_TAPPED = {
    "linear_attn.conv1d, ple.conv1d modules": "never called: the weight goes to the functional conv",
    "routed-expert internals (692-702)": "routing-dependent record set; the device anchor's arithmetic",
    "pre-renormalisation top-k (722)": "overwritten in place by `/=`",
    "PLE gate (982-984)": "not a call; norm_conv.in.0 / value_proj.out carries it",
    "n-gram shift/XOR (830-900)": "their result is the hash indices, in.0 of "
                                  "ple.ple_embedding.ngram_embedding (908)",
    "chunk internals (285-372)": "inside one functional call",
    "cache methods (224, 639, 1354, 1455)": "cache_utils.py; their effect is the next step's state inputs",
    "apply_mask_to_padding_states (516)": "identity without a padding mask",
}


class Refusal(AssertionError):
    """A capture refused mid-forward; `tag` names the check it belongs to."""

    def __init__(self, tag, message):
        super().__init__(f"[{tag}] {message}")
        self.tag = tag


ExtraSites = Callable[[torch.nn.Module], Sequence[tuple[torch.nn.Module, str, str]]]


@dataclasses.dataclass(frozen=True)
class Plan:
    """Capture knobs, each for a planted violation only. `extra(model)` returns `(module, name,
    family)` triples hooked as extra module sites; `drop` removes base sites by name; `rename` files
    a module under another's name; `force_claimed`/`force_unclaimed` override the seam rule for named
    sites; `reprefill` replaces each cached decode step by an uncached prefill of the sequence so far;
    `transpose` records the named `(family, part)` pairs with their last two axes swapped;
    `swap_parts` files the parts of each `(family, part, part)` under each other's names;
    `decode_prefix` moves the first captured decode step; `align_shift` reads decode step t against
    prefill position t + shift, `group_align=False` drops the compression-group alignment, and
    `uncompared` families are left out of the decode-against-prefill comparison."""

    extra: Optional[ExtraSites] = None
    drop: frozenset[str] = frozenset()
    rename: tuple[tuple[str, str], ...] = ()
    force_claimed: frozenset[str] = frozenset()
    force_unclaimed: frozenset[str] = frozenset()
    reprefill: bool = False
    transpose: frozenset[tuple[str, str]] = frozenset()
    swap_parts: frozenset[tuple[str, str, str]] = frozenset()
    decode_prefix: int = DECODE_PREFIX
    align_shift: int = 0
    group_align: bool = True
    uncompared: frozenset[str] = frozenset()


def stream_free_part(family, part):
    return part in STREAM_FREE_PARTS or f"{family}:{part}" in STREAM_FREE_PARTS


@dataclasses.dataclass
class Site:
    name: str
    family: str
    layer: int
    layer_type: str
    out_stage: str = "pre"
    stream_free: bool = False
    forced: Optional[bool] = None
    fires: int = 0
    last_forward: int = -1
    bodies: list = dataclasses.field(default_factory=list)

    def claimed(self, part):
        """The seam rule (O4(b)): claimed when a planted mark says so, or the site or the part never
        reads the stream, or the site is before the decoder layers, or it is layer 0 before its
        experts. Everything else is downstream of some layer's experts."""
        if self.forced is not None:
            return self.forced
        if any((self.stream_free, self.layer < 0, stream_free_part(self.family, part))):
            return True
        stage = "pre" if part.startswith("in") else self.out_stage
        return self.layer == 0 and stage == "pre"


class Capture:
    """The ordered records of one run, the sites that produced them, and what the run observed."""

    def __init__(self, plan):
        self.plan = plan
        self.records = collections.OrderedDict()
        self.sites = []
        self.forwards = 0
        self.conv_module_fires = {}
        self.non_tensor_parts = collections.defaultdict(set)
        self.meta = {"threads": (torch.get_num_threads(), torch.get_num_interop_threads()),
                     "cpu_capability": env.cpu_capability()}

    def fire(self, site, parts, body, scalars=None):
        """File one call of `site`: every tensor part as `<site>.<part>#<call>`."""
        if site.last_forward == self.forwards:
            raise Refusal("call-count", f"{site.name} fired twice in forward {self.forwards}")
        site.last_forward = self.forwards
        call, site.fires = site.fires, site.fires + 1
        site.bodies.append(body)
        tensors = [(p, t) for p, t in parts if isinstance(t, torch.Tensor)]
        self.non_tensor_parts[site.family].update(p for p, t in parts if not isinstance(t, torch.Tensor))
        inputs = [t for p, t in tensors if p.startswith("in")]
        common = {"body": body, "input_sha": draws.tensor_sha(inputs[0]) if inputs else None,
                  "scalars": dict(scalars or {}), "forward": self.forwards}
        for part, t in tensors:
            part, t = self._planted(site.family, part, t)
            self._add(site, part, call, dict(common, tensor=t.detach().clone()))

    def _planted(self, family, part, t):
        """The part's name and tensor after the plan's `swap_parts` and `transpose`."""
        for f, a, b in self.plan.swap_parts:
            part = {a: b, b: a}.get(part, part) if f == family else part
        return part, t.transpose(-1, -2) if (family, part) in self.plan.transpose else t

    def _add(self, site, part, call, record):
        name = f"{site.name}.{part}#{call}"
        if name in self.records:
            raise Refusal("duplicate-name", f"{name} is already captured")
        claimed = site.claimed(part)
        record.update(site=site.name, part=part, call=call, family=site.family, layer=site.layer,
                      layer_type=site.layer_type, role=re.sub(r"layers\.\d+", "layers.*", site.name),
                      dtype=str(record["tensor"].dtype), claimed=claimed, mark=CLAIMED if claimed else UNCLAIMED)
        self.records[name] = record

    def by_site(self, site_name, part):
        return [r for r in self.records.values() if r["site"] == site_name and r["part"] == part]

    def census(self):
        """Fires by `(family, layer type)`, with the per-family and per-layer-type marginals."""
        pairs = collections.Counter()
        for s in self.sites:
            pairs[(s.family, s.layer_type)] += s.fires
        pairs, family, layer_type = +pairs, collections.Counter(), collections.Counter()
        for (f, t), n in pairs.items():
            family[f], layer_type[t] = family[f] + n, layer_type[t] + n
        return {"pairs": pairs, "per_family": dict(sorted(family.items())), "per_layer_type": dict(layer_type)}


def _new_site(model, name, family):
    m = re.match(r"model\.layers\.(\d+)(\.|$)", name)
    layers = model.model.layers
    layer = int(m.group(1)) if m else (len(layers) if name.startswith(TAIL_PREFIXES) else -1)
    layer_type = layers[layer].layer_type if 0 <= layer < len(layers) else "model"
    return Site(name=name, family=family, layer=layer, layer_type=layer_type,
                out_stage=OUT_STAGE.get(family, "pre"), stream_free=name.endswith(STREAM_FREE_SUFFIXES))


def _module_family(mod):
    family = MODULE_FAMILY.get(type(mod).__name__)
    if family is None:
        raise Refusal("unknown-module", f"{type(mod).__name__} has no family: read it before tapping it")
    return family


def _hooked(name, plan):
    return name not in NOT_HOOKED_NAMES and not name.endswith(NOT_HOOKED_SUFFIXES) and name not in plan.drop


def module_sites(model, plan):
    """`[(module, site)]` by NAME (or the plan's rename), then the plan's extras, one site per name."""
    renamed = dict(plan.rename)
    pairs = [(m, _new_site(model, renamed.get(n, n), _module_family(m)))
             for n, m in model.named_modules() if _hooked(n, plan)]
    extra_sites = {}
    for mod, name, family in (plan.extra(model) if plan.extra else ()):
        pairs.append((mod, extra_sites.setdefault(name, _new_site(model, name, family))))
    return pairs


def functional_sites(model):
    """`{owner name: [(site, functions)]}` for every owner module the forward enters."""
    out = {}
    for name, mod in model.named_modules():
        owner = name or ROOT
        for op, fns in FUNCTIONAL_OPS.get(type(mod).__name__, ()):
            out.setdefault(owner, []).append((_new_site(model, f"{owner}.{op}", OP_FAMILY.get(op, op)), fns))
    return out


def _cells(fn):
    return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__ or ())))


def body_of(original):
    """`(signature function, tag thunk)` for one wrapped reference function. A hub-fallback `Func`
    unwraps to the reference's own `wrapped`, whose `implementation` must be its `torch_function`.
    The closure layout read here is the pinned transformers', so the version is asserted first."""
    import transformers

    check(transformers.__version__ == env.PINNED_TRANSFORMERS,
          f"transformers {transformers.__version__}: body_of reads {env.PINNED_TRANSFORMERS}'s closure layout")
    forward = getattr(type(original), "forward", None)
    if not isinstance(original, torch.nn.Module) or forward is None:
        return original, lambda: original.__name__
    cells = _cells(_cells(forward)["func"])
    torch_fn = cells["torch_function"]
    active = forward.__globals__["_ACTIVE_KERNEL_FUNCS"]
    native = cells["implementation"] is torch_fn

    def tag():
        # `use_kernelized_func` routes each call through a per-model private copy of this Func
        # (kernels layer.py `new_forward`); `kernelize` would give that copy its own `forward`.
        entry = (active.get() or {}).get(id(original))
        kernelized = entry is not None and "forward" in vars(entry[0])
        return torch_fn.__name__ if native and not kernelized else "hub-kernel"

    return torch_fn, tag


def experts_body(module):
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    impl = ALL_EXPERTS_FUNCTIONS.get_interface(module.config._experts_implementation, None)
    return "eager" if impl is None else f"experts-interface:{module.config._experts_implementation}"


def _leaves(prefix, value):
    """`[(part, leaf)]` of one value, tuples and lists flattened at every depth; None is no leaf."""
    if isinstance(value, (tuple, list)):
        return [leaf for i, v in enumerate(value) for leaf in _leaves(f"{prefix}.{i}", v)]
    return [] if value is None else [(prefix, value)]


def _refuse_unpinned():
    """The thread count and the CPU capability, each refused unless it is the pinned one."""
    threads = (torch.get_num_threads(), torch.get_num_interop_threads())
    if threads != (env.THREADS, env.THREADS):
        raise Refusal("threads", f"torch threads {threads}, the capture is pinned to {env.THREADS}")
    if env.cpu_capability_fault():
        raise Refusal("cpu-capability", env.cpu_capability_fault())


class Session:
    """The hooks and rebinds of one capture, removed on exit whatever happened inside."""

    def __init__(self, model, plan):
        # Before `env.reference_module()`, whose preflight would re-pin the count it judges.
        _refuse_unpinned()
        self.model, self.plan = model, plan
        self.mdl = env.reference_module()
        self.capture = Capture(plan)
        self.stack = []
        self.functional = functional_sites(model)
        self.pairs = module_sites(model, plan)
        self.exits = contextlib.ExitStack()
        sites = list({id(s): s for _m, s in self.pairs}.values())
        self.capture.sites = sites + [s for ops in self.functional.values() for s, _fns in ops]
        forced = dict.fromkeys(plan.force_unclaimed, False) | dict.fromkeys(plan.force_claimed, True)
        for site in self.capture.sites:
            site.forced = forced.get(site.name)

    def __enter__(self):
        self._hold(self.model.register_forward_pre_hook(self._next_forward))
        for mod, site in self.pairs:
            self._hold(mod.register_forward_hook(self._module_hook(site), with_kwargs=True))
        for name, mod in self.model.named_modules():
            self._watch(name or ROOT, mod)
        for fn_name in WRAPPED:
            self._rebind(fn_name)
        return self

    def __exit__(self, *exc):
        self.exits.close()

    def _hold(self, handle):
        self.exits.callback(handle.remove)

    def _next_forward(self, _module, _args):
        self.capture.forwards += 1

    def _module_hook(self, site):
        def hook(module, args, kwargs, output):
            body = experts_body(module) if site.family == "experts" else type(module).__name__
            inputs = _leaves("in", tuple(args)) + [p for k, v in kwargs.items() for p in _leaves(f"in.{k}", v)]
            self.capture.fire(site, inputs + _leaves("out", output), body)

        return hook

    def _watch(self, name, mod):
        """An owner gets push/pop hooks for attribution; every `nn.Conv1d` gets an observer."""
        if name in self.functional:
            self._hold(mod.register_forward_pre_hook(lambda _m, _a: self.stack.append((name, collections.Counter()))))
            self._hold(mod.register_forward_hook(self._leave))
        if isinstance(mod, torch.nn.Conv1d):
            self.capture.conv_module_fires[name] = 0
            self._hold(mod.register_forward_hook(self._conv_observer(name)))

    def _conv_observer(self, name):
        def observe(_module, _args, _output):
            self.capture.conv_module_fires[name] += 1

        return observe

    def _leave(self, _module, _args, _output):
        """Pops the owner and returns None, so the module's output stays as produced."""
        self.stack.pop()

    def _rebind(self, fn_name):
        original = getattr(self.mdl, fn_name)
        sig_fn, tag = body_of(original)
        signature = inspect.signature(sig_fn)

        def tapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            before = [(f"in.{k}", v.clone()) for k, v in bound.items() if isinstance(v, torch.Tensor)]
            scalars = {k: v for k, v in bound.items() if isinstance(v, (bool, int, float))}
            out = original(*args, **kwargs)
            after = [(f"out.{k}", bound[k]) for k in MUTATED_INPUTS.get(fn_name, ()) if k in bound]
            self._functional_fire(fn_name, before + _leaves("out", out) + after, (tag(), scalars))
            return out

        setattr(self.mdl, fn_name, tapped)
        self.exits.callback(setattr, self.mdl, fn_name, original)

    def _functional_fire(self, fn_name, parts, called):
        if not self.stack:
            raise Refusal("unexpected-call", f"{fn_name} called outside every owner module")
        owner, ordinals = self.stack[-1]
        k = ordinals[fn_name]
        ordinals[fn_name] += 1
        accepting = [s for s, fns in self.functional[owner] if fn_name in fns]
        if k >= len(accepting):
            raise Refusal("unexpected-call", f"{owner} called {fn_name} {k + 1} times in one forward")
        self.capture.fire(accepting[k], parts, *called)


def _forward(model, ids, cache):
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]), cache=cache, use_cache=cache is not None)


def _run(model, plan, steps):
    """Capture `steps` (`[(ids, cache)]`), one forward each; stamps the cache's keep count."""
    with Session(model, plan) as session:
        for ids, cache in steps:
            _forward(model, ids, cache)
    cap, cache = session.capture, steps[-1][1]
    linear = [i for i, layer in enumerate(model.model.layers) if layer.layer_type == "linear_attention"]
    cap.meta["recurrent_states_to_keep"] = {i: cache.get_recurrent_states_to_keep(i) if cache else None for i in linear}
    return cap


def new_cache(model):
    from transformers.cache_utils import DynamicCache

    return DynamicCache(config=model.config)


def prefill_capture(model, ids, plan, cache=None):
    """One captured forward over `ids` with a fresh cache (or the given one), so the final recurrent
    states exist."""
    cap = _run(model, plan, [(list(ids), cache or new_cache(model))])
    cap.meta.update(run="prefill", ids=list(ids))
    return cap


def decode_span(model, ids, prefix):
    """The captured decode positions, refused unless they reach the first query that excludes a group
    and complete `MIN_SPAN_BOUNDARIES` compression groups (a group is compared at its last position)."""
    cfg = model.config
    excluded = tiny.excluded_per_query(cfg.indexer_budget, cfg.indexer_compress_ratio, len(ids))
    first = next((q for q, n in enumerate(excluded) if n), None)
    span = range(prefix, len(ids))
    group_ends = [t for t in span if (t + 1) % cfg.indexer_compress_ratio == 0]
    if first not in span or len(group_ends) < MIN_SPAN_BOUNDARIES:
        raise Refusal("decode-span", f"decode positions {span.start}..{span.stop - 1} miss the first excluding "
                                     f"query {first} or complete only the groups ending at {group_ends}")
    return span


def decode_capture(model, ids, plan):
    """`ids[:prefix]` prefilled uncaptured, then one captured cached step per further id -- or, under
    `plan.reprefill`, one uncached prefill of `ids[:t + 1]` per step."""
    span = decode_span(model, ids, plan.decode_prefix)
    cache = new_cache(model)
    _forward(model, ids[:span.start], cache)
    prefix = prefix_states(model, cache)
    steps = [(ids[: t + 1], None) for t in span] if plan.reprefill else [([ids[t]], cache) for t in span]
    cap = _run(model, plan, steps)
    cap.meta.update(run="decode", ids=list(ids), prefix=span.start, prefix_states=prefix)
    return cap


def prefix_states(model, cache):
    """`{site name: tensor}`: each `CACHE_READS` read of the cache, cloned, for every layer that has
    the site's owner module."""
    owners, out = {n for n, _m in model.named_modules()}, {}
    for i in range(len(model.model.layers)):
        for suffix, read in CACHE_READS.items():
            name = f"model.layers.{i}.{suffix}"
            state = read(cache, i) if name.rsplit(".", 1)[0] in owners else None
            out.update({} if state is None else {name: state.detach().clone()})
    return out


@contextlib.contextmanager
def scaled_experts(model, factor):
    """Every routed expert's `down_proj` scaled for the block's life, then restored exactly."""
    saved = [(e, e.down_proj.detach().clone())
             for e in tiny.modules_of(model, env.reference_module().Qwen4MoeTextExperts)]
    try:
        with torch.no_grad():
            for e, _w in saved:
                e.down_proj.mul_(factor)
        yield
    finally:
        with torch.no_grad():
            for e, w in saved:
                e.down_proj.copy_(w)
