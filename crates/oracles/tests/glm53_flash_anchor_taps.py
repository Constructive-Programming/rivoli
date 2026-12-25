#!/usr/bin/env python3
"""**Operator taps on the unmodified first-party GLM-5.3-Flash forward.** A profile hook reads named
locals and return values out of the reference's own frames, so no arithmetic is restated here and no
line of the reference is edited.

A tap is named `layers.<i>.<family>` and sorted into dataflow order ([`FAMILIES`]): a frame reports
its locals when it returns, after its callees, which is not the order the values were made in. Batch is 1 everywhere and is dropped; token
is the first axis. Two families are put in a canonical order, because the reference leaves theirs
unspecified (`topk(sorted=False)`): expert slots ascend by expert id, and a selected-token row
ascends with its unavailable (-1) entries last."""

import contextlib
import sys

import torch


def _hc(side):
    return tuple(f"{side}_hc.{tap}" for tap in ("hidden_streams", "pre", "collapsed", "post", "comb"))


FAMILIES = (
    *_hc("attn"), "attn.in",
    "kda.qkv_proj", "kda.q", "kda.k", "kda.v", "kda.decay", "kda.beta", "kda.core", "kda.state", "kda.out_gate",
    "kda.gated_norm",
    "dsa.q_resid", "dsa.q", "dsa.latent", "indexer.q", "indexer.keys", "indexer.head_weights", "indexer.scores",
    "indexer.selected", "dsa.heads", "attn.out",
    *_hc("ffn"), "mlp.in", "dense.gate", "dense.up",
    "router.logits", "router.choice", "router.ids", "router.weights",
    "moe.expert_act", "moe.routed", "moe.shared_gate", "moe.shared_up", "moe.shared", "mlp.out", "layer_out",
)
HEAD = ("hc_head", "norm", "logits")


def split_name(name):
    """`(layer or None, family)` of a tap's name."""
    if not name.startswith("layers."):
        return None, name
    layer, family = name.removeprefix("layers.").split(".", 1)
    return int(layer), family


def dataflow_key(name):
    layer, family = split_name(name)
    return (1, 0, HEAD.index(family)) if layer is None else (0, layer, FAMILIES.index(family))


def _tokens(x):
    """`[1, heads, tokens, dim]` as `[tokens, heads, dim]`."""
    return x[0].transpose(0, 1)


def _row_sorted(selected):
    rows = selected[0].long()
    return rows.masked_fill(rows < 0, torch.iinfo(torch.int64).max).sort(dim=-1).values.masked_fill_(
        rows.sort(dim=-1, descending=True).values < 0, -1)


class Taps:
    """One forward's taps: `records` holds name -> tensor, `clamped` the SwiGLU values at the limit."""

    def __init__(self, model, module_file):
        self.names = {id(m): n for n, m in model.named_modules()}
        self.file = module_file
        self.layer = None
        self.acts = {}
        self.records = {}
        self.clamped = {"gate": 0, "up": 0}

    def put(self, family, value):
        name = family if self.layer is None else f"layers.{self.layer}.{family}"
        assert name not in self.records, f"{name} captured twice in one forward"
        self.records[name] = value.detach().clone()

    def ordered(self):
        return sorted(self.records.items(), key=lambda kv: dataflow_key(kv[0]))

    def module(self, local):
        return self.names[id(local["self"])]

    def count_clamped(self, local):
        limit = local["self"].swiglu_limit
        self.clamped["gate"] += int((local["gate"] == limit).sum())
        self.clamped["up"] += int((local["up"].abs() == limit).sum())

    # Call events.
    def call_layer(self, local):
        self.layer = local["self"].self_attn.layer_idx

    def call_conv(self, local):
        self.put("kda.qkv_proj", local["hidden_states"][0].T)

    # Return events: `(locals, returned value)`.
    def ret_layer(self, _, out):
        self.put("layer_out", out[0][0])
        self.layer = None

    def ret_hc(self, local, _):
        side = self.module(local).rsplit(".", 1)[1]
        for key in ("hidden_streams", "pre", "post", "comb", "collapsed"):
            self.put(f"{side}.{key}", local[key][0])

    def ret_norm(self, local, out):
        family = {"input_layernorm": "attn.in", "post_attention_layernorm": "mlp.in",
                  "kv_a_layernorm": "dsa.latent", "norm": "norm"}.get(self.module(local).rsplit(".", 1)[1])
        if family:
            self.put(family, out[0])

    def ret_kda(self, local, out):
        for key, family in (("query", "q"), ("key", "k"), ("value", "v"), ("g", "decay"), ("beta", "beta"),
                            ("core_attn_out", "core"), ("last_recurrent_state", "state"), ("gate", "out_gate")):
            self.put(f"kda.{family}", local[key][0])
        self.put("attn.out", out[0])

    def ret_gated_norm(self, _, out):
        self.put("kda.gated_norm", out[0])

    def ret_dsa(self, local, out):
        self.put("dsa.q_resid", local["q_resid"][0])
        self.put("dsa.q", _tokens(local["query_states"]))
        self.put("attn.out", out[0][0])

    def ret_attend(self, _, out):
        self.put("dsa.heads", out[0][0])

    def ret_indexer(self, local, out):
        closed = int(local["attention_mask"].flatten()[-1]) // local["group_size"]
        self.put("indexer.q", local["q"][0])
        self.put("indexer.keys", local["k"][0, :closed])
        self.put("indexer.head_weights", local["weights"][0])
        self.put("indexer.selected", _row_sorted(out))

    def ret_select(self, local, _):
        """The scores as ranked: a group that is not complete at the query is -inf."""
        closed = int(local["attention_mask"].flatten()[-1]) // local["group_size"]
        self.put("indexer.scores", local["scores"][0, :, :closed])

    def ret_router(self, local, out):
        logits, weights, ids = out
        ids, order = ids.sort(dim=-1)
        self.put("router.logits", logits)
        self.put("router.choice", local["scores_for_choice"])
        self.put("router.ids", ids)
        self.put("router.weights", weights.gather(1, order))

    def ret_expert_act(self, local, out, caller):
        self.count_clamped(local)
        self.acts[int(caller["expert_idx"])] = (caller["token_idx"].clone(), out.detach().clone())

    def ret_experts(self, local, out):
        ids = local["top_k_index"].sort(dim=-1).values
        acts = out.new_zeros(*ids.shape, local["self"].intermediate_dim)
        for expert, (tokens, act) in self.acts.items():
            acts[ids == expert] = act[tokens.argsort()]
        self.acts = {}
        self.put("moe.expert_act", acts)
        self.put("moe.routed", out)

    def ret_mlp(self, local, out):
        shared = self.module(local).endswith("shared_experts")
        self.count_clamped(local)
        for side in ("gate", "up"):
            self.put(f"moe.shared_{side}" if shared else f"dense.{side}", local[side][0])
        self.put("moe.shared" if shared else "mlp.out", out[0])

    def ret_moe(self, _, out):
        self.put("mlp.out", out[0])

    def ret_head(self, _, out):
        self.put("hc_head", out[0])


CALLS = {"Glm5NextTextDecoderLayer.forward": Taps.call_layer, "causal_conv1d_forward": Taps.call_conv}
RETURNS = {
    "Glm5NextTextDecoderLayer.forward": Taps.ret_layer,
    "Glm5NextTextHyperConnection.forward": Taps.ret_hc,
    "Glm5NextTextRMSNorm.forward": Taps.ret_norm,
    "Glm5NextTextLinearAttention.forward": Taps.ret_kda,
    "Glm5NextTextRMSNormGated.forward": Taps.ret_gated_norm,
    "Glm5NextTextAttention.forward": Taps.ret_dsa,
    "eager_attention_forward": Taps.ret_attend,
    "Glm5NextTextIndexer.forward": Taps.ret_indexer,
    "select_compression_indices": Taps.ret_select,
    "Glm5NextTextTopkRouter.forward": Taps.ret_router,
    "Glm5NextTextExperts.forward": Taps.ret_experts,
    "Glm5NextTextMLP.forward": Taps.ret_mlp,
    "Glm5NextTextMoE.forward": Taps.ret_moe,
    "Glm5NextTextHyperHead.forward": Taps.ret_head,
}
EXPERT_ACT = "Glm5NextTextExperts._apply_gate"


def _on_return(taps, frame, value):
    name = frame.f_code.co_qualname
    if name == EXPERT_ACT:
        taps.ret_expert_act(frame.f_locals, value, frame.f_back.f_locals)
    elif name in RETURNS:
        RETURNS[name](taps, frame.f_locals, value)


@contextlib.contextmanager
def tapped(model, module_file):
    """The `Taps` of the forward run inside the block."""
    taps = Taps(model, module_file)

    def profile(frame, event, value):
        # An exception leaves a frame through a `return` event whose value is None.
        if frame.f_code.co_filename != module_file:
            return
        if event == "call" and frame.f_code.co_qualname in CALLS:
            CALLS[frame.f_code.co_qualname](taps, frame.f_locals)
        elif event == "return" and value is not None:
            _on_return(taps, frame, value)

    sys.setprofile(profile)
    try:
        yield taps
    finally:
        sys.setprofile(None)
