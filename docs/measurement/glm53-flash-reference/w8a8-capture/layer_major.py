"""The first party's glm5_next text model (transformers 5.26.0) over a checkpoint larger than memory, one layer at a time.

LOADING is the first party's own. `from_pretrained` runs unchanged up to its `_load_pretrained_model` call: config, FP8
quantizer, module replacement, dtype plan and key conversions are what it made. There `plan` stops it and keeps the meta
model and the load config. Each part (embedding, one layer, final norm, head) is then loaded by the function
`_load_pretrained_model` itself calls, `convert_and_load_state_dict_in_model`, given only that part's checkpoint tensors.
Not run: the allocator warm-up (it would reserve the whole model) and the finalisation (it initialises what is missing;
`Part.load` refuses a missing tensor instead).

FP32 PIPELINE is the rule of the Qwen4 reference, and its code (ref/driver.py to_fp32): load as stored, then widen every
bf16 parameter and buffer to fp32, which is exact. FP8 weights and their fp32 scales are not touched. It widens
`conv1d.weight` too, which 5.26.0 loads as BF16 although the class lists it as strict fp32.

FORWARD. `run` restates the loop of Glm5NextTextModel.forward with its two axes exchanged: for each layer, every sequence.
Each decoder layer, mask, norm and head is the first party's own object. selftest.py holds the result bitwise to the
model's own forward.

ORDER OF A TOP-K. The first party asks for `sorted=False`, which on this GPU is another order on every run: the router's
weights are then summed in another order, and that last bit grew to 8% of the logits' norm at the end of a 35-token text
(two runs, 2026-12-26). `step` asks for the sorted order, one the first party allows and the same on every run."""
import collections, json, os, re
from unittest import mock

import torch
from safetensors import safe_open
from transformers import modeling_utils
from transformers.models.glm5_next import modeling_glm5_next as glm

TEXT = "model.language_model."
FP8 = ("FP8Linear", "FP8Experts")
FALLBACKS = ("causal_conv1d_update", "causal_conv1d_fn", "recurrent_kimi_delta_attention", "chunk_kimi_delta_attention")
REPLACERS = ("fla", "causal_conv1d")  # importable, either takes over a KDA function under the same call


class Refused(Exception):
    pass


def demand(held, reason):
    if not held:
        raise Refused(reason)


class _Planned(Exception):
    pass


def plan(directory, flags):
    """(meta model, load config) as from_pretrained made them, with no tensor read."""
    def stop(*args, **_):
        raise _Planned(args[0], args[3])
    cls = glm.Glm5NextForConditionalGeneration
    try:
        with mock.patch.object(cls, "_load_pretrained_model", staticmethod(stop)):
            cls.from_pretrained(directory, **flags)
    except _Planned as done:
        model, load_config = done.args
        return model.eval(), load_config
    raise Refused("from_pretrained returned without loading through _load_pretrained_model")


def closure(fn):
    return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))


def check_fallbacks():
    """The four KDA functions run their torch bodies: read from the closure of the first party's own decorator."""
    import importlib.util
    found = [n for n in REPLACERS if importlib.util.find_spec(n)]
    demand(not found, f"{found} importable: a torch body could be replaced")
    for name in FALLBACKS:
        fn = getattr(glm, name)
        if isinstance(fn, torch.nn.Module):  # the `kernels` package is installed: its module calls the decorated function
            demand("forward" not in vars(fn), f"{name} was kernelized")
            fn = closure(type(fn).forward)["func"]
        cells = closure(fn)
        demand(cells["is_new_implementation"] is False, f"{name} runs a replacement, not the torch body")


class Checkpoint:
    """Where the text tensors are, by checkpoint name. The vision tower and the MTP layer are left out. A shard is open only
    while slices of it are held: it is mapped private, and HIP turns the pages it copies from into memory of the process,
    5 GB a layer that an open shard keeps (measured 2026-12-26; the machine ran out)."""

    def __init__(self, directory, layers):
        with open(os.path.join(directory, "model.safetensors.index.json"), encoding="utf-8") as f:
            index = json.load(f)["weight_map"]
        mtp = f"{TEXT}layers.{layers}."
        self.shards = {k: os.path.join(directory, n) for k, n in index.items() if not k.startswith(("model.visual.", mtp))}
        self.scaled = {scaled_module(k) for k in self.shards if k.endswith(".weight_scale_inv")}

    def under(self, prefix):
        shards = {k: n for k, n in self.shards.items() if k.startswith(prefix)}
        files = {n: safe_open(n, framework="pt", device="cpu") for n in set(shards.values())}
        return {k: files[n].get_slice(k) for k, n in shards.items()}


def scaled_module(key):
    """The first party's module for a stored scale; all experts of a layer are one module."""
    return re.sub(r"\.experts\..*", ".experts", key.removesuffix(".weight_scale_inv"))


def check_fp8_plan(model, checkpoint):
    """transformers 50347: f_a_proj and f_b_proj were made FP8 while the checkpoint stores them BF16."""
    made = {n for n, m in model.named_modules() if type(m).__name__ in FP8 and not n.startswith("model.visual.")}
    demand(made, "VACUOUS: no FP8 module planned")
    demand(made == checkpoint.scaled, f"FP8 in the model only {sorted(made - checkpoint.scaled)[:4]}, "
           f"in the checkpoint only {sorted(checkpoint.scaled - made)[:4]}")
    return len(made)


def stored_name(name):
    """The checkpoint's name of a parameter that is loaded one to one, else None."""
    if ".experts." in name or name.endswith("conv1d.weight"):
        return None
    name = re.sub(r"\.(attn|ffn)_hc\.(base|scale|fn)(\.weight)?$", r".hc_\1_\2", name)
    return name.replace(".forget_gate.", ".")


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check_loaded(names, stored):
    """Every one-to-one tensor holds the stored bits, or their exact fp32 form. A tensor stored F32 is still F32:
    transformers 50381 loaded the hyper-connection base and scale as BF16. Returns counts by (stored, loaded) dtype."""
    kinds, faults = collections.Counter(), []
    for name, param in names.items():
        key = stored_name(name)
        if key is None:
            kinds[f"merged->{param.dtype}"] += 1
            continue
        want = stored[key][...]
        kinds[f"{want.dtype}->{param.dtype}"] += 1
        widened = want.dtype == torch.bfloat16 and param.dtype == torch.float32
        if not same_bits(param.detach().cpu(), want.float() if widened else want):
            faults.append(f"{name} loaded {param.dtype}, stored {want.dtype}, not the stored value")
    demand(not faults, f"load: {faults[:4]}")
    return kinds


class Part:
    """One module of the meta model and the checkpoint tensors under its name."""

    def __init__(self, model, load_config, checkpoint, prefix, widen):
        self.model, self.load_config, self.prefix, self.widen = model, load_config, prefix, widen
        self.module = model.get_submodule(prefix)
        self.stored = checkpoint.under(prefix + ".")

    def load(self):
        """Load as stored, check, widen. Returns the dtype counts of the load."""
        demand(self.stored, f"VACUOUS: no checkpoint tensor under {self.prefix}")
        info, _ = modeling_utils.convert_and_load_state_dict_in_model(self.model, self.stored, self.load_config)
        missing = sorted(k for k in info.missing_keys if k.startswith(self.prefix + "."))
        bad = {"missing": missing, "unexpected": info.unexpected_keys, "mismatched": info.mismatched_keys,
               "errors": info.error_msgs, "conversion": info.conversion_errors}
        demand(not any(bad.values()), f"load of {self.prefix}: " + str({k: list(v)[:4] for k, v in bad.items() if v}))
        tensors = {f"{self.prefix}.{n}": t for n, t in [*self.module.named_parameters(), *self.module.named_buffers()]}
        unset = [n for n, t in tensors.items() if t.is_meta]
        demand(not unset, f"never loaded: {unset[:4]}")
        kinds = check_loaded(tensors, self.stored)
        self.widen(self.module)
        narrow = [n for n, t in tensors.items() if t.is_floating_point() and t.dtype not in (torch.float32, torch.float8_e4m3fn)]
        demand(not narrow, f"not fp32 after the cast: {narrow[:4]}")
        return kinds

    def free(self):
        self.module.to("meta")
        self.stored = None

    def __enter__(self):
        self.kinds = self.load()
        return self.module

    def __exit__(self, *_):
        self.free()


def sorted_topk(topk=torch.topk):
    return mock.patch.object(torch, "topk", lambda *args, **kwargs: topk(*args, **{**kwargs, "sorted": True}))


class Loop:
    """What Glm5NextTextModel.forward computes once, before its first layer, for one sequence of embeddings."""

    def __init__(self, config, embeds, cache):
        self.cache = cache
        self.positions = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        about = {"config": config, "inputs_embeds": embeds, "attention_mask": None, "cache": cache}
        self.masks = {"indexed_attention": glm.create_compression_mask(**about),
                      "linear_attention": glm.create_recurrent_attention_mask(**about)}
        self.hidden = embeds.unsqueeze(2).expand(-1, -1, config.hc_mult, -1).contiguous().cpu()
        self.topk = None

    def step(self, layer, kind, device):
        topk = None if self.topk is None else self.topk.to(device)
        with sorted_topk():
            hidden, topk = layer(self.hidden.to(device), attention_mask=self.masks[kind], position_ids=self.positions,
                                 position_embeddings=None, input_ids=None, cache=self.cache, prev_topk_indices=topk)
        demand(hidden.dtype == torch.float32, f"a layer returned {hidden.dtype}")
        self.hidden, self.topk = hidden.cpu(), None if topk is None else topk.cpu()


def run(model, part, sequences, device, cached=False):
    """Logits (host fp32, tokens x vocabulary) of every id sequence, in turn. `part(name)` is a context manager that
    gives the loaded module of that name. `cached` gives each sequence the first party's own cache, as a prefill has."""
    config, text = model.config.text_config, model.model.language_model
    demand(not config.tie_word_embeddings, "tied head: the parts are not independent")
    with torch.no_grad():
        with part(TEXT + "embed_tokens") as embed:
            loops = [Loop(config, embed(torch.tensor([ids], device=device)), glm.DynamicCache(config=config) if cached else None)
                     for ids in sequences]
        for i in range(config.num_hidden_layers):
            with part(f"{TEXT}layers.{i}") as layer:
                for loop in loops:
                    loop.step(layer, config.layer_types[i], device)
        with part(TEXT + "norm") as norm, part("lm_head") as head:
            for loop in loops:
                hidden = norm(text.hc_head(loop.hidden.to(device)))
                logits = head(hidden)
                demand(logits.dtype == torch.float32 and torch.isfinite(logits).all(), "logits not finite fp32")
                yield logits[0].cpu()
