#!/usr/bin/env python3
"""**The GLM-5.3-Flash anchor's tiny checkpoints**: a config derived from the vendored real one, weights
drawn from `sha256(salt/name)`, and a snapshot directory laid out as upstream ships it (`config.json`,
`model.safetensors.index.json`, one shard, upstream tensor names).

Two variants of one structure:

* `bf16` - every linear BF16, narrow and pairwise distinct widths, four layers: KDA+dense, DSA+MoE,
  KDA+MoE, DSA+MoE. The operator taps are captured here.
* `fp8` - the linears upstream stores in FP8 are e4m3 in 128x128 blocks with F32 `weight_scale_inv`,
  packed by the first party's own `Fp8Quantize`; two layers, KDA+dense and DSA+MoE, which together
  hold every FP8 family. Widths are multiples of 128, so several coincide (`hidden_size`,
  `kv_lora_rank`, the head product); telling those apart is the `bf16` variant's job.

The model's own init cannot serve: it leaves the choice bias, the pool's positional term and the
hyper-connection base at zero and the pool gate at one, so dropping any of them would change nothing."""

import hashlib
import json
import pathlib
import types

import torch
from safetensors.torch import save_file

REFERENCE = pathlib.Path(__file__).resolve().parents[3] / "docs/measurement/glm53-flash-reference/config.json"
ROOT = "model.language_model"
SHARD = "model-00001-of-00001.safetensors"
KDA, DSA = "linear_attention", "deepseek_sparse_attention"
BLOCK = 128
VOCAB = 64

SHARED = {
    "vocab_size": VOCAB, "pad_token_id": 0, "eos_token_id": [61, 62, 63], "num_nextn_predict_layers": 0,
    "max_position_embeddings": 256, "first_k_dense_replace": 1, "index_topk": 16, "index_n_heads": 8,
    "index_head_dim": 16,
}
TINY = {
    "bf16": {
        "layers": (KDA, DSA, KDA, DSA), "kda": {"num_heads": 2, "head_dim": 32},
        "hidden_size": 48, "intermediate_size": 80, "moe_intermediate_size": 24, "q_lora_rank": 40,
        "kv_lora_rank": 32, "num_attention_heads": 3, "qk_head_dim": 24, "n_routed_experts": 7,
        "num_experts_per_tok": 3,
    },
    "fp8": {
        "layers": (KDA, DSA), "kda": {"num_heads": 2, "head_dim": 32},
        "hidden_size": 128, "intermediate_size": 256, "moe_intermediate_size": 128, "q_lora_rank": 128,
        "kv_lora_rank": 128, "num_attention_heads": 2, "qk_head_dim": 64, "n_routed_experts": 4,
        "num_experts_per_tok": 2,
    },
}
VISION = {"depth": 1, "hidden_size": 16, "num_heads": 2, "intermediate_size": 16, "projection_intermediate_size": 16}
# Upstream's FP8 linears. DSA's `o_proj` is one and KDA's is not, so the attention families are apart.
FP8_MLP = ("gate_proj", "up_proj", "down_proj")
FP8_DSA = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")


def text_config(variant, real):
    tiny = dict(TINY[variant])
    layers, kda = tiny.pop("layers"), tiny.pop("kda")
    dense = SHARED["first_k_dense_replace"]
    text = {**real, **SHARED, **tiny}
    text |= {
        "num_hidden_layers": len(layers), "layer_types": list(layers), "indexer_types": ["full"] * len(layers),
        "mlp_layer_types": ["dense"] * dense + ["sparse"] * (len(layers) - dense),
        "num_key_value_heads": tiny["num_attention_heads"], "qk_nope_head_dim": tiny["qk_head_dim"],
        "v_head_dim": tiny["qk_head_dim"],
        "linear_attn_config": real["linear_attn_config"] | kda | {
            "kda_layers": [i for i, kind in enumerate(layers) if kind == KDA],
            "full_attn_layers": [i for i, kind in enumerate(layers) if kind == DSA],
        },
    }
    return text


def tiny_config(variant):
    real = json.loads(REFERENCE.read_text())
    text = text_config(variant, real["text_config"])
    cfg = {**real, "text_config": text, "vision_config": {**real["vision_config"], **VISION, "out_hidden_size": text["hidden_size"]}}
    quant = cfg.pop("quantization_config")
    if variant == "fp8":
        cfg["quantization_config"] = {**quant, "modules_to_not_convert": unquantized_modules(text)}
    return cfg


def unquantized_modules(text):
    """Upstream's skip list for this structure, in upstream's spelling (`model.layers.N.`)."""
    stems = {name.replace(f"{ROOT}.", "model.").removesuffix(".weight") for name, spec in tensors(text).items() if not spec["fp8"]}
    return sorted(stems)


# Tensor table: name -> shape, dtype, whether upstream stores it FP8, and how it is drawn.
def normal(std, mean=0.0):
    return lambda shape, g: torch.randn(shape, generator=g) * std + mean


def uniform(low, high):
    return lambda shape, g: torch.rand(shape, generator=g) * (high - low) + low


def linear(std):
    """A projection whose output has standard deviation `std` on a unit-RMS input."""
    return lambda shape, g: torch.randn(shape, generator=g) * std / shape[-1] ** 0.5


NORM = normal(0.2, 1.0)


def spec(shape, draw, dtype=torch.bfloat16, fp8=False):
    return {"shape": tuple(shape), "draw": draw, "dtype": dtype, "fp8": fp8}


def mlp_tensors(stem, hidden, inner):
    # A gate and an up projection of standard deviation 6 put about a tenth of the values past the
    # SwiGLU limit of 10, on both sides.
    yield f"{stem}.gate_proj.weight", spec((inner, hidden), linear(6.0), fp8=True)
    yield f"{stem}.up_proj.weight", spec((inner, hidden), linear(6.0), fp8=True)
    yield f"{stem}.down_proj.weight", spec((hidden, inner), linear(0.2), fp8=True)


def ffn_tensors(text, stem, sparse):
    hidden = text["hidden_size"]
    if not sparse:
        yield from mlp_tensors(stem, hidden, text["intermediate_size"])
        return
    experts = text["n_routed_experts"]
    yield f"{stem}.gate.weight", spec((experts, hidden), linear(1.0))
    yield f"{stem}.gate.e_score_correction_bias", spec((experts,), normal(0.25), torch.float32)
    for expert in range(experts):
        yield from mlp_tensors(f"{stem}.experts.{expert}", hidden, text["moe_intermediate_size"])
    yield from mlp_tensors(f"{stem}.shared_experts", hidden, text["moe_intermediate_size"])


def kda_tensors(text, stem):
    hidden, kda = text["hidden_size"], text["linear_attn_config"]
    heads, dim = kda["num_heads"], kda["head_dim"]
    for name in "qkv":
        yield f"{stem}.{name}_proj.weight", spec((heads * dim, hidden), linear(1.0))
        yield f"{stem}.{name}_conv1d.weight", spec((heads * dim, 1, kda["short_conv_kernel_size"]), normal(0.7))
    for name in "fg":
        yield f"{stem}.{name}_a_proj.weight", spec((dim, hidden), linear(1.0))
        yield f"{stem}.{name}_b_proj.weight", spec((heads * dim, dim), linear(1.0))
    yield f"{stem}.b_proj.weight", spec((heads, hidden), linear(1.0))
    yield f"{stem}.o_proj.weight", spec((hidden, heads * dim), linear(1.0))
    yield f"{stem}.o_norm.weight", spec((dim,), NORM)
    yield f"{stem}.A_log", spec((heads,), uniform(-0.7, 0.7), torch.float32)
    yield f"{stem}.dt_bias", spec((heads * dim,), uniform(-4.0, 0.0), torch.float32)


def dsa_tensors(text, stem):
    hidden, q_lora, kv_lora = text["hidden_size"], text["q_lora_rank"], text["kv_lora_rank"]
    heads, dim = text["num_attention_heads"], text["qk_head_dim"]
    yield f"{stem}.q_a_proj.weight", spec((q_lora, hidden), linear(1.0), fp8=True)
    yield f"{stem}.q_a_layernorm.weight", spec((q_lora,), NORM)
    # Queries at 2 sharpen the attention: near-uniform scores would hide a wrong selection.
    yield f"{stem}.q_b_proj.weight", spec((heads * dim, q_lora), linear(2.0), fp8=True)
    yield f"{stem}.kv_a_proj_with_mqa.weight", spec((kv_lora, hidden), linear(1.0), fp8=True)
    yield f"{stem}.kv_a_layernorm.weight", spec((kv_lora,), NORM)
    yield f"{stem}.kv_b_proj.weight", spec((heads * 2 * dim, kv_lora), linear(1.0))
    yield f"{stem}.o_proj.weight", spec((hidden, heads * dim), linear(1.5), fp8=True)
    yield from indexer_tensors(text, f"{stem}.indexer")


def indexer_tensors(text, stem):
    hidden, heads, dim = text["hidden_size"], text["index_n_heads"], text["index_head_dim"]
    yield f"{stem}.wq_b.weight", spec((heads * dim, text["q_lora_rank"]), linear(1.0))
    yield f"{stem}.wk.weight", spec((dim, hidden), linear(1.0))
    yield f"{stem}.weights_proj.weight", spec((heads, hidden), linear(1.0))
    yield f"{stem}.k_norm.weight", spec((dim,), NORM)
    yield f"{stem}.k_norm.bias", spec((dim,), normal(0.2))
    yield f"{stem}.index_kpool_compress_ape", spec((text["index_kpool"], dim), normal(1.0))
    yield f"{stem}.index_kpool_compress_gate", spec((dim, hidden), linear(1.0))


def hc_tensors(text, stem):
    mult = text["hc_mult"]
    rows = (2 + mult) * mult
    for side in ("attn", "ffn"):
        yield f"{stem}.hc_{side}_fn", spec((rows, mult * text["hidden_size"]), linear(1.0))
        # At 0.5 the mixing matrix is doubly stochastic long before iteration 20, and the order of the two
        # normalisations cannot be seen.
        yield f"{stem}.hc_{side}_base", spec((rows,), normal(2.0), torch.float32)
        yield f"{stem}.hc_{side}_scale", spec((3,), uniform(0.5, 1.5), torch.float32)


def layer_tensors(text, layer):
    stem, hidden = f"{ROOT}.layers.{layer}", text["hidden_size"]
    yield f"{stem}.input_layernorm.weight", spec((hidden,), NORM)
    yield f"{stem}.post_attention_layernorm.weight", spec((hidden,), NORM)
    yield from hc_tensors(text, stem)
    family = kda_tensors if text["layer_types"][layer] == KDA else dsa_tensors
    yield from family(text, f"{stem}.self_attn")
    yield from ffn_tensors(text, f"{stem}.mlp", text["mlp_layer_types"][layer] == "sparse")


def tensors(text):
    hidden = text["hidden_size"]
    out = {
        "lm_head.weight": spec((text["vocab_size"], hidden), linear(2.0)),
        f"{ROOT}.embed_tokens.weight": spec((text["vocab_size"], hidden), normal(0.03)),  # small, so that the RMSNorm epsilon counts
        f"{ROOT}.norm.weight": spec((hidden,), NORM),
    }
    for layer in range(text["num_hidden_layers"]):
        out.update(layer_tensors(text, layer))
    return out


def draw(salt, name, row):
    seed = int.from_bytes(hashlib.sha256(f"{salt}/{name}".encode()).digest()[:8], "little") >> 1
    return row["draw"](row["shape"], torch.Generator().manual_seed(seed))


def fp8_packer(quantization_config):
    """The first party's own e4m3 packer: per-block `amax / 448`, scale and codes."""
    from transformers import FineGrainedFP8Config
    from transformers.integrations.finegrained_fp8 import Fp8Quantize

    config = FineGrainedFP8Config(weight_block_size=tuple(quantization_config["weight_block_size"]))
    return Fp8Quantize(types.SimpleNamespace(quantization_config=config))


def stored(salt, cfg):
    """Every stored tensor of one draw, as the checkpoint holds it."""
    quant = cfg.get("quantization_config")
    packer = fp8_packer(quant) if quant else None
    out = {}
    for name, row in tensors(cfg["text_config"]).items():
        value = draw(salt, name, row)
        if packer and row["fp8"]:
            assert not any(d % BLOCK for d in row["shape"]), f"{name}: {row['shape']} is not whole {BLOCK} blocks"
            out |= packer.convert({name: value})
        else:
            out[name] = value.to(row["dtype"]).contiguous()
    return out


def write_snapshot(variant, salt, out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = tiny_config(variant)
    state = stored(salt, cfg)
    save_file(state, out / SHARD, metadata={"format": "pt"})  # one key: the writer does not order them
    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in state.values())},
        "weight_map": dict.fromkeys(sorted(state), SHARD),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1) + "\n")
    return state
