#!/usr/bin/env python3
"""
First-party Qwen3.8-Flash-Next (`transformers==5.16.1` `Qwen4ExpForCausalLM`) CPU reference runner
with exact on-demand shard streaming for the 51.2 GB FP8 n-gram table and 120.8 GB FP8 MoE experts.

Every operator executes through transformers' own shipped `modeling_qwen4_exp.py` (sha256/16=77fec77d87f2a0eb)
and `Fp8Dequantize._dequantize_one` from `transformers.integrations.finegrained_fp8`.
No transliteration, no `fla`/`kernels`/`causal_conv1d`, no GPU.

Memory footprint:
- Resident dense/norm/embed/lm_head/shared_expert weights: ~9.9 GB bf16
- On-demand hit MoE experts (dequantized per layer per step, discarded after layer): ~50-200 MB
- On-demand hit n-gram embedding rows (gathered from 128 shards, scaled by weight_scale): <1 MB
Total RSS stays well under 20 GB on this 124 GiB box.
"""
import argparse, hashlib, importlib.util, inspect, json, math, os, resource, sys, time
import torch
import torch.nn as nn
from safetensors import safe_open
import transformers
from transformers import AutoTokenizer, Qwen4ExpConfig, Qwen4ExpForCausalLM
from transformers.models.qwen4_exp import modeling_qwen4_exp, configuration_qwen4_exp
from transformers.integrations.finegrained_fp8 import Fp8Dequantize

EXPECTED_MODELING_SHA = "77fec77d87f2a0eb"
EXPECTED_CONFIG_MOD_SHA = "26b47995740e3bc5"
EXPECTED_REAL_CONFIG_SHA = "c22eb0a053eed62e"
NGRAM_SHARD_ROWS = 2500012
NGRAM_NUM_SHARDS = 128


def preflight(ckpt_dir: str) -> dict:
    for pkg in ("fla", "kernels", "causal_conv1d"):
        if importlib.util.find_spec(pkg) is not None:
            raise RuntimeError(f"Forbidden package installed: {pkg}")
    m_sha = hashlib.sha256(open(inspect.getsourcefile(modeling_qwen4_exp), "rb").read()).hexdigest()[:16]
    c_sha = hashlib.sha256(open(inspect.getsourcefile(configuration_qwen4_exp), "rb").read()).hexdigest()[:16]
    cfg_sha = hashlib.sha256(open(os.path.join(ckpt_dir, "config.json"), "rb").read()).hexdigest()[:16]
    assert m_sha == EXPECTED_MODELING_SHA, f"modeling_qwen4_exp sha {m_sha} != {EXPECTED_MODELING_SHA}"
    assert c_sha == EXPECTED_CONFIG_MOD_SHA, f"configuration_qwen4_exp sha {c_sha} != {EXPECTED_CONFIG_MOD_SHA}"
    assert cfg_sha == EXPECTED_REAL_CONFIG_SHA, f"config.json sha {cfg_sha} != {EXPECTED_REAL_CONFIG_SHA}"
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "modeling_qwen4_exp_sha256_16": m_sha,
        "configuration_qwen4_exp_sha256_16": c_sha,
        "real_config_sha256_16": cfg_sha,
        "forbidden_absent": ["fla", "kernels", "causal_conv1d"],
    }


class ShardStore:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))
        self.weight_map = idx["weight_map"]
        self._handles = {}
        self._dequant = Fp8Dequantize(None)

    def handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            h = safe_open(os.path.join(self.ckpt_dir, shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def tensor(self, key: str) -> torch.Tensor:
        return self.handle(self.weight_map[key]).get_tensor(key)

    def slice_handle(self, key: str):
        return self.handle(self.weight_map[key]).get_slice(key)

    def dequant_fp8(self, q: torch.Tensor, s: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
        return self._dequant._dequantize_one(q, s, output_dtype=out_dtype)


class DiskBackedNGramEmbedding(nn.Module):
    """Exact replacement for `nn.Embedding(320001536, 160)` backed by the 128 FP8 shards on disk."""
    def __init__(self, store: ShardStore, prefix: str, out_dtype=torch.bfloat16):
        super().__init__()
        self.store = store
        self.prefix = prefix
        self.out_dtype = out_dtype
        self.weight_scale = store.tensor(f"{prefix}.weight_scale").to(torch.float32)
        # Provide a tiny dummy weight attribute so `.weight.device` in Qwen4ExpTextNGramEmbedding.forward works.
        self.register_buffer("weight", torch.empty(0, dtype=out_dtype), persistent=False)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1).tolist()
        out = torch.empty((len(flat), 160), dtype=self.out_dtype)
        # Group by shard to minimize slice lookups
        by_shard = {}
        for pos, row_idx in enumerate(flat):
            shard_id = row_idx // NGRAM_SHARD_ROWS
            local_row = row_idx - shard_id * NGRAM_SHARD_ROWS
            by_shard.setdefault(shard_id, []).append((pos, local_row))
        scale = self.weight_scale
        for shard_id, items in by_shard.items():
            key = f"{self.prefix}.shard_{shard_id}.weight"
            sl = self.store.slice_handle(key)
            for pos, local_row in items:
                raw = sl[local_row : local_row + 1, :].squeeze(0)
                out[pos] = (raw.to(torch.float32) * scale).to(self.out_dtype)
        return out.reshape(*indices.shape, 160)


class DiskBackedExperts(nn.Module):
    """Exact `Qwen4ExpTextExperts` forward, streaming only `expert_hit` from disk and dequantizing via `Fp8Dequantize`."""
    def __init__(self, store: ShardStore, layer_idx: int, config, act_fn, out_dtype=torch.bfloat16):
        super().__init__()
        self.store = store
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = act_fn
        self.out_dtype = out_dtype
        self.prefix = f"model.language_model.layers.{layer_idx}.mlp.experts"
        self.experts_loaded_count = 0

    def _load_expert(self, eidx: int):
        p = f"{self.prefix}.{eidx}"
        g_w = self.store.dequant_fp8(
            self.store.tensor(f"{p}.gate_proj.weight"),
            self.store.tensor(f"{p}.gate_proj.weight_scale_inv"),
            out_dtype=self.out_dtype,
        )
        u_w = self.store.dequant_fp8(
            self.store.tensor(f"{p}.up_proj.weight"),
            self.store.tensor(f"{p}.up_proj.weight_scale_inv"),
            out_dtype=self.out_dtype,
        )
        d_w = self.store.dequant_fp8(
            self.store.tensor(f"{p}.down_proj.weight"),
            self.store.tensor(f"{p}.down_proj.weight_scale_inv"),
            out_dtype=self.out_dtype,
        )
        gate_up = torch.cat([g_w, u_w], dim=0)
        self.experts_loaded_count += 1
        return gate_up, d_w

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            eidx = int(expert_idx[0].item())
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            current_state = hidden_states[token_idx]
            gate_up_w, down_w = self._load_expert(eidx)
            gate, up = nn.functional.linear(current_state, gate_up_w).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = nn.functional.linear(current_hidden_states, down_w)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def load_streaming_model(ckpt_dir: str, dtype=torch.bfloat16):
    t0 = time.time()
    store = ShardStore(ckpt_dir)
    raw_cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    text_cfg = Qwen4ExpConfig(**raw_cfg).text_config
    text_cfg._attn_implementation = "eager"
    text_cfg._experts_implementation = "eager"

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(text_cfg)

    # Force eager attention & experts on every module
    model.config._attn_implementation = "eager"
    model.config._experts_implementation = "eager"

    # Materialize rotary_emb on CPU cleanly (it has no checkpoint weights)
    model.model.rotary_emb = modeling_qwen4_exp.Qwen4ExpTextRotaryEmbedding(text_cfg)

    # Replace the 128-shard ngram embedding and the 48x512 MoE experts with disk-backed wrappers
    ple_emb = model.model.layers[1].ple.ple_embedding
    ple_emb.ngram_embedding = DiskBackedNGramEmbedding(
        store,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        out_dtype=dtype,
    )
    for layer_idx in range(text_cfg.num_hidden_layers):
        old_exp = model.model.layers[layer_idx].mlp.experts
        model.model.layers[layer_idx].mlp.experts = DiskBackedExperts(
            store, layer_idx, text_cfg, old_exp.act_fn, out_dtype=dtype
        )

    # Load all remaining parameters and buffers from checkpoint into CPU RAM
    loaded_params = 0
    loaded_bytes = 0
    missing = []
    for name, param in list(model.named_parameters()):
        if not param.is_meta:
            continue
        ckpt_key = name if name == "lm_head.weight" else "model.language_model." + name[len("model."):]
        if not store.has(ckpt_key):
            missing.append((name, ckpt_key))
            continue
        t = store.tensor(ckpt_key)
        scale_key = ckpt_key + "_scale_inv"
        if store.has(scale_key):
            t = store.dequant_fp8(t, store.tensor(scale_key), out_dtype=dtype)
        else:
            # Keep float32 for A_log / dt_bias / norms if checkpoint stores fp32, else bf16
            if t.dtype not in (torch.float32, torch.bfloat16):
                t = t.to(dtype)
        mod_name, _, attr = name.rpartition(".")
        mod = model.get_submodule(mod_name) if mod_name else model
        setattr(mod, attr, nn.Parameter(t, requires_grad=False))
        loaded_params += 1
        loaded_bytes += t.numel() * t.element_size()

    # Load persistent buffers that are still on meta (e.g. ple_embedding buffers, rotary_emb.inv_freq)
    for name, buf in list(model.named_buffers()):
        if not buf.is_meta:
            continue
        ckpt_key = "model.language_model." + name[len("model."):] if name.startswith("model.") else name
        mod_name, _, attr = name.rpartition(".")
        mod = model.get_submodule(mod_name) if mod_name else model
        if store.has(ckpt_key):
            t = store.tensor(ckpt_key)
            mod.register_buffer(attr, t)
        elif name == "model.rotary_emb.inv_freq":
            # Recompute exact inv_freq on CPU via rotary_emb's own init
            re = modeling_qwen4_exp.Qwen4ExpTextRotaryEmbedding(text_cfg, device="cpu")
            mod.register_buffer(attr, re.inv_freq)
            mod.attention_scaling = re.attention_scaling
        else:
            missing.append((name, ckpt_key))

    if missing:
        raise RuntimeError(f"Missing parameters/buffers: {missing[:10]} (total {len(missing)})")

    # Verify zero meta tensors remain
    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    if meta_left:
        raise RuntimeError(f"Meta tensors remaining: {meta_left[:10]}")

    model.eval()
    elapsed = time.time() - t0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"LOADED model in {elapsed:.1f}s: {loaded_params} resident tensors, {loaded_bytes/1e9:.2f} GB, maxRSS={rss_gb:.2f} GiB", flush=True)
    return model, store


@torch.no_grad()
def run_teacher_forced(model, token_ids: list[int]):
    t0 = time.time()
    inp = torch.tensor([token_ids], dtype=torch.long)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0].float()  # [seq_len, vocab]
    # Standard next-token teacher-forced predictions: position i predicts token i+1
    greedy_next = logits.argmax(dim=-1).tolist()
    # Compute per-position NLL for positions 0..seq_len-2 predicting token_ids[1..]
    log_probs = torch.log_softmax(logits[:-1], dim=-1)
    targets = torch.tensor(token_ids[1:], dtype=torch.long)
    nlls = (-log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)).tolist()
    mean_nll = sum(nlls) / len(nlls)
    elapsed = time.time() - t0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "input_ids": token_ids,
        "greedy_next_ids": greedy_next,
        "nlls": nlls,
        "mean_nll": mean_nll,
        "ppl": math.exp(mean_nll),
        "elapsed_s": elapsed,
        "max_rss_gib": rss_gb,
    }


@torch.no_grad()
def run_greedy_decode(model, prompt_ids: list[int], ngen: int):
    t0 = time.time()
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    out = model(input_ids=inp, use_cache=True)
    past = out.past_key_values
    next_id = int(out.logits[0, -1].float().argmax().item())
    gen_ids = [next_id]
    print(f"  prefill ({len(prompt_ids)} tok) -> id[0]={next_id} ({time.time()-t0:.1f}s)", flush=True)
    for step in range(1, ngen):
        ts = time.time()
        inp_step = torch.tensor([[next_id]], dtype=torch.long)
        out = model(input_ids=inp_step, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_id = int(out.logits[0, -1].float().argmax().item())
        gen_ids.append(next_id)
        if step < 4 or (step + 1) % 8 == 0 or step == ngen - 1:
            print(f"  step {step}/{ngen-1} -> id={next_id} ({time.time()-ts:.1f}s, total {time.time()-t0:.1f}s)", flush=True)
    elapsed = time.time() - t0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "prompt_ids": prompt_ids,
        "generated_ids": gen_ids,
        "elapsed_s": elapsed,
        "max_rss_gib": rss_gb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["tf64", "bench32", "both"], required=True)
    ap.add_argument("--corpus", default="tests/ppl-corpus.txt")
    ap.add_argument("--tf-len", type=int, default=64)
    ap.add_argument("--bench-prompt", default="The sky is blue because")
    ap.add_argument("--bench-ngen", type=int, default=32)
    ap.add_argument("--bench-repeat", type=int, default=1)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 16)
    pf = preflight(args.ckpt)
    print("PREFLIGHT:", json.dumps(pf), flush=True)

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model, store = load_streaming_model(args.ckpt, dtype=torch.bfloat16)

    result = {"preflight": pf, "ckpt": args.ckpt, "args": vars(args)}

    if args.mode in ("tf64", "both"):
        corpus_text = open(args.corpus, "r", encoding="utf-8").read()
        all_ids = tok.encode(corpus_text, add_special_tokens=False)
        window_ids = all_ids[: args.tf_len]
        print(f"Running teacher-forced window: len={len(window_ids)} from {args.corpus}", flush=True)
        tf_res = run_teacher_forced(model, window_ids)
        tf_res["corpus"] = args.corpus
        tf_res["decoded_input"] = tok.decode(window_ids)
        print(f"TF64 DONE in {tf_res['elapsed_s']:.1f}s: mean_nll={tf_res['mean_nll']:.6f} ppl={tf_res['ppl']:.4f}", flush=True)
        result["tf64"] = tf_res

    if args.mode in ("bench32", "both"):
        # Frame prompt with Qwen's own chat template (enable_thinking=False, matching rivoli bench convention)
        framed = tok.apply_chat_template(
            [{"role": "user", "content": args.bench_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tok.encode(framed, add_special_tokens=False)
        print(f"Running bench32: prompt={args.bench_prompt!r}, framed_len={len(prompt_ids)}, ngen={args.bench_ngen}, repeats={args.bench_repeat}", flush=True)
        runs = []
        for r in range(args.bench_repeat):
            print(f"=== bench32 run {r+1}/{args.bench_repeat} ===", flush=True)
            res = run_greedy_decode(model, prompt_ids, args.bench_ngen)
            res["decoded_generated"] = tok.decode(res["generated_ids"])
            runs.append(res)
            print(f"RUN {r+1} DONE in {res['elapsed_s']:.1f}s: ids={res['generated_ids'][:8]}... text={res['decoded_generated']!r}", flush=True)
        result["bench32"] = {
            "prompt": args.bench_prompt,
            "framed_text": framed,
            "enable_thinking": False,
            "prompt_ids": prompt_ids,
            "runs": runs,
            "a_vs_a_identical": (len(runs) >= 2 and runs[0]["generated_ids"] == runs[1]["generated_ids"]),
        }

    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
