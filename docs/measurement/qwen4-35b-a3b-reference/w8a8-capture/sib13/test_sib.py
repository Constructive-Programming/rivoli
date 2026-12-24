"""Deviceless self-test on a synthetic tiny checkpoint (venv-t38, CPU, through cpu.sh). No GPU, no Hub kernel: the W8A8
plumbing is driven with a stand-in batched matmul that dequantises, so it must land on the bf16-eager arm up to rounding.
  1. 0:12 in one process state == 0:5 then 5:12 (resume is bit-exact)   2. fixture files parse, headers honest
  3. a gap (A beyond the state) and a changed stamp are refused          4. streamed experts: ids, slots, scales are right"""
import json, os, shutil, sys, types
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from safetensors.torch import save_file
import sib_w8a8_golden as S
T = os.path.join(S.HERE, 'home', 'tiny'); shutil.rmtree(T, ignore_errors=True); os.makedirs(T + '/ckpt')
from transformers import Qwen4ExpConfig, Qwen4ExpForCausalLM, AutoTokenizer
from transformers.integrations import finegrained_fp8 as FG
S.N = 12; ROWS = 512
cfgd = dict(vocab_size=512, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    moe_intermediate_size=128, shared_expert_intermediate_size=64, num_experts=16, num_experts_per_tok=4, linear_num_key_heads=4,
    linear_num_value_heads=12, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=32,
    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=2048, indexer_compress_ratio=4, ple_embed_dim=2560,
    ple_layer_ids=[2], ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, split_ngram_parts=128,
    output_gate_type='sigmoid', eos_token_id=0, bos_token_id=0, full_attention_interval=4, partial_rotary_factor=0.25,
    max_position_embeddings=4096, rope_parameters=dict(rope_type='default', rope_theta=1e7, partial_rotary_factor=0.25,
    mrope_interleaved=True, mrope_section=[3, 3, 2]))
json.dump({'text_config': cfgd}, open(T + '/ckpt/config.json', 'w'))
cfg = Qwen4ExpConfig(text_config=cfgd).text_config
torch.manual_seed(0); m = Qwen4ExpForCausalLM(cfg)
sd, g = {}, torch.Generator().manual_seed(1)
e4 = lambda r, c: (torch.randn(r, c, generator=g) * 4).to(torch.float8_e4m3fn)
for k, v in m.state_dict().items():
    if '.mlp.experts.' in k or 'ngram_embedding.weight' in k: continue
    t = v.clone() if 'A_log' in k or not v.is_floating_point() else torch.randn(v.shape, generator=g) * (.05 if v.ndim < 2 else .5 / v.shape[-1] ** .5)
    sd[k if k == 'lm_head.weight' else 'model.language_model.' + k[6:]] = t.to(torch.bfloat16) if t.is_floating_point() else t
for l in range(4):
    for e in range(16):
        for p, (r, c) in dict(gate_proj=(128, 256), up_proj=(128, 256), down_proj=(256, 128)).items():
            q = f'model.language_model.layers.{l}.mlp.experts.{e}.{p}.weight'
            sd[q] = e4(r, c); sd[q + '_scale_inv'] = (torch.rand(r // 128, c // 128, generator=g) * .05 + .02).to(torch.bfloat16)
q = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'
rows = m.model.layers[1].ple.ple_embedding.ngram_embedding.weight.shape[0]
for s in range(rows // ROWS + 1): sd[q + f'shard_{s}.weight'] = e4(ROWS, 160)
sd[q + 'weight_scale'] = torch.tensor([.1], dtype=torch.bfloat16)
save_file(sd, T + '/ckpt/model.safetensors')
json.dump({'weight_map': {k: 'model.safetensors' for k in sd}}, open(T + '/ckpt/model.safetensors.index.json', 'w'))
open(T + '/c.txt', 'w').write('x')
AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: types.SimpleNamespace(encode=lambda *a, **k: [5, 9, 300, 17, 44, 5, 9, 101, 7, 8, 250, 33]))
real = S.load_pinned
def patched(*a):
    r = real(*a); r.EXPECTED_REAL_CONFIG_SHA = S.sha(T + '/ckpt/config.json')[:16]; r.NGRAM_SHARD_ROWS = ROWS; return r
S.load_pinned = patched
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
saved = {n: getattr(M, n) for n in ('torch_recurrent_gated_delta_rule', 'torch_chunk_gated_delta_rule', 'causal_conv1d_update', 'causal_conv1d_fn')}
def run(name, pos, arith='bf16-eager', dtype='bf16', threads=1):
    for n, f in saved.items(): setattr(M, n, f)
    lo, hi = map(int, pos.split(':'))
    S.main(types.SimpleNamespace(arith=arith, dtype=dtype, ckpt=T + '/ckpt', corpus=T + '/c.txt', out_dir=T + '/out', name=name,
        positions=pos, lo=lo, hi=hi, threads=threads, kernel_dir=None, list=None, run_dir=None))
    return torch.load(T + f'/out/{name}.state.pt', weights_only=False)
def refused(*a, **k):
    try: run(*a, **k)
    except SystemExit as e: return e.code == 2
    return False
one = run('one', '0:12'); run('two', '0:5'); two = run('two', '5:12')
assert one['rows'] == two['rows'] and len(one['rows']) == 12, 'resume moved a bit'
assert refused('three', '3:5') and refused('one', '0:12', threads=2)
nll = open(T + '/out/one.nll').read().splitlines()
assert nll[0] == '# rivoli-nll v1' and '# expert_arithmetic=' + S.ARITH['bf16-eager'] in nll and sum(x[0] != '#' for x in nll) == 11
import transformers
if transformers.__version__ == '5.16.1':
    shutil.rmtree(T); print('SELF-TEST GREEN (old stack: control arithmetic only)'); sys.exit(0)
# W8A8 plumbing with a stand-in for the kernel, no quantiser
def fake(A, B, Bs, expert_ids=None, block_size=None, output_dtype=None):
    w = B.to(torch.float32) * Bs.repeat_interleave(128, 1).repeat_interleave(128, 2)
    return torch.einsum('sk,snk->sn', A.float(), w[expert_ids]).to(output_dtype or A.dtype)
class Fake(S.W8A8):
    def __init__(self, a, W, pins):
        from transformers import FineGrainedFP8Config
        self.qc, self.hub, self.recomp, self.seen, self.gate, self.calls = FineGrainedFP8Config(), types.SimpleNamespace(batched=fake), [], [], None, 0
    def check(self): assert self.recomp and all(s for _, s in self.recomp), 'recomposition'; self.gate = 'fake'
S.W8A8, S.DEV = Fake, 'cpu'
FG._FINEGRAINED_FP8 = FG.FineGrainedFP8(matmul=None, batched_matmul=fake, grouped_matmul=None)
sys.modules['w8a8_golden'] = types.SimpleNamespace(static_preflight=lambda a: None)
torch.cuda.max_memory_allocated = lambda: 0
d = lambda x, y: max(abs(p['nll'] - q['nll']) for p, q in zip(x['rows'][:-1], y['rows'][:-1]))
f_ref, f_fake = run('f_ref', '0:12', dtype='fp32'), run('f_fake', '0:12', 'w8a8', 'fp32')
b_fake = run('b_fake', '0:12', 'w8a8')
print('fp32: stand-in vs eager', d(f_ref, f_fake), '| bf16: stand-in vs eager', d(one, b_fake), '| bf16 vs fp32 eager', d(one, f_ref))
assert d(f_ref, f_fake) < 1e-4, 'streamed experts are mis-wired'
assert S.ARITH['w8a8'] in open(T + '/out/b_fake.nll').read()
# plant: swapped slot order of the weights must be visible at the same threshold
orig = S.streamed_experts
def planted(w8, store, layer):
    mod = orig(w8, store, layer); t = mod.tensors
    mod.tensors = lambda eids, proj, suffix: t(eids[::-1], proj, suffix); return mod
S.streamed_experts = planted
p = d(f_ref, run('plant', '0:12', 'w8a8', 'fp32')); print('plant (experts reversed):', p)
assert p > 1e-3, 'plant did not redden'
shutil.rmtree(T); print('SELF-TEST GREEN')
