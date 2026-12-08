"""Generate the sequential first-party Qwen parity fixtures.

One input token per forward with ``use_cache=True``; the expert implementation is the
same BF16-dequantized eager loop as the original reference runner, explicitly declared in
each output header rather than presented as native-FP8 execution.
"""

import argparse, importlib.util, json, os, time, torch
from transformers import AutoTokenizer
from transformers.models.qwen4_exp import modeling_qwen4_exp

# Use the first-party Python bodies directly; the optional hub-kernel wrappers otherwise
# recompile a tiny recurrent operation for every decoder layer.
for name in (
    'torch_recurrent_gated_delta_rule',
    'torch_chunk_gated_delta_rule',
    'causal_conv1d_update',
    'causal_conv1d_fn',
):
    fn = getattr(modeling_qwen4_exp, name)
    setattr(modeling_qwen4_exp, name, fn.__wrapped__)

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', required=True)
parser.add_argument('--corpus', required=True)
parser.add_argument('--out-dir', required=True)
parser.add_argument('--name', default='qwen-reference-window-256')
parser.add_argument('--threads', type=int, default=1)
parser.add_argument('--runner', default=os.path.join(os.path.dirname(__file__), 'qwen_ref_runner.py'))
args = parser.parse_args()
threads = args.threads
torch.set_num_threads(threads)
spec = importlib.util.spec_from_file_location('qwen_ref_runner', args.runner)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
ckpt = args.ckpt
prompt_path = args.corpus
out_dir = args.out_dir
os.makedirs(out_dir, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(ckpt)
ids = tokenizer.encode(open(prompt_path, encoding='utf-8').read(), add_special_tokens=False)
# The gate feeds the corpus FILE to rivoli, which refuses a corpus past --ctx. A silent
# [:256] here let three fixtures be generated from the head of 468/496/472-token files
# (2026-12-04): the oracle scored 256 tokens while the gate's own run scored the whole
# file and died before position 0. The corpus must BE 256 tokens, never be cut to them.
assert len(ids) == 256, f'{prompt_path}: {len(ids)} tokens, want exactly 256 — truncate the corpus, never the token list'
print('PREFLIGHT', r.preflight(ckpt), flush=True)
model, store = r.load_streaming_model(ckpt, dtype=torch.bfloat16)
past = None
rows = []
started = time.time()
with torch.no_grad():
    for position, token in enumerate(ids):
        out = model(input_ids=torch.tensor([[token]], dtype=torch.long), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
        top = torch.topk(logits, 2)
        row = {
            'position': position,
            'argmax': int(logits.argmax().item()),
            'top2_ids': top.indices.tolist(),
            'top2_logits': top.values.tolist(),
            'margin': float(top.values[0] - top.values[1]),
        }
        if position + 1 < len(ids):
            nll = -torch.log_softmax(logits, dim=-1)[ids[position + 1]].item()
            row['nll'] = nll
        rows.append(row)
        if position % 16 == 0 or position == 255:
            print('SEQUENTIAL_POSITION', position, 'elapsed_s', time.time() - started, 'top', row, flush=True)

revision = '236dfdf285828023ca3bcd3f37366c58a3469b13'
provenance = [
    '# PROVENANCE sequential-first-party-v1',
    f'# model=Qwen/Qwen3.8-Flash-Next-FP8 rev={revision}',
    '# execution=sequential use_cache=True past_key_values, one input token per forward',
    '# expert_arithmetic=bf16-dequantized eager F.linear; no FP8 activation emulation',
    f'# torch={torch.__version__} transformers={r.transformers.__version__} threads={threads}',
    f'# modeling_sha256_16={r.EXPECTED_MODELING_SHA} config_sha256_16={r.EXPECTED_CONFIG_MOD_SHA}',
    f'# corpus={prompt_path} tokens=256',
    f'# generator=tests/qwen-reference/sequential_golden.py --ckpt <checkpoint> --corpus {prompt_path} --out-dir {out_dir} --name {args.name} --threads {threads}',
]
ids_lines = provenance + [str(row['argmax']) for row in rows]
with open(os.path.join(out_dir, f'{args.name}.ids'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(ids_lines) + '\n')
nll_lines = ['# rivoli-nll v1'] + provenance + [str(row['nll']) for row in rows[:-1]]
with open(os.path.join(out_dir, f'{args.name}.nll'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(nll_lines) + '\n')
top_lines = ['# rivoli-tf-top2 v1 tokens=255'] + provenance
for row in rows[:-1]:
    a, b = row['top2_ids']
    x, y = row['top2_logits']
    top_lines.append(f"{row['position']} {a} {x} {b} {y} {row['margin']}")
with open(os.path.join(out_dir, f'{args.name}.top2'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(top_lines) + '\n')
with open(os.path.join(out_dir, f'{args.name}.json'), 'w', encoding='utf-8') as f:
    json.dump({'provenance': provenance, 'rows': rows}, f, indent=2)
print('WROTE', out_dir, 'elapsed_s', time.time() - started, flush=True)
