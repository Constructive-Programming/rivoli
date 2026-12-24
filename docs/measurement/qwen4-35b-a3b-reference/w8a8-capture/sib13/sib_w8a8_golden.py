"""Sequential first-party goldens for Qwen3.8-Flash-Next with a selectable routed-expert arithmetic.

Execution is tests/qwen-reference/sequential_golden.py's: one token per forward, use_cache=True, torch bodies for GDN and
conv, the repo runner's streaming loader (hash-pinned, imported unmodified). Every operator except the routed experts runs
on the CPU in every arm, so two arms differ by the expert arithmetic alone.
  --arith bf16-eager  the old fixtures' arithmetic (the runner's DiskBackedExperts). CPU only: no kernel, no device.
  --arith w8a8        transformers' own FP8Experts/batched_mm over the pinned Hub kernel on the GPU, experts streamed.
  --dtype fp32        the same code with the model cast to fp32 (the low-noise reference of NOTES.md); not a checkpoint dtype.
Streaming: a forward holds one token and top_k distinct experts, so FP8Experts is built with num_experts = top_k, given
those experts' weights in slot order and ids 0..top_k-1. The kernel uses the id only as a pointer offset and for the
sentinel test (hub batched.py expert_setup), so the arithmetic is the full-table call's.

Resume: <out>/<name>.state.pt (cache, rows, fingerprint) is replaced atomically after every position. --positions A:B
continues from it; A > 0 needs a state that has reached A. Windows (--name) are independent and may run as separate
processes. The .ids/.nll/.top2/.json fixtures are written when position 255 is done; before that only <name>.partial.nll.
Exit: 0 done, 2 refused, other = crash (rerun the same command to resume).
"""
import argparse, copy, hashlib, importlib.util, json, os, resource, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
W8 = '/var/cache/rivoli/scratch/qwen4-35b-w8a8'
RUNNER = '/home/rhansen/orca/workspaces/rivoli/noddy/tests/qwen-reference/qwen_ref_runner.py'
PINS = {  # file -> sha256; checked before the file is imported
    RUNNER: 'e2d09b09903e3203b6128f70b4fb45380129c7e342102794491a109398b08338',
    f'{W8}/drivers/w8a8_golden.py': '739d51fb06bc1dbc50e7911d9dd5c6fe528923941cac464626b2e2d0d006409e',
    f'{W8}/drivers/w8a8_preflight.py': 'c0eb84fc2919bb3299fe0ea5d23cf63b3f20ace0ed2d3c32dcae19abee741ae3',
    f'{W8}/drivers/w8a8_pathgate.py': 'db3338f460f2160bdb80796efdf0902647386a502b492f312cda7410437ccb5f',
    f'{W8}/drivers/w8a8_draws.py': '34450aecbae3f8b6777f0296fdd19f7dccd13eb9d307cdb08ecae322c17d920f',
}
MODELING = {'5.16.1': '77fec77d87f2a0eb', '5.27.0': '9ed655aaff545e7d'}  # modeling_qwen4_exp.py sha256[:16]
CONFIG_MOD = {'5.16.1': '26b47995740e3bc5', '5.27.0': '162e5680285dd071'}
REVISION = '236dfdf285828023ca3bcd3f37366c58a3469b13'
N = 256
DEV = 'cuda'  # the self-test sets 'cpu'
ARITH = {
    'bf16-eager': 'bf16-dequantized eager F.linear; no FP8 activation emulation',
    'w8a8': 'first-party W8A8 on the GPU: transformers FP8Experts batched_mm over kernels-community/finegrained-fp8@3c8fcc86, '
            'dynamic e4m3 activations, fp32 amax/448 per row per 128 tile, SwiGLU and slot sum in the pipeline dtype',
}


def refuse(msg):
    print('REFUSED:', msg, flush=True)
    sys.exit(2)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_pinned(name, path):
    """Import a hash-checked file without registering it in sys.modules."""
    if sha(path) != PINS[path]:
        refuse(f'{path} differs from its pin')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class W8A8:
    """The pinned kernel behind transformers' own FP8Experts, plus the evidence that it is what ran."""

    def __init__(self, a, W, pins):
        self.a, self.W, self.pins = a, W, pins
        W.heavy_imports()
        self.G = W.G
        self.hub = W.Hub(a.kernel_dir, pins)
        self.cap = W.G.DequantCapture()
        self.cap.__enter__()
        from transformers import FineGrainedFP8Config
        self.qc = FineGrainedFP8Config()
        W.quantizer_environment(self.qc)
        self.recomp, self.seen, self.gate, self.calls = [], [], None, 0

    def build(self, text_cfg):
        import torch
        from transformers.integrations import finegrained_fp8 as FG
        from transformers.integrations.moe import use_experts_implementation
        cfg = copy.deepcopy(text_cfg)
        cfg.num_experts = text_cfg.num_experts_per_tok
        cfg._experts_implementation = 'batched_mm'
        cls = use_experts_implementation(experts_class=FG.FP8Experts, experts_interface=FG.ALL_FP8_EXPERTS_FUNCTIONS)
        m = cls(config=cfg, block_size=self.qc.weight_block_size, activation_scheme=self.qc.activation_scheme)
        on = [k for k in ('gate_softcap', 'swiglu_alpha', 'limit') if getattr(m, k) is not None]
        if on or m.has_bias or not m.has_gate or m.num_experts != cfg.num_experts or list(m.block_size) != [128, 128]:
            refuse(f'FP8Experts built off the expected shape: {on} bias {m.has_bias} gate {m.has_gate} E {m.num_experts}')
        self.module = m.eval()
        return self.module

    def recompose(self, x, ids, w, out):
        """Check 5r on the first call: the module's return equals the kernel entries composed by hand, byte for byte."""
        import torch
        m, k = self.module, ids.numel()
        entry = lambda t, wt, s: self.hub.batched(t, wt, s, expert_ids=ids.reshape(-1), block_size=[128, 128])
        up = entry(x.repeat_interleave(k, dim=0), m.gate_up_proj, m.gate_up_proj_scale_inv)
        down = entry(m._apply_gate(up), m.down_proj, m.down_proj_scale_inv)
        rec = (down * w.reshape(-1).to(down.dtype).unsqueeze(-1)).view(1, k, -1).sum(dim=1).to(x.dtype)
        same = rec.dtype == out.dtype and torch.equal(rec.contiguous().view(torch.uint8), out.contiguous().view(torch.uint8))
        self.recomp.append(('layer0/position0-of-process', same))
        p = m.gate_up_proj
        self.seen.append({'input': x.dtype, 'weight': p.dtype, 'weight_itemsize': p.element_size(),
                          'scale': m.gate_up_proj_scale_inv.dtype, 'output': out.dtype})

    def check(self):
        """Path gate and module census: after the first position (before any row is saved) and at the end."""
        self.cap.__exit__()
        W, G, a = self.W, self.G, self.a
        v = W.gate_verdict([('streamed.experts', self.module)], self.qc, self.cap, self.recomp, self.seen, self.hub, frozenset())
        self.cap.__enter__()
        waived = {'6r'} if a.dtype == 'fp32' else set()  # 6r wants bf16 input; the fp32 arm says so in its header
        red = {n for n, r in v.items() if r['ok'] is False} - waived
        if red or (waived and self.hub.identity_faults()):
            refuse(f'path gate red {sorted(red)} {self.hub.identity_faults()}')
        from importlib import metadata
        import sysconfig
        mods, p = dict(sys.modules), sysconfig.get_paths()
        td = mods.get('triton.backends.amd.driver')
        # w8a8_golden.runtime_census with one more root: this file's directory (that function admits only its own).
        roots = {'stdlib': sorted({p['stdlib'], p['platstdlib']}), 'site': sorted({p['purelib'], p['platlib'], HERE}),
                 'driver': f'{W8}/drivers', 'kernel': a.kernel_dir, 'cache': os.environ['TRITON_CACHE_DIR'], 'run': a.run_dir}
        fails, _ = W.census(mods, roots, self.pins, W.shim_facts(td, metadata.distribution('triton-rocm')) if td else None)
        fails += W.P.check_empty_cache(os.environ, W.P.HUB_CACHE_VARS)
        if fails:
            refuse('census: ' + '; '.join(fails))
        self.gate = W.statuses(v)
        print('PATH GATE GREEN', self.gate, 'waived', sorted(waived), 'expert forwards', self.calls, flush=True)


def streamed_experts(w8, store, layer):
    """nn.Module standing where Qwen4ExpTextExperts stood: CPU in, CPU out, W8A8 on the device between."""
    import torch

    class Streamed(torch.nn.Module):
        def tensors(self, eids, proj, suffix):
            names = [[f'model.language_model.layers.{layer}.mlp.experts.{e}.{p}.weight{suffix}' for p in proj] for e in eids]
            one = lambda ns: torch.cat([store.tensor(n) if suffix else store.tensor(n).view(torch.uint8) for n in ns], dim=0)
            t = torch.stack([one(ns) for ns in names]).to(DEV)
            return t.to(torch.float32) if suffix else t.view(torch.float8_e4m3fn)

        def forward(self, hidden, top_k_index, top_k_weights):
            m, eids = w8.module, top_k_index.reshape(-1).tolist()
            if hidden.shape[0] != 1 or len(eids) != m.num_experts or len(set(eids)) != len(eids):
                refuse(f'layer {layer}: want one token with {m.num_experts} distinct experts, got {tuple(top_k_index.shape)}')
            for attr, proj in (('gate_up_proj', ('gate_proj', 'up_proj')), ('down_proj', ('down_proj',))):
                getattr(m, attr).data = self.tensors(eids, proj, '')
                getattr(m, attr + '_scale_inv').data = self.tensors(eids, proj, '_scale_inv')
            ids = torch.arange(len(eids), device=DEV).reshape(1, -1)
            x, w = hidden.to(DEV), top_k_weights.to(DEV)
            out = m(x, ids, w)
            if not w8.recomp:
                w8.recompose(x, ids, w, out)
            w8.calls += 1
            return out.cpu()

    return Streamed()


def write_atomic(path, text):
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(path + '.tmp', path)


def write_fixtures(a, rows, prov):
    """sequential_golden.py's four files, byte layout unchanged."""
    base = os.path.join(a.out_dir, a.name)
    write_atomic(base + '.ids', '\n'.join(prov + [str(r['argmax']) for r in rows]) + '\n')
    write_atomic(base + '.nll', '\n'.join(['# rivoli-nll v1'] + prov + [str(r['nll']) for r in rows[:-1]]) + '\n')
    top = ['# rivoli-tf-top2 v1 tokens=255'] + prov
    for r in rows[:-1]:
        (i, j), (x, y) = r['top2_ids'], r['top2_logits']
        top.append(f"{r['position']} {i} {x} {j} {y} {r['margin']}")
    write_atomic(base + '.top2', '\n'.join(top) + '\n')
    write_atomic(base + '.json', json.dumps({'provenance': prov, 'rows': rows}, indent=2))
    print('WROTE', base + '.{ids,nll,top2,json}', flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arith', choices=sorted(ARITH), required=True)
    ap.add_argument('--dtype', choices=('bf16', 'fp32'), default='bf16')
    for k in ('--ckpt', '--corpus', '--out-dir', '--name'):
        ap.add_argument(k, required=True)
    ap.add_argument('--positions', default=f'0:{N}', help='A:B, half open')
    ap.add_argument('--threads', type=int, default=1, help='1 matches the old fixtures')
    ap.add_argument('--kernel-dir', help='w8a8 only, as are the next two')
    ap.add_argument('--list')
    ap.add_argument('--run-dir')
    a = ap.parse_args()
    a.lo, a.hi = (int(x) for x in a.positions.split(':'))
    if not 0 <= a.lo < a.hi <= N:
        refuse(f'--positions {a.positions}: want 0 <= A < B <= {N}')
    if a.arith == 'w8a8' and not (a.kernel_dir and a.list and a.run_dir):
        refuse('--arith w8a8 needs --kernel-dir, --list and --run-dir')
    return a


def main(a):
    w8 = W = pins = None
    if a.arith == 'w8a8':  # consent preflight before torch: kernel hashes, closed environment, empty caches
        for path, want in PINS.items():
            if sha(path) != want:
                refuse(f'{path} differs from its pin')
        sys.path.insert(0, f'{W8}/drivers')
        import w8a8_golden as W
        pins = W.static_preflight(a)
    import torch, transformers
    from transformers import AutoTokenizer
    from transformers.models.qwen4_exp import configuration_qwen4_exp, modeling_qwen4_exp as M
    torch.set_num_threads(a.threads)
    v = transformers.__version__
    got = sha(M.__file__)[:16], sha(configuration_qwen4_exp.__file__)[:16]
    if got != (MODELING.get(v), CONFIG_MOD.get(v)):
        refuse(f'transformers {v}: modeling/config sha {got} is not pinned')
    for name in ('torch_recurrent_gated_delta_rule', 'torch_chunk_gated_delta_rule', 'causal_conv1d_update', 'causal_conv1d_fn'):
        f = getattr(M, name)  # the first-party torch bodies, as sequential_golden.py does; with `kernels` installed the
        setattr(M, name, getattr(f, '__wrapped__', f))  # name is a kernels Func that runs that same body (see below)
    rivals = [m for m in ('fla', 'mamba_ssm', 'causal_conv1d') if importlib.util.find_spec(m)]
    if rivals:  # their absence is what makes the Func above take the torch body
        refuse(f'{rivals} installed: the torch bodies are not guaranteed')
    r = load_pinned('qwen_ref_runner', RUNNER)
    if sha(os.path.join(a.ckpt, 'config.json'))[:16] != r.EXPECTED_REAL_CONFIG_SHA:
        refuse('checkpoint config.json differs from its pin')
    ids = AutoTokenizer.from_pretrained(a.ckpt).encode(open(a.corpus, encoding='utf-8').read(), add_special_tokens=False)
    if len(ids) != N:
        refuse(f'{a.corpus}: {len(ids)} tokens, want exactly {N}')

    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, a.name)
    stamp = dict(arith=a.arith, dtype=a.dtype, threads=a.threads, corpus=sha(a.corpus), torch=torch.__version__,
                 transformers=v, script=sha(os.path.abspath(__file__)))
    rows, past = [], None
    if os.path.exists(base + '.state.pt'):
        st = torch.load(base + '.state.pt', weights_only=False)  # our own file: it holds a transformers Cache object
        if st['stamp'] != stamp:
            refuse(f"state belongs to another run: {st['stamp']} vs {stamp}")
        rows, past = st['rows'], st['cache']
    if len(rows) < a.lo:
        refuse(f'state holds {len(rows)} positions; --positions {a.positions} needs {a.lo}')
    todo = range(len(rows), a.hi)
    print(f'START {a.name} {a.arith} {a.dtype} positions {todo.start}:{a.hi}', stamp, flush=True)

    if todo:
        dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32}[a.dtype]
        model, store = r.load_streaming_model(a.ckpt, dtype=dtype)
        if a.dtype == 'fp32':
            model = model.to(torch.float32)
        if (model.config._attn_implementation, model.config._experts_implementation) != ('eager', 'eager'):
            refuse('the reference did not keep the eager implementations')
        if a.arith == 'w8a8':
            w8 = W8A8(a, W, pins)
            w8.build(model.config)
            for i, layer in enumerate(model.model.layers):
                layer.mlp.experts = streamed_experts(w8, store, i)
        with torch.no_grad():
            for p in todo:
                t0 = time.time()
                kw = {'cache' if v == '5.27.0' else 'past_key_values': past}
                out = model(input_ids=torch.tensor([[ids[p]]]), use_cache=True, **kw)
                past = out.cache if v == '5.27.0' else out.past_key_values
                logits = out.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    refuse(f'position {p}: non-finite logits')
                top = torch.topk(logits, 2)
                row = {'position': p, 'argmax': int(logits.argmax()), 'top2_ids': top.indices.tolist(),
                       'top2_logits': top.values.tolist(), 'margin': float(top.values[0] - top.values[1])}
                if p + 1 < N:
                    row['nll'] = -torch.log_softmax(logits, dim=-1)[ids[p + 1]].item()
                rows.append(row)
                if w8 and w8.gate is None:
                    w8.check()
                t1 = time.time()
                torch.save({'stamp': stamp, 'rows': rows, 'cache': past}, base + '.state.tmp')
                os.replace(base + '.state.tmp', base + '.state.pt')
                write_atomic(base + '.partial.nll', ''.join(f"{x['nll']}\n" for x in rows if 'nll' in x))
                print(f"POSITION {p} forward_s {t1 - t0:.2f} save_s {time.time() - t1:.2f} argmax {row['argmax']} "
                      f"nll {row.get('nll')} maxrss_gib {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}", flush=True)
        if w8:
            w8.check()
            print('GPU peak MiB', torch.cuda.max_memory_allocated() >> 20, flush=True)
    if len(rows) == N:
        prov = ['# PROVENANCE sequential-first-party-v1', f'# model=Qwen/Qwen3.8-Flash-Next-FP8 rev={REVISION}',
                '# execution=sequential use_cache=True past_key_values, one input token per forward',
                f'# expert_arithmetic={ARITH[a.arith]}',
                f'# pipeline_dtype={a.dtype} non_expert_ops=cpu',
                f'# torch={torch.__version__} transformers={v} threads={a.threads}',
                f'# modeling_sha256_16={got[0]} config_sha256_16={got[1]}',
                f'# corpus={os.path.basename(a.corpus)} sha256={stamp["corpus"]} tokens={N}',
                f'# generator=sib_w8a8_golden.py sha256={stamp["script"]}']
        write_fixtures(a, rows, prov)
    print('DONE', a.name, 'positions held', len(rows), flush=True)


if __name__ == '__main__':
    main(parse())
