"""CPU fixtures for test_w8a8_pathgate: the tiny model, the checkpoint header in the real layout, the Triton
caches, and one scenario run end to end through the real dispatch and the path gate.

Real first-party classes used on CPU: Qwen4MoeTextConfig, Qwen4MoeTextExperts, FineGrainedFP8Config, the real
`replace_with_fp8_linear` (FG:961-1039) building real `FP8Experts`, `FP8Embedding`, `use_experts_implementation`
(the operator build of FG:993-1008), and the real dispatch (MOE:779-781 -> FG:538-614 / 617-718 / 823-885) down
to the real `load_finegrained_fp8_kernel()` global lookup. The ONE stand-in is the handle's contents:
`_FINEGRAINED_FP8` holds a real `FineGrainedFP8` whose entries return zeros of the right shape, because the Hub
kernel may run only on the device. The stand-in tallies its own invocations, so the counters are held equal to
what the model really dispatched, not to themselves.
"""
import dataclasses, json, logging, os, shutil
import torch
from safetensors.torch import save_file
from transformers import FineGrainedFP8Config
from transformers.integrations import finegrained_fp8 as FG
from transformers.integrations.moe import use_experts_implementation
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts
from transformers.quantizers import quantizer_finegrained_fp8 as QZ
import w8a8_pathgate as G

W = "/var/cache/rivoli/scratch/qwen4-35b-w8a8"
REAL_CACHE = f"{W}/triton-cache-venv-t38"  # read as data only
TOKENS, TOP_K, FORWARDS, LAYERS = 3, 2, 2, 2
NGRAM = "ple.ngram_embedding.weight_scale"
GROUPED = "w8a8_block_dynamic_fp8_matmul_grouped_kernel"
CLEAN_FACTS = {"hip": "7.2.53211", "device_count": 1, "arch": "gfx1151", "capability": [11, 5]}  # O2 P0
# QZ:52-56's text at capability 8.0, emitted through the quantizer's own logger object (QZ:15)
DEQUANT_TEXT = ("FP8 quantized models is only supported on GPUs with compute capability >= 8.9 (e.g 4090/H100), "
                "actual = `8.0`. We will default to dequantizing the model to bf16. Feel free to use a different "
                "quantization method like bitsandbytes or torchao")
SPLIT = {"gate_up_proj": ("gate_proj.weight", "up_proj.weight"), "down_proj": ("down_proj.weight",),
         "gate_up_proj_scale_inv": ("gate_proj.weight_scale_inv", "up_proj.weight_scale_inv"),
         "down_proj_scale_inv": ("down_proj.weight_scale_inv",)}
STUB_CALLS = []


def stub_entry(a, b, *args, **kwargs):
    """Stand-in for a Hub entry: right shape, the caller's dtype, and an independent tally of invocations."""
    STUB_CALLS.append(1)
    return a.new_zeros(a.shape[0], b.shape[-2])


STUB_HANDLE = FG.FineGrainedFP8(matmul=stub_entry, batched_matmul=stub_entry, grouped_matmul=stub_entry)


@dataclasses.dataclass(frozen=True)
class Plant:
    dequantize: bool = False
    experts: bool = True
    extra_experts: bool = False  # one more experts module than num_hidden_layers (what an MTP tower would add)
    impl: str = G.IMPL
    tokens: int = TOKENS
    dtype: torch.dtype = torch.bfloat16
    stale: bool = False
    keep_installed: bool = False
    facts: dict = dataclasses.field(default_factory=dict)
    real_facts: bool = False
    use_kernels: bool = False
    mapping: dict = dataclasses.field(default_factory=dict)
    cache: str = "clean"
    allowed: frozenset = frozenset()
    warn: bool = False
    deaf: bool = False  # the quantizer's logger is disabled while the capture is open
    header_dtypes: dict = dataclasses.field(default_factory=dict)
    loaded_dtypes: dict = dataclasses.field(default_factory=dict)
    visual: bool = False  # the header carries a tower the loaded class does not build
    skip: tuple = ("mtp.",)  # header_census skip_prefixes: the checkpoint's MTP tower is never built
    index_extra: bool = False
    mutate: object = None  # model -> None, before the header is written
    after: object = None  # model -> None, after the run, before the gate
    extra: dict = None  # one extra handle call: entry, inside, block, weight, scale


# ---- the tiny model --------------------------------------------------------------------------------------


def tiny_config(impl):
    cfg = Qwen4MoeTextConfig(hidden_size=256, moe_intermediate_size=128, num_experts=4, num_experts_per_tok=TOP_K,
                             num_hidden_layers=LAYERS, hidden_act="silu")
    cfg._experts_implementation = impl
    return cfg


def _block(config, experts):
    block, block.mlp = torch.nn.Module(), torch.nn.Module()
    if experts:
        block.mlp.experts = Qwen4MoeTextExperts(config)
    return block


class TinyMoe(torch.nn.Module):
    """The module tree the gate reads: L routed layers, an n-gram table, three BF16 tensors, one I64 buffer."""

    def __init__(self, config, plant):
        super().__init__()
        self.config, self.use_kernels = config, plant.use_kernels
        self.layers = torch.nn.ModuleList(_block(config, plant.experts) for _ in range(config.num_hidden_layers))
        if plant.extra_experts:
            self.draft = torch.nn.ModuleList([_block(config, True)])
        self.ple = torch.nn.Module()
        self.ple.ngram_embedding = FG.FP8Embedding(16, 8)
        for name, n in (("norm_a", 1000), ("norm_b", 600), ("norm_c", 400)):
            setattr(self, name, torch.nn.Parameter(torch.ones(n, dtype=torch.bfloat16), requires_grad=False))
        self.register_buffer("offsets", torch.zeros(3, dtype=torch.long))

    def forward(self, hidden):
        n, e = hidden.shape[0], self.config.num_experts
        index = (torch.arange(n)[:, None] + torch.arange(TOP_K)) % e
        weights = torch.full((n, TOP_K), 1.0 / TOP_K)
        for block in self.layers:
            if hasattr(block.mlp, "experts"):
                hidden = hidden + block.mlp.experts(hidden, index, weights)
        return hidden


def _zero(module):
    for p in module.parameters():
        p.data = torch.zeros(p.shape, dtype=p.dtype)
    for name, b in module.named_buffers():
        module.get_buffer(name).data = torch.zeros(b.shape, dtype=b.dtype)
    return module


def build(plant):
    model = TinyMoe(tiny_config(plant.impl), plant)
    qc = FineGrainedFP8Config(dequantize=plant.dequantize)
    FG.replace_with_fp8_linear(model, quantization_config=qc)  # the quantizer's own call (QZ:129)
    model.config.quantization_config = qc  # postprocess_model (base.py:219)
    _zero(model.to_empty(device="cpu"))
    for _, m in G.experts_modules(model):
        if not isinstance(m, FG.FP8Experts):
            m.to(torch.bfloat16)  # what a dequantised load leaves
    for name, dtype in plant.loaded_dtypes.items():
        p = model.get_parameter(name)
        p.data = p.data.to(dtype)
    if plant.mutate:
        plant.mutate(model)
    return model


def operator_experts(count):
    """Standalone FP8Experts as FG:993-1008 builds them, for operator mode."""
    cfg, qc = tiny_config(G.IMPL), FineGrainedFP8Config()
    cls = use_experts_implementation(experts_class=FG.FP8Experts, experts_interface=FG.ALL_FP8_EXPERTS_FUNCTIONS)
    mods = tuple((f"operator.{i}.experts", _zero(cls(config=cfg, block_size=qc.weight_block_size,
                                                     activation_scheme=qc.activation_scheme)))
                 for i in range(count))
    return mods, qc


# ---- checkpoint header in the real layout (per-expert tensors, n-gram scale stored BF16, an unbuilt MTP) -----


def _split(name, t):
    prefix, _, leaf = name.rpartition(".")
    if leaf not in SPLIT or not prefix.endswith("experts"):
        return {name: t}
    parts = t.chunk(len(SPLIT[leaf]), dim=1)
    return {f"{prefix}.{e}.{s}": part[e].clone() for s, part in zip(SPLIT[leaf], parts) for e in range(t.shape[0])}


def _header_tensors(model, plant):
    tensors = {}
    for name, t in model.state_dict().items():
        tensors.update(_split(name, t))
    tensors[NGRAM] = tensors[NGRAM].to(torch.bfloat16)
    tensors.update({k: tensors[k].to(d) for k, d in plant.header_dtypes.items()})
    tensors["mtp.layers.0.mlp.experts.0.down_proj.weight"] = torch.zeros(256, 128).to(torch.float8_e4m3fn)
    if plant.visual:
        tensors["visual.patch_embed.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    return tensors


def write_header(model, plant, directory):
    tensors = _header_tensors(model, plant)
    os.makedirs(directory)
    save_file({k: v.contiguous() for k, v in tensors.items()}, f"{directory}/model.safetensors")
    if plant.index_extra:
        weight_map = {k: "model.safetensors" for k in list(tensors) + ["phantom.weight"]}
        with open(f"{directory}/model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump({"weight_map": weight_map}, f)
    return G.header_census(directory, plant.skip)


# ---- Triton caches: real metadata copied, or the real batched metadata with name/arch rewritten -------------


def _real_entry(kernel):
    return next(d for d in sorted(os.listdir(REAL_CACHE)) if os.path.exists(f"{REAL_CACHE}/{d}/{kernel}.json"))


def _op_copy(cache_dir, kernel):
    entry = _real_entry(kernel)
    os.makedirs(f"{cache_dir}/{entry}")
    for name in (f"{kernel}.json", f"__grp__{kernel}.json"):
        shutil.copy(f"{REAL_CACHE}/{entry}/{name}", f"{cache_dir}/{entry}/{name}")


def _op_meta(cache_dir, entry, stem, rewrite):
    with open(f"{REAL_CACHE}/{_real_entry(G.BATCHED_KERNEL)}/{G.BATCHED_KERNEL}.json", encoding="utf-8") as f:
        meta = json.load(f)
    meta["name"], meta["target"]["arch"] = rewrite["name"], rewrite["arch"]
    os.makedirs(f"{cache_dir}/{entry}", exist_ok=True)
    with open(f"{cache_dir}/{entry}/{stem}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _op_touch(cache_dir, entry, fname):
    os.makedirs(f"{cache_dir}/{entry}", exist_ok=True)
    open(f"{cache_dir}/{entry}/{fname}", "wb").close()


CACHE_OPS = {"copy": _op_copy, "meta": _op_meta, "touch": _op_touch}
ACT = G.ACT_QUANT_KERNEL
CACHES = {
    "clean": [("copy", G.BATCHED_KERNEL)],
    "clean_act": [("copy", G.BATCHED_KERNEL), ("meta", "act", ACT, {"name": ACT, "arch": "gfx1151"})],
    "empty": [],
    "grouped": [("copy", G.BATCHED_KERNEL), ("copy", GROUPED)],
    "lone_hsaco": [("copy", G.BATCHED_KERNEL), ("touch", "lone", f"{GROUPED}.hsaco")],
    "unknown_file": [("copy", G.BATCHED_KERNEL), ("touch", "notes", "notes.txt")],
    "wrong_arch": [("meta", "arch", G.BATCHED_KERNEL, {"name": G.BATCHED_KERNEL, "arch": "gfx1010"})],
    "name_mismatch": [("copy", G.BATCHED_KERNEL),
                      ("meta", "renamed", "renamed_kernel", {"name": G.BATCHED_KERNEL, "arch": "gfx1151"})],
    "act_only": [("meta", "act", ACT, {"name": ACT, "arch": "gfx1151"})],
    "dot": [("copy", G.BATCHED_KERNEL), ("copy", "dot_kernel")],
}


def make_caches(tmp):
    censuses = {"real": G.triton_cache_census(REAL_CACHE)}
    for label, ops in CACHES.items():
        cache_dir = f"{tmp}/cache-{label}"
        os.makedirs(cache_dir)
        for op, *args in ops:
            CACHE_OPS[op](cache_dir, *args)
        censuses[label] = G.triton_cache_census(cache_dir)
    return censuses


# ---- one run ---------------------------------------------------------------------------------------------


def _extra_call(model, spec):
    m = model.layers[0].mlp.experts
    w, s = m.gate_up_proj, m.gate_up_proj_scale_inv
    w = w.float().to(spec["weight"]) if spec.get("weight") else w
    s = s.to(spec["scale"]) if spec.get("scale") else s
    kw = {"block_size": spec.get("block", G.BLOCK)}
    if spec["entry"] == "grouped_matmul":
        kw.update(offsets=torch.tensor([2, 2, 2, 2], dtype=torch.int32), tokens_per_expert=torch.tensor([2, 0, 0, 0]))
    else:
        kw["expert_ids"] = torch.zeros(2, dtype=torch.long)
    getattr(FG.load_finegrained_fp8_kernel(), spec["entry"])(torch.zeros(2, w.shape[-1], dtype=torch.bfloat16),
                                                             w, s, **kw)


def _maybe_extra(model, plant, inside):
    if plant.extra and plant.extra["inside"] is inside:
        _extra_call(model, plant.extra)


def _forward(model, plant, counters):
    hidden = torch.zeros(plant.tokens, model.config.hidden_size, dtype=plant.dtype)
    for i in range(FORWARDS):
        counters.begin_forward()
        if plant.stale:
            FG._FINEGRAINED_FP8 = counters.original  # the model resolves a binding the counters do not hold
        with torch.no_grad():
            model(hidden)
        FG._FINEGRAINED_FP8 = counters.wrapper
        if i == 0:
            _maybe_extra(model, plant, True)
        counters.end_forward()
    _maybe_extra(model, plant, False)


def _counted_run(run, plant):
    logger = logging.getLogger(G.DEQUANT_LOGGER)
    with G.DequantCapture() as capture:
        logger.disabled = plant.deaf
        if plant.warn:
            QZ.logger.warning(DEQUANT_TEXT)
        counters = G.install_counters(FG)
        run(counters)
        if not plant.keep_installed:
            counters.uninstall()
    logger.disabled = False
    return counters, capture


def _evidence(plant, capture, caches, **kw):
    facts = G.device_facts() if plant.real_facts else dict(CLEAN_FACTS, **plant.facts)
    mapping = {G.KERNEL_KEY: FG, **plant.mapping}  # any loaded module object stands for the kernel module
    return G.Evidence(triton_cache=caches[plant.cache], dequant=capture, facts=facts, kernel_mapping=mapping,
                      allowed_extra_kernels=plant.allowed, **kw)


def _gate(plant, model, counters, evidence):
    try:
        verdict, observed = G.assert_w8a8_path(model, counters, evidence), set()
    except G.PathGateError as err:
        verdict, observed = err.verdict, set(err.failed)
    finally:
        if counters.installed:
            counters.uninstall()
    # the counters equal the entries the model really called, except where the binding is planted stale
    assert (len(counters.calls) == len(STUB_CALLS)) != plant.stale, (plant, len(counters.calls), len(STUB_CALLS))
    return observed, verdict, counters


def scenario(plant, caches, tmp):
    """Model mode. Returns (observed red set, verdict, counters)."""
    model = build(plant)
    header = write_header(model, plant, f"{tmp}/ckpt-{len(os.listdir(tmp))}")
    STUB_CALLS.clear()
    counters, capture = _counted_run(lambda c: _forward(model, plant, c), plant)
    if plant.after:
        plant.after(model)
    return _gate(plant, model, counters, _evidence(plant, capture, caches, header=header))


def _operator_forwards(mods, counters):
    hidden = torch.zeros(TOKENS, 256, dtype=torch.bfloat16)
    index = (torch.arange(TOKENS)[:, None] + torch.arange(TOP_K)) % 4
    for _ in range(FORWARDS):
        counters.begin_forward()
        with torch.no_grad():
            for _, m in mods:
                m(hidden, index, torch.full((TOKENS, TOP_K), 1.0 / TOP_K))
        counters.end_forward()


def operator_scenario(count, expected, caches):
    """Operator mode: `count` standalone FP8Experts, the caller expecting `expected` batched calls per forward."""
    mods, qc = operator_experts(count)
    plant = Plant()
    STUB_CALLS.clear()
    counters, capture = _counted_run(lambda c: _operator_forwards(mods, c), plant)
    op = G.Operator(experts=mods, quantization_config=qc, expected_batched=expected)
    return _gate(plant, None, counters, _evidence(plant, capture, caches, operator=op))
