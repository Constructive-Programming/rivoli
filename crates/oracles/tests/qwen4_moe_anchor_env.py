#!/usr/bin/env python3
"""**The Qwen4-MoE anchor's environment: version pins, thread pin, CPU-capability pin, and the
first-party reference modules behind them.** Every anchor module reaches `modeling_qwen4_moe` through `reference()`, so
nothing runs the reference before `preflight` has held the environment.

**Option B (section Q2, environment).** `kernels` is a hard requirement of transformers 5.27.0
(`Requires-Dist: kernels<0.20,>=0.19.1`) and is installed. Read, not run: its import sites are
guarded (`integrations/hub_kernels.py:110`, `modeling_utils.py:144` is TYPE_CHECKING-only, the
rest are function-local), so option A may well build; it is not proven here. The environment
assertions are `qwen4_moe_anchor_provenance.preflight` (`HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=NO`,
`fla` and `causal_conv1d` absent so the `use_kernel_func_from_hub_with_fallback` sites, MOD:135,
:155, :242, :384, take the pure-torch bodies); this module adds only the version pins, the
thread pin and the CPU-capability pin it lacks.

Every invocation therefore carries `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2` beside
`HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO`; torch and MKL read them once at start-up, so they cannot be
set from here.
"""

import os

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from qwen4_moe_anchor_provenance import preflight as environment_preflight  # noqa: E402
from redproof_lib import check  # noqa: E402

PINNED_TRANSFORMERS = "5.27.0"
PINNED_TORCH = "2.13.0+cpu"

# Captured bits depend on the CPU thread count: at (16, 16) threads most prefill and decode records
# of the taps capture differ from the pinned run, while under the pin the record hashes are
# identical at OMP_NUM_THREADS=1 and 16 (second taps review, receipts
# /var/cache/rivoli/scratch/qwen4-35b-work/review/ sha1.json, sha16.json, shactl.json; measured on
# an earlier record set, so the count is not restated). One intra-op and one inter-op thread,
# pinned by `preflight` before any model op.
THREADS = 1

# Captured bits also depend on the vector ISA ATen dispatches to: against this box's native AVX512,
# `ATEN_CPU_CAPABILITY=default` changes 5800 and `avx2` 5040 of the 6667 capture record hashes
# (third taps review, receipts /var/cache/rivoli/scratch/qwen4-35b-work/review/r3/isa_*.json).
# `default` is not an option: it moves the weight draws themselves, and so tiny's vendored digests
# (measured: `router_gap_min` and both `tensor_digest` values change); tiny's output is
# byte-identical under avx2 and avx512.
#
# The ATen pin does not reach MKL (this torch is built with BLAS_INFO=mkl), whose default path here
# is not its AVX2 path: `MKL_CBWR=COMPATIBLE` changes 603 and `MKL_CBWR=AVX2` 463 of the 723
# draw-1 prefill record hashes, `MKL_ENABLE_INSTRUCTIONS=AVX2` and `ONEDNN_MAX_CPU_ISA=AVX2` none
# (fourth taps review, receipts .../review/r4/). `MKL_CBWR=AVX2` is the pin: tiny's output stays
# byte-identical under it, digests included, while `COMPATIBLE` moves `router_gap_min` (measured).
# MKL's own thread variables are covered by the thread pin: `MKL_NUM_THREADS=16` with
# `MKL_DYNAMIC=TRUE` or `FALSE`, and `OMP_NUM_THREADS=16`, leave both draws' prefill and decode
# capture digests (`stages.capture_digest`) unchanged, measured.
#
# Measured repeatable on this box only (identical capture digests across runs); cross-box
# repeatability under these pins is unmeasured.
PINNED_ENV = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2"}
PINNED_CPU_CAPABILITY = "AVX2"


def pin_threads():
    """Pins torch to `THREADS` intra- and inter-op threads; returns the pair read back. Inter-op can
    be set once per process, before any inter-op work, so it is set only when it differs."""
    if torch.get_num_threads() != THREADS:
        torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != THREADS:
        torch.set_num_interop_threads(THREADS)
    pinned = (torch.get_num_threads(), torch.get_num_interop_threads())
    check(pinned == (THREADS, THREADS), f"torch threads {pinned}, want {THREADS}")
    return pinned


def cpu_capability():
    """`(the pinned variables as set, the capability torch dispatches)`: the capture identity."""
    return tuple(os.environ.get(k) for k in PINNED_ENV) + (torch.backends.cpu.get_cpu_capability(),)


def cpu_capability_fault():
    """None under the pin, else what is wrong with the CPU capability."""
    seen, want = cpu_capability(), (*PINNED_ENV.values(), PINNED_CPU_CAPABILITY)
    return None if seen == want else f"cpu capability ({', '.join(PINNED_ENV)}, dispatched) {seen}, pinned to {want}"


def preflight():
    """The shared environment assertions, plus the version, thread and CPU-capability pins they do
    not make."""
    pin_threads()
    fault = cpu_capability_fault()
    check(fault is None, f"{fault}: run with {' '.join(f'{k}={v}' for k, v in PINNED_ENV.items())}")
    report = environment_preflight()
    check(report["ok"], report["problems"])
    import transformers

    check(transformers.__version__ == PINNED_TRANSFORMERS, transformers.__version__)
    check(torch.__version__ == PINNED_TORCH, torch.__version__)


def reference():
    """`(configuration module, modeling module)` of the first party, after the preflight."""
    preflight()
    from transformers.models.qwen4_moe import configuration_qwen4_moe as cfg_mod
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mdl

    return cfg_mod, mdl


def reference_module():
    """The first-party modeling module, after the preflight."""
    return reference()[1]
