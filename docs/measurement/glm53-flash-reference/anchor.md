---
status: data
scope: glm
verdict: The GLM-5.3-Flash text-path anchor exists and reproduces byte for byte on CPU — transformers 5.26.0's own glm5_next at tiny widths with the real structure (KDA and DSA layers, dense then sparse, hyper-connections, pooled DSA index with tail). Three snapshot directories in upstream's layout and three goldens are vendored under crates/oracles/tests, with fp32 floors over four cells, 31 planted defects on two weight draws, and a tolerance per operator that has one. transformers issues 50347 and 50381 are absent in 5.26.0. An fp32 load of the FP8 checkpoint computes the KDA convolution in BF16 (1e-2, not 1e-6), so the anchor widens it. The W8A8 activation rule is NOT captured, since 5.26.0 has no CPU path for it, and MTP layer 45 is not captured, since 5.26.0 does not run it.
---

# The GLM-5.3-Flash CPU anchor

`crates/oracles/tests/glm53-flash-anchor.sh` regenerates and compares every file below.
`crates/oracles/tests/glm53_flash_anchor.rs` reads them on every `cargo test`, with no Python and no
device. No rivoli kernel is scored yet.

```bash
GLM53_ANCHOR_VENV=<venv> crates/oracles/tests/glm53-flash-anchor.sh <empty output directory>
```

## Reference stack

| what | pin |
|---|---|
| python | 3.12.13 |
| torch | 2.13.0+cpu, `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2` |
| transformers | 5.26.0; `modeling_glm5_next.py` sha256 `ae1346cc…7044`, recorded in each golden |
| accelerate | 1.16.0 |
| `kernels`, `fla`, `causal_conv1d`, `triton` | refused if importable |

With no `kernels` package the `use_kernel_*_from_hub` decorators keep the torch body. The driver reads
`is_new_implementation is False` out of each decorated function's closure, so this is asserted.

## Files

| cell | snapshot, golden | layers | use |
|---|---|---|---|
| `bf16-1` | all taps of layers 1 and 2, outputs of the rest | KDA, DSA, KDA, DSA | operator tests |
| `bf16-2` | decode taps of layers 1 and 2, outputs of all runs | same, another draw | second draw |
| `fp8-1` | all taps of `decode0`, outputs of all runs | KDA, DSA; FP8 linears as e4m3 + `weight_scale_inv` | the engine's FP8 path |
| `fp8-2` | not vendored, to stay near 3 MB | same, another draw | floors only; pinned by the table |

Snapshots are in `glm53-flash-tiny/<cell>/`: `config.json`, an index and one shard with upstream
names and dtypes. Goldens are `glm53-flash-anchor-<cell>.bin`, magic `RIVG5GLD`. The table is
`glm53-flash-anchor-tolerance.json`. The Rust test pins the table, the table pins the goldens, and
each golden pins its snapshot.

Runs: a prefill of 23 tokens (five closed groups against a budget of four, tail of three), six
one-token decode steps that close groups at 24 and 28, and the same prompt split as 13+10 and as
6+9+8. No split ends on a multiple of four.

The draws are not the model's own init, which leaves the choice bias, the pooling `ape` and the
hyper-connection base at zero. `dt_bias` differs per channel inside each head. The salts were searched
among 240 for selection margins of at least 4e-3, for a BF16 run that selects as the fp32 run does,
and for defects that all reach the logits.

## How an engine test loads a snapshot

`Safetensors::open_indexed` on the directory, and `serde_json::from_str::<Glm53Config>` on its
`config.json`. Not `Glm53Config::parse`: its pins rightly refuse tiny widths. The FP8 snapshot passes
`census::glm53::confront`, the check a real checkpoint gets; the BF16 ones have the same names and
shapes without the scales. Expected values are fp32 over dequantised weights. An engine that rounds
activations to BF16 lands 2e-2 to 3e-1 away, by operator; the table's `bf16` column is the first party's own distance.

## What 5.26.0 does with this checkpoint

| question | answer, as asserted by the driver |
|---|---|
| issue 50347, `f_a_proj`/`f_b_proj` made FP8 | absent: on the real config its quantizer plans 221 FP8 modules (experts of a layer counted once), exactly those the checkpoint stores a scale for |
| issue 50381, hyper-connection base and scale loaded as BF16 | absent: in a BF16 load every tensor stored F32 stays F32, bit-equal |
| `conv1d.weight` | listed as keep-in-fp32; F32 in the unquantised variant, BF16 in the FP8 one. The value is the stored one, but the convolution then runs in BF16 |

The last row made the first FP8 goldens wrong. Their fp32-against-fp64 distance was 1e-2 instead of
1e-6. The loader now widens every fp32 load, and the driver refuses any floor above 1e-4.

## Floors, defects, tolerances

A floor is the larger of two whole-model distances over draws, variants and runs: the fp32 run
against the same source at fp64, and a cached run against the one-shot run. Floors are 1.1e-6 to 8.8e-6.
Selections are identical in every comparison. A tolerance is ten floors where the weakest defect that
first moves the tap is at least 297 floors away (`common/tolerance.rs`). Families no defect targets
have a floor and no tolerance. All of it is in the JSON.

Each defect is an exact text replacement in the reference source. It must move its declared tap first
and leave every earlier tap bit-identical, on both draws. The selection defects must also move exactly
the declared token rows. Weakest signals: one sinkhorn iteration short, 5.4e-4 in `attn_hc.comb`; an
RMSNorm epsilon of 1e-6, 5.2e-3 in `attn.in`. `hc_mean_as_sum` is invisible in the logits, because
the final RMSNorm divides the factor out: only `hc_head` can show it. A gate clamped from below too
moves the logits by only 6e-5, so score `dense.gate` for it.

## Not captured

* **W8A8 activation quantisation.** 5.26.0 holds it only inside the Triton kernel
  `kernels-community/finegrained-fp8`. Without a GPU the FP8 loader switches itself to
  `dequantize=True`. A CPU stand-in would be a transliteration, not a reference.
* **MTP layer 45.** 5.26.0 ignores its tensors, so there is no first-party output for it.
* **Vision.**
