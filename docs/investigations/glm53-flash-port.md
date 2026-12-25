---
status: live
scope: glm
verdict: DECODES AND SERVES, NOT YET SCORED AGAINST A FULL-SIZE REFERENCE. GLM-5.3-Flash (HF glm5_next, zai-org/GLM-5.3-Flash @ 46a050bec13002ad29ee795c16e61cf4fa3c4a9c, 45 text layers = 34 Kimi-delta linear + 11 indexed sparse latent attention without RoPE, 4-stream hyper-connected residual, 288 experts top-8, block-128 FP8) runs from its upstream snapshot in place, 283.59 GiB of experts streamed over 14.27 GiB resident. Every sublayer is scored on the device against a first-party tiny-model anchor; the full model has no first-party ids or NLLs yet, because that needs the ROCm Python environment rebuilt, so tests/smoke-glm53.sh is red at its reference cell by design. First decode 3.43 tok/s at 90 GiB over 48 tokens. Owed: the first-party W8A8 reference and the parity gate, the 1M gate, drafting with the checkpoint's own extra layer. The expert weights code to 80.2% at order 0, and the lossless compressed pool is the first speed work.
---

# GLM-5.3-Flash (`glm5_next`): the port record

The procedure is the one `qwen4-35b-a3b-port.md` records: pins, first-party anchor with its defect matrix, kernels scored
one by one, the snapshot opened in place, the doors, the gates, then speed. This file says what is this model's own, what
was decided, and what is measured. Identity, tensor families and the shard headers are vendored in
`docs/measurement/glm53-flash-reference/`; red proofs are §44 of `docs/measurement/gate-red-proofs.md`.

## 1. The model

| | |
|---|---|
| layers | 45 text, plus layer 45, the draft layer (1,760 tensors, loaded only with `--mtp`; corrected 2026-12-25, it was never loaded before). The vision tower's 347 tensors are excluded |
| linear attention | 34 layers, 64 heads x 128, short convolution of 4, a learned decay per head and channel |
| sparse attention | 11 layers (3, 7, ... 43): 64 heads x 256 over a 512-wide latent, no position encoding at all. Its indexer pools keys by 4 with a learned gate and keeps the best 512 groups and the unfinished group |
| residual | 4 streams, mixed by a 20-step Sinkhorn matrix around every sublayer, averaged at the end |
| feed-forward | layers 0 to 2 dense; 3 to 44 a mixture of 288 experts, 8 chosen, and one shared. Sigmoid router whose bias counts in the choice only; weights normalised, times 2.5; SwiGLU clamped at 10 |
| weights | FP8 e4m3, one f32 scale a 128x128 block. An expert is 25,174,016 bytes in its slot; 12,096 of them |
| activations | first-party W8A8 (fp32, amax/448 per row and 128-wide tile) on every FP8 matrix |
| chat | a reply always starts inside the think block, and the template has no way to turn thinking off |

## 2. Decisions

- **No converter.** The routed experts are read from the Hugging Face shards, two reads each, as DeepSeek V4.1's are.
  One of layer 45's, 197, lies across two shards and takes four (corrected 2026-12-25: it was refused).
- **`--expert-copy DIR` streams a packed copy** (`pack_snapshot`, one lossless record an expert, one read a miss). The
  pool keeps the records, so its slot is the largest aligned record and the partition counts those. A decode step
  multiplies straight from them; a wide pass unpacks each expert into one scratch slot before its tiles. Raw and packed
  give the same bits (`crates/engine/tests/glm53_moe.rs`) and the same ids (§4).
- **The sparse layers keep the 512-wide latent, not keys and values**: 1,024 bytes a token and layer, and the attention
  kernel takes the absorbed form. At 32k this state is 396 MiB with the index.
- **A pass is 1 to 2,048 consecutive tokens** for every operator, decode being the pass of one. A prompt is cut in passes,
  and each pass may stream nearly every expert again.
- **Every pick's output goes to its rank slot and one fold adds them in rank order**, so a token's bits do not depend on
  what the pool held (P4).
- **`--mtp` drafts one token a step with layer 45** (corrected 2026-12-25: it was refused until the layer was built). The
  trunk verifies the draft in a pass of two rows and rolls a rejected row back (§4). `--dspark` is still refused with the reason.

## 3. What scores it

| gate | state |
|---|---|
| `glm53_flash_anchor.rs`: first-party tiny model, bf16 and W8A8, defect matrix | green, deviceless |
| kernels, linear layer, sparse layer, mixture, snapshot: device suites | green 2026-12-25, witness CLEAN |
| chat encoder against the first party's template rendered in a sandbox | green, deviceless |
| the shared code against the other members: Qwen3.8, Qwen4 and V4.1 teacher-forced NLLs before and after | byte-identical on 773, 773 and 766 tokens (up to the kernels' commit) |
| `tests/glm53-longctx.sh`, `tests/determinism-glm53.sh`, `tests/smoke-glm53.sh` | §4 |
| `tests/glm53-mtp-lossless.sh`: `--mtp` ids equal to plain greedy, 5 prompts at 100 and 40 GiB | OWED: not yet run |
| full-size first-party W8A8 reference, parity gate | OWED: capture driver written and passing its CPU self-test; needs the ROCm Python environment |

## 4. Measured

All on rh-anine, 2026-12-25, `--ctx 4096` unless said otherwise, flocked, witness CLEAN on every arm (GTT 31 MiB before each).

**Raw against packed experts**, 160 tokens after a 23-token prompt, same binary, arms interleaved. The text is the same in
all eight arms:

| budget | experts | tok/s, two runs | slots | misses a token |
|---|---|---|---|---|
| 110 GiB | raw | 3.47, 3.43 | 3,982 | 79 |
| 110 GiB | packed | 3.91, 4.25 | 4,727 | 64 |
| 90 GiB | raw | 2.90, 2.91 | 3,129 | 107 |
| 90 GiB | packed | 3.74, 3.70 | 3,719 | 88 |

The 3.91 shared the machine with compiling agents. The copy is 81.5 to 82.3% of the raw bytes a layer,
and `pack_snapshot --verify` found all 12,096 experts byte-identical to the snapshot. The fused product reads as fast as the
raw one for the gate and up matrices (706 against 715 us for eight experts) and slower for down (452 against 324 us).

**Where a raw decode step goes** (rocprofv3, 110 GiB, 267 ms a token): about 130 ms of kernels, of which 54 ms are the
linear layers' bf16 products (9.3 GB at 171 to 189 GB/s) and 50 ms the experts' FP8, and about 130 ms waiting for reads.

**A long prompt.** 25,885 tokens in 876 s (29.5 tok/s) from the raw snapshot, then the planted number at 3.08 tok/s, 100 GiB.
A prefill of 1,503 tokens keeps the device busy for 47.7 of its 48.3 s: 25.9 s in the experts' FP8 products and 11.1 s in
the bf16 ones, both far below what the part can compute. Reads are not its limit.

**Drafting with layer 45** (`--mtp`, packed experts, 110 GiB, 160 tokens). Ids as without it in every arm:

| prompt | drafts a step | tok/s | accepted |
|---|---|---|---|
| code | none | 4.25 | |
| code | 1 | 5.12 | 92.7% |
| code | 2 | not witnessed clean | 87.8% |
| code | 3 | 5.54 | 79.4% |
| prose | none | 4.50 | |
| prose | 1 | 5.59 | 89.3% |
| prose | 2 | 5.51 | 74.8% |
| prose | 3 | 4.96 | 60.4% |

One draft is kept: deeper ones gain on code and lose on prose, because each further row brings experts of its own to read.
