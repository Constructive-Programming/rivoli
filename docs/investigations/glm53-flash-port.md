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
| layers | 45 text, plus layer 45, the draft layer (1,760 tensors, not loaded). The vision tower's 347 tensors are excluded |
| linear attention | 34 layers, 64 heads x 128, short convolution of 4, a learned decay per head and channel |
| sparse attention | 11 layers (3, 7, ... 43): 64 heads x 256 over a 512-wide latent, no position encoding at all. Its indexer pools keys by 4 with a learned gate and keeps the best 512 groups and the unfinished group |
| residual | 4 streams, mixed by a 20-step Sinkhorn matrix around every sublayer, averaged at the end |
| feed-forward | layers 0 to 2 dense; 3 to 44 a mixture of 288 experts, 8 chosen, and one shared. Sigmoid router whose bias counts in the choice only; weights normalised, times 2.5; SwiGLU clamped at 10 |
| weights | FP8 e4m3, one f32 scale a 128x128 block. An expert is 25,174,016 bytes in its slot; 12,096 of them |
| activations | first-party W8A8 (fp32, amax/448 per row and 128-wide tile) on every FP8 matrix |
| chat | a reply always starts inside the think block, and the template has no way to turn thinking off |

## 2. Decisions

- **No converter.** The routed experts are read from the Hugging Face shards, two reads each, as DeepSeek V4.1's are.
- **`--expert-copy DIR` streams a packed copy** (`pack_snapshot`, one lossless record an expert, one read a miss). The
  pool keeps the records, so its slot is the largest aligned record and the partition counts those. A decode step
  multiplies straight from them; a wide pass unpacks each expert into one scratch slot before its tiles. The device
  run that holds its bits to the raw pool's is owed (`crates/engine/tests/glm53_moe.rs`).
- **The sparse layers keep the 512-wide latent, not keys and values**: 1,024 bytes a token and layer, and the attention
  kernel takes the absorbed form. At 32k this state is 396 MiB with the index.
- **A pass is 1 to 2,048 consecutive tokens** for every operator, decode being the pass of one. A prompt is cut in passes,
  and each pass may stream nearly every expert again.
- **Every pick's output goes to its rank slot and one fold adds them in rank order**, so a token's bits do not depend on
  what the pool held (P4).
- **`--mtp` and `--dspark` are refused** with the reason until the draft layer is built.

## 3. What scores it

| gate | state |
|---|---|
| `glm53_flash_anchor.rs`: first-party tiny model, bf16 and W8A8, defect matrix | green, deviceless |
| kernels, linear layer, sparse layer, mixture, snapshot: device suites | green 2026-12-25, witness CLEAN |
| chat encoder against the first party's template rendered in a sandbox | green, deviceless |
| the shared code against the other members: Qwen3.8, Qwen4 and V4.1 teacher-forced NLLs before and after | byte-identical on 773, 773 and 766 tokens (up to the kernels' commit) |
| `tests/glm53-longctx.sh`, `tests/determinism-glm53.sh`, `tests/smoke-glm53.sh` | §4 |
| full-size first-party W8A8 reference, parity gate | OWED: capture driver written and passing its CPU self-test; needs the ROCm Python environment |

## 4. Measured
