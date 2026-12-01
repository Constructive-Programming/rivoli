---
status: live
scope: engine
verdict: peonist-ai/halogen-flash-server (closed-source engine binary, EULA; read 2026-12-01 from its README, docs/, CHANGELOG and Hugging Face model cards — nothing reproduced on rh-anine) gets its headline 100 tok/s on Qwen3.8-Flash-Next from SPECULATIVE decoding over an all-resident 4.16-bpw checkpoint — serial greedy is about 41 tok/s, drafting (MTP head plus prompt lookup plus schema-forced tool-call drafts, about 2.5 tokens committed a round, byte-identical to serial at temperature 0) lifts the ten-prompt mean to 75 and code to 100 — and its non-resident path decodes at 6 tok/s, so it does not attempt rivoli's P1. It also serves Inkling-2-Mini at about 54 tok/s greedy WITH its draft head against rivoli's 29 tok/s serial, from the vendor's MTP head (which rivoli's converter drops), the vendor's NVFP4 experts kept verbatim (rivoli re-quantizes mxfp8 to fp4), int8 attention and an int6 lm_head (rivoli reads a 0.92 GB bf16 lm_head every token). Ranked levers for rivoli are MTP drafting with prompt lookup, a quantized lm_head under a paired-dNLL gate, and native NVFP4 experts.
---

# halogen-flash-server: what it does, and what rivoli can take from it

Read 2026-12-01 at the owner's request, as inspiration. **Nothing here was reproduced on
rh-anine**: every number below is halogen's own, from its published documents, and is
quoted with the conditions it was published under. The engine is a binary in a container
under an end-user licence (`LICENSE.md`, "halogen — End User License Agreement", Peonist,
LLC); the repository holds docs, tools and packaging, no engine source. Local copies of
everything read: `/var/cache/rivoli/scratch/halogen/` on rh-anine (README-adjacent docs,
`CHANGELOG.md`, `docs/*.md`, `hf-inkling-README.md`).

Sources: `https://github.com/peonist-ai/halogen-flash-server` (README, `docs/performance.md`,
`docs/precision.md`, `docs/QUANT.md`, `docs/quality.md`, `docs/configuration.md`,
`docs/troubleshooting.md`, `docs/host-setup.md`, `docs/gguf.md`, `docs/limits.md`,
`docs/inkling-preview.md`, `docs/flint-preview.md`, `docs/FLAGS.md`, `CHANGELOG.md`) and
`https://huggingface.co/peonist-ai/halogen-inkling-2-mini` (model card, file list).

## Where the 100 tok/s comes from

Qwen3.8-Flash-Next (125B parameters plus a 51B-parameter n-gram embedding table, 179.55B in
all), checkpoint v2 (62.1 GiB, 4.16 bits a weight: experts and trunk 4-bit, mixing layers
6-bit, draft head 8-bit; the n-gram table a separate 47.7 GiB FP8 file paged through the page
cache, not resident). Release 0.20.7, Ryzen AI Max+ 395 with 128 GB, about 85 W sustained
package power, greedy, thinking off (`docs/performance.md`):

| decode | tok/s |
|---|---|
| `bench` without drafting, ten prompt shapes, mean | 40.7–41.1 |
| `bench` with drafting, ten prompt shapes, mean | 74.6 |
| writing code | 100.2 |
| editing ~8,000 tokens of code | 121.4 |
| English prose | 70.2 |

The decode kernels moved little after 0.2.0 ("serial decode rows are 0.2.0's and have not
moved since"); the climb from about 45 to 75 tok/s mean is draft-side.

**The drafting, as published:**
- The model's own draft head (0.20.7 on, a separately trained 1.39 GiB `drafter-r2`). Greedy:
  up to seven tokens a round, the chain ending at the first token below 90% confidence
  (`HALOGEN_MTP_GATE_P`; +6.4% over a fixed two or three). Reading the model's four residual
  streams as the reference does and drafting two ahead took acceptance from 1.68 to 2.47
  tokens committed a round (+18%).
- Prompt lookup (`HALOGEN_PLD=3,3`): when the last three generated tokens occur earlier in the
  context, the three that followed are proposed. +13–15% on coding-agent turns, where about half
  the tokens are copies; within noise on prose.
- Under a strict tool schema, the forced text is proposed and checked in one step of up to
  eight rows (+15–20% on tool-call decode).
- The draft head scores a short candidate list instead of the full vocabulary (+9% on GGUF
  checkpoints, where it was missing).
- Drafting stops at the end of the turn (one-word answers 41 → 72 tok/s when fixed).
- Gate, every release: at temperature 0, output is byte-identical to serial greedy; sampled,
  the accept/reject rule keeps the distribution.
- With two to four conversations they draft for all and check every draft in one forward pass;
  with five or more, plain batching.

## Inkling-2-Mini: the direct comparison

halogen's `0.20.7-inkling-preview` serves Thinking Machines Lab's Inkling-2-Mini, the model
rivoli serves as `inkling-2-mini-fp8-f4-art`. From its model card (greedy, draft head on,
40,960-token context, four slots, one machine):

| | halogen | rivoli (release, 2026-12-01, `loom-hrx.md` Step A) |
|---|---|---|
| decode, greedy, short prompt | ~54 tok/s, draft head ON | 29.1 tok/s, no drafting |
| decode at 32k context | ~43–48 tok/s | not measured |
| draft head | the vendor's MTP head re-encoded at ~4.5 bpw (0.2 GiB) plus a 256 KiB vocabulary map (`inkling2-mini-mtp-vmap.bin`) | the artifact manifest carries the vendor's `mtp_config` (3 layers, `block_size` 8, `markov_head_type` `rnn_hidden`, `target_layer_ids` `[5, 23, 41, 48]`); the converter drops the weights and rivoli refuses `--mtp` |
| routed experts | the vendor's values verbatim: NVFP4 (layers 0–19; 4-bit values, a scale every 16, one factor per expert) and MXFP8 (layers 20–23) | `.f4` re-quantized from MXFP8 (`f4_source.chain`: "mxfp8 -> fp4 (quantize)") |
| attention projections | int8, one scale per 32 values, scale searched per block | fp8 block-128 |
| lm_head | int6, one scale per 32 | bf16 (879 MiB in `resident.safetensors`) |
| at decode | expert inputs rounded to 8 bits; KV in 16-bit | — |
| quality instrument | mean KL vs an fp32 reference, teacher-forced, 2,560 positions: 0.0022 nats encyclopedia (98.0% top-1), 0.0065 code (97.0%), 0.101 agent session (91.2%) | paired dNLL, A-vs-A floor |

**Bytes per token, our artifact, estimated** (manifest: hidden 2304, 24 layers with layers
6–17 looped three times, so 48 layer passes; 8 of 128 experts at intermediate 1152; vocab
201,024): experts ≈ 48 × 8 × 3·2304·1152 at about 4.25 bpw ≈ 1.6 GB; attention projections
≈ 48 passes × 24.75 MiB fp8 ≈ 1.2 GB; lm_head 0.92 GB bf16; ≈ 3.7 GB a token, about 109 GB/s at
29.1 tok/s. halogen's formats come to about 3.2 GB, the difference almost all lm_head.
Their serial (no-draft) Mini rate is not published, so the 54-vs-29 gap cannot be split
between drafting and formats from their numbers; on their Flash-Next checkpoint drafting is
worth 1.6–2.4×.

## Memory design and host

- **Weights registered in place, never copied**: the checkpoint is a read-only file mapping
  registered with the GPU through KFD's SVM interface (needs `CONFIG_HSA_AMD_SVM`); the page
  cache is the cache, `HALOGEN_WEIGHTS_LOCK=1` `mlock`s it. The BIOS UMA carve-out goes to its
  minimum ("this engine wants host RAM, not dedicated VRAM").
- **Sparse rows from disk**: the n-gram table's rows a prompt needs are read 64 at a time on 64
  threads through the page cache; generation reads its rows ahead of use.
- **Not built for bigger-than-memory**: with the weights unpinned (`HALOGEN_FLASH_PIN_TRUNK=0`)
  decode is 6 tok/s against 37 pinned ("several times slower as documented"). Rivoli's P1 is
  not something halogen does.
- **Kernel command line**, unchanged for the life of their engine, one setting of six A/B'd:
  `amdgpu.vm_update_mode=0 amdgpu.noretry=0 amdgpu.gttsize=126976 ttm.pages_limit=32505856
  amdgpu.sg_display=0 amd_iommu=off`. The A/B'd one: IOMMU passthrough cost 13–16% of
  prefill on their reference machine through power and clocks (122–127 W for 2,357–2,409 MHz
  against 108–118 W for 2,549–2,713 MHz), with "every bandwidth-bound number" unchanged; the
  0.18.9 changelog adds that with the IOMMU off the engine "reads ahead during generation".
  rh-anine runs `amd_iommu=on iommu=pt` and `ttm.pages_limit=30408704`; changing that is a
  host boot change through hr-fleet, the owner's call.
- **Power is a measurement condition**: they publish decode at 85 W sustained package power and
  note a 70 W handheld measured 11–12% lower on both serial and drafted rows.

## What they do not publish

Kernel internals (launch counts, fusion, graphs), a per-tensor quantization map, a
no-draft Inkling rate, or any comparison against the full-precision model at scale (it does
not fit; their quality numbers are against dequantized-weight references).

## What rivoli can take, ranked by expected payoff on Inkling

1. **MTP drafting**: carry the vendor's draft stack through the converter, verify drafts in one
   multi-row forward (the prefill path), roll back the KV of rejected rows. Gate: decoded ids
   identical to serial greedy on every run (P4, P7). On Small, verifying k tokens reads the
   union of their experts, so bytes per committed token must be measured, not assumed (P5).
2. **Prompt lookup** as a second drafter on the same verification path.
3. **A quantized lm_head** (int8 or int6 per-32): about 0.46–0.56 GB a token less, a quality
   trade gated on paired dNLL with an A-vs-A control.
4. **Native NVFP4 experts**: serve the vendor's NVFP4 values verbatim instead of re-quantizing
   MXFP8 to fp4 — a fidelity gain, needing a kernel that reads a scale every 16 values and a
   per-expert factor.
5. **Launch count** (about 2,180 per Mini token, `loom-hrx.md`) remains rivoli's own lever;
   halogen's documents are silent on it.
