# Models

rivoli targets large mixture-of-experts models. Supporting a model means an artifact
converter, a per-architecture decode loop, and first-party reference goldens that the loop
is scored against. Which models belong to which code path is data in a checked census
table, not something encoded in code names.

## At a glance

| model | params[^aa] | experts[^exp] | attention | formats | tok/s[^box] | Intelligence Index[^aa] |
|---|---|---|---|---|---|---|
| GLM-5.2 | 753B / 40B | 256 (8) | MLA[^mla] | VQ3, INT4[^vq] | 3.0[^glm-tps] | [N/A](https://artificialanalysis.ai/models/glm-5-2)[^na] |
| DeepSeek-V4.1-Flash-1214 | 763B / 16B[^v41-p] | 384+1 (6) | Shared-KV MQA, SWA + 2-level index + Engram[^v41] | FP8 (32×32) + FP4 | 7.5 / 7.8[^v41-tps] | — |
| Kimi-K3 | 2.8T / 104B | 896+2 (16) | KDA + MLA[^k3] | MXFP4[^mx] | —[^none] | [17](https://artificialanalysis.ai/models/kimi-k3)[^k3-ii] |
| Muse Glimmer | 30B dense | — | GQA, SWA[^gl] | BF16, FP8[^fp8] | 6.7 / 7.5[^gl-tps] | [6](https://artificialanalysis.ai/models/muse-glimmer)[^gl-ii] |
| Inkling 2 Mini | 26B / 5.4B | 128 (8) | SWA + full, sinks[^ink] | BF16, FP8, MXFP8, MXFP4[^ink-fmt] | 24.2 / 21.8[^mini-tps] | [20](https://artificialanalysis.ai/models/inkling-2-mini) |
| Inkling 2 Small | 594B / 17B | 384 (8) | SWA + full, sinks[^ink] | MXFP8, FP8, MXFP4[^small-fmt] | 6.4–7.5 / 3.3[^small-tps] | [31](https://artificialanalysis.ai/models/inkling-2-small) |
| Qwen3.8-Flash-Next | 180B / 6B | 512+1 (10) | GDN + sparse[^qw] | FP8[^fp8] | 20.7 / 13.6 / 11.6[^qw-tps] | [28](https://artificialanalysis.ai/models/qwen3-8-flash-next) |
| Qwen4-35B-A3B | 35B / 3B[^q4-p] | 256 (8) | GDN + sparse[^q4] | FP8[^fp8] | 32.9 / 25.6 / 21.8[^q4-tps] | — |
| GLM-5.3-Flash | — | 288+1 (8) | KDA + sparse[^g53] | FP8[^fp8] | 5.1 / 4.4[^g53-tps] | — |

## Pipeline and verification

| model | convert | decode | serve | PPL[^ppl] | vs. reference | smoke | open |
|---|---|---|---|---|---|---|---|
| GLM-5.2 | ✓ | ✓ | ✓ | ✓ | 32/32 ids | 12/12 | stale-read defect[^det] |
| DeepSeek-V4.1-Flash-1214 | —[^v41-conv] | ✓[^dspark] | ✓[^v41-serve] | — | Engram 12/12 | 9/9 | first-party parity, PPL |
| Kimi-K3 | ✓ | ✓[^k3-dec] | ✗[^k3-serve] | — | KDA 2.3e-7[^k3-ref] | — | context alloc. vs. floor[^k3-ctx] |
| Muse Glimmer | ✓ | ✓[^dflash] | ✓ | ✓ | goldens 3/3 | halves[^halves] | — |
| Inkling 2 Mini | ✓ | ✓ | ✓ | ✓ | 8/8 ids | 16/16 | — |
| Inkling 2 Small | ✓ | ✓ | ✓ | ✓ | logits 1.5e-5[^small-ref] | 17/17 | F4 paired-dNLL bar[^small-f4] |
| Qwen3.8-Flash-Next | ✓ | ✓ | ✓ | ✓[^qw-ppl] | n-gram 8/8 ids[^qw-ref], dNLL in band[^qw-par], 1M context[^qw-1m] | 14/14 | — |
| Qwen4-35B-A3B | ✓ | ✓ | ✓ | ✓ | dNLL in band[^q4-par], 1M context[^q4-1m] | 21/21 | — |
| GLM-5.3-Flash | —[^g53-conv] | ✓ | ✓ | ✓ | dNLL in band, one accepted exception[^g53-par] | 21/21 | 1M context |

✓ built and passing · ✗ refused at startup with the reason · — not built or not measured.
"ids" means greedy token ids identical to the first-party reference on the pinned prompt.
Every model runs text only: vision towers are left out of the artifact. Speculative decoding
runs only where it is verified to emit the target's own greedy ids: Muse Glimmer's DFlash
drafter, DeepSeek-V4.1's three DSpark draft layers, and the extra layer that Qwen3.8-Flash-Next,
Qwen4-35B-A3B and GLM-5.3-Flash carry in the checkpoint itself (`--mtp`). Every other model's
multi-token-prediction head is refused at startup with the reason. The repository's `docs/` hold the evidence for every row; see the [docs index](https://github.com/Constructive-Programming/rivoli/blob/main/docs/00-orientation/INDEX.md).

[^aa]: Parameter counts (total / active per token) and Intelligence Index scores as
    published by [Artificial Analysis](https://artificialanalysis.ai/) on its v5.0.2 index,
    read on 2026-11-25. Scores from earlier index versions are on a different scale and are
    not mixed in.

[^na]: Deprecated on Artificial Analysis, with no score on the v5 index.

[^exp]: Routed experts per MoE layer (+ shared experts), with the number active per token
    in parentheses. From the model configs in the repository.

[^box]: Decode tokens per second, release build, measured under the GPU lock with an
    empty contention witness. Test machine: AMD Ryzen AI Max+ 395 (Radeon 8060S, ROCm),
    128 GB unified LPDDR5, artifacts on a local Samsung 9100 PRO 1 TB (PCIe 5.0) NVMe with
    btrfs. Numbers move with the memory budget (`--max-mem`) and the prompt; each footnote
    names its arm.

[^glm-tps]: 3.03 tok/s, mean of three arms, 512 tokens, `--max-mem 115`, 3-bit VQ,
    2026-11-20. About 2.1 GB of expert slots streamed per token.

[^v41-p]: Not from Artificial Analysis. The total is counted from the 1214 snapshot's tensor
    headers and includes 197B of Engram tables and 14B of DSpark draft layers; the active count
    is for decode. 40 text layers plus 3 DSpark draft layers.

[^v41-conv]: No converter needed. The engine reads the Hugging Face snapshot in place, routed experts and Engram
    tables included, and DSpark drafts from the same snapshot's `mtp.*` layers.

[^v41-tps]: Release 1214, greedy, 64 tokens, `--max-mem 100 --ctx 2048`, primary GPU only: 7.55
    and 7.76 tok/s on a prose prompt, 7.89 and 7.99 on a code prompt, 2026-12-24. DSpark is not
    measured on 1214. On the earlier 1017 release, with the drafter on a secondary GPU, `--dspark`
    reached 9.0 tok/s on a code prompt and 11.7 on the default prompt against 6.4 and 6.3 greedy,
    2026-12-08.

[^v41]: Shared-K=V MQA with 4 KV-compressor sources, 8 indexer sources, layer-20 candidate-block mask, and two Engram n-gram tables, 188.8 GiB together, streamed from NVMe via `pread`.

[^none]: No witnessed decode speed yet.

[^gl-tps]: FP8, `--max-mem 64`, 64 tokens, default prompt, 2026-12-05: 6.69 tok/s on the
    primary alone, 7.23 with `lm_head` on the secondary GPU, 7.49 with DFlash speculative
    decoding (`--mtp`, drafter on the secondary GPU), ids byte-identical to greedy. The
    drafter's gain depends on the prompt: 12.15 tok/s on a GSM8K math prompt against 6.89
    without it.

[^mini-tps]: 24.2 tok/s with FP8 dense trunk + MXFP8 experts (paired-dNLL PASS @ 5,471 tok: −0.013% PPL) and 21.8 tok/s lossless BF16 + MXFP8, both at 64 GiB with all 3,072 experts preloaded (0 decode misses); 12.6 tok/s streaming at 12 GiB (BF16+MXFP8, pre-Wave-1). 64 tokens on `"The sky is blue because"`, 2026-11-26.

[^small-tps]: At 100 GiB budget (`2q` cache policy): 6.39 tok/s (64 tok cold) / 7.54 tok/s (128 tok warmed, 89.6% hit) with FP8 dense trunk + MXFP4 experts (5,722 / 18,432 experts pinned = 31.0%); 3.31 tok/s with FP8 dense trunk + native MXFP8 experts (paired-dNLL PASS @ 803 tok: −0.034% PPL); 3.05 tok/s lossless BF16 + MXFP8. 2026-11-26.

[^mla]: Multi-head latent attention.

[^k3]: Hybrid: 69 Kimi Delta Attention (linear) layers and 24 gated MLA layers.

[^gl]: Grouped-query attention (32 query, 2 KV heads); three sliding-window layers
    (2048 tokens) per full-attention layer.

[^ink]: Sliding-window and full-attention layers, with attention sinks.

[^qw]: Hybrid: 36 Gated DeltaNet (linear) layers and 12 indexed sparse-attention layers.

[^vq]: VQ3: 3-bit vector (codebook) quantization. INT4: 4-bit integer.

[^mx]: OCP microscaling formats: 4- or 8-bit floats sharing one scale per 32-element
    block. Kimi-K3's MXFP4 is repacked bit-exact.

[^fp8]: FP8 e4m3 with one scale per 128-element block.

[^ink-fmt]: Shipped checkpoint is NVFP4 (layers 0–19) + MXFP8 (20–23); rivoli supports dequantized BF16, MXFP8 (lossless on 20–23), FP8 block-128 attention trunk, and MXFP4.

[^small-fmt]: Native MXFP8 experts (repacked bit-exact) with optional FP8 block-128 attention trunk and MXFP4 (`.f4`) expert quantization.

[^ppl]: Teacher-forced perplexity scoring, the producer for paired per-token NLL
    comparisons.

[^det]: Under some timing, a GPU read of memory the NVMe has just written can return stale
    data, so long stock runs have not always reproduced their own output. `--copy-via-cpu`
    is a validated fix candidate; `--arena-refresh` is a lighter mitigation. On 2026-11-27
    the investigation was retired as an accepted operational limit, not resolved.

[^v41-serve]: Its own chat encoding (byte-identical to the checkpoint's five reference
    vectors), tool calls, and end-of-sequence handling. Under `--dspark`, a request whose
    prompt extends the previous one resumes from its saved state instead of prefilling
    again, and `--prompt-store` keeps those states in Postgres across restarts.

[^dspark]: Lossless speculative decoding with `--dspark`: a 3-layer drafter on the secondary
    GPU drafts a block and the target verifies it. `tests/dspark-lossless.sh` compares the
    ids against plain greedy decoding: 232 ids identical across four arms on the current
    tree.

[^qw-ppl]: The perplexity profile and P4 cells pass (773 of 773 NLLs byte-identical between
    115 GiB and 70 GiB budgets), and two scoring runs are byte-identical.

[^qw-ref]: A 45-token prompt that crosses the layer-1 n-gram injection reproduces the
    first-party ids 8/8. The smoke's 32-token bench cell matches ids the tree recorded itself,
    so it is a regression pin, not a parity claim.

[^qw-par]: Paired dNLL against the first-party FP8 path on 24 texts, 6,120 positions: mean
    −0.00002, 95% interval [−0.0057, +0.0057], inside the ±ln(1.01) band. 2026-12-23.

[^qw-tps]: `--max-mem 100` with speculative decoding (`--mtp`) / the same without it / `--max-mem 40`
    without it, streaming at both, 64 tokens, default prompt, `--ctx 4096`, 2026-12-26: 20.85, 20.47 and
    20.71 tok/s; 13.71, 13.52 and 13.67; 11.72, 11.39 and 11.55. At 40 GiB with drafting: 14.55, 14.78
    and 14.85. The ids are identical in all arms.

[^q4-p]: From the model's name, not from Artificial Analysis.

[^q4]: Hybrid: 30 Gated DeltaNet (linear) layers and 10 indexed sparse-attention layers, with a
    shared expert beside the routed ones.

[^q4-tps]: `--max-mem 100`, every expert resident, with speculative decoding (`--mtp`) / the same
    without it / `--max-mem 20`, streaming the experts, without it. 64 tokens, default prompt,
    2026-12-26: 32.79, 33.21 and 32.72 tok/s; 25.56, 25.55 and 25.55; 21.52, 22.03 and 21.93. The ids are
    identical in all arms. Streaming at 20 GiB with drafting: 27.54, 27.31 and 26.76. The gain from
    drafting depends on the text: 40 tok/s on English prose and code, 30 on Chinese prose, every expert
    resident (2026-12-24).

[^q4-par]: Paired dNLL against the first-party FP8 path on 40 texts, 10,200 positions: mean
    −0.0001, 95% interval [−0.0065, +0.0063], inside the ±ln(1.01) band. The first 32 greedy ids
    of the reference prompt are identical; longer replies leave the reference at near-ties.
    2026-12-23.

[^g53]: Hybrid: 34 Kimi Delta Attention (linear) layers and 11 indexed sparse-attention layers over a
    512-wide latent, with a shared expert beside the routed ones and four residual streams.

[^g53-conv]: No converter needed: the engine reads the Hugging Face snapshot in place. `pack_snapshot`
    can write a lossless packed copy of the experts, 82% of their size, for `--expert-copy`.

[^g53-tps]: `--max-mem 100`, packed experts streamed from NVMe, with speculative decoding (`--mtp`) /
    without it. 160 tokens, a code prompt, `--ctx 4096`, 2026-12-26: 5.10, 5.08 and 5.06 tok/s; 4.42, 4.36
    and 4.36. The text is identical in all arms.

[^g53-par]: Paired dNLL against the first-party FP8 path on 40 texts, 9,787 positions: mean +0.0025,
    95% interval [−0.0033, +0.0082], inside the ±ln(1.01) band. On eight greedy replies, 2,048
    positions, 66 choices differ, and one of them where the reference is surer (2.76) than the 2.65 at
    which it still contradicts itself: a documented exception, since the reference is unsettled at that
    position itself. 2026-12-26.

[^qw-1m]: A 1,023,568-token prompt prefilled, and a number planted a tenth of the way in
    returned exactly. The prefill took 22.9 hours, 2026-12-02.

[^q4-1m]: The model's native window. A 1,035,079-token prompt prefilled, and a number planted a
    tenth of the way in returned exactly. The prefill took 10.8 hours with every expert
    resident, on a machine shared with other work, 2026-12-24.

[^k3-dec]: Correctness only so far: a first 16-token decode, coherent.

[^k3-serve]: No chat encoding yet.

[^k3-ref]: Linear-attention (KDA) layer outputs match the reference captures to 2.3e-7.

[^k3-ctx]: At `--ctx 4096` an allocation that grows with context is not yet charged to the
    memory floor, so the run can fail after the pin is placed. The open K3 items were
    retired on 2026-11-27; Kimi K3.1 is the next intake.

[^k3-ii]: Low reasoning effort; the max-effort score is not listed.

[^gl-ii]: High reasoning effort.

[^halves]: Covered by the device-halves gate rather than an end-to-end smoke script.

[^dflash]: DFlash speculative decoding with `--mtp`: the vendor's 5-layer drafter, converted
    to FP8, runs on the secondary GPU and the target verifies up to 8 rows in one weight
    read. Measured ids are byte-identical to greedy (64/64 and 128/128).

[^small-ref]: MXFP8 logits within 1.5e-5 (relative) of the bf16 reference.

[^small-f4]: Small FP8 + MXFP4 shows +0.70–0.77% PPL over native MXFP8 on 2,991 tokens (95% CI straddles the 1% bar — inconclusive; FP8 + MXFP8 passes at −0.034%).
