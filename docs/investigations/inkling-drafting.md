---
status: live
scope: inkling
verdict: OPEN (2026-12-03). Speculative decoding for Inkling 2 Mini (motivated by halogen's ~54 tok/s against rivoli's 29.1 serial, reference/halogen-flash-server.md). D0: no first-party DSpark drafter code is public; the owner admitted the vendor-co-authored SGLang port as the golden reference only if it runs on CPU fp32, and it does not (its anchored attention window and mix_rmsnorm exist only as CUDA/HIP kernels), so the drafter stays stopped. D1: the k-row verify from a cached state is bit-exact against serial greedy (windows 23-24); after stage B1 (small projections and router readback batched, window 27) a 2/3/4-row step costs 1.46/1.93/2.48 serial steps and replayed prompt lookup gains 1.07-1.10x on copy-heavy text, ~1.0x on prose. B1 saved ~2.2-2.4 ms per extra row; an extra row still costs ~17 ms, ~8 ms of it the k-row MoE (~3.3 ms unrouted rows; removing them: lookup ~1.10-1.14x) and ~10 ms the per-row chain; fusing that chain versus more verify batching is the owner's call.
---

# Speculative decoding for Inkling 2

**Status (2026-12-03): D0 stopped (SGLang not runnable on CPU fp32 under the owner's ruling); D1 measured (windows 23–24); prompt-lookup acceptance and per-row cost measured (25–26); B1 built and measured (27); A, B2, bank-copy batching, and fusing the per-row chain await the owner's scope call.** A hypothesis to
test, not a spec to satisfy. Every stage below
names what would make it fail; a stage that ends in a measured "this does not pay" or "this
cannot be built here" is a result, recorded in place, and the plan stops or reshapes there.

## Why

`docs/reference/halogen-flash-server.md`: halogen serves Inkling-2-Mini at ~54 tok/s greedy
WITH a draft head re-encoded from the vendor's `mtp.safetensors`; rivoli decodes the same model
serially at 29.09–29.20 tok/s (release, `inkling-2-mini-fp8-f4-art`, `loom-hrx.md` Step A). On
halogen's Qwen3.8-Flash-Next, drafting is worth 1.6–2.4× over serial. Their serial Mini rate is
not published, so how much of 54/29 is drafting is unknown — that is what this measures.

## What exists

- **The draft stack, unconverted.** `/swarm/storage/ai/rivoli/inkling-2-mini-src/mtp.safetensors`
  (635,801,416 B, sha256 verified at S1, `inkling2-port.md`): 54 BF16 tensors — three layers each
  with `self_attn.{q,k,v,o}_proj`, `k_proj_ctx`/`v_proj_ctx` and their norms, a dense SwiGLU MLP at
  9216, `dflare_norm`; plus `fuse_weight [4,4]`, `mask_embed [2304]`, `norm`, and
  `markov_head.{markov_w1 [201024,256], rnn_proj [768,5120], hidden_out [2304,256], dflare_norm}`.
  Config (artifact manifest `mtp_config`): hidden 2304, 3 layers, local layers [0, 2], sliding
  window 1024, `block_size` 8, `markov_rank` 256, `markov_head_type` `rnn_hidden`,
  `target_layer_ids` [5, 23, 41, 48]. Small's draft stack (5 layers, intermediate 18432) is also
  unconverted.
- **The refusal.** `crates/core/src/legality.rs` `INKLING_MTP_NOT_LOADED`: (1) the stack is excluded
  by name from conversion; (2) "Mini's looped recurrence is not a batch shape a verify pass can
  step — each pass re-reads the previous pass's block states, so a multi-token verify would replay
  the loop, not widen a batch." Claim (2) was called UNTESTED because
  "prefill already runs many positions through the looped layers in one pass". CORRECTED
  2026-12-01: rivoli's prefill is a serial loop of single-row steps; claim (2) is argued wrong from
  the code in D1's Result, not on that premise.
- **A sibling drafter, merged.** Glimmer's DFlash block drafter (M17, `3d6a6a0`): oracle,
  converter gate, and the `gqa_block_attend` block-attend kernel
  (`measurement/glimmer-reference/drafter-checkpoint.md`). DFlare's context-K/V attention may or
  may not be the same math — establish, do not assume.
- **No first-party drafter code in the pinned transformers sources** (`inkling2_loop` at
  `d8f10a82`; a grep for dflare/markov_head/mask_embed/DSpark finds nothing). The house rule is
  goldens from the first-party reference stack, never a transliteration.

## Stages

### D0 — a first-party reference for the drafter (the oracle lane; runs first)

Find the vendor's own implementation of the DSpark/DFlare drafter and its acceptance rule:
the Hugging Face repo's remote code, the vendor's published inference code, or an inference
server that ships first-party support. Pin it by revision and hash. Build a CPU fp32 anchor
over a tiny config derived from the real one, as the S3 Mini anchor did, with goldens for the
drafter's block proposal given captured target hidden states, and a defect matrix whose every
plant reddens where it should (bidirectionally: it disagrees where the defect acts and agrees
where it does not). Tolerances from fp32-vs-fp64 operator floors on ≥ 2 weight draws, before any
kernel. **Fails if:** no first-party implementation can be found. Then the drafter half stops,
recorded as such, and the plan continues with prompt lookup alone (D3), which needs no drafter.

**Result (2026-12-01): NO FIRST-PARTY IMPLEMENTATION IS PUBLIC. D0 stops on its own fail
condition unless the owner rules that a vendor-co-authored port may anchor goldens.** (The owner ruled 2026-12-01: SGLang only if runnable on CPU fp32; applied 2026-12-03, it is not — see "Owner's ruling applied" below.) Every file
below was downloaded, never executed, into `/var/cache/rivoli/scratch/inkling-drafting/d0/`; each
sha256 is of that copy.

| place | revision | finding |
|---|---|---|
| HF `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | no `.py`; the card links the vLLM/SGLang/llama.cpp/Ollama recipes and calls none official |
| HF `thinkingmachines/Inkling-2-Small` | `885d78bfca61a7e9a498e33cfa7ad35850533b8c` | no `.py` |
| GitHub `thinking-machines-lab` | all repos, 2026-12-01 | no drafter code (`inkling-verify` @ `94fd95b6` is an accuracy harness) |
| local `inkling-2-mini-src` | sha256-verified at S1 | no README, no `.py`; `mtp.safetensors` metadata is `{format: pt}` only |
| pinned transformers `d8f10a82` | — | grep `dflare\|dspark\|markov_head\|mtp_config`: nothing |
| **vLLM** | `cd74992014576156bb3e7c1db24b5bd9ba3976c9` | `vllm/models/inkling2/nvidia/dspark.py` `4f015dc1efe9d3df9a9d4a1a3143e264d6304c788beb444a563910064e26f7f9`; `…/nvidia/ops/dspark.py` `11eab54c16b7e67ca2a35d75c311e207a2f4a9fe9e6e2233206fa912dd915c0a`; `…/configs.py` `ed9a063b12c6cb0aeb35a74e74ea8656c6ca9220d18fccec2369b15014abb231`; `…/speculator.py` `c2a536adfc6e349bcdbbe5622f26a8b88b7440fc243c2db5d3ea0f21b3ae86b5`; `…/nvidia/loop.py` `94d0d7221c5709b5c4cf8fa96e4be1c82d254d510bb002f860aee6c3b96e896c`; `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` `feed4269ecfb348f05d99c28205966f61022ecade6cd74069745af0826691bef`; `recipes/models/thinkingmachines/Inkling-2-Mini.yaml` `cceb7459e9f57bd666700dc56bfb19e4ee0367dc41f9861df22af76edd174303` |
| **SGLang** | `38fe63b1880da2f0325eba8bd69126d96fdf9c9e` | `python/sglang/srt/models/inkling2_mtp.py` `8466e54985754a22b457a10c54dd63c233cc5dcddb1dc1dd3267c2d3f550c591`; `python/sglang/srt/models/dspark.py` `bdf8339a27e2e82bf6968f7cbdf499a61a26b6c2f20281236e100004587dce84` — pinned, math NOT extracted or cross-checked against vLLM |
| arXiv 2607.05147 v1 (6 Jul 2026), DSpark | abs page `90f20041d763eb32df80d5e14090a70a6902fa933e03547cd7cb04dc3211bf34` | math only, not code |

**Authorship, from the commit messages (`gh api`) and the launch post:** vLLM's drafter landed in
`abb8194dc35e4d72e0b81a41ed7d786a96b97e7c` (https://github.com/vllm-project/vllm/pull/67325),
authored and signed off by an `@inferact.ai` address, co-authored by a model, no Thinking Machines
trailer; its docstring says "Numerics follow the reference implementation's draft"
(`dspark.py:5-6`), and that reference is unpublished. SGLang's landed in
`6515ac29d3c2206ec4a9b54c40e6b2b25c3a43a3` (https://github.com/sgl-project/sglang/pull/50186),
with Aurick Qiao first among nine `Co-authored-by` trailers (a GitHub noreply address; his Thinking
Machines affiliation comes from the post, not the commit). The post
(https://vllm.ai/blog/2026-11-12-inkling2-small, 2026-11-12, sha256
`3949817695d3f491b3da3a61ae192d66d24bb46561b69a53d8e026da8c23bfd0`): "The work was led by Aurick
Qiao (Thinking Machines) and Woosuk Kwon (Inferact)." So there are two vendor-collaborative ports,
neither vendor-authored. Under the house rule neither qualifies as written. Two ports that agree
would be a cross-check, not an anchor.

**The drafter's math, from vLLM** (checked against the copies; lines are into `d0/vllm/`, whose
file names flatten the repo paths in the table above):

- **Block.** 8 rows. Row 0 is the last committed token (the anchor), embedded as the TARGET's
  `embed_norm(embed_tokens(id))`; rows 1..7 are the learned `mask_embed` (`dspark.py:424-431`).
  Each mask row predicts the token at its own position (`configs.py:250-256`:
  `sample_from_anchor = False`, `is_causal = False`), so a block drafts 7 tokens. All 8 rows go
  through one forward of the 3 layers (pre-norm attention, residual add + RMSNorm, dense SwiGLU
  MLP, final `norm`), then the target's lm_head.
- **Context.** `softmax(fuse_weight [4,4])` in fp32, last axis (`dspark.py:506-508`); row `i`
  belongs to draft layer `i`, the last row to the Markov head. Layer `i`'s context per committed
  position is `RMSNorm(Σ_t α[i,t]·h_t)·layers.i.dflare_norm` (`ops/dspark.py:20-38`). Context K/V
  come from the layer's own `kv_proj_ctx` (`k_proj_ctx`/`v_proj_ctx`); K gets `k_norm_ctx` and neox
  RoPE at the context token's position, V no norm (`dspark.py:249-265`).
- **Taps.** `target_layer_ids` count layer VISITS, loop passes included. The last id must equal
  `num_layer_visits` and means the final-norm output; the others are the INPUT of that visit, the
  un-normed AttnRes partial block (`configs.py:258-292`, `loop.py:375-376`). With Mini's
  `loop_config {core_start 6, core_end 18, num_passes 3}` the visit list is layers 0..5, then
  6..17 for zero-based passes 0, 1, 2, then 18..23 (`loop.py:342-350`). So 5, 23 and 41 are layer
  5's input, layer 11's input on pass 1 (the second), and layer 17's input on pass 2 (the third);
  48 is the final norm. vLLM refuses any other pass count (`configs.py:273-277`).
- **Attention.** Block q/k/v come from the block's own `qkv_proj`, with per-head norms and RoPE
  θ = 1e6. Every block row sees all context keys and the whole block, bidirectionally. Local
  layers [0, 2] see `sliding_window_size + block` keys, anchored at the BLOCK START for every row
  (`dspark.py:118-121, 173`). Scale is `head_dim^-0.5`.
- **Markov head (`rnn_hidden`).** `rnn_proj` maps 5120 → 768. Its input is `[state(256),
  markov_w1[prev](256), hidden(2304), f_rnn(2304)]` (`dspark.py:340`), where `hidden` is the
  draft's row hidden and `f_rnn` is the last committed token's features under the last fuse row,
  normed. Per row: `state' = σ(g)·state + (1−σ(g))·tanh(c)` and `latent = tanh(o)`, every op
  rounded to bf16 (`ops/dspark.py:223-254`). The logit bias is `lm_head·(hidden_out·latent + b)`,
  folded once in fp64 (`dspark.py:348-361`). Logits are `30·tanh(bf16(base + bias)/30)`. The
  state starts at 0 and `prev` at the anchor; each row's token is the next row's `prev`. This
  256-wide recurrence is the only sequential coupling between draft rows.
- **Acceptance.** vLLM's generic `rejection_sample`. The recipe (`Inkling-2-Mini.yaml:50, 53`)
  drafts with `"draft_sample_method":"probabilistic"`, "as in the reference". Under greedy decoding
  this reduces to the longest prefix where draft equals target argmax, plus one bonus token: D4's
  drafter-independent rule.

**Not Glimmer's DFlash** (2026-12-01, closing "may or may not be the same math" above). It is the
same family, one bidirectional block forward over a projected target context, but differs at every
point a port would reuse:

| | Glimmer DFlash (`crates/oracles/src/dflash.rs`) | Inkling DSpark |
|---|---|---|
| context | one shared `output_norm_enc(fc(concat of 5 taps))` | per layer, a weighted sum of 4 taps |
| context K/V | the layer's `k_proj`/`v_proj` over `cat(context, block)` | separate `k_proj_ctx`/`v_proj_ctx` |
| block input | `mask_token_id` embedded RAW (applying the embed-norm is the planted `EmbedNormApplied`) | anchor through `embed_norm`; masks a learned vector |
| window | `\|q_idx − kv_idx\| ≤ win` per row | `win + block` keys from the block start; layer 1 global |
| head | target lm_head | plus a recurrent logit bias and a softcap of 30 |

`gqa_block_attend`'s per-row window is not DSpark's block-anchored one. Reusing it would need a new
mask rule and its own gate.

**Owner's ruling applied (2026-12-03): the SGLang port cannot anchor the drafter's goldens, so the
drafter stays stopped.** The ruling (2026-12-01) admitted SGLang 38fe63b1 (`inkling2_mtp.py`
`8466e549…`, `dspark.py` `bdf8339a…`; tree tarball sha256 `4b318f5e…`) only if its drafter runs on
CPU fp32, with Triton/CUDA ops replaced only by SGLang's own documented reference ops. The module
imports on CPU (a venv with SGLang's own `pyproject_cpu.toml` pins: torch 2.14.0+cpu, triton 3.8.0,
transformers 5.19.0). But two operations have no admissible CPU form:
- **The local layers' block-anchored bidirectional window** (`inkling2_mtp.py:164` sets
  `window_anchor_at_start`) exists only in the FA4 backend (`flashattention_backend.py:1940-2030`,
  CUDA-only) and the HIP Triton backend (`triton_backend_hip.py:410-470`). On CPU,
  `_get_dflash_attention_type` (`dflash.py:326-333`) maps the drafter's `is_causal = False` to
  `ENCODER_ONLY`, and `torch_native_backend.py:314-340` then runs non-causal with
  `sliding_window_size=None`, never reading the anchor flag. So the local layers would silently
  become global. The anchored window's only numeric test (`test_inkling2_attention_kernels.py`)
  checks FA4 against FA4 on CUDA; `test_flashattention_return_lse.py:203` only asserts that an FA4
  decode refuses it.
- **`mix_rmsnorm`** (`kernels/ops/speculative/inkling2_mtp.py:62-82`, called at
  `inkling2_mtp.py:251`), the per-layer context mix plus norm and the Markov `f_rnn`, is Triton-only
  with no torch reference. It was Triton-only at the landing commit 6515ac29 too.

`rnn_gates` points at plain-torch ops that are not in the tree. Only `rnn_inputs` (docstring at `kernels/ops/speculative/inkling2_mtp.py:164`)
and `MarkovSampleStep` (its own torch path) have admissible references. On CPU tensors all three
Inkling Triton ops fail with `0 active drivers` (reported by the feasibility probe
`oracle/probe/op_probe.py`; its output was not captured to a file). Replacing the window or `mix_rmsnorm` would mean
transliterating the reference, which the ruling forbids. Probes, venv freeze and fetched files are
in `/var/cache/rivoli/scratch/inkling-drafting/oracle/`. The one comparison made along the way
agrees with vLLM: the local window is `sliding_window_size` keys before the block plus the block
(`dflash_utils.py:358-359` with `flashattention_backend.py:1995-2010`, against vLLM
`dspark.py:173`). **An option for the owner, not taken here:** SGLang's HIP Triton backend
implements the anchored window, and its Triton ops target ROCm. So the reference may be runnable on
this box's GPU (gfx1151), at the cost of the ruling's CPU-fp32 condition.

### D1 — can Mini verify k tokens in one pass? (tests the refusal's claim 2)

With the EXISTING engine and no drafter: take a serial greedy decode's ids, feed k of them
(k = 2..8) through the prefill path as one multi-row step from a cached state, and compare
(a) the k argmaxes and logits against the serial run's, and (b) the wall time of one k-row step
against k serial steps, on Mini and Small, release profile, witnessed. The questions: is a
multi-row step from a CACHED state (not a cold prefill) expressible at all — loop pass states,
sliding ring, short-conv state, KV appends — and is its cost sublinear in k? **Fails if:** the
ids or logits differ beyond the measured A-vs-A floor (then verification is not exact, and greedy
identity cannot be the gate), or a k-row step costs ≈ k serial steps (then drafting cannot pay
and the plan stops for Mini with that measurement; Small is judged separately because its
streamed experts make the cost model different, P5).

**Result, from the code (2026-12-01; argued, not measured): claim (2) is WRONG — a k-row step
from a cached state is a batch shape — but rivoli has no multi-row path to run one with.**

- **No multi-row prefill exists.** `prefill_and_sample` (`crates/engine/src/inkling/decode.rs`) is
  a serial loop of single-row `hidden_state(tok, pos)` calls over one-row scratch. The batched form
  does exist in vLLM's loop forward, which runs `num_tokens` rows through every visit
  (`d0/vllm/vllm_models_inkling2_nvidia_loop.py:321-350`).
- **The loop recurs over depth, not time.** What a pass re-reads (`pre_loop_*`, `prev_pass_*`,
  `block_bank`, `msg_buf`) belongs to the SAME position and is rebuilt in every `hidden_state`
  (`run_layers`, `save_pre_loop`, `replay_pass`). Each pass also has its own KV cache layers (T16).
- **Only two states cross positions:**
  - the KV cache, linear over `n_ctx` with `launch_kv_scatter` at `pos` (no ring);
  - four short-conv windows per cache layer, `[k, v, post-attn, post-mlp]`, each holding the last
    `sconv_kernel_size − 1` inputs.

  So a k-row step appends k KV rows, has row r attend `[.., pos + r]` per visit, and advances each
  conv window row by row. Nothing else persists (reviewed: rel-bias, sinks, log-scale τ, dynamic
  conv taps and the MXFP8 accumulator rows are all per position or per layer).
- **What a cost-honest k-row step lacks** (CORRECTED 2026-12-03: the three kernel gaps below are
  closed. `gemv_fp8` now takes R = 1..4, `launch_gemv_bf16` takes `nrow` 1..4, and the f4 SiTU
  range takes `nrow` 1..4; each R ≥ 2 is per-row bit-identical to its R = 1 launch on device,
  windows 18–19, `kernel_rows_gemv` / `kernel_rows_moe_f4`, census `gate-red-proofs.md` §23, the
  suites' own device plants §24, windows 21–22. UPDATED 2026-12-03: the engine k-row forward is
  BUILT (measured 2026-12-03, windows 23–24, bit-exact; see "Measured — the k-row verify on
  device" below) — `InklingEngine` verify over k ≤ 4 rows from the cached state
  (`crates/engine/src/inkling/verify.rs`: per-position state in k row slots swapped into the live
  scratch, rows inner at every visit; a PerRow arm on the single-row kernels and a Batched arm
  reading the fp8 q/k/v/gate/o projections, the f4 MoE union and lm_head once for all rows;
  conv-window rollback by typed snapshot, KV needing none because attend never reads past its own
  position after scattering it), and the `verify-probe` feature + `--verify-probe K` instrument
  (`verify_probe.rs`) comparing a 64-bit FNV-1a fold of every row's logit bits, plus its argmax, against a pure serial record, then the
  continuation step after rollback, with exact examined counts):
  - Row-batched weight readers. The `gemv_fp8` kernels exist for R = 1 and 2 only
    (`crates/kernels/src/linalg.rs:87-143`), and the forward passes `nrow = 1` (`forward.rs:105`).
  - `launch_gemv_bf16`, 449 of Mini's 2182 launches per token (`loom-hrx.md`), takes no rows.
  - Most importantly, Inkling's routed-expert range launchers (`.f4` and `.mxfp8` SiTU) refuse
    `nrow != 1` (code 1003, `crates/backend/src/launch/moe.rs:176, 237-247`; GLM's VQ/int4 ones
    take 1 or 2 rows, `moe.rs:88-91`).
  - k-row scratch, and per-row router readbacks.

  A row loop over the single-row kernels would be exact, but it re-reads every weight k times and
  so measures ≈ k serial steps by construction.
- **The cost term that decides (b).** Measured with `ls -l` on 2026-12-01, `inkling-2-mini-fp8-f4-art`
  has `L*.f4` files of 541,593,600 B over 128 experts, i.e. 4,231,200 B per expert, and
  `resident.safetensors` is 2,593,547,352 B. Every one of the 48 visits is routed (24 layers, the
  core 6..17 three times, top-8), so a serial token reads 48 × 8 × 4.23 MB ≈ 1.62 GB of experts,
  plus the dense weights and the lm_head. A k-row step reads the dense weights once, but per visit
  it reads the UNION of the k rows' experts. Under independent routing at k = 8 that is
  `128·(1 − (120/128)^8)` ≈ 51.6 experts, 6.45× one row. Real routing is correlated, so the union is
  smaller by an amount nobody has measured.

**The instrument (built 2026-12-01): measure that union from a serial decode's routing.** It needs
no batched forward:
- **The Mini-f4 artifact already writes the trace.** It runs the pool path (`moe_mxfp8.rs`), whose
  `RoutedPool::submit` writes one `--trace` v2 line per visit with the selected experts in rank
  order.
- **`--trace` is now Support for both Inkling members.** The refusal said Mini was "the bf16 arm",
  but the container is the artifact's fact. A pool-less bf16-routed artifact is refused with
  `INKLING_TRACE_NEEDS_POOL` in `Engine::open`, from the manifest and before the device budget is
  read. No such artifact exists on rh-anine (every Mini and Small manifest carries `f4_source` or
  `mxfp8_source`, grepped 2026-12-01), so that refusal has never run. `tests/smoke-inkling.sh`
  says so, and on a pool-backed artifact it instead requires `--trace` to write a positive
  multiple of 48 lines.
- **`crates/cli/src/bin/trace_union.rs`** reads the trace. For k = 2..8 it prints the mean and max
  union per visit over every window of k consecutive decoded tokens, both as a multiple of one row
  and as a fraction of k serial reads. Beside each figure it prints the tokens, windows and
  (window, visit) pairs it examined. It refuses on zero windows, on a capture that is not a whole
  number of tokens, on a header that is not `# rivoli-trace v2` or a line whose selection is not
  the header's `top_k`, and on a `--visits` that is not the smallest period of the trace's layer
  labels, which also catches a multiple of the true count. Red proofs were run against the
  committed file and reverted (logs and plant patches in
  `/var/cache/rivoli/scratch/inkling-drafting/redproof/*.final.*`):
  - a per-token union reddens 2 of its 7 tests;
  - a naive "repeats every `visits` lines" check reddens the wrong-visits test alone;
  - skipping the header check reddens the not-a-capture test alone;
  - counting the candidate window reddens 6, through the parse refusing the separator.
- **The ceiling.** This prices the expert bytes of a k-row step that ACCEPTS all k drafts. A
  rejected row is fed a wrong draft token, and its routing appears in no serial trace. It does not
  price the step's wall time, its numerics, or the dense bytes, which are not quantified here.
  D1(a) and the rest of D1(b) still need a batched forward: new row-batched expert, fp8 and bf16
  kernels, each owing bit-identity rows, plus k-row scratch. That is kernel-lane plus engine-lane
  work on the scale of D4's verify pass, which it would become. The legality text
  `INKLING_MTP_NOT_LOADED` (`legality/messages.rs:178`) still states claim (2); rewriting it is owed to D5,
  gated by whatever measurement closes D1.

**Measured (2026-12-01, coordinator window 12, five runs, each witness-clean): the expert union.**
Release `rivoli` @ `248cc1a` with `--trace`, `--ctx 512`, `--bench 128` on Mini and 64 on Small
(artifacts `/var/db/rivoli/inkling-2-{mini,small}-fp8-f4-art`), over a prose prompt (25 tokens)
and a copy-heavy code prompt (44). Window log `/var/cache/rivoli/scratch/loom-hrx/window12.log`;
traces, ids, logs and `trace_union` outputs in `/var/cache/rivoli/scratch/inkling-drafting/gpu/`.
With the prompt skipped, 127 tokens were scored on Mini and 63 on Small, × 48 visits each. The
Mini prose run repeated byte-identically (trace and ids, `cmp`), so on this arm the union is a
property of the text, not a sample. The runs' tok/s (trace on, preload off) are not citable.

Mean distinct experts per visit over every window of k consecutive decoded tokens, prose prompt.
Each token selects 8 experts per visit; the code prompt's unions are within 2% of these
(`gpu/*.union.mine`).

| member | k = 4 | k = 8 | k = 8 against 8 serial selections |
|---|---|---|---|
| Mini (128 experts) | 19.43 | 28.36 | 44% (28.36 / 64): 56% fewer |
| Small (384 experts) | 22.38 | 36.69 | 57% |

Derived for comparison: independent top-8 routing over 128 experts would give
`128·(1 − (120/128)^8)` = 51.6 per visit at k = 8. Mini's routing is strongly correlated across
adjacent tokens.

**Bytes per COMMITTED token (derived from the unions and the artifact headers; P5).** A round
drafts a block, verifies k rows (the anchor plus k − 1 drafts) in one target forward, and commits
`a` tokens, with 1 ≤ a ≤ k (the accepted prefix plus the bonus token). Then:

- `round(k) = T + 48·u(k)·E + D`
- `serial S = T + 48·8·E` per token
- bytes per committed token = `round / a`
- break-even `a* = round / S`

The inputs, read 2026-12-01 off the safetensors headers of the two artifacts above and of
`inkling-2-mini-src/mtp.safetensors`:

- **T, the trunk read once per forward.** Every per-layer tensor of `resident.safetensors`,
  weighted by the visits it gets, plus the bf16 lm_head. On Mini, core layers 6..17 are visited
  three times, but their message gates are read only on passes 2 and 3 (`replay_pass`; pass 1
  runs with no message).
  - Mini: 1.546 GB − 12 × 4.72 MB of gates read once less + 0.922 GB lm_head = **2.411 GB**.
  - Small: 5.082 + 1.844 = **6.926 GB**.
  - The embedding (one row) is negligible. KV is not counted: f32 at 8,192 B per key per visit,
    about 35 MB per Mini token at these ~90-token positions (0.9% of S), growing linearly
    (about 10% at 1,024 keys).
- **E, one routed expert.** The `L*.f4` file size over its expert count: Mini 541,593,600 / 128 =
  4.231 MB, Small 6,497,505,280 / 384 = 16.92 MB. **u(k)** is the measured union.
- **D, the drafter's read per round, which is not the 606 MiB file.** The draft forward runs
  before the verify that consumes its tokens, so it pays three reads:
  - its own layers, once for all 8 rows. Mini: 0.524 GB bf16, from the header. Small: 3.303 GB,
    DERIVED from `mtp_config` (5 layers, hidden 4608, intermediate 18432); its weights are not on
    this box.
  - the target's lm_head, a second full read for the 7 base-logit rows (vLLM
    `speculator.py:64`).
  - the Markov head's folded `lm_head·hidden_out`, 201024 × 256 = 103 MB at bf16, read once per
    draft step (`latent @ fold_weight.T`, `dspark.py:376-385`, in the lm_head's dtype). Each
    step's full-vocabulary argmax is the next step's `prev` (`speculator.py:68-77`), so the GEMVs
    are sequential: seven for a full block, k − 1 for a k-row verify that stops early. ASSUMED
    uncached between steps; if it stayed cached, a full round's D falls by 6 × 103 MB.

  Derived D for a full block on Mini is **2.17 GB at bf16** and 1.25 GB if its layers and fold
  were f4 (a hypothetical format). For Small it is 5.88 GB and 2.92 GB. The borrowed lm_head stays at the target's bf16
  at every drafter format.

The computation is in `/var/cache/rivoli/scratch/inkling-drafting/bytes_model.py` and `.out`
(scratch, not durable; every input is stated above, so it can be redone by hand). Round bytes
and a* for the code prompt agree with prose to within 1%.

| member, serial S | drafter | k = 4: round, a* | k = 8: round, a* |
|---|---|---|---|
| Mini, S = 4.04 GB | vendor, bf16 | 8.12 GB, **2.01** | 10.35 GB, **2.56** |
| | vendor, f4 (hypothetical) | 7.50 GB, 1.86 | 9.43 GB, 2.34 |
| | none (prompt lookup) | 6.36 GB, **1.57** | 8.17 GB, **2.02** |
| Small, S = 13.42 GB | vendor, bf16 (D derived) | 30.57 GB, **2.28** | 42.60 GB, **3.17** |
| | vendor, f4 (hypothetical) | 27.91 GB, 2.08 | 39.64 GB, 2.95 |
| | none (prompt lookup) | 25.10 GB, 1.87 | 36.72 GB, 2.74 |

**What the table cannot show:**

- **Acceptance is the missing measurement.** On Mini with the vendor drafter, k = 8 pays on bytes
  only above a = 2.56. The one published acceptance figure, halogen's 2.47–2.59 on a DIFFERENT
  model (Qwen3.8-Flash-Next) with its own drafter (`reference/halogen-flash-server.md`), is a
  cross-model proxy only. A shorter verify lowers a*, but caps a at k and lowers acceptance
  along with it. The drafter's a(k) curve on Mini is unmeasured.
- **Mini is not bandwidth-bound, so bytes are a floor, not a prediction.** Derived: serial Mini
  moves 4.04 GB per token at the 34.31 ms per token measured on this artifact (`loom-hrx.md:291`),
  about 118 GB/s, 55% of the 210–215 GB/s measured on a bf16 lm_head GEMV (`inkling2-port.md:457`;
  the f4 MoE path's own ceiling is unmeasured). The rest is
  launch and small-kernel time, about 2,200 launches per token. A batched forward amortizes
  launches as well as bytes, so the wall-time break-even could sit below a*. Only the k-row
  forward can measure it. (CORRECTED 2026-12-03: measured, it sits ABOVE a*. A 4-row step costs
  2.68 serial steps against a* = 1.57 for prompt lookup, because per-row latency-bound work does
  not amortize. See "Measured — the k-row verify on device" below.)
- **Small's NVMe misses amortize little, and that is argued, not measured.** A verify step saves
  DRAM re-reads of hits and of the trunk. Its misses are the k rows' new experts, which serial
  decode also loads once each, unless serial evicts one before its reuse inside the window. The
  margin against such evictions is thin. The pool is 2Q (about 5,814 slots), and a new expert
  sits in A1in, about 8% or 465 slots (`TwoQSplit` `kin_pct` 8, `crates/core/src/cache.rs:158`),
  so it survives about 465 further fills. The longest reuse gap inside an 8-token window is about
  7 × 62.6 ≈ 438 fills. So a batched verify could save some serial re-misses near that edge; a
  2Q simulation over `gpu/small-*.trace` (deviceless) would settle how many. The trace carries
  no residency, so it cannot split hit from miss bytes directly. Over the 63 forwarded tokens of
  these COLD-pool, preload-off runs, serial decode missed 3,946 experts (prose) and 3,334 (code):
  62.6 and 52.9 per token, 1.06 and 0.90 GB per token from NVMe. That is an UPPER bound: many are
  first-touch fills, and the warmed hit rate in `inkling2-port.md`'s verdict (90.5%) implies
  about 36 misses, 0.62 GB per token. Rejected rows add misses.
- **The unions are of all-accepted windows.** A rejected row routes on a wrong token, so a real
  round's union is likely larger, which would raise every a*. Unmeasured.

**Measured — the k-row verify on device (2026-12-03, coordinator windows 23–24, commit f422796).**
Setup:
- **Artifact and binaries:** promoted to hot storage for this; binaries prebuilt from clean
  archives of f422796.
- **Windows:** window 23 (`/var/cache/rivoli/scratch/loom-hrx/window23.log`, outputs
  `/var/cache/rivoli/scratch/inkling-drafting/gpu-d1/`) was DISCARDED at `rel-prose-k3`, when an
  unflocked foreign `/dev/kfd` tenant appeared. Window 24 (`window24.log`, `gpu-d1b/`) re-ran
  k3/k4 and the plants.
- **Conditions:** every reported arm was witness-clean. The release timing arms ran at host load
  2.8–4.0; the profile arm cited below ran at 9.2.

1. **The serial path regressed nothing.**
   - Stock P1 ids are IDENTICAL to 248cc1a's
     `/var/cache/rivoli/scratch/inkling-drafting/gpu/mini-code.ids`, at 27.79 tok/s.
   - `inkling_engine_anchor`, `inkling_mini_mxfp8` and `inkling_small_mxfp8` passed 3/3 each.
2. **Placement is unchanged by the feature.** Stock and a verify-probe build without the flag both
   pin "3072 of 3072 … beyond the 8 batch slots", at 27.76 vs 27.65 tok/s, with identical ids.
3. **Correctness: the verify is BIT-EXACT.** Dev, K = 2, 3, 4 × P1/P2: every cell rc 0, mismatches
   [batched 0, per-row 0, continuation 0]. Rows examined (batched / per-row / continuation):

   | K | batched | per-row | continuation |
   |---|---|---|---|
   | 2 | 127 | 127 | 64 |
   | 3 | 189 | 189 | 64 |
   | 4 | 250 | 250 | 64 |
4. **Timing (release).** Each cell is one run: a k-row step is timed over 125–127 positions and
   compared with that run's own mean serial step (≈ 36.1–36.3 ms per token), so the ratio is taken
   within one process at one host load. Batched ms per step ÷ serial ms per token:

   | prompt | k = 2 | k = 3 | k = 4 | measured k = 4 step |
   |---|---|---|---|---|
   | P1, code | 1.522 | 2.055 | 2.682 | 97.33 ms |
   | P2, prose | 1.527 | 2.089 | 2.689 | 97.14 ms |

   Mismatches were [0, 0, 0] in every timing cell too. The pool batch grew to 16/24/32 slots,
   with all 3072 experts still pinned. The k = 1 batched path costs 1.010–1.019 serial steps.
5. **Plants.**

   | plant | K | rc | mismatches [batched, per-row, continuation] | first mismatch |
   |---|---|---|---|---|
   | skip-restore | 2 | 1 | [125, 125, 64] | Continuation, position 0 |
   | skip-restore | 4 | 1 | [246, 246, 64] | Continuation, position 0 |
   | batched-row1 | 2 | 1 | [63, 0, 0] | Batched, position 1 |
   | batched-row1 | 4 | 1 | [186, 0, 0] | Batched, position 1 |
   | batched-row1 | 1 | 0 | [0, 0, 0] | — (green control) |

   Each matches the expectation in its patch header, written before the run
   (`/var/cache/rivoli/scratch/inkling-drafting/engine/plants/`).

**D1(a) is closed: verification is exact,** so greedy identity is available as the gate.

**D1(b): a k-row step is sublinear, but far from the bytes model.** A 4-row step costs 2.68 serial
steps, against the bytes break-even of 1.57 derived above. A round pays only if it commits more
tokens than its ratio. Even at perfect acceptance the gain per round caps at:

| k | cap (k ÷ ratio) |
|---|---|
| 2 | 1.31× |
| 3 | 1.46× |
| 4 | 1.49× |

Larger k is unmeasured. The model below would give 1.64× at k = 8 and tends to 36/17.2 = 2.09×.

**Where the 2.68 goes (DERIVED; measured per kernel 2026-12-03, window 26 — see the next block).**
- **The serial profile cannot split device time.** The stock run's profile (`gpu-d1/stock-code.err`)
  gives a serial token 35.98 ms = attend 2.1 + ffn 29.4 + head 4.3 (+ other 0.2). Head is lm_head's
  0.92 GB in 4.3 ms, ≈ 214 GB/s, at the measured peak. Attention's device time lands in ffn at the
  router's blocking readback.
- **The model:** `11.2 + 7.56·u(k)/8 + 17.2·k` ms.
  - 11.2 ms is the experts-free trunk (2.41 GB) at 215 GB/s.
  - 7.56 ms is one row's experts at 215 GB/s, scaled by the measured union u(k).
  - 17.2 ms per row is the remainder, 36.0 − 18.8.

  With the measured u(k) it predicts 57.7 / 78.3 / 98.5 ms against the measured 55.0 / 74.3 /
  97.3 ms (P1, k = 2/3/4), within 6%.
- **So about 17 ms of a 36 ms serial token is per-row work the batched path still repeats k times.**
  That is the latency-bound kernels left per row (norms, sconv, the attends, message gates, router
  and small projections, residual) and their launch drain. As a count, 2,182 launches per token
  (`loom-hrx.md`) minus the 240 fp8 projections, 96 MoE kernels and the lm_head that are now
  batched leaves ≈ 1,845 per row.
- **Measuring that term per kernel is decision step 1.**

**Prompt lookup's acceptance was not measurable on these captures (measured on long captures 2026-12-03, window 25 — see the next block).** A replay of N = K = 3 lookup
(`/var/cache/rivoli/scratch/inkling-drafting/d3/lookup_sim.py`, scratch, not durable). Its method:
greedy is deterministic and the verify exact, so acceptance IS the longest common prefix with the
serial continuation, and each round is costed at the P1 ratios above. It ran over D1's P1 capture
and window 12's P2 capture and found only 6 and 2 lookup hits in 128 tokens. But neither capture
can measure lookup:
- **Both lie entirely in the model's reasoning channel** ("The user asks …"), as detokenized by
  `/var/cache/rivoli/scratch/inkling-drafting/d3/detok.py`, scratch.
- **Neither records the prompt as a lookup source.** `--dump-ids` writes a `# prompt-ids` header
  line from the commit after f422796.
- **A finding beside it:** the bench framing's comment (`crates/cli/src/bench.rs`) says
  `reasoning_effort: Some("none")` keeps the decode out of the thinking channel. On Mini it does
  not: both captures open `<|message_model|><|content_thinking|>`. Long captures must therefore run
  past the reasoning block to reach any answer that copies.

**Decision (2026-12-03): measure, then cheapen the verify, then D3.** Step 1 (measure) is DONE,
windows 25–26. rocprofv3 was broken on the box, so the per-kernel split used the `ktime` shim. Step
2's design, superseding the illustration first written here, is in the next block. Step 3 (D3)
follows it.

**Measured — prompt-lookup acceptance and the per-row cost (2026-12-03, coordinator windows
25–26, witness-clean, release, `/var/db/rivoli/inkling-2-mini-fp8-f4-art`).**

**Acceptance (window 25).**
- **Captures:** long serial runs from a stock build of 2620c3d (binary sha256 `174d31513a2f8126`),
  written with the new `# prompt-ids` line: P1 code (44 prompt + 369 generated, EOS), P2 prose
  (25 + 548), and P3, a copy-heavy module rewrite (261 + 700,
  `/var/cache/rivoli/scratch/inkling-drafting/d3/p3.txt`). Outputs:
  `/var/cache/rivoli/scratch/inkling-drafting/gpu-d3/long-*.ids`.
- **Replay:** offline over prompt and output (`d3/lookup_sim.py`, sha256 `7543db731c94810d`, its
  `run()` driven over N ∈ {2, 3} × k ∈ {2, 3, 4} by `d3/replay_grid.py`, sha256
  `9b0d77fa5eb07353`, output `d3/replay_grid.out`; scratch). Acceptance is the longest common
  prefix with the serial continuation, which the bit-exact verify makes the real rule. A position
  with no lookup hit runs a serial step. Rounds are costed at the measured ratios. Best setting
  per capture:

| capture | best speedup, measured ratios | committed per verify round at that setting | at the A+B ratios below (derived) |
|---|---|---|---|
| P1 code | 1.056× (N = 2, k = 2) | 1.74 | 1.17× (k = 4) |
| P3 module | 1.082× (N = 3, k = 2) | 1.80 | 1.21× (k = 4) |
| P2 prose | 1.003× | 1.57 | 1.01× |

At today's verify, prompt lookup is worth at most +8%, and only on copy-heavy text.

**Per-kernel device time (window 26).** rocprofv3 could not run: the `/opt/rocprofiler-therock`
install lacks `librocprof-trace-decoder.so`, a system package defect (window 25). Instead:
- **The shim, `ktime`:** an `LD_PRELOAD` shim
  (`/var/cache/rivoli/scratch/inkling-drafting/ktime/ktime.c`, sha256 `1e45a5f816405d44`; built
  `libktime.so` sha256 `4cfd5b63c09e32c5`) brackets every `hipModuleLaunchKernel` with an event
  pair on its stream. Every launch here is on the null stream (`module.rs`).
- **Its self-check:** `ktime/check.sh` asserts exact per-name counts and sums on a mock HIP across a
  mid-run fold, and requires a planted dropped final fold to fail. It exits 0.
- **Values unchanged:** the probe stayed exact under it, mismatches [0, 0, 0] at k = 2 and 4.
- **Its cost, approximately:** the shim run's own wall is 48.3 ms per token. Against the unshimmed
  36.1 ms, that is ≈ 5.6 µs on each of 2,180 launches, which "net" below subtracts. That baseline
  is NOT paired: it comes from window 23 at 128 tokens, while this run decoded 64 at context ≤ 108,
  where the unshimmed token is faster. So 5.6 µs may be too small, and net too high. Net is an
  estimate of unknown sign. A same-window A-vs-A with and without the shim is owed (GPU).
  (PAID 2026-12-03, window 27: 5.88 µs per launch, within that window's own ±0.28 µs plain-run
  spread of 5.58. `ktime_rank.py` was since parametrized on the two walls (now sha256
  `df40fc1cf4cb9ae2`); this table's output still reproduces with walls 48.271 / 36.1.)

Stock serial, per forward (107 forwards = 44 prefill + 63 decode, all at context ≤ 108, so the
attends are short-context figures). From `d3/ktime_rank.py` (sha256 `8841c31a13aa8f02`) →
`d3/ktime_rank.out`; nets are signed:

| per-row kernel | launches/fwd | bracketed ms | net ms |
|---|---|---|---|
| `sink_attend` (48 token + 120 block-residual attends, one kernel name) | 168 | 5.45 | 4.51 |
| `gemv_bf16` small projections (router, message gates, rel, sink, taps; lm_head's 64 calls removed) | 448 | 3.86 | 1.36 |
| `rmsnorm_single` + `rmsnorm_weightless_batch` | 418 | 3.41 | 1.08 |
| `gemm_bf16` (rel logits) | 48 | 0.92 | 0.65 |
| `sconv`, `sconv_dynamic` | 192 | 1.21 | 0.14 |
| elementwise tail and minor kernels | 570 | 3.26 | 0.08 |
| **total per-row** | **1,844** | **18.12** | **7.82** |

**Reconciliation (derived).** Net of the inflation, the heavy readers the verify already batches
take 16.5 ms per forward (fp8 projections and MoE), plus lm_head's 3.9 ms per decode forward, plus
the 7.8 ms of per-row kernels. Of the unshimmed 36.1 ms, that leaves ≈ 7.9 ms outside any kernel,
with the same unpaired-baseline uncertainty as net. That time is launch issue gaps, the
device-to-device bank copies (458 per forward by a code census of the copy call sites, not
measured) and 48 router readbacks. The bracketed span minus sum is 7.7 ms; it excludes the gaps
between fold batches, and its direction under the shim is undetermined. So the per-row term the
verify repeats k times is ≈ 7.8 ms of small-kernel work, more than half of it the attends, plus
much of the ≈ 8 ms outside kernels. That is consistent with the derived 17.2 ms per row.

**The batched step (k = 4).**
- `gemv_fp8_r4` costs 35.9 µs against 34.9 µs at one row, and lm_head 3.91 ms at nrow = 4. Both
  amortize.
- The k-row MoE does not: `moe_*_f4_*_f32_r4` cost 0.71 ms per visit, 3.43× the stock run's
  one-row 0.207 ms, where the union's bytes predict 2.43×.
- The kernel computes `h` for all k rows of every union expert, and every row's down dot, skipping
  only the accumulation where w = 0 (`crates/kernels/src/moe.rs` `gate_up`/`down`). That makes
  ≈ 78 expert-rows per visit where 32 are routed. That this wasted compute accounts for the excess
  is INFERRED, not measured.

**The cheaper-verify design this implies (2026-12-03; every number DERIVED, each stage to be
measured with the probe under `ktime`):**
- **B1, engine-only, existing proven kernels, first.** Batch the small bf16 projections
  through `gemv_bf16` nrow = k: the router, with ONE readback per visit for all k rows, the
  message gates, and the rel/sink/tap projections. Then the rel logits through `gemm_bf16` at
  m = 24k, after a per-element identity check. This targets 496 launches per row, and part of
  the bank copies and readbacks.
  BUILT 2026-12-03, in the commit that adds this note: all of the above,
  rel logits included, argued per-element identical from `gemm_bf16`'s source
  (`crates/engine/src/inkling/attention.rs` header). Batching saves 448 small GEMVs, 48 rel-logit
  GEMMs and 48 blocking router readbacks per extra row per forward. (MEASURED 2026-12-03, window
  27: bit-exact; 1.461 / 1.931 / 2.483 — see "Measured — B1" below.)
- **A, row-sparse MoE union, if D3 settles on k > 2.** Launch each union expert only for the rows
  that routed to it, bucketed by row count, with per-row `x` and `h` addressing. That is a new
  kernel ABI, owed row suites, plants and bit-identity rows. Each row's dot keeps its order, so
  identity is expected but must be shown. One row's MoE runs at ≈ 163 GB/s (33.8 MB in
  0.207 ms), so the 82 MB union should take ≈ 0.50–0.55 ms per visit, against 0.71 ms today:
  saving ≈ 8–10 ms per k = 4 step. At k = 2, 53.8 MB against the measured 0.384 ms per visit
  saves ≈ 1–3 ms (one sampled step). (CORRECTED 2026-12-03: window 26's 15-step k = 2 sample is
  0.353 ms per visit, so the k = 2 saving is ≈ 1 ms — see "Measured — B1".)
- **B2, only on the owner's go:** a k-row block-residual attend (120 of the 168 attend launches per
  row; one launch over the k rows' own banks). The norms, the elementwise tail and `sconv` hold
  ≈ 1.3 ms of net work per row together, and the token attend's KV reads do not amortize. Kernels
  for those are not worth their suites yet. (REVISED 2026-12-03 after B1: their launches still cost
  up to ≈ 4.4 ms of non-kernel time per extra row, so the A + B projection below needs B2 widened
  to them, plus the bank-copy batching — see "Measured — B1".)
- **Expected with A + B.** Assume ≈ 5 ms per extra row survives (an assumption: chiefly the token
  attends at longer context) plus the union's extra experts at 163 GB/s:
  - k = 2 ≈ 36.1 + 5.9 + 5 = 47.0 ms → **1.30**;
  - k = 3 ≈ 56.5 ms → **1.565**;
  - k = 4 ≈ 36.1 + 14.2 + 15 = 65.3 ms → **1.81**.

  At those ratios prompt lookup reaches 1.17×, 1.21× and 1.01× (the table above).
- **The owner's scope call.** The same ≈ 8 ms of launch gaps and copies per row also bounds serial
  decode. Fusing the per-row chain would speed EVERY token, verify rows included, but it shrinks
  the serial denominator too, so it may not improve the verify RATIO. Batching across k rows helps
  only the verify. Which to do first is the owner's decision.

**Measured — B1 (2026-12-03, coordinator window 27, commit c01ea4f, witness-clean; binaries from a
clean archive of c01ea4f, release verify sha256 `9e9f1dff…`, stock `d66af924…`; outputs
`/var/cache/rivoli/scratch/inkling-drafting/gpu-b1/`, `/var/cache/rivoli/scratch/loom-hrx/window27.log`).**
1. **The serial path is unchanged.** Stock P1 ids (128 tokens) are IDENTICAL to the recorded
   `gpu/mini-code.ids`.
2. **The verify is still bit-exact.** Dev, K = 1–4 × P1/P2: all 8 cells rc 0, mismatches
   [0, 0, 0], examined counts exact.
3. **Ratios** (release; one run per cell, batched ms per step ÷ that run's serial ms per token,
   ≈ 36.1 ms at 128 tokens). The pre-B1 row is window 23's (`gpu-d1/`); its 55.0 ms is derived
   (1.522 × 36.1), the others measured. P1 against P2 differ by up to 0.034 in window 23 and 0.026
   in window 27, so the k = 2 change (0.061) is about twice that spread.

   | prompt | k = 2 | k = 3 | k = 4 |
   |---|---|---|---|
   | P1 code | 1.461 (52.8 ms) | 1.931 | 2.483 (89.8 ms) |
   | P2 prose | 1.470 | 1.939 | 2.457 |
   | pre-B1, P1 | 1.522 (55.0 ms) | 2.055 | 2.682 (97.3 ms) |

   **At B1's measured ratios, replayed prompt lookup reaches 1.073× / 1.102× / 1.006×** on code /
   module / prose (pre-B1 1.056× / 1.082× / 1.003×). The replay is `d3/replay_tables.py` (sha256
   `87f8fe6c2380e320`), output `d3/replay_tables.out`.
4. **Plants, each as its patch header predicted** (`engine/plants/`, headers written before the
   run). skip-restore and batched-row1 reproduce window 24's vectors exactly. New: router-row1 and
   sink-row1 each give [63, 0, 0] at K = 2 and [186, 0, 0] at K = 4 (rc 1, first Batched at
   position 1), and rc 0 [0, 0, 0] at K = 1.
5. **The shim pair** (5.88 µs per launch; see the window-26 note above). Re-derived with it from
   this window's shimmed stock run (`d3/ktime_rank.py`, sha256
   `df40fc1cf4cb9ae2`, given the two walls; output `d3/ktime_rank_b1.out`), the serial per-row
   kernels do 7.27 ms of net work per forward: attends 4.44, small projections 1.21, norms 0.95,
   rel logits 0.66, the rest ≈ 0.

**What B1 bought, and what an extra row now costs (DERIVED from the above).**
- **The saving.** Normalized by each run's serial step, B1 took ≈ 2.2 ms off a k = 2 step and
  ≈ 7.2 ms off a k = 4 step. That is ≈ 4.4–4.8 µs for each removed launch-plus-its-share-of-the-48
  removed readbacks.
- **The cost of an extra row is now** 16.7 ms (k = 2) to 17.9 ms (k = 4).
- **The k-row MoE's share.** At k = 4 it costs (0.710 − 0.207) ms per visit × 48 ÷ 3 = 8.1 ms per
  extra row (bracketed means; the stock one-row 0.207 ms reproduces in this window). Union bytes
  predict 2.43× one row against the measured 3.43×, so ≈ 3.3 ms of that is unrouted-row compute
  at bracketed rates (≈ 3.6 ms if the union's bytes are priced at the shim-net ≈ 173 GB/s). At k = 2, window 26's 15-step sample (0.353 ms per visit against 0.214 one-row in the
  same run) gives ≈ 6.7 ms per extra row, of which only ≈ 0.6–1.1 ms is waste.
- **The remainder is the per-row chain:** ≈ 9.8 ms per extra row at k = 4.
  - ≈ 5.4 ms is net kernel work, mostly `sink_attend` (4.44 ms; token and block-residual attends
    share one kernel name, so their split is not measured).
  - That leaves ≈ 4.4 ms for the ≈ 1,350 launches still issued per row plus the bank copies, an
    average of at most ≈ 3.3 µs per launch with the copies free.

**What that says about A and B2, and what is cheaper.**
- **A (row-sparse MoE).** It removes ≈ 3.3–3.6 ms per extra row at k = 4 and ≈ 1 ms at k = 2.
  - Ratios ≈ 1.44 / 1.79 / 2.20. The k = 3 figure rests on a one-step window-26 r3 sample.
  - Lookup → 1.097× / 1.138× / 1.007×.
  - So a new kernel ABI buys ≈ 2–4 points of lookup speedup, and only at k ≥ 3.
- **B2 widened plus the bank-copy batching, at their combined bound.** Together they can remove at
  most the ≈ 4.4 ms of non-kernel time per extra row (B2 widened to the norms, elementwise kernels
  and `sconv`; the copies batched across contiguous row slots), not the attends' work. With A, the
  per-row chain falls to its ≈ 5.4 ms of net kernel work:
  - ratios ≈ 1.31 / 1.55 / 1.83;
  - lookup → 1.164× / 1.209× / 1.014× (`d3/replay_tables.py`). This restates the design block's
    1.30 / 1.57 / 1.81, which needs that widening.
- **The cheapest remaining candidate is the bank-copy batching:** engine-only, 458 copies per
  forward per row by code census, cost unmeasured.
- **The serial token pays the same chain:** 35.3 ms, of which ≈ 20 ms is the heavy readers.

### D2 — rollback

Rejected rows must leave no trace: KV appends, short-conv state, the prompt cache. (Corrected
2026-12-01, from D1's Result: there is no sliding-window ring — the KV cache is linear, so rows
past the accepted prefix are simply overwritten — and the loop's per-pass states are per position,
so they need no rollback. The four conv windows per cache layer are 79,872 B on Mini,
`(2·8·128 + 2·2304) channels × 3 taps × 4 B`, so 3.66 MiB over the 48 cache layers to snapshot.) A rollback gate: decode N tokens with forced rejections
at every position class (first row, middle, last, all rejected) and require the subsequent ids to
equal a serial run's. **Fails if** some state cannot be rolled back without a full recompute —
then the price of that recompute enters D4's arithmetic.

### D3 — prompt lookup (no drafter needed)

When the last N generated tokens occur earlier in the context, propose the K that followed
(halogen's default N = K = 3), verify via D1, keep D2's rollback. Gate: ids identical to serial
greedy on every case of a fixed prompt set that includes copy-heavy (code edit, tool call) and
copy-free (prose) shapes, with the acceptance count and the scored-case count printed (an
examined count that can reach zero is not a gate).

### D4 — the drafter in the engine

Converter carries `mtp.safetensors` (its precision a measured choice: bf16 first, a smaller format
only under the paired-dNLL-free gate that matters here — acceptance rate, since the drafter cannot
change the text). Drafter forward scored against D0's goldens. The speculative loop: draft a block,
verify via D1, accept the longest agreeing prefix, roll back via D2. Gates: ids identical to serial
greedy on Mini AND Small across the prompt set; acceptance (tokens committed per round) printed
with its count; release tok/s A/B against serial, interleaved, witnessed, both members; on Small,
bytes read per committed token measured, because verifying k rows reads the union of their
experts.

### D5 — legality and docs

`INKLING_MTP_NOT_LOADED` replaced by whatever is true after D1–D4, its fragments re-asserted by the
smoke scripts; `inkling2-architecture.md` and `inkling2-port.md` corrected in place.

## What would make this whole plan wrong

- Verification is not exact on this model (D1a): greedy identity is then unavailable as a gate,
  and speculation would change text — a P4 violation unless re-specified.
- A k-row step is not cheaper than k steps (D1b): drafting cannot pay.
- The drafter's acceptance on rivoli's numerics is low enough that the drafter's own cost eats
  the gain.
- On Small, the union of experts across k rows makes bytes per committed token worse than serial.

## Ownership

Lanes: D0 (oracle), D1–D3 (engine), D4 (converter + kernels + engine). The coordinator holds
the GPU lease (`gpu-measure` skill) and the merge recommendation; the owner decides merges.
