---
status: live
scope: inkling
verdict: OPEN, plan only (2026-12-01). Speculative decoding for Inkling 2, Mini first — the vendor's own DSpark/DFlare block drafter (mtp.safetensors, 54 BF16 tensors, 3 layers, block_size 8, context K/V from target layers [5, 23, 41, 48], a Markov RNN head) plus prompt lookup, verified in one multi-row forward, with decoded ids identical to serial greedy as the gate. Motivated by halogen serving Mini at about 54 tok/s with this head against rivoli's 29.1 serial (reference/halogen-flash-server.md). The stage-1 question is whether the existing legality refusal is right that Mini's looped recurrence cannot be verified as a batch; a well-evidenced NO is a successful outcome.
---

# Speculative decoding for Inkling 2

**Status: plan, not started.** A hypothesis to test, not a spec to satisfy. Every stage below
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
  the loop, not widen a batch." Claim (2) is UNTESTED: prefill already runs many positions through
  the looped layers in one pass.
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

### D2 — rollback

Rejected rows must leave no trace: KV appends, the sliding-window ring, short-conv state, the
loop's per-pass states, the prompt cache. A rollback gate: decode N tokens with forced rejections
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
