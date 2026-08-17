---
status: live
scope: engine
verdict: M12 GLM speculative decode is HOST-COMPLETE and DEVICE-OWED: the MTP head rides checkpoint layer 78 through the ordinary MoE path, the two-row verify pass cost the MAXROW dimension nothing (not one buffer or kernel changed width), --mtp/--mtp-min-conf are wired, GLM's legality cell is Support and Glimmer's MTP refusal split off into its own DFlash-shaped const. Three findings the port produced: the head's KV row 0 was uninitialised device memory in the reference and is now zeroed; --mtp with --trace is refused because a rejected draft's picks would enter the residency capture for a token never decoded; and the GLM pin over-reserves ~465 MiB on EVERY run because resident_bytes counts the whole safetensors including the head, which is named here and deliberately not fixed inside a feature commit. Review caught a HIGH defect the port inherited verbatim from old: -- the accept arm's two-row draft needs one KV row more than the verify pass that fed it, so a run at --ctx == prompt+ngen aborted after a full decode; next_draft now declines and a smoke cell drives the exact fit. Four gates proven red, three device gates owed -- and they are blocked behind a precondition, because GLM teacher-forced scoring does not reproduce itself run to run (555/762 NLL positions differ) while Glimmer and V4 do, so 'ids byte-identical with and without --mtp' is not yet a meaningful claim. The 53.5%-vs-0.0% concat order and the R=2-over-R=3 choice are preserved from the reference and NOT re-measured here.
---

# Post-rewrite feature wave (M10-M19)

One section per milestone, appended by whichever track lands it. The plan is
`~/.claude/plans/let-s-start-from-the-buzzing-nova.md`; this file records what the tracks
actually FOUND, which is a different document.

## M12 — GLM speculative decode (MTP), landed 2026-08-17

**What it is.** `--mtp` draws a draft token from the checkpoint's multi-token-prediction head
and verifies it against the real model in ONE two-row pass. Row 0's logits give the true token
at `pos+1`; row 1's give the true token at `pos+2`, valid only if the draft row 1 was computed
from turns out to have been right — which is exactly what comparing row 0's answer to the
draft tests. So the verify pass DECIDES, and the emitted ids are the greedy ids either way.

### What was already there, and what was missing

Everything except the engine. The head is in the artifact in both formats (`L78.vq3`,
`L78.i4`, plus all twenty of its tensors in `resident.safetensors` — verified by reading the
safetensors header, not by trusting the manifest). `MAXROW = 2` and every scratch buffer,
`argmax_rows`, `Rows { pos, nrow }` and the pool's `slots = top_k * MAXROW + n_shared` were
already the two-row shape. **The rows dimension cost nothing to spend: not one buffer, kernel
or bound changed width in this milestone.** That was the bet M4 made and it paid.

### Three findings the port produced

**1. The head's KV row 0 was uninitialised device memory in the reference, and still would
have been here.** The head's element at position `p` consumes `(h_{p-1}, emb(t_p))`, so
position 0 has no element and nothing ever writes that row — yet `attend` reads `0..pos+1`
uniformly and therefore reads it on every single draft. `hipMalloc` does not zero. It could
never change OUTPUT (a draft is a proposal; the verify pass decides), which is why it survived
a shipped 1.108x in the old tree, but a non-finite value there reaches `top1_prob` through the
head's logits and `argmax_rows` would fail the whole run on it. Fixed by zeroing the head's
three KV slabs at allocation — a defined constant instead of the allocator's leftovers.

**2. `--mtp` with `--trace` is now refused, and it is a content argument rather than an
exclusivity one.** A v2 trace records the routed-expert access stream for the offline
residency sim. Under speculation the draft head's 8 picks appear in it as a real layer's, and
a REJECTED draft's picks are recorded for a token the run never decoded — a stream no
sequential decode can produce. The reference engine refused the pair too; the reason written
down here is the one that survives the question "why not just filter layer 78 out?".

**3. The GLM pin over-reserves ~465 MiB on every run, `--mtp` or not.** `resident_bytes` takes
the WHOLE of `resident.safetensors` as its total, and that file carries the MTP head's tensors
whether or not the run places them — `eh_proj` alone is `[6144, 12288]` f32. `DeviceTier::new`
allocates the total, so those bytes come out of the expert pool. NAMED AND NOT FIXED here:
making the total per-tensor would move the partition of every existing GLM run, which is a
baseline change and belongs in its own commit measured against
`docs/measurement/baseline-2026-08-16.md`.

**4. The accept arm drafts one KV row past the verify pass that fed it, and `old:` never
guarded it.** On an accepted draft the head must produce TWO elements — the filler at `pos+1`
that the accepted jump would otherwise leave as a hole, and the real next draft at `pos+2` —
so it is a two-row head pass at `pos+1` needing `pos + 3 <= max_ctx`, while the verify pass
that produced it needed only `pos + 2`. `--bench`'s door admits `--ctx == prompt + ngen`,
which is the value its own refusal message teaches a user to compute, so a run at an exact fit
aborted on its FINAL accepted step and threw away a completed decode. `old:src/gpu.rs:3261`
has the identical unguarded call and never met the case, because it had no door shaped like
this one. Found by review, not by running. `next_draft` now declines rather than failing —
correct rather than merely safe, because at that point the loop has at most one token left and
a draft that cannot be spent leaves no hole to fill.

### Two measured facts from the reference that this port preserves

- The head's entry is `x <- eh_proj·[enorm(emb(tok)) ‖ hnorm(h)]` with **the embedding half
  FIRST**. Not documented anywhere in the artifact; measured at 53.5% acceptance in that order
  and **0.0%** swapped, over 63 drafts. The 0% arm is what makes 53.5% readable as "the head
  works" rather than "the metric is loose".
- **R = 2, not 3.** Chained depth-2 drafts accept at 4.4% on this artifact (GLM-5.2 ships
  `num_nextn_predict_layers = 1`), so a three-row pass verifies 1.535 tokens against 1.559 for
  two — more rows for fewer tokens.

Both are the REFERENCE ENGINE's numbers. Neither has been re-measured in this tree.

### The economics, which are a hypothesis under test

A two-row verify pass launches the UNION of both rows' expert picks — ~14.5 against 9,
measured, so 1.61x the weight reads — and the blended verify cost is 1.53x, putting break-even
near **53% acceptance** against a measured 42–54%. That is why the confidence gate exists at
all: ungated, the reference measured **0.93–0.95x**, a LOSS. At `--mtp-min-conf 0.8` it
measured **1.108x** with byte-identical output. `--mtp` therefore ships OPT-IN in this commit;
the default flip is owner decision Q4's, behind a >=1.05x gate measured HERE.

### One thing that may move the reference's numbers

The head's KV row 0 is now a defined ZERO entry where the reference had allocator leftovers,
and `attend` reads it on every draft. Every draft therefore attends over a phantom position
whose key scores 0 and whose value is 0 — output-neutral, strictly better than reading
garbage, but a different head input distribution than either the reference had or a
contiguous packing would give. **Do not assume 53.5% acceptance or 1.108x reproduce
numerically.** That is one more reason the economics gate has to be measured in this tree.

### What the review round changed

Three read-only reviewers (correctness, simplicity, project-standards) read the diff before it
was offered. The record is `docs/measurement/gate-red-proofs.md` §7f; the summary is that the
two things they caught that the tests could not were **a claim** and **a boundary**:

- the HIGH context-ceiling abort above, which no existing cell reaches because the smoke runs
  32 tokens into a 4096-token context;
- `top1_prob`'s comment asserting a guarantee `argmax_rows` does not give — this repo's named
  most common finding, found by reading the claim against the code it described.

The simplicity pass removed a parameter and a runtime cross-check by making the pin's `mtp`
`Option` carry the gate threshold: "the head is placed" and "this run speculates" are one
startup answer, and holding them apart bought only something to check.

### Status: host-complete, device-owed

See `docs/measurement/gate-red-proofs.md` §7 for the four gates proven red and the two that
are owed. The blocking precondition is not about MTP at all: **GLM's decode may not be
reproducible run to run.** Teacher-forced scoring twice with identical flags differs at 555 of
762 NLL positions, while the same harness on Glimmer (fully resident, nothing streamed) is
byte-identical and DeepSeek-V4 at 97% hit dumps byte-identical ids. The losslessness gate
compares two runs' ids, so it means nothing until a plain `--bench --dump-ids` control says
greedy decode reproduces itself at the budget the economics arms will use. Evidence so far
localises the wobble to the expert-streaming path and no further; the split between arena
relocation and the MoE kernels is NOT made.
