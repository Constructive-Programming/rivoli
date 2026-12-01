---
status: live
scope: inkling
verdict: OPEN, plan only (2026-12-01). Native NVFP4 routed experts for Inkling 2 Mini — store and compute the vendor's NVFP4 values for layers 0–19 verbatim (4-bit e2m1 values, an e4m3 scale every 16, one fp32 factor per expert) and the vendor's MXFP8 for layers 20–23 verbatim, instead of today's NVFP4-to-MXFP8-to-fp4 double re-quantization. Expected to be a FIDELITY gain (paired dNLL against the vendor's own values) at a small byte cost (about 4.5 vs 4.25 bits a weight), not a speed gain; a measured no-quality-gain result is a successful outcome.
---

# Native NVFP4 experts for Inkling 2 Mini

**Status: plan, not started.** A hypothesis to test, not a spec to satisfy.

## Why

The vendor ships Mini's routed experts as NVFP4 (layers 0–19: packed e2m1, an e4m3 block scale
per 16 values, one amax-derived factor per expert) and MXFP8 (layers 20–23). rivoli's converter
decodes the NVFP4 layers and re-quantizes them row-wise to MXFP8 (`convert_inkling.rs`,
`requantize_nvfp4`), and the served `inkling-2-mini-fp8-f4-art` then re-quantizes MXFP8 to fp4
(`f4_source.chain`: "mxfp8 -> fp4 (quantize)"). halogen serves the vendor's values verbatim
(`docs/reference/halogen-flash-server.md`). Two lossy steps sit between the vendor's weights and
rivoli's arithmetic; this removes them.

**What it is not:** a speed lever. NVFP4 carries about 4.5 bits a weight against the f4
container's about 4.25, so the routed bytes a token reads go UP slightly (P5). The case for it is
fidelity, and it must be measured, not assumed — if the double re-quantization costs nothing
measurable, that is the result.

## What exists

- `rivoli_artifact::inkling_dequant::{Nvfp4, Mxfp8}`: the converter's decoders, gated against the
  first-party dequant at S2 (`inkling2-port.md`).
- `nvfp4_dequant` kernel (`crates/backend/src/launch/activation.rs`), oracle-validated, no C twin
  (`kernel_inkling_dequant.rs`) — a dequant, not a GEMV.
- The routed expert range kernels the engine runs today: `moe_expert_range_mxfp8_situ` and
  `moe_expert_range_f4_situ_f32` (`inkling/moe_mxfp8.rs`), and the pool's per-ARTIFACT format
  (`RoutedFmt`), not per-layer.

## Stages

### N0 — the oracle and its tolerance (runs first)

A CPU reference for an NVFP4 expert GEMV (gate_up with the SiTU-GLU softcaps, then down, weighted
accumulate) built from the first-party dequant semantics the S2 gate already pins, scored against
the first-party reference stack on real Mini expert bytes. Tolerance measured from fp32 floors on
≥ 2 weight draws BEFORE the kernel exists. A defect matrix: scale applied per 32 instead of 16,
the per-expert factor dropped, the e4m3 scale read as ue8m0, the nibble order swapped — each must
redden, and the inputs must be shown adversarial first (a plant whose data cannot distinguish the
versions proves nothing).

### N1 — the container

The converter emits layers 0–19 as NVFP4 bytes verbatim and layers 20–23 as MXFP8 bytes verbatim,
each layer naming its own format; manifest and pin plumbing; census gates that the bytes on disk
equal the vendor's bytes (a hash per tensor, not a decode-and-compare). The open design question:
the routed pool's format is per artifact today — per-layer formats need either a per-layer
`RoutedFmt` or two pools. Pick the smaller change that keeps the pool's slot arithmetic exact.

### N2 — the kernel

`moe_expert_range_nvfp4_situ` (or the f4 kernel generalised, if the scale-per-16 and per-expert
factor fit its shape without a cost to the f4 path), scored by N0's oracle; kernel census and
inventory rows (`kernel_coverage.rs`, `docs/reference/kernel-inventory.md`); the launcher census's
production-caller row.

### N3 — the engine and the measurement

Per-layer dispatch in `moe_mxfp8.rs`. Gates and numbers:
- Inkling device suites, plus a cross-check against the bf16-dequantized vendor experts like
  `inkling_small_mxfp8.rs`'s (the only independent reference that path has, `loom-hrx.md` Step A).
- **Quality:** paired dNLL of the native artifact against the f4 artifact and against the
  bf16-dequantized vendor values, with an A-vs-A control first; an interval straddling zero is
  inconclusive, not a pass.
- **Speed:** release tok/s, interleaved, witnessed, against the f4 artifact; the expected sign is
  slightly negative, and the size of that cost is the number the owner trades against N3's
  quality figure.

## What would make this plan wrong

- The double re-quantization is already below the A-vs-A floor in paired dNLL: no fidelity to win.
- The NVFP4 kernel costs more than its bytes predict (scale-per-16 decode overhead), turning a
  small byte cost into a large time cost.
- Per-layer formats cannot be added to the pool without disturbing the streamed (Small) path.

## Ownership

Lanes: N0 (oracle), N1 (artifact), N2–N3 (kernel + engine). The coordinator holds the GPU lease
and the merge recommendation; the owner decides merges.
