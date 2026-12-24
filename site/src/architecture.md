# Architecture

rivoli is a Rust workspace with one backend, HIP/ROCm. Its crates are the layering: crate
edges are the only layering Rust enforces, so the boundaries that matter are crates. Seven
crates are workspace members; the eighth, the device kernels, builds on its own pinned
nightly toolchain and is compiled by the backend's build script.

| crate | is | depends on |
|---|---|---|
| `rivoli-core` | pure planning: residency, spans, legality, gates, tolerances | nothing |
| `rivoli-artifact` | formats, per-model configs, sniffing, tokenizer, converters | core |
| `rivoli-oracles` | frozen references, golden container, anchor readers | core, artifact |
| `rivoli-abi` | the types and launch geometry that cross the kernel boundary; `no_std`, no dependencies | nothing |
| `rivoli-kernels` | the GPU kernels in Rust, for `amdgcn-amd-amdhsa`; not a workspace member | abi |
| `rivoli-backend` | the waist: HIP streams and launchers, with the kernels embedded as one code object; owns `rocm` | abi |
| `rivoli-engine` | the interpreter: fetch, executors, per-architecture loops | core, artifact, oracles, backend |
| `rivoli` (cli) | thin `main`, `serve` and tool binaries | engine (plus core, artifact, backend) |

## Pure core, imperative shell

`rivoli-core` is total functions over plain data. It emits values (directives, spans,
verdicts) and never acts. `rivoli-engine` is the interpreter that spends those values on
the device. Nothing in core can name a stream, a pointer or a weight format, and the
dependency graph enforces it. That is what makes "residency selects arithmetic" impossible
to write here, rather than merely tested against.

## Types carry the rules

- **Newtypes for units.** Bytes, tokens, layers and expert ids are never bare `usize`.
- **Typestate for lifecycles.** A fetch ticket is consumed by waiting on it, a writer is
  sealed, and an unloaded artifact is a different type from a loaded one.
- **No panicking shortcuts.** `unwrap` and `expect` are denied across the workspace.

## Kernels in Rust

The device kernels are written in Rust (`crates/kernels`) and built with a pinned nightly
toolchain against ROCm's device bitcode. hipcc is not a build input. Both sides of the
kernel boundary compile the same `rivoli-abi` crate, so a struct or a launch constant has
one definition rather than a host copy and a device copy that can drift. Every kernel
ported from the original HIP C++ is checked bit-for-bit against it at a pinned tag. Kernels
written since have no C++ twin and are scored by oracles instead: multi-row kernels must
match their single-row launches bit for bit, and the matrix-core (WMMA) prefill kernels must
stay within a measured accumulator bound of an f64 reference.

## The artifact is the model

`rivoli <artifact>` takes a converted artifact directory: a manifest, codebooks, resident
tensors, per-layer expert files and a tokenizer. The artifact names its own architecture.
CLI flags are checked against it at startup, and an illegal one is refused with the reason.

## Heterogeneous secondary-GPU offload

The primary GPU is always the unified-memory APU. When a second supported ROCm GPU is
present (such as a discrete RX 5700 `gfx1010` over USB4 beside a `gfx1151` APU), rivoli
finds it at startup and uses its VRAM as extra pin space. `rivoli-core::secondary::plan_tail`
places `lm_head` there (and, on dense models, a contiguous tail of trailing layers), with
one peer transfer per token. On DeepSeek-V4.1 and Inkling 2 Small the remaining VRAM can
also pin routed experts, merged back bit-exactly. Both architectures are compiled into the
same Rust kernel binary and dispatched per device; `--no-secondary-gpu` keeps a run on the
primary alone.

The secondary card also hosts speculative drafters: Muse Glimmer's DFlash drafter
(`--mtp`) and DeepSeek-V4.1's DSpark drafter (`--dspark`). A DSpark run reserves the card's
memory for the drafter, so the target's own secondary offload is off for that run. Qwen4-35B-A3B drafts with its
checkpoint's own extra layer (`--mtp`) on the primary.
