# Building

## Requirements

- A ROCm unified memory system (an AMD APU), with ROCm's device bitcode (`ocml.bc` and friends)
  and `libamdhip64`.
- `rustup`, with the nightly toolchain pinned in `crates/kernels/rust-toolchain.toml` for
  the device crate.
- Fast NVMe for the streamed weights.
- Optional: a second, discrete ROCm GPU (tested with an RX 5700, `gfx1010`). rivoli finds it
  at startup and uses its VRAM for part of the pin or for a speculative drafter;
  `--no-secondary-gpu` turns that off.

The default build **is** the ROCm build: `default = ["rocm"]` everywhere. The deviceless
build, which is what CI runs, is `--no-default-features`.

## Commands

```bash
git clone https://github.com/Constructive-Programming/rivoli
cd rivoli

# Deviceless tests (safe anywhere, what CI runs)
cargo test --workspace --no-default-features

# Full battery, host and device. Device suites must run single-threaded.
cargo test --workspace -- --test-threads=1

# Release build: for benchmarks and performance work only
cargo build --release
```

A run that is not timing something should use the dev profile: release builds compile out
every `debug_assert!`.

## Running

```bash
# Decode 64 tokens and print the text plus a DECODE timing line
rivoli /path/to/artifact --bench 64

# Serve an OpenAI-compatible API (/v1/models, chat completions, SSE streaming, /health)
rivoli /path/to/artifact --port 8080

# DeepSeek-V4.1 with lossless DSpark speculative decoding on the secondary GPU
rivoli /path/to/v41-artifact --dspark /path/to/dspark-artifact --port 8080
```

Without `--max-mem`, the memory budget is sized from free memory at startup, minus 16 GiB.
With it, the number is taken literally as GiB of GPU memory.

Artifacts are built from Hugging Face checkpoints with the per-model `convert_*` binaries
(`convert_v41_dspark` builds the DSpark drafter artifact).

## Container image

The release workflow builds a ROCm (`gfx1151`) image containing `rivoli` and the offline
converters, and publishes it to GitHub Packages as
`ghcr.io/constructive-programming/rivoli:<tag>` when a version tag (`vX.Y.Z`) is pushed. No
release has been published through it yet, so for now build the image from the repository's
`Dockerfile`. The image does not yet include the DeepSeek-V4.1 converters (`convert_v41`,
`convert_v41_dspark`).

```bash
docker build -t rivoli .
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  -v /var/db/rivoli:/models:ro rivoli \
  /models/inkling-2-small-fp8-f4-art --max-mem 100 --bench 64
```

To put several models behind one OpenAI endpoint, with swapping, idle unload and a clean
SIGTERM path, run rivoli as a llama-swap backend: see
[Running behind llama-swap](llama-swap.md) for the verified `config.yaml` and the one
constraint that shapes it (rivoli's `--max-mem` is a literal GPU-memory claim, so it cannot
share the device with another loaded model).
