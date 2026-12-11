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

Each release publishes a ROCm image with `rivoli` and every offline converter to GitHub
Packages, and a binary tarball of the same programs on the
[releases page](https://github.com/Constructive-Programming/rivoli/releases). Both embed
kernels for the unified-memory APU (`gfx1151`) and an optional secondary card (`gfx1010`);
`rivoli --version` names them.

```bash
docker pull ghcr.io/constructive-programming/rivoli:latest
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined \
  -v /var/db/rivoli:/models:ro ghcr.io/constructive-programming/rivoli:latest \
  /models/inkling-2-small-fp8-f4-art --max-mem 100 --bench 64
```

`--security-opt seccomp=unconfined` is required: the NVMe streamer uses io_uring, which
Docker's default seccomp profile denies. Converters run from the same image with `--entrypoint`, for example
`--entrypoint convert_v41`. The tarball needs glibc 2.39 or newer and a ROCm 7 runtime
(`libamdhip64.so.7`) on the host. To build the image yourself, `docker build -t rivoli .`
from the repository root.

To put several models behind one OpenAI endpoint, with swapping, idle unload and a clean
SIGTERM path, run rivoli as a llama-swap backend: see
[Running behind llama-swap](llama-swap.md) for the verified `config.yaml` and the one
constraint that shapes it (rivoli's `--max-mem` is a literal GPU-memory claim, so it cannot
share the device with another loaded model).
