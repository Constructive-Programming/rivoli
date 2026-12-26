# rivoli

**Decode frontier LLMs bigger than memory on one AMD Strix Halo.** Weights stream from
NVMe **overlapped with ROCm compute** over unified LPDDR5 (GTT). The overlap is the
whole design: a model that fits in memory is the trivial case of the streaming path, and
one that does not is this engine's reason to exist.

Website: [rivoli.constructive.dev](https://rivoli.constructive.dev) ·
Container packages: [`ghcr.io/constructive-programming/rivoli`](https://github.com/Constructive-Programming/rivoli/pkgs/container/rivoli)

Target box: AMD Strix Halo APU (`gfx1151`, Radeon 8060S), 128 GiB unified LPDDR5 (~100 GiB
practical decode budget), dual-NVMe btrfs RAID0 (~14 GB/s O_DIRECT), Rust + HIP/ROCm
with every GPU kernel compiled in Rust on `amdgcn-amd-amdhsa` (no `hipcc` build
dependency).

## Supported models & witnessed speeds

The artifact IS the model — convert a Hugging Face checkpoint once, and `rivoli <dir>`
sniffs the architecture and weight format from `manifest.json` and the tensor headers
(no `--model` flag). All decode numbers below are witnessed release-build measurements on
hot local NVMe under `/var/run/sys-gpu.lock` with an empty KFD contention witness and
18 MiB pre-arm GTT:

| model | params (total / active) | experts (active) | attention | formats | witnessed tok/s | status |
|---|---:|---|---|---|---|---|
| **Inkling 2 Small** | 594B / 17B | 384 (8) | SWA + full, sinks, sconv | MXFP8, FP8 trunk, MXFP4 (`.f4`) | **6.39–7.54** (`FP8+.f4`, 100 GiB) · **3.31** (`FP8+.mxfp8`) · **3.05** (`BF16+.mxfp8`) | **decoding + serving** (`smoke-inkling-small.sh` 17/17; FP8 trunk paired-dNLL PASS) |
| **Inkling 2 Mini** | 26B / 5.4B | 128 (8), middle 12 looped ×3 | SWA + full, sinks, sconv | BF16, FP8 trunk, MXFP8, MXFP4 | **24.19** (`FP8+.mxfp8`, 64 GiB) · **21.78** (`BF16+.mxfp8`) · **12.60** (12 GiB streaming) | **decoding + serving** (8/8 first-party parity; `smoke-inkling.sh` 16/16; FP8 trunk paired-dNLL PASS @ 5,471 tok) |
| **DeepSeek-V4.1-Flash-1214** | 763B / 16B | 384+1 (6) | Shared-KV MQA, SWA + 2-level index + Engram | FP8 (32×32) + FP4, read in place from the snapshot (no `.f4`) | **7.66** (prose) · **7.94** (code) (100 GiB, 64 tok, greedy, mean of 2 arms) | **decoding + serving** (Engram oracle 12/12; `smoke-v41.sh` 9/9; first-party parity & PPL open) |
| **GLM-5.2** | 753B / 40B | 256 (8) | MLA + DSA lightning indexer | int3-vq, int4 | **3.03** (115 GiB, 512 tok, mean of 3 arms) | **decoding + serving** (32/32 parity; `smoke-glm.sh` 12/12) |
| **Muse Glimmer-30B** | 30B dense | — | GQA 32/2, SWA 2048 + full | BF16, FP8 | 2.56 (bf16, pre-framing baseline) | **decoding + serving** (3/3 goldens; DFlash drafter converter + oracle) |
| **Kimi-K3** | 2.8T / 104B | 896+2 (16) | 69 KDA linear + 24 gated MLA | native MXFP4 (`.f4`) | — (first 16-tok decode verified) | **decode-ready** (KDA 2.3e-7 vs reference) |
| **Qwen3.8-Flash-Next** | 180B / 6B | 512+1 (10) | 36 GDN linear + 12 sparse | FP8 | **20.7** (`--mtp`) · **13.6** plain (100 GiB) · **14.7** (`--mtp`) · **11.6** plain (40 GiB), streaming, 64 tok, mean of 3 arms each | **decoding + serving** (first-party paired-dNLL PASS @ 6,120 tok; 1M-token prefill; `--mtp` ids identical to plain on 5 prompts) |
| **Qwen4-35B-A3B** | 35B / 3B | 256 (8) | 30 GDN linear + 10 sparse | FP8 | **32.9** (`--mtp`) · **25.6** plain (100 GiB, all experts resident) · **27.2** (`--mtp`) · **21.8** plain (20 GiB streaming), 64 tok, mean of 3 arms each | **decoding + serving** (first-party paired-dNLL PASS @ 10,200 tok; 1M-token prefill; `smoke-qwen4-moe.sh` 21/21; `--mtp` ids identical to plain on 5 prompts) |
| **GLM-5.3-Flash** | not published | 288+1 (8) | 34 KDA linear + 11 sparse latent | FP8 | **5.1** (`--mtp`) · **4.4** plain (100 GiB, losslessly packed experts, 160 tok, mean of 3 arms each) | **decoding + serving** (first-party paired-dNLL in band @ 9,787 tok; one accepted exception in 2,048 reply positions; 32k-token prefill; `--mtp` ids identical to plain on 5 prompts) |

See [docs/investigations/inkling2-port.md](docs/investigations/inkling2-port.md) and
[docs/00-orientation/INDEX.md](docs/00-orientation/INDEX.md) for full paired-dNLL quality
gates, `PROFILE/tok` breakdowns, and caveats.

## Install from GitHub Packages (GHCR) or Releases

Every version tag (`vX.Y.Z`, equal to `workspace.package.version` in `Cargo.toml`, on
`main`) publishes, from one image build:

1. **Container image**: `ghcr.io/constructive-programming/rivoli:<tag>` (plus the bare
   version, `sha-<short>`, and `:latest` on stable releases), built on
   `rocm/dev-ubuntu-24.04:7.2.4`, with `rivoli` and every offline converter under
   `/usr/local/bin/`.
2. **Binary tarball** on the GitHub Release:
   `rivoli-<tag>-linux-x86_64-gfx1151-gfx1010.tar.gz`, copied out of that image, with
   `SHA256SUMS`. Outside the container it needs glibc 2.39 or newer and a ROCm 7 runtime
   (`libamdhip64.so.7`).
3. **Build-provenance attestations** for both (`gh attestation verify`).

Every binary embeds kernels for two architectures: the unified-memory APU (`gfx1151`) and
an optional secondary discrete card (`gfx1010`). `rivoli --version` names them, and the
release refuses a build that embeds fewer.

### Run the container image

```bash
docker pull ghcr.io/constructive-programming/rivoli:latest

# Benchmark 64 tokens from a local NVMe artifact
docker run --rm \
  --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  --group-add video --group-add render \
  -v /var/db/rivoli:/models:ro \
  ghcr.io/constructive-programming/rivoli:latest \
  /models/inkling-2-small-fp8-f4-art --max-mem 100 --bench 64

# Serve an OpenAI-compatible HTTP API on loopback
docker run --rm \
  --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined \
  --group-add video --group-add render \
  -v /var/db/rivoli:/models:ro \
  --network host \
  ghcr.io/constructive-programming/rivoli:latest \
  /models/inkling-2-small-fp8-f4-art --max-mem 100 --port 8080
```

> `--security-opt seccomp=unconfined` is required: the NVMe streamer uses io_uring, which
> Docker's default seccomp profile denies (rivoli then stops with "io_uring setup failed").
>
> Mount artifacts from a filesystem that supports **O_DIRECT** (local NVMe with
> ext4/xfs/btrfs). Avoid NFS or container overlayfs for `.f4` / `.mxfp8` / `.vq3`
> streaming files.

### Cutting a release

1. Bump `version` under `[workspace.package]` in `Cargo.toml`, then refresh both lock files
   (`cargo update --workspace --offline` at the root and in `crates/kernels`, whose lock
   records `rivoli-abi`'s version).
2. Commit to `main`, tag that commit, and push:
   ```bash
   git tag -a v0.2.0 -m "rivoli v0.2.0"
   git push origin main v0.2.0
   ```
3. `.github/workflows/release.yml` checks the tag against `Cargo.toml` and `main`, builds
   and pushes the image, checks `rivoli --version` and every binary's `--help` in the
   pushed image, packs and attests the tarball, and publishes the GitHub Release.
4. **Actions → release → Run workflow** (`workflow_dispatch`) is a dry run: it builds,
   pushes only `sha-<short>`, runs every check and keeps the tarball as a workflow
   artifact, without creating a release.

## Running behind `llama-swap`

[`llama-swap`](https://github.com/mostlygeek/llama-swap) provides lazy on-demand startup,
idle TTL unload, and model swapping in front of `rivoli`. Because `rivoli`'s `--max-mem`
is a literal GTT allocation and HIP cannot see Vulkan co-tenants (such as an embedding
model or whisper server), place all GPU-backed models in one **exclusive** group so
`llama-swap` evicts every other GPU tenant before spawning `rivoli`:

```yaml
healthCheckTimeout: 360   # cold pin build takes ~1 min
unloadTimeout: 20         # SIGTERM -> clean exit measured at 108 ms
startPort: 18000
logLevel: info

routing:
  router:
    use: group
    settings:
      groups:
        gpu:
          swap: true        # one member resident at a time
          exclusive: true   # evicts every other group's models too
          members: [inkling-2-mini, inkling-2-small]

models:
  inkling-2-mini:
    ttl: 900
    checkEndpoint: /health
    cmd: |
      /usr/local/bin/rivoli
      /var/db/rivoli/inkling-2-mini-fp8-mxfp8-art
      --ctx 4096
      --max-mem 64
      --port ${PORT}

  inkling-2-small:
    ttl: 900
    checkEndpoint: /health
    cmd: |
      /usr/local/bin/rivoli
      /var/db/rivoli/inkling-2-small-fp8-f4-art
      --ctx 4096
      --max-mem 100
      --port ${PORT}
```

```bash
llama-swap -config config.yaml -validate
flock /var/run/sys-gpu.lock -c 'llama-swap -config config.yaml -listen 127.0.0.1:18088'
```

`rivoli` binds `127.0.0.1` only (no `--host`), so in Kubernetes/Docker run `llama-swap` as
the parent process in the same container (deriving from
`ghcr.io/constructive-programming/rivoli` with `llama-swap` copied in). Full verified
experiment transcript, Kubernetes notes, and Inkling thinking behavior:
[docs/reference/llama-swap.md](docs/reference/llama-swap.md).

## Compile from source

Requirements:

- ROCm runtime with `libamdhip64.so` and device bitcode (`ocml.bc`,
  `oclc_isa_version_1151.bc`, etc.) — `hipcc` is **not** required.
- `rustup` with stable Rust plus the nightly channel + `rust-src` pinned in
  `crates/kernels/rust-toolchain.toml`.

```bash
# Build the server (release profile for real runs / benchmarks)
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo build --release -p rivoli --bin rivoli

# Build server + all offline converters + paired-dNLL tool
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo build --release -p rivoli --bins

# Optional: include teacher-forcing `--ppl` support
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo build --release -p rivoli --features teacher-forcing --bin rivoli --bin ppl

# Install to user PATH
install -Dm755 /var/cache/rivoli/target/rivoli/release/rivoli "$HOME/.local/bin/rivoli"
```

## Convert checkpoints

One converter per architecture lives under `crates/cli/src/bin/`:

- `convert` (GLM-5.2 `.vq3`) + `fp8_to_i4` / `add_indexer`
- none for DeepSeek-V4.1 or its DSpark drafter: the engine reads the HuggingFace snapshot in
  place (`convert_v4`, `convert_v41` and `convert_v41_dspark` were deleted 2026-12-19, with
  DeepSeek-V4-Flash-0731 support)
- `convert_glimmer` (`--fp8` optional) + `convert_glimmer_drafter`
- `convert_k3` (Kimi-K3 `.f4`)
- `convert_qwen` (Qwen3.8-Flash-Next and Qwen4-35B-A3B)
- `convert_inkling` (Inkling 2 Mini: default BF16, `--mxfp8`, `--f4`, `--fp8` dense trunk)
- `convert_inkling_small` (Inkling 2 Small: native `.mxfp8`, `--fp8` dense trunk, `--f4`
  MXFP4 experts, and `--from-mxfp8` to convert an existing `.mxfp8` artifact locally at NVMe
  speed — hardlinking experts when `--f4` is omitted)

Example (Inkling 2 Small FP8 dense trunk + MXFP4 routed experts from an existing `.mxfp8`
artifact):

```bash
convert_inkling_small /var/db/rivoli/inkling-2-small-mxfp8-art \
  /var/db/rivoli/inkling-2-small-fp8-f4-art --from-mxfp8 --fp8 --f4
```

## Run

```bash
# Decode 64 tokens and print text + DECODE + PROFILE/tok
rivoli /var/db/rivoli/<model> --max-mem 100 --bench 64

# Serve OpenAI-compatible HTTP on 127.0.0.1:8080
rivoli /var/db/rivoli/<model> --max-mem 100 --port 8080

# Teacher-forced per-token NLL (requires `--features teacher-forcing` build)
rivoli /var/db/rivoli/<model> --max-mem 100 --ppl tests/ppl-corpus.txt --ppl-out run.nll
ppl baseline.nll candidate.nll
```

Flags are checked against a per-architecture legality table at startup (`--mode`, `--attn`,
`--cache-policy lru|2q|arc`, `--max-mem`, `--ctx`, `--think`, `--dump-ids`, `--trace`).
Serving implements `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions`
(streaming SSE and non-streaming), greedy argmax, one request at a time.

## Work on rivoli

`default = ["rocm"]` at every level of the DAG: a bare `cargo build` is the device build,
and a bare `cargo test --workspace` touches the GPU — wrap it in `flock` and serialize
with `--test-threads=1`. The deviceless refusal-stub arm (`--no-default-features`) is what
CI runs on GitHub-hosted runners:

```bash
flock /var/run/sys-gpu.lock -c 'CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo test --workspace -- --test-threads=1'
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo test --workspace --no-default-features
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo clippy --workspace --all-targets
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo clippy --workspace --all-targets --no-default-features
CARGO_TARGET_DIR=/var/cache/rivoli/target/rivoli cargo build --release
```

## Workspace layout

| crate | role | dependencies |
|---|---|---|
| `rivoli-core` | pure planning: residency partition, legality table, cache policies, tolerances | none |
| `rivoli-abi` | `no_std` kernarg & geometry structs shared by host and device | none |
| `rivoli-kernels` | all GPU kernels in Rust (`amdgcn-amd-amdhsa`, pinned nightly) | `abi` |
| `rivoli-artifact` | formats, configs, sniffing, tiktoken/BPE tokenizers, dequant/quantizers | `core` |
| `rivoli-oracles` | frozen first-party references, golden container, anchor readers | `core` |
| `rivoli-backend` | HIP runtime FFI, streams/timelines, embedded HSACO loader, launchers | `abi` |
| `rivoli-engine` | io_uring O_DIRECT streamer, routed pool, per-arch decode loops, `Engine` | all above |
| `rivoli` (cli) | `rivoli` server/bench, offline converters, `ppl`, workspace meta-gates | `engine` |

## Reading the tree

1. [docs/00-orientation/TOUR.md](docs/00-orientation/TOUR.md) — two-page orientation.
2. [docs/00-orientation/INDEX.md](docs/00-orientation/INDEX.md) — every doc with status,
   scope, and one-line verdict (enforced by `crates/cli/tests/docs.rs`).
3. [docs/reference/principles.md](docs/reference/principles.md) — the seven principles.
4. [docs/reference/llama-swap.md](docs/reference/llama-swap.md) — live-verified
   `llama-swap` + Kubernetes deployment guide.
5. [CLAUDE.md](CLAUDE.md) — gates, build cache rules, and measurement discipline.
