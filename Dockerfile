# Multi-stage ROCm image for rivoli and every offline artifact converter.
#
# Built on the official ROCm base (`rocm/dev-ubuntu-24.04`), which ships libamdhip64 and the
# ROCm device bitcode (ocml.bc + oclc_isa_version_<isa>.bc). hipcc is not a build input:
# every GPU kernel is Rust, compiled for amdgcn-amd-amdhsa by the nightly toolchain pinned in
# `crates/kernels/rust-toolchain.toml`. No GPU is needed to build the image.
#
# One binary carries two code objects: the primary arch (`RIVOLI_OFFLOAD_ARCH`, the
# unified-memory APU, default gfx1151) and the secondary arch (`RIVOLI_SECONDARY_ARCH`, an
# optional discrete card, default gfx1010). `build.rs` skips the secondary image WITHOUT
# error when the base lacks its device library, so this file refuses that case up front and
# checks `rivoli --version` after the build: a release never ships one arch short.

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:7.2.4

FROM ${ROCM_IMAGE} AS builder

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ARG RIVOLI_OFFLOAD_ARCH=gfx1151
ARG RIVOLI_SECONDARY_ARCH=gfx1010
ENV RIVOLI_OFFLOAD_ARCH=${RIVOLI_OFFLOAD_ARCH} \
    RIVOLI_SECONDARY_ARCH=${RIVOLI_SECONDARY_ARCH} \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    CARGO_TARGET_DIR=/src/target \
    PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CARGO_TERM_COLOR=always

WORKDIR /src

# Every requested arch's device library must exist before anything compiles.
RUN libs=""; \
    for d in /opt/rocm/amdgcn/bitcode /opt/rocm/lib/llvm/lib/clang/amdgcn/bitcode /usr/lib/amdgcn/bitcode; do \
      [ -f "$d/ocml.bc" ] && { libs="$d"; break; }; \
    done; \
    [ -n "$libs" ] || { echo "no ROCm device libraries (ocml.bc) in the base image" >&2; exit 1; }; \
    for arch in "${RIVOLI_OFFLOAD_ARCH}" ${RIVOLI_SECONDARY_ARCH:+"${RIVOLI_SECONDARY_ARCH}"}; do \
      [ "$arch" = none ] && continue; \
      f="$libs/oclc_isa_version_${arch#gfx}.bc"; \
      [ -f "$f" ] || { echo "base image lacks $f: no $arch kernels possible" >&2; exit 1; }; \
    done; \
    echo "device libraries: $libs"

# rustup (stable host compiler) plus the exact nightly channel + rust-src pinned by
# `crates/kernels/rust-toolchain.toml` for the amdgcn device crate.
COPY crates/kernels/rust-toolchain.toml crates/kernels/rust-toolchain.toml
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain stable --profile minimal --no-modify-path; \
    KERNEL_CHANNEL="$(sed -n 's/^channel *= *"\([^"]*\)"/\1/p' crates/kernels/rust-toolchain.toml)"; \
    rustup toolchain install "${KERNEL_CHANNEL}" --profile minimal --component rust-src; \
    rustc --version; \
    rustup run "${KERNEL_CHANNEL}" rustc --version

COPY Cargo.toml Cargo.lock .jscpd.json ./
COPY crates ./crates
COPY docs ./docs
COPY tests ./tests

# The binary list comes from the manifest, so a new `[[bin]]` ships without editing this
# file; BINARIES records it for the release job.
RUN cargo build --release --locked -p rivoli --features rocm --bins; \
    mkdir -p /out/bin /out/share; \
    cargo metadata --no-deps --format-version 1 --locked \
      | python3 -c 'import json,sys; print("\n".join(sorted(t["name"] for p in json.load(sys.stdin)["packages"] if p["name"]=="rivoli" for t in p["targets"] if "bin" in t["kind"])))' \
      > /out/share/BINARIES; \
    [ -s /out/share/BINARIES ]; \
    while read -r b; do install -m755 "target/release/${b}" "/out/bin/${b}"; done < /out/share/BINARIES; \
    want="${RIVOLI_OFFLOAD_ARCH}"; \
    if [ -n "${RIVOLI_SECONDARY_ARCH}" ] && [ "${RIVOLI_SECONDARY_ARCH}" != none ] \
       && [ "${RIVOLI_SECONDARY_ARCH}" != "${RIVOLI_OFFLOAD_ARCH}" ]; then \
      want="${want}, ${RIVOLI_SECONDARY_ARCH}"; \
    fi; \
    got="$(/out/bin/rivoli --version)"; \
    echo "$got"; \
    [[ "$got" == *"(kernels: ${want})"* ]] || { echo "expected kernels: ${want}" >&2; exit 1; }; \
    echo "${want}" > /out/share/KERNEL_ARCHS

FROM ${ROCM_IMAGE} AS runtime

ARG VERSION=dev
ARG REVISION=unknown

LABEL org.opencontainers.image.title="rivoli" \
      org.opencontainers.image.description="Decode LLMs bigger than memory on one ROCm unified-memory box: NVMe streaming overlapped with GPU compute" \
      org.opencontainers.image.url="https://rivoli.constructive.dev" \
      org.opencontainers.image.source="https://github.com/Constructive-Programming/rivoli" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.vendor="Constructive Programming"

ENV LD_LIBRARY_PATH=/opt/rocm/lib

COPY --from=builder /out/bin/ /usr/local/bin/
COPY --from=builder /out/share/ /usr/local/share/rivoli/
COPY LICENSE README.md /usr/local/share/doc/rivoli/

ENTRYPOINT ["rivoli"]
CMD ["--help"]
