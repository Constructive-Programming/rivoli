//! The device half of `build.rs`: build `crates/kernels` with its pinned nightly and hand
//! the code object to `src/module.rs`. Only reached under the `rocm` feature, so the
//! deviceless arm never needs nightly, rustup or ROCm's device libraries.

use std::path::{Path, PathBuf};
use std::process::Command;

/// ROCm's device-library directory (`ocml.bc` and the `oclc_*` control libraries hipcc
/// links). Probed like the runtime below; `RIVOLI_DEVICE_LIBS` overrides, for the same
/// build-script-environment reason `RIVOLI_OFFLOAD_ARCH` gives (`offload_arch`).
fn device_libs() -> PathBuf {
    println!("cargo:rerun-if-env-changed=RIVOLI_DEVICE_LIBS");
    if let Some(d) = std::env::var_os("RIVOLI_DEVICE_LIBS") {
        return d.into();
    }
    [
        "/usr/lib/amdgcn/bitcode",
        "/opt/rocm/amdgcn/bitcode",
        "/opt/rocm/lib/llvm/lib/clang/amdgcn/bitcode",
    ]
    .into_iter()
    .find(|d| Path::new(d).join("ocml.bc").exists())
    .expect("ROCm device libraries (ocml.bc) not found; set RIVOLI_DEVICE_LIBS")
    .into()
}

/// ponytail: default gfx1151 (Strix Halo); override for other ROCm nodes with
/// RIVOLI_OFFLOAD_ARCH. (An env var — the build-script carve-out argument from the old tree
/// applies verbatim: cargo already configures this script through the environment, and
/// rerun-if-env-changed puts the toggle inside cargo's fingerprint.)
pub fn offload_arch() -> String {
    println!("cargo:rerun-if-env-changed=RIVOLI_OFFLOAD_ARCH");
    std::env::var("RIVOLI_OFFLOAD_ARCH").unwrap_or_else(|_| "gfx1151".into())
}

/// The pinned channel, read from the file rustup itself would read — one spelling of the pin.
fn device_toolchain(kdir: &Path) -> String {
    let pin = std::fs::read_to_string(kdir.join("rust-toolchain.toml")).expect("read the pin");
    pin.lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("channel = ")
                .map(|c| c.trim_matches('"').to_string())
        })
        .expect("rust-toolchain.toml names a channel")
}

/// The device rustflags. Every item is something hipcc does for its own kernels, restated
/// for rustc:
///
/// - `-Clinker-plugin-lto` + the `.bc` link args: the device libraries join the LTO, so a
///   `__ocml_*` call inlines the same body hipcc inlined (`-mlink-builtin-bitcode`); the
///   `oclc_*` set is exactly hipcc's (`hipcc -###`, 2026-11-18).
/// - `--undefined-version`: rustc's version script names each kernel's `.kd` descriptor,
///   which under linker-plugin LTO does not exist until LTO has run — lld refuses the
///   script without this (measured: `version script assignment of 'global' to symbol
///   't.kd' failed`).
fn device_rustflags(arch: &str, libs: &Path) -> Vec<String> {
    let isa = arch.trim_start_matches("gfx");
    let mut f = vec![
        format!("-Ctarget-cpu={arch}"),
        "-Clinker-plugin-lto".into(),
        "-Clink-arg=--undefined-version".into(),
    ];
    let bcs = [
        "ocml",
        "oclc_finite_only_off",
        "oclc_unsafe_math_off",
        "oclc_wavefrontsize64_off",
        "oclc_abi_version_600",
    ];
    let isa_bc = format!("oclc_isa_version_{isa}");
    for bc in bcs.iter().copied().chain([isa_bc.as_str()]) {
        let path = libs.join(format!("{bc}.bc"));
        // A ROCm upgrade replaces these; the hipcc reference (tests/bit-identity.sh) rebuilds
        // against the new OCML, so the embedded code object must too.
        println!("cargo:rerun-if-changed={}", path.display());
        f.push(format!("-Clink-arg={}", path.display()));
    }
    f
}

/// `crates/kernels` itself: the one crate both device objects are built from.
fn kernels_dir() -> PathBuf {
    // Read at run time, not with `env!`: under one target dir cargo hands a second scratch copy
    // the first one's script binary, whose baked path names the wrong tree.
    let dir = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    Path::new(&dir).join("../kernels")
}

/// Everything the nested build reads, so a kernel edit rebuilds every code object. Both
/// objects are built from the same tree, hence one spelling here rather than two lists.
fn watch_sources(kdir: &Path) {
    for p in [
        "src",
        "Cargo.toml",
        "rust-toolchain.toml",
        "Cargo.lock",
        "../abi/src",
        "../abi/Cargo.toml",
        // rivoli-abi inherits its edition and lints from the workspace root.
        "../../Cargo.toml",
    ] {
        println!("cargo:rerun-if-changed={}", kdir.join(p).display());
    }
}

/// One nested build's parameters. The primary and secondary objects differ only in these,
/// so `build_for_arch` is their one spelling of the `rustup run … cargo build` line.
struct DeviceBuild<'a> {
    kdir: &'a Path,
    target_dir: &'a Path,
    arch: &'a str,
    libs: &'a Path,
}

/// Build `crates/kernels` with its pinned nightly for one arch into `b.target_dir`, and
/// return the code object. `rustup run` names the toolchain explicitly, and the outer
/// cargo's environment is scrubbed of everything that would otherwise reach the nested one
/// — above all `CARGO_TARGET_DIR` (the per-checkout dir this outer build is using; sharing
/// it is the `gate-red-proofs.md` §7e-bis defect) and the outer `CARGO_ENCODED_RUSTFLAGS`
/// (host flags), which is REPLACED rather than removed because it outranks `RUSTFLAGS`.
/// `flags_file` is where the device rustflags are also written, for the primary build only:
/// `tests/bit-identity.sh --build-probes` reads them from there rather than restating ROCm's
/// bitcode paths.
fn build_for_arch(b: &DeviceBuild<'_>, flags_file: Option<&Path>) -> PathBuf {
    let flags = device_rustflags(b.arch, b.libs).join("\x1f");
    if let Some(path) = flags_file {
        std::fs::write(path, &flags).expect("write device-rustflags");
    }
    let mut cmd = Command::new("rustup");
    cmd.args([
        "run",
        &device_toolchain(b.kdir),
        "cargo",
        "build",
        "--release",
        "--locked",
    ])
    .args([
        "--target",
        "amdgcn-amd-amdhsa",
        "-Zbuild-std=core",
        "--target-dir",
    ])
    .arg(b.target_dir)
    .arg("--manifest-path")
    .arg(b.kdir.join("Cargo.toml"));
    // GFX10 spells one atomic differently; `crates/kernels/Cargo.toml`'s `gfx10` feature
    // selects the encoding and is absent from every GFX11+ build, so those objects do not
    // move.
    if b.arch.starts_with("gfx10") {
        cmd.args(["--features", "gfx10"]);
    }
    for v in [
        "CARGO_TARGET_DIR",
        "RUSTFLAGS",
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "RUSTUP_TOOLCHAIN",
        "CARGO_BUILD_TARGET",
        "CARGO",
    ] {
        cmd.env_remove(v);
    }
    let status = cmd
        .env("CARGO_ENCODED_RUSTFLAGS", flags)
        .status()
        .expect("run rustup (the device build needs rustup and the pinned nightly)");
    assert!(
        status.success(),
        "device crate build failed (crates/kernels)"
    );
    // rustc names the code object `.elf`; it is the image `hipModuleLoadData` takes as-is.
    b.target_dir
        .join("amdgcn-amd-amdhsa/release/rivoli_kernels.elf")
}

/// The primary code object, always built. `OUT_DIR/kernels-target` and
/// `OUT_DIR/device-rustflags` are fixed paths: `tests/bit-identity.sh` reads both.
pub fn rivoli_kernels(out_dir: &Path) -> PathBuf {
    let arch = offload_arch();
    let flags = out_dir.join("device-rustflags");
    compile_arch(out_dir, "kernels-target", &arch, Some(&flags))
}

fn compile_arch(out_dir: &Path, subdir: &str, arch: &str, flags_file: Option<&Path>) -> PathBuf {
    let kdir = kernels_dir();
    watch_sources(&kdir);
    let libs = device_libs();
    let target_dir = out_dir.join(subdir);
    build_for_arch(
        &DeviceBuild {
            kdir: &kdir,
            target_dir: &target_dir,
            arch,
            libs: &libs,
        },
        flags_file,
    )
}

/// `RIVOLI_SECONDARY_ARCH`'s two spellings for "no second card": the empty string and `none`.
fn secondary_arch_disabled(arch: &str) -> bool {
    matches!(arch, "" | "none")
}

/// The optional second code object, for a machine with a second, incompatible GPU (the
/// default pair here is `gfx1151` + `gfx1010`). `RIVOLI_SECONDARY_ARCH` names it;
/// `"none"`/empty disables it, and so does an arch equal to the primary's. It is skipped
/// rather than fatal when ROCm ships no `oclc_isa_version_<isa>.bc` for it, so a box with
/// one GPU still builds.
pub fn rivoli_secondary_kernels(out_dir: &Path) -> Option<(String, PathBuf)> {
    println!("cargo:rerun-if-env-changed=RIVOLI_SECONDARY_ARCH");
    let arch = std::env::var("RIVOLI_SECONDARY_ARCH").unwrap_or_else(|_| "gfx1010".into());
    if secondary_arch_disabled(&arch) {
        return None;
    }
    // A second card that is the primary's own arch has nothing to add.
    if arch == offload_arch() {
        return None;
    }
    let isa = arch.trim_start_matches("gfx");
    if !device_libs()
        .join(format!("oclc_isa_version_{isa}.bc"))
        .exists()
    {
        return None;
    }
    let elf = compile_arch(out_dir, "kernels-target-secondary", &arch, None);
    Some((arch, elf))
}
