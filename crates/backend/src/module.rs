//! The Rust kernels' code objects, loaded once per active device, and the one launch path
//! every Rust launcher takes.
//!
//! `build.rs` builds `crates/kernels` with the pinned nightly once per architecture and hands
//! the images over as `RIVOLI_KERNELS_HSACO` (the primary arch, `RIVOLI_PRIMARY_ARCH`) and —
//! when the secondary arch's device libraries exist — `RIVOLI_SECONDARY_KERNELS_HSACO`
//! (`RIVOLI_SECONDARY_ARCH`). They are embedded here and loaded with `hipModuleLoadData` the
//! first time any Rust kernel launches ON THAT DEVICE: a module belongs to the device that
//! loaded it, so a second GPU gets its own `hipModule_t` and its own `hipFunction_t` per
//! kernel, and a device whose arch this build embedded nothing for is refused with
//! `hipErrorNoBinaryForGpu` rather than launched on a wrong image.
//!
//! A [`Kernel`] is a name plus its lazily resolved `hipFunction_t` per device;
//! [`Kernel::launch`] is `hipModuleLaunchKernel` with the kernel's one `rivoli_abi::kernarg`
//! block — the struct the kernel itself takes, so no host-side list restates a kernel's
//! parameters.
//!
//! Return convention: `0`, or `-(hipError_t)` — the C launchers' convention, so a Rust
//! `rivoli_*` launcher drops into `launchers!` exactly where the extern one stood.

#![cfg(feature = "rocm")]

use crate::hiprt::{
    HIP_ERROR_INVALID_DEVICE, HIP_ERROR_NO_BINARY_FOR_GPU, HipError, hipModuleGetFunction,
    hipModuleLaunchKernel, hipModuleLoad, hipModuleLoadData, rivoli_device_arch, rivoli_get_device,
};
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::sync::OnceLock;

/// How many HIP devices one process can drive. A bound rather than the device count: the
/// caches below are arrays, and `hipGetDeviceCount` is a runtime answer. Four covers this
/// box's Phase 1 pair — the Strix Halo APU plus one discrete secondary — with room to spare.
pub const MAX_DEVICES: usize = 4;

/// The cache slot for device `dev`, or `hipErrorInvalidDevice` when it is negative or past
/// [`MAX_DEVICES`]. The one place the bound is applied, so the module cache and the function
/// cache cannot disagree about which devices are addressable.
fn device_slot(dev: i32) -> Result<usize, HipError> {
    match usize::try_from(dev) {
        Ok(i) if i < MAX_DEVICES => Ok(i),
        _ => Err(HIP_ERROR_INVALID_DEVICE),
    }
}

/// The architecture the primary code object was built for. `build.rs` sets it from the arch it
/// actually passed to the device build, so the lookup key and the image cannot drift.
const PRIMARY_ARCH: &str = env!("RIVOLI_PRIMARY_ARCH");

/// Every architecture this build embeds a code object for, primary first — what
/// `rivoli --version` prints, and what the release checks before it ships a binary: the
/// secondary image is skipped without error when ROCm lacks that arch's device libraries.
#[cfg(has_secondary_kernels)]
pub const KERNEL_ARCHS: &str = concat!(
    env!("RIVOLI_PRIMARY_ARCH"),
    ", ",
    env!("RIVOLI_SECONDARY_ARCH")
);
#[cfg(not(has_secondary_kernels))]
pub const KERNEL_ARCHS: &str = env!("RIVOLI_PRIMARY_ARCH");

/// The code object, 8-aligned: `hipModuleLoadData` reads it as an ELF image in place.
#[repr(C, align(8))]
struct Image<const N: usize>([u8; N]);
static CODE: &Image<{ include_bytes!(env!("RIVOLI_KERNELS_HSACO")).len() }> =
    &Image(*include_bytes!(env!("RIVOLI_KERNELS_HSACO")));

/// The secondary arch's code object, embedded only when `build.rs` found that arch's device
/// libraries (`has_secondary_kernels`). A GPU of any other arch is enumerated and refused.
#[cfg(has_secondary_kernels)]
const SECONDARY_ARCH: &str = env!("RIVOLI_SECONDARY_ARCH");
#[cfg(has_secondary_kernels)]
static SECONDARY_CODE: &Image<{ include_bytes!(env!("RIVOLI_SECONDARY_KERNELS_HSACO")).len() }> =
    &Image(*include_bytes!(env!("RIVOLI_SECONDARY_KERNELS_HSACO")));

/// The embedded image for `arch`, if this build has one — the ONE place the arch → code object
/// mapping lives, so [`has_embedded_arch`] and the load path cannot disagree.
fn code_for_arch(arch: &str) -> Option<&'static [u8]> {
    if arch == PRIMARY_ARCH {
        return Some(&CODE.0[..]);
    }
    #[cfg(has_secondary_kernels)]
    if arch == SECONDARY_ARCH {
        return Some(&SECONDARY_CODE.0[..]);
    }
    None
}

/// Whether this build can drive a device of `arch` — the question the engine asks BEFORE it
/// places work on a secondary GPU. `false` here is a refusal, never a fallback.
pub fn has_embedded_arch(arch: &str) -> bool {
    code_for_arch(arch).is_some()
}

/// A `hipModule_t`/`hipFunction_t` — opaque runtime handles, immutable once created and
/// usable from any host thread (HIP's contract), which is the whole case for `Send + Sync`.
#[derive(Clone, Copy)]
struct Handle(*mut c_void);
// SAFETY: see the type's doc — HIP module and function handles are thread-agnostic.
unsafe impl Send for Handle {}
// SAFETY: as above; nothing mutates through the handle on the host.
unsafe impl Sync for Handle {}

/// Load the module for device `dev`, once. A failure is remembered, not retried: every later
/// launch on that device reports the same `hipError_t`, which is the honest answer.
///
/// `dev` must be the CALLING thread's current device: `hipModuleLoadData` binds the module to
/// the current device, and that binding is what makes one cache slot per device correct. The
/// only caller ([`Kernel::func`]) reads the current device and passes it straight through, so
/// no `hipSetDevice` is spent here.
fn module(dev: i32) -> Result<Handle, HipError> {
    static MODULES: [OnceLock<Result<Handle, HipError>>; MAX_DEVICES] =
        [const { OnceLock::new() }; MAX_DEVICES];
    let index = device_slot(dev)?;
    *MODULES[index].get_or_init(|| {
        let arch = rivoli_device_arch(dev)?;
        let image = match code_for_arch(&arch) {
            Some(image) => image,
            None => return Err(HIP_ERROR_NO_BINARY_FOR_GPU),
        };
        let mut m = std::ptr::null_mut();
        // SAFETY: `image` is a complete, 'static, aligned code object, and `dev` is the
        // current device (the caller's invariant).
        let e = unsafe { hipModuleLoadData(&mut m, image.as_ptr().cast()) };
        if e == 0 { Ok(Handle(m)) } else { Err(e) }
    })
}

/// One kernel in the embedded code object, typed by the `rivoli_abi::kernarg` block it
/// takes — so `launch` with a block of another type than the static's `A` is a compile
/// error. What the compiler checks is that pairing of the static and its arguments; that
/// the static's C name exports a kernel taking `A` is checked by `kernel_coverage.rs`'s
/// host-handle census (the name) and the bit-identity gate (the behaviour), not by the type.
/// (`fn(A)`, not `A`, so the handle stays `Sync` although the blocks hold raw pointers.)
pub(crate) struct Kernel<A> {
    name: &'static CStr,
    /// One slot per device: a `hipFunction_t` is bound to the module it came from, and that
    /// module is bound to one device. Device 0 — every single-GPU run — touches slot 0 only.
    funcs: [OnceLock<Result<Handle, HipError>>; MAX_DEVICES],
    args: PhantomData<fn(A)>,
}

/// Dynamic LDS bytes for a launch — a unit beside two other `u32`s it could be transposed
/// with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdsBytes(pub u32);

/// A launch's x axis: `blocks` workgroups of `threads`, each with `lds` of dynamic LDS. A 1-D
/// launcher hands it to [`Kernel::launch`]; a 2-D one pairs it with `blocks_y` for
/// [`Kernel::launch_2d`] (2026-11-19), which is why the y extent is not a field here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub blocks: u32,
    pub threads: u32,
    pub lds: LdsBytes,
}

/// HIP's two ways to hand a kernel its arguments, exactly one per launch: the
/// `kernelParams` array (one pointer per parameter — here always one, the kernarg struct) or
/// the `extra` packed-buffer list.
#[derive(Clone, Copy)]
enum KernArgs {
    Params(*mut *mut c_void),
    Packed(*mut *mut c_void),
}

impl<A: Copy> Kernel<A> {
    pub(crate) const fn new(name: &'static CStr) -> Self {
        Self {
            name,
            funcs: [const { OnceLock::new() }; MAX_DEVICES],
            args: PhantomData,
        }
    }

    /// The kernel's `hipFunction_t` on the CALLING thread's current device, resolved once per
    /// device. `hipGetDevice` is a thread-local read inside the HIP runtime rather than a
    /// device query, which is why it is on the launch path instead of cached beside the
    /// handle: a cached index would be a second copy of HIP's state, stale the moment a
    /// [`crate::hip::DeviceGuard`] moves the thread.
    fn func(&self) -> Result<Handle, HipError> {
        let dev = rivoli_get_device()?;
        let index = device_slot(dev)?;
        *self.funcs[index].get_or_init(|| {
            let m = module(dev)?;
            let mut f = std::ptr::null_mut();
            // SAFETY: a live module and a NUL-terminated name.
            let e = unsafe { hipModuleGetFunction(&mut f, m.0, self.name.as_ptr()) };
            if e == 0 { Ok(Handle(f)) } else { Err(e) }
        })
    }

    /// Launch on `stream` (null = the null stream) with the kernel's argument block —
    /// the `rivoli_abi::kernarg` struct the kernel takes by value, handed to HIP as the
    /// single `kernelParams` entry (the code object's metadata sizes the copy).
    ///
    /// # Safety
    /// Every pointer in `args` satisfies the kernel's buffer contract, and `stream` is live
    /// or null.
    #[must_use = "the launch status is the only report of a failed launch"]
    pub(crate) unsafe fn launch(&self, geom: Geometry, stream: *mut c_void, args: &A) -> i32 {
        // SAFETY: the caller's contract.
        unsafe { self.launch_2d((geom, 1), stream, args) }
    }

    /// [`launch`](Self::launch) on a `blocks × blocks_y` grid — HIP's `dim3(x, y)` — for the
    /// kernels that read `blockIdx.y` (attention's split and query-row axes). `grid` is
    /// `(geom, blocks_y)`: a pair and not a [`Geometry`] field, so the 1-D launchers' literals
    /// stay as they are, and one parameter rather than two, which keeps this inside
    /// CodeScene's argument budget (five parameters scored 9.68 on 2026-11-19).
    ///
    /// # Safety
    /// As [`launch`](Self::launch).
    #[must_use = "the launch status is the only report of a failed launch"]
    pub(crate) unsafe fn launch_2d(
        &self,
        grid: (Geometry, u32),
        stream: *mut c_void,
        args: &A,
    ) -> i32 {
        let f = match self.func() {
            Ok(f) => f,
            Err(e) => return -e,
        };
        let mut params = [std::ptr::from_ref(args).cast_mut().cast::<c_void>()];
        // SAFETY: the caller's contract; HIP copies `size_of::<A>()` bytes per the metadata.
        unsafe { launch_raw(f, grid, stream, KernArgs::Params(params.as_mut_ptr())) }
    }
}

/// `hipModuleLaunchKernel` on a `geom.blocks × blocks_y` grid, `0` or `-(hipError_t)`.
///
/// # Safety
/// `args` is a valid HIP argument description for `f`; `stream` is live or null.
unsafe fn launch_raw(
    f: Handle,
    (geom, blocks_y): (Geometry, u32),
    stream: *mut c_void,
    args: KernArgs,
) -> i32 {
    let null = std::ptr::null_mut();
    let (params, extra) = match args {
        KernArgs::Params(p) => (p, null),
        KernArgs::Packed(e) => (null, e),
    };
    let Geometry {
        blocks,
        threads,
        lds: LdsBytes(lds),
    } = geom;
    // SAFETY: the caller's contract.
    -unsafe {
        hipModuleLaunchKernel(
            f.0, blocks, blocks_y, 1, threads, 1, 1, lds, stream, params, extra,
        )
    }
}

/// A code object loaded from a FILE — the bit-identity gate's module-load reference (the
/// hipcc and Rust probe objects `tests/bit-identity.sh` builds). The engine never uses it;
/// it lives here so the gate launches through the same path the shipped kernels do rather
/// than through a second copy of it.
pub struct CodeObject(Handle);

// `HIP_LAUNCH_PARAM_*` (hip_runtime_api.h): the packed-buffer form of `extra`.
const PARAM_BUFFER_POINTER: usize = 1;
const PARAM_BUFFER_SIZE: usize = 2;
const PARAM_END: usize = 3;

impl CodeObject {
    /// `hipModuleLoad`, or the `hipError_t` it returned.
    pub fn load(path: &CStr) -> Result<Self, HipError> {
        let mut m = std::ptr::null_mut();
        // SAFETY: a NUL-terminated path.
        let e = unsafe { hipModuleLoad(&mut m, path.as_ptr()) };
        if e == 0 { Ok(Self(Handle(m))) } else { Err(e) }
    }

    /// Launch kernel `name` on the null stream with a PACKED argument buffer — the kernarg
    /// bytes exactly as the kernel lays them out — `0` or `-(hipError_t)`.
    ///
    /// # Safety
    /// `args` is the kernel's argument layout and every pointer in it is valid for the kernel.
    pub unsafe fn dispatch_packed(&self, name: &CStr, geom: Geometry, args: &mut [u8]) -> i32 {
        let mut f = std::ptr::null_mut();
        // SAFETY: a live module and a NUL-terminated name.
        let e = unsafe { hipModuleGetFunction(&mut f, (self.0).0, name.as_ptr()) };
        if e != 0 {
            return -e;
        }
        let mut size = args.len();
        let mut extra = [
            PARAM_BUFFER_POINTER as *mut c_void,
            args.as_mut_ptr().cast(),
            PARAM_BUFFER_SIZE as *mut c_void,
            std::ptr::from_mut(&mut size).cast(),
            PARAM_END as *mut c_void,
        ];
        // SAFETY: the caller's contract; `extra` describes `args`.
        let packed = KernArgs::Packed(extra.as_mut_ptr());
        unsafe { launch_raw(Handle(f), (geom, 1), std::ptr::null_mut(), packed) }
    }
}
