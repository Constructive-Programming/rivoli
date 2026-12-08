//! Context-bounds and device-budget helpers shared across the engine seam and its arms.

use anyhow::Result;

#[cfg(feature = "rocm")]
use super::PoolKnobs;

/// What the auto budget leaves for everyone else when `--max-mem` is absent.
///
/// Memory here is unified LPDDR5 through GTT, so device bytes are host bytes: the
/// compositor, the page cache the expert stream reads through, and the process itself all
/// come out of the same pool. `--max-mem` is honoured literally — the user asked for that
/// size and is allowed to OOM at pin build — and the auto path just leaves this much free.
#[cfg(feature = "rocm")]
const OS_RESERVE: u64 = 16 << 30;

/// The run's budget joined to the pool knobs and the secondary-device gate — what a routed pin
/// takes.
///
/// One function because every routed arm builds the identical value out of the same inputs, and
/// the literal is five lines under rustfmt's `struct_lit_width` — enough for `build.rs`'s
/// duplication gate to match a second copy.
#[cfg(feature = "rocm")]
pub(super) fn pin_cfg(
    capacity: usize,
    knobs: PoolKnobs<'_>,
    secondary_gpu: bool,
) -> crate::resident::PinCfg<'_> {
    crate::resident::PinCfg {
        arena_refresh: knobs.arena_refresh,
        copy_via_cpu: knobs.copy_via_cpu,
        capacity,
        cache_policy: knobs.cache_policy,
        two_q: knobs.two_q,
        trace_path: knobs.trace_path,
        secondary_gpu,
        batch_rows: knobs.batch_rows,
    }
}

/// Shared context-length door check for arms with a fixed upper context ceiling (`k3`, `qwen`).
pub(crate) fn check_context_bounds(max_ctx: usize, max_ceiling: usize, reason: &str) -> Result<()> {
    anyhow::ensure!(
        max_ctx >= 2,
        "--ctx {max_ctx} leaves no room for a prompt and a generated token"
    );
    anyhow::ensure!(
        max_ctx <= max_ceiling,
        "--ctx {max_ctx} exceeds {max_ceiling}: {reason}"
    );
    Ok(())
}

/// The device bytes a pin may use.
///
/// Lives behind the seam rather than in the CLI so that every consumer of the seam — `main`
/// today, `serve` next — spends the same budget: a budget that differed between two entry
/// points would look like a residency difference in every log line it produced.
#[cfg(feature = "rocm")]
pub(super) fn device_budget(max_mem_gib: Option<u64>) -> Result<usize> {
    const GIB: f64 = (1u64 << 30) as f64;
    let (free, _total) = crate::device::mem_info()?;
    let Some(gib) = max_mem_gib else {
        let cap = free.saturating_sub(OS_RESERVE as usize);
        tracing::info!(
            "device pool budget {:.1} GiB (auto: free {:.1} GiB − {:.0} GiB OS reserve)",
            cap as f64 / GIB,
            free as f64 / GIB,
            OS_RESERVE as f64 / GIB,
        );
        return Ok(cap);
    };
    let bytes = (gib as usize) << 30;
    tracing::info!(
        "device pool budget {:.1} GiB (--max-mem, literal — no reserve; may OOM)",
        bytes as f64 / GIB
    );
    Ok(bytes)
}
