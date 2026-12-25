//! The routed pool's side of `--divergence-log`: folds over slot bytes, and the CPU-side check
//! `--divergence-folds ex` runs on a slot whose hash changed between two uses.

use super::{RoutedPool, expert_key};
use crate::pool_slot::PoolKind;
use anyhow::{Context, Result};
use rivoli_artifact::format::read_regions_into;

impl RoutedPool {
    /// `(layer, expert)`'s slot, if it has one.
    pub fn resident_slot(&self, layer: usize, expert: usize) -> Option<(bool, usize)> {
        self.slot(expert_key(layer, expert))
    }

    /// XOR-fold the pool slots of `experts` into `out` — the `se` column, taken at END OF LAYER on
    /// the null stream once both MoE lanes have been awaited.
    ///
    /// **What this answers that `bh`/`sc` cannot.** Those two are taken inside the fetch stream,
    /// around the copy. This one is taken after the layer's compute has finished. So `sc == se`
    /// while `h` differs says the bytes AT REST are right and the kernel read them before they
    /// landed — a ticket/timeline ordering failure rather than a corrupt payload — and `sc != se`
    /// says something wrote the slot after the copy.
    ///
    /// **Folds every expert the caller passes, and the caller passes the WHOLE UNION** — not just
    /// the misses. That is deliberate and it is the expensive choice: ~9 experts x 14.6 MiB x 75
    /// MoE layers is ~9.8 GB/token of extra device reads, against ~1.9 GB if it followed the one
    /// or two misses. It buys the elimination of an entire branch of the diagnosis. `bh` and `sc`
    /// can only see the expert that was READ this layer, so with them alone a divergence in a
    /// RESIDENT expert's bytes — loaded on some earlier token and corrupted since — is
    /// indistinguishable from the kernel reading a fresh slot too early. Folding the union
    /// separates those two outright, and they are the two most likely survivors.
    ///
    /// If that cost ever masks the defect, narrowing this to the misses is a one-line change at
    /// the call site — and it costs exactly the resident-expert branch, which is what to say when
    /// making it.
    ///
    /// # Safety
    /// `out` is one live device u64; every writer of the named slots has retired.
    pub unsafe fn fold_slots(&self, layer: usize, experts: &[usize], out: *mut u64) -> Result<()> {
        let n = (self.geom.pool_stride() / 4) as u64;
        for (j, &e) in experts.iter().enumerate() {
            // `j * n` offsets each slot into its own window of one virtual array, so the combined
            // fold is NOT invariant under two experts' payloads being swapped between slots — see
            // `launch_hash_rows`. `experts` is the union in a fixed order, so `j` is comparable
            // across runs (and `sl` folds the same order, which is what makes the pair meaningful).
            // NOT a silent skip for an expert with no slot: its bytes would be left out of the
            // fold and two runs would then "agree" about a payload neither hashed.
            let slot = self
                .resident_slot(layer, e)
                .with_context(|| format!("fold: (layer {layer}, expert {e}) has no slot"))?;
            // SAFETY: forwarded from this function's contract.
            unsafe { self.fold_expert(slot, out, j as u64 * n)? };
        }
        Ok(())
    }

    /// XOR-fold one whole slot into `out` with the index space offset by `i_base`, on the null
    /// stream.
    ///
    /// # Safety
    /// `out` is one live device u64; every writer of the slot has retired.
    pub unsafe fn fold_expert(
        &self,
        (hot, idx): (bool, usize),
        out: *mut u64,
        i_base: u64,
    ) -> Result<()> {
        let span = rivoli_backend::HashSpan {
            n: self.geom.pool_stride() / 4,
            stride: 1,
            i_base,
        };
        // SAFETY: the slot is `pool_stride` bytes in the pool VMM; `out` is the caller's.
        unsafe {
            rivoli_backend::launch_hash_rows(
                self.ptr(hot, idx) as *const f32,
                span,
                out,
                rivoli_backend::NULL_STREAM,
            )?
        };
        Ok(())
    }

    /// The CPU's view of `(layer, expert)`'s slot `at`, for an expert whose device fold changed:
    /// the CPU XOR fold of the whole slot (comparable with the device's: `rivoli_core::hash` is
    /// its host twin), then three byte compares, each reporting how many bytes differ, the first
    /// and last offset, and 16 bytes of each side at the first:
    ///
    /// - `head`: `[0, first region)` against the host decode of the expert's RAM record, under
    ///   `--scales-in-ram` (absent otherwise: the head is then the first region);
    /// - `regions`: the region bytes against the expert read from disk again;
    /// - `gaps`: every other byte (between regions, and the tail), which a miss never writes,
    ///   against zero — they hold zero only if the slot started zero. Not against `disk`: a
    ///   direct read may have put a window's tail bytes there.
    ///
    /// The caller holds that the key still owns `at` and that the device is idle; called only
    /// on a change, so it costs the run nothing until the event it reports. A pool that is not
    /// raw holds coded bytes with no raw image to compare with: only the CPU fold.
    pub fn cpu_check(&self, layer: usize, expert: usize, at: (bool, usize)) -> Result<String> {
        let len = self.geom.pool_stride();
        // SAFETY: the slot's host mapping owns `len` bytes; the device is idle (contract) and the
        // reaper writes only slots of in-flight misses, which this key is not (it was used).
        let slot = unsafe { std::slice::from_raw_parts(self.host_ptr(at.0, at.1), len) };
        // SAFETY: slots are block-aligned in the VMM, so the u8 base is f32-aligned.
        let words = unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<f32>(), len / 4) };
        let mut out = format!("cpu={:016x}", rivoli_core::hash::xor_fold(words));
        if self.geom.kind() != PoolKind::Raw {
            return Ok(out + " not a raw pool, not compared");
        }
        let regions = self.geom.regions(layer, expert)?;
        let mut disk = vec![0u8; len];
        read_regions_into(regions, &mut disk, &mut Vec::new()).context("cpu_check: disk read")?;
        let head = self.ram_head(layer, expert)?.unwrap_or_default();
        if !head.is_empty() {
            out += &diff("head", slot, |i| head[i], 0..head.len());
        }
        // `read_regions_into` refused any region past `len` (`check_slot_fit`), so every index
        // is inside both buffers.
        let mut spans: Vec<_> = regions
            .iter()
            .map(|r| r.slot_off..r.slot_off + r.span.raw_len)
            .collect();
        spans.sort_by_key(|r| r.start);
        let start = head.len();
        let gaps = spans
            .iter()
            .scan(start, |end, r| Some(std::mem::replace(end, r.end)..r.start))
            .chain(std::iter::once(spans.last().map_or(start, |r| r.end)..len));
        out += &diff(
            "regions",
            slot,
            |i| disk[i],
            spans.iter().flat_map(|r| r.clone()),
        );
        out += &diff("gaps", slot, |_| 0, gaps.flatten());
        Ok(out)
    }

    /// `(layer, expert)`'s scale head decoded on the host from its RAM record, under
    /// `--scales-in-ram`; `None` otherwise.
    fn ram_head(&self, layer: usize, expert: usize) -> Result<Option<Vec<u8>>> {
        let Some((record, raw_len)) = self.geom.ram_record(layer, expert)? else {
            return Ok(None);
        };
        let mut head = vec![0u8; raw_len];
        rivoli_artifact::rans::decode_block_into(record, &mut head).context("cpu_check: head")?;
        Ok(Some(head))
    }
}

/// Where `a` differs from `want` over the offsets `at`: how many bytes, the first and last
/// offset, and 16 bytes of each side at the first.
fn diff(
    name: &str,
    a: &[u8],
    want: impl Fn(usize) -> u8 + Copy,
    at: impl Iterator<Item = usize>,
) -> String {
    let (count, span) = at.filter(|&i| a[i] != want(i)).fold(
        (0usize, None),
        |(n, span): (usize, Option<(usize, usize)>), i| {
            (n + 1, Some((span.map_or(i, |(f, _)| f), i)))
        },
    );
    match span {
        Some((f, l)) => {
            let end = (f + 16).min(a.len());
            let w: Vec<u8> = (f..end).map(want).collect();
            format!(
                " {name}: {count} B differ in [{f}, {l}], at {f} slot={} want={}",
                hex(&a[f..end]),
                hex(&w)
            )
        }
        None => format!(" {name}: equal"),
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
