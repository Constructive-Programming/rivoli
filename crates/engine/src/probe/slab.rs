//! A device array of u64 XOR-fold accumulators, drained to the host by its owner: once per
//! pass for the fold log, once per MoE layer (and per checked CHANGE) for `ex`.

use crate::device::DeviceBuf;
use anyhow::{Context, Result};
use rivoli_backend::fill_u32;

/// Zeroed at construction and re-zeroed by every [`FoldSlab::drain`]: the fold is an XOR and
/// `hipMalloc` does not zero, so an unzeroed slab would corrupt exactly the first token's
/// hashes, the one token an investigation into onset POSITION least wants to distrust.
pub(super) struct FoldSlab {
    dev: DeviceBuf,
    host: Vec<u8>,
}

impl FoldSlab {
    pub(super) fn new(words: usize) -> Result<Self> {
        let bytes = words * 8;
        let mut dev = DeviceBuf::new(bytes)?;
        // SAFETY: `dev` owns `bytes`, just allocated, and `bytes` is a multiple of 4.
        unsafe { fill_u32(dev.ptr_mut(), 0, bytes)? };
        Ok(Self {
            dev,
            host: vec![0u8; bytes],
        })
    }

    /// The device address of word `i`, bounds-checked: a fold past the end would land in
    /// another accumulator (or past the buffer) and report a difference that never happened.
    pub(super) fn word(&mut self, i: usize) -> Result<*mut u64> {
        anyhow::ensure!(
            i < self.host.len() / 8,
            "fold slab: word {i} outside {}",
            self.host.len() / 8
        );
        // SAFETY: `i` is inside the slab (above).
        Ok(unsafe { self.dev.ptr_mut().cast::<u64>().add(i) })
    }

    /// Every word, in ONE D2H, then the slab re-zeroed.
    pub(super) fn drain(&mut self) -> Result<Vec<u64>> {
        self.dev.copy_out_into(&mut self.host)?;
        let bytes = self.host.len();
        // SAFETY: `dev` owns `bytes` (allocated with exactly this length), a multiple of 4.
        unsafe { fill_u32(self.dev.ptr_mut(), 0, bytes)? };
        // THE SYNC IS LOAD-BEARING AND WAS A REAL BUG WITHOUT IT.
        //
        // `fill_u32` is an ASYNC launch on the null stream. The three fetch-path folds (`Bh`,
        // `Sc`, `Se`) are launched by the REAPER THREAD on the FETCH stream, which is
        // `hipStreamNonBlocking` — so the null stream carries no implicit ordering against them.
        // Without this, the next pass's arena fold could land BEFORE this clear executed and then
        // be wiped: two runs would read 0 and "agree" about bytes neither hashed (a false
        // exclusion), or one would read 0 and the other a hash (a false positive naming the wrong
        // hop). Either is the instrument lying, which is the one thing it may not do.
        //
        // It is also closed by `route_layer`'s blocking gate-logits D2H (GLM's JOIN 1, the
        // `NullStreamDrained` it returns), which sits between this clear and any later fold — but
        // an instrument must not rest on a barrier that belongs to another sublayer.
        //
        // Its callers drain where the device is already idle: the main slab once per pass after
        // the end-of-layer `device_sync`, `ex`'s slab after each MoE layer's (and once more per
        // checked CHANGE). The sync orders nothing new there, but `ex`'s per-layer drains are
        // host round trips the run did not have, and added host traffic is what MASKED this
        // defect's predecessor: see the `probe` module header.
        rivoli_backend::device_sync()?;
        self.host
            .chunks_exact(8)
            .map(|c| c.try_into().map(u64::from_le_bytes))
            .collect::<Result<_, _>>()
            .context("fold slab: a short word")
    }
}
