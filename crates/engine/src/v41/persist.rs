//! The prompt snapshot ([`super::resume::PromptSnap`]) as bytes that outlive the process.
//!
//! **What a restart adds to the snapshot.** In memory the snapshot holds only the rolling
//! state, because the position-addressed caches are still on the device (see
//! [`super::resume`]). After a restart they are gone, so the stored state also carries every
//! position-addressed row the prompt wrote: each KV source's compressed region, its first
//! `pos / ratio` rows (the blocks that closed inside the prompt), and each index owner's keys
//! for the same blocks. A non-source layer's region is a copy of its source's, so it is
//! stored once and broadcast on import ([`V41Engine::kv_members`]). Sizes at 8000 tokens,
//! derived from the geometry (head_dim 512 f32, window 128, sources 2/8/14 at ratio 2 and 20
//! at ratio 1): regions 40 MB, rings 10 MB, index keys under 10 MB.
//!
//! **Sections, in order, five per layer then the drafter's rings:** ring, carry kv, carry
//! score, compressed region, index keys. A section a layer does not have is empty, so the
//! count is fixed by the layer range and import checks every length against this engine's
//! own geometry before writing a byte.

use super::compress::CompSnapshot;
use super::engine::V41Engine;
use super::resume::PromptSnap;
use crate::prompt_store::{Head, pack, unpack};
use anyhow::{Result, ensure};

const PER_LAYER: usize = 5;

impl V41Engine<'_> {
    /// The live prompt snapshot plus the position-addressed rows it depends on, packed.
    pub(super) fn export_prompt_state(&self) -> Result<Vec<u8>> {
        let snap = self
            .resume
            .prompt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no prompt snapshot to export"))?;
        let closed = self.closed_rows(snap.pos)?;
        let mut sections: Vec<&[u8]> = Vec::with_capacity(PER_LAYER * self.layers.len());
        for (i, ring) in snap.rings.iter().enumerate() {
            let [kv, score] = snap.comps[i].as_ref().map_or([&[][..], &[]], |c| c.parts());
            let [region, keys] = &closed[i];
            sections.extend([&ring[..], kv, score, region, keys]);
        }
        sections.extend(snap.drafter.iter().map(|r| &r[..]));
        Ok(pack(
            Head {
                pos: snap.pos,
                next: snap.next,
            },
            &sections,
        ))
    }

    /// Each layer's stored `[compressed region, index keys]`: the first `pos / ratio` rows on
    /// a layer that writes them, empty elsewhere.
    fn closed_rows(&self, pos: usize) -> Result<Vec<[Vec<u8>; 2]>> {
        let (win, row) = (self.geom.window, self.geom.head_dim * size_of::<f32>());
        let mut closed = Vec::with_capacity(self.layers.len());
        for st in &self.layers {
            let blocks = pos.checked_div(st.ratio).unwrap_or(0);
            let mut region = Vec::new();
            if st.comp.is_some() {
                // SAFETY: the region starts after the `win`-row ring and holds `max_ctx/ratio`
                // rows; `pos <= max_ctx`. The caller has joined the device (the snapshot's
                // own blocking copies ran first).
                unsafe {
                    crate::device::DeviceBuf::copy_out_raw(
                        st.cache.ptr().add(win * row),
                        blocks * row,
                        &mut region,
                    )?
                };
            }
            let mut k = Vec::new();
            if let Some((cache, krow)) = index_keys(st) {
                cache.copy_out_prefix(&mut k, blocks * krow)?;
            }
            closed.push([region, k]);
        }
        Ok(closed)
    }

    /// Write a state [`Self::export_prompt_state`] packed onto this freshly reset engine, as
    /// the state after `ids`: the position-addressed rows go to the device now, and the
    /// rolling state becomes the prompt snapshot that the caller's restore puts back.
    /// The drafter must have `drafter_layers` rings.
    pub(super) fn import_prompt_state(
        &mut self,
        blob: &[u8],
        (ids, drafter_layers): (&[u32], usize),
    ) -> Result<()> {
        let (head, s) = unpack(blob)?;
        let n = self.layers.len();
        ensure!(
            head.pos == ids.len() && s.len() == PER_LAYER * n + drafter_layers,
            "a state of {} sections at {} tokens, this engine wants {} at {}",
            s.len(),
            head.pos,
            PER_LAYER * n + drafter_layers,
            ids.len()
        );
        let mut snap = PromptSnap {
            pos: head.pos,
            next: head.next,
            rings: Vec::with_capacity(n),
            comps: Vec::with_capacity(n),
            drafter: s[PER_LAYER * n..].iter().map(|r| r.to_vec()).collect(),
        };
        for i in 0..n {
            let layer = std::array::from_fn(|j| s[PER_LAYER * i + j]);
            let (ring, comp) = self.import_layer(i, layer, head.pos)?;
            snap.rings.push(ring);
            snap.comps.push(comp);
        }
        self.history.clear();
        self.history.extend_from_slice(ids);
        self.resume.prompt = Some(snap);
        Ok(())
    }

    /// Check layer `i`'s five sections against this engine and write its position-addressed
    /// rows; return its rolling state for the snapshot.
    fn import_layer(
        &mut self,
        i: usize,
        [ring, kv, score, region, keys]: [&[u8]; PER_LAYER],
        pos: usize,
    ) -> Result<(Vec<u8>, Option<CompSnapshot>)> {
        let (win, row) = (self.geom.window, self.geom.head_dim * size_of::<f32>());
        let comp = self.layers[i]
            .comp
            .as_ref()
            .map(|_| CompSnapshot::from_parts(kv, score));
        let carry_free = comp.is_some() || kv.len() + score.len() == 0;
        ensure!(
            [ring.len(), region.len(), keys.len()] == self.stored_lens(i, pos) && carry_free,
            "layer {}: stored sections do not match this engine's geometry",
            self.range.start + i
        );
        if comp.is_some() {
            for member in self.kv_members(self.range.start + i) {
                let idx = member - self.range.start;
                self.layers[idx].cache.copy_in_at(win * row, region)?;
            }
        }
        if let Some(cache) = self.layers[i]
            .indexer
            .as_mut()
            .and_then(|x| x.k_cache.as_mut())
        {
            cache.copy_in_at(0, keys)?;
        }
        Ok((ring.to_vec(), comp))
    }

    /// Layer `i`'s `[ring, compressed region, index keys]` byte lengths in a state taken at
    /// `pos`: the region and keys hold the `pos / ratio` closed blocks, on a layer that has
    /// them.
    fn stored_lens(&self, i: usize, pos: usize) -> [usize; 3] {
        let (win, row) = (self.geom.window, self.geom.head_dim * size_of::<f32>());
        let st = &self.layers[i];
        let blocks = pos.checked_div(st.ratio).unwrap_or(0);
        [
            win * row,
            st.comp.as_ref().map_or(0, |_| blocks * row),
            index_keys(st).map_or(0, |(_, krow)| blocks * krow),
        ]
    }
}

/// An index owner's key cache and its row size in bytes.
fn index_keys(st: &super::engine::LayerState) -> Option<(&crate::device::DeviceBuf, usize)> {
    let ix = st.indexer.as_ref()?;
    let cache = ix.k_cache.as_ref()?;
    Some((cache, cache.len() / ix.k_rows))
}
