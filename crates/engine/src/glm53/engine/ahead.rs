//! Reads behind attention: before a mixture layer's attention runs, its own router names the
//! experts the layer will probably pick, and the missing ones load while attention computes.
//!
//! The guess is the layer's feed-forward collapse and router over the streams as they stand before
//! its attention. It decides nothing: the real router runs as ever, and what it did not expect is
//! a miss like any other, so the output's bits do not see the guess.
//!
//! **One wait.** The guess for a layer is queued behind the layer before, so the join that ends
//! that layer also brings the scores. It uses the buffers of a sublayer's collapse and of the
//! router: between a sublayer's expansion and the next collapse nothing reads them.

use super::{Glm53Engine, sub_norm};
use crate::glm53::moe::run::Rows;
use crate::glm53::weights::{FfnPin, LayerPin, MoePin};
use anyhow::{Result, bail};

fn mixture(layer: &LayerPin) -> Result<&MoePin> {
    match &layer.ffn {
        FfnPin::Moe(moe) => Ok(moe),
        FfnPin::Dense(_) => bail!("a dense layer has no experts to read ahead"),
    }
}

impl Glm53Engine {
    /// Is layer `l`'s mixture guessed in a pass of `n` rows? In every pass whose picks one submit
    /// carries; a wider one reads its own batches ahead.
    fn guesses(&self, l: usize, n: usize) -> bool {
        n <= 1 + self.d.drafts && (self.d.dense..self.d.layers).contains(&l)
    }

    /// Queue layer `l`'s guess over the current streams.
    pub(super) fn guess(&mut self, l: usize, n: usize) -> Result<()> {
        if !self.guesses(l, n) {
            return Ok(());
        }
        let geom = self.geom();
        let layer = self.pin.layer(l)?;
        self.streams.collapse(geom, n, sub_norm(layer, true)?)?;
        let rows = Rows {
            x: self.streams.x.ptr().cast(),
            n,
            out: std::ptr::null_mut(),
        };
        // SAFETY: `x` holds the rows just collapsed, and the router is resident.
        unsafe { self.parts.moe.score(mixture(layer)?, rows) }
    }

    /// Start the reads layer `l`'s guess names.
    pub(super) fn read_ahead(&mut self, l: usize, n: usize) -> Result<()> {
        if !self.guesses(l, n) {
            return Ok(());
        }
        let (layer, pool) = self.pin.layer_and_pool(l)?;
        self.parts.moe.read_ahead((mixture(layer)?, l), pool, n)
    }
}
