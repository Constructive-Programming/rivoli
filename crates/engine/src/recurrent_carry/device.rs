//! The device carry of a delta-rule layer.

use super::{Carried, RowCarry};
use crate::device::DeviceBuf;
use anyhow::Result;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{fill_u32, memcpy_dtod_async};

/// A recurrent state and the short convolutions' input windows, both f32.
pub struct Carry {
    /// `[heads][key][value]`.
    pub state: DeviceBuf,
    /// `[channels][taps]`, the pre-convolution, pre-SiLU inputs, newest tap last.
    pub windows: DeviceBuf,
}

impl Carry {
    /// A carry of `state` and `windows` bytes, as a sequence starts.
    pub fn new(state: usize, windows: usize) -> Result<Self> {
        let mut c = Self {
            state: DeviceBuf::new(state)?,
            windows: DeviceBuf::new(windows)?,
        };
        c.reset()?;
        Ok(c)
    }

    /// Zero it between independent sequences.
    pub fn reset(&mut self) -> Result<()> {
        for buf in [&mut self.state, &mut self.windows] {
            let len = buf.len();
            // SAFETY: a live device allocation of `len` bytes.
            unsafe { fill_u32(buf.ptr_mut(), 0, len)? };
        }
        Ok(())
    }
}

impl RowCarry<Carry> {
    /// A zeroed carry of `state` and `windows` bytes; `rollback` adds the saved copy
    /// [`Self::keep`] restarts from.
    pub fn zeroed(state: usize, windows: usize, rollback: bool) -> Result<Self> {
        let new = || Carry::new(state, windows);
        Ok(Self::new(new()?, rollback.then(new).transpose()?))
    }

    /// Zero the live carry, as the next sequence starts.
    pub fn reset(&mut self) -> Result<()> {
        self.live_mut().reset()
    }

    /// Device bytes of the live carry; a saved copy is as large again.
    pub fn live_bytes(&mut self) -> usize {
        let c = self.live_mut();
        c.state.len() + c.windows.len()
    }
}

impl Carried for Carry {
    fn copy_from(&mut self, from: &Self) -> Result<()> {
        for (dst, src) in [
            (&mut self.state, &from.state),
            (&mut self.windows, &from.windows),
        ] {
            // SAFETY: two live allocations of one length, ordered by the null stream.
            unsafe { memcpy_dtod_async(dst.ptr_mut(), src.ptr(), src.len(), NULL_STREAM)? };
        }
        Ok(())
    }
}
