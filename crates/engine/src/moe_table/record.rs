//! A routed fp8 expert as one compressed `FFP8` record: a table launch multiplies straight from it,
//! and [`Fp8Record::unpack`] writes the raw slot a prefill tile's kernel reads. Both give the raw
//! expert's bits (`crates/engine/tests/kernel_fp8_rans.rs`).

use super::decode::{Projection, TableExpert};
use anyhow::{Result, ensure};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    FP8_RANS_TABLE_MAX, Fp8RansTable, Fp8RansUnpack, launch_fp8_rans_unpack,
    launch_gemv_fp8_rans_table_down, launch_gemv_fp8_rans_table_gateup,
};

/// One expert's record on the device.
#[derive(Clone, Copy)]
pub struct Fp8Record {
    pub bytes: *const u8,
    pub hidden: usize,
    pub inter: usize,
}

impl Fp8Record {
    /// The records of one table launch, each with the activation row it reads.
    fn table(p: &Projection<'_, Self>) -> Result<Fp8RansTable> {
        let experts = p.experts;
        let n = experts.len();
        ensure!(
            (1..=FP8_RANS_TABLE_MAX).contains(&n),
            "{n} fp8 records in one launch"
        );
        let Self { hidden, inter, .. } = experts[0].0;
        ensure!(
            experts.iter().all(|(e, _)| (e.hidden, e.inter) == (hidden, inter)),
            "records of mixed shapes in one table"
        );
        let nth = |i: usize| experts.get(i);
        Ok(Fp8RansTable {
            record: std::array::from_fn(|i| nth(i).map_or(std::ptr::null(), |e| e.0.bytes)),
            x: std::array::from_fn(|i| nth(i).map_or(std::ptr::null(), |e| e.1)),
            out: p.out.cast(),
            count: n as u32,
            hidden: hidden as u32,
            inter: inter as u32,
        })
    }

    /// Write the raw expert into `slot`, its six runs at the offsets `runs`, on the null stream.
    ///
    /// # Safety
    /// The record is live and has landed, and `slot` holds a raw expert laid out at `runs`, until
    /// the null stream has run this.
    pub(crate) unsafe fn unpack(self, slot: *mut u8, runs: [usize; 6]) -> Result<()> {
        let unpack = Fp8RansUnpack {
            record: self.bytes,
            slot,
            runs: runs.map(|at| at as u32),
            hidden: self.hidden as u32,
            inter: self.inter as u32,
        };
        // SAFETY: the caller's contract.
        unsafe { launch_fp8_rans_unpack(unpack, NULL_STREAM) }
    }
}

impl TableExpert for Fp8Record {
    fn inner(self) -> (usize, usize) {
        (self.inter, FP8_BLOCK)
    }

    unsafe fn gate_up(p: Projection<'_, Self>) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { launch_gemv_fp8_rans_table_gateup(Self::table(&p)?, p.stream) }
    }

    unsafe fn down(p: Projection<'_, Self>) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { launch_gemv_fp8_rans_table_down(Self::table(&p)?, p.stream) }
    }
}
