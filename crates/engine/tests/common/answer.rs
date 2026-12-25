//! What a differential kernel suite holds a launch to: the reference's words, the wrong kernel's,
//! and the fp8 table block the table launchers share.

use super::{Got, Want, back, dev, f32b, f32v, launched_prefix, nan_class_diff, ok, padded};
use rivoli_backend::hip::Fp8Table;
use std::ptr::null;

/// What an output holds before its launch: finite, so a word never written cannot pass as a NaN.
pub const STALE: f32 = -7.5;

/// What the device answered, under the name of the case that asked.
pub struct Answer {
    pub case: String,
    pub words: Vec<f32>,
}

impl Answer {
    /// Launch over a buffer that starts as `init` and read it back, its tail held untouched.
    pub fn landed(
        case: String,
        init: &[f32],
        launch: impl FnOnce(*mut f32) -> anyhow::Result<()>,
    ) -> Self {
        let mut out = dev(&f32b(&padded(init)));
        ok(launch(out.ptr_mut().cast()), &case);
        let words = launched_prefix(f32v(&back(&out)), init.len(), &case);
        Self { case, words }
    }

    /// Hold every word to `want`; returns those that carried information (not NaN on both sides).
    pub fn holds(&self, want: &[f32]) -> usize {
        let d = nan_class_diff(Want(want), Got(&self.words));
        let (case, first) = (&self.case, d.first);
        assert_eq!(
            d.differing, 0,
            "{case}: first (index, want, got) {first:x?}"
        );
        d.words - d.nan
    }

    /// The red half: `wrong`, the answer of a kernel with `defect`, must not be this one.
    pub fn leaves(&self, wrong: &[f32], defect: &str) {
        let d = nan_class_diff(Want(wrong), Got(&self.words));
        let case = &self.case;
        assert!(d.differing > 0, "{case}: cannot see {defect}");
        println!("RED {case}: {defect}: {} of {} words", d.differing, d.words);
    }
}

pub fn examined(words: usize, label: &str) {
    assert!(words > 0, "{label}: nothing examined");
    println!("{label}: {words} words bit-identical");
}

/// One table entry's operands: `(w, scale, x)`.
pub type Entry = (*const u8, *const f32, *const f32);

/// `entries` in a launch's argument block. A slot past `count` is null, so reading one faults.
pub fn fp8_table(entries: &[Entry], out: *mut f32, [n_out, k, block]: [i32; 3]) -> Fp8Table {
    let entry = |i: usize| entries.get(i).copied().unwrap_or((null(), null(), null()));
    Fp8Table {
        w: std::array::from_fn(|i| entry(i).0),
        scale: std::array::from_fn(|i| entry(i).1),
        x: std::array::from_fn(|i| entry(i).2),
        out,
        count: entries.len() as i32,
        n_out,
        k,
        block,
    }
}
