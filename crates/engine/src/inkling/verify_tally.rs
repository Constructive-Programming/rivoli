//! The host half of `--verify-probe`: the row count a k-row verify accepts, the bitwise fold a
//! logit row is compared by, and the examined-count accounting whose verdict the probe exits on.
//!
//! **Ungated, like `crate::score`**, so the deviceless arm — the one CI runs — compiles and runs
//! these tests; the device driver that fills a [`Tally`] is behind `rocm` and `verify-probe`.
//!
//! The gate it scores is the owner's (2026-12-03): a k-row verify step from a cached state must
//! produce, for every row, BIT-IDENTICAL logits to the serial single-row step at that position.
//! A fold over the f32 BITS (not the values) is what makes "identical" mean identical: `-0.0`
//! against `0.0`, or two NaN payloads, are differences a value compare would forgive.

use anyhow::{Result, ensure};

/// The most rows one verify carries — the k-row kernels' `nrow` ceiling (`launch_gemv_fp8`,
/// `launch_gemv_bf16` and the f4 SiTU range all take 1..=4).
pub const MAX_ROWS: usize = 4;

/// A verify's row count, `1..=MAX_ROWS` — checked once, at whichever boundary builds it (the
/// command line, or a verify call's token slice), and trusted after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyRows(usize);

impl VerifyRows {
    pub fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for VerifyRows {
    type Error = anyhow::Error;

    fn try_from(k: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&k),
            "a verify carries 1..={MAX_ROWS} rows, not {k}"
        );
        Ok(Self(k))
    }
}

/// FNV-1a 64 over each f32's bit pattern, in order.
pub fn fold_bits(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// Refuse rows at positions `pos0 .. pos0 + k` the KV cache does not hold. `checked_add`,
/// because a wrapped sum would pass the bound and then write past the cache.
pub fn check_span(k: VerifyRows, pos0: usize, n_ctx: usize) -> Result<()> {
    ensure!(
        pos0.checked_add(k.0).is_some_and(|end| end <= n_ctx),
        "rows at positions {pos0}..{pos0}+{} do not fit the {n_ctx} positions the KV cache holds",
        k.0
    );
    Ok(())
}

/// The rows a verify at decoded position `t < n` compares: `k`, clipped at the record's end —
/// at least one, since `t < n`.
pub fn rows_at(k: VerifyRows, t: usize, n: usize) -> VerifyRows {
    VerifyRows(k.0.min(n - t))
}

/// The rows each verify arm examines over a whole `n`-token record: `Σ rows_at`.
pub fn expected_rows(k: VerifyRows, n: usize) -> usize {
    (0..n).map(|t| rows_at(k, t, n).0).sum()
}

/// One position's logits, as the probe compares them: the bit fold and the device argmax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rec {
    pub fold: u64,
    pub argmax: u32,
}

/// Which path produced a compared row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The k-row step with the heavy readers amortized (stage 2).
    Batched,
    /// The k-row step as k single-row visits per layer (stage 1) — the localiser: a red here
    /// with a green `Batched` cannot happen, and a red `Batched` beside a green here names the
    /// amortization.
    PerRow,
    /// The serial step that continues after a verify's rollback.
    Continuation,
}

/// Where a compared row came from: its arm and the decoded position of its first row.
#[derive(Clone, Copy, Debug)]
pub struct Cmp {
    pub arm: Arm,
    pub t: usize,
}

/// The placement the probe measured under, printed beside its numbers.
#[derive(Clone, Copy, Debug)]
pub struct Residency {
    pub pinned: usize,
    pub streamed: usize,
    pub batch_rows: usize,
}

/// The probe's examined counts, mismatches and timings. Every count is something actually
/// compared; [`Tally::verdict`] demands each equal the count the record implies.
#[derive(Default, Debug)]
pub struct Tally {
    /// Rows compared per arm, indexed by [`Arm`].
    pub rows: [usize; 3],
    pub mismatches: [usize; 3],
    first_mismatch: Option<String>,
    /// Batched k-row step wall, summed and counted per row count (index `k − 1`).
    batched_ms: [(f64, usize); MAX_ROWS],
    serial_ms: (f64, usize),
    pub residency: Option<Residency>,
}

impl Tally {
    /// Compare one row against the serial record.
    pub fn compare(&mut self, at: Cmp, got: Rec, want: Rec) {
        let arm = at.arm as usize;
        self.rows[arm] += 1;
        if got != want {
            self.mismatches[arm] += 1;
            self.first_mismatch.get_or_insert_with(|| {
                format!(
                    "{:?} at decoded position {}: got {got:?}, serial {want:?}",
                    at.arm, at.t
                )
            });
        }
    }

    /// Compare a verify's rows, row `r` against `want[r]` (the record from position `at.t`).
    pub fn compare_rows(&mut self, at: Cmp, got: &[Rec], want: &[Rec]) {
        for (r, (&g, &w)) in got.iter().zip(want).enumerate() {
            self.compare(Cmp { t: at.t + r, ..at }, g, w);
        }
    }

    /// One batched k-row step's wall, device-joined at both ends by the caller.
    pub fn batched(&mut self, k: VerifyRows, ms: f64) {
        // In bounds: `VerifyRows` is `1..=MAX_ROWS` by construction.
        let slot = &mut self.batched_ms[k.0 - 1];
        slot.0 += ms;
        slot.1 += 1;
    }

    pub fn serial(&mut self, ms: f64) {
        self.serial_ms.0 += ms;
        self.serial_ms.1 += 1;
    }

    /// Red on any mismatch, and on any arm whose examined count is not EXACTLY what an `n`-token
    /// record at `k` rows implies — a probe that skipped a row has proven less than it says.
    pub fn verdict(&self, k: VerifyRows, n: usize) -> Result<()> {
        ensure!(
            self.mismatches == [0; 3],
            "verify-probe: mismatching rows (batched, per-row, continuation) {:?}; first: {}",
            self.mismatches,
            self.first_mismatch.as_deref().unwrap_or("?")
        );
        let want = [expected_rows(k, n), expected_rows(k, n), n];
        ensure!(
            n > 0 && self.rows == want,
            "verify-probe examined {:?} rows (batched, per-row, continuation), the record implies \
             {want:?}",
            self.rows
        );
        Ok(())
    }

    /// The report: the placement, the examined counts, then per-k mean step wall against the
    /// serial mean.
    pub fn report(&self) -> Vec<String> {
        let [b, s, c] = self.rows;
        let serial = mean(self.serial_ms);
        let mut out: Vec<String> = self
            .residency
            .iter()
            .map(|r| {
                format!(
                    "VERIFY residency: {} pinned / {} streamed experts | pool batch rows {}",
                    r.pinned, r.streamed, r.batch_rows
                )
            })
            .collect();
        out.push(format!(
            "VERIFY examined: rows batched {b} per-row {s} continuation {c} | folds compared {} \
             | mismatches {:?}",
            b + s + c,
            self.mismatches
        ));
        out.extend(
            self.batched_ms
                .iter()
                .enumerate()
                .filter(|(_, (_, n))| *n > 0)
                .map(|(i, &acc)| {
                    let step = mean(acc);
                    format!(
                        "VERIFY k={}: {} steps, batched {step:.3} ms vs serial {serial:.3} ms/tok \
                         ({} serial steps) | batched/serial {:.3}",
                        i + 1,
                        acc.1,
                        self.serial_ms.1,
                        step / serial
                    )
                }),
        );
        out
    }
}

fn mean((sum, n): (f64, usize)) -> f64 {
    sum / n.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::unwrap_used)] // test: the literals are in range by construction
    fn k(n: usize) -> VerifyRows {
        VerifyRows::try_from(n).unwrap()
    }

    #[test]
    fn the_fold_sees_bits_a_value_compare_forgives() {
        assert_ne!(fold_bits(&[0.0]), fold_bits(&[-0.0]));
        assert_ne!(
            fold_bits(&[f32::from_bits(0x7fc0_0000)]),
            fold_bits(&[f32::from_bits(0x7fc0_0001)])
        );
        // Order matters: a permuted row is a different row.
        assert_ne!(fold_bits(&[1.0, 2.0]), fold_bits(&[2.0, 1.0]));
        assert_eq!(fold_bits(&[1.5, -3.0]), fold_bits(&[1.5, -3.0]));
    }

    #[test]
    fn row_bounds_refuse_what_the_kernels_and_cache_cannot_hold() {
        assert!(VerifyRows::try_from(0).is_err());
        assert!(VerifyRows::try_from(5).is_err());
        assert!(check_span(k(1), 0, 1).is_ok());
        assert!(check_span(k(4), 6, 10).is_ok());
        assert!(check_span(k(4), 7, 10).is_err());
        assert!(check_span(k(2), usize::MAX, 10).is_err());
        assert_eq!(rows_at(k(4), 0, 10), k(4));
        assert_eq!(rows_at(k(4), 8, 10), k(2));
        assert_eq!(expected_rows(k(4), 6), 4 + 4 + 4 + 3 + 2 + 1);
        assert_eq!(expected_rows(k(1), 6), 6);
    }

    fn rec(fold: u64) -> Rec {
        Rec { fold, argmax: 7 }
    }

    fn at(arm: Arm, t: usize) -> Cmp {
        Cmp { arm, t }
    }

    #[test]
    fn the_verdict_demands_the_exact_examined_counts() {
        let mut t = Tally::default();
        assert!(
            t.verdict(k(2), 2).is_err(),
            "an empty tally must not be green"
        );
        t.compare_rows(at(Arm::Batched, 0), &[rec(1), rec(2)], &[rec(1), rec(2)]);
        t.compare_rows(at(Arm::PerRow, 0), &[rec(1), rec(2)], &[rec(1), rec(2)]);
        t.compare(at(Arm::Continuation, 0), rec(1), rec(1));
        t.compare(at(Arm::Continuation, 1), rec(2), rec(2));
        // k = 2 over n = 2 implies 2 + 1 rows per verify arm; one is missing from each.
        assert!(t.verdict(k(2), 2).is_err(), "a skipped row must redden");
        t.compare_rows(at(Arm::Batched, 1), &[rec(2)], &[rec(2)]);
        t.compare_rows(at(Arm::PerRow, 1), &[rec(2)], &[rec(2)]);
        assert!(t.verdict(k(2), 2).is_ok());
        t.compare_rows(at(Arm::Batched, 1), &[rec(9)], &[rec(2)]);
        match t.verdict(k(2), 2) {
            Err(e) => assert!(format!("{e:#}").contains("Batched at decoded position 1")),
            Ok(()) => panic!("a mismatching row must redden the verdict"),
        }
        assert_eq!(t.mismatches, [1, 0, 0]);
    }

    #[test]
    fn the_report_carries_counts_and_per_k_means() {
        let mut t = Tally::default();
        t.batched(k(3), 30.0);
        t.batched(k(3), 50.0);
        t.serial(20.0);
        let lines = t.report();
        assert_eq!(lines.len(), 2);
        assert!(lines[1].starts_with("VERIFY k=3: 2 steps, batched 40.000 ms vs serial 20.000"));
        assert!(lines[1].contains("batched/serial 2.000"), "{}", lines[1]);
    }
}
