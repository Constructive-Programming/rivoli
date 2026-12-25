#![allow(clippy::unwrap_used)] // Tests: a refused step is the failure being reported.

use super::*;

/// A carry whose value depends on every row it absorbed and on their order.
#[derive(Clone, Debug, PartialEq)]
struct Folded(u64);

impl Carried for Folded {
    fn copy_from(&mut self, from: &Self) -> Result<()> {
        *self = from.clone();
        Ok(())
    }
}

fn absorb(c: &mut Folded, rows: Range<usize>) -> Result<()> {
    for r in rows {
        c.0 = c.0.wrapping_mul(31).wrapping_add(r as u64 + 1);
    }
    Ok(())
}

fn carry(saved: bool) -> RowCarry<Folded> {
    RowCarry::new(Folded(7), saved.then_some(Folded(99)))
}

fn after(rows: usize) -> Folded {
    let mut c = Folded(7);
    absorb(&mut c, 0..rows).unwrap();
    c
}

#[test]
fn keeping_k_rows_leaves_what_k_rows_leave() {
    for rows in 1..=6 {
        for kept in 1..=rows {
            let mut c = carry(true);
            c.run(rows, absorb).unwrap();
            assert_eq!(c.live, after(rows), "{rows} rows");
            c.keep(kept, absorb).unwrap();
            assert_eq!(c.live, after(kept), "{kept} of {rows} rows");
        }
    }
}

#[test]
fn a_kept_prefix_continues_as_if_nothing_was_dropped() {
    let mut c = carry(true);
    c.run(4, absorb).unwrap();
    c.keep(2, absorb).unwrap();
    c.run(3, |c, rows| absorb(c, rows.start + 2..rows.end + 2))
        .unwrap();
    assert_eq!(c.live, after(5));
}

#[test]
fn the_rows_are_one_range_unless_the_carry_is_saved() {
    // `want` is where each range starts and ends.
    for (saved, rows, want) in [
        (false, 4, vec![(0, 4)]),
        (true, 1, vec![(0, 1)]),
        (true, 4, vec![(0, 1), (1, 4)]),
    ] {
        let mut seen = Vec::new();
        let mut c = carry(saved);
        c.run(rows, |_, r| {
            seen.push((r.start, r.end));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, want, "saved {saved}, {rows} rows");
    }
}

#[test]
fn a_rollback_that_cannot_be_exact_is_refused() {
    let refused = |c: &mut RowCarry<Folded>, kept: usize| {
        c.keep(kept, absorb).map_err(|e| e.to_string()).unwrap_err()
    };
    let mut unsaved = carry(false);
    unsaved.run(3, absorb).unwrap();
    assert!(refused(&mut unsaved, 1).contains("without a saved carry"));

    let mut c = carry(true);
    assert!(c.run(0, absorb).is_err());
    assert!(refused(&mut c, 1).contains("1 of 0"), "before any step");
    c.run(3, absorb).unwrap();
    assert!(refused(&mut c, 0).contains("0 of 3"));
    assert!(refused(&mut c, 4).contains("4 of 3"));
    c.keep(2, absorb).unwrap();
    assert!(refused(&mut c, 1).contains("1 of 0"), "a second cut");
    c.run(3, absorb).unwrap();
    absorb(c.live_mut(), 3..4).unwrap();
    assert!(refused(&mut c, 2).contains("2 of 0"), "rows past the step");
}
