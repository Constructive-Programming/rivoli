//! The listed reads against every policy, and what one use of them counts as.
use super::*;
use crate::hybrid::TierStrides;
use crate::hybrid::tests::each_policy;

/// Two reads in flight in a pool of three slots: whatever is admitted, batch after batch, takes
/// the third. Once one lands and is retired, its slot is up for eviction like any other.
#[test]
fn a_read_in_flight_is_never_evicted() {
    for (name, mut policy) in each_policy(3, TierStrides { cold: 1, hot: 1 }) {
        let mut ahead = ReadAhead::default();
        for key in [1, 2] {
            policy.admit(key);
        }
        ahead.start([(1, 10), (2, 20)]);
        for key in 3..40 {
            ahead.open_batch(&mut *policy);
            policy.admit(key);
            let held = [1, 2].map(|k| policy.contains(k));
            assert_eq!(held, [true; 2], "{name}: evicted in flight, by {key}");
        }
        assert_eq!(ahead.retire(|_| false, |t| t == 10), [1], "{name}");
        for key in 40..80 {
            ahead.open_batch(&mut *policy);
            policy.admit(key);
        }
        let held = [1, 2].map(|k| policy.contains(k));
        assert_eq!(held, [false, true], "{name}: only the landed one goes");
    }
}

/// The read's own ticket at every use while it is listed, a miss at the first use alone, and a
/// landed read listed for as long as its key is kept.
#[test]
fn a_guessed_read_is_one_miss_behind_its_own_ticket() {
    let mut ahead = ReadAhead::default();
    ahead.start([(7, 70), (8, 80)]);
    assert_eq!(
        [7, 8, 9].map(|k| ahead.ticket(k)),
        [Some(70), Some(80), None]
    );
    assert_eq!([7, 7, 9].map(|k| ahead.claim(k)), [true, false, false]);
    assert_eq!(
        ahead.ticket(7),
        Some(70),
        "a claimed read is still in flight"
    );
    assert_eq!(ahead.counts(), [2, 1]);
    assert_eq!(ahead.retire(|k| k == 7, |_| true), [8]);
    assert_eq!(ahead.tickets().collect::<Vec<_>>(), [70]);
    assert_eq!(ahead.retire(|_| false, |_| false), []);
    assert_eq!(ahead.retire(|_| false, |_| true), [7]);
    assert!(ahead.is_empty() && ahead.counts() == [2, 1]);
}

/// A selection's own reads are pinned and ticketed like a guess's, but it counted them itself; and a
/// guess it claimed keeps its entry.
#[test]
fn a_followed_read_is_listed_and_not_counted() {
    let mut ahead = ReadAhead::default();
    ahead.start([(7, 70)]);
    assert!(ahead.claim(7));
    ahead.follow([(7, 71), (9, 90)]);
    assert_eq!([7, 9].map(|k| ahead.ticket(k)), [Some(70), Some(90)]);
    assert!(!ahead.claim(9), "its selection counted the miss");
    assert_eq!((ahead.len(), ahead.counts()), (2, [1, 1]));
}
