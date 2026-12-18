//! INV-5's encoding half: a resident ticket is a real, already-satisfied dependency.
use super::Ticket;

/// **INV-5: an expert cannot be launched without enqueueing its data dependency.**
///
/// The structural half of this is enforced by types and cannot be tested at
/// runtime: [`RoutedPool::submit`] fills [`ResolvedBatch`] and returns no residency
/// mask, so the loop has nothing to branch on and no way to spell "launch without
/// waiting". What IS testable, and what actually broke before, is the encoding — a
/// resident ticket must be a real satisfied dependency rather than a sentinel the
/// consumer has to recognise and skip.
///
/// Timelines start at 0, so `RESIDENT.value == 0` means "wait on 0", which every
/// timeline satisfies on arrival. If it were, say, `u64::MAX` as an "N/A" marker,
/// the consumer would need a branch to avoid deadlocking on it — and that branch is
/// exactly the `hit` mask growing back.
#[test]
fn inv_5_every_descriptor_carries_a_ticket() {
    assert!(
        Ticket::RESIDENT.is_resident(),
        "the resident ticket must read as resident"
    );
    assert_eq!(
        Ticket::RESIDENT.value,
        0,
        "RESIDENT must be value 0 — a timeline starts there, so waiting on it is \
         satisfied immediately. A sentinel that had to be SKIPPED would put a \
         residency branch back in the consumer, which is the bug class this removed."
    );
    // A real fetch ticket is never confusable with a resident one: values are
    // assigned from 1 upward per slot.
    let fetched = Ticket { slot: 3, value: 1 };
    assert!(
        !fetched.is_resident(),
        "the first value a slot hands out must NOT read as already-satisfied"
    );
}
