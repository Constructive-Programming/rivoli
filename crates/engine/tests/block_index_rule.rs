//! `block_index::BlockRule`: which tokens a query attends, given its blocks. Deviceless.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_engine::block_index::BlockRule;

const RULE: BlockRule = BlockRule {
    group: 4,
    budget: 2,
    max_ctx: 64,
};

#[test]
fn a_query_attends_its_blocks_and_the_open_one() {
    let sel = RULE.expand(17, [1, 3]).expect("complete ids");
    assert_eq!(sel.tokens, [4, 5, 6, 7, 12, 13, 14, 15, 16, 17]);
    assert!(!sel.is_dense);
    let closed = RULE.expand(7, [0, 1]).expect("complete ids");
    assert_eq!(closed.tokens, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(closed.is_dense);
}

#[test]
fn density_ends_where_the_budget_does() {
    assert_eq!(RULE.max_tokens(), 11);
    assert!(RULE.is_dense(11) && !RULE.is_dense(12));
}

#[test]
fn an_unseen_or_unordered_block_is_refused() {
    for (pos, ids, why) in [
        (17, vec![4], "not complete"),
        (17, vec![3, 1], "strictly ascending"),
        (17, vec![1, 1], "strictly ascending"),
        (64, vec![], "max_ctx"),
    ] {
        let e = RULE.expand(pos, ids).expect_err("selection accepted");
        assert!(e.to_string().contains(why), "{e}");
    }
}
