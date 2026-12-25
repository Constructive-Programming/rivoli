//! `moe_table::group_by_expert`: a chunk's selections by expert. Deviceless.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_engine::moe_table::{ExpertRows, group_by_expert};

#[test]
fn selections_group_by_expert_in_routed_order() {
    let mut groups = vec![vec![(9, 9)]; 4];
    group_by_expert([2, 0, 3, 2, 0, 2], 2, &mut groups).expect("ids in range");
    let want: [ExpertRows; 4] = [
        vec![(0, 1), (2, 0)],
        vec![],
        vec![(0, 0), (1, 1), (2, 1)],
        vec![(1, 0)],
    ];
    assert_eq!(groups, want);
}

#[test]
fn an_id_outside_the_experts_is_refused() {
    for id in [-1, 4] {
        let e = group_by_expert([0, id], 2, &mut vec![vec![]; 4]).expect_err("id accepted");
        assert!(e.to_string().contains("outside 0..4"), "{e}");
    }
}
