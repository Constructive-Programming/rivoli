//! Refused launches: a table of them held to its codes, and the refusals kernels share.

use super::{assert_guards, dev};

/// [`assert_guards`] over launches that differ in `A` alone. `launch` gets a live 4 KiB buffer to
/// name in every pointer: a refused launch touches none of it.
pub fn assert_refused<A>(
    cases: impl IntoIterator<Item = (u32, &'static str, A)>,
    launch: impl Fn(*mut f32, A) -> anyhow::Result<()>,
) {
    let mut scratch = dev(&[0u8; 4096]);
    let p = scratch.ptr_mut().cast();
    assert_guards(
        cases
            .into_iter()
            .map(|(code, what, a)| (code, what, launch(p, a))),
    );
}

/// The `[rows, width, stride]` a kernel over strided rows refuses: an empty extent, and rows that
/// overlap.
pub const STRIDED_REFUSALS: [(u32, &str, [usize; 3]); 3] = [
    (1001, "no rows", [0, 4, 4]),
    (1001, "no width", [1, 0, 4]),
    (1001, "stride below the width", [2, 4, 3]),
];
