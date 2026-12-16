//! **The Rust twin regenerates the pinned inputs**: every tensor the device driver draws, hashed
//! as the Python manifest hashed it, against `w8a8_golden_inputs.json` (sha256 in
//! [`super::INPUTS_SHA256`]): the small inputs here, the eight weight draws by [`weights`] in
//! the tests that score them. Deviceless.

use super::draws::{self, DOWN, Proj, SALTS, UP, Weights};
use super::{CASES, Case, route_index, route_weight};
use rivoli_oracles::torchdraw::sha256_of;

const GAUSS_TABLE_SHA256: &str = "581f6f0e675572607bed081834aa47cbd5acc56ba93a6dd5517eb18bf4380119";

/// `(salt index, case, tensor, sha256)` from the pinned inputs file; case `*` is shared by both.
pub(super) const PINS: [(usize, &str, &str, &str); 24] = [
    (
        0,
        "decode",
        "x",
        "54ccf6738e55b43fb2f4d931fee958423d25bdd5c60e32d2f4eb334dca2c5405",
    ),
    (
        0,
        "prefill",
        "x",
        "e33161ce22ed3375bb7fc6e7f40644947414a73075659d594095ea3b14a0c8a3",
    ),
    (
        0,
        "decode",
        "route.index",
        "9cde2fbe6227941af6548c3a5b66d62ea885d6cf2e07c8d9a2d1f76a73e76371",
    ),
    (
        0,
        "prefill",
        "route.index",
        "e7f7e141a2ef457f69fb3861673bb577158c107bece7fe64c329659e73126c8c",
    ),
    (
        0,
        "decode",
        "route.weight",
        "80b46bec2db1c600a14cb189ae66971995d3ae3dd5a2c45134a52b55de427cdd",
    ),
    (
        0,
        "prefill",
        "route.weight",
        "d186c181e39efce31337f645ad7755f42ee4414d4b8fa43ad7350fc6c226b251",
    ),
    (
        0,
        "*",
        "up.s",
        "16b3b986258b99fc91385f340bef09ca8e07adc1f08bbfa8fbe74a416fed538c",
    ),
    (
        0,
        "*",
        "down.s",
        "a2cac1f595c6f8565d8749c91c797eb129e9cd5c123b5f36778662dc0670ddf6",
    ),
    (
        0,
        "*",
        "up.w.uniform",
        "e3c7698dcf69e23cfaa6c00a579e4e964df416b6c03a5ac4b4caba956334ed63",
    ),
    (
        0,
        "*",
        "up.w.gauss",
        "a0a20633cba81ba9b0871579a9273bdd3fad29a15c393793ea899f7ae7935ef1",
    ),
    (
        0,
        "*",
        "down.w.uniform",
        "70982e7056728094366d23d11dd1e3cf8a88bdf85c13f258b5a7b14586bbee35",
    ),
    (
        0,
        "*",
        "down.w.gauss",
        "3be8999f2e124c5056d20707b7d62d11c231bce0c001f2060801474276764598",
    ),
    (
        1,
        "decode",
        "x",
        "ded452b74d55387a2d7422f3b95a4c9260e08bafcda2b65abb5b6a736bbe8175",
    ),
    (
        1,
        "prefill",
        "x",
        "c3cd854fa201a0b4d14a6a3b0fc489754b1bcd49154295c944f9584cf43c083e",
    ),
    (
        1,
        "decode",
        "route.index",
        "89d24c8555fc62628ace8dd9be2eda09a04ba4a311ff078986f31d3afa50785c",
    ),
    (
        1,
        "prefill",
        "route.index",
        "6fe6b7f50385c1036fffcdc22060f1d143c1e1f863fa65606d2d960af18574fe",
    ),
    (
        1,
        "decode",
        "route.weight",
        "da520c46bc32f5bf2041cecc33092a61ae047d15d68028570ea44750fbcc5ad0",
    ),
    (
        1,
        "prefill",
        "route.weight",
        "5b167757e5d556012fd3c366a2028210519d28a599cec3f127c9cf378a3017a3",
    ),
    (
        1,
        "*",
        "up.s",
        "d3629d56ace780261a05e6e844134ce7bf8626c3c56e103448212801e440c98b",
    ),
    (
        1,
        "*",
        "down.s",
        "24a8a8a277bc4922f7d31467867c693eaa3987d92c81f57762f097a97354cc6f",
    ),
    (
        1,
        "*",
        "up.w.uniform",
        "88811a0e78c397b6a366e61b6497231233846203b64a9daf4723dc5ef5a7f310",
    ),
    (
        1,
        "*",
        "up.w.gauss",
        "3f5d31ec4ce351615ad7a21027ec319089702ff4eed068d5a37afaa6efad7210",
    ),
    (
        1,
        "*",
        "down.w.uniform",
        "01f92ec3d5f624b4ca4439ce0ca216f58036015b725a0eb0e7383dbf481ef41d",
    ),
    (
        1,
        "*",
        "down.w.gauss",
        "d4b22ce40fe3c6928d7bc9f6fb2ec68f5aeaac48a7cb9873aefe0ade58ea6026",
    ),
];

pub(super) fn pin(salt: &str, case: &str, tensor: &str) -> &'static str {
    let s = SALTS
        .iter()
        .position(|&x| x == salt)
        .expect("a pinned salt");
    PINS.iter()
        .find(|p| p.0 == s && (p.1 == case || p.1 == "*") && p.2 == tensor)
        .map(|p| p.3)
        .unwrap_or_else(|| panic!("no pin for {salt}/{case}/{tensor}"))
}

/// The little-endian bytes the Python manifest hashed for one non-weight input.
fn small_input(salt: &str, case: Case, tensor: &str) -> Vec<u8> {
    match tensor {
        "x" => draws::le_bf16(&draws::x_rows(salt, case.tokens())),
        "route.index" => draws::le_experts(&route_index(salt, case)),
        "route.weight" => {
            let bits: Vec<u32> = route_weight(salt, case)
                .iter()
                .map(|w| w.to_bits())
                .collect();
            draws::le_u32(&bits)
        }
        "up.s" => draws::le_u32(&draws::proj_scales(salt, UP)),
        "down.s" => draws::le_u32(&draws::proj_scales(salt, DOWN)),
        other => panic!("no small input {other}"),
    }
}

#[test]
fn the_rust_twin_regenerates_the_pinned_small_inputs() {
    assert_eq!(
        sha256_of(&draws::le_u32(&draws::gauss_table())),
        GAUSS_TABLE_SHA256
    );
    let mut checked = 0;
    for &(s, case, tensor, want) in PINS.iter().filter(|p| !p.2.contains(".w.")) {
        // The scales are one draw per salt; either case regenerates them.
        let c = CASES
            .into_iter()
            .find(|c| case == "*" || c.name() == case)
            .expect("a pinned case");
        assert_eq!(
            sha256_of(&small_input(SALTS[s], c, tensor)),
            want,
            "{}/{c}/{tensor}",
            SALTS[s]
        );
        checked += 1;
    }
    assert_eq!(
        checked, 16,
        "2 salts x (x, route.index, route.weight per case; up.s, down.s)"
    );
}

/// One weight draw, held to its pin before anything scores against it. The draws are the
/// expensive inputs (about 1.2e9 MT19937 words over all eight), so they are drawn once, by the
/// tests that score them (T1 draws all eight), and hashed there rather than drawn again here.
pub(super) fn weights(salt: &str, proj: Proj, draw: &str) -> Weights {
    let w = Weights::draw(salt, proj, draw);
    let tensor = format!("{}.w.{draw}", proj.name);
    assert_eq!(
        sha256_of(&w.codes),
        pin(salt, "*", &tensor),
        "{salt}/{tensor}"
    );
    w
}
