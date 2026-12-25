//! The no-C-twin waivers — [`ORACLE_VALIDATED`] and [`ROW_SUITES`] — and their both-ends
//! checks, split out of `kernel_coverage.rs` (2026-12-03) to keep that file under the 800-line
//! soft cap, as `launched_by.rs` was.

use super::launched_by::{LAUNCHED_BY, rowed_as};
use super::{Cited, LAUNCH_STEM, bullet, common, shipped_kernels};
use std::path::Path;

/// New-model kernels with no legacy C twin — owner direction 2026-11-24: inkling needs no C
/// versions. Each is validated against the first-party CPU oracle (`rivoli_oracles`) and the S3
/// anchor through its oracle suite, NOT the C→Rust bit-identity harness, so it is waived the
/// C-twin gate row. It still owes a `=>` launchers row (the arrows census) and an oracle suite
/// (the oracle census). `(kernel, suite)` is checked at both ends in
/// [`super::every_rust_kernel_has_a_gate_row_and_a_launchers_row`]: the name is in `rowed` —
/// a shipped kernel's own row name, or the `LAUNCHED_BY` launcher of a multi-kernel pair — and
/// the suite exists and cites its launcher. A row dies loudly when its kernel stops being
/// shipped or its suite stops covering it — the same both-ends discipline as
/// [`super::DEFERRED`], not an exemption list. A launcher whose suite runs `nrow = 1` does not
/// reach its `R >= 2` instantiations; [`ROW_SUITES`] holds those. The four/eight-row GEMV
/// launchers' `kernel_rows_gemv.rs` entry scores every row directly.
pub(super) const ORACLE_VALIDATED: &[(&str, &str)] = &[
    ("l2_clip", "kernel_inkling_l2clip.rs"),
    ("scaled_l2_clip", "kernel_inkling_l2clip.rs"),
    ("log_scaled_l2_clip", "kernel_inkling_l2clip.rs"),
    ("mxfp8_dequant", "kernel_inkling_dequant.rs"),
    ("nvfp4_dequant", "kernel_inkling_dequant.rs"),
    ("sconv", "kernel_inkling_sconv.rs"),
    ("sconv_dynamic", "kernel_inkling_sconv.rs"),
    ("vaxpy", "kernel_inkling_vaxpy.rs"),
    ("sink_attend", "kernel_inkling_sink_attend.rs"),
    ("message_gate", "kernel_inkling_message_gate.rs"),
    ("kv_scatter", "kernel_inkling_kv_scatter.rs"),
    ("rel_bias_gather", "kernel_inkling_rel_bias.rs"),
    // Inkling-2 Small's MXFP8 routed-expert pair rides its RANGE LAUNCHER's name, not either
    // kernel's: the two phases are one `launch_moe_expert_range_mxfp8_situ` call, which is
    // what the suite cites and what `LAUNCHED_BY` rows them under. The check below therefore
    // asks whether the name is in `rowed` — the launcher names plus the ungrouped kernels —
    // rather than in the shipped-kernel list, which holds only the two phases.
    ("moe_expert_range_mxfp8_situ", "kernel_inkling_moe_mxfp8.rs"),
    (
        "moe_expert_range_f4_situ_f32",
        "kernel_inkling_moe_f4_f32.rs",
    ),
    // V4's k-row speculative verify (2026-12-07): the six `_r{2,3,4}` instantiations have no C
    // twin — the tag's `moe_expert_range_f4` refuses `nrow > 1` — so the launcher's rowed name
    // is waived here and `kernel_rows_moe_f4.rs` scores every row against the C-twinned R = 1
    // launch. (`moe_gateup_f4`/`moe_down_f4` themselves stay under `moe_expert_range_f4`'s
    // bit-identity row.)
    ("moe_expert_range_f4_batch", "kernel_rows_moe_f4.rs"),
    // The routed prefill's gathered launcher (2026-12-09): no C twin, scored row for row
    // against `nrow = 1` launches of the same rows.
    ("moe_expert_range_f4_gather", "kernel_rows_moe_f4.rs"),
    // Inkling 2 Mini's native NVFP4 pair, scored at `NVFP4_EXPERT_REL_TOL` against N0's oracle on
    // real Mini expert bytes (`docs/investigations/inkling-nvfp4.md`).
    ("moe_expert_range_nvfp4_situ", "kernel_inkling_moe_nvfp4.rs"),
    // The decode projections' bf16 GEMV: NEW in the rewrite, so there is no C twin to score
    // bit-for-bit — its suite's f64 reference is the oracle (the kernel's own note says why
    // `gemm_bf16` could not simply be widened instead).
    ("gemv_bf16", "kernel_gemv_bf16.rs"),
    // The key pooling of GLM-5.3-Flash's sparse indexer and its clamped MLP gate (2026-12-25): the
    // references are `rivoli_oracles::keypool` in f64 and the measured SiLU table.
    ("gemm_bf16_grouped", "kernel_gemm_bf16_grouped.rs"),
    ("layernorm_rows_bf16", "kernel_layernorm_rows.rs"),
    ("softmax_pool4_bf16", "kernel_softmax_pool4.rs"),
    ("silu_mul_clamped_bf16", "kernel_silu_mul_bf16.rs"),
    // The verify-block pairs at four and eight rows: each has a dedicated launcher of its own
    // name, and no C twin, so `kernel_rows_gemv.rs` scores every row against the single-row
    // launch — bit for bit, but for the ragged-bf16 scalar fallback it scores relative.
    ("gemv_fp8_r4", "kernel_rows_gemv.rs"),
    ("gemv_bf16_r4", "kernel_rows_gemv.rs"),
    ("gemv_fp8_r8", "kernel_rows_gemv.rs"),
    ("gemv_bf16_r8", "kernel_rows_gemv.rs"),
    // DFlash2's two, likewise new in the rewrite: the reference is `z-lab/dflash/model.py`, so
    // there is no C twin to score bit-for-bit. `kernel_dflash2.rs` ports the conv and the top-16
    // to the CPU and is the oracle the waiver cites.
    ("grouped_dyn_conv_f32", "kernel_dflash2.rs"),
    ("row_topk16_f32", "kernel_dflash2.rs"),
    // V4.1 Engram gate and double-bf16-rounded weight scale (2026-12-07): new in the rewrite,
    // replacing per-layer host D2H/H2D round-trips; oracle-validated by `kernel_v41_ops.rs`.
    ("engram_gate_f32", "kernel_v41_ops.rs"),
    ("bf16_scale_inplace_f32", "kernel_v41_ops.rs"),
    // Qwen's layer-major prefill rows are new Rust entry points with no C entry at the tagged
    // reference. Their oracle is stronger than a transliterated C twin: each row is compared
    // bit-for-bit with the shipped single-row Rust kernel it batches, over ragged row counts,
    // real widths, adversarial inputs and explicit red proofs.
    ("index_topk_rows", "kernel_qwen_indexer_topk_rows.rs"),
    ("gqa_selected_attend", "qwen_qsa_tile.rs"),
    // Absorbed queries over selected groups of a shared bf16 latent cache: no C twin, scored
    // against an f64 oracle at ten times the operator's own fp32 floor.
    ("latent_selected_attend", "kernel_latent_selected_attend.rs"),
    // The member's decode-step kernels (2026-12-24): no C twin; `kernel_decode_ops.rs` compares each
    // bit for bit with the host arithmetic or the shipped kernels it replaces.
    ("gemv_fp8_bf16_table", "kernel_decode_ops.rs"),
    ("sigmoid_scale_f32", "kernel_decode_ops.rs"),
    ("silu_scaled_f32", "kernel_decode_ops.rs"),
    ("gemm_fp8_bf16_rows", "kernel_qwen_prefill_gemm.rs"),
    ("moe_combine_rows", "kernel_qwen_prefill_gemm.rs"),
    // The V4/V4.1 prefill fp8 GEMM on the matrix cores (2026-12-10): bf16 WMMA, so not bitwise
    // to `gemv_fp8_bf16`; scored per output against an f64 oracle at the measured accumulator
    // bound, with three planted defects shown red (`gate-red-proofs.md` §30).
    ("gemm_fp8_bf16_w16", "kernel_gemm_fp8_w16.rs"),
    // First-party W8A8's activation quantiser (Qwen4-35B-A3B): new in the rewrite, so there is
    // no C twin; scored bit for bit against `rivoli_oracles::tileq`'s as-written rule, which the
    // device W8A8 golden selects bitwise (gate-red-proofs.md §42).
    ("act_quant_f8_amax_prefix", "kernel_act_quant_amax.rs"),
    // First-party W8A8's SwiGLU (Qwen4-35B-A3B): no C twin; the suite compares it bit for bit
    // with the device golden's own SiLU table and `h` tap, and with `rivoli_oracles::tileq`
    // through that table elsewhere (gate-red-proofs.md §42-bis).
    ("silu_mul_bf16", "kernel_silu_mul_bf16.rs"),
    // A recurrent layer's token tile (2026-12-25): no C twin; each is compared bit for bit with that
    // many launches of its one-row kernel, which has one.
    ("short_conv_silu_rows_f32", "kernel_recurrent_rows.rs"),
    ("gated_delta_recurrent_rows_f32", "kernel_recurrent_rows.rs"),
    ("moe_gather_rows", "kernel_qwen_prefill_ops.rs"),
    ("moe_scatter_rows", "kernel_qwen_prefill_ops.rs"),
    ("gated_residual_write_rows", "kernel_qwen_prefill_gr.rs"),
    ("rmsnorm_centered_cycle_rows", "kernel_qwen_prefill_gr.rs"),
    ("rope_split_half_tile", "kernel_qwen_prefill_qsa.rs"),
    (
        "gated_residual_collapse_rows_f32",
        "kernel_qwen_prefill_ops.rs",
    ),
    ("rmsnorm_centered_rows_f32", "kernel_qwen_prefill_ops.rs"),
    ("rope_split_half_rows", "kernel_qwen_prefill_ops.rs"),
    ("split_q_gate_rows", "kernel_qwen_prefill_ops.rs"),
    ("topk_rows_i32", "kernel_qwen_prefill_ops.rs"),
    ("vaxpy_rows", "kernel_qwen_prefill_ops.rs"),
    // Wave32 11-bit 4×-ILP tiled rANS decode of routed-expert `RAN4` records (ExpertHeader v3):
    // new in the rewrite, no C twin; `kernel_rans_decode.rs` scores the decode byte-for-byte
    // against the CPU codec through `rans_decode_record`, and its guard rows are the direct
    // launcher call this census matches.
    ("rans_decode", "kernel_rans_decode.rs"),
    // Fused on-the-fly Wave32 11-bit 4-state-ILP rANS + MXFP8 MoE pair: no C twin;
    // `kernel_moe_mxfp8_rans.rs` scores bit-for-bit against `launch_moe_expert_range_mxfp8_situ`.
    (
        "moe_expert_range_mxfp8_rans_situ",
        "kernel_moe_mxfp8_rans.rs",
    ),
    // The routed experts' fp8 projections straight from their compressed records, and the record's
    // decode into a raw slot: no C twin; `kernel_fp8_rans.rs` compares each bit for bit with
    // `gemv_fp8_bf16_table` over the raw slots, or with the slot itself.
    ("gemv_fp8_rans_table_gateup", "kernel_fp8_rans.rs"),
    ("gemv_fp8_rans_table_down", "kernel_fp8_rans.rs"),
    ("fp8_rans_unpack", "kernel_fp8_rans.rs"),
];

/// Whether the row name `row` carries an [`ORACLE_VALIDATED`] waiver.
pub(super) fn waived(row: &str) -> bool {
    ORACLE_VALIDATED.iter().any(|(k, _)| *k == row)
}

/// Whether `kernel` has a [`ROW_SUITES`] row.
fn has_row_suite(kernel: &str) -> bool {
    ROW_SUITES.iter().any(|(k, _)| *k == kernel)
}

/// The [`ORACLE_VALIDATED`] both-ends check: each waived name is a row name (`rowed`), and its
/// oracle suite exists and cites its launcher. A waiver covering a kernel nothing checks is
/// refused — the same discipline as [`super::DEFERRED`], split out to keep the census under the
/// code-health length cap.
pub(super) fn assert_oracle_validated(rowed: &[String]) {
    let cited = Cited::of(&[Path::new("crates/engine/tests")]);
    for (kernel, suite) in ORACLE_VALIDATED {
        // `rowed`, not the shipped-kernel list: an ungrouped kernel's rowed name IS its own
        // name, and a `LAUNCHED_BY` phase's is its launcher's — which `stale_launched_by`
        // separately holds to a shipped kernel, a named static and a launch. So a row here
        // still dies loudly when its kernel or its launcher leaves the tree.
        assert!(
            rowed.iter().any(|k| k == kernel),
            "ORACLE_VALIDATED names `{kernel}`, which is neither a shipped gpu-kernel nor the \
             launcher of one — delete the row"
        );
        assert!(
            common::repo_root()
                .join("crates/engine/tests")
                .join(suite)
                .exists(),
            "ORACLE_VALIDATED `{kernel}`: oracle suite {suite} does not exist"
        );
        assert!(
            cited.cites(kernel),
            "ORACLE_VALIDATED `{kernel}`: no oracle cites launch_{kernel} — the waiver covers a \
             kernel nothing checks"
        );
    }
}

/// `(kernel, suite)`: the `R >= 2` instantiations that ride a multi-row launcher and that NO
/// C-twin bit-identity row can reach, paired with the suite that scores them row-for-row
/// against `R = 1` — the k-row speculative verify's kernels (2026-12-03). A C-twin row reaches
/// an instantiation only where the tag's C has one: `R <= 2`, and only under a launcher that
/// has a C twin at all. So the population is DERIVED, not listed: every shipped `*_r<R>`
/// kernel with `R >= 3`, plus every `R >= 2` one whose `LAUNCHED_BY` launcher is in
/// [`ORACLE_VALIDATED`] — less the phases of a dedicated `_r<R>` launcher (the four/eight-row
/// GEMVs' split-K twins), whose launcher's own row suite already scores every row it runs. The
/// four/eight-row kernels themselves are `ORACLE_VALIDATED` through that suite. `gemv_fp8_r2`
/// is outside the derived population (its C row reaches it) and is held here anyway, because
/// `kernel_rows_gemv.rs` is what proves it row-identical to `R = 1`. Checked at both ends by
/// [`every_rust_only_row_instantiation_has_its_row_suite`].
///
/// Why it exists: `LAUNCHED_BY` once credited `gemv_fp8_r3`/`_r4` to `gemv_fp8`, whose C-twin
/// row cannot reach `R > 2`, and the f4_f32 `_r2..r4` pairs to a range suite that runs
/// `nrow = 1` only — so deleting either row suite left every census green. (CORRECTED
/// 2026-12-05: the four/eight-row kernels now have launchers of their own name and are
/// `ORACLE_VALIDATED` through their own suite — `kernel_gemv_r4.rs` until 2026-12-10, now
/// `kernel_rows_gemv.rs`; R = 3 still rides `gemv_fp8`, and the
/// dedicated launchers' split-K phases are excluded from the derived population below.)
const ROW_SUITES: &[(&str, &str)] = &[
    ("gemv_fp8_r2", "kernel_rows_gemv.rs"),
    ("gemv_fp8_r3", "kernel_rows_gemv.rs"),
    ("gemv_bf16_r2", "kernel_rows_gemv.rs"),
    ("gemv_bf16_r3", "kernel_rows_gemv.rs"),
    ("gemv_f32_r8", "kernel_rows_gemv_f32.rs"),
    ("gemv_fp8_bf16_r2", "kernel_rows_gemv.rs"),
    ("gemv_fp8_bf16_r3", "kernel_rows_gemv.rs"),
    ("gemv_fp8_bf16_r4", "kernel_rows_gemv.rs"),
    ("gemv_fp8_bf16_r5", "kernel_rows_gemv.rs"),
    ("moe_gateup_f4_situ_f32_r2", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_weighted_f32_r2", "kernel_rows_moe_f4.rs"),
    ("moe_gateup_f4_situ_f32_r3", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_weighted_f32_r3", "kernel_rows_moe_f4.rs"),
    ("moe_gateup_f4_situ_f32_r4", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_weighted_f32_r4", "kernel_rows_moe_f4.rs"),
    // V4's pair, the same shape (2026-12-07): `nrow` 2..=4 through
    // `launch_moe_expert_range_f4_batch`, scored against the C-twinned `nrow = 1` launch.
    ("moe_gateup_f4_r2", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_r2", "kernel_rows_moe_f4.rs"),
    ("moe_gateup_f4_r3", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_r3", "kernel_rows_moe_f4.rs"),
    ("moe_gateup_f4_r4", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_r4", "kernel_rows_moe_f4.rs"),
    ("moe_gateup_f4_r5", "kernel_rows_moe_f4.rs"),
    ("moe_down_f4_r5", "kernel_rows_moe_f4.rs"),
];

/// The `R` a kernel's `_r<R>` suffix names, if it has one.
fn rows_of(kernel: &str) -> Option<u32> {
    kernel.rsplit_once("_r")?.1.parse().ok()
}

/// Why `(kernel, suite)` cannot stand, or `None`. The suite must exist, cite the kernel's
/// `LAUNCHED_BY` launcher (`launch_<l>(`) and loop over `NROWS` (`in NROWS`), and the row
/// suites' shared `common::NROWS` literal (`common/rows.rs`) must hold `R` — the literal is the
/// declared population and the loop is what makes it the launched one. An `R` past the shared
/// literal stands only in the suite's own `NROWS_WIDE` literal, looped `in NROWS_WIDE {`
/// (2026-12-08, V4's `_r5`). Residual, stated: a
/// suite that loops `NROWS` over a different launcher than the cited one would pass; both live
/// row suites launch every launcher they cite inside their `NROWS` loop.
fn refusal(kernel: &str, suite: &str) -> Option<String> {
    let r = rows_of(kernel).filter(|&r| r >= 2);
    let launcher = LAUNCHED_BY
        .iter()
        .find(|(k, _)| *k == kernel)
        .map(|(_, l)| *l);
    let (Some(r), Some(l)) = (r, launcher) else {
        return Some("not an `_r<R>` (R >= 2) kernel with a LAUNCHED_BY launcher".into());
    };
    if !shipped_kernels().iter().any(|k| k == kernel) {
        return Some("not a shipped gpu-kernel".into());
    }
    let path = common::repo_root().join("crates/engine/tests").join(suite);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Some(format!("suite {suite} does not exist"));
    };
    let dense: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let rows_rs = common::repo_root().join("crates/engine/tests/common/rows.rs");
    let shared = std::fs::read_to_string(&rows_rs).unwrap_or_else(|e| panic!("{rows_rs:?}: {e}"));
    let shared: String = shared.chars().filter(|c| !c.is_whitespace()).collect();
    // A suite may also declare its own `NROWS_WIDE` for row counts only its kernels reach (V4's
    // `R = 5`); such an R must be in that literal AND looped by `in NROWS_WIDE {`.
    let wide = row_list(&dense, "NROWS_WIDE");
    let in_wide = wide.contains(&r) && dense.contains("inNROWS_WIDE{");
    let checks = [
        (
            text.contains(&format!("{LAUNCH_STEM}{l}(")),
            "never calls launch_<launcher>(",
        ),
        (
            in_wide || row_list(&shared, "NROWS").contains(&r),
            "runs a `common::NROWS` (or its own `NROWS_WIDE`) that lacks this R",
        ),
        (
            in_wide || dense.contains("inNROWS{"),
            "never loops over `NROWS`",
        ),
    ];
    let (_, why) = checks.iter().find(|(ok, _)| !ok)?;
    Some(format!("{suite} {why} (launcher `{l}`, R = {r})"))
}

/// The `const <name>: [usize; N] = [..]` literal in whitespace-stripped `dense`, or empty.
fn row_list(dense: &str, name: &str) -> Vec<u32> {
    dense
        .split_once(&format!("const{name}:[usize;"))
        .and_then(|(_, rest)| rest.split_once("]=[")?.1.split_once(']'))
        .map(|(list, _)| list.split(',').filter_map(|n| n.parse().ok()).collect())
        .unwrap_or_default()
}

/// [`ROW_SUITES`] at both ends: every row stands ([`refusal`]) and is listed once, and every
/// instantiation of the derived population has a row.
#[test]
fn every_rust_only_row_instantiation_has_its_row_suite() {
    let owed: Vec<String> = LAUNCHED_BY
        .iter()
        .filter(|(k, l)| {
            let r = rows_of(k);
            // A phase of a dedicated `_r<R>` launcher (`gemv_fp8_splitk_r4` under
            // `gemv_fp8_r4`) is already scored row-for-row by that launcher's own suite.
            let dedicated = r.is_some() && r == rows_of(l);
            !dedicated && r.is_some_and(|r| r >= 3 || (r >= 2 && waived(l)))
        })
        .map(|(k, _)| k.to_string())
        .collect();
    assert!(
        !owed.is_empty(),
        "the derived row population is empty — wrong scan?"
    );
    let mut report: Vec<String> = ROW_SUITES
        .iter()
        .enumerate()
        .filter_map(|(i, &(k, s))| {
            let twice = ROW_SUITES[..i].iter().any(|(e, _)| *e == k);
            let why = if twice {
                Some("listed twice".into())
            } else {
                refusal(k, s)
            };
            Some(format!("stale ROW_SUITES row ({k}, {s}): {}", why?))
        })
        .collect();
    let unrowed: Vec<&String> = owed.iter().filter(|k| !has_row_suite(k)).collect();
    if !unrowed.is_empty() {
        report.push(format!(
            "R >= 2 instantiations no C-twin row reaches, with no ROW_SUITES row:\n  {}",
            bullet(&unrowed)
        ));
    }
    assert!(report.is_empty(), "\n\n{}", report.join("\n\n"));
    println!(
        "{} Rust-only row instantiations, each scored row-for-row by its suite ({} rows)",
        owed.len(),
        ROW_SUITES.len()
    );
}

/// The one [`ROW_SUITES`] kernel that has a C twin: the tag's `gemv_fp8` takes `nrow = 2`.
const C_TWINNED_ROW: &str = "gemv_fp8_r2";

/// `tests/bit-identity.sh --census` pairs kernels with the tag's C objects and must be told which
/// have no twin. Its list is held here to the waivers above, so a newly waived kernel reddens
/// this test instead of the on-demand census, which is where the list went stale unseen
/// (72 rows red by 2026-12-16). Not seen here: a Rust-only kernel that `LAUNCHED_BY` rows under
/// a C-twinned launcher and that owes no `ROW_SUITES` row; the census itself reddens on it, as
/// it does on a listed kernel that has a C twin or is not in the object.
#[test]
fn the_barrier_census_lists_every_kernel_without_a_c_twin() {
    let path = common::repo_root().join("tests/bit-identity/no-c-twin.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let listed: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    let mut owed: Vec<String> = shipped_kernels()
        .into_iter()
        .filter(|k| waived(rowed_as(k)) || (k != C_TWINNED_ROW && has_row_suite(k)))
        .collect();
    owed.sort();
    assert!(!owed.is_empty(), "no kernel without a C twin — wrong scan?");
    assert_eq!(
        listed, owed,
        "{path:?} (left) is not the sorted list of kernels without a C twin (right)"
    );
}
