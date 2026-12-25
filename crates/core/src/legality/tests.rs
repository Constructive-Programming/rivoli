//! The legality table's own gates: axis completeness, the full product, anti-vacuity, and
//! one pinned row per architecture. Split from `legality.rs` when the table plus its tests
//! crossed the 800-line cap (`v4_encoding.rs` is the precedent).

#![allow(clippy::expect_used)] // tests: panic-on-failure is the idiom

use super::*;

/// **Every `--mode` value degrades and SAYS so**, on an architecture with no routed
/// format to select — whether because it is dense (Glimmer) or because the checkpoint
/// already chose (V4, K3).
///
/// Not a refusal: [`muse_glimmer`]'s doc carries the argument, and
/// [`every_architecture_with_an_arm_decodes_with_no_flags_typed`] asserts the property.
/// Asserted for the arms through one helper because the property is one property; the
/// rows' own tests still name it, so a reader of any sees the claim.
fn every_mode_falls_back_loudly(arch: Arch) {
    for (name, m) in MODES {
        assert!(
            matches!(decide(arch, Flag::Mode(m)), Outcome::FallbackLoudly(_)),
            "--mode {name} must fall back loudly on {}, not refuse or silently pass: a \
             refusal breaks the no-flags invocation",
            arch.name()
        );
    }
}

/// The three sparse selections refuse on every row that still DEFERS them — GLM, Glimmer
/// and K3, hoisted beside [`every_mode_falls_back_loudly`] on its precedent. V4 left this
/// list at M15: its sparse cells fall back loudly onto the native scored selection, and
/// its row test pins that flip cell by cell.
fn sparse_selections_refuse(arch: Arch) {
    for kind in [AttnKind::Streaming, AttnKind::Dsa, AttnKind::Misa] {
        assert!(
            matches!(decide(arch, Flag::Attn(kind)), Outcome::Refuse(_)),
            "--attn {kind:?} must refuse on {}",
            arch.name()
        );
    }
}

/// `ordinals` must be exactly `0..n`, each once. This is the guard that makes an
/// `ALL` list's completeness checkable: a forgotten variant either collides with an
/// existing ordinal or leaves a gap, and both read as false here.
fn is_dense_permutation(n: usize, ordinals: impl Iterator<Item = usize>) -> bool {
    let mut seen = vec![false; n];
    let mut count = 0;
    for o in ordinals {
        match seen.get_mut(o) {
            Some(slot) if !*slot => *slot = true,
            _ => return false,
        }
        count += 1;
    }
    count == n
}

/// The text a cell prints, if any: `Support` says nothing, the other two verdicts carry one.
fn reason(o: Outcome) -> Option<&'static str> {
    match o {
        Outcome::Support => None,
        Outcome::FallbackLoudly(m) | Outcome::Refuse(m) => Some(m),
    }
}

/// Two architectures whose rows are deliberately ONE row must agree on every flag, so a later
/// edit to either has to say which architecture it meant.
fn rows_agree(member: Arch, row_owner: Arch) {
    for flag in Flag::ALL {
        assert_eq!(
            decide(member, flag),
            decide(row_owner, flag),
            "{}: {}'s row must match {}'s",
            flag.spelling(),
            member.summary(),
            row_owner.summary()
        );
    }
}

/// The product test's domain is only as honest as the two lists it iterates, so the
/// lists are checked first. Dropping an entry is already a compile error (the arrays
/// are fixed-size); what this catches is the shape that still compiles — an entry
/// duplicated or mistyped, which leaves the product covering less than it claims.
#[test]
fn the_axis_lists_are_complete() {
    assert!(
        is_dense_permutation(ARCH_COUNT, Arch::ALL.iter().map(|a| a.ordinal())),
        "Arch::ALL is not every architecture exactly once"
    );
    assert!(
        is_dense_permutation(FLAG_COUNT, Flag::ALL.iter().map(|f| f.ordinal())),
        "Flag::ALL is not every flag exactly once"
    );
}

/// The FULL (arch × flag) product, every cell decided and every non-Support cell
/// carrying a message that names its deferral. An empty or stub message is the
/// failure mode this table exists to prevent — "refused" without a reason is the
/// unhelpful half of a refusal.
#[test]
fn every_arch_flag_cell_is_decided_with_its_reason() {
    let mut cells = 0;
    for arch in Arch::ALL {
        for flag in Flag::ALL {
            let msg = reason(decide(arch, flag)).unwrap_or("");
            assert!(
                msg.is_empty() || msg.len() > 40,
                "{} on {}: a one-word reason is not a reason ({msg:?})",
                flag.spelling(),
                arch.name()
            );
            cells += 1;
        }
    }
    assert_eq!(cells, ARCH_COUNT * FLAG_COUNT, "product iterated short");
}

/// Anti-vacuity. A table that answered `Support` everywhere would pass every check
/// above while deciding nothing, and one that answered `Refuse` everywhere would
/// pass them while refusing the working engine. All three verdicts must have a live
/// cell — including `FallbackLoudly`, which is a real row (`--trace`) rather than a
/// variant kept warm for later; if that row ever goes, so should the variant.
#[test]
fn all_three_verdicts_have_a_live_cell() {
    let all: Vec<Outcome> = Arch::ALL
        .iter()
        .flat_map(|&a| Flag::ALL.iter().map(move |&f| decide(a, f)))
        .collect();
    assert!(all.contains(&Outcome::Support), "nothing is supported");
    assert!(
        all.iter().any(|o| matches!(o, Outcome::Refuse(_))),
        "nothing is refused"
    );
    assert!(
        all.iter().any(|o| matches!(o, Outcome::FallbackLoudly(_))),
        "nothing falls back — delete the variant or restore the row"
    );
}

/// GLM's row, cell by cell, as of M6.
///
/// A deliberate change-detector: the checks above prove the table is TOTAL and not
/// VACUOUS, and neither of them would notice a cell being flipped — which is the one
/// edit that changes what the engine accepts. Pinning the row makes flipping one a
/// decision someone has to record here, next to the argument for it, rather than a
/// diff nothing reads. Update it in the same commit that lands the arm.
#[test]
fn glm_row_is_the_m6_truth() {
    let glm = |f| decide(Arch::GlmMoeDsa, f);
    let refused = |f| matches!(glm(f), Outcome::Refuse(_));
    // The two single-format modes decode; hybrid returns as a FormatPlan.
    assert_eq!(glm(Flag::Mode(Mode::Int3Vq)), Outcome::Support);
    assert_eq!(glm(Flag::Mode(Mode::Int4)), Outcome::Support);
    assert!(refused(Flag::Mode(Mode::Hybrid)), "hybrid must refuse");
    // Dense attention only; the three sparse selections are the post-dense increment.
    assert_eq!(glm(Flag::Attn(AttnKind::Dense)), Outcome::Support);
    sparse_selections_refuse(Arch::GlmMoeDsa);
    assert!(refused(Flag::Mtp), "speculative decode must refuse");
    // --trace is the one degrade-and-say-so cell.
    assert!(matches!(glm(Flag::Trace), Outcome::FallbackLoudly(_)));
    for f in [Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(glm(f), Outcome::Support, "{} must decode", f.spelling());
    }
}

/// Muse Glimmer's row, cell by cell, as of M7 — the same change-detector as
/// [`glm_row_is_the_m6_truth`] and for the same reason: the total and anti-vacuity
/// checks above would not notice a cell being flipped, which is the one edit that
/// changes what the engine accepts.
///
/// **The `--mode` cells are the load-bearing ones** — `FallbackLoudly`, not `Refuse`:
/// [`muse_glimmer`]'s doc carries the argument, and
/// [`every_architecture_with_an_arm_decodes_with_no_flags_typed`] asserts the property.
#[test]
fn muse_glimmer_row_is_the_m7_truth() {
    let g = |f| decide(Arch::MuseGlimmer, f);
    let refused = |f| matches!(g(f), Outcome::Refuse(_));
    // No routed format exists, so every --mode value degrades and SAYS so.
    every_mode_falls_back_loudly(Arch::MuseGlimmer);
    // Dense attention is what this model DOES, not a placeholder.
    assert_eq!(g(Flag::Attn(AttnKind::Dense)), Outcome::Support);
    sparse_selections_refuse(Arch::MuseGlimmer);
    // The three routed-pool knobs. Each is presence-judged by `main`, so refusing them
    // costs an untyped run nothing.
    assert!(refused(Flag::CachePolicy), "a cyclic scan has one policy");
    assert!(
        refused(Flag::Trace),
        "there is no routed-expert stream to trace"
    );
    // Track 3C: the artifact's `drafter/` decides, so the flag is accepted and the ENGINE
    // refuses an artifact without one (`GlimmerPin::build`'s absent-manifest message).
    assert_eq!(
        g(Flag::Mtp),
        Outcome::Support,
        "a Glimmer artifact with a drafter must decode speculatively"
    );
    // The two numbers the partition is a function of.
    for f in [Flag::MaxMem, Flag::Ctx] {
        assert_eq!(g(f), Outcome::Support, "{} must decode", f.spelling());
    }
}

/// The claim the row above rests on, stated as the property rather than as cell
/// values: **an architecture that has an engine arm must decode with NO flags typed.**
///
/// `main` submits `Flag::Mode` and `Flag::Attn` on their resolved defaults and nothing
/// else, so a `Refuse` on either default is a model that cannot be run without knowing
/// which flag to work around. GLM has satisfied this since M4 by accident of every
/// default being `Support`; Glimmer satisfies it by a deliberate `FallbackLoudly`, and
/// the next arm will meet the same bar or fail here.
///
/// The defaults are spelled from [`MODES`]/[`ATTNS`] rather than as variants, because
/// what is being pinned is the pair `main`'s clap attributes actually resolve to.
///
/// > **NARROWED 2026-08-31 (S1), WIDENED BACK TO `Arch::ALL` 2026-12-01 (qwen S6).** From S1
/// > until S6 the domain was `Arch::ALL` MINUS a named armless list, with the excluded
/// > architecture asserted from the other side by its row's own test. Qwen's arm landed last,
/// > so the list is empty and the loop covers the whole population. The fail-closed argument is
/// > unchanged — a new variant reddens here until someone says which side of the line it is on —
/// > and `main`'s `the_arms_and_the_legality_table_agree_about_who_can_start` remains the
/// > cross-check that every architecture here is one `main` can dispatch to.
#[test]
fn every_architecture_with_an_arm_decodes_with_no_flags_typed() {
    let default_mode = parse_in(&MODES, "--mode", "int3-vq").expect("int3-vq parses");
    let default_attn = parse_in(&ATTNS, "--attn", "dense").expect("dense parses");
    // The whole population: the armless list went empty when Qwen's arm landed at S6. `main`'s
    // `the_arms_and_the_legality_table_agree_about_who_can_start` is the cross-check from the
    // other direction — the table must accept a bare invocation on every architecture `main`
    // can dispatch to.
    for arch in Arch::ALL {
        for flag in [Flag::Mode(default_mode), Flag::Attn(default_attn)] {
            assert!(
                !matches!(decide(arch, flag), Outcome::Refuse(_)),
                "{} refuses {} — the default invocation `rivoli DIR --bench N` cannot \
                 start on an architecture that HAS an engine arm",
                arch.name(),
                flag.spelling()
            );
        }
    }
}

/// Qwen4-35B-A3B's row IS Qwen3.8-Flash-Next's, cell by cell — D1 (b) of
/// `docs/investigations/qwen4-35b-a3b-port.md`: the members differ in config values and at the
/// doors, not in any answer a flag can ask for. The row's cells are pinned once, in
/// [`qwen_flash_next_row_is_the_s6_truth`]; this holds the second member to them.
#[test]
fn the_qwen_members_share_one_row_cell_by_cell() {
    rows_agree(Arch::Qwen4Moe, Arch::QwenFlashNext);
}

/// **The shared Qwen row's texts name no member** — red proof (d) of the qwen4-35b-a3b port's
/// Q1. A text two checkpoints print must be true of both, so it carries no member's name, layer
/// or expert counts, draft-layer parameter figure, census path, or the sibling's "widened" grid
/// wording (the newer member's grids are F32 at the source), and none of the two clauses that
/// were already false of the sibling.
///
/// The forbidden tokens are LITERALS, never derived from the consts: a list computed from the
/// text it scores agrees with that text by construction. The texts are read from the row
/// through [`decide`], not named, so a cell re-pointed at a new const is scored too; the
/// distinct-text count stops the examined set from silently shrinking.
#[test]
fn the_shared_qwen_texts_name_no_member() {
    const MEMBER_ONLY: [&str; 23] = [
        // Qwen3.8-Flash-Next: name, counts, draft figure, census path, grid wording.
        "Qwen3.8",
        "Flash-Next",
        "512",
        "48",
        "36",
        "12 QSA",
        "2051",
        "top-10",
        "2.607",
        "qwen-reference",
        "tensor-families.tsv",
        "widened",
        "YaRN",
        // Qwen4-35B-A3B: the same discipline from the other side.
        "Qwen4-35B",
        "A3B",
        "qwen4_moe",
        "qwen4_exp",
        "256",
        "top-8",
        "40 layers",
        "10 QSA",
        // The stale clauses.
        "no converter exists",
        "no decode arm",
    ];
    let mut texts: Vec<&str> = Flag::ALL
        .into_iter()
        .filter_map(|f| reason(decide(Arch::Qwen4Moe, f)))
        .collect();
    texts.sort_unstable();
    texts.dedup();
    assert_eq!(
        texts.len(),
        6,
        "the shared Qwen row quotes six texts (format, attention, trace, DSpark, expert source, \
         fetch ring); got {texts:?}"
    );
    for text in &texts {
        for token in MEMBER_ONLY {
            assert!(
                !text.contains(token),
                "the shared Qwen row names {token:?}, which is one member's fact: {text:?}"
            );
        }
    }
}

/// DeepSeek-V4.1's row, cell by cell. The same change-detector as the two above and for the same
/// reason: the total and anti-vacuity checks would not notice a cell being flipped, which is the
/// one edit that changes what the engine accepts.
///
/// **The eight `FallbackLoudly` cells are the load-bearing ones**, and they are two facts
/// rather than one: `--mode` degrades because the checkpoint owns the routed format, and
/// ALL FOUR `--attn` values because the checkpoint owns the attention — a window plus
/// pooled blocks, with the trained-in block indexer ranking the blocks natively, so there is
/// no context ceiling a refusal could protect. [`deepseek_v41`]'s row doc carries the
/// argument. The no-flags half is [`muse_glimmer`]'s doc and the property test above.
#[test]
fn deepseek_v41_row_cell_by_cell() {
    let v4 = |f| decide(Arch::V41, f);
    every_mode_falls_back_loudly(Arch::V41);
    assert!(
        matches!(v4(Flag::Attn(AttnKind::Dense)), Outcome::FallbackLoudly(_)),
        "--attn dense must fall back loudly: this arm attends a window plus pooled \
         blocks, so `dense` names something the run does not do — and refusing the \
         DEFAULT would break the no-flags invocation"
    );
    // The three sparse values fall back together onto the ONE const, exactly as the three
    // `--mode` values do — the checkpoint's attention is the same whichever was typed.
    for kind in [AttnKind::Streaming, AttnKind::Dsa, AttnKind::Misa] {
        assert_eq!(
            v4(Flag::Attn(kind)),
            Outcome::FallbackLoudly(BLOCK_INDEXER_SELECTS_NATIVELY),
            "--attn {kind:?} must proceed loudly: the scored selection is native, so a \
             refusal would kill exactly the runs the flag's intent describes"
        );
    }
    assert!(
        BLOCK_INDEXER_SELECTS_NATIVELY.contains("no context ceiling"),
        "the const must say the selection imposes no context ceiling"
    );
    // The MTP refusal is V4's OWN, not the shared deferral: a user told to wait for a
    // draft head would be waiting for the wrong thing. Pinned to the named const, so
    // quoting GLM's wording is a red diff here rather than a drift.
    assert_eq!(
        v4(Flag::Mtp),
        Outcome::Refuse(MTP_NEEDS_A_MULTI_ROW_EXPERT_KERNEL)
    );
    assert!(
        MTP_NEEDS_A_MULTI_ROW_EXPERT_KERNEL.contains("KERNEL"),
        "V4's --mtp reason must name the kernel"
    );
    // --trace degrades rather than refusing: the capture is still written and its decode
    // half is faithful.
    assert!(matches!(v4(Flag::Trace), Outcome::FallbackLoudly(_)));
    // The three knobs that are MORE real here than on GLM — the routed set cannot fit.
    for f in [Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(v4(f), Outcome::Support, "{} must decode", f.spelling());
    }
}

/// Kimi-K3's row, cell by cell, as of M9 — the same change-detector as the three above
/// and for the same reason: the total and anti-vacuity checks would not notice a cell
/// being flipped, which is the one edit that changes what the engine accepts.
///
/// **The `--mode` cells are the load-bearing ones**, exactly as on V4 — the no-flags
/// argument is [`muse_glimmer`]'s doc and the property test above. `--attn dense` is
/// `Support` on Glimmer's precedent (the row's own doc carries the argument), and
/// `--trace` is plain `Support` — the one cell where this arm is strictly simpler than
/// GLM, because a token-sequential prefill has nothing to fall back FROM.
#[test]
fn kimi_k3_row_is_the_m9_truth() {
    let k3 = |f| decide(Arch::KimiK3, f);
    every_mode_falls_back_loudly(Arch::KimiK3);
    assert_eq!(k3(Flag::Attn(AttnKind::Dense)), Outcome::Support);
    sparse_selections_refuse(Arch::KimiK3);
    // The MTP refusal is K3's OWN and must not quote either sibling's: GLM waits on a
    // draft head, V4 on one kernel — a K3 user waits on TWO kernels, and the recurrence
    // is the one no other arm has. Pinned to the named const.
    assert_eq!(k3(Flag::Mtp), Outcome::Refuse(K3_MTP_NEEDS_TWO_KERNELS));
    assert!(
        K3_MTP_NEEDS_TWO_KERNELS.contains("KDA"),
        "K3's --mtp reason must name the recurrence"
    );
    // --trace: Support, not GLM's FallbackLoudly — flipping this cell to a fallback
    // would warn about a token-major degrade this arm cannot even perform.
    assert_eq!(k3(Flag::Trace), Outcome::Support);
    // The three knobs, of which --ctx is the header's own example of per-arch variance:
    // it sizes the 24 MLA caches and the KDA state not at all.
    for f in [Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(k3(f), Outcome::Support, "{} must decode", f.spelling());
    }
}

/// Qwen3.8-Flash-Next's row, cell by cell, as of S6 — the change-detector that replaced the
/// S1 refusal row when the arm landed.
///
/// The four `--attn` values and every `--mode` fall back loudly (the checkpoint owns both the
/// attention schedule and the FP8 block-128 expert format), `--cache-policy`/`--max-mem`/`--ctx`
/// are supported, `--trace` refuses because the arm streams FP8 experts from safetensors rather
/// than through the v2 binary pool, and `--mtp` is supported (an artifact without `drafter/` is
/// refused when the pin is built, with `--mtp needs the artifact's drafter/`).
///
/// Pinned to the CONSTS, so a cell moving without this test moving is a red diff rather than
/// a silently accepted flag; and the fragments are pinned too, because `tests/smoke-qwen.sh`
/// asserts the CLI's refusal text against the table's own message fragments, and a fragment
/// that can drift here would drift there unnoticed.
///
/// > **CORRECTED 2026-12-01 (qwen S6).** This test was
/// > `qwen_flash_next_row_refuses_every_flag_as_of_s1` and asserted that EVERY cell refused;
/// > the arm flips all but `--trace`, so it is a change-detector like the four other rows' tests
/// > now.
#[test]
fn qwen_flash_next_row_is_the_s6_truth() {
    let q = |f| decide(Arch::QwenFlashNext, f);
    every_mode_falls_back_loudly(Arch::QwenFlashNext);
    for kind in [
        AttnKind::Dense,
        AttnKind::Streaming,
        AttnKind::Dsa,
        AttnKind::Misa,
    ] {
        assert_eq!(
            q(Flag::Attn(kind)),
            Outcome::FallbackLoudly(QWEN_ATTN_IS_GDN_PLUS_QSA),
            "--attn {kind:?} on qwen must fall back loudly"
        );
    }
    for f in [Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(
            q(f),
            Outcome::Support,
            "{} must decode on qwen",
            f.spelling()
        );
    }
    assert_eq!(q(Flag::Trace), Outcome::Refuse(QWEN_TRACE_NOT_AVAILABLE));
    assert_eq!(q(Flag::Mtp), Outcome::Support);
    assert_fragments(&[
        (EXPERT_FORMAT_IS_FP8_BLOCK128, "FP8"),
        (QWEN_ATTN_IS_GDN_PLUS_QSA, "GatedDeltaNet"),
        (QWEN_ATTN_IS_GDN_PLUS_QSA, "toggles nothing"),
        (QWEN_TRACE_NOT_AVAILABLE, "directly from safetensors shards"),
    ]);
}

/// **The four snapshot knobs belong to V4.1**, every architecture checked: V4.1 supports them,
/// GLM-5.3-Flash `--expert-copy` alone, every other cell refuses with the knob's own reason, and the reasons carry the fragments
/// `tests/smoke-glm.sh` asserts the CLI's stderr against.
#[test]
fn v41_knobs_are_v41s_but_for_the_copy_glm5_next_reads() {
    use super::v41_knob::{
        DSPARK_DRAFTS_FOR_V41_ONLY, EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS,
        FETCH_RING_IS_WIRED_INTO_V41,
    };
    let refusal = |k| match k {
        V41Knob::ScalesInRam | V41Knob::ExpertCopy => EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS,
        V41Knob::FetchRing => FETCH_RING_IS_WIRED_INTO_V41,
        V41Knob::Dspark => DSPARK_DRAFTS_FOR_V41_ONLY,
    };
    let knobs: Vec<V41Knob> = Flag::ALL
        .iter()
        .filter_map(|f| match f {
            Flag::V41Knob(k) => Some(*k),
            Flag::Mode(_)
            | Flag::Attn(_)
            | Flag::CachePolicy
            | Flag::MaxMem
            | Flag::Ctx
            | Flag::Trace
            | Flag::Mtp => None,
        })
        .collect();
    assert_eq!(knobs.len(), 4, "the four knobs, from Flag::ALL");
    for arch in Arch::ALL {
        for &k in &knobs {
            let copied = (arch, k) == (Arch::Glm5Next, V41Knob::ExpertCopy);
            let want = if arch == Arch::V41 || copied {
                Outcome::Support
            } else {
                Outcome::Refuse(refusal(k))
            };
            assert_eq!(
                decide(arch, Flag::V41Knob(k)),
                want,
                "{k:?} on {}",
                arch.name()
            );
        }
    }
    assert_fragments(&[
        (
            EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS,
            "streams no V4.1 snapshot",
        ),
        (
            FETCH_RING_IS_WIRED_INTO_V41,
            "wired into the DeepSeek V4.1 pin only",
        ),
        (DSPARK_DRAFTS_FOR_V41_ONLY, "3-layer drafter"),
    ]);
}

/// GLM-5.3-Flash's row, cell by cell. The V4.1 knobs are pinned over every architecture
/// by [`v41_knobs_are_v41s_but_for_the_copy_glm5_next_reads`].
#[test]
fn glm5_next_row_cell_by_cell() {
    let g = |f| decide(Arch::Glm5Next, f);
    for (_, m) in MODES {
        let want = Outcome::FallbackLoudly(EXPERT_FORMAT_IS_FP8_BLOCK128);
        assert_eq!(g(Flag::Mode(m)), want, "{m:?}");
    }
    for (_, a) in ATTNS {
        let want = Outcome::FallbackLoudly(GLM5_NEXT_ATTN_IS_THE_CHECKPOINTS);
        assert_eq!(g(Flag::Attn(a)), want, "{a:?}");
    }
    for f in [Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(g(f), Outcome::Support, "{}", f.spelling());
    }
    assert_eq!(
        g(Flag::Trace),
        Outcome::FallbackLoudly(GLM5_NEXT_TRACE_PREFILL_IS_LAYER_MAJOR)
    );
    assert_eq!(g(Flag::Mtp), Outcome::Refuse(GLM5_NEXT_MTP_NOT_BUILT));
    assert_fragments(&[
        (GLM5_NEXT_ATTN_IS_THE_CHECKPOINTS, "KDA recurrences"),
        (GLM5_NEXT_TRACE_PREFILL_IS_LAYER_MAJOR, "LAYER-MAJOR"),
        (GLM5_NEXT_MTP_NOT_BUILT, "DRAFT LAYER"),
    ]);
}

/// Pin a row's consts against the fragments its smoke script greps. ONE author for both Inkling
/// rows, so a reworded const reddens in every place it is quoted rather than in one of two.
fn assert_fragments(pairs: &[(&str, &str)]) {
    for (text, frag) in pairs {
        assert!(text.contains(frag), "missing fragment {frag:?} in {text:?}");
    }
}

/// **Inkling 2 Mini's row, cell by cell, as of S5** — the change-detector for the arm that
/// landed, on the four rows' precedent: the total and anti-vacuity checks above would not
/// notice a cell being flipped, which is the one edit that changes what the engine accepts.
///
/// Every cell is asserted, including the two `Support` ones, because this row's value is
/// exactly the DISTINCTION — Mini decodes under `--attn dense`, `--max-mem` and `--ctx`, falls
/// back loudly on `--mode`, and refuses the three sparse selections, `--cache-policy` and
/// `--mtp`. `--trace` is `Support` on both members since 2026-12-01: the artifact decides, and a
/// pool-less one is refused at open with [`INKLING_TRACE_NEEDS_POOL`]. The fragment pins at the
/// end are what `tests/smoke-inkling.sh` asserts the CLI's own stderr against, so a reworded const
/// in `legality/messages.rs` reddens here before it can silently stop matching there.
#[test]
fn inkling2_loop_row_is_the_s5_truth() {
    let mini = |f| decide(Arch::Inkling2Loop, f);
    every_mode_falls_back_loudly(Arch::Inkling2Loop);
    sparse_selections_refuse(Arch::Inkling2Loop);
    for f in [
        Flag::Attn(AttnKind::Dense),
        Flag::MaxMem,
        Flag::Ctx,
        Flag::Trace,
    ] {
        assert_eq!(mini(f), Outcome::Support, "{} must decode", f.spelling());
    }
    for (flag, want) in [
        (Flag::Attn(AttnKind::Dsa), INKLING_SPARSE_ATTN_UNSUPPORTED),
        (Flag::CachePolicy, INKLING_MINI_CACHE_POLICY_IS_PREFIX),
        (Flag::Mtp, INKLING_MTP_NOT_LOADED),
    ] {
        assert_eq!(mini(flag), Outcome::Refuse(want), "{}", flag.spelling());
    }
    assert_fragments(&[
        (INKLING_MINI_FORMAT_IS_BF16, "bf16"),
        (INKLING_MINI_FORMAT_IS_BF16, "DEQUANTIZED"),
        (INKLING_SPARSE_ATTN_UNSUPPORTED, "HYBRID"),
        (INKLING_MINI_CACHE_POLICY_IS_PREFIX, "LAYER PREFIX"),
        (INKLING_TRACE_NEEDS_POOL, "NO EXPERT POOL"),
    ]);
}

/// **Inkling 2 Small's row, cell by cell, as of S6** — the change-detector for the arm that
/// landed, on the five rows' precedent: the total and anti-vacuity checks above would not
/// notice a cell being flipped, which is the one edit that changes what the engine accepts.
///
/// Every cell is asserted because this row's value IS the distinction against Mini's: Small
/// accepts `--cache-policy`, which Mini refuses (both accept `--max-mem` and `--trace`), because
/// its experts stream through a real pool rather than a fixed layer prefix.
/// The fragment pins are what `tests/smoke-inkling-small.sh` asserts the CLI's own stderr
/// against, so a reworded const here reddens before it can silently stop matching there.
#[test]
fn inkling2_row_is_the_s6_truth() {
    let small = |f| decide(Arch::Inkling2, f);
    every_mode_falls_back_loudly(Arch::Inkling2);
    sparse_selections_refuse(Arch::Inkling2);
    // The knobs a routed pool spends — the capture first, so this list is not a suffix of
    // `Flag::ALL` (token-sequential prefill makes the trace faithful, K3's argument).
    for f in [Flag::Trace, Flag::CachePolicy, Flag::MaxMem, Flag::Ctx] {
        assert_eq!(small(f), Outcome::Support, "{} must decode", f.spelling());
    }
    assert_eq!(small(Flag::Attn(AttnKind::Dense)), Outcome::Support);
    // The shared refusals are `SMALL`'s and are pinned to their consts in Mini's test —
    // the same arm — so this one carries only what differs plus the MXFP8 wording.
    assert_fragments(&[
        (INKLING_SMALL_FORMAT_IS_MXFP8, "MXFP8"),
        (INKLING_SMALL_FORMAT_IS_MXFP8, ".mxfp8"),
        (INKLING_SMALL_FORMAT_IS_MXFP8, "ue8m0"),
        (INKLING_SPARSE_ATTN_UNSUPPORTED, "HYBRID"),
        (INKLING_MTP_NOT_LOADED, "DRAFT STACK IS NOT IN THE ARTIFACT"),
    ]);
}

/// Every spelling parses back to the variant it names, which is what makes
/// [`name_in`]'s `"?"` fallback unreachable and lets `--dump-ids` headers be compared
/// against command lines.
#[test]
fn vocabularies_round_trip() {
    for (name, m) in MODES {
        assert_eq!(parse_in(&MODES, "--mode", name), Ok(m));
        assert_eq!(name_in(&MODES, m), name);
    }
    for (name, a) in ATTNS {
        assert_eq!(parse_in(&ATTNS, "--attn", name), Ok(a));
        assert_eq!(name_in(&ATTNS, a), name);
    }
    assert!(parse_in(&MODES, "--mode", "int3").is_err());
}
