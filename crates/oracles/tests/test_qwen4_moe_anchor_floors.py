#!/usr/bin/env python3
"""**The red proofs of the Qwen4-MoE tolerance measurement** (`qwen4_moe_anchor_floors`). Hold column:
both draws measured in full, the pin built, every report family given one row, every row's margin
printed; draw 1 measured twice to the same numbers. Red column: each plant in `PLANTS` reddens exactly
its declared tag with its declared fragment (`redproof_lib.judge`).

    cd crates/oracles/tests && HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 \\
        MKL_CBWR=AVX2 /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \\
        test_qwen4_moe_anchor_floors.py
"""

import collections
import contextlib
import dataclasses
import pathlib
import sys
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_floors as floors  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
import redproof_lib  # noqa: E402
from redproof_lib import check  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Base:
    model: torch.nn.Module
    meta: dict
    clean: dict
    rows: dict
    measured: list


def _outcome(tag, fn):
    """`({}, "passed")` when `fn()` passes, `({tag: message}, "refused")` when it raises AssertionError."""
    try:
        fn()
    except AssertionError as e:
        return {tag: str(e)}, "refused"
    return {}, "passed"


@contextlib.contextmanager
def _leak(model):
    """A defect that edits the norms and never restores them."""
    with torch.no_grad():
        for m in floors._modules(model, "Qwen4MoeTextRMSNorm"):
            m.weight.sub_(1.0)
    yield


def plant_lift_off(base):
    return _outcome("census", lambda: floors.twin_captures(base.model, collections.Counter(), lift=False))


def plant_lift_foreign(base):
    census = collections.Counter({(floors.MODELING, line): 1 for line in floors.LIFTS})
    census[("cache_utils.py", 1)] = 1
    return _outcome("census", lambda: floors.hold_census(census))


def plant_lift_line_lost(base):
    census = collections.Counter({(floors.MODELING, line): 1 for line in sorted(floors.LIFTS)[1:]})
    return _outcome("census", lambda: floors.hold_census(census))


def plant_vacuous_defect(base):
    nothing = floors.Defect(("rmsnorm",), "nothing", lambda _m: contextlib.nullcontext())
    return _outcome("defect", lambda: floors.defect_signals(base.model, base.rows, base.clean, nothing))


def plant_leaky_defect(base):
    leak = {"leak": floors.Defect(("rmsnorm",), "leak", _leak)}
    return _outcome("weights", lambda: floors.measure_draw(1, leak))


def plant_other_golden(base):
    other = floors.golden_path("prefill", draws.salt_of(2))
    return _outcome("golden", lambda: floors.hold_to_golden(base.clean["prefill"], other))


def plant_single_draw(base):
    return _outcome("draws", lambda: floors.pin(base.measured[:1]))


def plant_line_never_called(base):
    def run():
        with floors._at_line(torch, "sigmoid", 1, floors._gate_ones):
            floors.captures(base.model)

    return _outcome("line", run)


def plant_rope_widened(base):
    def run():
        with mock.patch.object(floors, "_rope64", lambda rotary, _config: rotary.inv_freq.double()):
            floors.float64_twin(base.model)

    return _outcome("rope", run)


def plant_role_in_two_rows(base):
    rows = {run: dict(base.rows[run]) for run in floors.RUNS}
    rows["prefill"]["bogus"] = base.rows["prefill"]["router"][:1]
    return _outcome("roles", lambda: floors._roles(rows, base.clean))


def plant_non_finite_scored(base):
    return _outcome("finite", lambda: floors.rel(torch.tensor([float("nan")]), torch.tensor([1.0])))


def plant_row_without_defect(base):
    def run():
        with mock.patch.dict(floors.DEFECTS):
            del floors.DEFECTS["renorm_dropped"]
            floors.pin(base.measured)

    return _outcome("rows", run)


PLANTS = [
    ("float32 casts not lifted", plant_lift_off, {"census": "float64 lifts at []"}),
    ("a lift outside the modeling file", plant_lift_foreign, {"census": "foreign [('cache_utils.py', 1)]"}),
    ("one cast line not lifted", plant_lift_line_lost, {"census": "the float32 casts are [92,"}),
    ("a defect that moves nothing", plant_vacuous_defect, {"defect": "a defect that targets nothing"}),
    ("a defect that leaves the weights edited", plant_leaky_defect,
     {"weights": "a defect left the drawn weights changed"}),
    ("the other draw's golden", plant_other_golden, {"golden": "recaptured is not the vendored bytes"}),
    ("one draw", plant_single_draw, {"draws": "1 draw: a floor is a max"}),
    ("a line-scoped defect on a line that never calls", plant_line_never_called,
     {"line": "no call from modeling_qwen4_moe.py:1"}),
    ("the twin's inv_freq the float32 table widened", plant_rope_widened,
     {"rope": "the float64 inv_freq is the float32 table widened"}),
    ("one role filed under two rows", plant_role_in_two_rows, {"roles": "roles in more than one row: ["}),
    ("a non-finite value scored", plant_non_finite_scored, {"finite": "a non-finite value scored"}),
    ("a report family no defect targets", plant_row_without_defect,
     {"rows": "defect rows ['router'] on one side only"}),
]


def hold(measured):
    p = floors.pin(measured)
    families = set(measured[0]["rows"]["prefill"])
    check(set(p["rows"]) == families and families, f"rows {sorted(p['rows'])}, report families {sorted(families)}")
    floors.table(p)
    again = floors.measure_draw(draws.DRAWS[0])
    check(again["floors"] == measured[0]["floors"] and again["signals"] == measured[0]["signals"],
          f"draw {draws.DRAWS[0]} measured twice to different numbers")
    print(f"hold: {len(p['rows'])} rows, draw {draws.DRAWS[0]} repeats bit for bit")


def main():
    env.preflight()
    with contextlib.redirect_stdout(sys.stderr):
        measured = [floors.measure_draw(d) for d in draws.DRAWS]
    hold(measured)
    model, meta = tiny.build(draws.DRAWS[0])
    clean = floors.captures(model)
    rows = {run: floors.report_rows(model, meta, clean[run]) for run in floors.RUNS}
    redproof_lib.run_plants(PLANTS, (Base(model, meta, clean, rows, measured),))


if __name__ == "__main__":
    main()
