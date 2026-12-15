#!/usr/bin/env python3
"""**The red proofs of the Qwen4-MoE golden writer** (`qwen4_moe_anchor_golden`). Hold column: both
draws, prefill and decode, write, read back by the independent parser bit-equal to the capture,
encode byte-identically twice, read back by the sibling's `read_golden` on a magic-swapped copy to
the same tensors, carry both masks as `selection_mask`, and publish through the temp-then-rename
path. Red column: each plant in `PLANTS` reddens exactly its declared tag with its declared fragment
(`redproof_lib.judge`); a serializer plant must first be seen to change the bytes, an output plant
to leave no file. Plants run on draw 1. The provenance header is a stand-in except in the
release-diff plants: its own checks are `test_qwen4_moe_anchor_provenance`.

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B \\
        crates/oracles/tests/test_qwen4_moe_anchor_golden.py
"""

import collections
import contextlib
import copy
import dataclasses
import hashlib
import pathlib
import re
import shutil
import sys
import tempfile
import time
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_golden as golden  # noqa: E402
import qwen4_moe_anchor_golden_class as klass  # noqa: E402
import qwen4_moe_anchor_golden_parse as parse  # noqa: E402
import qwen4_moe_anchor_provenance as provenance  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen_anchor_lib  # noqa: E402
import redproof_lib  # noqa: E402
from redproof_lib import check  # noqa: E402

HEADER = {"stand_in": "self-test; the real header is golden.release_header"}
PLANT_RUN = "prefill"
SCRATCH = pathlib.Path("/var/cache/rivoli/scratch/qwen4-35b-work/q2gold")
LOCK = "/var/cache/rivoli/scratch/qwen4-35b-anchor/venv.lock"
MASKS = ("model.layers.3.self_attn.topk_mask.out#0", "model.layers.3.self_attn.attention.in.attention_mask#0")
ALIAS = "model.layers.0.linear_attn.conv.in.weight#0"
SQUARE_RED = taps.Plan(transpose=frozenset({("attention", "out.1")}))


@dataclasses.dataclass(frozen=True)
class Base:
    judged: object
    clean: dict
    tmp: pathlib.Path


def _sha(b):
    return hashlib.sha256(b).hexdigest()[:12]


def _outcome(tag, fn):
    """`{}` when `fn()` passes, `{tag: message}` when it raises AssertionError."""
    try:
        fn()
    except AssertionError as e:
        return {tag: str(e)}
    return {}


def _with_record(judged, name, tensor):
    """`judged` with one prefill record's tensor replaced (the capture copied, the record copied)."""
    cap = copy.copy(judged.prefill.capture)
    cap.records = collections.OrderedDict(cap.records)
    cap.records[name] = dict(cap.records[name], tensor=tensor)
    return dataclasses.replace(judged, prefill=dataclasses.replace(judged.prefill, capture=cap))


# Serializer plants: the writer patched, the file read back by the parser.
def _roundtrip(patch, run_name=PLANT_RUN):
    def plant(base):
        run = getattr(base.judged, run_name)
        with patch():
            blob = golden.encode_run(base.judged, run, HEADER)
        clean = base.clean[run_name]
        check(blob != clean, "the plant did not change the bytes")
        evidence = f"bytes {_sha(clean)} -> {_sha(blob)}, len {len(clean)} -> {len(blob)}"
        return _outcome("roundtrip", lambda: golden.verify(blob, base.judged, run)), evidence
    return plant


def _wrap(name, after):
    """Patch `golden.<name>` so its result passes through `after(result, *args)`."""
    real = getattr(golden, name)
    return lambda: mock.patch.object(golden, name, lambda *a: after(real(*a), *a))


def _entry_field(field, value, when=lambda e: True):
    return _wrap("_entry", lambda e, *_a: dict(e, **{field: value}) if when(e) else e)


def _encoding(dtype, enc):
    return lambda: mock.patch.dict(golden.ENCODING, {dtype: enc})


def _cut(e, *_args):
    """One element fewer in the payload; the count follows the bytes."""
    return dict(e, data=e["data"][:-golden.WIDTH[e["section"]]])


def _reversed_sections():
    real = golden._section
    return mock.patch.object(golden, "_section", lambda entries: real(entries[::-1]))


def _is_int32(e):
    return e["dtype"] == "torch.int32"


def plant_byte_flipped(base):
    blob = bytearray(base.clean[PLANT_RUN])
    blob[-1] ^= 0x01
    return _outcome("roundtrip", lambda: golden.verify(bytes(blob), base.judged, base.judged.prefill)), "last byte xor 1"


def plant_nondeterministic(base):
    stamp = _wrap("_identity_meta", lambda m, *_a: m + [("written_at", str(time.perf_counter_ns()))])
    with stamp():
        return _outcome("determinism", lambda: golden.write_checked(base.judged, base.judged.prefill, HEADER)), "time"


def plant_mask_third_value(base):
    t = base.judged.prefill.capture.records[MASKS[0]]["tensor"].clone()
    t.view(-1)[0] = 1.0
    return _refused(_with_record(base.judged, MASKS[0], t)), "mask element 0 = 1.0"


# Grouped-selection plants on layer 3's last prefill row: groups [1, 2] of 4 complete, tail [16, -1, -1].
SELECT = "model.layers.3.self_attn.indexer.select."


def _edited(name, edit):
    def plant(base):
        t = base.judged.prefill.capture.records[name]["tensor"].clone()
        t, evidence = edit(t)
        return _refused(_with_record(base.judged, name, t)), evidence
    return plant


def _last_row(values, what):
    def edit(t):
        t[0, -1, :len(values)] = torch.tensor(values, dtype=t.dtype)
        return t, f"last row {what}: {t[0, -1].tolist()}"
    return edit


def _tie(t):
    t[0, -1, 2] = t[0, -1, 1]
    return t, f"group 2's score set to group 1's, {t[0, -1, 1].item()}"


def _tail_dropped(t):
    return t[..., :8].contiguous(), "the 3 tail columns cut off"


def _shifted(t):
    return t + 1, f"mask {t[0, :3].tolist()}... + 1"


def _wrong_value(t):
    i = int((t.view(-1) == 0).nonzero()[0])
    t.view(-1)[i] = klass.FLOAT_MIN
    return t, f"mask element {i}: 0 -> fp32 min"


# Class plants: the table moved, the capture contradicts it.
def _table(family, row):
    def plant(base):
        with mock.patch.dict(klass.CLASS_TABLE, {family: row}):
            return _refused(base.judged), f"CLASS_TABLE[{family!r}] = {row}"
    return plant


def _shift_layer(name):
    return re.sub(r"layers\.(\d+)", lambda m: f"layers.{int(m[1]) + 1}", name)


def plant_wrong_score_source(base):
    real = klass.source_name
    shifted = lambda r, src: _shift_layer(real(r, src)) if r["family"] == "router" else real(r, src)  # noqa: E731
    with mock.patch.object(klass, "source_name", shifted):
        return _refused(base.judged), "router ids read against the next layer's logits"


def plant_no_score_source(base):
    with mock.patch.dict(klass.ORDERED_SOURCES):
        del klass.ORDERED_SOURCES[("select", "out")]
        return _refused(base.judged), "select.out taken out of ORDERED_SOURCES"


def plant_family_missing(base):
    with mock.patch.dict(klass.CLASS_TABLE):
        del klass.CLASS_TABLE["router"]
        return _refused(base.judged), "router taken out of CLASS_TABLE"


# Refusal plants: what reaches the writer is not a fully judged, coverable capture.
def _refused(judged, run_name=PLANT_RUN):
    return _outcome("refuse", lambda: golden.encode_run(judged, getattr(judged, run_name), HEADER))


def _quiet_judge(draw, plan):
    with contextlib.redirect_stdout(sys.stderr):
        return golden.judge_draw(draw, plan)


def _replanned(plan):
    def plant(_base):
        bad = _quiet_judge(1, plan)
        evidence = f"prefill failures {sorted(bad.prefill.failures)}, decode failures {sorted(bad.decode.failures)}"
        return _refused(bad), evidence
    return plant


def plant_evidence_short(base):
    evidence = {k: v for k, v in base.judged.decode.evidence.items() if k != "state-chain"}
    bad = dataclasses.replace(base.judged, decode=dataclasses.replace(base.judged.decode, evidence=evidence))
    return _refused(bad), "decode evidence without state-chain"


def plant_no_records(base):
    empty = copy.copy(base.judged.prefill.capture)
    empty.records = collections.OrderedDict()
    bad = dataclasses.replace(base.judged, prefill=dataclasses.replace(base.judged.prefill, capture=empty))
    return _refused(bad), "prefill capture with its records emptied"


def plant_claimed_cells_lost(base):
    rule = golden.LayerRule(len(base.judged.model.model.layers), (1, 3))
    with mock.patch.object(golden, "layer_rule", lambda _m: rule):
        return _refused(base.judged), "layer rule keeps layers 1 and 3"


def plant_alias_not_squeeze(base):
    t = base.judged.prefill.capture.records[ALIAS]["tensor"]
    planted = _with_record(base.judged, ALIAS, t.reshape(t.shape[-1], -1))
    return _refused(planted), f"{ALIAS} reshaped {list(t.shape)} -> {[t.shape[-1], t.shape[0]]}, same bytes"


def plant_dtype_unknown(base):
    with mock.patch.dict(golden.ENCODING):
        del golden.ENCODING["torch.int32"]
        return _refused(base.judged), "int32 taken out of the encoding table"


def _release(other_root):
    return lambda _base: (_outcome("refuse", lambda: golden.release_header(LOCK, other_root)), f"other root {other_root}")


def plant_release_init_only(base):
    root = base.tmp / "init-only"
    root.mkdir()
    (root / "__init__.py").write_text('__version__ = "5.26.0"\n')
    return _release(str(root))(base)


# Output plants: a refused publish leaves nothing behind.
def _left(out):
    partial = out.parent / f".{out.name}.partial"
    check(not partial.exists() and not (out.exists() and any(out.iterdir())), f"files left under {out} or {partial}")


def plant_draw2_refused(base):
    out = base.tmp / "draw2-refused"
    bad = _quiet_judge(2, SQUARE_RED)
    failures = _outcome("refuse", lambda: golden.publish(out, [base.judged, bad], HEADER))
    _left(out)
    return failures, f"draw 2 prefill failures {sorted(bad.prefill.failures)}; nothing under {out.name}"


def _failing_second_write():
    calls, real = [], golden.write_file

    def write(path, blob):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(f"planted failure writing {path.name}")
        real(path, blob)
    return mock.patch.object(golden, "write_file", write)


def _publish_failing(out):
    files = {"a.bin": b"a", "b.bin": b"b", "c.bin": b"c"}
    with mock.patch.object(golden, "golden_files", lambda *_a: files), _failing_second_write():
        try:
            golden.publish(out, [], HEADER)
        except OSError as e:
            return {"write": str(e)}
    return {}


def plant_write_fails_fresh_out(base):
    out = base.tmp / "write-fails"
    failures = _publish_failing(out)
    _left(out)
    check(not out.exists(), f"{out} exists after a failed publish")
    return failures, "second of three writes raises; --out did not exist"


def plant_write_fails_empty_out(base):
    out = base.tmp / "write-fails-empty"
    out.mkdir()
    failures = _publish_failing(out)
    _left(out)
    check(out.is_dir(), f"the user's empty {out} was removed")
    return failures, "second of three writes raises; --out existed empty and still does"


def plant_out_no_parent(base):
    out = base.tmp / "no-parent" / "out"
    failures = _outcome("refuse", lambda: golden.refuse_out(out))
    check(not out.parent.exists(), f"{out.parent} was created")
    return failures, f"--out {out}"


def plant_out_not_empty(base):
    out = base.tmp / "not-empty"
    out.mkdir()
    (out / "stray").write_bytes(b"x")
    return _outcome("refuse", lambda: golden.refuse_out(out)), "one stray file"


def plant_out_in_repo(_base):
    out = HERE / "q2gold-plant-out"
    failures = _outcome("refuse", lambda: golden.refuse_out(out))
    check(not out.exists(), f"{out} was created")
    return failures, f"--out {out}"


PLANTS = [
    ("swapped dims", _roundtrip(_wrap("_shape", lambda s, *_a: s[::-1])), {"roundtrip": "shape file"}),
    ("int32 filed in the float section", _roundtrip(_encoding("torch.int32", ("float", "<f4"))),
     {"roundtrip": "the spec puts torch.int32 in int"}),
    ("float32 written big-endian", _roundtrip(_encoding("torch.float32", ("float", ">f4"))),
     {"roundtrip": "payload bits differ"}),
    ("payload cut, count kept", _roundtrip(_wrap("_tensor", lambda b, *_a: b[:-4])), {"roundtrip": "layout: "}),
    ("record cut, count consistent", _roundtrip(_wrap("_entry", _cut)), {"roundtrip": "is not the product of its shape"}),
    ("record order reversed", _roundtrip(_reversed_sections), {"roundtrip": "record order"}),
    ("sibling magic", _roundtrip(lambda: mock.patch.object(golden, "MAGIC", b"RIVQWGLD")),
     {"roundtrip": "the member's is"}),
    ("records dtype lie", _roundtrip(_entry_field("dtype", "torch.int64", _is_int32)),
     {"roundtrip": "records dtype torch.int64, captured torch.int32"}),
    ("report rows labelled exact", _roundtrip(_entry_field("class", "exact")), {"roundtrip": "mark/class/stream_exact"}),
    ("decode report rows labelled exact", _roundtrip(_entry_field("class", "exact"), "decode"),
     {"roundtrip": "mark/class/stream_exact"}),
    ("stream_exact column inverted", _roundtrip(_wrap("_entry", lambda e, *_a: dict(e, stream_exact=not e["stream_exact"]))),
     {"roundtrip": "mark/class/stream_exact"}),
    ("payload byte flipped", plant_byte_flipped, {"roundtrip": "payload_sha256 does not match"}),
    ("timestamp in meta", plant_nondeterministic, {"determinism": "not byte-identical"}),
    ("ordered rows labelled exact", _roundtrip(_entry_field("class", "exact", lambda e: e["class"] == klass.ORDERED)),
     {"roundtrip": "mark/class/stream_exact"}),
    ("declared mask with a third value", plant_mask_third_value, {"refuse": "holds a value outside {0, fp32 min}"}),
    ("mask with one wrong value of the two", _edited(MASKS[0], _wrong_value), {"refuse": "is not build_selection_mask of"}),
    ("duplicate selected group", _edited(SELECT + "out#0", _last_row([4, 5, 6, 7] * 2, "group 1 twice")),
     {"refuse": "selected groups [1, 1] are not distinct"}),
    ("selected pair swapped", _edited(SELECT + "out#0", _last_row([8, 9, 10, 11, 4, 5, 6, 7], "groups 2, 1")),
     {"refuse": SELECT + "in.scores#0: not the score-ordered top-k"}),
    ("tie among the selected", _edited(SELECT + "in.scores#0", _tie), {"refuse": SELECT + "in.scores#0: a tie"}),
    ("tail column corrupted", _edited(SELECT + "out#0", _last_row([4, 5, 6, 7, 8, 9, 10, 11, 15], "tail 15")),
     {"refuse": "tail columns [15, -1, -1], the first-party construction gives [16, -1, -1]"}),
    ("tail columns dropped", _edited(SELECT + "out#0", _tail_dropped), {"refuse": "ids width 8 is not budget 8"}),
    ("cited mask shifted", _edited(SELECT + "in.attention_mask#0", _shifted), {"refuse": "is not arange from 0"}),
    ("router top-k forced exact", _table("router", {"out.2": klass.EXACT}),
     {"refuse": "CLASS_TABLE says exact, the capture shows ordered_selection"}),
    ("undeclared integer record", _table("rope_table", {"in.0": klass.EXACT}),
     {"refuse": "undeclared integer record rope_table.in.1"}),
    ("gap from the wrong score record", plant_wrong_score_source,
     {"refuse": "model.layers.1.mlp.gate.out.0#0: not the score-ordered top-k"}),
    ("ordered record with no score source", plant_no_score_source,
     {"refuse": "CLASS_TABLE says ordered_selection, the capture shows exact"}),
    ("rope cos forced exact", _table("rope", {"in.cos": klass.EXACT}), {"refuse": "CLASS_TABLE says exact, the capture shows report"}),
    ("rope table cos forced exact", _table("rope_table", {"in.0": klass.EXACT, "in.1": klass.EXACT, "out.0": klass.EXACT}),
     {"refuse": "model.rotary_emb.out.0#0: CLASS_TABLE says exact, the capture shows report"}),
    ("embedding lookup flipped to report", _table("embedding", {"in.0": klass.EXACT}),
     {"refuse": "model.embed_tokens.out#0: CLASS_TABLE says report, the capture shows exact"}),
    ("family missing from the class table", plant_family_missing, {"refuse": "family router has no class row"}),
    ("prefill judge red", _replanned(SQUARE_RED), {"refuse": "prefill judges failed"}),
    ("decode judge red, prefill golden asked", _replanned(taps.Plan(uncompared=frozenset({"embedding"}))),
     {"refuse": "decode judges failed"}),
    ("evidence short of the check set", plant_evidence_short, {"refuse": "is not the full check set"}),
    ("zero records", plant_no_records, {"refuse": "zero records selected from 0 captured"}),
    ("selection loses the claimed cells (layers 1, 3)", plant_claimed_cells_lost,
     {"refuse": ("(family, layer type, mark) cells with no record", "'linear_attention', 'claimed'")}),
    ("alias that is not the squeeze", plant_alias_not_squeeze, {"refuse": "not its squeeze"}),
    ("dtype outside the spec", plant_dtype_unknown, {"refuse": "dtype torch.int32 has no section"}),
    ("release diff missing", _release(None), {"refuse": "without the release diff"}),
    ("release diff root without transformers", _release(str(SCRATCH)), {"refuse": "holds no transformers __version__"}),
    ("release diff against side a itself", _release(str(provenance.package_root())), {"refuse": "side a's own version"}),
    ("release diff side b holds only __init__.py", plant_release_init_only, {"refuse": "release-diff side b lacks"}),
    ("draw 2 refused, nothing written", plant_draw2_refused, {"refuse": "qwen4-moe-anchor-2 prefill judges failed"}),
    ("a write fails inside publish, --out absent", plant_write_fails_fresh_out, {"write": "planted failure writing b.bin"}),
    ("a write fails inside publish, --out empty", plant_write_fails_empty_out, {"write": "planted failure writing b.bin"}),
    ("out with no parent", plant_out_no_parent, {"refuse": "its parent does not exist"}),
    ("out not empty", plant_out_not_empty, {"refuse": "exists and is not empty"}),
    ("out inside the repo", plant_out_in_repo, {"refuse": "inside the git work tree"}),
]


def _sibling_reads(blob, tmp):
    """The sibling's `read_golden` on a magic-swapped copy names the same tensors with the same bytes."""
    path = tmp / "sibling-copy.bin"
    path.write_bytes(qwen_anchor_lib.MAGIC + blob[8:])
    meta, floats, ints = qwen_anchor_lib.read_golden(path)
    theirs = {n: (list(s), raw) for sec in (floats, ints) for n, (s, _v, raw) in sec.items()}
    mine = {t.name: (t.shape, t.raw) for t in parse.parse(blob).tensors}
    check(meta["defect"] == "None" and theirs == mine, f"the sibling reader disagrees on {len(theirs)} vs {len(mine)}")
    return len(theirs)


def _masks_classed(judged):
    cls, _gaps = klass.classes(judged.model, judged.prefill.capture)
    check(all(cls[m] == klass.MASK for m in MASKS), f"mask classes {[cls[m] for m in MASKS]}")


def hold(judged, tmp):
    """Both runs write, verify, encode byte-identically and read back by the sibling; returns `{run: bytes}`."""
    _masks_classed(judged)
    out = {}
    for run in (judged.prefill, judged.decode):
        out[run.name] = golden.write_checked(judged, run, HEADER)
        n = golden.verify(out[run.name], judged, run)
        check(n > 0 and _sibling_reads(out[run.name], tmp) == n, f"{run.name}: verified {n} records")
        print(f"hold {judged.meta['salt']} {run.name}: {n} records, {len(out[run.name])} bytes, sha256 {_sha(out[run.name])}")
    return out


def hold_publish(judged, clean, tmp):
    out = tmp / "published"
    golden.publish(out, list(judged.values()), HEADER)
    written = {p.name: p.read_bytes() for p in out.iterdir()}
    want = {f"qwen4-moe-anchor-{r}-{judged[d].meta['salt']}.bin": clean[d][r] for d in clean for r in clean[d]}
    check({k: v for k, v in written.items() if k != "pins.json"} == want and "pins.json" in written,
          f"published {sorted(written)}")
    print(f"hold publish: {len(written)} files under {out.name}, no partial dir left")


def main():
    env.preflight()
    with contextlib.redirect_stdout(sys.stderr):
        judged = {d: golden.judge_draw(d) for d in draws.DRAWS}
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="selftest-", dir=SCRATCH))
    try:
        clean = {d: hold(j, tmp) for d, j in judged.items()}
        check(clean[1] != clean[2], "the two draws wrote the same bytes")
        hold_publish(judged, clean, tmp)
        redproof_lib.run_plants(PLANTS,
                                (Base(judged[1], clean[1], tmp),))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
