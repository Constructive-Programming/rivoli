#!/usr/bin/env python3
"""**The Qwen4-MoE golden writer** (Q2's CPU half): both draws' judged captures in, the vendored
prefill and decode goldens out, magic `RIVQ4GLD`, in the container `qwen4_moe_anchor_golden_parse`
specifies. Every tensor value is a first-party capture's bytes; this module computes none (int32
records are widened to i64, the container's only integer element, and their dtype is pinned).

Not `qwen_anchor_lib.write_golden`/`read_golden`: both are bound to the sibling's magic
(`qwen_anchor_lib.py:432` `MAGIC = b"RIVQWGLD"`, written at :487, asserted at :452), and reusing them
would need an edit to that committed lib. The self-test still reads every file with `read_golden`
on a magic-swapped copy, so the two writers are held to one layout.

Refusals: any failing check or evidence short of the full check set, on either run of either draw,
before any file is written; a release diff not run, run against side a's own version, or missing a
blob on side b; a record class the capture contradicts
(`qwen4_moe_anchor_golden_class`); a selection of zero records, or one leaving a captured
`(family, layer type, mark)` with no record; a parameter alias that is not the parameter squeezed; a
dtype outside the spec; two encodes that differ; a file that does not read back, by the independent
parser, bit-equal to the capture; an `--out` that exists non-empty, lies inside a git work tree, or has no parent (no parent is created).
Files are written to a sibling directory renamed into place last, so a refused run leaves nothing.

**Selection** (`representative-layers-v1`; every record is 6.8 MB prefill and 5.3 MB decode per draw,
measured 2026-12-15 on draw 1). Kept: the model-level records and every record of the first layer of
each layer type plus the PLE host layers, derived from the built model. Dropped and counted:
`repeat_layer` (a layer whose code path a kept layer of its type runs) and `parameter_alias` (a
record that is a drawn parameter squeezed, re-derived by `torchdraw.rs` and pinned by `draw_tensors`).

    HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \\
        /var/cache/rivoli/scratch/qwen4-35b-anchor/venv/bin/python -I -B qwen4_moe_anchor_golden.py \\
        --out DIR --lock /var/cache/rivoli/scratch/qwen4-35b-anchor/venv.lock \\
        --other-root /var/cache/rivoli/scratch/qwen4-35b-work/tf-5.26.0/tree/transformers
"""

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
from typing import NamedTuple

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import transformers  # noqa: E402

import numpy as np  # noqa: E402

import qwen4_moe_anchor_compare as compare  # noqa: E402
import qwen4_moe_anchor_draws as draws  # noqa: E402
import qwen4_moe_anchor_env as env  # noqa: E402
import qwen4_moe_anchor_golden_class as klass  # noqa: E402
import qwen4_moe_anchor_golden_parse as parse  # noqa: E402
import qwen4_moe_anchor_judges as judges  # noqa: E402
import qwen4_moe_anchor_provenance as provenance  # noqa: E402
import qwen4_moe_anchor_stages as stages  # noqa: E402
import qwen4_moe_anchor_taps as taps  # noqa: E402
import qwen4_moe_anchor_tiny as tiny  # noqa: E402
from redproof_lib import check  # noqa: E402

MAGIC = b"RIVQ4GLD"
FLOAT, INT = "float", "int"
WIDTH = {FLOAT: 4, INT: 8}
# dtype -> (section, little-endian element encoding).
ENCODING = {"torch.float32": (FLOAT, "<f4"), "torch.int64": (INT, "<i8"), "torch.int32": (INT, "<i8")}
SELECTION_RULE = "representative-layers-v1"
SELECTION_LIMIT = ("layers 2 and 4-7 are covered only through the model-level tail records, all report, so a "
                   "wrong-weights or wrong-cache-slot fault in those layers is not localised by these goldens")
EXPECTED_CHECKS = {"prefill": stages.PREFILL_CHECKS, "decode": stages.DECODE_CHECKS}
CLASS_NOTE = {
    "exact": "integer plumbing (ids, positions, cumulative-count masks, a grouped selection's tail columns) or "
             "a float row-gather of a stored parameter or byte copy of an earlier exact record: held bit for bit",
    "ordered_selection": "integer ids in the order of fp scores (top-k): two ids whose scores differ by less than "
                         "a kernel's score tolerance may swap; `selection_gaps` gives each record's score source, "
                         "unit and minimum selected and boundary gaps",
    "selection_mask": "a two-valued float mask rebuilt bit for bit from an ordered selection: bit-equal exactly "
                      "when the selected set is equal; `selection_gaps` gives its selection's boundary gap",
    "report": "float arithmetic: scoreable only under its measured tolerance row",
    "stream_exact": "compare.is_exact: decode equals prefill bit for bit inside the reference; not a "
                    "reproducibility claim",
}
RECORD_COLUMNS = ("name", "section", "dtype", "shape", "mark", "class", "stream_exact")
# The release that wrote the checkpoint (`provenance` module doc): a dev build with no artifact.
CHECKPOINT_WRITER = "5.26.0.dev0"


@dataclasses.dataclass(frozen=True)
class Run:
    name: str
    capture: object
    failures: dict
    evidence: dict


@dataclasses.dataclass(frozen=True)
class Judged:
    """One draw's model, its build metadata (`tiny.build`) and its two judged runs."""

    model: torch.nn.Module
    meta: dict
    prefill: Run
    decode: Run


class LayerRule(NamedTuple):
    count: int
    kept: tuple


def judge_draw(draw, plan=taps.Plan()):
    """Captures and judges one draw without raising on a failing check: refusing is the writer's."""
    model, meta = tiny.build(draw)
    tiny.assert_pre_golden(model, model.config)
    cap, failures, evidence = stages.prefill_stage(model, plan=plan)
    prefill = Run("prefill", cap, failures, evidence)
    decode = Run("decode", None, {"prefill": "refused"}, {})
    if cap is not None:
        decode = Run("decode", *stages.decode_stage(model, cap, plan))
    return Judged(model, meta, prefill, decode)


def require_judged(judged):
    for run in (judged.prefill, judged.decode):
        check(run.capture is not None and not run.failures,
              f"refusing a golden: {judged.meta['salt']} {run.name} judges failed: {sorted(run.failures)}")
        check(set(run.evidence) == set(EXPECTED_CHECKS[run.name]),
              f"refusing a golden: {run.name} evidence {sorted(run.evidence)} is not the full check set")


# Selection.
def layer_rule(model):
    """The first layer of each layer type, and every PLE host layer."""
    first = {}
    for i, layer in enumerate(model.model.layers):
        first.setdefault(layer.layer_type, i)
    hosts = {i for i, layer in enumerate(model.model.layers) if layer.ple is not None}
    return LayerRule(len(model.model.layers), tuple(sorted(set(first.values()) | hosts)))


def _drawn(meta):
    return {r["sha256"]: r["name"] for r in meta["tensors"] if r["kind"] == "drawn"}


def _drop_reason(record, sha, rule, aliases):
    if sha in aliases:
        return "parameter_alias"
    if 0 <= record["layer"] < rule.count and record["layer"] not in rule.kept:
        return "repeat_layer"
    return None


def _cells(cap, names):
    return {(cap.records[n]["family"], cap.records[n]["layer_type"], cap.records[n]["mark"]) for n in names}


def _per_family(cap, kept):
    counts = collections.defaultdict(lambda: [0, 0])
    for r in cap.records.values():
        counts[r["family"]][1] += 1
    for n in kept:
        counts[cap.records[n]["family"]][0] += 1
    return dict(sorted(counts.items()))


def _alias_row(model, record, param_name):
    """The alias's two shapes, held to the squeeze relation and to bit equality with the parameter."""
    param = dict(model.named_parameters())[param_name].detach()
    shape = list(record["tensor"].shape)
    check(list(param.squeeze().shape) == shape and judges.same(param.reshape(shape), record["tensor"]),
          f"{record['site']}.{record['part']}: alias of {param_name} {list(param.shape)} is {shape}, not its squeeze")
    return {"param": param_name, "param_shape": list(param.shape), "record_shape": shape, "relation": "squeeze"}


def selection(judged, cap):
    """`(kept names in capture order, the selection metadata)`."""
    rule, aliases = layer_rule(judged.model), _drawn(judged.meta)
    shas = {n: draws.tensor_sha(r["tensor"]) for n, r in cap.records.items()}
    why = {n: _drop_reason(r, shas[n], rule, aliases) for n, r in cap.records.items()}
    kept = [n for n, w in why.items() if w is None]
    check(kept, f"zero records selected from {len(why)} captured: refusing an empty golden")
    lost = _cells(cap, cap.records) - _cells(cap, kept)
    check(not lost, f"the selection leaves captured (family, layer type, mark) cells with no record: {sorted(lost)}")
    return kept, {
        "rule": SELECTION_RULE, "limit": SELECTION_LIMIT, "layer_count": rule.count, "layers_kept": list(rule.kept),
        "captured": len(why), "kept": len(kept), "dropped": dict(collections.Counter(w for w in why.values() if w)),
        "parameter_aliases": {n: _alias_row(judged.model, cap.records[n], aliases[shas[n]])
                              for n, w in why.items() if w == "parameter_alias"},
        "per_family_kept_of_captured": _per_family(cap, kept),
    }


# Encoding.
def _u64(v):
    return struct.pack("<Q", v)


def _str(s):
    b = s.encode()
    return _u64(len(b)) + b


def _plain(o):
    return sorted(o) if isinstance(o, (set, frozenset)) else str(o)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_plain)


def _sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def _shape(record):
    return list(record["tensor"].shape)


def _entry(name, record, cls):
    enc = ENCODING.get(record["dtype"])
    check(enc is not None, f"{name}: dtype {record['dtype']} has no section in the container")
    data = record["tensor"].detach().contiguous().numpy().astype(enc[1]).tobytes()
    return {"name": name, "section": enc[0], "dtype": record["dtype"], "shape": _shape(record),
            "mark": record["mark"], "class": cls, "stream_exact": compare.is_exact(record), "data": data}


def _tensor(e):
    dims = b"".join(_u64(d) for d in e["shape"])
    return _str(e["name"]) + _u64(len(e["shape"])) + dims + _u64(len(e["data"]) // WIDTH[e["section"]]) + e["data"]


def _section(entries):
    return _u64(len(entries)) + b"".join(_tensor(e) for e in entries)


def capture_identity(cap):
    return {"threads": list(cap.meta["threads"]), "cpu_capability": cap.meta["cpu_capability"],
            "env": {k: os.environ.get(k) for k in sorted(env.PINNED_ENV)}}


def _summary(judged):
    pre, dec = judged.prefill, judged.decode
    return stages.summary((pre.capture, pre.evidence), (dec.capture, dec.evidence))


def _identity_meta(judged, run, header):
    cap, config = run.capture, _json(judged.model.config.to_dict())
    return [
        ("defect", "None"), ("member", "qwen4_moe"), ("run", run.name), ("salt", judged.meta["salt"]),
        ("torch", torch.__version__), ("transformers", transformers.__version__),
        ("capture_identity", _json(capture_identity(cap))),
        ("tiny_config", config), ("config_sha256", _sha(config)),
        ("draw_digest", judged.meta["digest"]), ("draw_tensors", _json(judged.meta["tensors"])),
        ("capture", _json({k: cap.meta[k] for k in ("run", "ids", "prefix", "recurrent_states_to_keep")
                           if k in cap.meta})),
        ("capture_digest", stages.capture_digest(cap)), ("checks_held", _json(sorted(run.evidence))),
        ("judged_summary", _json(_summary(judged))), ("provenance", _json(header)),
    ]


def _content_meta(sel, entries, gaps, body):
    rows = [[e[c] for c in RECORD_COLUMNS] for e in entries]
    counts = dict(collections.Counter(e["class"] for e in entries))
    kept = {e["name"] for e in entries}
    measured = {n: dict(gaps[n], source_vendored=gaps[n]["source"] in kept) for n in sorted(kept & set(gaps))}
    return [
        ("selection", _json(sel)), ("record_classes", _json({"counts": counts, "meaning": CLASS_NOTE})),
        ("selection_gaps", _json({"meaning": klass.GAP_NOTE, "records": measured})),
        ("records", _json({"columns": RECORD_COLUMNS, "rows": rows})), ("payload_sha256", _sha(body)),
    ]


def _head(meta):
    return MAGIC + _u64(len(meta)) + b"".join(_str(k) + _str(v) for k, v in meta)


def encode_run(judged, run, header):
    """The golden of one judged run: refuses unless both runs of the draw are fully judged."""
    require_judged(judged)
    kept, sel = selection(judged, run.capture)
    cls, gaps = klass.classes(judged.model, run.capture)
    entries = sorted((_entry(n, run.capture.records[n], cls[n]) for n in kept), key=lambda e: e["section"] != FLOAT)
    body = _section([e for e in entries if e["section"] == FLOAT]) + _section([e for e in entries if e["section"] == INT])
    return _head(_identity_meta(judged, run, header) + _content_meta(sel, entries, gaps, body)) + body


# Read-back: the parser and numpy only, never the encoders above.
def _values_equal(t, tensor):
    a = tensor.detach().contiguous().numpy().ravel()
    if t.section == "float":
        return np.array_equal(np.frombuffer(t.raw, "<u4"), a.view(np.uint32))
    return np.array_equal(np.frombuffer(t.raw, "<i8"), a)


def _verify_record(t, row, record, cls):
    want = parse.SECTION_OF_DTYPE.get(record["dtype"])
    check(t.section == want, f"{t.name}: in the {t.section} section, the spec puts {record['dtype']} in {want}")
    check(row["dtype"] == record["dtype"], f"{t.name}: records dtype {row['dtype']}, captured {record['dtype']}")
    shape = list(record["tensor"].shape)
    check(t.shape == shape == row["shape"], f"{t.name}: shape file {t.shape}, records {row['shape']}, captured {shape}")
    labels = (record["mark"], cls, compare.is_exact(record))
    got = (row["mark"], row["class"], row["stream_exact"])
    check(got == labels, f"{t.name}: records mark/class/stream_exact {got}, the capture's {labels}")
    check(_values_equal(t, record["tensor"]), f"{t.name}: payload bits differ from the capture")


def _rows(meta):
    table = json.loads(meta["records"])
    return [dict(zip(table["columns"], r)) for r in table["rows"]]


def verify(blob, judged, run):
    """Reads `blob` back by the layout spec and bit-compares every record with the capture, by name,
    then holds the file order to the spec's; returns the record count."""
    golden = parse.parse(blob)
    meta = dict(golden.meta)
    check(meta.get("defect") == "None", "the defect key is missing or not None")
    check(meta.get("payload_sha256") == hashlib.sha256(golden.payload).hexdigest(), "payload_sha256 does not match the payload")
    rows, names = _rows(meta), [t.name for t in golden.tensors]
    by_name = {r["name"]: r for r in rows}
    kept, _ = selection(judged, run.capture)
    check(len(set(names)) == len(names) == len(rows) and set(names) == set(by_name) == set(kept),
          f"vendored names: {len(names)} in the file, {len(rows)} records rows, {len(kept)} selected, sets differ")
    cls, _gaps = klass.classes(judged.model, run.capture)
    for t in golden.tensors:
        _verify_record(t, by_name[t.name], run.capture.records[t.name], cls[t.name])
    spec_order = sorted(kept, key=lambda n: parse.SECTION_OF_DTYPE[run.capture.records[n]["dtype"]] != "float")
    check(names == [r["name"] for r in rows] == spec_order,
          f"record order: file {names[:3]}..., records {[r['name'] for r in rows][:3]}..., spec {spec_order[:3]}...")
    return len(names)


def write_checked(judged, run, header):
    """The bytes of one run's golden, encoded twice and compared, then read back and verified."""
    blob = encode_run(judged, run, header)
    check(blob == encode_run(judged, run, header), f"{run.name}: two encodes of one capture are not byte-identical")
    verify(blob, judged, run)
    return blob


def fnv1a64(blob):
    """`rivoli_core::hash::fnv1a`, the byte pin the Rust `Vendored` table holds."""
    h = 0xCBF29CE484222325
    for b in blob:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# Provenance and output.
def _side_b_version(other_root):
    check(other_root is not None, "refusing a golden without the release diff: --other-root names no tree")
    root = pathlib.Path(other_root)
    init = (root / "src" / "transformers" if (root / "src" / "transformers").is_dir() else root) / "__init__.py"
    found = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text()) if init.is_file() else None
    check(found is not None, f"refusing a golden: --other-root {other_root} holds no transformers __version__")
    return found.group(1)


def _side_b_role(version):
    check(version != transformers.__version__,
          f"refusing a golden: release-diff side b is {version}, side a's own version: the tree diffed against itself")
    if version == CHECKPOINT_WRITER:
        return f"claims {CHECKPOINT_WRITER}, a dev cycle with no commit pin: unpinned"
    return f"stand-in for {CHECKPOINT_WRITER}, the dev cycle that wrote the checkpoint, which has no release artifact"


def release_header(lock, other_root):
    """`provenance.header` with the release diff run on every blob, and what its side b is and is not."""
    version = _side_b_version(other_root)
    role = _side_b_role(version)
    header = provenance.header(provenance.HeaderArgs(lock, other_root))
    missing = sorted(k for k, v in header["release_diff"].items() if v["sha_b"] is None)
    check(not missing, f"refusing a golden: release-diff side b lacks {missing}: nothing was diffed for them")
    header["release_diff_sides"] = {
        "a": f"the anchor venv's transformers {transformers.__version__}", "b": f"transformers {version}, {role}",
        "verdict": "OPEN: the hunk-by-hunk verdict is not vendored; equal:false rows are recorded, not accepted"}
    return header


def refuse_out(out):
    out = out.resolve()
    check(out.parent.is_dir(), f"--out {out}: its parent does not exist; the writer creates no parents")
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())), f"--out {out} exists and is not empty")
    tree = next((p for p in (out, *out.parents) if (p / ".git").exists()), None)
    check(tree is None, f"--out {out} lies inside the git work tree at {tree}")


def golden_files(judged_draws, header):
    """`{file name: bytes}` for every run of every draw plus `pins.json`, all judged before any encode."""
    for judged in judged_draws:
        require_judged(judged)
    files, pins = {}, {}
    for judged in judged_draws:
        for run in (judged.prefill, judged.decode):
            blob = write_checked(judged, run, header)
            name = f"qwen4-moe-anchor-{run.name}-{judged.meta['salt']}.bin"
            files[name] = blob
            pins[name] = {"len": len(blob), "sha256": _sha(blob), "fnv1a64": f"{fnv1a64(blob):#018x}",
                          "payload_sha256": dict(parse.parse(blob).meta)["payload_sha256"]}
    files["pins.json"] = (_json(pins) + "\n").encode()
    return files


def write_file(path, blob):
    path.write_bytes(blob)


def emit(out, files):
    """Writes `files` into a sibling directory, then renames it onto `out` (an empty `--out` is replaced
    by the rename itself, never removed first); on failure removes the sibling and only it."""
    refuse_out(out)
    out = out.resolve()
    partial = out.parent / f".{out.name}.partial"
    check(not partial.exists(), f"{partial} is left from an earlier run")
    partial.mkdir()
    try:
        for name, blob in files.items():
            write_file(partial / name, blob)
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def publish(out, judged_draws, header):
    refuse_out(out)
    files = golden_files(judged_draws, header)
    emit(out, files)
    return files


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--other-root", required=True)
    return ap.parse_args()


def main():
    args = _args()
    env.preflight()
    refuse_out(args.out)
    header = release_header(args.lock, args.other_root)
    with contextlib.redirect_stdout(sys.stderr):
        judged = [judge_draw(d) for d in draws.DRAWS]
    files = publish(args.out, judged, header)
    print(files["pins.json"].decode(), end="")


if __name__ == "__main__":
    main()
