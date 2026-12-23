#!/usr/bin/env python3
"""The census and the scorer of tests/qwen-parity.sh: what each member's fixture set must be, and
the predicates. Deviceless; the last stderr line is the reason of a red.

  qwen-parity-score.py census <member> <fixture-dir>                      print the required cells
  qwen-parity-score.py score <member> <fixture-dir> <run-dir> <cell...>   judge the engine's files

The counts, the band and the margin bound were fixed before any window was scored
(docs/investigations/qwen4-35b-a3b-port.md, Round 20). They are constants here, never arguments, so
no invocation can shrink the sample and still pass.
"""
import collections
import hashlib
import json
import math
import pathlib
import re
import sys

TOKENS = 256
WINDOW_TEXTS, PROMPT_TEXTS = 40, 8  # the shared texts; a member scores the first `windows` of them
BAND = math.log(1.01)
MAX_SPLIT_MARGIN = 1.125
# Every member with prompts ends a reply on one of these (the checkpoint's own generation config).
STOP_IDS = json.loads((pathlib.Path(__file__).resolve().parent.parent / 'docs/measurement/qwen4-35b-a3b-reference'
                       / 'generation_config.json').read_text(encoding='utf-8'))['eos_token_id']
EXECUTION = 'execution=sequential use_cache=True past_key_values, one input token per forward'

Member = collections.namedtuple('Member', 'name windows prompts revision provenance pipeline arithmetic')
MEMBERS = {m.name: m for m in (
    Member(
        'qwen-flash-next', 24, 0, '236dfdf285828023ca3bcd3f37366c58a3469b13',
        'PROVENANCE sequential-first-party-v1', 'pipeline_dtype=fp32',
        'expert_arithmetic=first-party W8A8 on the GPU: transformers FP8Experts batched_mm over '
        'kernels-community/finegrained-fp8@3c8fcc86, dynamic e4m3 activations, fp32 amax/448 per row '
        'per 128 tile, SwiGLU and slot sum in the pipeline dtype'),
    Member(
        'qwen4-moe', 40, 8, '96ea0a8503cae69ab63ba4710bce595e50d2998e',
        'PROVENANCE=first-party W8A8 experts, fp32 pipeline, scoring reference (owner ruling 2026-12-22)', 'pipeline=fp32',
        'expert_arithmetic=first-party W8A8: e4m3 dynamic activations (amax/448 per 128) x e4m3 weights '
        '(128x128 scales), finegrained-fp8 batched_mm, fp32 in and fp32 out; everything outside the '
        'routed experts fp32, cast from bf16 after the load; n-gram table e4m3, its scale fp32'),
)}


def demand(held, reason):
    if not held:
        sys.exit(reason)


def same_names(where, got, want):
    got, want = collections.Counter(got), collections.Counter(want)
    missing, extra = sorted((want - got).elements()), sorted((got - want).elements())
    demand(not missing and not extra, f'fixture set of {where}: missing {missing}, extra or duplicate {extra}')


def stems(folder, suffix):
    return sorted(p.name.removesuffix(suffix) for p in folder.glob(f'*{suffix}'))


def shared_texts(folder, suffix, label, count):
    """The names of the numbered texts in order. Two copies of one text would count its positions twice."""
    names = stems(folder, suffix)
    same_names(f'{folder}/*{suffix}', [n.split('-')[0] for n in names], [label.format(i + 1) for i in range(count)])
    all_different([folder / f'{n}{suffix}' for n in names], lambda p: p.read_bytes().strip())
    return names


def all_different(paths, content):
    seen = {}
    for path in paths:
        body = content(path)
        demand(body, f'empty fixture: {path}')
        demand(body not in seen, f'duplicate fixture: {path} repeats {seen.get(body)}')
        seen[body] = path


def split_file(path):
    """(header lines without their marks, rows as lists of columns)."""
    demand(path.is_file(), f'file missing: {path}')
    lines = path.read_text(encoding='utf-8').splitlines()
    header = [re.sub(r'^#\s*(rivoli-\S+ v1\s*)?', '', x) for x in lines if x.startswith('#')]
    return header, [x.split() for x in lines if x.strip() and not x.startswith('#')]


def column(path, kind):
    """The value of every row. A second column would be a position nothing checks."""
    try:
        values = [kind(' '.join(row)) for row in split_file(path)[1]]
    except ValueError as err:
        sys.exit(f'malformed row in {path}: {err}')
    demand(all(math.isfinite(v) for v in values), f'non-finite value in {path}')
    return values


def ids_of(path):
    return column(path, int)


def header_values(path, key):
    return [x.removeprefix(key) for x in split_file(path)[0] if x.startswith(key)]


def prompt_ids(path):
    lines = header_values(path, 'prompt-ids ')
    demand(len(lines) == 1, f'{path}: {len(lines)} prompt-ids lines, want 1')
    return lines[0].split()


def check_header(path, member):
    header = split_file(path)[0]
    revisions = set(re.findall(r'\brev=(\S+)', '\n'.join(header)))
    demand(revisions == {member.revision}, f'wrong header: {path} names revision {sorted(revisions)}')
    for want in (EXECUTION, member.arithmetic, member.provenance):
        got = {x for x in header if x.startswith(re.match(r'\w+', want)[0])}
        demand(got == {want}, f'wrong header: {path} says {sorted(got)}, want {want!r}')
    got = {x.split()[0] for x in header if x.startswith('pipeline')}
    demand(got == {member.pipeline}, f'wrong header: {path} says {sorted(got)}, want {member.pipeline!r}')


def check_window(folder, refs, name):
    ids, nll = refs / f'{name}.ids', refs / f'{name}.nll'
    demand(len(ids_of(ids)) == TOKENS, f'short fixture: {ids} has not {TOKENS} ids')
    demand(len(column(nll, float)) == TOKENS - 1, f'short fixture: {nll} has not {TOKENS - 1} rows')
    # A reference holds only for the text it was scored on.
    text = hashlib.sha256((folder / f'{name}.txt').read_bytes()).hexdigest()
    for path in (ids, nll):
        stated = [x for corpus in header_values(path, 'corpus=') for x in re.findall(r'\bsha256=(\S+)', corpus)]
        demand(stated == [text], f'wrong header: {path} was scored on another text than {name}.txt')


def margins(refs, name):
    """(runner-up id, top-two margin) of the reference at every position it can be left at. Where it ended
    its reply, the stop id's own row is in the header, not in the rows."""
    path = refs / f'{name}.top2'
    ids, rows = ids_of(refs / f'{name}.ids'), split_file(path)[1]
    out = []
    try:
        for pos, id1, v1, id2, v2, margin in rows:
            v1, v2, margin = float(v1), float(v2), float(margin)
            demand((int(pos), int(id1)) == (len(out), ids[len(out)]) and margin >= 0
                   and math.isclose(margin, v1 - v2, abs_tol=1e-6), f'{path}: row {len(out)} contradicts itself or the ids')
            out.append((int(id2), margin))
        for stop in header_values(refs / f'{name}.ids', 'stop='):
            if stop.startswith('{'):
                stop = json.loads(stop)
                demand(stop['position'] == len(ids) < TOKENS, f'{path}: stop position {stop["position"]} after {len(ids)} ids')
                out.append((stop['top2'][2], stop['top2'][1] - stop['top2'][3]))
    except (ValueError, IndexError, KeyError, TypeError) as err:
        sys.exit(f'malformed fixture {path}: {err!r}')
    demand(len(out) == min(TOKENS, len(ids) + 1), f'short fixture: {path} covers {len(out)} positions of {len(ids)} ids')
    return out


def census(member, folder):
    """Every fixture this member needs, whole and of the right origin; returns (windows, prompts)."""
    refs = folder / member.name
    windows = shared_texts(folder, '.txt', 'w{:02d}', WINDOW_TEXTS)[:member.windows]
    prompts = shared_texts(folder, '.prompt', 'p{}', PROMPT_TEXTS)[:member.prompts]
    for suffix, want in (('.ids', windows + prompts), ('.nll', windows), ('.top2', prompts)):
        same_names(f'{refs}/*{suffix}', stems(refs, suffix), want)
        for name in want:
            check_header(refs / f'{name}{suffix}', member)
    for name in windows:
        check_window(folder, refs, name)
    all_different([refs / f'{n}.nll' for n in windows], lambda p: tuple(column(p, float)))
    for name in prompts:
        prompt_ids(refs / f'{name}.ids')
        margins(refs, name)
    return windows, prompts


def pooled_reason(refs, run, windows):
    """Print the pooled paired dNLL; return why it is not an equivalence, or None."""
    if not windows:
        return 'no window was scored'
    d = []
    for name in windows:
        ref, got = (column(where / f'{name}.nll', float) for where in (refs, run))
        got_ids = ids_of(run / f'{name}.ids')
        demand(len(ref) == len(got) == len(got_ids) == TOKENS - 1,
               f'{name}: rows ref={len(ref)} engine={len(got)} ids={len(got_ids)}, want {TOKENS - 1}')
        delta = [b - a for a, b in zip(ref, got)]
        print(f'   {name}: N={len(delta)} mean dNLL={sum(delta) / len(delta):+.8f}')
        d.extend(delta)
    n = len(d)
    mean = sum(d) / n
    sd = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** 0.5
    half = 1.96 * sd / n ** 0.5
    lo, hi = mean - half, mean + half
    print(f'   pooled: N={n} sd={sd:.8f} half-width={half:.8f} dNLL mean={mean:+.8f}, 95% CI=[{lo:+.8f},{hi:+.8f}]')
    if half >= BAND:
        return f'underpowered dNLL: N={n} half-width={half:.8f} >= +/-{BAND:.8f}'
    if lo < -BAND or hi > BAND:
        return f'dNLL mean={mean:+.8f} CI=[{lo:+.8f},{hi:+.8f}] outside +/-{BAND:.8f}'
    return None


def split_reason(refs, run, name):
    """Print where the engine first leaves the reference; return why that is a defect, or None. The end
    of a reply is a choice like any other, so an early or late stop is a split at that position, and an
    early one is a near-tie only if a stop id is what the reference nearly chose. What the engine writes
    after a split is not judged: the reference has no row for it."""
    ref_path, got_path = refs / f'{name}.ids', run / f'{name}.ids'
    if prompt_ids(ref_path) != prompt_ids(got_path):
        return f'{name}: prompt ids differ from the reference'
    ref, got = ids_of(ref_path), ids_of(got_path)
    demand(re.findall(r'\btokens=(\d+)', split_file(got_path)[0][0]) == [str(len(got))] and len(got) <= TOKENS,
           f'{got_path}: {len(got)} ids do not match its header')
    if ref == got:
        print(f'   {name}: no split in {len(ref)} ids')
        return None
    at = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), min(len(ref), len(got)))
    ref_id, got_id = (ids[at] if at < len(ids) else 'end' for ids in (ref, got))
    runner_up, margin = margins(refs, name)[at]
    print(f'   {name}: split at position {at}: reference {ref_id}, engine {got_id}, reference margin {margin:.6f}')
    if margin > MAX_SPLIT_MARGIN:
        return f'{name}: split at position {at} where the reference margin is {margin:.6f} > {MAX_SPLIT_MARGIN}'
    if got_id == 'end' and runner_up not in STOP_IDS:
        return f'{name}: the engine ended its reply at position {at}, where the reference runner-up {runner_up} is no stop id'
    return None


def score(member, folder, run, cells):
    refs = folder / member.name
    windows, prompts = census(member, folder)
    demand(len(set(cells)) == len(cells) and set(cells) <= {*windows, *prompts}, 'a scored cell is unknown or repeated')
    reasons = [pooled_reason(refs, run, [n for n in windows if n in cells])]
    ran = [n for n in prompts if n in cells]
    reasons += [split_reason(refs, run, n) for n in ran]
    if len(cells) != len(windows) + len(prompts):
        reasons.append(f'debug subset: {len(cells)} of {len(windows) + len(prompts)} cells, never a verdict')
    reasons = [r for r in reasons if r]
    demand(not reasons, '; '.join(reasons))
    print(f'   {len(windows)} windows and {len(ran)} greedy prompts held')


if __name__ == '__main__':
    command, name, fixtures, *rest = sys.argv[1:]
    demand(name in MEMBERS, f'unknown member {name!r}, have {sorted(MEMBERS)}')
    if command == 'census':
        print('\n'.join(cell for cells in census(MEMBERS[name], pathlib.Path(fixtures)) for cell in cells))
    else:
        demand(command == 'score', f'unknown command {command!r}')
        score(MEMBERS[name], pathlib.Path(fixtures), pathlib.Path(rest[0]), rest[1:])
