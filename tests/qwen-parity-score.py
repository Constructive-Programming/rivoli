#!/usr/bin/env python3
"""The census and the scorer of tests/qwen-parity.sh: what each member's fixture set must be, and
the predicates. Deviceless; the last stderr line is the reason of a red.

  qwen-parity-score.py census <member> <fixture-dir>                      print the required cells
  qwen-parity-score.py score <member> <fixture-dir> <run-dir> <cell...>   judge the engine's files
  qwen-parity-score.py show <member> <field>                              print one value of the member table
  qwen-parity-score.py load32 <member> <cell-dir> <out-file>              a scored cell as the smoke gate's 32 ids

A member's greedy reference is of one of two kinds. A sequential one is the reference's own reply, and
says nothing past the first difference. A forced one is the reference's choice at every position of the
engine's reply, so every difference is judged, and it holds for that reply alone.

The counts, the band and the margin bound were fixed before any window was scored
(docs/investigations/qwen4-35b-a3b-port.md, Round 20). They are constants here, never arguments, so
no invocation can shrink the sample and still pass.
"""
import collections
import hashlib
import itertools
import json
import math
import pathlib
import re
import sys

TOKENS = 256
WINDOW_TEXTS, PROMPT_TEXTS = 40, 8  # the shared texts; a member scores the first `windows` of them
BAND = math.log(1.01)
LOAD_IDS = 32  # what the smoke gate's load32 cell decodes
EXECUTION = 'execution=sequential use_cache=True past_key_values, one input token per forward'


def stop_ids(reference):
    """The ids that end a reply, from the checkpoint's own generation config."""
    config = pathlib.Path(__file__).resolve().parent.parent / 'docs/measurement' / reference / 'generation_config.json'
    return json.loads(config.read_text(encoding='utf-8'))['eos_token_id']


# lengths: the tokens of each shared text. index: the file that names a model directory's tensors.
# max_margin: the largest reference margin at which the first party changes its own top token between two of
# its own valid runs, so an engine's split at or below it says nothing about the engine.
# accepted: single splits above it that the owner accepted, (prompt, position, reference id, engine id, margin).
# Each is that one split and no other, and is red once a reply reaches its position without it.
Member = collections.namedtuple(
    'Member', 'name windows prompts revision provenance pipeline arithmetic execution lengths index stops forced '
    'max_margin accepted',
    defaults=(EXECUTION, (TOKENS,) * WINDOW_TEXTS, 'manifest.json', stop_ids('qwen4-35b-a3b-reference'), False, 1.125, ()))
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
    Member(
        'glm53-flash', 40, 8, '46a050bec13002ad29ee795c16e61cf4fa3c4a9c',
        'PROVENANCE=first-party W8A8, fp32 pipeline, layer-major scoring reference', 'pipeline=fp32',
        'expert_arithmetic=first-party W8A8: e4m3 dynamic activations (amax/448 per 128) x e4m3 weights '
        '(128x128 scales), finegrained-fp8 batched_mm for the routed experts and matmul_2d for the FP8 '
        'linears, fp32 in and fp32 out; everything else fp32, cast from bf16 after the load',
        execution='execution=layer-major use_cache=False, each sequence whole in one forward per layer, batch 1',
        # Each text whole under tokenizer.json (sha256 19e77364) of that revision, no special tokens (2026-12-25).
        lengths=(253, 240, 252, 255, 246, 254, 254, 253, 253, 214, 253, 236, 254, 254, 245, 253, 254, 244, 255, 204,
                 252, 229, 253, 254, 243, 248, 254, 252, 253, 200, 252, 232, 242, 256, 247, 253, 254, 254, 251, 222),
        index='model.safetensors.index.json', stops=stop_ids('glm53-flash-reference'), forced=True,
        # The top-k summed in the opposite order, w09-law position 0; over 11,868 positions of windows and
        # replies, that run and the bf16 one (docs/investigations/glm53-flash-port.md, section 5).
        max_margin=2.6539535522460938,
        # Owner ruling 2026-12-26 (the same section): the first party gives 315 there a probability of 0.037,
        # 0.0004 and 0.27 in three valid runs.
        accepted=(('p4-plan', 211, 3868, 315, 2.7644729614257812),)),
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


def corpus_values(path, pattern):
    return [x for corpus in header_values(path, 'corpus=') for x in re.findall(pattern, corpus)]


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_ids(path):
    lines = header_values(path, 'prompt-ids ')
    demand(len(lines) == 1, f'{path}: {len(lines)} prompt-ids lines, want 1')
    return lines[0].split()


def check_header(path, member):
    header = split_file(path)[0]
    revisions = set(re.findall(r'\brev=(\S+)', '\n'.join(header)))
    demand(revisions == {member.revision}, f'wrong header: {path} names revision {sorted(revisions)}')
    for want in (member.execution, member.arithmetic, member.provenance):
        got = {x for x in header if x.startswith(re.match(r'\w+', want)[0])}
        demand(got == {want}, f'wrong header: {path} says {sorted(got)}, want {want!r}')
    got = {x.split()[0] for x in header if x.startswith('pipeline')}
    demand(got == {member.pipeline}, f'wrong header: {path} says {sorted(got)}, want {member.pipeline!r}')


def check_window(folder, refs, name, length):
    ids, nll = refs / f'{name}.ids', refs / f'{name}.nll'
    demand(len(ids_of(ids)) == length, f'short fixture: {ids} has not {length} ids')
    demand(len(column(nll, float)) == length - 1, f'short fixture: {nll} has not {length - 1} rows')
    # A reference holds only for the text it was scored on.
    text = sha256_of(folder / f'{name}.txt')
    for path in (ids, nll):
        demand(corpus_values(path, r'\bsha256=(\S+)') == [text], f'wrong header: {path} was scored on another text than {name}.txt')


def reply_length(member, path):
    """The ids of the reply a reference is about: its own, or the engine's that it was forced on."""
    if not member.forced:
        return len(ids_of(path))
    stated = corpus_values(path, r'\btokens=(\d+)')
    demand(len(stated) == 1, f'wrong header: {path} does not say how long the scored text is')
    return int(stated[0]) - len(prompt_ids(path))


def margins(member, refs, name):
    """(runner-up id, top-two margin) of the reference at every position it can be left at. Where it ended
    the reply, the stop id's own row is in the header, not in the rows."""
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
    want = min(TOKENS, reply_length(member, refs / f'{name}.ids') + 1)
    demand(len(out) == want, f'short fixture: {path} covers {len(out)} positions of {len(ids)} ids')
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
    for name, length in zip(windows, member.lengths):
        check_window(folder, refs, name, length)
    all_different([refs / f'{n}.nll' for n in windows], lambda p: tuple(column(p, float)))
    for name in prompts:
        prompt_ids(refs / f'{name}.ids')
        margins(member, refs, name)
    return windows, prompts


def pooled_reason(refs, run, windows):
    """Print the pooled paired dNLL of the windows, {name: tokens}; return why it is not an equivalence, or None."""
    if not windows:
        return 'no window was scored'
    d = []
    for name, length in windows.items():
        ref, got = (column(where / f'{name}.nll', float) for where in (refs, run))
        got_ids = ids_of(run / f'{name}.ids')
        demand(len(ref) == len(got) == len(got_ids) == length - 1,
               f'{name}: rows ref={len(ref)} engine={len(got)} ids={len(got_ids)}, want {length - 1}')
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


def split_reasons(member, refs, run, name):
    """Print where the engine leaves the reference; return why each of those is a defect. The end of a
    reply is a choice like any other, so an early or late stop is a split at that position, and an early
    one is a near-tie only if a stop id is what the reference nearly chose. After the first split a
    sequential reference has no row for what the engine writes; a forced one has."""
    ref_path, got_path = refs / f'{name}.ids', run / f'{name}.ids'
    if prompt_ids(ref_path) != prompt_ids(got_path):
        return [f'{name}: prompt ids differ from the reference']
    if member.forced:
        scored = [x for path in (ref_path, refs / f'{name}.top2') for x in header_values(path, 'engine_ids_sha256=')]
        if scored != [sha256_of(got_path)] * 2:
            return [f'{name}: the engine\'s reply has changed since the reference was scored on it (sha256 '
                    f'{" ".join(sorted(set(scored)))}): recapture the greedy cells on {got_path}']
    ref, got = ids_of(ref_path), ids_of(got_path)
    demand(re.findall(r'\btokens=(\d+)', split_file(got_path)[0][0]) == [str(len(got))] and len(got) <= TOKENS,
           f'{got_path}: {len(got)} ids do not match its header')
    pairs = enumerate(itertools.zip_longest(ref, got, fillvalue='end'))
    splits = [(at, ref_id, got_id) for at, (ref_id, got_id) in pairs if ref_id != got_id]
    if not splits:
        print(f'   {name}: no split in {len(ref)} ids')
    table = margins(member, refs, name)
    judged = splits if member.forced else splits[:1]
    reasons = [split_reason(member, name, split, table[split[0]]) for split in judged]
    reasons += [f'{name}: the accepted split at position {at} is gone, drop it from the member table'
                for cell, at, ref_id, got_id, _ in member.accepted
                if cell == name and at < len(got) and (at, ref_id, got_id) not in splits]
    return [r for r in reasons if r]


def split_reason(member, name, split, row):
    """Print one split; return why it is a defect, or None."""
    (at, ref_id, got_id), (runner_up, margin) = split, row
    print(f'   {name}: split at position {at}: reference {ref_id}, engine {got_id}, reference margin {margin:.6f}')
    if (name, at, ref_id, got_id, margin) in member.accepted:
        print(f'   {name}: position {at} is an accepted exception to the bound {member.max_margin}')
        return None
    if margin > member.max_margin:
        return f'{name}: split at position {at} where the reference margin is {margin:.6f} > {member.max_margin}'
    if got_id == 'end' and runner_up not in member.stops:
        return f'{name}: the engine ended its reply at position {at}, where the reference runner-up {runner_up} is no stop id'
    return None


def score(member, folder, run, cells):
    refs = folder / member.name
    windows, prompts = census(member, folder)
    demand(len(set(cells)) == len(cells) and set(cells) <= {*windows, *prompts}, 'a scored cell is unknown or repeated')
    reasons = [pooled_reason(refs, run, {n: tokens for n, tokens in zip(windows, member.lengths) if n in cells})]
    ran = [n for n in prompts if n in cells]
    reasons += [r for n in ran for r in split_reasons(member, refs, run, n)]
    if len(cells) != len(windows) + len(prompts):
        reasons.append(f'debug subset: {len(cells)} of {len(windows) + len(prompts)} cells, never a verdict')
    reasons = [r for r in reasons if r]
    demand(not reasons, '; '.join(reasons))
    print(f'   {len(windows)} windows and {len(ran)} greedy prompts held')


def load32(member, cell, out):
    """Write the smoke gate's reference from a forced cell: the engine's reply, where the reference chose
    each of its ids. `cell` is the capture's directory, which keeps the engine's file as <name>.txt."""
    ref_path, got_path = cell / f'{cell.name}.ids', cell / f'{cell.name}.txt'
    check_header(ref_path, member)
    demand(header_values(ref_path, 'engine_ids_sha256=') == [sha256_of(got_path)] and prompt_ids(ref_path) == prompt_ids(got_path),
           f'{ref_path} was not scored on {got_path}')
    ref, got = ids_of(ref_path), ids_of(got_path)
    demand(len(got) == LOAD_IDS <= len(ref), f'{cell}: {len(got)} engine ids and {len(ref)} reference ids, want {LOAD_IDS}')
    splits = [f'{at} (reference {a}, engine {b})' for at, (a, b) in enumerate(zip(ref, got)) if a != b]
    demand(not splits, f'{cell}: the reference disagrees at position {", ".join(splits)}: no reference written')
    first, *header = [x for x in ref_path.read_text(encoding='utf-8').splitlines() if x.startswith('#')]
    first = re.sub(r'\btokens=\d+', f'tokens={LOAD_IDS}', first)
    cut = f'# cut=the first {LOAD_IDS} of {len(ref)} rows, equal to the engine reply they were scored on'
    out.write_text('\n'.join([first, *header, cut, *map(str, got)]) + '\n', encoding='utf-8')
    print(f'wrote {out}: {LOAD_IDS} ids')


if __name__ == '__main__':
    command, name, *rest = sys.argv[1:]
    demand(name in MEMBERS, f'unknown member {name!r}, have {sorted(MEMBERS)}')
    member, paths = MEMBERS[name], [pathlib.Path(x) for x in rest]
    if command == 'census':
        print('\n'.join(cell for cells in census(member, *paths) for cell in cells))
    elif command == 'score':
        score(member, *paths[:2], rest[2:])
    elif command == 'load32':
        load32(member, *paths)
    else:
        demand(command == 'show', f'unknown command {command!r}')
        value = getattr(member, *rest)
        print(value if isinstance(value, str) else json.dumps(value))
