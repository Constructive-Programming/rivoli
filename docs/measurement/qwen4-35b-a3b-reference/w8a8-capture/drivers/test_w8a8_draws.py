"""Self-check: python3 -I test_w8a8_draws.py  (numpy, CPU only, no pytest). Plain asserts; plants-as-data last.

Exact arithmetic here is independent of the module: e4m3 values come from the format definition, fp32 rounding
from fractions.Fraction, so a property is re-derived, never read back from the code that built it. Every check
returns a list of failures; every check has at least one plant in `plants()`, judged by a message fragment so a
plant is red on THE assertion it targets, not on a neighbour.
"""
import bisect
import hashlib
import os
import sys
from fractions import Fraction as F

sys.dont_write_bytecode = True  # no __pycache__ in drivers/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir from sys.path
import numpy as np  # noqa: E402

import w8a8_draws as D  # noqa: E402

S1, S2 = D.SALTS
# A test-only scale exponent range; the golden driver passes the range read from the checkpoint.
SCALE_EXP = {"up": (-14, -9), "down": (-13, -8)}
GLIMMER_NAME, GLIMMER_SEED = "glimmer-anchor-1/draft/encoder.fc.weight", 5486853808060098981
# Cross-language pins, salt w8a8-anchor-1: seed_for and r24 words at the given indices. Indices 0..3 were printed
# by this test (PIN-FROM-RUST, 2026-12-15) and agreed by torchdraw.rs's raw24 tests on the coordinator's cargo
# run; 623, 624 and 9999 straddle the 624-word twist and came from the numerics review's independent pure-Python
# MT19937, pinned on both sides.
TWIN_PINS = {
    "x/t0": (8278538822528721925, {0: 12200599, 1: 3441887, 2: 7650594, 3: 480724}),
    "up.w.gauss": (2512870914915110961, {0: 4692517, 1: 14692025, 2: 609424, 3: 9104773,
                                         623: 401194, 624: 12786811, 9999: 12019374}),
    "route.weight/t0": (7790767967492169876, {0: 13238755, 1: 730633, 2: 11577140, 3: 14020133}),
}


def p2(k):
    return F(2) ** k


# e4m3 magnitudes from the OCP definition (bias 7, 3 mantissa bits, exponent 0 subnormal), not from D.
V = [F(m & 7, 8) * p2(-6) if m < 8 else (1 + F(m & 7, 8)) * p2((m >> 3) - 7) for m in range(127)]
MID = {(V[m] + V[m + 1]) / 2: m for m in range(126)}  # midpoint m..m+1 -> m


def bits_val(b, ebits, mbits):
    """Exact value of an IEEE bit pattern; None for Inf/NaN."""
    s, e, m = b >> (ebits + mbits), (b >> mbits) & ((1 << ebits) - 1), b & ((1 << mbits) - 1)
    bias = (1 << (ebits - 1)) - 1
    if e == (1 << ebits) - 1:
        return None
    v = F(m, 1 << mbits) * p2(1 - bias) if e == 0 else (1 + F(m, 1 << mbits)) * p2(e - bias)
    return -v if s else v


def bf16_val(b):
    return bits_val(int(b), 8, 7)


def fp32_val(b):
    return bits_val(int(b), 8, 23)


def fp32_rne(v):
    """Round an exact rational to the nearest fp32 (ties to even: Fraction's round is banker's); normal only."""
    if v == 0:
        return F(0)
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    e -= p2(e) > a
    assert p2(e) <= a < p2(e + 1), v
    assert -126 <= e <= 127, v
    return (1 if v > 0 else -1) * round(a / p2(e - 23)) * p2(e - 23)


GUARD = fp32_rne(F("1e-12"))  # tileq's SCALE_GUARD, the fp32 rounding of the decimal literal


def e4m3_code(neg, a):
    """Nearest e4m3 code to magnitude a, ties to the even code, >= 464 saturates to 448."""
    i = min(bisect.bisect_left(V, a), 126)
    cands = [m for m in (i - 1, i) if m >= 0]
    m = 126 if a >= 464 else min(cands, key=lambda c: (abs(V[c] - a), c % 2))
    return (0x80 if neg else 0) | m


def e4m3_of(v):
    return e4m3_code(v < 0, abs(v))


def code_val(c):
    return -V[c & 0x7F] if c & 0x80 else V[c & 0x7F]


def tiles(row):
    return [row[i:i + D.BLOCK] for i in range(0, len(row), D.BLOCK)]


def amax(tile):
    return max(abs(bf16_val(b)) for b in tile)


def scale_both(a):
    """(tileq::amax_scale, tileq::amax_scale_recip) of an exact amax, as exact fp32 values."""
    return fp32_rne(a / 448), fp32_rne(a * fp32_rne(F(1, 448)))


def misses(rows):
    """[(name, got, want)] -> failure strings for got != want."""
    return [f"{name}: got {got!r} want {want!r}" for name, got, want in rows if got != want]


# ---------------------------------------------------------------- generator

def check_known(raw32, seed_for, r24):
    """Generator known answers. torchdraw.rs:154-158 (MT19937(12345) word 0 and its low 24 bits), torchdraw.rs:20
    (the header's measured seed, re-derived 2026-12-15 with sha256sum), torchdraw.rs:171-176 (seed truncation),
    and the MT19937 standard (ISO C++ [rand.predef]: seed 5489, words 0 and 9999), the algorithm torchdraw
    transliterates. Beyond these, crates/oracles/tests/glimmer_draft_oracle.rs:334 regenerates 99 tensors against
    first-party torch bytes through torchdraw's f32 map, so the Rust stream itself is first-party pinned."""
    low = raw32(12345, 4).tolist()
    return misses([
        ("MT19937(12345) word 0", int(raw32(12345, 1)[0]), 0xEDFB51E2),
        ("MT19937(12345) word 0 low 24 bits", int(raw32(12345, 1)[0]) & 0xFFFFFF, 0xFB51E2),
        ("MT19937(5489) word 0", int(raw32(5489, 1)[0]), 3499211612),
        ("MT19937(5489) word 9999", int(raw32(5489, 10000)[9999]), 4123659995),
        ("seed_for glimmer draft encoder.fc.weight", seed_for(GLIMMER_NAME), GLIMMER_SEED),
        ("r24 of the glimmer name = low 24 bits of its words",
         r24("glimmer-anchor-1/draft", "encoder.fc.weight", 4).tolist(), [v & 0xFFFFFF for v in raw32(GLIMMER_SEED, 4).tolist()]),
        ("seed truncated to 32 bits", raw32((1 << 40) | 12345, 4).tolist(), low),
        ("seed 12346 is another stream", raw32(12346, 4).tolist() != low, True),
    ])


def check_twin(seed_for, r24):
    rows = []
    for name, (seed, words) in TWIN_PINS.items():
        got = r24(S1, name, max(words) + 1).tolist()
        rows += [(f"twin seed_for({S1}/{name})", seed_for(f"{S1}/{name}"), seed)]
        rows += [(f"twin r24[{i}] of {S1}/{name}", got[i], v) for i, v in words.items()]
    return misses(rows)


def check_seeding(mt):
    """The key expansion against numpy's own init_genrand (RandomState(int) seeding), word for word."""
    seeds = (0, 1, 5489, 12345, 2**32 - 1, GLIMMER_SEED & 0xFFFFFFFF)
    return [f"key expansion differs from numpy init_genrand at seed {s}" for s in seeds
            if not np.array_equal(mt(s).state["state"]["key"], np.random.RandomState(s).get_state()[1])]


def _first_reaching(m, v):
    return e4m3_of(F(7 * v, 2**20)) == m + 1 and e4m3_of(F(7 * (v - 1), 2**20)) == m


def check_table(t):
    f = [] if len(t) == 126 and all(a < b for a, b in zip(t, t[1:])) else ["table not 126 strictly increasing"]
    return f + [f"T[{m}] = {v} is not the first |t| reaching magnitude {m + 1}"
                for m, v in enumerate(int(x) for x in t) if not _first_reaching(m, v)]


def _want_bf16(p):
    v = bf16_val(p)
    if v is not None:
        return e4m3_code(bool(p >> 15), abs(v))
    return 0x7F if p & 0x7F else (0x80 if p >> 15 else 0) | 0x7E


def _near_mid_fp32():
    near = []
    for mid in MID:
        b = int(np.array([float(mid)], np.float32).view(np.uint32)[0])
        near += [b + d | s for d in (-1, 0, 1) for s in (0, 1 << 31)]
    return near


def check_e4m3_rne(fn):
    """All 65536 bf16 patterns, plus the fp32 neighbours (+-1 ulp) of every e4m3 midpoint, both signs."""
    pats = list(range(65536))
    got = fn((np.array(pats, np.uint32) << 16).view(np.float32)).tolist()
    f = [f"e4m3_rne mismatch bf16 {p:#06x}: {g:#04x}" for p, g in zip(pats, got) if g != _want_bf16(p)]
    near = _near_mid_fp32()
    got = fn(np.array(near, np.uint32).view(np.float32)).tolist()
    f += [f"e4m3_rne mismatch fp32 {b:#010x}: {g:#04x}" for b, g in zip(near, got)
          if g != e4m3_code(bool(b >> 31), abs(fp32_val(b)))]
    return f[:5]


# ---------------------------------------------------------------- drawn tensors

def check_no_nan_codes(codes):
    n = int(np.count_nonzero((codes & 0x7F) == 0x7F))
    return [f"{n} e4m3 NaN codes"] if n else []


def check_uniform_codes(codes):
    have, want = set(np.unique(codes).tolist()), set(range(256)) - {0x7F, 0xFF}
    return [] if have == want else [f"code set differs: missing {sorted(want - have)[:4]} extra {sorted(have - want)}"]


def check_gauss_sign(codes):
    nz = codes[(codes & 0x7F) != 0]
    neg = float(np.count_nonzero(nz & 0x80)) / max(nz.size, 1)
    return [] if 0.49 < neg < 0.51 else [f"negative fraction {neg}"]


def check_gauss_reach(codes):
    return [] if np.any(codes == 0x7E) and np.any(codes == 0xFE) else ["no +-448 code in the Gaussian draw"]


def check_scales(s, exp):
    b = s.astype(np.int64)
    e = ((b >> 23) & 0xFF) - 127
    f = ["negative scale"] if np.any(b >> 31) else []
    return f + misses([("scale exponent range", (int(e.min()), int(e.max())), tuple(exp))])


def check_x(x):
    b = x.astype(np.int64)
    e = ((b >> 7) & 0xFF) - 127
    f = [] if -8 <= int(e.min()) and int(e.max()) <= 4 else ["x exponent outside [-8, 4]"]
    return f + ([] if len(set((b >> 15).ravel().tolist())) == 2 else ["x lacks one sign"])


def check_index_rows(index):
    return [f"top_k_index row {row}" for row in index.tolist()
            if len(set(row)) != D.TOPK or not set(row) <= set(range(D.E))]


def _seq_sum(bits):
    acc = np.float32(0)
    for v in np.array(bits, np.uint32).view(np.float32):
        acc = np.float32(acc + v)
    return acc


def _weight_row_fails(row):
    vs = [fp32_val(b) for b in row]
    f = [] if all(v is not None and v > 0 for v in vs) else [f"top_k_weights row {row}: non-positive"]
    f += [] if sum(v or 0 for v in vs) == 1 else [f"top_k_weights row {row}: exact sum {sum(v or 0 for v in vs)}"]
    return f + [f"fp32 sequential sum {s!r} != 1" for s in (_seq_sum(row), _seq_sum(row[::-1])) if s != 1]


def check_weight_rows(weight):
    return [m for row in weight.tolist() for m in _weight_row_fails(row)]


# ---------------------------------------------------------------- adversarial rows

def check_zero_row(row, _count):
    return ["zero_row not all +0"] if np.any(row) else []


def check_zero_tile(row, _count):
    ts = tiles(row)
    f = ["zero tile not all +0"] if np.any(ts[D.ZERO_TILE]) else []
    return f + [f"tile {i} has zero amax" for i, t in enumerate(ts) if i != D.ZERO_TILE and amax(t) == 0]


def check_tiny(k):
    def check(row, _count):
        bad = [i for i, t in enumerate(tiles(row))
               if any(bf16_val(b) in (None, 0) for b in t) or amax(t) != p2(k)]
        return [f"tiles {bad} amax != 2^{k} or hold zero/non-finite"] if bad else []
    return check


def check_straddle(rows):
    """Under BOTH scale rules: amax 2^-40, 2^-33, 2^-32 give a_s below the 1e-12 guard, 2^-31 above it."""
    amaxes = sorted(max(abs(bf16_val(b)) for b in row) for row in rows)
    f = misses([("tiny amaxes", amaxes, [p2(k) for k in (-40, -33, -32, -31)])])
    for rule in (0, 1):
        below = [scale_both(a)[rule] < GUARD for a in amaxes]
        f += misses([(f"guard straddle under scale rule {rule}", below, [True, True, True, False])])
    return f


def check_neg_zero(row, count):
    n = int(np.count_nonzero(row == 0x8000))
    f = [] if n == count > 0 else [f"{n} -0 elements, label {count}"]
    return f + ([] if np.all(row[:D.BLOCK] == 0x8000) else ["tile 0 not all -0"])


def _is_pow2(s):
    return s.numerator == 1 and s.denominator & (s.denominator - 1) == 0


def _tie_element(i, q, seen):
    m = MID.get(abs(q))
    if m is None:
        return [f"tile {i}: quotient {q} is not an e4m3 midpoint"]
    seen.append((m, q < 0))
    return [] if e4m3_of(q) & 0x7F == m + m % 2 else [f"tile {i}: tie {q} not to even"]


def _ties_tile(i, t, seen):
    a = amax(t)
    s = a / 448
    if not (_is_pow2(s) and scale_both(a) == (s, s)):
        return [f"tile {i}: scale {s} not one power of two under both rules"]
    return [m for b in t if abs(bf16_val(b)) != a for m in _tie_element(i, bf16_val(b) / s, seen)]


def _ties_classes(seen, count):
    ms = {m for m, _ in seen}
    return {"count": len(seen) == count, "even-below": any(m % 2 == 0 for m in ms),
            "even-above": any(m % 2 == 1 for m in ms), "subnormal": min(ms, default=8) < 8,
            "both signs": len({s for _, s in seen}) == 2}


def check_ties(row, count):
    seen = []
    f = [m for i, t in enumerate(tiles(row)) for m in _ties_tile(i, t, seen)]
    return f + [f"ties: {k} fails ({len(seen)} midpoints, label {count})"
                for k, good in _ties_classes(seen, count).items() if not good]


def _exact_codes(a, x, rscale):
    """(code under div_true, code under div_recip) of element x in a tile of amax a, exactly."""
    d = scale_both(a)[rscale]
    return e4m3_of(fp32_rne(x / d)), e4m3_of(fp32_rne(x * fp32_rne(1 / d)))


def _div_elements(row):
    """[(amax bits, element bits)] for every non-zero element after index 0 of a tile with non-zero amax."""
    return [(int(t[0]), int(b)) for t in tiles(row) if t[0] for b in t[1:] if b & 0x7FFF]


def check_div(rscale):
    def check(row, count):
        els = _div_elements(row)
        f = [f"tile amax {a:#06x} not at index 0 or divisor under the guard" for a in {a for a, _ in els}
             if amax(next(t for t in tiles(row) if t[0] == a)) != bf16_val(a) or scale_both(bf16_val(a))[rscale] <= GUARD]
        f += [f"{x:#06x} gives one code under both division rules" for a, x in els
              if len(set(_exact_codes(bf16_val(a), bf16_val(x), rscale))) == 1]
        signs = {x >> 15 for _, x in els}
        return f + misses([(f"div_vs_recip(rscale={rscale}) count, signs", (len(els), len(signs)), (count, 2))])
    return check


def check_hits(row, hits, rscale):
    """The vendorable hit list names exactly the row's elements, with both codes re-derived exactly."""
    want = [[a, x, *_exact_codes(bf16_val(a), bf16_val(x), rscale)] for a, x in _div_elements(row)]
    return [] if [list(h) for h in hits] == want else [f"hit list (rscale={rscale}) differs from the row"]


def _amax_tile(i, t):
    vs = [bf16_val(b) for b in t]
    a = max(abs(v) for v in vs)
    top = [v for v in vs if abs(v) == a]
    if len(top) != 1 or fp32_rne(a / 448) == a / 448:
        return [f"tile {i}: {len(top)} amax elements or amax/448 exact in fp32"], None
    d = fp32_rne(a / 448)
    qs = (fp32_rne(top[0] / d), fp32_rne(top[0] * fp32_rne(1 / d)))
    f = [f"tile {i}: amax quotient {float(q)} not 448 within 448(1+2^-23)" for q in qs
         if e4m3_of(q) & 0x7F != 0x7E or abs(q) > 448 * (1 + p2(-23))]
    return f, top[0] < 0


def check_amax_element(row, count):
    out = [_amax_tile(i, t) for i, t in enumerate(tiles(row))]
    signs = [s for _, s in out if s is not None]
    return [m for f, _ in out for m in f] + misses([("amax_element count, signs", (len(signs), len(set(signs))), (count, 2))])


def check_range(row, _count):
    def bounds(i):
        return 6 if i == D.RANGE_TILE else -6
    return [f"range tile {i} not in [2^{bounds(i)}, 2^{bounds(i) + 1})" for i, t in enumerate(tiles(row))
            if not p2(bounds(i)) <= min(abs(bf16_val(b)) for b in t) <= amax(t) < p2(bounds(i) + 1)]


def check_sign_pair(row, count):
    ts = tiles(row)
    bad = [i for i in range(0, len(ts), 2) if not np.array_equal(ts[i + 1], ts[i] ^ 0x8000) or amax(ts[i]) == 0]
    return [] if not bad and len(ts) // 2 == count else [f"sign_pair tiles {bad} (label {count})"]


def check_nonfinite(row, count):
    nf = (row & 0x7F80) == 0x7F80
    kinds = {"inf" if b & 0x7F == 0 else "nan" for b in row[nf].tolist()}
    return misses([("nonfinite count, kinds", (int(np.count_nonzero(nf)), kinds), (count, {"inf", "nan"}))])




def _tile_terms(x_row, b_bits):
    """[(a_s * b_s, q values)] per K tile, x quantised by the first-party rule: a_s = fl(amax / 448),
    q = e4m3(fl(x / max(a_s, 1e-12)))."""
    out = []
    for t, b in zip(tiles(x_row), b_bits):
        a_s = fp32_rne(amax(t) / 448)
        out.append((a_s * fp32_val(b), [code_val(e4m3_of(fp32_rne(bf16_val(v) / max(a_s, GUARD)))) for v in t]))
    return out


def exact_cancel_ratio(x_row, w_codes, b_bits):
    """Exact |acc| / M of one output, acc = sum_t a_s b_s sum q w and M = sum_t a_s b_s sum |q w| (tileq's
    project_exact value and mass)."""
    acc = mass = F(0)
    for (s, q), wt in zip(_tile_terms(x_row, b_bits), tiles(w_codes)):
        prods = [qk * code_val(c) for qk, c in zip(q, wt)]
        acc += s * sum(prods)
        mass += s * sum(abs(p) for p in prods)
    return abs(acc) / mass if mass else F(1)


def cancel_ratios(t, label):
    proj, draw = label["tensor"].split(".")[1:]
    return [exact_cancel_ratio(t[label["tensor"]][i], t[f"{proj}.w.{draw}"][e, n].tolist(),
                               t[f"{proj}.s"][e, n // D.BLOCK].tolist()) for i, (e, n) in enumerate(label["targets"])]


def check_cancel(t, label):
    f = misses([("cancel rows", len(t[label["tensor"]]), label["count"]), ("cancel targets", len(label["targets"]), label["count"])])
    return f + [f"{label['tensor']} row {i}: |acc|/M ratio {float(r)} above 2^-10"
                for i, r in enumerate(cancel_ratios(t, label)) if r > D.CANCEL_MAX_RATIO]


ADV = {f"adv.x:{k}": c for k, c in [
    ("zero_row", check_zero_row), ("zero_tile", check_zero_tile), ("neg_zero", check_neg_zero),
    ("ties", check_ties), ("div_vs_recip", check_div(False)), ("div_vs_recip_rscale", check_div(True)),
    ("amax_element", check_amax_element), ("range", check_range), ("sign_pair", check_sign_pair),
    ("nonfinite", check_nonfinite)]}
ADV.update({f"{tensor}:tiny_amax_e{k}": check_tiny(k) for k in D.TINY_EXPS for tensor in ("adv.x", "adv.h")})
CANCEL = [f"cancel.{p}.{d}:cancel" for p in D.PROJ for d in D.DRAWS]
SALT_FREE = {"adv.x:zero_row", "adv.x:ties", "adv.x:div_vs_recip", "adv.x:div_vs_recip_rscale"}


def adv_row(t, labels, key):
    return t[labels[key]["tensor"]][labels[key]["row"]]


def tiny_rows(t, labels, tensor):
    return [adv_row(t, labels, f"{tensor}:tiny_amax_e{k}") for k in D.TINY_EXPS]


def _label_fails(labels):
    f = misses([("label set", sorted(labels), sorted(list(ADV) + CANCEL))])
    return f + [f"{key}: count {v['count']}" for key, v in labels.items() if v["count"] <= 0]


def _row_fails(t, labels):
    f = [f"{key}: {msg}" for key, check in ADV.items() for msg in check(adv_row(t, labels, key), labels[key]["count"])]
    return f + [msg for key in CANCEL for msg in check_cancel(t, labels[key])]


def _derived_fails(t, m):
    labels = m["adversarial"]
    f = [msg for tensor in ("adv.x", "adv.h") for msg in check_straddle(tiny_rows(t, labels, tensor))]
    return f + [msg for rscale, lab in enumerate(("div_vs_recip", "div_vs_recip_rscale"))
                for msg in check_hits(adv_row(t, labels, f"adv.x:{lab}"), m["div_hits"][lab], rscale)]


def check_adversarial(t, m):
    """The label set first: the row checks index by label, so a missing label stops the run (a KeyError) rather
    than silently examining nothing."""
    f = _label_fails(m["adversarial"])
    return f + _row_fails(t, m["adversarial"]) + _derived_fails(t, m)


# ---------------------------------------------------------------- whole sets

def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_determinism(a, c):
    (ta, ma), (tc, mc) = a, c
    return (["meta differs"] if ma != mc else []) + [f"{k} differs" for k in ta if not same(ta[k], tc[k])]


def check_salts(a, b):
    (ta, ma), (tb, _) = a, b
    f = [f"{k} identical across salts" for k in ta if same(ta[k], tb[k])]
    eq = {key: same(adv_row(ta, ma["adversarial"], key), adv_row(tb, ma["adversarial"], key)) for key in ADV}
    return f + [f"{key}: salt-{'free' if key in SALT_FREE else 'keyed'} row equal={e}" for key, e in eq.items()
                if e != (key in SALT_FREE)]


def check_prefill(d, p):
    (td, md), (tp, mp) = d, p
    per_token = ("x", "route.index", "route.weight")
    f = misses([("prefill shape", (md["tokens"], mp["tokens"], tp["x"].shape, mp["routed_rows"]), (1, 5, (5, D.HIDDEN), 40))])
    f += [f"{k}[0] differs" for k in per_token if not same(td[k][0], tp[k][0])]
    return f + [f"{k} differs" for k in td if k not in per_token and not same(td[k], tp[k])]


def check_manifest(t, m):
    want = {x["name"]: x["sha256"] for x in m["tensors"]}
    return [f"manifest sha of {k}" for k in t if want.get(k) != D.tensor_sha256(t[k])]


def check_set(ts):
    t, m = ts
    f = check_x(t["x"]) + check_index_rows(t["route.index"]) + check_weight_rows(t["route.weight"])
    for proj in D.PROJ:
        u, g = t[f"{proj}.w.uniform"], t[f"{proj}.w.gauss"]
        f += check_no_nan_codes(u) + check_uniform_codes(u) + check_no_nan_codes(g) + check_gauss_sign(g)
        f += check_gauss_reach(g) + check_scales(t[f"{proj}.s"], SCALE_EXP[proj])
    return f + check_adversarial(t, m) + check_manifest(t, m)


def digest(sets, keep):
    return hashlib.sha256(repr([[e for e in s[1]["tensors"] if keep(e["name"])] for s in sets]).encode()).hexdigest()


# ---------------------------------------------------------------- plants: (label, fragment, check, args)

def edit(a, i, v):
    b = a.copy()
    b.reshape(-1)[i] = v
    assert not same(a, b), f"plant did not change the data at {i}"
    return b


def _amax_dup(row):
    p = int(np.argmax([abs(bf16_val(b)) for b in row[:D.BLOCK]]))
    return edit(row, (p + 1) % D.BLOCK, row[p])


def _with(ts, **tensors):
    t, m = ts
    return dict(t, **{k.replace("__", "."): v for k, v in tensors.items()}), m


def _nudged_e4m3(q):
    with np.errstate(invalid="ignore"):  # the NaN inputs stay NaN; only the warning is silenced
        return D.e4m3_rne(np.asarray(q, np.float32) * np.float32(1 + 2**-20))


def generator_plants(table):
    t = table.tolist()
    t[40] += 1
    return [
        ("seed keyed on the high 32 bits", "MT19937(12345) word 0", check_known,
         (lambda s, n: D.raw32(s >> 32, n), D.seed_for, D.r24)),
        ("seed bytes read big-endian", "seed_for glimmer", check_known,
         (D.raw32, lambda name: int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") & ((1 << 63) - 1), D.r24)),
        ("r24 from the HIGH 24 bits", "low 24 bits of its words", check_known,
         (D.raw32, D.seed_for, lambda salt, name, n: D.raw32(D.seed_for(f"{salt}/{name}"), n) >> 8)),
        ("twin stream from the HIGH 24 bits", "twin r24[624]", check_twin,
         (D.seed_for, lambda salt, name, n: D.raw32(D.seed_for(f"{salt}/{name}"), n) >> 8)),
        ("key expansion off by one seed", "key expansion differs", check_seeding, (lambda s: D._mt(s ^ 1),)),
        ("gauss threshold off by one", "is not the first |t|", check_table, (t,)),
        ("e4m3_rne nudged 2^-20 up", "e4m3_rne mismatch", check_e4m3_rne, (_nudged_e4m3,)),
    ]


def tensor_plants(a):
    t = a[0]
    u, g, idx = t["up.w.uniform"], t["up.w.gauss"], t["route.index"].copy()
    idx[0, 1] = idx[0, 0]
    return [
        ("uniform draw missing code 0x01", "code set differs", check_uniform_codes, (np.where(u == 1, 2, u).astype(np.uint8),)),
        ("gauss signs stripped", "negative fraction", check_gauss_sign, (g & 0x7F,)),
        ("gauss never reaches 448", "no +-448", check_gauss_reach,
         (np.where((g & 0x7F) == 0x7E, g - 1, g).astype(np.uint8),)),
        ("e4m3 NaN code in weights", "NaN codes", check_no_nan_codes, (edit(g[0, 0], 17, 0x7F),)),
        ("negative scale", "negative scale", check_scales, (edit(t["up.s"], 0, t["up.s"].flat[0] | 0x80000000), SCALE_EXP["up"])),
        ("x signs stripped", "x lacks one sign", check_x, (t["x"] & 0x7FFF,)),
        ("top_k_index duplicate id", "top_k_index row", check_index_rows, (idx,)),
        ("top_k_weights one fp32 ulp off", "exact sum", check_weight_rows, (edit(t["route.weight"], 3, t["route.weight"].flat[3] ^ 1),)),
    ]


def adversarial_plants(a):
    t, m = a
    lab = m["adversarial"]

    def row(key):
        return adv_row(t, lab, key)

    def n(key):
        return lab[key]["count"]
    tiny, div, rdiv = row("adv.x:tiny_amax_e-32"), row("adv.x:div_vs_recip"), row("adv.x:div_vs_recip_rscale")
    at = int(np.nonzero((tiny & 0x7FFF) == (-32 + 127) << 7)[0][0])
    sp, nf, rng = row("adv.x:sign_pair"), row("adv.x:nonfinite"), row("adv.x:range").copy()
    rng[D.RANGE_TILE * D.BLOCK:(D.RANGE_TILE + 1) * D.BLOCK] = rng[(D.RANGE_TILE - 1) * D.BLOCK:D.RANGE_TILE * D.BLOCK]
    bad_hits = [list(h) for h in m["div_hits"]["div_vs_recip"]]
    bad_hits[0][3] ^= 1
    shifted = tiny_rows(t, lab, "adv.x")
    shifted[3] = shifted[1]  # 2^-31 replaced by 2^-33: every amax below the guard
    return [
        ("zero_row one bit set", "zero_row not all", check_zero_row, (edit(row("adv.x:zero_row"), 5, 1), 1)),
        ("zero tile one element set", "zero tile not all", check_zero_tile,
         (edit(row("adv.x:zero_tile"), D.ZERO_TILE * D.BLOCK + 1, 0x3F80), 1)),
        ("tiny_amax amax element one ulp up", "amax != 2^-32", check_tiny(-32), (edit(tiny, at, tiny[at] ^ 1), 1)),
        ("tiny amaxes all below the guard", "guard straddle", check_straddle, (shifted,)),
        ("one -0 made +0", "-0 elements", check_neg_zero, (edit(row("adv.x:neg_zero"), 0, 0), n("adv.x:neg_zero"))),
        ("ties element moved one bf16 ulp", "not an e4m3 midpoint", check_ties,
         (edit(row("adv.x:ties"), 1, row("adv.x:ties")[1] ^ 1), n("adv.x:ties"))),
        ("div hit replaced by its amax", "one code under both", check_div(False), (edit(div, 1, div[0]), n("adv.x:div_vs_recip"))),
        ("rscale div hit replaced by its amax", "one code under both", check_div(True),
         (edit(rdiv, 1, rdiv[0]), n("adv.x:div_vs_recip_rscale"))),
        ("hit list code flipped", "hit list", check_hits, (div, bad_hits, 0)),
        ("amax element duplicated", "amax elements", check_amax_element, (_amax_dup(row("adv.x:amax_element")), 16)),
        ("range tile at 2^-6", "range tile 5", check_range, (rng, 1)),
        ("sign_pair element off", "sign_pair tiles", check_sign_pair, (edit(sp, D.BLOCK, sp[D.BLOCK] ^ 1), 8)),
        ("NaN made zero", "nonfinite count", check_nonfinite, (edit(nf, D.NONFINITE[2][0], 0), 4)),
    ]


def set_plants(a, b, c, p):
    t, m = a
    key = "cancel.up.gauss:cancel"
    cancel = t["cancel.up.gauss"].copy()
    cancel[0] = t["x"][0]  # a random row in place of the constructed one
    bad_meta = dict(m, tensors=[dict(m["tensors"][0], sha256="0" * 64)] + m["tensors"][1:])
    return [
        ("cancel row replaced by a random row", "ratio", check_cancel, (dict(t, **{"cancel.up.gauss": cancel}), m["adversarial"][key])),
        ("prefill token 0 one bit off", "x[0] differs", check_prefill, (a, _with(p, x=edit(p[0]["x"], 7, p[0]["x"].flat[7] ^ 0x40)))),
        ("determinism: one weight byte differs", "down.w.uniform differs", check_determinism,
         (a, _with(c, down__w__uniform=edit(c[0]["down.w.uniform"], 12345, c[0]["down.w.uniform"].flat[12345] ^ 1)))),
        ("salt-2 adv.x replaced by salt-1's", "adv.x identical across salts", check_salts, (a, _with(b, adv__x=t["adv.x"]))),
        ("manifest sha wrong", "manifest sha of x", check_manifest, (t, bad_meta)),
    ]


def ok(label, fails):
    assert not fails, (label, fails[:5])
    print(f"{label}: pass")


def red(label, fragment, check, args):
    fails = check(*args)
    hit = [f for f in fails if fragment in f]
    assert hit, f"PLANT NOT RED ON ITS ASSERTION: {label} (wanted {fragment!r}, got {fails[:3]})"
    print(f"plant red: {label}: {hit[0]}")


def main():
    ok("generator known answers", check_known(D.raw32, D.seed_for, D.r24))
    ok("cross-language twin pins", check_twin(D.seed_for, D.r24))
    ok("key expansion vs numpy init_genrand", check_seeding(D._mt))
    table = D.gauss_table()
    ok("gauss table re-derived exactly", check_table(table.tolist()))
    print("gauss_table_sha256", D.table_sha256())
    ok("e4m3_rne vs exact RNE", check_e4m3_rne(D.e4m3_rne))
    a, b = D.draw_set(S1, "decode", SCALE_EXP), D.draw_set(S2, "decode", SCALE_EXP)
    c = D.draw_set(S1, "decode", SCALE_EXP)  # after another salt: no state carried between calls
    p, q = D.draw_set(S1, "prefill", SCALE_EXP), D.draw_set(S2, "prefill", SCALE_EXP)
    print("MANIFEST-DIGEST pre-existing tensors", digest((a, p, b, q), lambda n: not n.startswith("cancel.")))
    print("MANIFEST-DIGEST all tensors", digest((a, p, b, q), lambda n: True))
    ok("determinism and call-order independence", check_determinism(a, c))
    ok("salt separation", check_salts(a, b))
    ok("prefill token 0 == decode token", check_prefill(a, p))
    for label, ts in (("set salt-1 decode", a), ("set salt-2 decode", b), ("set salt-1 prefill", p)):
        ok(label, check_set(ts))
    for s, ts in ((S1, a), (S2, b)):
        for key in CANCEL:
            lab = ts[1]["adversarial"][key]
            print(f"  {s} {key} targets {lab['targets']} log2|acc|/M",
                  [round(float(np.log2(float(r))), 1) if r else "-inf" for r in cancel_ratios(ts[0], lab)])
    for key, v in a[1]["adversarial"].items():
        print(f"  {key}: {v['count']} {v['unit']}")
    print("  a_s of 2^-31 under the two scale rules:", [float(s) for s in scale_both(p2(-31))], "guard", float(GUARD))
    planted = generator_plants(table) + tensor_plants(a) + adversarial_plants(a) + set_plants(a, b, c, p)
    for plant in planted:
        red(*plant)
    print(f"{len(planted)} plants")
    print("ALL PLANTS RED, CLEAN GREEN")


if __name__ == "__main__":
    main()
