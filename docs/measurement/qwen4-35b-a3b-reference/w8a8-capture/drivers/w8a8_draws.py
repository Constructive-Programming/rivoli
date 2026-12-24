"""Draws for the first-party W8A8 routed-expert operator goldens of Qwen4-35B-A3B.

Plan: docs/investigations/qwen4-35b-a3b-port.md section 14 O4(a) (*Draws.*, *Adversarial rows*, *Cases.*).
numpy only, no torch: the golden driver converts to torch later. Nothing is drawn in floating point; every
tensor is an integer bit pattern (uint8 e4m3 codes, '<u4' fp32 bits, '<u2' bf16 bits, '<i8' indices), and the
cancellation rows are built in exact rationals (fractions.Fraction).

The ONLY floating-point step at draw time is the div_vs_recip SEARCH (numpy float32, IEEE single, RNE), which
evaluates the two element-division rules of crates/oracles/src/tileq.rs. The Rust gate must either re-run that
search with tileq's `div_true` / `div_recip` and `v4oracle::numerics::e4m3_encode`, or read the vendored hit list
`adversarial()` returns (amax bits, element bits, code under div_true, code under div_recip). `div_recip` models a
CORRECTLY ROUNDED reciprocal; a device lowering to `v_rcp_f32` (about 1 ulp) would match neither rule, which the
golden arm's one-hot qdq tap settles.

THE STREAM (the Rust gate re-derives every tensor from this; `torchdraw::raw24` is its Rust twin, and the two are
pinned against each other in both test suites):
  seed(name)  = sha256(f"{salt}/{name}")[:8] little-endian, masked to 63 bits  (torchdraw::seed_for)
  stream      = standard MT19937 seeded with seed & 0xffffffff (torchdraw::Mt19937::new / next_u32)
  r24         = word & 0xFFFFFF, the low 24 bits (torchdraw::raw24)
Each named tensor consumes its own stream from word 0, row-major, `per` words per element, in element order.

Per-kind integer post-processing (r, r0..r11 are consecutive r24 words of one element):
  e4m3 code-uniform  i = (r * 254) >> 24 in [0, 254); code = i + (i >= 127). The two excluded codes are the
                     NaNs 0x7f and 0xff; i 0..126 -> 0x00..0x7e, i 127..253 -> 0x80..0xfe (both zeros kept).
  e4m3 Gaussian      t = (r0 + ... + r11) - 6*2^24 (Irwin-Hall; r24 is in [0, 2^24 - 1], so t has mean -6, sd
                     about 2^24, range [-6*2^24, 6*2^24 - 12]); value x = 7t / 2^20, i.e. sigma = 112 in VALUE
                     units (e4m3 magnitudes, 448 the largest), chosen so a 128x128 block's expected amax (about
                     4 sigma) sits near 448, the amax the checkpoint's quantiser maps to (a construction choice,
                     not a measurement: the `real` case carries checkpoint weights). magnitude =
                     #{m : T[m] <= |t|} over gauss_table(); code = magnitude | 0x80 if t < 0 (-0 = 0x80 occurs).
  fp32 scale         exponent = lo + ((r0 * (hi - lo + 1)) >> 24), unbiased, (lo, hi) a PARAMETER (read from
                     the checkpoint's weight_scale_inv by the driver); mantissa = r1 & 0x7FFFFF; sign 0.
  bf16 activation    mantissa = r & 0x7F; sign = (r >> 7) & 1; exponent = lo + (((r >> 8) * span) >> 16),
                     span = hi - lo + 1; activations use (lo, hi) = (-8, 4), magnitudes [2^-8, 2^5).
  top_k_index        partial Fisher-Yates on [0..16): for j in 0..8: k = j + ((r * (16 - j)) >> 24); swap
                     perm[j], perm[k]; the row is perm[0..8] in slot order. One word per step, no rejection.
  top_k_weights      draw words, skipping 0 and repeats, until 7 distinct cut points; sort; n_i = gaps of
                     [0, cuts..., 2^24], each >= 1; weight_i = n_i * 2^-24 as fp32 bits (exact: n_i < 2^24).
                     Every partial sum in ANY order is k*2^-24 with k <= 2^24, hence exact in fp32, so the
                     fp32 sum is exactly 1.0 under every summation order, not merely nearest.

Names (row i of a per-token tensor is its own stream, so prefill's token 0 IS the decode token):
  x/t{i}, route.index/t{i}, route.weight/t{i}; {up,down}.w.{uniform,gauss}; {up,down}.s; adv.x/<label>,
  adv.h/<label>; cancel.{proj}.{draw}/targets and /row{i}. Weights are (E, N, K) and scales (E, N/128, K/128),
  transformers' _alloc_expert_proj layout (finegrained_fp8.py:151-173): up = gate_up (16, 1024, 2048), down
  (16, 2048, 512).

Adversarial rows (adv.x (14, 2048), adv.h (4, 512), bf16, identical in both cases): decode has one token, so no
entire adversarial row can ride in it; these are kernel-entry rows. Cancellation rows cancel.{proj}.{draw}
(4, K) are built FROM the drawn weights and scales: row i is meant for expert targets[i][0], and its output
targets[i][1] has an exact accumulator tiny against its mass. The driver must route row i to that expert alone
(a kernel-entry call with top_k_index = [expert]); routed to any other expert it is an ordinary row.
"""
import bisect
import hashlib
import sys
from fractions import Fraction

import numpy as np

HIDDEN, INTER, TOPK, E, BLOCK = 2048, 512, 8, 16, 128
SALTS = ("w8a8-anchor-1", "w8a8-anchor-2")
CASES = {"decode": 1, "prefill": 5}
PROJ = {"up": (2 * INTER, HIDDEN), "down": (HIDDEN, INTER)}  # (N, K)
DRAWS = ("uniform", "gauss")
ACT_EXP = (-8, 4)
R24 = 1 << 24
CHUNK = 1 << 20  # elements per numpy chunk: bounds memory, does not change the stream
TINY_EXPS = (-40, -33, -32, -31)  # fp32 1e-12 guard sits between 2^-32/448 and 2^-31/448
CANCEL_ROWS = 4
CANCEL_MAX_RATIO = Fraction(1, 1 << 10)  # |acc| / M a cancellation row must reach (review target)
E4M3_MAX_UNITS = 229376  # 448 in units of 2^-9


def seed_for(salted_name):
    """torchdraw::seed_for: sha256, first 8 bytes little-endian, masked to 63 bits."""
    return int.from_bytes(hashlib.sha256(salted_name.encode()).digest()[:8], "little") & ((1 << 63) - 1)


def _mt(seed):
    """MT19937 seeded as torchdraw::Mt19937::new (low 32 bits, Knuth expansion); numpy runs the stream."""
    key = [seed & 0xFFFFFFFF]
    for j in range(1, 624):
        p = key[-1]
        key.append((1812433253 * (p ^ (p >> 30)) + j) & 0xFFFFFFFF)
    bg = np.random.MT19937(0)
    bg.state = {"bit_generator": "MT19937", "state": {"key": np.array(key, np.uint32), "pos": 624}}
    return bg


def raw32(seed, n):
    """The first n tempered 32-bit words of the stream (torchdraw's next_u32), as int64."""
    return _mt(seed).random_raw(n).astype(np.int64)


def _chunks(key, n, per):
    """r24 words of stream `key` for n elements, `per` words each, as (k, per) int64 chunks in order."""
    bg = _mt(seed_for(key))
    for i in range(0, n, CHUNK):
        k = min(CHUNK, n - i)
        yield (bg.random_raw(per * k) & 0xFFFFFF).astype(np.int64).reshape(k, per)


def _mapped(key, n, per, fn):
    """n elements of stream `key` through the integer map fn((k, per)) -> (k,) of the final dtype."""
    return np.concatenate([fn(r) for r in _chunks(key, n, per)])


def r24(salt, name, n):
    return _mapped(f"{salt}/{name}", n, 1, lambda r: r[:, 0])


def _r24_iter(key):
    bg = _mt(seed_for(key))
    while True:
        yield from (bg.random_raw(64) & 0xFFFFFF).tolist()


def e4m3_units(m):
    """Value of e4m3 magnitude code m (0..126) in units of 2^-9."""
    return m if m < 8 else (8 + (m & 7)) << ((m >> 3) - 1)


UNITS = [e4m3_units(m) for m in range(127)]


def gauss_table():
    """T[m], m = 0..125: the smallest |t| whose x = 7|t|/2^20 rounds (RNE) to magnitude >= m + 1.

    Midpoint m..m+1 is (u_m + u_{m+1}) * 2^-10 with u = e4m3_units, so x passes it iff 7|t| > num with
    num = (u_m + u_{m+1}) * 1024; on equality the tie goes to the even magnitude, which is m + 1 iff m + 1 is
    even (code parity = mantissa parity, through the subnormal/normal seam). Integers only.
    """
    table = []
    for m in range(126):
        q, rem = divmod((UNITS[m] + UNITS[m + 1]) * 1024, 7)
        table.append(q + 1 if rem or (m + 1) % 2 else q)
    return np.array(table, "<u4")


def table_sha256():
    return hashlib.sha256(gauss_table().tobytes()).hexdigest()


def _uniform_map(r):
    i = (r[:, 0] * 254) >> 24
    return (i + (i >= 127)).astype(np.uint8)


def codes_uniform(key, n):
    return _mapped(key, n, 1, _uniform_map)


def codes_gauss(key, n):
    table = gauss_table().astype(np.int64)

    def fn(r):
        t = r.sum(axis=1) - 6 * R24
        return (np.searchsorted(table, np.abs(t), side="right") | ((t < 0).astype(np.int64) << 7)).astype(np.uint8)
    return _mapped(key, n, 12, fn)


def _is_int(v):
    return isinstance(v, (int, np.integer))


def _check_exp(exp):
    """Integer (python or numpy, never float) normal exponents -126 <= lo <= hi <= 127, as python ints."""
    lo, hi = exp
    if not (_is_int(lo) and _is_int(hi)):
        raise ValueError(f"exponent range {exp!r} is not two ints")
    if not -126 <= lo <= hi <= 127:
        raise ValueError(f"exponent range {exp!r} is not -126 <= lo <= hi <= 127")
    return int(lo), int(hi)


def scales_fp32(key, n, exp):
    lo, hi = _check_exp(exp)
    return _mapped(key, n, 2, lambda r: (((lo + 127 + ((r[:, 0] * (hi - lo + 1)) >> 24)) << 23)
                                         | (r[:, 1] & 0x7FFFFF)).astype("<u4"))


def bf16_from_r24(r, exp):
    lo, hi = _check_exp(exp)
    e = lo + 127 + (((r >> 8) * (hi - lo + 1)) >> 16)
    return (((r >> 7) & 1) << 15 | e << 7 | (r & 0x7F)).astype("<u2")


def bf16_row(key, n, exp):
    return _mapped(key, n, 1, lambda r: bf16_from_r24(r[:, 0], exp))


def route_index(salt, t):
    it, perm = _r24_iter(f"{salt}/route.index/t{t}"), list(range(E))
    for j in range(TOPK):
        k = j + ((next(it) * (E - j)) >> 24)
        perm[j], perm[k] = perm[k], perm[j]
    return perm[:TOPK]


def _distinct_cuts(it, count):
    cuts = []
    while len(cuts) < count:
        r = next(it)
        if r and r not in cuts:
            cuts.append(r)
    return sorted(cuts)


def _fp32_of_units(n):
    """fp32 bits of n * 2^-24 for 1 <= n < 2^24, exact."""
    e = n.bit_length() - 1
    return (e + 103) << 23 | ((n << (23 - e)) & 0x7FFFFF)


def route_weight(salt, t):
    edges = [0] + _distinct_cuts(_r24_iter(f"{salt}/route.weight/t{t}"), TOPK - 1) + [R24]
    return [_fp32_of_units(b - a) for a, b in zip(edges, edges[1:])]


def e4m3_rne(q):
    """Vector twin of v4oracle::numerics::e4m3_encode (numerics.rs:68): RNE through the subnormals, |q| >= 464
    saturates to 448, |q| <= 2^-10 to signed zero, NaN -> 0x7f. Integer arithmetic on the fp32 bit pattern."""
    b = np.ascontiguousarray(q, np.float32).view(np.uint32).astype(np.int64)
    sign, a = (b >> 31) << 7, b & 0x7FFFFFFF
    e = (a >> 23) - 127
    mant = (a & 0x7FFFFF) | 0x800000
    sh = np.minimum(20 + np.maximum(e, -6) - e, 40)  # quantum 2^(max(e,-6)-3), mant is 2^(e-23) units
    n = mant >> sh
    rem, half = mant & ((1 << sh) - 1), 1 << (sh - 1)
    n = n + ((rem > half) | ((rem == half) & ((n & 1) == 1)))
    code = np.where(e >= -6, ((e + 7) << 3) + n - 8, n)  # n == 16 carries into the exponent by itself
    code = np.where(a >= 0x43E80000, 0x7E, np.minimum(code, 0x7E))  # 464.0
    code = np.where(a <= 0x3A800000, 0, code)  # 2^-10
    return np.where(a > 0x7F800000, 0x7F, code | sign).astype(np.uint8)


def _bf16_f32(bits):
    return (np.asarray(bits, np.uint32) << 16).view(np.float32)


def _divisor(amax, rscale):
    """tileq::amax_scale (rscale False) or tileq::amax_scale_recip (rscale True) of an fp32 amax."""
    one, k448 = np.float32(1), np.float32(448)
    return amax * (one / k448) if rscale else amax / k448


def _rule_codes(xs, d):
    """(codes under tileq::div_true, codes under tileq::div_recip) of float32 elements xs over divisor d."""
    return e4m3_rne(xs / d), e4m3_rne(xs * (np.float32(1) / d))


def div_vs_recip_hits(rscale):
    """Every (A, [x...]) with A a bf16 amax in [1, 2) and x a positive bf16 below A whose code differs between
    tileq::div_true and tileq::div_recip, the divisor being tileq::amax_scale(A) (rscale False) or
    tileq::amax_scale_recip(A) (rscale True). Bit patterns, ascending; deterministic, salt-independent."""
    xs_all = _bf16_f32(np.arange(1, 0x4000))  # pattern i+1 at index i
    out = []
    for a in range(0x3F80, 0x4000):
        d = _divisor(_bf16_f32([a])[0], rscale)
        assert d > np.float32(1e-12), "divisor below the tileq guard"
        true, recip = _rule_codes(xs_all[:a - 1], d)
        hit = np.nonzero(true != recip)[0]
        if hit.size:
            out.append((a, (hit + 1).tolist()))
    return out


def bf16_dyadic(sign, n, p):
    """bf16 bits of (-1)^sign * n * 2^p, n > 0; raises unless exact and normal."""
    tz = (n & -n).bit_length() - 1
    n, p = n >> tz, p + tz
    e = n.bit_length() - 1
    if e > 7 or not 1 <= e + p + 127 <= 254:
        raise ValueError(f"{n}*2^{p} is not an exact normal bf16")
    return sign << 15 | (e + p + 127) << 7 | ((n << (7 - e)) & 0x7F)


def _tiny_row(salt, tensor, width, k):
    """Entire row at amax 2^k: filler exponents [k-8, k-1], one element per tile set to +-2^k."""
    r = r24(salt, f"{tensor}/tiny_amax_e{k}", width + width // BLOCK)
    row = bf16_from_r24(r[:width], (k - 8, k - 1))
    for t, rt in enumerate(r[width:].tolist()):
        row[t * BLOCK + (rt & 127)] = ((rt >> 7) & 1) << 15 | (k + 127) << 7
    return row


def _ties_row():
    """Tile t: amax +-1.75*2^j at index 0 (j = t%8 - 4, scale exactly 2^(j-8) under both scale rules), then the
    252 signed e4m3 midpoints (126 magnitudes incl. the 8 subnormal ones, both signs) cycled times 2^(j-8)."""
    mids = [(s, UNITS[m] + UNITS[m + 1]) for m in range(126) for s in (0, 1)]  # 2^-10 units
    row = np.zeros(HIDDEN, "<u2")
    for t in range(HIDDEN // BLOCK):
        j = t % 8 - 4
        row[t * BLOCK] = bf16_dyadic(t & 1, 7, j - 2)
        for s in range(1, BLOCK):
            sign, n = mids[(t * (BLOCK - 1) + s - 1) % len(mids)]
            row[t * BLOCK + s] = bf16_dyadic(sign, n, j - 18)
    return row, (HIDDEN // BLOCK) * (BLOCK - 1)


def _div_row(rscale):
    """One tile per hit amax (ascending, first 16): A at index 0, up to 127 hits, zeros. -> (row, count, hits),
    hits = [amax bits, element bits, code under div_true, code under div_recip] per placed element.

    The sign alternates over the ROW's running hit count, not the tile's: a tile may hold a single hit (the
    rscale search finds one per amax), and a per-tile parity would then make every hit positive. Negating x
    is safe: fp32 division, multiplication and RNE are sign-symmetric and e4m3 keeps the sign apart, so -x
    differs between the two rules exactly when x does (the self-check re-verifies each signed element)."""
    row, hits = np.zeros(HIDDEN, "<u2"), []
    for t, (a, xs) in enumerate(div_vs_recip_hits(rscale)[:HIDDEN // BLOCK]):
        row[t * BLOCK] = a
        for i, x in enumerate(xs[:BLOCK - 1]):
            bits = x | (len(hits) & 1) << 15
            row[t * BLOCK + 1 + i] = bits
            hits.append([a, bits])
    for h in hits:
        true, recip = _rule_codes(_bf16_f32([h[1]]), _divisor(_bf16_f32([h[0]])[0], rscale))
        h += [int(true[0]), int(recip[0])]
    return row, len(hits), hits


def _amax_row(salt):
    """Filler below 2^4; per tile one element +-A (sign alternating by tile), A with exponent 4 and a
    significand not divisible by 7, so A/448 is inexact in fp32 and the quotient is not exactly 448."""
    r = r24(salt, "adv.x/amax_element", HIDDEN + HIDDEN // BLOCK)
    row = bf16_from_r24(r[:HIDDEN], (-8, 3))
    for t, rt in enumerate(r[HIDDEN:].tolist()):
        m = rt & 0x7F
        m = (m + 1) & 0x7F if (128 + m) % 7 == 0 else m
        row[t * BLOCK + ((rt >> 7) & 127)] = (t & 1) << 15 | (4 + 127) << 7 | m
    return row


ZERO_TILE, RANGE_TILE = 3, 5
NONFINITE = ((2 * BLOCK, 0x7F80), (4 * BLOCK + 5, 0xFF80), (6 * BLOCK + 9, 0x7FC0), (8 * BLOCK + 3, 0xFFC0))


def _zero_tile_row(salt):
    row = bf16_row(f"{salt}/adv.x/zero_tile", HIDDEN, ACT_EXP)
    row[ZERO_TILE * BLOCK:(ZERO_TILE + 1) * BLOCK] = 0
    return row


def _neg_zero_row(salt):
    row = bf16_row(f"{salt}/adv.x/neg_zero", HIDDEN, ACT_EXP)
    row[:BLOCK] = 0x8000  # a whole -0 tile: scale 0, guard divisor
    row[BLOCK + 1:2 * BLOCK:2] = 0x8000  # -0 inside a tile with a non-zero scale
    return row


def _range_row(salt):
    r = r24(salt, "adv.x/range", HIDDEN + BLOCK)  # 2048 filler words, then 128 for the 2^6 tile
    row = bf16_from_r24(r[:HIDDEN], (-6, -6))
    row[RANGE_TILE * BLOCK:(RANGE_TILE + 1) * BLOCK] = bf16_from_r24(r[HIDDEN:], (6, 6))
    return row


def _sign_pair_row(salt):
    """Tile 2i+1 = -tile 2i. NOT a cancellation row: the pair meets different weight columns and scales, so
    |acc| / M is distributed like a random row's; real cancellation is `cancel_rows`."""
    row = bf16_row(f"{salt}/adv.x/cancel", HIDDEN, (-2, 4)).reshape(-1, 2, BLOCK)
    row[:, 1] = row[:, 0] ^ 0x8000
    return row.reshape(-1)


def _nonfinite_row(salt):
    row = bf16_row(f"{salt}/adv.x/nonfinite", HIDDEN, ACT_EXP)
    for i, bits in NONFINITE:
        row[i] = bits
    return row


def _adv_x_rows(salt):
    """[(label, row, count, unit)] in adv.x row order; the order and every byte are part of the anchor."""
    rows = [("zero_row", np.zeros(HIDDEN, "<u2"), 1, "rows"), ("zero_tile", _zero_tile_row(salt), 1, "tiles")]
    rows += [(f"tiny_amax_e{k}", _tiny_row(salt, "adv.x", HIDDEN, k), 1, "rows") for k in TINY_EXPS]
    rows += [("neg_zero", _neg_zero_row(salt), BLOCK + BLOCK // 2, "elements"), ("ties", *_ties_row(), "elements")]
    return rows


def adversarial(salt):
    """-> (adv.x, adv.h, labels, hits); labels[f"{tensor}:{label}"] = {tensor, row, count, unit}, every count > 0;
    hits[label] = the div_vs_recip hit list (vendorable)."""
    div, rdiv = _div_row(False), _div_row(True)
    rows = _adv_x_rows(salt) + [("div_vs_recip", *div[:2], "elements"), ("div_vs_recip_rscale", *rdiv[:2], "elements"),
                                ("amax_element", _amax_row(salt), HIDDEN // BLOCK, "elements"),
                                ("range", _range_row(salt), 1, "rows"),
                                ("sign_pair", _sign_pair_row(salt), HIDDEN // BLOCK // 2, "tile pairs"),
                                ("nonfinite", _nonfinite_row(salt), len(NONFINITE), "elements")]
    labels = {f"adv.x:{lab}": {"tensor": "adv.x", "row": i, "count": int(c), "unit": u}
              for i, (lab, _, c, u) in enumerate(rows)}
    adv_h = np.stack([_tiny_row(salt, "adv.h", INTER, k) for k in TINY_EXPS])
    labels.update({f"adv.h:tiny_amax_e{k}": {"tensor": "adv.h", "row": i, "count": 1, "unit": "rows"}
                   for i, k in enumerate(TINY_EXPS)})
    _require_counts(labels)
    return np.stack([r[1] for r in rows]), adv_h, labels, {"div_vs_recip": div[2], "div_vs_recip_rscale": rdiv[2]}


def _require_counts(labels):
    zero = sorted(key for key, v in labels.items() if v["count"] <= 0)
    if zero:
        raise ValueError(f"adversarial labels with zero count: {zero}")


# ---------------------------------------------------------------- cancellation rows (exact rationals)

def _signed_units(code):
    u = UNITS[code & 0x7F]
    return -u if code & 0x80 else u


def _fp32_value(bits):
    """Exact value of a normal fp32 bit pattern."""
    return Fraction((bits & 0x7FFFFF) | 0x800000) * Fraction(2) ** (((bits >> 23) & 0xFF) - 150)


def _nearest_mag(v):
    """The e4m3 magnitude code nearest to v >= 0 (2^-9 units), saturating at 448."""
    i = bisect.bisect_left(UNITS, v)
    if i in (0, len(UNITS)):
        return min(i, len(UNITS) - 1)
    return i if UNITS[i] - v < v - UNITS[i - 1] else i - 1


def _same_sign(a, b):
    return (a >= 0) == (b > 0)


def _random_tile(words, w):
    """Drawn activations for a non-absorbing tile, in 2^-9 units: magnitudes up to 1.0 (code (r*57)>>24),
    sign r & 1, and the amax element +-448 at the smallest non-zero |w| so the tile's scale is 2^-8 while its
    largest product stays small."""
    q = [(-1 if r & 1 else 1) * UNITS[(r * 57) >> 24] for r in words]
    live = [k for k in range(len(w)) if w[k]] or [0]
    p = min(live, key=lambda k: (abs(w[k]), k))
    q[p] = (-1 if words[p] & 1 else 1) * E4M3_MAX_UNITS
    return q


def _absorb(target, w):
    """Codes for the absorbing tile whose dot with w approaches `target` (2^-18 units): +-448 at the largest
    |w| (sign toward the target), then, by |w| descending, the code nearest to the remainder over w. -> (q, rem)."""
    q = [0] * len(w)
    order = sorted((k for k in range(len(w)) if w[k]), key=lambda k: (-abs(w[k]), k))
    rem = target
    for i, k in enumerate(order):
        mag = E4M3_MAX_UNITS if i == 0 else UNITS[_nearest_mag(abs(rem / w[k]))]
        q[k] = mag if _same_sign(rem, w[k]) else -mag
        rem -= q[k] * w[k]
    return q, rem


def _tile_dots(q, w):
    """[(sum q*w, sum |q*w|)] per K tile, in 2^-18 units."""
    prods = [[a * b for a, b in zip(q[i:i + BLOCK], w[i:i + BLOCK])] for i in range(0, len(w), BLOCK)]
    return [(sum(p), sum(abs(v) for v in p)) for p in prods]


def _cancel_codes(w_codes, b_bits, words):
    """Activation codes (2^-9 units, scale 2^-8 every tile) for one weight row and its K-tile scales, cancelling
    across tiles: drawn tiles everywhere but the largest-scale one, which absorbs their sum. -> (q, ratio)."""
    w = [_signed_units(c) for c in w_codes]
    b = [_fp32_value(x) for x in b_bits]
    star = b.index(max(b))
    q = []
    for i in range(0, len(w), BLOCK):
        q += _random_tile(words[i:i + BLOCK], w[i:i + BLOCK])
    lo, hi = star * BLOCK, (star + 1) * BLOCK
    q[lo:hi] = [0] * BLOCK
    partial = sum(s * d for s, (d, _) in zip(b, _tile_dots(q, w)))
    q[lo:hi], rem = _absorb(-partial / b[star], w[lo:hi])
    mass = sum(s * m for s, (_, m) in zip(b, _tile_dots(q, w)))
    return q, abs(rem) * b[star] / mass


def _q_to_bf16(q):
    """x = q * 2^-9 * 2^-8: the scale is exactly 2^-8 (amax 1.75), so tileq quantises x back to q exactly."""
    return [0 if v == 0 else bf16_dyadic(int(v < 0), abs(v), -17) for v in q]


def cancel_rows(salt, proj, draw, tensors):
    """-> (rows (4, K) bf16, label). Row i cancels output targets[i] = (expert, n) of {proj}.w.{draw}."""
    n_out, k_in = PROJ[proj]
    w, s = tensors[f"{proj}.w.{draw}"], tensors[f"{proj}.s"]
    key = f"cancel.{proj}.{draw}"
    r = r24(salt, f"{key}/targets", 2 * CANCEL_ROWS).tolist()
    targets = [((r[2 * i] * E) >> 24, (r[2 * i + 1] * n_out) >> 24) for i in range(CANCEL_ROWS)]
    rows, ratios = [], []
    for i, (e, n) in enumerate(targets):
        q, ratio = _cancel_codes(w[e, n].tolist(), s[e, n // BLOCK].tolist(), r24(salt, f"{key}/row{i}", k_in).tolist())
        if ratio > CANCEL_MAX_RATIO:
            raise ValueError(f"{key} row {i}: |acc|/M = {float(ratio)} above {float(CANCEL_MAX_RATIO)}")
        rows.append(_q_to_bf16(q))
        ratios.append(float(ratio))
    label = {"tensor": key, "row": 0, "count": CANCEL_ROWS, "unit": "rows", "targets": targets, "ratios": ratios}
    return np.array(rows, "<u2"), label


# ---------------------------------------------------------------- the set

def tensor_sha256(a):
    return hashlib.sha256(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()


KIND = {"x": "bf16", "route.index": "int64", "route.weight": "fp32", "adv.x": "bf16", "adv.h": "bf16"}


def _kind(name):
    if name.startswith("cancel."):
        return "bf16"
    return KIND.get(name, "e4m3" if ".w." in name else "fp32")


def manifest(tensors):
    return [{"name": k, "kind": _kind(k), "dtype": str(v.dtype), "shape": list(v.shape), "sha256": tensor_sha256(v)}
            for k, v in tensors.items()]


def _tokens(salt, tokens):
    return {"x": np.stack([bf16_row(f"{salt}/x/t{i}", HIDDEN, ACT_EXP) for i in range(tokens)]),
            "route.index": np.array([route_index(salt, i) for i in range(tokens)], "<i8"),
            "route.weight": np.array([route_weight(salt, i) for i in range(tokens)], "<u4")}


def _weights(salt, scale_exp):
    t = {}
    for proj, (n, k) in PROJ.items():
        t[f"{proj}.w.uniform"] = codes_uniform(f"{salt}/{proj}.w.uniform", E * n * k).reshape(E, n, k)
        t[f"{proj}.w.gauss"] = codes_gauss(f"{salt}/{proj}.w.gauss", E * n * k).reshape(E, n, k)
        t[f"{proj}.s"] = scales_fp32(f"{salt}/{proj}.s", E * (n // BLOCK) * (k // BLOCK),
                                     tuple(scale_exp[proj])).reshape(E, n // BLOCK, k // BLOCK)
    return t


def draw_set(salt, case, scale_exp):
    """-> (tensors {name: ndarray}, meta). scale_exp = {"up": (lo, hi), "down": (lo, hi)}, unbiased fp32
    exponents read from the checkpoint's weight_scale_inv. Pure function of its arguments."""
    if case not in CASES:
        raise ValueError(f"case {case!r} not in {sorted(CASES)}")
    t = _tokens(salt, CASES[case])
    t.update(_weights(salt, scale_exp))
    t["adv.x"], t["adv.h"], labels, hits = adversarial(salt)
    for proj in PROJ:
        for draw in DRAWS:
            t[f"cancel.{proj}.{draw}"], labels[f"cancel.{proj}.{draw}:cancel"] = cancel_rows(salt, proj, draw, t)
    meta = {"salt": salt, "case": case, "tokens": CASES[case], "routed_rows": CASES[case] * TOPK,
            "geometry": {"hidden": HIDDEN, "intermediate": INTER, "top_k": TOPK, "experts": E, "block": BLOCK},
            "scale_exp": {p: list(scale_exp[p]) for p in PROJ}, "act_exp": list(ACT_EXP),
            "gauss_table_sha256": table_sha256(), "adversarial": labels, "div_hits": hits, "tensors": manifest(t)}
    return t, meta


def _print_set(salt, case, scale_exp):
    _, meta = draw_set(salt, case, scale_exp)
    for m in meta["tensors"]:
        print(salt, case, m["name"], m["kind"], m["dtype"], m["shape"], m["sha256"])
    for key, v in meta["adversarial"].items():
        print(salt, case, key, v["count"], v["unit"], v.get("targets", ""), v.get("ratios", ""))


def main(argv):
    """No args: print the Gaussian table and its sha256. Four ints UP_LO UP_HI DOWN_LO DOWN_HI: also print
    every (salt, case) manifest and adversarial count."""
    print("gauss_table", " ".join(str(v) for v in gauss_table().tolist()))
    print("gauss_table_sha256", table_sha256())
    if len(argv) not in (0, 4):
        print("usage: w8a8_draws.py [UP_LO UP_HI DOWN_LO DOWN_HI]", file=sys.stderr)
        return 2
    v = [int(a) for a in argv]
    for salt, case in ((s, c) for s in SALTS for c in CASES if v):
        _print_set(salt, case, {"up": (v[0], v[1]), "down": (v[2], v[3])})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
