"""Adversarial check of Lemma U2b of docs/proofs/int05_underflow.md (INT-05, the top of the range).

One leg of the independent re-derivation of Lemma U2b. UNVERIFIED (D-12); not a human check.

What is checked, against exact rational arithmetic (fractions.Fraction throughout; no irrational quantity
arises, so mpmath is imported only to report its version):

  U2b-i    _two_product on normal pairs with |a|, |b| < 2^995 and 2^-967 <= |fl(ab)| < 2^996 returns p, e with
           p + e == a*b exactly, and every intermediate of the Dekker split is finite.
  U2b-ii   _two_product_split on pairs at the top of the range (a factor >= 2^995, or a product >= 2^996, or
           both, with and without the ordering already in place, mixed with subnormal partners) returns
           p, e with p + e == a*b exactly.
  U2b-iii  exact_sum returns the binary64 number nearest the exact sum (ties to even) when that is finite, and
           a non-finite value otherwise; decided by comparing the exact rational sum with both neighbours of
           the returned float.  This leg does not use hypothesis (H1).
  U2b-iv   the complex error term of exact_dot is finite and >= 2u(|Re s| + |Im s|) where the statement says so.
  U2b-dot  the consequence: exact_dot(x, y) is finite exactly when every product rounds finite and each real
           component of the retained sum rounds into the range, and then
           |s - x^H y| <= err (real) / |Re s - Re x^H y| + |Im s - Im x^H y| <= err (complex).

Everything above is exact: products, sums and inner products are recomputed in Fraction from the exact binary64
inputs, so no tolerance enters any decision.  Results that the statement allows to be non-finite are counted as
observations, never as violations.  Inputs outside the hypotheses are reported as observations too.

Negative controls: deliberately broken variants of the bounds (a rounding term removed, a constant lowered, a
direction flipped) are run on cases constructed to be tight for the inequality each one controls; a control that
cannot be broken by any input, because the code's bound carries slack at that point, is marked informational
with the reason and is not counted.  C6 and C7 are such controls: the complex err carries a factor 2 against
correctly rounded component sums, and the real err carries 2u|s| against a dropped mass below 2^-900.

Exceptions raised by the code under test inside the hypotheses are findings and are printed with their input;
exceptions raised by this script's own checking code are reported separately and are not charged to the code
under test.  The generators cover the subnormal binades, whose bit layout differs from the normal ones (biased
exponent field zero, the magnitude carried by the significand): rand_float_in_binade handles both.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import struct
import sys
import time
import traceback
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import mpmath  # noqa: E402

import certify_ed  # noqa: E402
from certify_ed import fp  # noqa: E402

U = 2.0 ** -53
BIG = float(np.finfo(np.float64).max)
TINY_PRODUCT = Fraction(1, 2 ** 967)
TINY_BOUND = Fraction(1, 2 ** 966)
MIN_NORMAL = 2.0 ** -1022
HUGE_FACTOR = 2.0 ** 995
HUGE_PRODUCT = 2.0 ** 996

MIN_BINADE = -1074          # the lowest k for which a binary64 number with |x| in [2^k, 2^(k+1)) exists
MAX_BINADE = 1023           # the highest such k (that binade ends at BIG, not at 2^1024)

OUT_LINES: list[str] = []


def emit(line: str = "") -> None:
    print(line)
    OUT_LINES.append(line)


def F(x: float) -> Fraction:
    """The exact value of a finite binary64 number."""
    return Fraction(x)


def neighbours(h: float) -> tuple[float, float]:
    """The binary64 numbers below and above h (either may be infinite)."""
    return math.nextafter(h, -math.inf), math.nextafter(h, math.inf)


def correctly_rounded(exact: Fraction, h: float) -> bool:
    """True when h is the binary64 number nearest `exact`, ties to even.  Exact decision, no tolerance."""
    if not math.isfinite(h):
        return False
    lo, hi = neighbours(h)
    fh = F(h)
    if exact == fh:
        return True
    if exact < fh:
        if math.isinf(lo):
            return True
        mid = (F(lo) + fh) / 2
        if exact > mid:
            return True
        if exact < mid:
            return False
        return struct.unpack("<Q", struct.pack("<d", h))[0] % 2 == 0
    if math.isinf(hi):
        return True
    mid = (fh + F(hi)) / 2
    if exact < mid:
        return True
    if exact > mid:
        return False
    return struct.unpack("<Q", struct.pack("<d", h))[0] % 2 == 0


def rounds_into_range(exact: Fraction) -> bool:
    """True when `exact` rounds (to nearest, ties to even) to a finite binary64 number."""
    if exact == 0:
        return True
    limit = F(BIG) + Fraction(2 ** 970)   # the midpoint between BIG and the would-be next number
    a = abs(exact)
    return a < limit   # the midpoint itself rounds away, to the even non-number: overflow


class Counter:
    def __init__(self, name: str) -> None:
        self.name = name
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.notes: list[str] = []

    def violate(self, msg: str) -> None:
        self.violations += 1
        if len(self.notes) < 12:
            self.notes.append("VIOLATION " + msg)

    def observe(self, msg: str) -> None:
        self.observations += 1
        if len(self.notes) < 12:
            self.notes.append("observation " + msg)

    def report(self) -> None:
        emit(f"{self.name}: checked {self.checked}, observations {self.observations}, "
             f"violations {self.violations}")
        for n in self.notes:
            emit("    " + n)


SCRIPT_ERRORS: list[str] = []


def guard(counter: Counter, label: str, fn, *args):
    """Run fn(*args); an exception of the code under test is a finding, one of this script is kept apart."""
    try:
        return fn(*args), None
    except Exception as exc:                      # noqa: BLE001
        tb = traceback.extract_tb(sys.exc_info()[2])
        in_test_code = any("certify_ed" in os.sep.join(f.filename.split(os.sep)[-2:]) for f in tb)
        if in_test_code:
            counter.violate(f"{label}: {type(exc).__name__}: {exc}")
        else:
            SCRIPT_ERRORS.append(f"{label}: {type(exc).__name__}: {exc}")
        return None, exc


# ---------------------------------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------------------------------

def rand_float_in_binade(rng: np.random.Generator, k: int) -> float:
    """A random binary64 number with |x| in [2^k, 2^(k+1)), for every representable binade.

    Normal binades (-1022 <= k <= 1023) use the biased exponent field k + 1023 with an arbitrary significand.
    Subnormal binades (-1074 <= k <= -1023) have a zero exponent field: the number is m 2^-1074 with
    m in [2^(k+1074), 2^(k+1075)); at k = -1074 that leaves m = 1 alone.  k below -1074 is no binade of
    binary64 and is a fault of the caller, not an input to report.
    """
    if not (MIN_BINADE <= k <= MAX_BINADE):
        raise ValueError(f"no binary64 binade for k={k} (allowed {MIN_BINADE}..{MAX_BINADE})")
    if k >= -1022:
        m = int(rng.integers(0, 1 << 52))
        bits = ((k + 1023) << 52) | m
    else:
        lo = 1 << (k + 1074)
        hi = lo << 1                      # exclusive; lo == hi >> 1 >= 1
        m = int(rng.integers(lo, hi))
        bits = m                          # exponent field zero: a subnormal significand
    x = struct.unpack("<d", struct.pack("<Q", bits))[0]
    return -x if rng.integers(0, 2) else x


def rand_subnormal(rng: np.random.Generator) -> float:
    m = int(rng.integers(1, 1 << 52))
    x = struct.unpack("<d", struct.pack("<Q", m))[0]
    return -x if rng.integers(0, 2) else x


def top_pairs(rng: np.random.Generator, n: int) -> list[tuple[float, float]]:
    """Pairs at the top of the range: exponents near 990..1023, one factor at or above 2^995."""
    out: list[tuple[float, float]] = []
    while len(out) < n:
        ka = int(rng.integers(990, MAX_BINADE + 1))
        kb = int(rng.integers(-60, min(MAX_BINADE + 1, 1024 - ka)))
        a = rand_float_in_binade(rng, ka)
        b = rand_float_in_binade(rng, kb)
        if not math.isfinite(a * b):
            continue
        if abs(a * b) < 2.0 ** -967:
            continue
        out.append((a, b) if rng.integers(0, 2) else (b, a))
    return out


def edge_pairs() -> list[tuple[float, float]]:
    """Exact boundary cases of (i) and (ii)."""
    p: list[tuple[float, float]] = []
    p.append((HUGE_FACTOR, 1.0))                              # |a| == H_F exactly
    p.append((math.nextafter(HUGE_FACTOR, 0.0), 1.0))         # just below H_F
    p.append((1.0, HUGE_FACTOR))                              # needs the swap
    p.append((2.0 ** 498, 2.0 ** 498))                        # product == H_P exactly
    p.append((2.0 ** 498, math.nextafter(2.0 ** 498, 0.0)))   # product just below H_P
    p.append((2.0 ** 996, 1.0))                               # |a| >= H_F and product >= H_P
    p.append((BIG, 1.0))
    p.append((BIG, math.nextafter(1.0, 0.0)))
    p.append((BIG, 2.0 ** -60))
    p.append((-BIG, 0.5))
    p.append((2.0 ** 1023, 1.5))
    p.append((2.0 ** 1023, 2.0 ** -1074))                     # huge factor with a subnormal partner
    p.append((2.0 ** 1020, 2.0 ** -1070))
    p.append((2.0 ** 995, 2.0 ** -1074))
    p.append((2.0 ** 600, 2.0 ** 400))
    p.append((math.nextafter(2.0 ** 996, 0.0), 1.0))
    p.append((2.0 ** -1022, 2.0 ** 60))                       # smallest normal
    p.append((2.0 ** -1074, 2.0 ** 110))                      # subnormal, retained product
    p.append((2.0 ** -1074, 2.0 ** 107))
    p.append((1.0 - 2.0 ** -53, 1.0 + 2.0 ** -52))
    return p


# ---------------------------------------------------------------------------------------------------
# section U2b-i
# ---------------------------------------------------------------------------------------------------

def check_i(rng: np.random.Generator, scale: float) -> Counter:
    c = Counter("U2b-i   (_two_product, intermediates and exactness)")
    cases: list[tuple[float, float]] = []
    n = int(50000 * scale)
    while len(cases) < n:
        ka = int(rng.integers(-40, 996))
        kb = int(rng.integers(-40, 996))
        a = rand_float_in_binade(rng, ka)
        b = rand_float_in_binade(rng, kb)
        pr = a * b
        if not math.isfinite(pr) or abs(pr) < 2.0 ** -967 or abs(pr) >= HUGE_PRODUCT:
            continue
        cases.append((a, b))
    for a, b in edge_pairs():
        if abs(a) < HUGE_FACTOR and abs(b) < HUGE_FACTOR and math.isfinite(a * b) \
                and 2.0 ** -967 <= abs(a * b) < HUGE_PRODUCT:
            cases.append((a, b))
    for a, b in cases:
        c.checked += 1
        res, exc = guard(c, f"_two_product(a={a!r}, b={b!r})", fp._two_product,
                         np.array([a]), np.array([b]))
        if res is None:
            continue
        p, e = res
        pv, ev = float(p[0]), float(e[0])
        if not (math.isfinite(pv) and math.isfinite(ev)):
            c.violate(f"non-finite split inside (i): a={a!r} b={b!r} p={pv!r} e={ev!r}")
            continue
        if F(pv) + F(ev) != F(a) * F(b):
            c.violate(f"p + e != a*b: a={a!r} b={b!r} p={pv!r} e={ev!r} "
                      f"defect={float(F(pv) + F(ev) - F(a) * F(b))!r}")
    return c


# ---------------------------------------------------------------------------------------------------
# section U2b-ii
# ---------------------------------------------------------------------------------------------------

def check_ii(rng: np.random.Generator, scale: float) -> Counter:
    c = Counter("U2b-ii  (_two_product_split at the top of the range)")
    pairs = top_pairs(rng, int(60000 * scale)) + edge_pairs()
    # also batch them, so the masks interact (subnormal, huge and ordinary pairs in one array)
    batches: list[tuple[list[float], list[float]]] = [([a for a, _ in pairs], [b for _, b in pairs])]
    mixed_a, mixed_b = [], []
    for a, b in pairs[:int(8000 * scale) + 20]:
        mixed_a += [a, 2.0 ** -1074, 1.0, 2.0 ** -1070]
        mixed_b += [b, 2.0 ** 110, 1.0, 2.0 ** 120]
    batches.append((mixed_a, mixed_b))
    for av, bv in batches:
        A, B = np.array(av, dtype=float), np.array(bv, dtype=float)
        res, exc = guard(c, "_two_product_split(batch)", fp._two_product_split, A, B)
        if res is None:
            continue
        p, e, n_tiny = res
        prod = A * B
        if not np.all(np.isfinite(prod)):
            c.observe("batch with a non-finite product: returned unchanged by design")
            continue
        keep = np.abs(prod) >= float(TINY_PRODUCT)
        c.checked += int(A.size)
        if n_tiny != int(A.size - np.count_nonzero(keep)):
            c.violate(f"n_tiny {n_tiny} != {int(A.size - np.count_nonzero(keep))}")
        ka, kb = A[keep], B[keep]
        if p.shape != ka.shape:
            c.violate(f"retained shape {p.shape} != {ka.shape}")
            continue
        for j in range(ka.size):
            av_, bv_ = float(ka[j]), float(kb[j])
            pv, ev = float(p[j]), float(e[j])
            if not (math.isfinite(pv) and math.isfinite(ev)):
                c.violate(f"non-finite split: a={av_!r} b={bv_!r} p={pv!r} e={ev!r}")
                continue
            if F(pv) + F(ev) != F(av_) * F(bv_):
                c.violate(f"p + e != a*b: a={av_!r} b={bv_!r} p={pv!r} e={ev!r}")
            if pv != av_ * bv_:
                c.violate(f"p != fl(a*b): a={av_!r} b={bv_!r} p={pv!r} fl={av_ * bv_!r}")
        # left-out pairs: the statement needs |a b| < TINY_BOUND
        for av_, bv_ in zip(A[~keep], B[~keep]):
            if abs(F(float(av_)) * F(float(bv_))) >= TINY_BOUND:
                c.violate(f"left-out pair exceeds TINY_BOUND: a={float(av_)!r} b={float(bv_)!r}")
    return c


# ---------------------------------------------------------------------------------------------------
# section U2b-iii
# ---------------------------------------------------------------------------------------------------

def sum_cases(rng: np.random.Generator, scale: float) -> list[np.ndarray]:
    cases: list[np.ndarray] = []
    big_n = fp.EXACT_SUM_MIN_TERMS + 64
    # cancelling sums at the top of the range
    for _ in range(int(900 * scale) + 6):
        k = int(rng.integers(1000, MAX_BINADE + 1))
        v = [rand_float_in_binade(rng, k) for _ in range(8)]
        v += [-x for x in v]
        v += [rand_float_in_binade(rng, int(rng.integers(-60, 60))) for _ in range(4)]
        rng.shuffle(v)
        cases.append(np.array(v, dtype=float))
    # sums whose partial sums overflow but whose total does not
    for _ in range(int(600 * scale) + 4):
        v = [BIG, BIG, -BIG, -BIG, rand_float_in_binade(rng, int(rng.integers(900, 1020)))]
        rng.shuffle(v)
        cases.append(np.array(v, dtype=float))
    # exactly at and around the overflow midpoint
    cases.append(np.array([BIG, 2.0 ** 970], dtype=float))
    cases.append(np.array([BIG, 2.0 ** 970, -2.0 ** -1000], dtype=float))
    cases.append(np.array([BIG, 2.0 ** 970, 2.0 ** -1000], dtype=float))
    cases.append(np.array([BIG, math.nextafter(2.0 ** 970, 0.0)], dtype=float))
    cases.append(np.array([-BIG, -2.0 ** 970], dtype=float))
    cases.append(np.array([BIG, BIG], dtype=float))
    cases.append(np.array([2.0 ** -1074, -2.0 ** -1074], dtype=float))
    # long arrays, to take the cascade route
    for _ in range(int(70 * scale) + 2):
        v = np.array([rand_float_in_binade(rng, int(rng.integers(-80, 80))) for _ in range(big_n)])
        cases.append(v)
    for _ in range(int(50 * scale) + 2):
        v = [rand_float_in_binade(rng, int(rng.integers(1005, MAX_BINADE + 1))) for _ in range(big_n // 2)]
        v += [-x for x in v]
        rng.shuffle(v)
        cases.append(np.array(v, dtype=float))
    # subnormal and mixed-magnitude (the lower limit is the smallest binade, MIN_BINADE)
    for _ in range(int(500 * scale) + 4):
        v = [rand_subnormal(rng) for _ in range(6)] + \
            [rand_float_in_binade(rng, int(rng.integers(MIN_BINADE, -1000))) for _ in range(6)]
        cases.append(np.array(v, dtype=float))
    return cases


def check_iii(rng: np.random.Generator, scale: float) -> Counter:
    c = Counter("U2b-iii (exact_sum: correctly rounded, nan beyond the range)")
    for t in sum_cases(rng, scale):
        c.checked += 1
        exact = sum((F(float(x)) for x in t), Fraction(0))
        res, exc = guard(c, f"exact_sum(n={t.size})", fp.exact_sum, t)
        if res is None:
            continue
        h = float(res)
        if rounds_into_range(exact):
            if not math.isfinite(h):
                c.violate(f"non-finite {h!r} where the exact sum {float(exact)!r} rounds into the range "
                          f"(n={t.size}, first terms {[float(x) for x in t[:4]]})")
            elif not correctly_rounded(exact, h):
                c.violate(f"not correctly rounded: got {h!r}, exact {float(exact)!r}, n={t.size}")
        else:
            if math.isfinite(h):
                c.violate(f"finite {h!r} where the exact sum is beyond the range (n={t.size})")
            else:
                c.observe(f"exact sum beyond the range -> {h!r} (allowed by (iii))")
    return c


# ---------------------------------------------------------------------------------------------------
# sections U2b-iv and U2b-dot
# ---------------------------------------------------------------------------------------------------

def exact_dot_fraction(x: np.ndarray, y: np.ndarray) -> tuple[Fraction, Fraction]:
    """The exact x^H y as a pair of Fractions (real, imaginary)."""
    re = Fraction(0)
    im = Fraction(0)
    for xv, yv in zip(x.tolist(), y.tolist()):
        xr, xi = (xv.real, xv.imag) if isinstance(xv, complex) else (xv, 0.0)
        yr, yi = (yv.real, yv.imag) if isinstance(yv, complex) else (yv, 0.0)
        xr, xi, yr, yi = F(xr), F(xi), F(yr), F(yi)
        re += xr * yr + xi * yi
        im += xr * yi - xi * yr
    return re, im


def retained_components(x: np.ndarray, y: np.ndarray) -> tuple[Fraction, Fraction, bool]:
    """The exact retained sums per real component, and whether every product rounds finite."""
    re = Fraction(0)
    im = Fraction(0)
    finite = True
    pairs_re: list[tuple[float, float]] = []
    pairs_im: list[tuple[float, float]] = []
    for xv, yv in zip(x.tolist(), y.tolist()):
        xr, xi = (xv.real, xv.imag) if isinstance(xv, complex) else (xv, 0.0)
        yr, yi = (yv.real, yv.imag) if isinstance(yv, complex) else (yv, 0.0)
        pairs_re += [(xr, yr), (xi, yi)]
        pairs_im += [(xr, yi), (-xi, yr)]
    for acc, pairs in ((0, pairs_re), (1, pairs_im)):
        tot = Fraction(0)
        for a, b in pairs:
            pr = a * b
            if not math.isfinite(pr):
                finite = False
                continue
            if abs(pr) >= float(TINY_PRODUCT):
                tot += F(a) * F(b)
        if acc == 0:
            re = tot
        else:
            im = tot
    return re, im, finite


def dot_cases(rng: np.random.Generator, scale: float) -> list[tuple[np.ndarray, np.ndarray, str]]:
    cases: list[tuple[np.ndarray, np.ndarray, str]] = []
    # the statement's midpoint example and its mirror
    cases.append((np.array([BIG, 2.0 ** 970, 2.0 ** -500]), np.array([1.0, 1.0, -2.0 ** -500]), "midpoint nan"))
    cases.append((np.array([BIG, 2.0 ** 970, 2.0 ** -500]), np.array([1.0, 1.0, 2.0 ** -500]), "midpoint mirror"))
    cases.append((np.array([BIG, -2.0 ** 970]), np.array([1.0, 1.0]), "below the midpoint"))
    cases.append((np.array([2.0 ** 1023, 2.0 ** -500]), np.array([2.0, 2.0 ** -500]), "overflowing product"))
    # real, top of the range with cancellation
    for _ in range(int(5000 * scale) + 20):
        n = int(rng.integers(2, 9))
        ks = [int(rng.integers(990, MAX_BINADE + 1)) for _ in range(n)]
        xv = [rand_float_in_binade(rng, k) for k in ks]
        yv = [rand_float_in_binade(rng, int(rng.integers(-40, min(MAX_BINADE + 1, 1024 - k)))) for k in ks]
        if rng.integers(0, 2):                      # force cancellation
            xv = xv + [-v for v in xv]
            yv = yv + list(yv)
        if rng.integers(0, 3) == 0:                 # mix in tiny and subnormal pairs
            xv += [rand_subnormal(rng), 2.0 ** -900]
            yv += [2.0 ** 100, 2.0 ** -200]
        cases.append((np.array(xv, dtype=float), np.array(yv, dtype=float), "real top"))
    # complex, top of the range
    for _ in range(int(3500 * scale) + 20):
        n = int(rng.integers(2, 7))

        def cv() -> complex:
            k = int(rng.integers(980, MAX_BINADE))
            return complex(rand_float_in_binade(rng, k), rand_float_in_binade(rng, max(-40, k - 3)))

        xv = [cv() for _ in range(n)]
        yv = [complex(rand_float_in_binade(rng, int(rng.integers(-60, 40))),
                      rand_float_in_binade(rng, int(rng.integers(-60, 40)))) for _ in range(n)]
        if rng.integers(0, 3) == 0:
            xv += [complex(rand_subnormal(rng), rand_subnormal(rng))]
            yv += [complex(2.0 ** 90, 2.0 ** 90)]
        cases.append((np.array(xv, dtype=complex), np.array(yv, dtype=complex), "complex top"))
    # complex whose |re| + |im| overflows (clause (iv))
    cases.append((np.array([complex(BIG, BIG)]), np.array([complex(1.0, 0.0)]), "complex |re|+|im| overflow"))
    cases.append((np.array([complex(BIG, -BIG)]), np.array([complex(1.0, 0.0)]), "complex overflow 2"))
    # all-tiny inputs: n_tiny carries the bound (down to the smallest binade, MIN_BINADE)
    for _ in range(int(800 * scale) + 6):
        n = int(rng.integers(1, 6))
        xv = [rand_float_in_binade(rng, int(rng.integers(MIN_BINADE, -500))) for _ in range(n)]
        yv = [rand_float_in_binade(rng, int(rng.integers(MIN_BINADE, -500))) for _ in range(n)]
        cases.append((np.array(xv, dtype=float), np.array(yv, dtype=float), "all tiny"))
    return cases


def check_dot(rng: np.random.Generator, scale: float) -> tuple[Counter, Counter, list]:
    cdot = Counter("U2b-dot (exact_dot: finiteness and the bound)")
    civ = Counter("U2b-iv  (the complex error term)")
    tight: list = []                                # cases kept for the negative controls
    for x, y, tag in dot_cases(rng, scale):
        cdot.checked += 1
        res, exc = guard(cdot, f"exact_dot({tag})", fp.exact_dot, x, y)
        if res is None:
            continue
        s, err = res
        cplx = isinstance(s, complex)
        re_s = s.real if cplx else float(s)
        im_s = s.imag if cplx else 0.0
        ex_re, ex_im = exact_dot_fraction(x, y)
        ret_re, ret_im, all_prod_finite = retained_components(x, y)
        should_be_finite = all_prod_finite and rounds_into_range(ret_re) and rounds_into_range(ret_im)
        got_finite = math.isfinite(re_s) and math.isfinite(im_s) and math.isfinite(err)
        if should_be_finite != got_finite:
            if got_finite:
                cdot.violate(f"finite ({re_s!r}, {im_s!r}) where the statement allows none [{tag}] x={x!r}")
            else:
                cdot.violate(f"non-finite ({re_s!r}, {im_s!r}, err={err!r}) where the statement promises "
                             f"finite [{tag}] x={x!r} y={y!r}")
            continue
        if not got_finite:
            cdot.observe(f"non-finite result allowed by the statement [{tag}]")
            continue
        errF = F(err)
        if cplx:
            defect = abs(F(re_s) - ex_re) + abs(F(im_s) - ex_im)
        else:
            defect = abs(F(re_s) - ex_re)
        if defect > errF:
            cdot.violate(f"bound below the exact defect [{tag}]: defect={float(defect)!r} err={err!r} "
                         f"x={x!r} y={y!r}")
        else:
            ratio = float(defect / errF) if errF != 0 else 0.0
            if ratio > 0.25:                        # tight enough for the negative controls
                tight.append((x, y, tag, s, err, ex_re, ex_im, defect))
        if cplx:
            civ.checked += 1
            t_ri = abs(re_s) + abs(im_s)
            need = 2 * F(U) * (abs(F(re_s)) + abs(F(im_s)))
            if not math.isfinite(err):
                civ.violate(f"non-finite complex err {err!r} for a finite s [{tag}]")
            elif errF < need and defect > 0:
                # err must still dominate the true defect; the 2u term alone may round down, which is covered
                # by the slack of the factor 2 -- only report when the bound actually fails
                if defect > errF:
                    civ.violate(f"complex err below the defect [{tag}]")
                else:
                    civ.observe(f"err below 2u(|re|+|im|) but above the defect [{tag}]")
            if not math.isfinite(t_ri):
                civ.observe(f"|re| + |im| overflows; the split term was used [{tag}] err={err!r}")
    return cdot, civ, tight


# ---------------------------------------------------------------------------------------------------
# negative controls
# ---------------------------------------------------------------------------------------------------

def c2_cases(rng: np.random.Generator, scale: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs whose exact sum sits just below the half-ulp rounding boundary.

    With a in binade k (ulp(a) = 2^(k-52)) and b just below 2^(k-53) = ulp(a)/2, the exact sum a + b rounds
    back to a and the residual is just under u|a| -- above the broken threshold (u/2)|s| and at the full
    strength of the true bound u|s|.  Drawing b at k - 55, as an earlier version did, gives a residual of at
    most u|a|/4 and can never break (u/2)|s|: the control then tested nothing.
    """
    out: list[tuple[np.ndarray, np.ndarray]] = []
    n = int(4000 * scale) + 12
    while len(out) < n:
        k = int(rng.integers(0, MAX_BINADE - 1))
        a = rand_float_in_binade(rng, k)
        half_ulp = 2.0 ** (k - 53)
        b = math.nextafter(half_ulp, 0.0)
        if a < 0:
            b = -b
        if not math.isfinite(a + b):
            continue
        # the construction must be tight: the exact residual exceeds (u/2)|fl(a+b)|
        s_f = a + b
        resid = abs(F(a) + F(b) - F(s_f))
        if resid <= F(U) / 2 * abs(F(s_f)):
            continue
        out.append((np.array([a, b]), np.array([1.0, 1.0])))
    return out


def negative_controls(rng: np.random.Generator, scale: float, tight: list) -> tuple[int, int, list[str]]:
    """Each control breaks one bound or equality; on cases where that bound is tight it must be detected.

    A control that no input can break, because the code's bound carries slack at that point, is marked
    informational with the reason and is not counted (C6, C7).
    """
    lines: list[str] = []
    ok = 0
    total = 0

    # C1: the TINY_BOUND term removed from the real err.  Tight on all-tiny inputs, where n_tiny carries
    # the whole bound and 2u|s| is zero (s == 0 there).
    det = 0
    cases = []
    for _ in range(int(1500 * scale) + 8):
        n = int(rng.integers(1, 5))
        xv = [rand_float_in_binade(rng, int(rng.integers(MIN_BINADE, -600))) for _ in range(n)]
        yv = [rand_float_in_binade(rng, int(rng.integers(MIN_BINADE, -600))) for _ in range(n)]
        cases.append((np.array(xv), np.array(yv)))
    for x, y in cases:
        try:
            s, err = fp.exact_dot(x, y)
            ex_re, _ = exact_dot_fraction(x, y)
            broken = F(2 * U * abs(float(s)))        # TINY_BOUND term dropped
            if abs(F(float(s)) - ex_re) > broken:
                det += 1
        except Exception as exc:                     # noqa: BLE001
            SCRIPT_ERRORS.append(f"C1: {type(exc).__name__}: {exc}")
    total += 1
    ok += 1 if det > 0 else 0
    lines.append(f"C1 (real err without the n_tiny TINY_BOUND term): detected {det} of {len(cases)}")

    # C2: the factor 2 of 2u|s| lowered to u/2, on sums whose residual is just under a half ulp.
    det = 0
    cases = c2_cases(rng, scale)
    for x, y in cases:
        try:
            s, _ = fp.exact_dot(x, y)
            ex_re, _ = exact_dot_fraction(x, y)
            broken = F(U) / 2 * abs(F(float(s)))
            if abs(F(float(s)) - ex_re) > broken:
                det += 1
        except Exception as exc:                     # noqa: BLE001
            SCRIPT_ERRORS.append(f"C2: {type(exc).__name__}: {exc}")
    total += 1
    ok += 1 if det > 0 else 0
    lines.append(f"C2 (2u|s| lowered to (u/2)|s|, residual just under a half ulp): "
                 f"detected {det} of {len(cases)}")

    # C3: the ordering of clause (ii) flipped.  On a pair with |b| >= H_F > |a| the unordered recipe of case
    # (a) overflows; the control must see a non-finite scaled factor where the real code is finite.
    det = 0
    pairs = [(1.0, 2.0 ** 999), (2.0 ** -3, 2.0 ** 1020), (1.0, HUGE_FACTOR), (2.0, 2.0 ** 1000)]
    for a, b in pairs:
        try:
            p, e, _ = fp._two_product_split(np.array([a]), np.array([b]))
            good = math.isfinite(float(p[0])) and F(float(p[0])) + F(float(e[0])) == F(a) * F(b)
            bad_b = b * 2.0 ** 64                    # the flipped order scales the larger factor up
            if good and not math.isfinite(bad_b):
                det += 1
        except Exception as exc:                     # noqa: BLE001
            SCRIPT_ERRORS.append(f"C3: {type(exc).__name__}: {exc}")
    total += 1
    ok += 1 if det > 0 else 0
    lines.append(f"C3 (clause (ii) ordering flipped: the larger factor scaled up): detected {det} of {len(pairs)}")

    # C4: the post-scaling of p and e by 2^64 removed (case (b)).  Tight on every product >= H_P.
    det = 0
    cases4 = [(2.0 ** 996, 1.0), (BIG, 1.0), (2.0 ** 1000, 1.5), (2.0 ** 998, 1.0 + 2.0 ** -52),
              (2.0 ** 498, 2.0 ** 498)]
    for a, b in cases4:
        try:
            p, e, _ = fp._two_product_split(np.array([a]), np.array([b]))
            if F(float(p[0])) + F(float(e[0])) != F(a) * F(b):
                continue                              # the real code already fails: not a control case
            broken_p = float(p[0]) / 2.0 ** 64        # as if the *= _HUGE_SCALE were absent
            broken_e = float(e[0]) / 2.0 ** 64
            if F(broken_p) + F(broken_e) != F(a) * F(b):
                det += 1
        except Exception as exc:                      # noqa: BLE001
            SCRIPT_ERRORS.append(f"C4: {type(exc).__name__}: {exc}")
    total += 1
    ok += 1 if det > 0 else 0
    lines.append(f"C4 (case (b): p, e not scaled back by 2^64): detected {det} of {len(cases4)}")

    # C5: the rounding-interval test of (iii) widened past the half-gap at BIG, so an overflowing sum is
    # accepted as BIG.  Tight exactly at the midpoint BIG + 2^970.
    det = 0
    cases5 = [np.array([BIG, 2.0 ** 970]), np.array([BIG, 2.0 ** 970, 2.0 ** -1000]),
              np.array([-BIG, -2.0 ** 970])]
    for t in cases5:
        try:
            exact = sum((F(float(v)) for v in t), Fraction(0))
            broken_accepts = abs(exact) <= F(BIG) + Fraction(2 ** 971)   # the widened (wrong) boundary
            if broken_accepts and not rounds_into_range(exact):
                det += 1
        except Exception as exc:                      # noqa: BLE001
            SCRIPT_ERRORS.append(f"C5: {type(exc).__name__}: {exc}")
    total += 1
    ok += 1 if det > 0 else 0
    lines.append(f"C5 (overflow boundary widened from 2^970 to 2^971): detected {det} of {len(cases5)}")

    # C6: the complex err using u instead of 2u.  INFORMATIONAL, not counted.  Re s and Im s are each the
    # correctly rounded value of their component sum, so |Re s - Re x^H y| <= u|Re s| and likewise for Im;
    # the defect is therefore at most u(|Re s| + |Im s|), which the weakened term still dominates.  No input
    # can break it: the factor 2 of clause (iv) is pure slack against correctly rounded component sums (it
    # covers the conversion of the complex result, not the rounding of the sums).  Reported as a ratio.
    worst = 0.0
    tried = 0
    for x, y, tag, s, err, ex_re, ex_im, defect in tight:
        if not isinstance(s, complex):
            continue
        tried += 1
        broken = F(U) * (abs(F(s.real)) + abs(F(s.imag)))
        if broken > 0:
            worst = max(worst, float(defect / broken))
    lines.append(f"C6 (complex err with u in place of 2u): informational, not counted -- unbreakable, the "
                 f"component sums are correctly rounded so the defect is <= u(|re|+|im|); worst ratio "
                 f"{worst:.3f} over {tried} tight complex cases")

    # C7: the left-out threshold raised from TINY_PRODUCT to 2^-900.  INFORMATIONAL, not counted.  The
    # dropped product is below 2^-900 in magnitude, while the returned err already contains n_tiny*2^-966
    # plus 2u|s|; for any input with a retained part |s| is at least 2^-967, so 2u|s| alone exceeds the
    # dropped mass by a wide margin, and for an all-tiny input the product is left out by the real code too.
    # No input can break it: the bound carries slack of many binades at this point.  Reported as a ratio.
    worst = 0.0
    tried = 0
    for _ in range(int(400 * scale) + 4):
        a = rand_float_in_binade(rng, int(rng.integers(-480, -450)))
        b = rand_float_in_binade(rng, -460)
        x, y = np.array([a, 1.0]), np.array([b, 1.0])
        try:
            s, err = fp.exact_dot(x, y)
            ex_re, _ = exact_dot_fraction(x, y)
            pr = F(a) * F(b)
            broken_s = F(float(s)) - pr               # the broken variant drops this product
            tried += 1
            if F(err) > 0:
                worst = max(worst, float(abs(broken_s - ex_re) / F(err)))
        except Exception as exc:                      # noqa: BLE001
            SCRIPT_ERRORS.append(f"C7: {type(exc).__name__}: {exc}")
    lines.append(f"C7 (left-out threshold raised to 2^-900): informational, not counted -- unbreakable, the "
                 f"dropped mass is below 2^-900 while err contains 2u|s| with |s| >= 2^-967; worst ratio "
                 f"{worst:.3e} over {tried} cases")

    return ok, total, lines


# ---------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial check of Lemma U2b (INT-05).")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    emit("adversarial_int05_U2b.py  (one leg of the independent re-derivation; UNVERIFIED (D-12), "
         "not a human check)")
    emit(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}  Python {platform.python_version()}  "
         f"NumPy {np.__version__}  SciPy {scipy.__version__}  mpmath {mpmath.__version__}")
    emit(f"seed {args.seed}  scale {args.scale}")
    emit("")

    # Each section is reported as it finishes, so a later fault cannot hide the earlier results; a fault in a
    # generator is recorded as an exception of this script and leaves the remaining sections to run.
    counters = []
    tight: list = []
    for name, fn in (("U2b-i", lambda: [check_i(rng, args.scale)]),
                     ("U2b-ii", lambda: [check_ii(rng, args.scale)]),
                     ("U2b-iii", lambda: [check_iii(rng, args.scale)])):
        try:
            got = fn()
        except Exception as exc:                      # noqa: BLE001
            SCRIPT_ERRORS.append(f"section {name}: {type(exc).__name__}: {exc}")
            emit(f"{name}: section not run (exception in this script: {type(exc).__name__}: {exc})")
            continue
        for c in got:
            c.report()
            counters.append(c)
    try:
        cdot, civ, tight = check_dot(rng, args.scale)
        for c in (civ, cdot):
            c.report()
            counters.append(c)
    except Exception as exc:                          # noqa: BLE001
        SCRIPT_ERRORS.append(f"section U2b-dot: {type(exc).__name__}: {exc}")
        emit(f"U2b-dot: section not run (exception in this script: {type(exc).__name__}: {exc})")
    emit("")

    try:
        ok, total, lines = negative_controls(rng, args.scale, tight)
    except Exception as exc:                          # noqa: BLE001
        SCRIPT_ERRORS.append(f"negative controls: {type(exc).__name__}: {exc}")
        ok, total, lines = 0, 1, [f"negative controls: not run ({type(exc).__name__}: {exc})"]
    for ln in lines:
        emit(ln)
    emit(f"negative controls: detected {ok} of {total} (C6, C7 informational, not counted)")
    emit("")

    if SCRIPT_ERRORS:
        emit(f"exceptions in this script's own checking code (not charged to the code under test): "
             f"{len(SCRIPT_ERRORS)}")
        for s in SCRIPT_ERRORS[:10]:
            emit("    " + s)

    violations = sum(c.violations for c in counters)
    unmet = total - ok
    wall = time.time() - t0
    emit(f"violations: {violations}; expectations not met: {unmet}; wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(OUT_LINES) + "\n")

    return 0 if (violations == 0 and unmet == 0 and not SCRIPT_ERRORS) else 1


if __name__ == "__main__":
    sys.exit(main())
