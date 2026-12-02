#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""adversarial_c12_labels.py

Independent adversarial check (project rule D-12, the independent re-derivation) of Lemma L, Lemma D and Corollary
C12 of docs/proofs/c12_labels.md (the C-12 label bound, evaluated upward, and the checks of the approximate-symmetry
labels). Written on 2026-12-02 from the header, 'Context' and section 1 ('Statement') of that document and the code
of branch fix/c12-labels at d7f445c, before the original proof (sections 2 to 6), its verify script, its run record
and its tests were read. Independent derivation: docs/proofs/independent/c12_labels.md.
Changed after it was written, for the code that followed: at 97ded85 an infinite bound counts as no violation in
the subnormal section and the wrapper of labels_hook passes underflow_check; later the records section expects
INCONCLUSIVE for the two records with an infinite bound, and the call-site section reads J with exact ends.
UNVERIFIED (D-12): this script is one leg of D-12 (an independent re-derivation); it is not a human check.

Code under test (this repository): certify_ed.fp (lower_float, upper_float), certify_ed.davis_kahan
(symmetry_label_bound, approximate_symmetry_label, labels_hook through certify_ed.certify).

What is exact. Every pass/fail decision on Lemma L and Lemma D compares rational numbers (fractions.Fraction, the
exact value of every argument: binary64 values via as_integer_ratio, Decimals via Fraction, integers as integers).
The conclusion of Corollary C12 (every computed label within the bound of an eigenvalue of S) is decided exactly as
well: the eigenvalues of S are integers (S = W diag(labels) W^H with W the identity, a Sylvester-Hadamard matrix
/ sqrt(n) or a Fourier matrix / sqrt(n), whose entries make S exactly binary64), or +-c' in the tight case. The
hypotheses of the corollary that involve the operator A (s >= ||Qhat Qhat^H - P||_2, eta >= ||X^H X - I||_2,
c >= ||[A, S]||_2) are evaluated with mpmath at 60 significant digits and passed to the code with a relative margin
of 1e-12, far above the mpmath error. In the call-site check (section 7) the spectrum of the 6-site rings comes
from mpmath at 40 digits; a comparison closer than 1e-30 (relative) is counted as undecided, not as a pass. Ratios
in units of u are floats evaluated from exact rationals and are not pass/fail.

Usage: python docs/proofs/independent/adversarial_c12_labels.py [--scale 1.0] [--seed N] [--out FILE] [--quick]
(--quick: reduced spot check without the call-site section, for the floor stacks.)
"""
import argparse
import decimal
import math
import numbers
import os
import platform
import sys
import time
import warnings
from collections import Counter
from decimal import Decimal
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import mpmath as mp                                    # noqa: E402
import scipy                                           # noqa: E402
import scipy.sparse as sp                              # noqa: E402

import certify_ed                                      # noqa: E402
import certify_ed.davis_kahan as dk                    # noqa: E402
import certify_ed.fp as fp                             # noqa: E402
from certify_ed.eigenspace import EigenspaceCertificate  # noqa: E402

INF = math.inf
NAN = math.nan
OMEGA = sys.float_info.max
OMF = F(OMEGA)
TMIN = 5e-324
TF = F(1, 2 ** 1074)
U = 2.0 ** -53
UF = F(1, 2 ** 53)
TIE = 2 ** 1024 - 2 ** 970          # round to nearest sends |z| >= TIE to inf
ALL_TRAPS = [decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow, decimal.Underflow, decimal.Inexact,
             decimal.Rounded, decimal.Subnormal, decimal.Clamped, decimal.FloatOperation]
TRAP_CTX = decimal.Context(prec=1, Emax=1, Emin=-1, traps=ALL_TRAPS)

LINES = []


def P(s=""):
    print(s, flush=True)
    LINES.append(s)


def show(C, width=100):
    for k in sorted(C):
        P("  %-*s %d" % (width, k, C[k]))


# ----------------------------------------------------------------------------------------------------------------
# exact helpers (written for this check; no code of certify_ed is used for the ground truth)
# ----------------------------------------------------------------------------------------------------------------
def _ge_pow2(p, q, e):
    """p/q >= 2^e for positive integers p, q"""
    return p >= (q << e) if e >= 0 else (p << -e) >= q


def _pos_grid(r, upward):
    """(m, k): m 2^k is the greatest (upward False) or least (upward True) binary64 grid value <= r (>= r), 0 < r <=
    Omega; the grid spacing is 2^max(e - 52, -1074) for 2^e <= r < 2^(e + 1)"""
    p, q = r.numerator, r.denominator
    e = p.bit_length() - q.bit_length()
    if not _ge_pow2(p, q, e):
        e -= 1
    k = max(e - 52, -1074)
    num, den = (p, q << k) if k >= 0 else (p << -k, q)
    m = num // den
    if upward and m * den != num:
        m += 1
    return m, k


def floor64(r):
    """the greatest element of F (binary64 with +-inf) that is <= the rational r"""
    if r == 0:
        return 0.0
    if r < 0:
        return -ceil64(-r)
    if r >= OMF:
        return OMEGA
    m, k = _pos_grid(r, False)
    return math.ldexp(m, k)


def ceil64(r):
    """the least element of F that is >= the rational r"""
    if r == 0:
        return 0.0
    if r < 0:
        return -floor64(-r)
    if r > OMF:
        return INF
    m, k = _pos_grid(r, True)
    try:
        return math.ldexp(m, k)
    except OverflowError:
        return INF


def classify(x):
    """The value the statement assigns to x: ('R', Fraction) for a real number of the listed types, ('+inf',) and
    ('-inf',) for infinities, ('huge', sign) / ('tiny', sign) for Decimals with |adjusted exponent| > 400 (decided
    from the exponent: beyond Omega, or below 2^-1074), ('refused',) for everything the statement refuses."""
    if isinstance(x, np.ndarray):
        if x.ndim != 0:
            return ("refused",)
        x = x[()]
    if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return ("refused",)
    if isinstance(x, (int, np.integer)):
        return ("R", F(int(x)))
    if isinstance(x, F):
        return ("R", x)
    if isinstance(x, Decimal):
        if x.is_nan():
            return ("refused",)
        if x.is_infinite():
            return ("-inf",) if x.is_signed() else ("+inf",)
        if x.is_zero():
            return ("R", F(0))
        a = x.adjusted()
        if a > 400:
            return ("huge", -1 if x.is_signed() else 1)
        if a < -400:
            return ("tiny", -1 if x.is_signed() else 1)
        return ("R", F(x))
    if isinstance(x, (float, np.floating)):
        if x != x:
            return ("refused",)
        if x == INF or x == -INF:
            return ("+inf",) if x > 0 else ("-inf",)
        if isinstance(x, np.longdouble) and np.finfo(np.longdouble).nmant > 52:
            p, q = x.as_integer_ratio()
            return ("R", F(int(p), int(q)))
        return ("R", F(float(x)))
    return ("refused",)


def expect_lower(c):
    t = c[0]
    if t == "refused":
        return -INF, False
    if t == "+inf":
        return INF, True
    if t == "-inf":
        return -INF, True
    if t == "huge":
        return (OMEGA, True) if c[1] > 0 else (-INF, True)
    if t == "tiny":
        return (0.0, True) if c[1] > 0 else (-TMIN, True)
    return floor64(c[1]), True


def expect_upper(c):
    t = c[0]
    if t == "refused":
        return INF, False
    if t == "+inf":
        return INF, True
    if t == "-inf":
        return -INF, True
    if t == "huge":
        return (INF, True) if c[1] > 0 else (-OMEGA, True)
    if t == "tiny":
        return (TMIN, True) if c[1] > 0 else (-0.0, True)
    return ceil64(c[1]), True


def same(a, b):
    a, b = float(a), float(b)
    return a == b or (a != a and b != b)


def ulp_at(b):
    """spacing of F above |b| (b finite binary64)"""
    b = abs(float(b))
    return F(float(np.nextafter(b, INF))) - F(b) if b < OMEGA else F(2 ** 971)


def rand_float(rng, lo_exp=-1074, hi_exp=1023):
    """a random finite binary64 number with a log-uniform exponent in [lo_exp, hi_exp] and a random sign"""
    e = int(rng.integers(lo_exp, hi_exp + 1))
    m = float(rng.uniform(1.0, 2.0))
    v = math.ldexp(m, e) if e >= -1022 else math.ldexp(float(rng.integers(1, 2 ** 52)), -1074) * 2.0 ** (e + 1022)
    if not math.isfinite(v) or v == 0.0:
        v = math.ldexp(1.0, max(min(e, 1023), -1074))
    return v if rng.random() < 0.5 else -v


def random_bit_floats(rng, n):
    raw = rng.integers(0, 2 ** 63, size=n, dtype=np.int64).astype(np.uint64)
    sign = rng.integers(0, 2, size=n).astype(np.uint64) << np.uint64(63)
    vals = (raw | sign).view(np.float64)
    return [float(v) for v in vals if np.isfinite(v)]


# ----------------------------------------------------------------------------------------------------------------
# 1. Lemma L (and Lemma C, on which it is built, on the same inputs)
# ----------------------------------------------------------------------------------------------------------------
def l_inputs(rng, scale):
    """(set, x) pairs; the sets are reported separately"""
    N = max(int(20000 * scale), 60)
    out = []
    spec_f = [0.0, -0.0, TMIN, -TMIN, OMEGA, -OMEGA, 2.0 ** -1022, -(2.0 ** -1022), 2.0 ** -1022 - TMIN, 1.0, -1.0,
              0.1, -0.1, 2.0 ** 53, 2.0 ** 1023, 1.0 - U]
    out += [("float: special values", v) for v in spec_f]
    out += [("float: random bit patterns", v) for v in random_bit_floats(rng, N)]
    out += [("float: nan, +-inf (outside 'real')", v) for v in (NAN, INF, -INF)]
    # Python integers
    ints = [0, 1, -1, 2 ** 53 - 1, 2 ** 53, 2 ** 53 + 1, 2 ** 53 + 3, int(OMEGA), int(OMEGA) + 1, int(OMEGA) + 2 ** 969,
            int(OMEGA) + 2 ** 970 - 1, TIE - 1, TIE, TIE + 1, 2 ** 1024 - 1, 2 ** 1024, 2 ** 1024 + 1, 10 ** 400]
    ints += [-v for v in ints]
    for _ in range(N):
        b = int(rng.integers(1, 1101))
        v = int(rng.integers(0, 2 ** 62)) << max(b - 62, 0) | int(rng.integers(0, 2 ** 31))
        v = v >> max(v.bit_length() - b, 0)
        ints.append(v if rng.random() < 0.5 else -v)
    out += [("int: random and edges near 2^53, Omega, the overflow tie", v) for v in ints]
    # Fractions near binary64 values: exact midpoints, quarter and third ulps, tiny offsets
    fr = []
    for _ in range(N):
        b = rand_float(rng)
        h = ulp_at(b)
        sgn = 1 if rng.random() < 0.5 else -1
        kind = int(rng.integers(0, 6))
        off = [h / 2, h / 4, h / 3, F(1, 2 ** 1200), h * (1 - F(1, 2 ** 60)) / 2, h * (1 + F(1, 2 ** 60)) / 2][kind]
        fr.append(F(b) + sgn * off)
    for k in range(0, 40):
        fr += [TF / 2, TF * k + TF / 2, TF * k + TF / 3, TF / 2 - F(1, 2 ** 1200), TF / 2 + F(1, 2 ** 1200)]
    fr += [OMF + F(2 ** 970), OMF + F(2 ** 970) - F(1, 3), OMF + F(2 ** 970) + F(1, 3), OMF + F(1, 7),
           F(10 ** 400, 3), F(1, 10 ** 400), F(2 ** 53 + 1, 1), F(1, 3), F(2, 3)]
    for _ in range(N // 4):
        p = int(rng.integers(1, 2 ** 62)) << int(rng.integers(0, 600))
        q = int(rng.integers(1, 2 ** 62)) << int(rng.integers(0, 600))
        fr.append(F(p, q))
    fr += [-v for v in fr[: len(fr) // 2]]
    out += [("Fraction: near binary64 values, the subnormal grid, Omega", v) for v in fr]
    # Decimals
    ds = []
    for _ in range(N):
        digits = "".join(str(int(d)) for d in rng.integers(0, 10, size=int(rng.integers(1, 41))))
        e = int(rng.integers(-360, 331))
        ds.append(Decimal(("-" if rng.random() < 0.5 else "") + digits.lstrip("0") + "E" + str(e))
                  if digits.strip("0") else Decimal(0))
    for a in list(range(-327, -320)) + list(range(305, 311)):
        for _ in range(20):
            digits = "".join(str(int(d)) for d in rng.integers(0, 10, size=int(rng.integers(1, 30))))
            digits = str(int(rng.integers(1, 10))) + digits
            ds.append(Decimal(("-" if rng.random() < 0.5 else "") + digits[0] + "." + digits[1:] + "E" + str(a)))
    for _ in range(N // 4):
        b = rand_float(rng)
        db = Decimal(b)                                     # exact
        ds.append(db)
        with decimal.localcontext(decimal.Context(prec=2000)):
            ds.append(db + Decimal(ulp_at(b).numerator) / Decimal(ulp_at(b).denominator) / 2)   # exact midpoint
    with decimal.localcontext(decimal.Context(prec=2000)):
        half_t = Decimal(2) ** -1075                        # exact (5^1075 / 10^1075)
    ds += [half_t, -half_t, Decimal("1E-324"), Decimal("9.9E-325"), Decimal("4.9406564584124654E-324"),
           Decimal("1E+999999999"), Decimal("-1E+999999999"), Decimal("1E-999999999"), Decimal("-1E-999999999"),
           Decimal("1E+999999999999999999"), Decimal("-1E-999999999999999999"), Decimal("0E+500"),
           Decimal("-0E-500"), Decimal("-0"), Decimal("1.7976931348623157E+308"), Decimal("1.7976931348623159E+308"),
           Decimal("Infinity"), Decimal("-Infinity"), Decimal("NaN"), Decimal("-NaN"), Decimal("sNaN")]
    out += [("Decimal: random, adjusted exponents -327..-321 and 305..310, huge exponents", v) for v in ds]
    # NumPy integers and floats, 0-d arrays
    ni = []
    for t in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
        info = np.iinfo(t)
        ni += [t(info.min), t(info.max), t(0), t(1)]
        if info.min < 0:
            ni.append(t(-1))
        ni += [t(int(v)) for v in rng.integers(info.min, int(info.max) + 1 if info.max < 2 ** 63 else 2 ** 63,
                                               size=40, dtype=np.int64 if info.max < 2 ** 63 else np.uint64)]
    ni += [np.int64(2 ** 53 + 1), np.int64(-(2 ** 53) - 1), np.uint64(2 ** 64 - 2 ** 11 - 1)]
    out += [("NumPy integer: every type, extremes", v) for v in ni]
    nf = []
    for t in (np.float16, np.float32, np.float64, np.longdouble):
        fi = np.finfo(t)
        nf += [t(0), t(-0.0), t(fi.max), t(-fi.max), t(fi.tiny), t(-fi.tiny), t(0.1)]
        nf += [t(fi.tiny) * t(2) ** -3]
        nf += [t(v) for v in random_bit_floats(rng, 60)]
    nf += [np.float32(NAN), np.float16(INF), np.float64(-INF)]
    out += [("NumPy float: float16, float32, float64, longdouble", v) for v in nf if True]
    zd = [np.array(v) for v in (0.1, -3, np.float32(0.3), np.uint64(2 ** 64 - 1))]
    zd += [np.array(F(1, 3), dtype=object), np.array(Decimal("0.1"), dtype=object), np.array(NAN)]
    out += [("0-d array", v) for v in zd]
    refused = [True, False, np.bool_(True), np.timedelta64(1, "s"), np.datetime64("2026-12-02"), "1.0", b"1", 1j,
               complex(1, 0), np.complex128(1), None, [1.0], np.array([1.0]), np.array(np.timedelta64(1, "s")),
               object(), np.array(True), np.array("1.0")]
    out += [("refused types", v) for v in refused]
    return out


def run_lemma_l(rng, scale):
    C = Counter()
    EX = {}
    inputs = l_inputs(rng, scale)
    for name, x in inputs:
        cls = classify(x)
        el, eu = expect_lower(cls), expect_upper(cls)
        try:
            gl = fp.lower_float(x)
            gu = fp.upper_float(x)
        except Exception as e:                           # noqa: BLE001
            C["L viol: exception"] += 1
            EX.setdefault("exception", (name, repr(x)[:60], type(e).__name__))
            continue
        C["L checked: " + name] += 1
        okl = (gl[1] is el[1]) and same(gl[0], el[0])
        oku = (gu[1] is eu[1]) and same(gu[0], eu[0])
        if not okl:
            C["L viol: lower_float differs from the greatest element of F <= x"] += 1
            EX.setdefault("lower", (name, repr(x)[:80], gl, el))
        if not oku:
            C["C viol: upper_float differs from the least element of F >= x"] += 1
            EX.setdefault("upper", (name, repr(x)[:80], gu, eu))
        if okl and gl[0] == 0 and el[0] == 0 and math.copysign(1, gl[0]) != math.copysign(1, el[0]):
            C["L observation: sign of a zero result differs (values equal)"] += 1
        if cls[0] in ("+inf", "-inf"):
            C["L observation: +-inf input (outside 'real'), returned (x, True)"] += int(okl)
        if cls[0] == "R" and math.isfinite(gl[0]) and F(float(gl[0])) == cls[1]:
            C["L: inputs that are binary64 numbers (f = x)"] += 1
    # the same Decimals under a context that traps every signal (prec 1, Emax 1, Emin -1)
    decs = [x for name, x in inputs if isinstance(x, Decimal)]
    for x in decs:
        ref = (fp.lower_float(x), fp.upper_float(x))
        try:
            with decimal.localcontext(TRAP_CTX):
                got = (fp.lower_float(x), fp.upper_float(x))
        except Exception as e:                           # noqa: BLE001
            C["L viol: exception under a trapping Decimal context"] += 1
            EX.setdefault("trap", (repr(x)[:60], type(e).__name__))
            continue
        C["L checked: Decimal under a context trapping every signal"] += 1
        if not (same(ref[0][0], got[0][0]) and ref[0][1] is got[0][1] and same(ref[1][0], got[1][0])):
            C["L viol: result differs under the trapping context"] += 1
    # third-party numbers.Real: mpmath mpf (the statement says 'any other object' is refused)
    mpv = [mp.mpf("0.1"), mp.mpf("1e-400"), mp.mpf("-1e-400"), mp.mpf("1e400"), mp.mpf("-1e400"), mp.mpf(1) / 3,
           mp.mpf(2) ** -1075, mp.nan, mp.inf]
    with mp.workdps(60):
        mpv += [mp.mpf(1) / 3, mp.mpf(10) ** -330 * 7]
    for x in mpv:
        f, ok = fp.lower_float(x)
        C["mpf observation: numbers.Real registered: %s" % isinstance(x, numbers.Real)] += 1
        if x != x:
            C["mpf observation: nan refused"] += int(not ok)
            continue
        if ok:
            C["mpf observation: accepted (not refused as 'any other object')"] += 1
            if mp.isinf(x):
                continue
            sg, m, e, _bc = x._mpf_                         # exact (sign, mantissa, exponent; no rounding)
            exact = (-1 if sg else 1) * F(int(m)) * (F(2) ** int(e))
            eq = same(f, floor64(exact))
            C["mpf observation: accepted and equal to the greatest element of F <= x"] += int(eq)
            if not eq:
                EX.setdefault("mpf differs", (mp.nstr(x, 20), f, floor64(exact)))
    return C, EX


# ----------------------------------------------------------------------------------------------------------------
# 2. Lemma D
# ----------------------------------------------------------------------------------------------------------------
def gamma_exact(m):
    mu = F(m, 2 ** 53)
    return mu / (1 - mu)


def D_exact(s, eta, S, Sr, c, w, gam0, g, n, wS, cplx):
    G = 2 * gamma_exact(wS + n + 8) if cplx else gamma_exact(wS + n + 4)
    return ((2 * s + 2 * s * s + eta) * S + G * Sr * (1 + eta) * g * (1 + 4 * UF) + 10 * g * g * UF * Sr * (1 + eta)
            + (c + S * w / 2) / gam0)


def as_type(rng, v, allow=("float", "frac", "dec", "f32", "0d", "int"), nonbinary=0.5):
    """the real number v (a binary64 value) given as a random type; Fractions and Decimals are moved off the binary64
    grid with probability nonbinary"""
    t = allow[int(rng.integers(0, len(allow)))]
    v = float(v)
    if t == "float" or not math.isfinite(v):
        return v
    if t == "frac":
        x = F(v)
        if rng.random() < nonbinary:
            x += (1 if rng.random() < 0.5 else -1) * ulp_at(v) * F(int(rng.integers(1, 2 ** 20)), 2 ** 21)
        return x
    if t == "dec":
        if rng.random() < nonbinary:
            return Decimal(repr(v))
        return Decimal(v)
    if t == "f32":
        with np.errstate(over="ignore", under="ignore"):
            return np.float32(v)
    if t == "0d":
        return np.array(v)
    if t == "int" and abs(v) < 2.0 ** 62:
        return int(round(v)) if rng.random() < 0.5 else np.int64(int(round(v)))
    return v


def d_case(rng, kind):
    """one argument set (dict) of symmetry_label_bound for the set 'kind'"""
    g = int(rng.integers(1, 5))
    n = int(rng.integers(1, 200))
    w = int(rng.integers(1, 200))
    cplx = bool(rng.integers(0, 2))
    a = dict(g=g, n=n, w=w, cplx=cplx, Sr=None)

    def lu(lo, hi):
        return float(2.0 ** rng.uniform(lo, hi))

    if kind == "typical":
        a.update(s=lu(-60, 0), eta=float(rng.uniform(0, 0.5)) * (rng.random() < 0.9), S=lu(-10, 10), c=lu(-60, 5),
                 JL=float(rng.uniform(-10, 10)))
        a["JU"] = a["JL"] + lu(-50, 0) * (rng.random() < 0.9)
        a["sep"] = float(rng.uniform(-0.4, 10)) * (a["JU"] - a["JL"]) if rng.random() < 0.3 else lu(-20, 4)
        if rng.random() < 0.3:
            a["Sr"] = a["S"] * float(rng.uniform(1, 4))
    elif kind == "subnormal":
        a.update(s=lu(-1074, -1000), eta=lu(-1074, -1000), S=lu(-1074, -1000), c=lu(-1074, -1000),
                 JL=float(rng.uniform(-1, 1)) * lu(-1074, -1000))
        a["JU"] = a["JL"] + lu(-1074, -1000)
        a["sep"] = lu(-1074, -1000)
        if rng.random() < 0.5:
            a["Sr"] = lu(-1074, -1000)
        if rng.random() < 0.3:
            a["S"] = lu(-10, 10)
    elif kind == "overflow":
        a.update(s=lu(400, 1023) if rng.random() < 0.5 else lu(-60, 0), eta=float(rng.uniform(0, 0.9)),
                 S=lu(900, 1023) if rng.random() < 0.6 else 0.0, c=lu(900, 1023), JL=-lu(900, 1023))
        a["JU"] = lu(900, 1023) if rng.random() < 0.5 else a["JL"] + lu(-10, 10)
        a["sep"] = lu(900, 1023) if rng.random() < 0.5 else lu(-10, 10)
        if rng.random() < 0.3:
            a["JU"] = OMF + F(2 ** 969) * int(rng.integers(1, 4))             # beyond Omega (a Fraction)
        if rng.random() < 0.3:
            a["JL"] = -OMF - F(2 ** 971)
    elif kind == "eta near 1":
        k = int(2 ** rng.uniform(0, 30))
        cand = [1.0 - k * U, float(np.nextafter(1.0, 0.0)), F(2 ** 54 - 1, 2 ** 54), 1 - F(1, 2 ** 60),
                1 - F(3, 2 ** 55), Decimal("0.99999999999999999999"), 1 - F(1, 2 ** 53), 1.0, 1 + F(1, 2 ** 70),
                F(1), Decimal("1.000")]
        a.update(s=lu(-60, -1), eta=cand[int(rng.integers(0, len(cand)))], S=lu(-5, 5), c=lu(-60, 0), JL=0.0,
                 JU=lu(-40, -1), sep=lu(-3, 3))
    elif kind == "J width 0":
        base = rand_float(rng, -60, 60)
        t = int(rng.integers(0, 3))
        J = base if t == 0 else (F(base) + ulp_at(base) / 3 if t == 1 else Decimal(repr(base) + "1"))
        a.update(s=lu(-60, -1), eta=float(rng.uniform(0, 0.5)), S=lu(-5, 5), c=lu(-60, 0), JL=J, JU=J,
                 sep=lu(-60, 3) if rng.random() < 0.8 else 2 * TMIN)
    elif kind == "J far from 0, non-binary64":
        base = float(2.0 ** rng.uniform(20, 60)) * (1 if rng.random() < 0.5 else -1)
        wd = F(float(2.0 ** rng.uniform(-30, 0)))
        JL = F(base) + ulp_at(base) * F(int(rng.integers(1, 2 ** 20)), 2 ** 21)
        a.update(s=lu(-60, -10), eta=lu(-60, -10), S=lu(-3, 3), c=lu(-30, 0), JL=JL, JU=JL + wd + ulp_at(base) / 7,
                 sep=lu(-30, 0))
    elif kind == "sep near 0 and negative":
        wd = float(2.0 ** rng.uniform(-60, 0))
        JL = float(rng.uniform(-2, 2))
        JU = float(fp.add_up(JL, wd))
        w_ex = F(JU) - F(JL)
        t = int(rng.integers(0, 7))
        sep = [F(0), TF, -TF, -w_ex / 2 + F(1, 2 ** int(rng.integers(60, 1100))), -w_ex / 2,
               -w_ex / 2 - F(1, 2 ** int(rng.integers(60, 1100))), F(1, 3 * 2 ** int(rng.integers(0, 1070)))][t]
        a.update(s=lu(-60, -1), eta=lu(-60, -1), S=lu(-5, 5), c=lu(-60, 0), JL=JL, JU=JU, sep=sep)
    elif kind == "negative arguments":
        neg = [-0.0, -TMIN, -1.0, F(-1, 10 ** 400), Decimal("-1E-400"), Decimal("-0"), np.int64(-1), F(-1, 3),
               np.float32(-1e-45), -F(1, 2 ** 1100)]
        a.update(s=lu(-60, -1), eta=lu(-60, -1), S=lu(-5, 5), c=lu(-60, 0), JL=0.0, JU=1.0, sep=1.0)
        key = ["s", "eta", "S", "Sr", "c"][int(rng.integers(0, 5))]
        a[key] = neg[int(rng.integers(0, len(neg)))]
    elif kind == "NumPy integer extremes":
        a.update(s=np.uint8(0), eta=np.int8(0), S=np.uint64(2 ** 64 - 1), c=np.int64(2 ** 63 - 1),
                 JL=np.int64(-2 ** 63), JU=np.uint64(2 ** 64 - 1), sep=np.int64(-2 ** 62) if rng.random() < 0.5 else
                 np.uint32(2 ** 32 - 1))
        if rng.random() < 0.5:
            a.update(S=np.int16(-1) if rng.random() < 0.2 else np.uint16(7), JL=np.int32(-5), JU=np.int32(5),
                     sep=np.int8(1), c=np.uint64(1), s=np.int64(0), eta=np.uint64(0))
    elif kind == "Decimal huge exponents":
        big = [Decimal("1E+999999999"), Decimal("-1E+999999999"), Decimal("1E-999999999"), Decimal("-1E-999999999")]
        a.update(s=Decimal("1E-20"), eta=Decimal("0.25"), S=Decimal("2"), c=Decimal("1E-10"), JL=Decimal("-1"),
                 JU=Decimal("1"), sep=Decimal("0.5"))
        key = ["s", "S", "c", "JL", "JU", "sep", "Sr"][int(rng.integers(0, 7))]
        a[key] = big[int(rng.integers(0, 4))]
    elif kind == "integer parameters at the limits":
        a.update(s=lu(-60, -1), eta=lu(-60, -1), S=lu(-5, 5), c=lu(-60, 0), JL=0.0, JU=lu(-40, 0), sep=lu(-5, 2))
        top = 2 ** 52 - 9                                            # (w_S + n + 8) u < 1/2 at its largest
        nn = int(rng.integers(1, top))
        a.update(g=int(rng.choice([1, 2 ** 24 - 1, int(rng.integers(1, 2 ** 24))])), n=nn, w=top - nn,
                 cplx=bool(rng.integers(0, 2)))
    elif kind == "refused types":
        bad = [NAN, "1.0", True, 1j, None, np.timedelta64(1, "s"), Decimal("NaN"), np.float64(NAN), np.array([1.0])]
        a.update(s=lu(-60, -1), eta=lu(-60, -1), S=lu(-5, 5), c=lu(-60, 0), JL=0.0, JU=1.0, sep=1.0)
        key = ["s", "eta", "S", "Sr", "c", "JL", "JU", "sep"][int(rng.integers(0, 8))]
        a[key] = bad[int(rng.integers(0, len(bad)))]
    elif kind == "infinite arguments (outside 'real')":
        a.update(s=lu(-60, -1), eta=lu(-60, -1), S=lu(-5, 5), c=lu(-60, 0), JL=0.0, JU=1.0, sep=1.0)
        key = ["s", "S", "Sr", "c", "JL", "JU", "sep"][int(rng.integers(0, 7))]
        val = [INF, Decimal("Infinity")][int(rng.integers(0, 2))]
        a[key] = (-val if key == "JL" else val)
    # random types for the real arguments of the sets where the type is not the point of the set
    if kind in ("typical", "subnormal", "overflow", "sep near 0 and negative", "integer parameters at the limits"):
        for k in ("s", "eta", "S", "c", "JL", "JU", "sep", "Sr"):
            if a.get(k) is not None and isinstance(a[k], float) and rng.random() < 0.5:
                a[k] = as_type(rng, a[k])
    return a


D_KINDS = ["typical", "subnormal", "overflow", "eta near 1", "J width 0", "J far from 0, non-binary64",
           "sep near 0 and negative", "negative arguments", "NumPy integer extremes", "Decimal huge exponents",
           "integer parameters at the limits", "refused types", "infinite arguments (outside 'real')"]


def call_d(a, fn=None, trap=False):
    fn = fn or dk.symmetry_label_bound
    if trap:
        with decimal.localcontext(TRAP_CTX):
            return fn(a["s"], a["eta"], a["S"], a["c"], a["JL"], a["JU"], a["sep"], a["g"], a["n"], a["w"], a["cplx"],
                      S_round=a["Sr"])
    return fn(a["s"], a["eta"], a["S"], a["c"], a["JL"], a["JU"], a["sep"], a["g"], a["n"], a["w"], a["cplx"],
              S_round=a["Sr"])


def d_expect(a):
    """What the statement of Lemma D says, from the exact values: ('invalid', why) | ('valid', exact dict) |
    ('outside', why) for arguments outside the hypotheses (infinite, J_L > J_U, Decimal beyond 10^400)."""
    cl = {k: classify(a[k]) for k in ("s", "eta", "S", "c", "JL", "JU", "sep")}
    cl["Sr"] = cl["S"] if a["Sr"] is None else classify(a["Sr"])
    if any(v[0] == "refused" for v in cl.values()):
        return "invalid", "a conversion fails"
    for k in ("s", "eta", "S", "Sr", "c"):
        v = cl[k]
        if (v[0] == "R" and v[1] < 0) or v[0] == "-inf" or (v[0] in ("huge", "tiny") and v[1] < 0):
            return "invalid", "negative"
    e = cl["eta"]
    if e[0] != "R" or not (0 <= e[1] < 1):
        return "invalid", "eta outside [0, 1)"
    if any(v[0] != "R" for v in cl.values()):
        return "outside", "an infinite or huge argument"
    ex = {k: v[1] for k, v in cl.items()}
    if ex["JL"] > ex["JU"]:
        return "outside", "J_L > J_U"
    lo, hi = expect_lower(cl["JL"])[0], expect_upper(cl["JU"])[0]
    if lo > hi:
        return "invalid", "converted J_L above converted J_U"
    return "valid", ex


def run_lemma_d(rng, scale):
    C = Counter()
    EX = {}
    sharp = []
    per = max(int(1500 * scale), 8)
    cases = []
    for kind in D_KINDS:
        m = per * (6 if kind == "typical" else 2 if kind in ("subnormal", "overflow", "sep near 0 and negative",
                                                               "J far from 0, non-binary64") else 1)
        cases += [(kind, d_case(rng, kind)) for _ in range(m)]
    for kind, a in cases:
        trap = kind == "Decimal huge exponents" or (kind == "typical" and rng.random() < 0.1)
        try:
            t = call_d(a, trap=trap)
        except Exception as e:                           # noqa: BLE001
            C["D viol: exception"] += 1
            EX.setdefault("exception", (kind, type(e).__name__, str(e)[:80]))
            continue
        C["D calls: " + kind] += 1
        exp, info = d_expect(a)
        b = t["bound"]
        if b != b:
            C["D viol: bound is nan"] += 1
        if exp == "invalid":
            C["D invalid (statement): " + info] += 1
            if t["valid"] or b != INF:
                C["D viol: statement says invalid, code valid or bound finite"] += 1
                EX.setdefault("invalid", (kind, info, t))
            continue
        if exp == "outside":
            C["D outside the hypotheses: " + info] += 1
            if t["valid"] and math.isfinite(b):
                C["D observation: finite bound with an argument outside the hypotheses (" + info + ")"] += 1
            continue
        ex = info
        if not t["valid"]:
            # the statement says valid; find out why the code refused
            if ex["eta"] < 1 and ceil64(ex["eta"]) >= 1.0:
                C["D FINDING: statement says valid, code refuses (eta in (pred(1), 1) rounds up to 1)"] += 1
                EX.setdefault("eta rounds to 1", (repr(a["eta"])[:40], t["valid"]))
            else:
                C["D viol: statement says valid, code refuses"] += 1
                EX.setdefault("valid refused", (kind, {k: repr(v)[:30] for k, v in a.items()}))
            if b != INF:
                C["D viol: refused with a finite bound"] += 1
            continue
        C["D exact checks"] += 1
        w = ex["JU"] - ex["JL"]
        gam0 = ex["sep"] + w / 2
        if not (F(t["width"]) >= w if math.isfinite(t["width"]) else t["width"] == INF):
            C["D viol: width < w"] += 1
            EX.setdefault("width", (kind, t["width"], float(w)))
        g0 = t["gamma_0"]
        if not (g0 == -INF or (math.isfinite(g0) and F(g0) <= gam0)):
            C["D viol: gamma_0 > sep + w/2"] += 1
            EX.setdefault("gamma_0", (kind, g0, float(gam0)))
        if not g0 > 0:
            C["D gamma_0 <= 0 (bound must be inf)"] += 1
            if b != INF:
                C["D viol: gamma_0 <= 0 and a finite bound"] += 1
            continue
        if gam0 <= 0:
            C["D viol: gamma_0 > 0 while the exact sep + w/2 <= 0"] += 1
            continue
        if b == INF:
            C["D bound = inf (a term not finite)"] += 1
            continue
        D = D_exact(ex["s"], ex["eta"], ex["S"], ex["Sr"], ex["c"], w, gam0, a["g"], a["n"], a["w"], a["cplx"])
        C["D finite bound compared with D"] += 1
        if F(b) < D:
            C["D viol: bound < D"] += 1
            EX.setdefault("bound<D", (kind, b, float(D)))
        elif D >= F(2) ** -1000:
            sharp.append(float((F(b) / D - 1) / UF))
    # code against a replica written from reading the code (bit identity)
    for kind, a in cases[: max(len(cases) // 3, 50)]:
        try:
            t1, t2 = call_d(a), call_d(a, fn=replica)
        except Exception:                                # noqa: BLE001
            continue
        C["D replica compared"] += 1
        if not all(same(t1[k], t2[k]) for k in ("bound", "gamma_0", "width")) or t1["valid"] != t2["valid"]:
            C["D replica differs (reading of the code)"] += 1
    return C, EX, sharp, cases


def replica(s, eta, S_norm, c, JL, JU, sep, g, n, width, cplx, S_round=None, mode=None):
    """symmetry_label_bound as read from the code (mode None); a mode changes one thing (negative controls)"""
    up_, lo_ = fp.upper_float, fp.lower_float
    if mode == "nearest":
        def up_(x, nonnegative=False):                   # noqa: E306
            try:
                v = float(x)
            except Exception:                            # noqa: BLE001
                return INF, False
            return (v, True) if v == v and not (nonnegative and v < 0) else (INF, False)

        def lo_(x):
            v, ok = up_(x)
            return (v if ok else -INF), ok
    add_up, add_down, mul_up, mul_down = fp.add_up, fp.add_down, fp.mul_up, fp.mul_down
    sub_up, sub_down, div_up, gdu = fp.sub_up, fp.sub_down, fp.div_up, fp.gamma_dot_up
    if mode == "nearest":
        add_up = add_down = np.add
        mul_up = mul_down = np.multiply
        sub_up = sub_down = np.subtract
        div_up = np.divide
        gdu = fp.gamma_dot
    s, ok_s = up_(s, nonnegative=True)
    eta, ok_e = up_(eta, nonnegative=True)
    S_norm, ok_n = up_(S_norm, nonnegative=True)
    S_round, ok_r = (S_norm, True) if S_round is None else up_(S_round, nonnegative=True)
    c, ok_c = up_(c, nonnegative=True)
    JL_dn, ok_l = lo_(JL)
    JL_up, _ = up_(JL)
    JU_dn, _ = lo_(JU)
    JU_up, ok_u = up_(JU)
    sep, ok_p = (up_(sep) if mode == "sep upward" else lo_(sep))
    out = {"bound": INF, "geometric": INF, "rounding": INF, "symmetry": INF, "gamma_0": -INF, "width": INF,
           "valid": False}
    if not (ok_s and ok_e and ok_n and ok_r and ok_c and ok_l and ok_u and ok_p and 0.0 <= eta < 1.0
            and JL_dn <= JU_up):
        return out
    out["valid"] = True
    w_hi = float(sub_up(JU_up, JL_dn))
    w_lo = max(float(sub_down(JU_dn, JL_up)), 0.0)
    w_g = w_hi if mode == "gamma_0 from the upper width" else w_lo
    if mode == "gamma_0 to nearest":
        gamma_0 = float(np.add(sep, np.multiply(w_g, 0.5)))
    else:
        gamma_0 = float(add_down(sep, mul_down(w_g, 0.5)))
    out["gamma_0"], out["width"] = gamma_0, w_hi
    if not gamma_0 > 0.0:
        return out
    one_eta = float(add_up(1.0, eta))
    geom = mul_up(add_up(add_up(2.0 * s, mul_up(2.0 * s, s)), eta), S_norm)
    rnd = mul_up(mul_up(mul_up(mul_up(gdu(width + n + 4, cplx), S_round), one_eta), float(g)), 1.0 + 4 * U)
    rnd = add_up(rnd, mul_up(mul_up(10.0 * g * g * U, S_round), one_eta))
    sym = div_up(add_up(c, mul_up(S_norm, mul_up(w_hi, 0.5))), gamma_0)
    bound = float(add_up(add_up(geom, rnd), sym))
    out.update(geometric=float(geom), rounding=float(rnd), symmetry=float(sym),
               bound=bound if math.isfinite(bound) else INF)
    return out


def old_330(s, eta, S_norm, c, JL, JU, sep, g, n, width, cplx, S_round=None):
    """the evaluation of 3.3.0 (git eb4d215~1, approximate_symmetry_label), as a function of the same arguments: float()
    conversions, three terms under one up() each, the given norm in the rounding term, gamma_0 from the upper width"""
    try:
        s, eta, S_norm, c, sep = float(s), float(eta), float(S_norm), float(c), float(sep)
        JL, JU = float(JL), float(JU)
    except Exception:                                    # noqa: BLE001
        return {"bound": INF, "gamma_0": -INF, "width": INF, "valid": False}
    rnd = fp.gamma_dot(width + n + 4, cplx) * S_norm * (1 + eta) * g * (1 + 4 * U)
    rnd += 10 * g ** 2 * U * S_norm * (1 + eta)
    w = float(np.nextafter(JU - JL, np.inf))
    gamma_0 = float(fp.sub_down(sep, -w / 2))
    if not gamma_0 > 0:
        return {"bound": INF, "gamma_0": gamma_0, "width": w, "valid": True}
    geom = fp.up((2 * s + 2 * s * s + eta) * S_norm)
    sym = fp.up((c + S_norm * w / 2) / gamma_0)
    D = float(fp.add_up(fp.add_up(geom, fp.up(rnd)), sym))
    return {"bound": D if math.isfinite(D) else INF, "gamma_0": gamma_0, "width": w, "valid": True}


# ----------------------------------------------------------------------------------------------------------------
# 3. negative controls for Lemma L and Lemma D (each must be detected)
# ----------------------------------------------------------------------------------------------------------------
def run_negative_controls(rng, scale, d_cases):
    C = Counter()
    # NC-L1: float(x), rounded to nearest, taken as the downward conversion
    # NC-L2: lower_float with the Decimal negated by unary minus (rounds to the context precision, 28 digits)
    for name, x in l_inputs(rng, scale * 0.5):
        cls = classify(x)
        if cls[0] != "R":
            continue
        r = cls[1]
        try:
            f = float(x[()] if isinstance(x, np.ndarray) else x)
        except (OverflowError, TypeError, ValueError):
            continue
        C["NC-L1 checked"] += 1
        if math.isfinite(f) and F(f) > r:
            C["NC-L1 float(x) to nearest above x"] += 1
        if isinstance(x, Decimal):
            C["NC-L2 checked"] += 1
            g, ok = fp.upper_float(-x)
            if not same(-g, floor64(r)):
                C["NC-L2 unary minus on a Decimal: not the greatest element of F <= x"] += 1
    # NC-D1: gamma_0 from the upper width (the 3.3.0 choice); NC-D2: gamma_0 = sep + w_lo/2 rounded to nearest;
    # NC-D3: no outward steps and float() conversions; NC-D4: the 3.3.0 evaluation (git eb4d215~1); OBS: sep
    # converted upward, everything else unchanged (an observation, not a control)
    for kind, a in d_cases:
        exp, ex = d_expect(a)
        if exp != "valid":
            continue
        w = ex["JU"] - ex["JL"]
        gam0 = ex["sep"] + w / 2
        D = None
        for tag, fn in (("NC-D1 gamma_0 from the upper width", lambda *z, **k: replica(*z, mode="gamma_0 from the "
                                                                                          "upper width", **k)),
                        ("NC-D2 gamma_0 to nearest", lambda *z, **k: replica(*z, mode="gamma_0 to nearest", **k)),
                        ("OBS sep converted upward", lambda *z, **k: replica(*z, mode="sep upward", **k)),
                        ("NC-D3 to nearest, no outward steps", lambda *z, **k: replica(*z, mode="nearest", **k)),
                        ("NC-D4 the 3.3.0 evaluation", old_330)):
            try:
                with np.errstate(all="ignore"):
                    t = call_d(a, fn=fn)
            except Exception:                            # noqa: BLE001
                continue
            C[tag + ": checked"] += 1
            g0 = t["gamma_0"]
            if math.isfinite(g0) and g0 > 0 and gam0 > 0 and F(g0) > gam0:
                C[tag + ": gamma_0 > sep + w/2"] += 1
            b = t["bound"]
            if t["valid"] and math.isfinite(b) and gam0 > 0:
                if D is None:
                    D = D_exact(ex["s"], ex["eta"], ex["S"], ex["Sr"], ex["c"], w, gam0, a["g"], a["n"], a["w"],
                                a["cplx"])
                if F(b) < D:
                    C[tag + ": bound < D"] += 1
    return C


# ----------------------------------------------------------------------------------------------------------------
# 4. Corollary C12 end to end: approximate_symmetry_label on constructed cases with exactly known eigenvalues of S
# ----------------------------------------------------------------------------------------------------------------
def hadamard(n):
    H = np.array([[1]], dtype=np.int64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def fourier(n):
    f4 = np.array([[[1, 1j, -1, -1j][(j * k) % 4] for k in range(4)] for j in range(4)], dtype=complex)
    return f4 if n == 4 else np.kron(f4, f4)


def mpm(A):
    A = np.asarray(A)
    if np.iscomplexobj(A):
        return mp.matrix([[mp.mpc(float(v.real), float(v.imag)) for v in row] for row in A])
    return mp.matrix([[mp.mpf(float(v)) for v in row] for row in A])


def mp_absmax_eig(M):
    """max |eigenvalue| of an mp Hermitian matrix"""
    w = mp.eigh(M, eigvals_only=True)
    return max(abs(v) for v in w)


def up_margin(v):
    """a binary64 number above the mp value v with a relative margin 1e-12 (far above the 60-digit error)"""
    x = float(mp.mpf(v) * (1 + mp.mpf(10) ** -12) + mp.mpf(10) ** -50)
    return float(np.nextafter(np.nextafter(x, INF), INF))


def c12_case(rng, kind):
    """(arguments of approximate_symmetry_label, labels (exact eigenvalues of S)) for a constructed case"""
    if kind in ("diagonal S", "Hadamard S"):
        n = int(rng.choice([4, 8, 16])) if kind == "Hadamard S" else int(rng.integers(3, 11))
        W = np.eye(n, dtype=np.int64) if kind == "diagonal S" else hadamard(n)
        cplx = False
    else:
        n = int(rng.choice([4, 16]))
        W = fourier(n)
        cplx = True
    nrm = 1 if kind == "diagonal S" else n
    lab = [int(v) for v in rng.integers(-2, 3, size=n)]
    S = (W * np.array(lab)) @ W.conj().T / nrm                      # exact: integer (Gaussian) entries / 2^k
    if not cplx:
        S = np.real(S).astype(float)
    with mp.workdps(60):
        Wm = mpm(W) / mp.sqrt(nrm)
        R = mp.eye(n)
        for _ in range(int(rng.integers(1, 2 * n))):
            i, j = (int(v) for v in rng.choice(n, size=2, replace=False))
            th = mp.mpf(float(2.0 ** rng.uniform(-22, -1))) if lab[i] != lab[j] else mp.mpf(float(rng.uniform(0, 3)))
            ph = mp.mpf(float(rng.uniform(0, 6.3))) if cplx else mp.mpf(0)
            G = mp.eye(n)
            G[i, i] = mp.cos(th)
            G[j, j] = mp.cos(th)
            G[i, j] = -mp.sin(th) * mp.expj(-ph)
            G[j, i] = mp.sin(th) * mp.expj(ph)
            R = R * G
        V = Wm * R
        g = int(rng.integers(1, min(4, n)))
        a0 = float(rng.uniform(-1, 1))
        split = [0.0] + [float(2.0 ** rng.uniform(-40, -12)) * (rng.random() < 0.6) for _ in range(g - 1)]
        gap = float(rng.uniform(0.2, 2.0))
        a_c = [a0 + sp_ for sp_ in split]
        a_o = [a0 + (1 if rng.random() < 0.5 else -1) * (gap + float(rng.uniform(0, 2))) for _ in range(n - g)]
        a = a_c + a_o
        Am = V * mp.diag([mp.mpf(v) for v in a]) * V.H
        Vc = V[:, 0:g]
        Pm = Vc * Vc.H
        X = np.array([[complex(Vc[i, j]) if cplx else float(mp.re(Vc[i, j])) for j in range(g)] for i in range(n)])
        pert = float(10.0 ** rng.choice([-30, -12, -8, -5, -3]))
        X = X + pert * rng.standard_normal(X.shape) * (rng.random() < 0.7)
        if cplx:
            X = X + 1j * pert * rng.standard_normal(X.shape) * (rng.random() < 0.5)
        X = X * (1 + float(rng.choice([0, 1e-10, -1e-9, 1e-6])) * rng.uniform(-1, 1, size=g))
        Xm = mpm(X)
        Gm = Xm.H * Xm
        eta_x = mp_absmax_eig(Gm - mp.eye(g))
        Pi = Xm * mp.inverse(Gm) * Xm.H
        s_x = mp_absmax_eig(Pi - Pm)
        Sm = mpm(S)
        Cm = Am * Sm - Sm * Am
        c_x = mp_absmax_eig(mp.mpc(0, 1) * Cm)
    s_arg, eta_arg, c_arg = up_margin(s_x), up_margin(eta_x), up_margin(c_x)
    if eta_arg >= 1:
        return None
    # J and sep from the exact spectrum a of A
    rL = [F(0), F(float(2.0 ** rng.uniform(-40, -10))), F(1, 3 * 2 ** int(rng.integers(10, 40)))]
    rU = [F(0), F(float(2.0 ** rng.uniform(-40, -10))), F(1, 7 * 2 ** int(rng.integers(10, 40)))]
    rL, rU = rL[int(rng.integers(0, 3))], rU[int(rng.integers(0, 3))]
    JLx, JUx = min(F(v) for v in a_c) - rL, max(F(v) for v in a_c) + rU
    sepx = min((JLx - F(v)) if F(v) < JLx else (F(v) - JUx) for v in a_o)
    form = int(rng.integers(0, 3))
    if form == 0:                                                   # J as binary64, rounded outward; sep from it
        J = (floor64(JLx), ceil64(JUx))
        sep = floor64(min(F(J[0]) - F(v) if F(v) < F(J[0]) else F(v) - F(J[1]) for v in a_o))
    elif form == 1:                                                 # J and sep as exact Fractions
        J, sep = (JLx, JUx), sepx
    else:                                                           # J as Fractions, sep as an exact Decimal
        J, sep = (JLx, JUx), Decimal(floor64(sepx))
    if rng.random() < 0.2:                                          # a smaller separation is still a valid one
        sep = floor64(F(floor64(sepx)) * F(9, 10))
    ec = EigenspaceCertificate(list(range(g)), [float(v) for v in a_c], sep, 0.0, eta_arg, s_arg, 0.0)
    S_arg = S if rng.random() < 0.5 else sp.csr_matrix(S)
    S_norm = None if rng.random() < 0.6 else (max(abs(v) for v in lab) if rng.random() < 0.5 else 2.5)
    snap = int(rng.integers(0, 3))
    kw = dict(S_norm=S_norm)
    if snap == 0:
        kw["lattice"] = 1.0
    elif snap == 1:
        kw["allowed_values"] = list(range(-3, 4))
    c_pass = c_arg if rng.random() < 0.7 else F(c_arg) if rng.random() < 0.5 else Decimal(c_arg)
    return dict(ec=ec, X=X, S=S_arg, c=c_pass, J=J, kw=kw), sorted(set(lab))


def tight_case(rng, variant):
    """A = diag(0, gamma), S = c' sigma_x (or sigma_y), X = e_0: the deviation of the label 0 from +-c' is c' = c/gamma,
    the bound (a) of Proposition 2 with equality (s = eta = 0, w = 0, gamma_0 = gamma)"""
    cp = float(2.0 ** int(rng.integers(-40, 10))) * float(rng.choice([1, 3, 5, 7]))
    if variant == "fractions":
        gam = F(1, int(rng.choice([3, 7, 11])))
        c = gam * F(cp)
        sep = gam
    else:
        gam = float(2.0 ** int(rng.integers(-30, 30))) * float(rng.choice([1, 3]))
        c = F(gam) * F(cp)                                    # exact product
        c = float(c) if F(float(c)) == c else c
        sep = gam
    if variant == "complex":
        S = np.array([[0, -1j * cp], [1j * cp, 0]])
    else:
        S = np.array([[0.0, cp], [cp, 0.0]])
    X = np.array([[1.0], [0.0]])
    ec = EigenspaceCertificate([0], [0.0], sep, 0.0, 0.0, 0.0, 0.0)
    return dict(ec=ec, X=X, S=S, c=c, J=(0.0, 0.0), kw={}), F(cp)


def dist_to_labels(e, labels):
    e = F(float(e))
    return min(abs(e - F(v)) for v in labels)


def run_corollary(rng, scale):
    C = Counter()
    EX = {}
    tight = []
    kinds = ["diagonal S", "Hadamard S", "Fourier S (complex)"]
    ncase = max(int(60 * scale), 6)
    for kind in kinds:
        for _ in range(ncase):
            made = c12_case(rng, kind)
            if made is None:
                continue
            args, labels = made
            rec = dk.approximate_symmetry_label(args["ec"], args["X"], args["S"], "S", args["c"], args["J"],
                                                **args["kw"])
            st = rec["status"]
            C["C12 cases: " + kind] += 1
            C["C12 status " + st] += 1
            D = rec["bound"]
            if not st.startswith("CERTIFIED") and st != "INCONCLUSIVE":
                C["C12 viol: refused although every argument is valid"] += 1
                EX.setdefault("refused", (kind, st))
                continue
            if not math.isfinite(D):
                C["C12 bound inf"] += 1
                continue
            C["C12 exact label checks"] += len(rec["estimates"])
            dmax = max(dist_to_labels(e, labels) for e in rec["estimates"])
            if dmax > F(D):
                C["C12 viol: a computed label farther than the bound from every eigenvalue of S"] += 1
                EX.setdefault("viol", (kind, float(dmax), D))
            if st == "CERTIFIED":
                for e, v in zip(rec["estimates"], rec["certified_values"]):
                    if not (v in labels and abs(F(float(e)) - F(v)) <= F(D)):
                        C["C12 viol: wrong CERTIFIED value"] += 1
            t = rec["terms"]
            nb = float(fp.add_up(t["geometric"], t["rounding"]))
            if dmax > F(nb):
                C["NC-C2 symmetry term removed: a label farther than geometric + rounding"] += 1
            C["NC-C2 checked"] += 1
    # the tight case of Proposition 2 (a): equality in exact arithmetic
    for variant in ("binary64", "fractions", "complex"):
        for _ in range(max(int(40 * scale), 4)):
            args, cp = tight_case(rng, variant)
            rec = dk.approximate_symmetry_label(args["ec"], args["X"], args["S"], "S", args["c"], args["J"])
            C["C12 tight cases (" + variant + ")"] += 1
            dev = min(abs(F(rec["estimates"][0]) - cp), abs(F(rec["estimates"][0]) + cp))
            if not (math.isfinite(rec["bound"]) and F(rec["bound"]) >= dev):
                C["C12 viol: tight case, bound below the deviation c'"] += 1
                EX.setdefault("tight", (variant, rec["bound"], float(dev)))
            else:
                tight.append(float((F(rec["bound"]) - dev) / dev / UF))
            # NC-C1: c halved; NC-C3: sep doubled (gamma_0 overstated): both make the bound fall below c'
            for tag, c2, sep2 in (("NC-C1 c halved", args["c"] / 2, args["ec"].separation),
                                  ("NC-C3 sep doubled", args["c"], 2 * args["ec"].separation)):
                ec2 = EigenspaceCertificate([0], [0.0], sep2, 0.0, 0.0, 0.0, 0.0)
                r2 = dk.approximate_symmetry_label(ec2, args["X"], args["S"], "S", c2, args["J"])
                C[tag + ": checked"] += 1
                if math.isfinite(r2["bound"]) and F(r2["bound"]) < dev:
                    C[tag + ": bound below the exact deviation"] += 1
    return C, EX, tight


# ----------------------------------------------------------------------------------------------------------------
# 5. subnormal S: S = lambda I with lambda a multiple of 2^-1074, X the uniform unit vector (exact), A = ones/n
# ----------------------------------------------------------------------------------------------------------------
def run_subnormal(rng, scale):
    C = Counter()
    EX = {}
    largest = -INF
    worst = 0.0
    cases = [(256, 5000)]                                          # the case worked by hand in the derivation (2.4)
    for n in (16, 64, 256, 1024):
        for _ in range(max(int(30 * scale), 3)):
            cases.append((n, int(2 ** rng.uniform(0, 16))))
    for e in range(1000, 1075):
        cases.append((256, None, e))
    for cs in cases:
        n = cs[0]
        lam = cs[1] * TMIN if cs[1] is not None else math.ldexp(float(rng.choice([1, 3, 5, 7, 11])), -cs[2])
        x = np.full((n, 1), 1.0 / math.sqrt(n))
        assert F(float(np.sum(x * x))) == 1 and float(x[0, 0]) == 1.0 / math.sqrt(n)
        S = np.eye(n) * lam
        # hypotheses, exactly: A = ones/n has the eigenvalue 1 on x (exact) and 0 on its complement; S = lam I commutes
        # with A (c = 0); s = 0 and eta = 0 (x is a unit vector and an exact eigenvector); J = [1, 1], sep = 1
        ec = EigenspaceCertificate([0], [1.0], 1.0, 0.0, 0.0, 0.0, 0.0)
        rec = dk.approximate_symmetry_label(ec, x, S, "S", 0.0, (1.0, 1.0))
        C["SUB cases"] += 1
        C["SUB status " + rec["status"]] += 1
        est, D = rec["estimates"][0], rec["bound"]
        dev = abs(F(est) - F(lam))
        if D != INF and dev > F(D):                              # an INCONCLUSIVE record has bound +inf
            C["SUB violation: the computed label is farther than the bound from the only eigenvalue of S"] += 1
            largest = max(largest, math.log2(lam))
            worst = max(worst, float(dev / F(D)))
            EX.setdefault("example", "n = %d, S = %d * 2^-1074 I: computed label %d * 2^-1074, bound %d * 2^-1074 "
                          "(status %s)" % (n, round(lam / TMIN), round(est / TMIN), round(D / TMIN), rec["status"]))
            if "allowed" not in EX and dev > 2 * F(D):
                ec2 = EigenspaceCertificate([0], [1.0], 1.0, 0.0, 0.0, 0.0, 0.0)
                r2 = dk.approximate_symmetry_label(ec2, x, S, "S", 0.0, (1.0, 1.0), allowed_values=[lam, est])
                EX["allowed"] = ("allowed values [%d, %d] * 2^-1074 (the true eigenvalue is the first): status %s, "
                                 "certified %s" % (round(lam / TMIN), round(est / TMIN), r2["status"],
                                                   [round(v / TMIN) for v in r2.get("certified_values", [])]))
                C["SUB wrong CERTIFIED with declared values that contain the eigenvalue"] += int(
                    r2["status"] == "CERTIFIED" and r2["certified_values"][0] != lam)
    return C, EX, largest, worst


# ----------------------------------------------------------------------------------------------------------------
# 6. records and refusals of approximate_symmetry_label
# ----------------------------------------------------------------------------------------------------------------
def run_records():
    C = Counter()
    rows = []
    S = np.diag([1.0, -1.0, 0.0])
    X = np.eye(3)[:, :1]

    def ec(**k):
        d = dict(members=[0], claimed=[0.0], separation=1.0, rho=0.0, eta=0.0, sin_theta=0.0, projector_error=0.0)
        d.update(k)
        return EigenspaceCertificate(**d)

    nonh = S.copy()
    nonh[0, 1] = 1e-300
    cnh = np.array([[1.0, 1j], [1j, 1.0]])
    Snan = S.copy()
    Snan[2, 2] = NAN
    Sinf = S.copy()
    Sinf[2, 2] = INF
    tests = [
        ("non-Hermitian dense S", dict(S=nonh), "NOT-CERTIFIED (S not Hermitian)"),
        ("non-Hermitian sparse S", dict(S=sp.csr_matrix(nonh)), "NOT-CERTIFIED (S not Hermitian)"),
        ("complex S with S_01 = S_10 (not conjugate)", dict(S=cnh, X=np.eye(2)[:, :1]),
         "NOT-CERTIFIED (S not Hermitian)"),
        ("S with a nan entry", dict(S=Snan), "NOT-CERTIFIED (S not Hermitian)"),
        ("S_norm = -1", dict(S_norm=-1.0), "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = nan", dict(S_norm=NAN), "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = '2'", dict(S_norm="2"), "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = True", dict(S_norm=True), "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = Decimal('NaN')", dict(S_norm=Decimal("NaN")),
         "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = 0.5 (below the largest entry 1)", dict(S_norm=0.5),
         "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"),
        ("S_norm = Fraction(1) (the largest entry)", dict(S_norm=F(1)), "CERTIFIED"),
        ("S_norm = pred(1) as a Fraction just below 1", dict(S_norm=1 - F(1, 2 ** 80)), "CERTIFIED"),
        ("c = -1e-300", dict(c=-1e-300), "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = -1/10^400 (rounds to -0.0)", dict(c=F(-1, 10 ** 400)),
         "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = nan", dict(c=NAN), "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = 1j", dict(c=1j), "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = True", dict(c=True), "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = timedelta64", dict(c=np.timedelta64(1, "s")),
         "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"),
        ("c = -0.0", dict(c=-0.0), "CERTIFIED"),
        ("eta = 1", dict(ec=ec(eta=1.0)), "INCONCLUSIVE"),
        ("eta = nan", dict(ec=ec(eta=NAN)), "INCONCLUSIVE"),
        ("sin_theta = -1e-300", dict(ec=ec(sin_theta=-1e-300)), "INCONCLUSIVE"),
        ("separation = nan", dict(ec=ec(separation=NAN)), "INCONCLUSIVE"),
        ("J reversed by 1 (J_L > J_U)", dict(J=(1.0, 0.0)), "INCONCLUSIVE"),
        ("J = (nan, 0)", dict(J=(NAN, 0.0)), "INCONCLUSIVE"),
        ("separation 0, J of width 0", dict(ec=ec(separation=0.0)), "INCONCLUSIVE"),
        ("J as Fractions, separation as a Decimal", dict(J=(F(-1, 3), F(1, 3)), ec=ec(separation=Decimal("0.5"))),
         "CERTIFIED"),
        ("S with an inf diagonal entry (dense)", dict(S=Sinf), "any"),
        ("S_norm = inf", dict(S_norm=INF), "INCONCLUSIVE"),
        # INCONCLUSIVE since 97ded85 (an infinite bound, as the remark of this check asked); expected so since round 14
        ("S_norm = inf, no lattice", dict(S_norm=INF, lattice=None), "INCONCLUSIVE"),
        ("c = inf, no lattice", dict(c=INF, lattice=None), "INCONCLUSIVE"),
    ]
    keys_full = ("S_norm_bound", "S_norm_given", "S_inf_norm_bound", "S_hermitian")
    for name, kw, expect in tests:
        a = dict(ec=ec(), X=X, S=S, c=0.0, J=(0.0, 0.0), S_norm=None, lattice=1.0)
        a.update(kw)
        try:
            with np.errstate(all="ignore"):
                rec = dk.approximate_symmetry_label(a["ec"], a["X"], a["S"], "S", a["c"], a["J"], S_norm=a["S_norm"],
                                                    lattice=a["lattice"])
        except Exception as e:                           # noqa: BLE001
            rows.append((name, "exception " + type(e).__name__, "", ""))
            C["R exception"] += 1
            continue
        st = rec.get("status")
        ok = expect == "any" or st == expect
        C["R as described by the corollary" if ok else "R FINDING: status differs from the description"] += 1
        missing = [k for k in keys_full if k not in rec]
        extra = [k for k in ("hypothesis", "level_enclosure", "gamma_0") if k in rec]
        rows.append((name, st, ",".join(missing) or "-", ",".join(extra) or "-",
                     ("D = %s" % rec.get("bound")) if math.isfinite(rec.get("bound", INF)) else "D = inf"))
        if missing:
            C["R record without one of S_norm_bound, S_norm_given, S_inf_norm_bound, S_hermitian"] += 1
        if st == "INCONCLUSIVE" and "gamma_0" not in rec:
            C["R observation: INCONCLUSIVE record without gamma_0 / level_enclosure / commutator bound"] += 1
        if st == "CERTIFIED-INTERVALS" and not math.isfinite(rec["bound"]):
            C["R observation: CERTIFIED-INTERVALS with an infinite bound"] += 1
        if st == "NOT-CERTIFIED (S not Hermitian)":
            C["R non-Hermitian reason names construct.hermitian_part"] += int("construct.hermitian_part"
                                                                               in rec.get("reason", ""))
    return C, rows


# ----------------------------------------------------------------------------------------------------------------
# 7. the call site: certify() on 6-site rings with approximate symmetries (labels_hook, J and sep from the cluster)
# ----------------------------------------------------------------------------------------------------------------
def ring_spectrum(H, Szd):
    """exact (40-digit) eigenvalues of the ring, block by block in the S^z sectors (H commutes with S^z)"""
    Hd = H.toarray()
    vals = []
    with mp.workdps(40):
        for m in sorted(set(Szd.tolist())):
            idx = np.nonzero(Szd == m)[0]
            B = mpm(Hd[np.ix_(idx, idx)])
            vals += list(mp.eigh(B, eigvals_only=True))
    return sorted(vals)


def comm_inf_exact(H, S):
    """||H S - S H||_inf in exact rational arithmetic (H, S stored binary64, sparse); >= ||[H, S]||_2"""
    H, S = sp.csr_matrix(H), sp.csr_matrix(S)
    n = H.shape[0]
    rows = []
    for i in range(n):
        acc = {}
        for p_ in range(H.indptr[i], H.indptr[i + 1]):
            k, hv = H.indices[p_], F(float(H.data[p_]))
            for q_ in range(S.indptr[k], S.indptr[k + 1]):
                acc[S.indices[q_]] = acc.get(S.indices[q_], 0) + hv * F(float(S.data[q_]))
        for p_ in range(S.indptr[i], S.indptr[i + 1]):
            k, sv = S.indices[p_], F(float(S.data[p_]))
            for q_ in range(H.indptr[k], H.indptr[k + 1]):
                acc[H.indices[q_]] = acc.get(H.indices[q_], 0) - sv * F(float(H.data[q_]))
        rows.append(sum(abs(v) for v in acc.values()))
    return max(rows)


def run_call_site(rng, scale):
    import scipy.linalg as sla
    import certify_ed.certify                          # noqa: F401
    from certify_ed.correlations import site_operator
    cc = sys.modules["certify_ed.certify"]
    C = Counter()
    EX = {}
    cap = {}
    hooks = []
    orig_cb, orig_dk, orig_hook = cc._cluster_bound, dk.sin_theta_davis_kahan, dk.labels_hook

    def cb_wrap(adapter, mu, X, res, idx, *args, **kw):
        r = orig_cb(adapter, mu, X, res, idx, *args, **kw)
        cap["cb"] = (list(idx), r, np.array(mu, dtype=float))
        return r

    def dk_wrap(*args, **kw):
        cap["shift"] = float(kw.get("model_shift", 0.0))
        return orig_dk(*args, **kw)

    def hook_wrap(ec, X, req, Href, J, **kw):                      # kw: underflow_check (since 97ded85)
        out = orig_hook(ec, X, req, Href, J, **kw)
        hooks.append((ec, np.array(X), (J[0], J[1]), cap.get("cb"), cap.get("shift", 0.0)))
        return out

    cc._cluster_bound, dk.sin_theta_davis_kahan, dk.labels_hook = cb_wrap, dk_wrap, hook_wrap
    try:
        for J2 in (0.0, 0.3):
            spec = certify_ed.heisenberg_chain(6, J2=J2)
            H = certify_ed.build_bitwise(spec)
            Sz = sum(site_operator(spec, "z", (i,)) for i in range(6)).tocsr()
            Sx0 = sp.csr_matrix(site_operator(spec, "x", (0,)))
            Szd = Sz.diagonal()
            lam = ring_spectrum(H, Szd)
            w, V = sla.eigh(H.toarray())
            k = 4
            while w[k] - w[k - 1] < 1e-6:
                k += 1
            syms = {"Sz": (Szd, 1.0), "Sz+1e-3 Sx0": (Sz + 1e-3 * Sx0, 1.0), "Sz+0.05 Sx0": (Sz + 0.05 * Sx0, None),
                    "Sz values": (Sz, None, [-3, -2, -1, 0, 1, 2, 3])}
            amp = {"Sz": 0.0, "Sz+1e-3 Sx0": 1e-3, "Sz+0.05 Sx0": 0.05, "Sz values": 0.0}
            eigS = {}
            with mp.workdps(40):
                for nm, a_ in amp.items():
                    if a_ == 0.0:
                        eigS[nm] = [mp.mpf(v) for v in range(-3, 4)]
                    else:
                        r_ = mp.sqrt(1 + mp.mpf(a_) ** 2) / 2
                        eigS[nm] = [mp.mpf(m) / 2 + e_ * r_ for m in range(-5, 6, 2) for e_ in (-1, 1)]
                        num = np.linalg.eigvalsh((Sz + a_ * Sx0).toarray())
                        if max(min(abs(float(q) - v) for q in eigS[nm]) for v in num) > 1e-12:
                            C["CS viol: formula for the eigenvalues of S"] += 1
            Smat = {nm: (sp.diags(v[0]) if np.ndim(v[0]) == 1 else sp.csr_matrix(v[0])) for nm, v in syms.items()}
            cinf = {nm: comm_inf_exact(H, Smat[nm]) for nm in syms}
            for variant in range(max(int(3 * scale), 3)):
                X = V[:, :k].copy()
                if variant % 3 == 1:
                    X = X * (1 + rng.uniform(-1, 1, k) * 1e-9)
                if variant % 3 == 2:
                    X = X + 1e-10 * rng.standard_normal(X.shape)
                mu = np.real(np.einsum("ij,ij->j", X, H @ X) / np.einsum("ij,ij->j", X, X))
                for spec_arg in (spec, None):
                    hooks.clear()
                    cert = certify_ed.certify(certify_ed.Claim(mu, X, operator=H, kind="lowest"), spec_arg,
                                              certify_ed.Options(eigenspaces="all", approximate_symmetries=syms))
                    C["CS certify runs"] += 1
                    for ec, Xh, J, cb, shift in hooks:
                        mem = list(ec.members)
                        lam_c = [lam[i] for i in mem]
                        lam_o = [lam[i] for i in range(len(lam)) if i not in mem]
                        idx, r_, mu_ = cb
                        eps, eta_c = r_[0], r_[1]
                        if shift > 0:
                            lip = max(3.5, math.sqrt((1 + eta_c) / (1 - eta_c)) + (1 + eta_c) / (1 - eta_c))
                            eps = fp.up(eps + lip * shift)
                        a_, b_ = min(mu_[i] for i in idx), max(mu_[i] for i in idx)
                        if isinstance(J[0], F):                     # exact ends (Fractions), since round 14
                            inner = J[0] == F(a_) - F(eps) and J[1] == F(b_) + F(eps)
                        else:
                            inner = (float(J[0]) == float(fp.sub_down(a_, eps))
                                     and float(J[1]) == float(fp.add_up(b_, eps)))
                        C["CS J equals [a - eps, b + eps]" if inner else "CS J extends beyond [a - eps, b + eps]"] += 1
                        with mp.workdps(40):
                            JL, JU = ((mp.mpf(x.numerator) / x.denominator) if isinstance(x, F) else mp.mpf(float(x))
                                      for x in J)
                            mid = (JL + JU) / 2
                            if not all(JL <= v <= JU for v in lam_c):
                                C["CS viol: J does not contain the cluster eigenvalues"] += 1
                            dmid = min(abs(v - mid) for v in lam_o)
                            Xm = mpm(Xh[:, mem])
                            eta_x = mp_absmax_eig(Xm.H * Xm - mp.eye(len(mem)))
                            if not eta_x <= ec.eta:
                                C["CS viol: eta below ||X^H X - I||_2 (input)"] += 1
                            for nm in syms:
                                rec = ec.quantum_numbers[nm]
                                st = rec["status"]
                                C["CS status " + st] += 1
                                if "gamma_0" not in rec:
                                    continue
                                g0 = mp.mpf(rec["gamma_0"])
                                if g0 > dmid * (1 + mp.mpf(10) ** -30):
                                    C["CS viol: gamma_0 above the distance from the midpoint of J"] += 1
                                elif g0 > dmid * (1 - mp.mpf(10) ** -30):
                                    C["CS undecided: gamma_0 vs midpoint distance"] += 1
                                C["CS records checked"] += 1
                                cb_ = F(rec["hypothesis"]["commutator_bound"])
                                if cb_ < cinf[nm]:
                                    C["CS c below ||[H, S]||_inf (then mpmath ||.||_2 decides)"] += 1
                                D = rec["bound"]
                                if math.isfinite(D):
                                    for e_ in rec["estimates"]:
                                        dd = min(abs(mp.mpf(e_) - q) for q in eigS[nm])
                                        if dd > mp.mpf(D) * (1 + mp.mpf(10) ** -30):
                                            C["CS viol: a label farther than the bound from every eigenvalue of S"] += 1
                                        C["CS label checks"] += 1
                                if st == "CERTIFIED":
                                    for e_, v in zip(rec["estimates"], rec["certified_values"]):
                                        if min(abs(mp.mpf(v) - q) for q in eigS[nm]) > mp.mpf(10) ** -30 and \
                                                rec.get("approximate_symmetry"):
                                            if amp[nm] == 0.0:
                                                C["CS viol: wrong CERTIFIED value"] += 1
                                if amp[nm] > 0 and math.isfinite(D):
                                    slack = mp.mpf(D) / max(dmid, mp.mpf(10) ** -30)
                                    EX.setdefault("D/gamma example " + nm, "%.3e (bound %.3e, gamma_0 %.6f, sep %.6f)"
                                                  % (float(slack), D, rec["gamma_0"], float(ec.separation)))
    finally:
        cc._cluster_bound, dk.sin_theta_davis_kahan, dk.labels_hook = orig_cb, orig_dk, orig_hook
    return C, EX


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    warnings.simplefilter("ignore", RuntimeWarning)      # overflow/invalid warnings of the code under test
    rng = np.random.default_rng(args.seed)
    P("adversarial_c12_labels.py -- independent exact check of Lemma L, Lemma D and Corollary C12")
    P("(independent re-derivation, rule D-12; UNVERIFIED (D-12); not a human check)")
    try:
        import subprocess
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=REPO).stdout.strip() or "unknown"
    except OSError:
        rev = "unknown"
    P("code under test: certify_ed %s at commit %s" % (getattr(certify_ed, "__version__", "?"), rev))
    P("host: Python %s, NumPy %s, SciPy %s, mpmath %s, %s; scale %.3g, seed %d%s"
      % (platform.python_version(), np.__version__, scipy.__version__, mp.__version__, platform.system(),
         args.scale, args.seed, ", quick" if args.quick else ""))
    P()
    exp = []

    def E(desc, ok):
        exp.append((desc, bool(ok)))

    P("== 0. Environment ==")
    edges = [("nextafter(+inf, -inf) == Omega", float(np.nextafter(np.inf, -np.inf)) == OMEGA),
             ("nextafter(0, +inf) == 2^-1074", float(np.nextafter(0.0, np.inf)) == TMIN),
             ("nextafter(+inf, +inf) == +inf", float(np.nextafter(np.inf, np.inf)) == INF),
             ("mpmath.mpf is registered as numbers.Real", isinstance(mp.mpf(1), numbers.Real)),
             ("np.longdouble wider than binary64 here", np.finfo(np.longdouble).nmant > 52)]
    for d, ok in edges:
        P("  %-50s %s" % (d, ok))
    with np.errstate(under="raise"):
        try:
            dk.symmetry_label_bound(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1, 1, 1, False)
            fpe = "no exception"
        except FloatingPointError:
            fpe = "FloatingPointError"
    P("  symmetry_label_bound with s = eta = 0 under numpy.errstate(under='raise'): %s" % fpe)
    P()
    P("== 1. Lemma L (lower_float) and Lemma C (upper_float) against the exact floor and ceiling in F ==")
    CL, EXL = run_lemma_l(rng, args.scale)
    show(CL)
    for k, v in EXL.items():
        P("  example %s: %s" % (k, v))
    vL = sum(v for k, v in CL.items() if k.startswith("L viol") or k.startswith("C viol"))
    nL = sum(v for k, v in CL.items() if k.startswith("L checked"))
    E("Lemma L (and C): 0 violations in %d exact checks" % nL, vL == 0 and nL > 0)
    P()
    P("== 2. Lemma D (symmetry_label_bound) against the exact D ==")
    CD, EXD, sharp, dcases = run_lemma_d(rng, args.scale)
    show(CD)
    for k, v in EXD.items():
        P("  example %s: %s" % (k, str(v)[:300]))
    if sharp:
        P("  (bound/D - 1)/u for D >= 2^-1000: min %.2f, median %.2f, max %.3g (not pass/fail; %d cases)"
          % (min(sharp), float(np.median(sharp)), max(sharp), len(sharp)))
    vD = sum(v for k, v in CD.items() if k.startswith("D viol"))
    E("Lemma D: 0 violations in %d calls (%d exact comparisons with D)"
      % (sum(v for k, v in CD.items() if k.startswith("D calls")), CD["D finite bound compared with D"]),
      vD == 0 and CD["D finite bound compared with D"] > 0)
    E("Lemma D: the code equals the replica written from reading it (%d of %d)"
      % (CD["D replica compared"] - CD["D replica differs (reading of the code)"], CD["D replica compared"]),
      CD["D replica differs (reading of the code)"] == 0 and CD["D replica compared"] > 0)
    P()
    P("== 3. Negative controls of Lemmas L and D (each must be detected) ==")
    CN = run_negative_controls(rng, args.scale, dcases)
    show(CN)
    for tag, key in (("NC-L1 float(x) to nearest as the downward conversion", "NC-L1 float(x) to nearest above x"),
                     ("NC-L2 unary minus on a Decimal (context rounding)",
                      "NC-L2 unary minus on a Decimal: not the greatest element of F <= x"),
                     ("NC-D1 gamma_0 from the upper width", "NC-D1 gamma_0 from the upper width: gamma_0 > sep + w/2"),
                     ("NC-D2 gamma_0 rounded to nearest", "NC-D2 gamma_0 to nearest: gamma_0 > sep + w/2"),
                     ("NC-D3 to nearest without outward steps", "NC-D3 to nearest, no outward steps: bound < D"),
                     ("NC-D4 the 3.3.0 evaluation: gamma_0 above sep + w/2",
                      "NC-D4 the 3.3.0 evaluation: gamma_0 > sep + w/2")):
        E("negative control %s detected (%d)" % (tag, CN[key]), CN[key] > 0)
    P("  NC-D4 the 3.3.0 evaluation: bound < D in %d cases (observation)" % CN["NC-D4 the 3.3.0 evaluation: bound < D"])
    P("  observation: sep converted upward (all else unchanged) gives gamma_0 > sep + w/2 in %d of %d cases"
      % (CN["OBS sep converted upward: gamma_0 > sep + w/2"], CN["OBS sep converted upward: checked"]))
    P()
    P("== 4. Corollary C12: approximate_symmetry_label on constructed cases (exact eigenvalues of S) ==")
    CC, EXC, tight = run_corollary(rng, args.scale)
    show(CC)
    for k, v in EXC.items():
        P("  example %s: %s" % (k, v))
    if tight:
        P("  tight case: (bound - c')/c' in units of u: min %.2f, max %.3g (not pass/fail)" % (min(tight), max(tight)))
    vC = sum(v for k, v in CC.items() if k.startswith("C12 viol"))
    E("Corollary C12 (normal range): 0 violations in %d exact label checks and %d tight cases"
      % (CC["C12 exact label checks"], sum(v for k, v in CC.items() if k.startswith("C12 tight cases"))),
      vC == 0 and CC["C12 exact label checks"] > 0)
    E("Corollary C12: some cases CERTIFIED (%d) and some INCONCLUSIVE (%d)"
      % (CC["C12 status CERTIFIED"], CC["C12 status INCONCLUSIVE"]),
      CC["C12 status CERTIFIED"] > 0 and CC["C12 status INCONCLUSIVE"] > 0)
    for tag, key in (("NC-C1 c halved in the tight case", "NC-C1 c halved: bound below the exact deviation"),
                     ("NC-C3 separation doubled in the tight case",
                      "NC-C3 sep doubled: bound below the exact deviation"),
                     ("NC-C2 symmetry term removed",
                      "NC-C2 symmetry term removed: a label farther than geometric + rounding")):
        E("negative control %s detected (%d)" % (tag, CC[key]), CC[key] > 0)
    P()
    P("== 5. Subnormal S (S = lambda I, lambda <= 2^-1000; all hypotheses of the corollary hold exactly) ==")
    CS, EXS, largest, worst = run_subnormal(rng, args.scale)
    show(CS)
    for k, v in EXS.items():
        P("  example %s: %s" % (k, v))
    P("  largest log2(lambda) with a violation: %s; largest deviation / bound: %.2f" % (largest, worst))
    nsub = CS["SUB violation: the computed label is farther than the bound from the only eigenvalue of S"]
    P("  FINDING (Corollary C12 as stated; Lemma 5 (b) of E-07 is a standard-model bound without an underflow term):"
      " %d of %d cases violate the conclusion" % (nsub, CS["SUB cases"]))
    P()
    P("== 6. Records and refusals of approximate_symmetry_label ==")
    CR, rows = run_records()
    for r in rows:
        P("  %-52s %-62s missing:%s present:%s %s" % (r[0], r[1], r[2], r[3], r[4] if len(r) > 4 else ""))
    show(CR)
    E("records: every status as the corollary describes it (%d of %d)" % (CR["R as described by the corollary"],
                                                                          len(rows)),
      CR["R FINDING: status differs from the description"] == 0 and CR["R exception"] == 0)
    P()
    CX, EXX = Counter(), {}
    if not args.quick:
        P("== 7. Call site: certify() on 6-site rings, J and sep from the cluster certificate (mpmath 40 digits) ==")
        CX, EXX = run_call_site(rng, args.scale)
        show(CX)
        for k, v in EXX.items():
            P("  example %s: %s" % (k, v))
        vX = sum(v for k, v in CX.items() if k.startswith("CS viol"))
        E("call site: 0 violations (J contains the cluster, gamma_0 <= midpoint distance, labels within the bound) "
          "in %d records" % CX["CS records checked"], vX == 0 and CX["CS records checked"] > 0)
        P()
    P("== 8. Expectations ==")
    for d, ok in exp:
        P("  [%s] %s" % ("ok" if ok else "FAIL", d))
    nbad = sum(not ok for _, ok in exp)
    viol_in = vL + vD + vC + sum(v for k, v in CX.items() if k.startswith("CS viol"))
    P()
    P("violations of Lemma L, Lemma D and of Corollary C12 in the normal range: %d (L %d, D %d, C12 %d, call site %d); "
      "Corollary C12 with subnormal S: %d of %d cases; expectations not met: %d; wall time %.0f s"
      % (viol_in, vL, vD, vC, sum(v for k, v in CX.items() if k.startswith("CS viol")), nsub, CS["SUB cases"], nbad,
         time.time() - t0))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(LINES) + "\n")
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
