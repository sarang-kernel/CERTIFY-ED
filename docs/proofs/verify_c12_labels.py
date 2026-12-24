"""Computational verification of docs/proofs/c12_labels.md, in exact rational arithmetic (fractions.Fraction).

Checked, with no rounding anywhere in the checks:
  Lemma L  fp.lower_float(x) is the greatest binary64 number <= x for Python, NumPy, Fraction, Decimal and 0-d values,
           x itself for binary64 values; refused objects give (-inf, False);
  Lemma D  davis_kahan.symmetry_label_bound(s, eta, S, c, sep, g, n, w, cplx, S_round=Sr): the recorded separation is
           <= sep, and the bound is +inf or >= D = (2 s + 2 s^2 + eta) S + gamma Sr (1 + eta) g (1 + 4u)
           + 10 g^2 u Sr (1 + eta) + c / sep, in five regimes (ordinary, tiny, huge, mixed, and arguments that are not
           binary64), and in a sixth set in which the rounding term decides the bound (s = eta = c = 0, S_r above S); for
           binary64 arguments a replica of the evaluation must agree with the library bit for bit in every term.
Negative controls (each must be detected at least once, or the run fails): (a) c / sep rounded to nearest is below the
exact quotient; (b) the evaluation of D rounded to nearest without the steps is below the exact D; (c) float() of a
Fraction separation exceeds it; (d) the rounding term formed with the given bound on ||S||_2 instead of the bound on
||S||_inf is below the exact D; (e) in the sixth set, the evaluation with the factor (1 + 4u) of the rounding term replaced
by 1 gives a bound other than the library's (the term-by-term comparison sees the change in the sum).

Usage: python docs/proofs/verify_c12_labels.py [--cases 200000] [--seed 7]
"""
from __future__ import annotations

import argparse
import decimal
import math
import os
import sys
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from certify_ed.davis_kahan import symmetry_label_bound  # noqa: E402
from certify_ed.fp import U, lower_float  # noqa: E402

UF = F(1, 2 ** 53)
OMEGA = float(np.finfo(np.float64).max)


def hi(v):
    return float(np.nextafter(v, np.inf))


def lo(v):
    return float(np.nextafter(v, -np.inf))


class Tally:
    def __init__(self):
        self.rows = []

    def add(self, name, cases, violations, note=""):
        self.rows.append((name, cases, violations, note))
        print(f"{name:58s} cases {cases:8d}  violations {violations:6d}  {note}")


def exact_value(x):
    if isinstance(x, np.ndarray):
        x = x[()]
    if isinstance(x, (int, np.integer)):
        return F(int(x))
    if isinstance(x, np.floating) and not isinstance(x, float):
        return F(float(x)) if np.finfo(type(x)).nmant <= 52 else None
    return F(x)


# ------------------------------------------------------------------------------------------------ Lemma L

def lemma_l(rng, k, T):
    vals = [int(v) for v in rng.integers(-2 ** 62, 2 ** 62, k // 8, dtype=np.int64)]
    vals += [int(rng.integers(0, 2 ** 62)) * 2 ** int(rng.integers(0, 40)) - int(rng.integers(0, 2 ** 20))
             for _ in range(k // 8)]
    vals += [np.int64(v) for v in rng.integers(-2 ** 63, 2 ** 63 - 1, k // 8, dtype=np.int64)] + [np.int64(-2 ** 63)]
    vals += [np.uint64(v) for v in rng.integers(0, 2 ** 64 - 1, k // 8, dtype=np.uint64)]
    vals += [F(int(rng.integers(-2 ** 62, 2 ** 62)), int(rng.integers(1, 2 ** 62))) for _ in range(k // 8)]
    vals += [decimal.Decimal(f"{int(rng.integers(-10 ** 15, 10 ** 15))}E{int(rng.integers(-340, 320))}")
             for _ in range(k // 8)]
    bits = rng.integers(0, 0x7FF0000000000000, size=k // 8, dtype=np.uint64).view(np.float64)
    fl = [float(b) * (1 if rng.integers(0, 2) else -1) for b in bits]
    vals += fl + [np.float32(v) for v in fl[: k // 16] if abs(v) < 3e38] + [np.array(v) for v in fl[: k // 32]]
    om = int(OMEGA)
    edge = [om, om + 1, om + 2 ** 970, F(1, 2 ** 1075), F(1, 2 ** 1074) - F(1, 2 ** 1200), 0, F(0)]
    edge += [decimal.Decimal(d) for d in ("1E+400", "1E-400", "5E-324", "9E-324", "1E-324", "-0", "0E+400")]
    vals += edge + [-x if not isinstance(x, decimal.Decimal) else x.copy_negate() for x in edge]
    bad = greatest_bad = exact_bad = 0
    with np.errstate(over="ignore"):
        for x in vals:
            f, ok = lower_float(x)
            xf = exact_value(x)
            bad += not (ok and (f == -math.inf or F(f) <= xf))
            nxt = float(np.nextafter(f, np.inf))
            greatest_bad += not (F(-OMEGA) > xf if f == -math.inf else (nxt == math.inf or F(nxt) > xf))
            xv = x[()] if isinstance(x, np.ndarray) else x
            if isinstance(xv, (float, np.float32, np.float64)):
                exact_bad += not (f == float(xv))
    refused = [True, np.bool_(False), "1", None, 1j, [1.0], math.nan, decimal.Decimal("NaN"), np.timedelta64(5, "s"),
               np.datetime64("2026-12-02"), object()]
    ref_bad = sum(lower_float(x) != (-math.inf, False) for x in refused)
    T.add("Lemma L f <= x (Python, NumPy, Fraction, Decimal, 0-d)", len(vals), bad)
    T.add("Lemma L f is the greatest binary64 number <= x", len(vals), greatest_bad)
    T.add("Lemma L f = x for binary64 values", len(vals), exact_bad)
    T.add("Lemma L refused objects give (-inf, False)", len(refused), ref_bad)


# ------------------------------------------------------------------------------------------------ Lemma D

TERMS = ("geometric", "rounding", "symmetry", "separation", "bound")


def replica(s, eta, S, Sr, c, sep, g, n, w, cplx, steps=True, fac=1.0 + 4 * U):
    """D evaluated with one step per operation (steps=False: rounded to nearest); returns (D, terms), the terms named
    as symmetry_label_bound names them."""
    up_, dn_ = (hi, lo) if steps else (float, float)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        terms = dict(geometric=math.inf, rounding=math.inf, symmetry=math.inf, separation=sep, bound=math.inf)
        if not sep > 0:
            return math.inf, terms
        one = up_(1.0 + eta)
        geom = up_(up_(up_(2.0 * s + up_(2.0 * s * s)) + eta) * S)
        m = w + n + 4 + (4 if cplx else 0)
        gam = up_(m * U / dn_(1.0 - m * U)) * (2.0 if cplx else 1.0)
        rnd = up_(up_(up_(up_(gam * Sr) * one) * float(g)) * fac)
        rnd = up_(rnd + up_(up_(10.0 * g * g * U * Sr) * one))
        sym = up_(float(np.float64(c) / sep))
        D = up_(up_(geom + rnd) + sym)
    D = D if math.isfinite(D) else math.inf
    terms.update(geometric=geom, rounding=rnd, symmetry=sym, bound=D)
    return D, terms


def same_terms(t, terms):
    return all(t[k] == terms[k] or (math.isnan(t[k]) and math.isnan(terms[k])) for k in TERMS)


def exact_d(s, eta, S, Sr, c, sep, g, n, w, cplx):
    s, eta, S, Sr, c, sep = (exact_value(x) for x in (s, eta, S, Sr, c, sep))
    m = w + n + 4 + (4 if cplx else 0)
    gam = F(m) * UF / (1 - F(m) * UF) * (2 if cplx else 1)
    rnd = gam * Sr * (1 + eta) * g * (1 + 4 * UF) + 10 * g * g * UF * Sr * (1 + eta)
    return (2 * s + 2 * s * s + eta) * S + rnd + c / sep


def draw(rng, regime):
    g = int(rng.integers(1, 65))
    n = int(rng.integers(g, 10 ** 6))
    w = int(rng.integers(1, n + 1))
    cplx = bool(rng.integers(0, 2))

    def ld(a, b):
        return float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(a, b))))
    if regime == 0:                                   # ordinary
        s, eta, S, c = rng.uniform(0, 0.3), ld(-60, -5), rng.uniform(0.1, 10.0), ld(-60, -2)
        sep = rng.uniform(1e-3, 1.0)
    elif regime == 1:                                 # tiny
        s, eta, S, c = ld(-1074, -500), 0.0, ld(-1074, -900), ld(-1074, -1000)
        sep = max(ld(-1074, -1000), 2.0 ** -1074)
    elif regime == 2:                                 # huge
        s, eta, S, c = rng.uniform(0, 0.9), rng.uniform(0, 0.9), ld(900, 1023), ld(0, 1023)
        sep = ld(-1070, 1022)
    elif regime == 3:                                 # mixed
        s = 0.0 if rng.integers(0, 2) else rng.uniform(0, 1)
        eta = float(np.nextafter(1.0, 0.0)) if rng.integers(0, 4) == 0 else rng.uniform(0, 1)
        S = ld(-1074, 1023)
        c = 0.0 if rng.integers(0, 2) else ld(-1074, 1023)
        sep = ld(-1070, 10)
    else:                                             # not binary64: Fractions and Decimals
        s = F(int(rng.integers(0, 10 ** 6)), 10 ** 7)
        eta = F(1, int(rng.integers(10 ** 6, 10 ** 15)))
        S = F(int(rng.integers(1, 10 ** 9)), int(rng.integers(1, 10 ** 8)))
        c = decimal.Decimal(f"{int(rng.integers(1, 10 ** 9))}E-{int(rng.integers(5, 20))}")
        sep = decimal.Decimal(f"{int(rng.integers(1, 10 ** 9))}E-{int(rng.integers(3, 15))}")
    if regime == 5:                                   # the rounding term decides: s = eta = c = 0
        S = rng.uniform(0.1, 10.0)
        return 0.0, 0.0, S, hi(S * rng.uniform(1.0, 4.0)), 0.0, rng.uniform(0.5, 1e3), g, n, w, cplx
    if regime == 4:
        Sr = S * F(int(rng.integers(10, 40)), 10) if rng.integers(0, 2) else S
    else:
        Sr = S if rng.integers(0, 2) or S > 2.0 ** 1020 else hi(S * rng.uniform(1.0, 4.0))
    return s, eta, S, Sr, c, sep, g, n, w, cplx


def lemma_d(rng, k, T):
    bad = bad_sep = mism = infs = 0
    ctl_quot = ctl_near = ctl_norm = 0
    cases = 0
    for i in range(k):
        regime = i % 5
        a = draw(rng, regime)
        s, eta, S, Sr, c, sep, g, n, w, cplx = a
        with np.errstate(over="ignore", invalid="ignore"):
            t = symmetry_label_bound(s, eta, S, c, sep, g, n, w, cplx, S_round=Sr)
        D = exact_d(*a)
        cases += 1
        if not t["valid"]:
            bad += 1                                  # every drawn set is valid
            continue
        bad_sep += not F(t["separation"]) <= exact_value(sep)
        if regime < 4:
            mism += not same_terms(t, replica(*a)[1])
            ctl_near += not replica(*a, steps=False)[0] >= D                          # control (b)
            with np.errstate(over="ignore", under="ignore"):
                q = float(np.float64(c) / sep)
            ctl_quot += q != math.inf and F(q) < F(c) / F(sep)                          # control (a)
            if Sr > S:
                ctl_norm += replica(s, eta, S, S, c, sep, g, n, w, cplx)[0] < D        # control (d)
        if t["bound"] == math.inf:
            infs += 1
        else:
            bad += not (F(t["bound"]) >= D)
    T.add("Lemma D bound >= D or +inf (five regimes)", cases, bad, f"inf in {infs} cases")
    T.add("Lemma D recorded separation <= sep", cases, bad_sep)
    T.add("Lemma D replica equals the library in every term", cases - cases // 5, mism)
    T.add("control (a) c / sep to nearest below the quotient: detected", cases - cases // 5, 0, f"in {ctl_quot} cases")
    T.add("control (b) D rounded to nearest below D: detected", cases - cases // 5, 0, f"in {ctl_near} cases")
    T.add("control (d) rounding term with the 2-norm: detected", cases - cases // 5, 0, f"in {ctl_norm} cases")
    above = 0
    for _ in range(k // 10):                        # control (c): float() of a Fraction rounds upward
        x = F(int(rng.integers(1, 10 ** 15)), int(rng.integers(3, 10 ** 15)))
        above += F(float(x)) > x
    T.add("control (c) float() above a Fraction separation: detected", k // 10, 0, f"in {above} cases")
    bad6 = mism6 = major6 = ctl_fac = 0
    for _ in range(k // 10):                        # the rounding term decides the bound
        a = draw(rng, 5)
        s, eta, S, Sr, c, sep, g, n, w, cplx = a
        t = symmetry_label_bound(s, eta, S, c, sep, g, n, w, cplx, S_round=Sr)
        bad6 += not (t["valid"] and t["bound"] < math.inf and F(t["bound"]) >= exact_d(*a))
        mism6 += not same_terms(t, replica(*a)[1])
        major6 += t["rounding"] > t["bound"] / 2
        ctl_fac += replica(*a, fac=1.0)[0] != t["bound"]                 # control (e)
    T.add("Lemma D bound >= D, the rounding term deciding", k // 10, bad6,
          f"rounding term above half the bound in {major6}")
    T.add("Lemma D replica equals the library in every term (same)", k // 10, mism6)
    T.add("control (e) without (1 + 4u) the bound changes: detected", k // 10, 0, f"in {ctl_fac} cases")
    return [ctl_quot, ctl_near, above, ctl_norm, ctl_fac]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    import datetime
    import platform
    import subprocess
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except OSError:
        rev = "unknown"
    print(f"python docs/proofs/verify_c12_labels.py --cases {a.cases} --seed {a.seed}; "
          f"{datetime.date.today().isoformat()}; commit {rev}; {platform.system()}; "
          f"Python {platform.python_version()}; NumPy {np.__version__}")
    T = Tally()
    lemma_l(rng, a.cases // 5, T)
    det = lemma_d(rng, a.cases // 4, T)
    total = sum(r[2] for r in T.rows)
    print(f"violations {total}; controls detected {det}")
    if total or not all(det):
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
