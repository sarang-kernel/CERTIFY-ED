#!/usr/bin/env python3
"""Adversarial checks of docs/proofs/labels_underflow.md (Lemmas X, A, I, K and F; corollaries S4' and C12').

The independent leg of rule D-12. Each check compares what certify_ed returns with exact rational arithmetic: Python
integers and fractions.Fraction, every finite binary64 number read as an integer multiple of 2^-1074, and square roots
enclosed from below and above by math.isqrt, with the side that proves or refutes the inequality. A case counts as a
violation when the stated inequality or equality is proved false, or when it could not be proved at the precision used
(such cases are also reported as undecided). The negative controls are computations without one of the terms, or cases
outside the hypotheses, that must fail at least once each.

Run: PYTHONPATH=. python docs/proofs/independent/adversarial_labels_underflow.py [--cases N] [--seed S]
Exit code 1 when a check has a violation or a control did not fire.

Changed after it was written, for the code that followed (round 15 of the review): ref_decision refuses a negative
bound B, as eigenspace._label_decision does since e8c7519 (finding R-1 of this re-derivation). Before the change the
runs at 238c4aa and d890d02 reported 209 violations in the X-decision check, all of them cases with B < 0 that the code
refuses and the reference decided; the run record names the change and keeps that count.
"""
import argparse
import math
import os
import random
import subprocess
import sys
import types
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import scipy
import scipy.sparse as sp

from certify_ed import davis_kahan, eigenspace, fp

SCALE = 1 << 1074                       # every finite binary64 number is an integer multiple of 2^-1074
OMEGA = sys.float_info.max
TINY = math.ldexp(1.0, -1074)           # ULP_MIN = 2 u_min
INF = math.inf
UMIN = Fraction(1, 1 << 1075)
T900 = math.ldexp(1.0, -900)

CONTROLS = (
    "X-legacy-binary64-decision",
    "A-ldexp-without-ULP_MIN",
    "I-plain-row-sum",
    "K-without-umin_term",
    "K-computed-inf-norm-only",
    "F-subnormal-S",
    "F-nonfinite-M",
)


# ---------------------------------------------------------------------------------------------------------- helpers
def pred(x):
    return float(np.nextafter(x, -INF))


def succ(x):
    return float(np.nextafter(x, INF))


def fsc(x):
    """The integer m with x = m 2^-1074 for a finite binary64 number x (exact)."""
    p, q = float(x).as_integer_ratio()
    return p * (SCALE // q)


def csc(z):
    z = complex(z)
    return (fsc(z.real), fsc(z.imag))


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cconj(a):
    return (a[0], -a[1])


def to_dense(A):
    return A.toarray() if sp.issparse(A) else np.asarray(A)


def nz_rows(A):
    """The rows of the exact matrix as lists of (column, (re, im)) with integers in units of 2^-1074."""
    D = to_dense(A)
    rows = [[] for _ in range(D.shape[0])]
    for i, j in zip(*np.nonzero(D)):
        rows[int(i)].append((int(j), csc(D[i, j])))
    return rows


def sqrt_enclosure(s, prec):
    """(lo, hi) Fractions with lo <= sqrt(s) <= hi for an integer s >= 0, relative width about 2^-prec."""
    if s == 0:
        return Fraction(0), Fraction(0)
    k = max(0, prec - s.bit_length() // 2)
    t = s << (2 * k)
    r = math.isqrt(t)
    lo = Fraction(r, 1 << k)
    return lo, (lo if r * r == t else Fraction(r + 1, 1 << k))


def sum_sqrt_vs(slist, rhs):
    """+1 if sum_j sqrt(s_j) > rhs is proved, -1 if <= rhs is proved, 0 if undecided."""
    for prec in (80, 400, 2000):
        lo = hi = Fraction(0)
        for s in slist:
            a, b = sqrt_enclosure(s, prec)
            lo += a
            hi += b
        if lo > rhs:
            return 1
        if hi <= rhs:
            return -1
    return 0


def rows_vs(rows, rhs):
    """+1 if max_i sum_j |row_ij| > rhs is proved, -1 if <= rhs is proved, 0 if undecided (pairs, same units)."""
    worst = -1
    for row in rows:
        r = sum_sqrt_vs([a * a + b * b for a, b in row if a or b], rhs)
        if r == 1:
            return 1
        worst = max(worst, r)
    return worst


def round_half_even(q):
    f = q.numerator // q.denominator
    r = q - f
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and f % 2 == 1):
        return f + 1
    return f


def nearest64(q):
    """The binary64 number nearest to the rational q (ties to even); +-inf beyond the range."""
    q = Fraction(q)
    if q == 0:
        return 0.0
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if a < Fraction(2) ** e:
        e -= 1
    unit = Fraction(2) ** (max(e, -1022) - 52)
    v = round_half_even(a / unit) * unit
    out = INF if v >= Fraction(2) ** 1024 else float(v)
    return -out if q < 0 else out


def ref_exact(x):
    """The exact value of a finite real number in the types of Lemma X, else None (independent reading)."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, (bool, np.bool_)):
        return None
    if isinstance(x, np.integer):
        return Fraction(int(x))
    if isinstance(x, np.floating):
        if not np.isfinite(x):
            return None
        if np.dtype(x.dtype).itemsize <= 8:
            return Fraction(float(x))
        p, q = x.as_integer_ratio()
        return Fraction(int(p), int(q))
    if isinstance(x, Decimal):
        if not x.is_finite():
            return None
        if not x.is_zero() and not -2000 <= x.adjusted() <= 2000:
            return None
        return Fraction(x)
    if isinstance(x, float):
        return Fraction(x) if math.isfinite(x) else None
    if isinstance(x, (int, Fraction)):
        return Fraction(x)
    return None


class Tally:
    def __init__(self):
        self.checks = {}
        self.controls = {name: [0, 0] for name in CONTROLS}
        self.examples = {}
        self.notes = []

    def check(self, name, ok, info=""):
        rec = self.checks.setdefault(name, [0, 0, 0])
        rec[0] += 1
        if ok is not None and bool(ok):
            return
        rec[1] += 1
        if ok is None:
            rec[2] += 1
        if name not in self.examples:
            self.examples[name] = info

    def control(self, name, fired):
        rec = self.controls.setdefault(name, [0, 0])
        rec[0] += 1
        rec[1] += int(bool(fired))

    def report(self):
        n_viol = 0
        for name, (cases, viol, und) in self.checks.items():
            extra = f" (undecided {und})" if und else ""
            print(f"check {name}: cases {cases}, violations {viol}{extra}")
            n_viol += viol
        not_fired = 0
        for name, (cases, fired) in self.controls.items():
            print(f"control {name}: cases {cases}, fired {fired}")
            not_fired += int(fired == 0)
        for name, info in self.examples.items():
            print(f"first violation of {name}: {info}"[:120])
        for text in self.notes:
            print(f"note: {text}"[:120])
        return n_viol, not_fired


# ------------------------------------------------------------------------------------------------------ Lemma X
def lattice_pool():
    pool = [Fraction(1, 3), Fraction(1, 10), Decimal("0.1"), 0.1, 0.5, 1, 2, Fraction(2, 7), np.float32(0.1),
            np.float64(0.25), np.array(0.125), np.int64(3), Decimal("2.5E-300"), Fraction(1, 3 << 1074), TINY,
            1e300, Fraction(7, 3) * (1 << 900), Decimal("1E-2000"), Decimal("3.3E+2000"), np.float16(0.1),
            Decimal("0.3")]
    if np.finfo(np.longdouble).nmant > 52:
        pool.append(np.longdouble(1) / np.longdouble(3))
    return pool


def value_pool():
    om = Fraction(OMEGA)
    return [Fraction(1, 3), Fraction(2, 3), Fraction(1, 10), Decimal("0.1"), 0.1, np.float32(0.1), 0.5,
            Fraction(1, 2), Decimal("0.2"), 0.2, 1, np.int64(2), Fraction(7, 3), Decimal("2.5E-310"), TINY,
            2 * TINY, -1.5, om + (1 << 969), om + (1 << 970), OMEGA, np.float16(0.1), np.array(0.3), 3,
            Decimal("-0.7")]


SPECIAL_E = [0.0, -0.0, TINY, -TINY, OMEGA, -OMEGA, 1.0, 0.1, 1e-300]


def read_values(values):
    return list(np.asarray(values, dtype=object).ravel().tolist())


def ref_decision(est, B, lattice=None, values=None):
    out = {"status": "invalid", "labels": None, "dist": None, "rec": None, "h": None, "es": None, "av": None}
    Bx = ref_exact(B)
    es = [ref_exact(v) for v in est]
    if Bx is None or any(v is None for v in es):
        return out
    if Bx < 0:                          # amended in round 15: a negative bound is refused (code since e8c7519)
        return out
    out["es"] = es
    if values is not None:
        av = [ref_exact(v) for v in read_values(values)]
        if not av or any(v is None for v in av):
            return out
        av.sort()
        h = min(b - a for a, b in zip(av, av[1:])) / 2 if len(av) > 1 else None
        labels = []
        for x in es:
            dmin = min(abs(a - x) for a in av)
            labels.append(next(a for a in av if abs(a - x) == dmin))
        out["av"] = av
    else:
        Lx = ref_exact(lattice)
        if Lx is None or Lx <= 0:
            return out
        h = Lx / 2
        labels = [round_half_even(x / Lx) * Lx for x in es]
    dist = [abs(a - x) for a, x in zip(labels, es)]
    out.update(labels=labels, dist=dist, h=h)
    if not ((h is None or Bx < h) and all(d <= Bx for d in dist)):
        out["status"] = "no"
        return out
    rec = [nearest64(v) for v in labels]
    if any(math.isinf(v) for v in rec):
        out["status"] = "overflow"
        return out
    out.update(status="ok", rec=rec)
    return out


def decision_agrees(dec, ref, uses_values):
    ok = bool(dec.get("ok"))
    st = ref["status"]
    if st in ("invalid", "overflow"):
        return (not ok) and bool(dec.get("reason"))
    good = ok == (st == "ok")
    exact = dec.get("exact")
    if exact is None or len(exact) != len(ref["labels"]):
        return False
    labs = [Fraction(a) for a in exact]
    if uses_values and st != "ok":
        good = good and all(a in ref["av"] and abs(a - x) == d for a, x, d in zip(labs, ref["es"], ref["dist"]))
    else:
        good = good and labs == ref["labels"]
    if st == "ok":
        vals = dec.get("values")
        good = good and vals is not None and len(vals) == len(ref["rec"]) and all(
            isinstance(v, float) and v == r for v, r in zip(vals, ref["rec"]))
    return good


def record_agrees(dec, ref):
    rec = {}
    eigenspace._record_labels(rec, dec)
    if rec.get("certified_values") != ref["rec"]:
        return False
    if any(Fraction(v) != x for v, x in zip(ref["rec"], ref["labels"])):
        return rec.get("certified_values_exact") == [str(x) for x in ref["labels"]]
    return "certified_values_exact" not in rec


def consequence_holds(ref, Bx, Lx):
    for x, lab in zip(ref["es"], ref["labels"]):
        if ref["av"] is not None:
            cands = ref["av"]
        else:
            q = x / Lx
            k0 = q.numerator // q.denominator
            cands = [k * Lx for k in range(k0 - 2, k0 + 3)]
        if any(abs(c - x) <= Bx and c != lab for c in cands):
            return False
    return True


def legacy_fires(est, B, Lx, ref):
    """The 3.3.1 decision (binary64 differences, est / lattice rounded to nearest) against the exact one."""
    try:
        Lf, Bf = float(Lx), float(B)
    except (OverflowError, TypeError, ValueError):
        return None
    if not (math.isfinite(Lf) and Lf > 0 and math.isfinite(Bf)):
        return None
    with np.errstate(all="ignore"):
        e = np.asarray(est, dtype=float)
        snapped = np.round(e / Lf) * Lf
        ok = bool(Bf < Lf / 2) and bool(np.all(np.abs(snapped - e) <= Bf))
    if ok != (ref["status"] == "ok"):
        return True
    return ok and any(float(a) != b for a, b in zip(snapped, ref["rec"]))


def choose_B(rng, d, h):
    opts = [0.0, -0.0, -TINY, TINY, 3e-17, 1e-12, 0.4, INF, math.nan, OMEGA]
    nb = nearest64(d)
    if math.isfinite(nb):
        opts += [nb, nb, nb, succ(nb), pred(nb)]
    if h is not None and h > 0:
        nh = nearest64(h)
        if math.isfinite(nh):
            opts += [nh, pred(nh), succ(nh), nearest64(h * Fraction(rng.randint(0, 999), 1000))]
    return rng.choice(opts)


def est_near(rng, targets):
    t = rng.choice(targets)
    r = rng.random()
    if 0.3 <= r < 0.6:
        t = t + t * Fraction(rng.randint(-1000, 1000), 10 ** rng.randint(3, 18))
    elif r >= 0.6:
        t = t + Fraction(rng.randint(-3, 3), SCALE)
    e = nearest64(t)
    for _ in range(rng.randint(0, 2)):
        e = float(np.nextafter(e, rng.choice([INF, -INF])))
    return e if math.isfinite(e) else rng.choice([OMEGA, -OMEGA])


def gen_X_case(rng, lattices, values_pool):
    lattice = values = None
    if rng.random() < 0.35:
        values = [rng.choice(values_pool) for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4, 5]))]
        if rng.random() < 0.05:
            values.append(rng.choice([math.nan, Decimal("NaN"), Decimal("1E+2001"), "0.1", INF]))
        if rng.random() < 0.15:
            lattice = rng.choice(lattices)
        cs = sorted(c for c in (ref_exact(v) for v in read_values(values)) if c is not None)
        targets = cs + [(a + b) / 2 for a, b in zip(cs, cs[1:])] or [Fraction(0)]
    else:
        if rng.random() < 0.03:
            lattice = rng.choice([0, -1, 0.0, Fraction(-1, 3), math.nan, "1"])
        else:
            lattice = rng.choice(lattices)
        Lx = ref_exact(lattice)
        targets = [Fraction(1), Fraction(0)]
        if Lx is not None and Lx > 0:
            kmax = max(1, min(10 ** 6, int(Fraction(10 ** 300) / Lx)))
            targets = []
            for _ in range(3):
                k = rng.randint(-kmax, kmax)
                targets += [k * Lx, (k + Fraction(1, 2)) * Lx]
    g = rng.choice([0, 1, 1, 2, 3, 4])
    est = [est_near(rng, targets) if rng.random() > 0.08 else rng.choice(SPECIAL_E) for _ in range(g)]
    pre = ref_decision(est, 0.0, lattice=lattice, values=values)
    d = max(pre["dist"]) if pre["dist"] else Fraction(0)
    B = choose_B(rng, d, pre["h"])
    wrap = rng.choice(["float", "np", "array"])
    if wrap == "np":
        B = np.float64(B)
    elif wrap == "array":
        B = np.array(B)
    return est, B, lattice, values


def fixed_X_cases():
    om = Fraction(OMEGA)
    third = nearest64(Fraction(1, 3))
    d3 = nearest64(abs(Fraction(1, 3) - Fraction(third)))
    out = [
        ([OMEGA], OMEGA / 2, Fraction(3, 2) * om, None),            # condition holds, the label is beyond the range
        ([OMEGA], math.ldexp(1.0, 969), None, [om + (1 << 969)]),   # the label rounds to Omega
        ([OMEGA], math.ldexp(1.0, 970), None, [om + (1 << 970)]),   # the label rounds to +inf (tie at threshold)
        ([0.5, 1.5, 2.5], 0.5, 1, None),                            # B = h
        ([0.5, 1.5, 2.5], pred(0.5), 1, None),                      # ties to even, |label - e| = h > B
        ([1.0, 2.0, -3.0], pred(0.5), 1, None),                     # B = pred(h)
        ([TINY], 0.0, Decimal("1E-2000"), None),
        ([TINY], 0.0, Decimal("1E-2001"), None),
        ([1.0], 0.1, Decimal("1E+2001"), None),
        ([], 0.05, 0.1, None),
        ([], pred(0.05), 0.1, None),
        ([], 0.05, Fraction(1, 10), None),
        ([1.0], 0.1, 0, None),
        ([1.0], 0.1, -1, None),
        ([1.0], 0.1, None, []),
        ([1.0, 2.0], 0.1, 0.5, [1, 2]),
        ([0.3], 3e-17, 0.1, None),
        ([0.3], 3e-17, Fraction(1, 10), None),
        ([0.3], 3e-17, Decimal("0.1"), None),
        ([1.0], 0.0, None, [1.0, Fraction(1)]),
        ([1.0], -0.0, None, [1.0]),
        ([1.0], math.nan, 1, None),
        ([INF], 0.1, 1, None),
        ([1.0], 0.1, None, [math.nan]),
        ([1.0], 0.1, None, ["1"]),
        ([2.0], 0.25, np.array(0.5), None),
        ([2.0], 0.25, np.int64(2), None),
        ([0.2], 0.01, np.float32(0.1), None),
    ]
    for B in (d3, succ(d3), pred(d3)):
        out.append(([third], B, Fraction(1, 3), None))
    return out


def evaluate_X(t, est, B, lattice, values):
    dec = eigenspace._label_decision(np.asarray(est, dtype=float), B, lattice=lattice, allowed_values=values)
    ref = ref_decision(est, B, lattice=lattice, values=values)
    info = f"est={est!r:.40} B={B!r:.24} L={lattice!r:.20} V={values!r:.24}"
    t.check("X-decision", decision_agrees(dec, ref, values is not None), info)
    if ref["status"] == "ok" and dec.get("ok"):
        t.check("X-record", record_agrees(dec, ref), info)
        Lx = ref_exact(lattice) if values is None else None
        t.check("X-consequence", consequence_holds(ref, ref_exact(B), Lx), info)
    if values is None and ref["status"] in ("ok", "no", "overflow"):
        fired = legacy_fires(est, B, ref_exact(lattice), ref)
        if fired is not None:
            t.control("X-legacy-binary64-decision", fired)


def run_X(t, rng, count):
    for est, B, lattice, values in fixed_X_cases():
        evaluate_X(t, est, B, lattice, values)
    lattices, pool = lattice_pool(), value_pool()
    for _ in range(count):
        evaluate_X(t, *gen_X_case(rng, lattices, pool))


# ------------------------------------------------------------------------------------------------------ Lemma A
def a_fixed():
    om = Fraction(OMEGA)
    out = [0, 1, 2, 3, 6, 18, (1 << 53) + 1, (1 << 60) + 3, 1 << 1023, 1 << 1024, 1 << 1100, -1, -0.0, 0.0, 0.5,
           TINY, OMEGA, INF, -INF, math.nan, Fraction(1, 3), om + 1, om + (1 << 970), om - 1, Decimal("0.1"),
           Decimal("1E-400"), Decimal("-1E-400"), Decimal("-0"), Decimal("1E+309"), Decimal("NaN"),
           Decimal("Infinity"), Decimal("-Infinity"), np.int64(7), np.uint64((1 << 64) - 1), np.float32(0.1),
           np.float16(3.0), np.array(5.0), np.array(3), True, np.bool_(True), "3", 1 + 0j, None,
           np.timedelta64(1, "s"), np.float64(-2.0), Fraction(-1, 7)]
    if np.finfo(np.longdouble).nmant > 52:
        out.append(np.longdouble(1) / np.longdouble(3))
    return out


def a_random(rng):
    k = rng.randrange(7)
    if k == 0:
        return math.ldexp(1.0 + rng.random(), rng.randint(-1074, 1023))
    if k == 1:
        return rng.getrandbits(rng.randint(1, 1100))
    if k == 2:
        return Fraction(rng.getrandbits(80) + 1, rng.getrandbits(60) + 1)
    if k == 3:
        return Decimal(f"{rng.randint(0, 10 ** 12)}E{rng.randint(-420, 300)}")
    if k == 4:
        return rng.choice([np.float32(rng.random() * 1e30), np.int64(rng.getrandbits(62)), np.array(rng.random())])
    if k == 5:
        return math.ldexp(float(rng.randint(1, 1 << 20)), -1074 + rng.randint(0, 60))
    return -math.ldexp(1.0 + rng.random(), rng.randint(-1074, 1023))


def a_category(x):
    """('value', v) for a real number 0 <= v <= Omega in the types of Lemma C, else ('inf', None)."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if x is None or isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64, str, complex)):
        return "inf", None
    if isinstance(x, Decimal):
        if not x.is_finite():
            return "inf", None
        v = Fraction(x)
    elif isinstance(x, np.integer):
        v = Fraction(int(x))
    elif isinstance(x, np.floating):
        if not np.isfinite(x):
            return "inf", None
        if np.dtype(x.dtype).itemsize <= 8:
            v = Fraction(float(x))
        else:
            p, q = x.as_integer_ratio()
            v = Fraction(int(p), int(q))
    elif isinstance(x, float):
        if not math.isfinite(x):
            return "inf", None
        v = Fraction(x)
    elif isinstance(x, (int, Fraction)):
        v = Fraction(x)
    else:
        return "inf", None
    if v < 0 or v > Fraction(OMEGA):
        return "inf", None
    return "value", v


def faithful(r, exact):
    """r is one of the two binary64 numbers next to exact (r = exact when exact is a binary64 number)."""
    if not math.isfinite(r):
        return False
    fr = Fraction(r)
    if fr == exact:
        return True
    return Fraction(pred(r)) < exact < fr or fr < exact < Fraction(succ(r))


def run_A(t, rng, count):
    for c in a_fixed() + [a_random(rng) for _ in range(count)]:
        cat, v = a_category(c)
        r = fp.umin_term(c)
        info = f"c={c!r:.50} result={r!r}"
        if cat == "inf":
            t.check("A-infinite-when-refused-or-above-Omega", r == INF, info)
            continue
        ok = isinstance(r, (float, np.floating)) and not math.isnan(r) and (r == INF or Fraction(float(r)) >= v * UMIN)
        t.check("A-bound", ok, info)
        if type(c) is float and math.isfinite(c) and c >= 0:
            lo = math.ldexp(c, -1075)
            t.check("A-ldexp-faithful (assumption)", faithful(lo, Fraction(c) * UMIN), info)
            t.control("A-ldexp-without-ULP_MIN", Fraction(lo) < Fraction(c) * UMIN)


# ------------------------------------------------------------------------------------------------------ Lemma I
def rand_entry(rng, family):
    sign = rng.choice([1.0, -1.0])
    if family == "subnormal":
        return sign * rng.randint(0, 1 << 20) * TINY
    if family == "normal":
        return sign * math.ldexp(1.0 + rng.random(), rng.randint(-1000, 1000))
    if family == "moderate":
        return sign * rng.random()
    if family == "huge":
        return sign * math.ldexp(1.0 + rng.random(), rng.randint(1000, 1023))
    return rand_entry(rng, rng.choice(["subnormal", "normal", "moderate"]))


def store(rng, A, kinds=("dense", "csr", "coo-explicit-zeros")):
    kind = rng.choice(kinds)
    if kind == "dense":
        return A
    if kind == "csr":
        return sp.csr_matrix(A)
    r, c = np.nonzero(A)
    zr, zc = np.nonzero(A == 0)
    pick = np.array([k for k in range(len(zr)) if rng.random() < 0.2], dtype=np.int64)
    rows = np.concatenate([r, zr[pick]]).astype(np.int64)
    cols = np.concatenate([c, zc[pick]]).astype(np.int64)
    data = np.concatenate([A[r, c], np.zeros(len(pick), dtype=A.dtype)])
    return sp.coo_matrix((data, (rows, cols)), shape=A.shape)


def gen_W(rng):
    nrows, cols = rng.randint(1, 5), rng.randint(1, 48)
    fam = rng.choice(["subnormal", "normal", "moderate", "mixed", "tie", "tie", "huge"])
    cplx = fam != "tie" and rng.random() < 0.4
    density = rng.choice([1.0, 0.5, 0.2])
    D = np.zeros((nrows, cols), dtype=complex if cplx else float)
    for i in range(nrows):
        if fam == "tie":                                   # 2^e followed by terms of half an ulp of 2^e
            e = rng.randint(-1021, 1000)
            D[i, 0] = math.ldexp(1.0, e)
            D[i, 1:rng.randint(1, cols) + 1] = math.ldexp(1.0, e - 53)
            continue
        for j in range(cols):
            if rng.random() < density:
                D[i, j] = complex(rand_entry(rng, fam), rand_entry(rng, fam)) if cplx else rand_entry(rng, fam)
    return fam, D, store(rng, D)


def evaluate_I(t, fam, D, W):
    res = float(fp.inf_norm_upper(W))
    rows = [[v for _, v in r] for r in nz_rows(D)]
    info = f"family={fam} shape={D.shape} storage={type(W).__name__} result={res!r}"
    if math.isnan(res):
        t.check("I-row-sums", False, info)
    elif res == INF:
        t.check("I-row-sums", True)
    else:
        v = rows_vs(rows, Fraction(res) * SCALE)
        t.check("I-row-sums", None if v == 0 else v < 0, info)
    if not np.iscomplexobj(D):
        with np.errstate(all="ignore"):
            plain = float(np.abs(D).sum(axis=1).max()) if D.size else 0.0
        if math.isfinite(plain):
            t.control("I-plain-row-sum", rows_vs(rows, Fraction(plain) * SCALE) > 0)


def run_I(t, rng, count):
    u = math.ldexp(1.0, -53)
    for D in (np.array([[1.0, u, u]]), np.array([[math.ldexp(1.0, -1000), math.ldexp(1.0, -1053)] * 3])):
        evaluate_I(t, "fixed", D, D)
    for _ in range(count):
        evaluate_I(t, *gen_W(rng))


# ------------------------------------------------------------------------------------------------------ Lemma K
def herm_matrix(rng, n, comp, cplx, density):
    A = np.zeros((n, n), dtype=complex if cplx else float)
    for i in range(n):
        for j in range(i, n):
            if rng.random() > density:
                continue
            re = comp()
            if i == j:
                A[i, i] = re
            elif cplx:
                im = comp() if rng.random() < 0.7 else 0.0
                A[i, j] = complex(re, im)
                A[j, i] = complex(re, -im)
            else:
                A[i, j] = A[j, i] = re
    return A


def perturb(rng, A):
    A = A.copy()
    i, j = rng.sample(range(A.shape[0]), 2)
    v = A[i, j]
    A[i, j] = complex(succ(v.real), v.imag) if np.iscomplexobj(A) else succ(v)
    return A


def special_K(fam, n, p, q, a_mult, b_mult, cplx):
    dt = complex if cplx else float
    a = a_mult * math.ldexp(1.0, -p)
    b = b_mult * math.ldexp(1.0, -q)
    up = np.triu(np.ones((n, n)), 1)
    H = a * 1j * (up - up.T) if cplx else a * (up + up.T)
    S = np.diag([b if i % 2 == 0 else -b for i in range(n)]).astype(dt)
    return fam, np.asarray(H, dtype=dt), S


def gen_K(rng):
    fam = rng.choice(["underflow", "underflow", "normal", "mixed", "huge", "pair", "ring"])
    cplx = rng.random() < 0.4
    if fam == "pair":                                      # H = [[0, a], [a, 0]], S = diag(b, -b), ab near 2^-1076
        p = rng.randint(400, 680)
        q = 1075 + rng.choice([-1, 0, 0, 1]) - p
        return special_K(fam, 2, p, q, rng.choice([1.0, 1.5, 3.0]), rng.choice([1.0, 1.5, 0.75]), cplx)
    if fam == "ring":
        p = rng.randint(400, 680)
        return special_K(fam, rng.randint(4, 16), p, 1075 - p, 1.0, 1.0, cplx)
    n = rng.randint(2, 9)
    density = rng.choice([1.0, 0.6, 0.3])
    p = rng.randint(100, 975)
    q = 1075 + rng.randint(-2, 2) - p

    def comp_h():
        sign = rng.choice([1.0, -1.0])
        if fam == "underflow":
            return sign * rng.choice([1, 3, 5, 7]) * math.ldexp(1.0, -p)
        if fam == "normal":
            return sign * math.ldexp(1.0 + rng.random(), rng.randint(-20, 20))
        if fam == "huge":
            return sign * math.ldexp(1.0 + rng.random(), rng.randint(500, 520))
        return rand_entry(rng, "mixed")

    def comp_s():
        if fam == "underflow":
            return rng.choice([1.0, -1.0]) * rng.choice([1, 3, 5, 7]) * math.ldexp(1.0, -q)
        return comp_h()

    H = herm_matrix(rng, n, comp_h, cplx, density)
    S = herm_matrix(rng, n, comp_s, cplx and rng.random() < 0.7, density)
    return fam, H, S


def is_herm(rows):
    d = {(i, j): v for i, r in enumerate(rows) for j, v in r}
    return all(d.get((j, i)) == (v[0], -v[1]) for (i, j), v in d.items())


def exact_commutator_rows(Hr, Sr):
    """Rows of HS - SH (exact), entries as pairs in units of 2^-2148."""
    out = []
    for i in range(len(Hr)):
        acc = {}
        for k, h in Hr[i]:
            for j, s in Sr[k]:
                p = cmul(h, s)
                a = acc.get(j, (0, 0))
                acc[j] = (a[0] + p[0], a[1] + p[1])
        for k, s in Sr[i]:
            for j, h in Hr[k]:
                p = cmul(s, h)
                a = acc.get(j, (0, 0))
                acc[j] = (a[0] - p[0], a[1] - p[1])
        out.append(list(acc.values()))
    return out


def overflow_certain(Hr, Sr):
    """Some stored product |H_ik S_kj| is at least 2 Omega (real data), so fl(HS) has a non-finite entry."""
    colmax = [0] * len(Hr)
    for r in Hr:
        for k, v in r:
            colmax[k] = max(colmax[k], abs(v[0]))
    limit = 2 * fsc(OMEGA) * SCALE
    return any(colmax[k] * max((abs(v[0]) for _, v in Sr[k]), default=0) >= limit for k in range(len(Hr)))


def zero_umin(count):
    return 0.0


def commutator_bound_without_umin(H, S):
    owner = davis_kahan if hasattr(davis_kahan, "umin_term") else fp
    saved = owner.umin_term
    owner.umin_term = zero_umin
    try:
        return davis_kahan.commutator_bound(H, S)
    finally:
        owner.umin_term = saved


def evaluate_K(t, fam, H, S, Hs, Ss):
    res = davis_kahan.commutator_bound(Hs, Ss)
    bound = float(res["bound"])
    Hr, Sr = nz_rows(H), nz_rows(S)
    cplx = np.dtype(H.dtype).kind == "c" or np.dtype(S.dtype).kind == "c"
    info = f"family={fam} n={H.shape[0]} complex={cplx} bound={bound!r}"
    if not (is_herm(Hr) and is_herm(Sr)):
        t.check("K-infinite-when-not-Hermitian", bound == INF, info)
        return
    rows = exact_commutator_rows(Hr, Sr)
    unit = SCALE * SCALE
    if math.isnan(bound):
        t.check("K-bound", False, info)
    elif bound == INF:
        t.check("K-bound", True)
    else:
        v = rows_vs(rows, Fraction(bound) * unit)
        t.check("K-bound", None if v == 0 else v < 0, info)
        wH = max([len(r) for r in Hr] + [1])
        wS = max([len(r) for r in Sr] + [1])
        need = 2 * wH * wS * (8 if cplx else 3) * UMIN
        tu = float(res["underflow_term"])
        t.check("K-underflow-term", tu == INF or Fraction(tu) >= need, info)
    if fam == "huge" and not cplx and overflow_certain(Hr, Sr):
        t.check("K-infinite-when-a-product-overflows", bound == INF, info)
    b0 = float(commutator_bound_without_umin(Hs, Ss)["bound"])
    if math.isfinite(b0):
        t.control("K-without-umin_term", rows_vs(rows, Fraction(b0) * unit) > 0)
    comp = float(res["computed_inf_norm"])
    if math.isfinite(comp):
        t.control("K-computed-inf-norm-only", rows_vs(rows, Fraction(comp) * unit) > 0)


def run_K(t, rng, count):
    for cplx in (False, True):
        for n in (2, 4, 8):
            fam, H, S = special_K("fixed-ring", n, 500, 575, 1.0, 1.0, cplx)
            evaluate_K(t, fam, H, S, H, sp.csr_matrix(S))
    for _ in range(count):
        fam, H, S = gen_K(rng)
        if rng.random() < 0.1:
            if rng.random() < 0.5:
                H = perturb(rng, H)
            else:
                S = perturb(rng, S)
        evaluate_K(t, fam, H, S, store(rng, H), store(rng, S))


# ------------------------------------------------------------------------------------------------------ Lemma F
def psd_herm(A):
    """All principal minors of the Hermitian g x g matrix A (g <= 3, exact entries) are non-negative."""
    g = len(A)
    d = [A[i][i][0] for i in range(g)]
    if any(x < 0 for x in d):
        return False
    for i in range(g):
        for j in range(i + 1, g):
            b = A[i][j]
            if d[i] * d[j] < b[0] * b[0] + b[1] * b[1]:
                return False
    if g == 3:
        b, c, f = A[0][1], A[0][2], A[1][2]
        bf = cmul(b, f)
        re = bf[0] * c[0] + bf[1] * c[1]                  # Re(b f conj(c))
        det = (d[0] * d[1] * d[2] + 2 * re - d[0] * (f[0] ** 2 + f[1] ** 2) - d[1] * (c[0] ** 2 + c[1] ** 2)
               - d[2] * (b[0] ** 2 + b[1] ** 2))
        if det < 0:
            return False
    return True


def f_evaluate(Sst, X):
    """True or False for the bound of Lemma F; 'skip-eta' when eta >= 1, 'nonfinite' when M-hat is not finite."""
    n, g = X.shape
    with np.errstate(all="ignore"):
        Mh = X.conj().T @ (Sst @ X)
        Mh = np.asarray((Mh + Mh.conj().T) / 2)
    Sr = nz_rows(Sst)
    Xi = [[csc(X[i, a]) for a in range(g)] for i in range(n)]
    s2 = SCALE * SCALE
    frob2 = 0
    for a in range(g):
        for b in range(g):
            re = im = 0
            for i in range(n):
                p = cmul(cconj(Xi[i][a]), Xi[i][b])
                re += p[0]
                im += p[1]
            if a == b:
                re -= s2
            frob2 += re * re + im * im
    eta = sqrt_enclosure(frob2, 80)[1] / s2                # eta >= ||X^H X - I||_F >= ||X^H X - I||_2
    if eta >= 1:
        return "skip-eta"
    if not np.all(np.isfinite(Mh)):
        return "nonfinite"
    cplx = np.iscomplexobj(X) or np.dtype(Sst.dtype).kind == "c"
    wS = int(np.diff(sp.csr_matrix(Sst).indptr).max()) if sp.issparse(Sst) else n
    k = wS + n + (8 if cplx else 4)
    gam = Fraction(k, (1 << 53) - k) * (2 if cplx else 1)
    s_r = max((sum((sqrt_enclosure(v[0] * v[0] + v[1] * v[1], 80)[1] for _, v in row), Fraction(0))
               for row in Sr), default=Fraction(0)) / SCALE        # S_r >= ||S||_inf
    R = gam * s_r * (1 + eta) * g * (1 << 3222)
    Y = [[(0, 0)] * g for _ in range(n)]
    for i in range(n):
        for a in range(g):
            re = im = 0
            for j, s in Sr[i]:
                p = cmul(s, Xi[j][a])
                re += p[0]
                im += p[1]
            Y[i][a] = (re, im)
    Dm = []
    for a in range(g):
        row = []
        for b in range(g):
            re = im = 0
            for i in range(n):
                p = cmul(cconj(Xi[i][a]), Y[i][b])
                re += p[0]
                im += p[1]
            mh = csc(Mh[a, b])
            row.append(((mh[0] << 2148) - re, (mh[1] << 2148) - im))
        Dm.append(row)
    if any(Dm[a][b] != cconj(Dm[b][a]) for a in range(g) for b in range(g)):
        return False
    minus = [[((R if a == b else 0) - Dm[a][b][0], -Dm[a][b][1]) for b in range(g)] for a in range(g)]
    plus = [[((R if a == b else 0) + Dm[a][b][0], Dm[a][b][1]) for b in range(g)] for a in range(g)]
    return psd_herm(minus) and psd_herm(plus)


def gen_X_vectors(rng, nprng, n, g, cplx):
    A = nprng.standard_normal((n, g))
    if cplx:
        A = A + 1j * nprng.standard_normal((n, g))
    X = np.array(np.linalg.qr(A)[0])
    mode = rng.choice(["qr", "tiny", "unit", "scaled"])

    def tiny(focus):
        k = rng.randint(174, 177) if focus else rng.choice([rng.randint(150, 330), rng.randint(330, 1074)])
        return rng.choice([1.0, -1.0]) * rng.choice([1.0, 1.25, 1.5, 1.75]) * math.ldexp(1.0, -k)

    if mode == "tiny":
        frac = rng.choice([0.2, 0.5, 0.8])
        for i in range(n):
            for a in range(g):
                if rng.random() < frac:
                    focus = rng.random() < 0.5
                    X[i, a] = complex(tiny(focus), tiny(focus) if rng.random() < 0.5 else 0.0) if cplx else tiny(focus)
    elif mode == "unit":
        X = np.zeros((n, g), dtype=X.dtype)
        for a in range(g):
            for i in range(n):
                X[i, a] = 1.0 if i == a else (complex(tiny(True), tiny(True)) if cplx else tiny(True))
    elif mode == "scaled":
        X = X * (1.0 + 0.3 * rng.random())
    return X


def gen_F_case(rng, nprng):
    n = rng.randint(2, 24)
    g = rng.randint(1, min(3, n))
    cplx_s, cplx_x = rng.random() < 0.4, rng.random() < 0.4
    density = rng.choice([1.0, 0.6, 0.3])
    top = 1000 if rng.random() < 0.05 else 40

    def comp():
        sign = rng.choice([1.0, -1.0])
        if rng.random() < 0.3:
            return sign * T900
        return sign * math.ldexp(1.0 + rng.random(), rng.randint(-900, top))

    S = herm_matrix(rng, n, comp, cplx_s, density)
    X = gen_X_vectors(rng, nprng, n, g, cplx_x)
    Sst = store(rng, S, kinds=("dense", "csr"))
    info = f"n={n} g={g} complex S={cplx_s} X={cplx_x} storage={type(Sst).__name__}"
    return Sst, X, info


def run_F(t, rng, nprng, count):
    skipped = {"skip-eta": 0, "nonfinite": 0}
    for _ in range(count):
        Sst, X, info = gen_F_case(rng, nprng)
        r = f_evaluate(Sst, X)
        if isinstance(r, str):
            skipped[r] += 1
            continue
        t.check("F-bound", r, info)
    t.notes.append(f"Lemma F cases outside the hypotheses, not counted: eta >= 1: {skipped['skip-eta']}, "
                   f"M-hat not finite: {skipped['nonfinite']}")
    X = np.full((256, 1), 1.0 / 16)
    for k in [5000] + [rng.randint(1000, 9000) for _ in range(3)]:
        for S in (np.eye(256) * (k * TINY), sp.identity(256, format="csr") * (k * TINY)):
            t.control("F-subnormal-S", f_evaluate(S, X) is False)
    t.control("F-nonfinite-M", f_evaluate(np.array([[OMEGA]]), np.array([[1.0]])) == "nonfinite")
    cases = exceeded = 0
    for _ in range(20):
        S = np.diag([1.0] + [rng.randint(1, 1 << 12) * TINY for _ in range(7)])
        r = f_evaluate(S, gen_X_vectors(rng, nprng, 8, 1, False))
        if not isinstance(r, str):
            cases += 1
            exceeded += int(r is False)
    t.notes.append(f"explore F outside the hypothesis on S (one entry 1, the others subnormal; not counted): "
                   f"cases {cases}, bound exceeded {exceeded}")


# ------------------------------------------------------------------------------------ corollaries S4' and C12'
def ec_stub(members):
    return types.SimpleNamespace(members=list(members), sin_theta=0.0, eta=0.0, separation=1.0, quantum_numbers={})


def guarded(t, name, fn, *args):
    try:
        ok = bool(fn(*args))
    except Exception as exc:  # a check that cannot run is not passed
        t.check(name, False, f"{type(exc).__name__}: {exc}")
        return
    t.check(name, ok, f"{fn.__name__}{args!r:.80}")


def scan_agrees(scan, S, expected):
    return bool(scan([("S", S)])) == expected


def cqn_status(S, X, members, status, code, kwargs):
    rec = eigenspace.certify_quantum_numbers(ec_stub(members), X, S, "S", **kwargs)
    return rec.get("status") == status and (code is None or rec.get("reason_code") == code)


def asl_status(S, X, members, status, code, kwargs):
    rec = davis_kahan.approximate_symmetry_label(ec_stub(members), X, S, "S", 0.0, [Fraction(0), Fraction(0)],
                                                 **kwargs)
    return rec.get("status") == status and (code is None or rec.get("reason_code") == code)


def labels_recorded(which, lattice, label):
    S, X = np.diag([0.1, 0.2, 0.3]), np.eye(3)
    if which == "S4":
        rec = eigenspace.certify_quantum_numbers(ec_stub([2]), X, S, "S", lattice=lattice,
                                                 commutation_certified=True)
    else:
        rec = davis_kahan.approximate_symmetry_label(ec_stub([2]), X, S, "S", 0.0, [Fraction(0), Fraction(0)],
                                                     lattice=lattice)
    want = nearest64(label)
    ok = rec.get("status") == "CERTIFIED" and rec.get("certified_values") == [want]
    if Fraction(want) != label:
        return ok and rec.get("certified_values_exact") == [str(label)]
    return ok and "certified_values_exact" not in rec


def run_integration(t):
    scan = getattr(eigenspace, "underflow_scan", None) or getattr(fp, "underflow_scan", None)
    t950 = math.ldexp(1.0, -950)
    flag = [np.array([[1.0, 0.0], [0.0, pred(T900)]]), np.array([[TINY]]),
            np.array([[1.0, complex(1.0, t950)], [complex(1.0, -t950), 1.0]]),
            sp.csr_matrix(np.diag([1.0, math.ldexp(1.0, -1000)]))]
    accept = [np.array([[T900, 0.0], [0.0, 1.0]]), np.array([[1.0, complex(T900, 1.0)], [complex(T900, -1.0), 1.0]]),
              sp.csr_matrix(np.diag([T900, -T900])), np.zeros((2, 2))]
    if scan is None:
        t.check("S4'-underflow_scan-present", False, "no underflow_scan in eigenspace or fp")
    else:
        for S in flag:
            guarded(t, "S4'-scan-flags-a-component-below-2^-900", scan_agrees, scan, S, True)
        for S in accept:
            guarded(t, "S4'-scan-accepts-components-at-least-2^-900", scan_agrees, scan, S, False)
    om, one = np.array([[OMEGA]]), np.array([[1.0]])
    small = np.diag([1.0, t950])
    cert = {"lattice": 1.0, "commutation_certified": True}
    guarded(t, "S4'-nonfinite-M-is-INCONCLUSIVE", cqn_status, om, one, [0], "INCONCLUSIVE", None, cert)
    guarded(t, "S4'-nonfinite-M-is-INCONCLUSIVE", cqn_status, om, one, [0], "INCONCLUSIVE", None,
            dict(cert, underflow_check=False))
    guarded(t, "S4'-scan-of-S-gives-UNDERFLOW_RISK", cqn_status, small, np.eye(2), [0], "INCONCLUSIVE",
            "UNDERFLOW_RISK", cert)
    guarded(t, "C12'-nonfinite-M-is-INCONCLUSIVE", asl_status, om, one, [0], "INCONCLUSIVE", None, {"lattice": 1.0})
    guarded(t, "C12'-nonfinite-M-is-INCONCLUSIVE", asl_status, om, one, [0], "INCONCLUSIVE", None,
            {"lattice": 1.0, "underflow_check": False})
    guarded(t, "C12'-scan-of-S-gives-UNDERFLOW_RISK", asl_status, small, np.eye(2), [0], "INCONCLUSIVE",
            "UNDERFLOW_RISK", {"lattice": 1.0})
    for which in ("S4", "C12"):
        name = f"{which}'-labels-recorded-exactly"
        guarded(t, name, labels_recorded, which, Fraction(1, 10), Fraction(3, 10))
        guarded(t, name, labels_recorded, which, 0.1, 3 * Fraction(0.1))
        guarded(t, name, labels_recorded, which, Decimal("0.1"), Fraction(3, 10))


# ---------------------------------------------------------------------------------------------------------- main
def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Adversarial checks of docs/proofs/labels_underflow.md (D-12).")
    parser.add_argument("--cases", type=int, default=300, help="random cases per family (default 300)")
    parser.add_argument("--seed", type=int, default=20261208, help="seed of the random generators")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)
    print("# adversarial_labels_underflow.py (independent re-derivation, rule D-12)")
    print(f"# commit: {git_commit()}")
    print(f"# python: {sys.version.split()[0]}, numpy: {np.__version__}, scipy: {scipy.__version__}")
    print(f"# seed: {args.seed}, cases: {args.cases}")
    print("# reference amended in round 15: ref_decision refuses B < 0 (the code does since e8c7519); before the")
    print("# amendment the X-decision check reported 209 violations at 238c4aa and d890d02, all with B < 0")
    t = Tally()
    run_X(t, rng, 10 * args.cases)
    run_A(t, rng, 5 * args.cases)
    run_I(t, rng, args.cases)
    run_K(t, rng, args.cases)
    run_F(t, rng, nprng, args.cases)
    run_integration(t)
    n_viol, not_fired = t.report()
    print(f"violations: {n_viol}, controls not fired: {not_fired}")
    return 1 if n_viol or not_fired else 0


if __name__ == "__main__":
    sys.exit(main())
