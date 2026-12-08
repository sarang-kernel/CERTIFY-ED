"""Computational verification of docs/proofs/s4_quantum-numbers.md, in exact rational arithmetic (fractions.Fraction).

Checked, with no rounding anywhere in the checks:
  Lemma N  fp.mul_up, mul_down, div_up, add_up, add_down, sub_down bound the exact product, quotient, sum, difference
           (operands: random bit patterns of finite binary64 numbers, both signs, subnormals and huge values included,
           so that results underflow and overflow);
  Lemma G  fp.gamma_dot_up(n, c) >= the exact gamma_m (2 gamma_{n+4} for complex arithmetic) and > fp.gamma_dot;
  Lemma Q  q = div_up(eta, sub_down(1, eta)) >= eta / (1 - eta) = 2 kappa + kappa^2, and q is finite, for 0 <= eta < 1;
  Lemma C  fp.upper_float(x) is the least binary64 number >= x for Python, NumPy, Fraction, Decimal, 0-d and wide
           values, x itself for binary64 values; refused objects and (with nonnegative=True) negatives give
           (inf, False);
  Lemma E  eigenspace.quantum_number_bound(s, eta, S, g, n, w, c, S_round=Sr) >= E = 2 s^2 S
           + eta (1 + eta)/(1 - eta) S + gamma Sr (1 + eta) g + 10 g^2 u Sr (1 + eta), or = inf (Sr a separate bound in
           half of the cases); a replica of the evaluation must agree with the
           library bit for bit, and the replica must satisfy the lemma without its final guard up() and without the
           rounding terms (so that the kappa and s terms are checked without the slack of rnd);
  Lemma V  the Lemma 5 term of variational.certify_variational (replica on random arguments, and the library on MPS
           trial states with random contraction errors, both against the exact expression).
Negative controls (each must be detected at least once, or the run fails): (a) the product rounded to nearest without
the step (Lemma N); (b) 2 kappa + kappa^2 from kappa = 1/sqrt(1 - eta) - 1 rounded to nearest (Lemma Q); (c) the 3.3.0
evaluation of the S4 bound without its rounding terms and without its guard (Lemma E); (d) the 3.3.0 evaluation of
the Lemma 5 term without its guard (Lemma V).

Usage: python docs/proofs/verify_s4_quantum-numbers.py [--cases 200000] [--seed 7]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from certify_ed.eigenspace import quantum_number_bound  # noqa: E402
from certify_ed.fp import (U, add_down, add_up, div_up, gamma_dot, gamma_dot_up, mul_down,  # noqa: E402
                           mul_up, norm2_lower, norm2_upper, sub_down)

UF = F(1, 2 ** 53)
GUARD = 1.0 + 8 * U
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


def finite_bits(rng, k, signed=True):
    v = rng.integers(0, 0x7FF0000000000000, size=k, dtype=np.uint64).view(np.float64).copy()
    if signed:
        v *= rng.choice([-1.0, 1.0], k)
    return v


def le(a, exact):          # a computed upper bound a >= exact (inf passes)
    return a == math.inf or F(a) >= exact


def ge(a, exact):          # a computed lower bound a <= exact (-inf passes)
    return a == -math.inf or F(a) <= exact


# ------------------------------------------------------------------------------------------------ Lemma N

def lemma_n(rng, k, T):
    a, b = finite_bits(rng, k), finite_bits(rng, k)
    bad = {"mul_up": 0, "mul_down": 0, "div_up": 0, "add_up": 0, "add_down": 0, "sub_down": 0}
    plain_low = 0
    nz = 0
    with np.errstate(over="ignore", under="ignore"):
        for x, y in zip(a.tolist(), b.tolist()):
            p, s, dif = F(x) * F(y), F(x) + F(y), F(x) - F(y)
            bad["mul_up"] += not le(float(mul_up(x, y)), p)
            bad["mul_down"] += not ge(float(mul_down(x, y)), p)
            bad["add_up"] += not le(float(add_up(x, y)), s)
            bad["add_down"] += not ge(float(add_down(x, y)), s)
            bad["sub_down"] += not ge(float(sub_down(x, y)), dif)
            if y != 0:
                nz += 1
                bad["div_up"] += not le(float(div_up(x, y)), F(x) / F(y))
            pr = x * y
            plain_low += math.isfinite(pr) and F(pr) < p          # (a) no step: below the exact product
    for name, v in bad.items():
        T.add(f"Lemma N {name}", nz if name == "div_up" else k, v)
    T.add("control (a) product to nearest, no step: detected", k, 0, f"below the exact product in {plain_low} cases")
    return plain_low


# ------------------------------------------------------------------------------------------------ Lemma G

def lemma_g(rng, T):
    ns = list(range(1, 2000)) + rng.integers(1, 2 ** 50, 4000).tolist()
    bad = 0
    count = 0
    for n in ns:
        for c in (False, True):
            m = n + 4 if c else n
            if m * U >= 0.5:
                continue
            exact = F(m) * UF / (1 - F(m) * UF) * (2 if c else 1)
            g = gamma_dot_up(n, c)
            bad += not (F(g) >= exact and g > gamma_dot(n, c))
            count += 1
    T.add("Lemma G gamma_dot_up >= gamma_m and > gamma_dot", count, bad)


# ------------------------------------------------------------------------------------------------ Lemma Q

def eta_cases(rng, k):
    special = [0.0, 2.0 ** -1074, 2.0 ** -1022, 2.0 ** -600, 2.0 ** -60, 2.0 ** -55, 2.0 ** -54, 2.0 ** -53,
               2.0 ** -52, 1e-17, 1e-16, 1e-8, 0.1, 0.25, 0.5, 0.75, 1.0 - 2.0 ** -30, 1.0 - 2.0 ** -52,
               1.0 - 2.0 ** -53]
    special += [hi(x) for x in special if x < 1.0 - 2.0 ** -53]
    uni = rng.uniform(0.0, 1.0, k // 2).tolist()
    logu = np.ldexp(rng.uniform(0.5, 1.0, k // 2), rng.integers(-1074, 0, k // 2).astype(np.intc)).tolist()
    return [x for x in special + uni + logu if 0.0 <= x < 1.0]


def lemma_q(rng, k, T):
    bad = 0
    old_low = 0
    worst = F(0)
    etas = eta_cases(rng, k)
    for eta in etas:
        exact = F(eta) / (1 - F(eta))
        q = hi(eta / lo(1.0 - eta))
        bad += not (math.isfinite(q) and F(q) >= exact)
        if exact > 0 and eta >= 2.0 ** -1000:
            worst = max(worst, (F(q) - exact) / exact)
        kap = 1.0 / math.sqrt(1.0 - eta) - 1.0                    # (b) the formula of 3.3.0 to nearest
        old = 2 * kap + kap ** 2
        old_low += F(old) < exact
    T.add("Lemma Q q >= eta/(1 - eta), q finite", len(etas), bad,
          f"largest relative excess {float(worst) / U:.2f} u (eta >= 2^-1000)")
    T.add("control (b) 2 kappa + kappa^2 to nearest: detected", len(etas), 0, f"below eta/(1 - eta) in {old_low} cases")
    return old_low


# ------------------------------------------------------------------------------------------------ Lemma E

def replica(s, eta, S, g, n, w, cplx, with_rnd=True, guard=True, Sr=None):
    Sr = S if Sr is None else Sr
    if not 0.0 <= eta < 1.0:
        return math.inf
    q = hi(eta / lo(1.0 - eta))
    one = hi(1.0 + eta)
    t_s = hi(2.0 * hi(s * s) * S)
    t_k = hi(hi(q * one) * S)
    tot = hi(t_s + t_k)
    if with_rnd:
        m = w + n + 4 + (4 if cplx else 0)
        nu = m * U
        gam = hi(nu / lo(1.0 - nu)) * (2.0 if cplx else 1.0)
        r1 = hi(hi(hi(gam * Sr) * one) * float(g))
        r2 = hi(hi(10.0 * g * g * U * Sr) * one)
        tot = hi(tot + hi(r1 + r2))
    b = float(tot) * GUARD + 0.0 if guard else tot
    return b if math.isfinite(b) else math.inf


def old_330(s, eta, S, g, n, w, cplx, with_rnd=False, guard=False):
    """The evaluation of 3.3.0 (eigenspace.certify_quantum_numbers before 3.3.1.dev0)."""
    kappa = 1.0 / math.sqrt(1.0 - eta) - 1.0
    rnd = 0.0
    if with_rnd:
        rnd = gamma_dot(w + n + 4, cplx) * S * (1 + eta) * g + 10 * g ** 2 * U * S * (1 + eta)
    x = 2 * s ** 2 * S + (2 * kappa + kappa ** 2) * (1 + eta) * S + rnd
    return x * GUARD + 0.0 if guard else x


def exact_e(s, eta, S, g, n, w, cplx, with_rnd=True, Sr=None):
    s, e, S_ = F(s), F(eta), F(S)
    Sr_ = S_ if Sr is None else F(Sr)
    out = 2 * s * s * S_ + e * (1 + e) / (1 - e) * S_
    if with_rnd:
        m = w + n + 4 + (4 if cplx else 0)
        gam = F(m) * UF / (1 - F(m) * UF) * (2 if cplx else 1)
        out += gam * Sr_ * (1 + e) * g + 10 * g * g * UF * Sr_ * (1 + e)
    return out


def lemma_e(rng, k, T):
    etas = eta_cases(rng, k)
    bad_lib = bad_rep = bad_noguard = bad_nornd = mism = infs = 0
    old_low = 0
    cases = 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for i, eta in enumerate(etas):
            g = int(rng.integers(1, 65))
            n = int(rng.integers(g, 10 ** 6))
            w = int(rng.integers(1, n + 1))
            cplx = bool(rng.integers(0, 2))
            s = 0.0 if i % 17 == 0 else float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(-600, 0))))
            S = float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(-500, 500))))
            if i < 40:                                             # the smallest case of round 12b, eta tiny
                g, n, w, cplx, s, S = 1, 1, 1, False, 0.0, 1.0
            elif i % 101 == 0:                                     # near the top of the range: the bound is inf
                S = float(np.ldexp(rng.uniform(0.5, 1.0), 1023))
            Sr = S if i % 2 or S > 2.0 ** 1020 else hi(S * float(rng.uniform(1.0, 4.0)))   # a separate ||S||_inf bound
            b = quantum_number_bound(s, eta, S, g, n, w, cplx, S_round=Sr)
            rb = replica(s, eta, S, g, n, w, cplx, Sr=Sr)
            mism += not (b == rb)
            E = exact_e(s, eta, S, g, n, w, cplx, Sr=Sr)
            if b == math.inf:
                infs += 1
            bad_lib += not le(b, E)
            bad_rep += not le(rb, E)
            bad_noguard += not le(replica(s, eta, S, g, n, w, cplx, guard=False, Sr=Sr), E)
            E0 = exact_e(s, eta, S, g, n, w, cplx, with_rnd=False)
            bad_nornd += not le(replica(s, eta, S, g, n, w, cplx, with_rnd=False, guard=False), E0)
            o = old_330(s, eta, S, g, n, w, cplx)
            old_low += math.isfinite(o) and F(o) < E0              # (c) 3.3.0, no rounding terms, no guard
            cases += 1
    T.add("Lemma E library >= E (or inf)", cases, bad_lib, f"inf in {infs} cases")
    T.add("Lemma E replica equals the library bit for bit", cases, mism)
    T.add("Lemma E replica >= E", cases, bad_rep)
    T.add("Lemma E replica without the final guard >= E", cases, bad_noguard)
    T.add("Lemma E replica without guard and rounding terms >= E0", cases, bad_nornd)
    T.add("control (c) 3.3.0 without rounding terms and guard: detected", cases, 0, f"below E0 in {old_low} cases")
    return old_low


# ------------------------------------------------------------------------------------------------ Lemma C

def lemma_c(rng, k, T):
    """fp.upper_float: f >= x exactly, f the least binary64 number >= x (pred(f) < x), f = x for binary64 values; the
    refused objects give (inf, False); with nonnegative=True a negative value is refused."""
    import decimal

    from certify_ed.fp import upper_float
    vals = []
    vals += [int(v) for v in rng.integers(-2 ** 62, 2 ** 62, k // 8, dtype=np.int64)]
    vals += [int(rng.integers(0, 2 ** 62)) * 2 ** int(rng.integers(0, 40)) + int(rng.integers(0, 2 ** 20))
             for _ in range(k // 8)]
    vals += [np.int64(v) for v in rng.integers(-2 ** 63, 2 ** 63 - 1, k // 8, dtype=np.int64)]
    vals += [np.uint64(v) for v in rng.integers(0, 2 ** 64 - 1, k // 8, dtype=np.uint64)]
    vals += [F(int(rng.integers(-2 ** 62, 2 ** 62)), int(rng.integers(1, 2 ** 62))) for _ in range(k // 8)]
    vals += [decimal.Decimal(f"{int(rng.integers(-10 ** 15, 10 ** 15))}E{int(rng.integers(-330, 300))}")
             for _ in range(k // 8)]
    fl = finite_bits(rng, k // 8)
    vals += [float(v) for v in fl] + [np.float32(v) for v in fl[: k // 16] if abs(v) < 3e38]
    vals += [np.array(v) for v in fl[: k // 32]]
    vals += [np.longdouble(1) / int(rng.integers(3, 10 ** 6)) for _ in range(k // 32)]
    om = int(OMEGA)                                  # near the top and the bottom of the range, both signs
    half_ulp = 2 ** 970
    edge = [om, om - 1, om + 1, om + half_ulp - 1, om + half_ulp, om + half_ulp + 1, F(om) + F(1, 3), F(om) - F(1, 3),
            F(1, 2 ** 1074) - F(1, 2 ** 1200), F(1, 2 ** 1075), F(1, 2 ** 1075) + F(1, 2 ** 1200), F(3, 2 ** 1076)]
    edge += [decimal.Decimal(d) for d in ("1E+308", "1.8E+308", "1.7976931348623157E+308", "1.7976931348623159E+308",
                                          "9.9E+308", "1E+309", "1E+400", "4.9E-324", "2.5E-324", "2.4E-324",
                                          "1E-324", "9.9E-325", "1E-325", "1E-400", "5E-324", "9E-324",
                                          "1E-323", "0E+400", "0E-400", "-0")]
    vals += edge + [-x for x in edge]
    bad = minimal_bad = exact_bad = 0
    for x in vals:
        f, ok = upper_float(x)
        xv = x[()] if isinstance(x, np.ndarray) else x
        if isinstance(xv, np.longdouble) and np.finfo(np.longdouble).nmant > 52:
            ge_ = f >= xv
            lt_ = float(np.nextafter(f, -np.inf)) < xv
        else:
            xf = F(int(xv)) if isinstance(xv, (int, np.integer)) else F(xv) if not isinstance(xv, np.floating) \
                else F(float(xv))
            ge_ = f == math.inf or F(f) >= xf
            with np.errstate(over="ignore"):
                p = float(np.nextafter(f, -np.inf))
            lt_ = F(OMEGA) < xf if f == math.inf else (p == -math.inf or F(p) < xf)   # +inf is least only above Omega
            if isinstance(xv, (float, np.float16, np.float32, np.float64)):
                exact_bad += not (f == float(xv))
        bad += not (ok and ge_)
        minimal_bad += not lt_
    refused = [True, np.bool_(True), "1e-3", b"1", None, 1j, [1.0], np.array([1.0, 2.0]), math.nan, np.float32("nan"),
               decimal.Decimal("NaN"), np.timedelta64(5, "s"), np.datetime64("2026-12-01"), object()]
    ref_bad = sum(upper_float(x) != (math.inf, False) for x in refused)
    neg = [-1e-300, F(-1, 10 ** 400), decimal.Decimal("-1E-400"), np.int64(-1), -(10 ** 400)]
    neg_bad = sum(upper_float(x, nonnegative=True) != (math.inf, False) for x in neg)
    T.add("Lemma C f >= x (Python, NumPy, Fraction, Decimal, 0-d, wide)", len(vals), bad)
    T.add("Lemma C f is the least binary64 number >= x", len(vals), minimal_bad)
    T.add("Lemma C f = x for binary64 values", len(vals), exact_bad)
    T.add("Lemma C refused objects and negatives give (inf, False)", len(refused) + len(neg), ref_bad + neg_bad)


# ------------------------------------------------------------------------------------------------ Lemma V

def lemma_v_replica(r, xn, xl, e, Hn, M, guard=True):
    d = lo(xl - e)
    den = lo(d * d) if d > 0 else 0.0
    if not den > 0:
        return math.inf
    num = hi(hi(hi(2.0 * r * xn) * e) + hi(hi(hi(Hn + M) * e) * e))
    q = hi(num / den)
    return float(q) * GUARD + 0.0 if guard else q


def lemma_v(rng, k, T, mps_cases):
    bad = bad_ng = old_low = cases = 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for _ in range(k):
            xn = float(rng.uniform(0.5, 2.0))
            xl = lo(xn * (1 - float(rng.uniform(0, 1e-6))))
            e = float(xl * 10.0 ** -rng.uniform(0.01, 15))
            r = float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(-60, 5))))
            Hn = float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(-5, 30))))
            M = float(rng.uniform(0, Hn))
            if not xl > e:
                continue
            exact = (2 * F(r) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
            bad += not le(lemma_v_replica(r, xn, xl, e, Hn, M), exact)
            bad_ng += not le(lemma_v_replica(r, xn, xl, e, Hn, M, guard=False), exact)
            old = (2 * r * xn * e + (Hn + M) * e * e) / ((xl - e) ** 2)          # (d) 3.3.0, no guard
            old_low += math.isfinite(old) and F(old) < exact
            cases += 1
    T.add("Lemma V replica >= the exact Lemma 5 expression", cases, bad)
    T.add("Lemma V replica without the final guard >= exact", cases, bad_ng)
    T.add("control (d) 3.3.0 Lemma 5 term without guard: detected", cases, 0,
          f"below the exact value in {old_low} cases")
    # the library on MPS trial states
    from certify_ed.construct import build_bitwise
    from certify_ed.spec import heisenberg_chain
    from certify_ed.variational import certify_variational, state_from_mps
    H = build_bitwise(heisenberg_chain(8))
    lbad = lmis = 0
    for _ in range(mps_cases):
        tens = [rng.standard_normal((1, 2, 3))] + [rng.standard_normal((3, 2, 3)) for _k in range(6)]
        tens += [rng.standard_normal((3, 2, 1))]
        st = state_from_mps(tens)
        st.contraction_error = max(st.contraction_error, float(10.0 ** -rng.uniform(1, 14)))
        rec = certify_variational(H, st)
        dth = rec["state"]["theta_source_vs_contracted"]
        th = rec["theta"]
        x = st.vector
        xn, xl, e = float(norm2_upper(x)), float(norm2_lower(x)), st.contraction_error
        Hn = rec["operator"]["norm_upper_bound"]
        M = max(abs(th["lower"]), abs(th["upper"]))
        r = th["residual_radius_stored"]
        exact = (2 * F(r) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
        lbad += not le(dth, exact)
        lmis += not (dth == lemma_v_replica(r, xn, xl, e, Hn, M))
    T.add("Lemma V library (MPS, 8 sites, D = 3) >= exact", mps_cases, lbad)
    T.add("Lemma V library equals the replica bit for bit", mps_cases, lmis)
    return old_low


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
    print(f"python docs/proofs/verify_s4_quantum-numbers.py --cases {a.cases} --seed {a.seed}; "
          f"{datetime.date.today().isoformat()}; commit {rev}; {platform.system()}; "
          f"Python {platform.python_version()}; NumPy {np.__version__}")
    T = Tally()
    det = [lemma_n(rng, a.cases, T)]
    lemma_g(rng, T)
    det.append(lemma_q(rng, a.cases // 10, T))
    det.append(lemma_e(rng, a.cases // 10, T))
    det.append(lemma_v(rng, a.cases // 10, T, mps_cases=max(20, a.cases // 2000)))
    lemma_c(rng, a.cases // 5, T)
    total = sum(r[2] for r in T.rows)
    print(f"violations {total}; controls detected {det}")
    if total or not all(det):
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
