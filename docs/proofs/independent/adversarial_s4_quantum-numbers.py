#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""adversarial_s4_quantum-numbers.py

Independent adversarial check (project rule D-12, the independent re-derivation) of Lemma N, Lemma G, Lemma Q,
Lemma E, Corollary S4 and Lemma V of docs/proofs/s4_quantum-numbers.md (the S4 quantum-number bound and the Lemma 5
term, evaluated upward). Written on 2026-12-01 from section 1 of that document and the code of branch fix/s4-kappa
at 34eaf64, before the original proof (sections 2 to 6), its verify script and its tests were read. Independent
derivation: docs/proofs/independent/s4_quantum-numbers.md.
UNVERIFIED (D-12): this script is one leg of D-12 (an independent re-derivation); it is not a human check.

Code under test (this repository): certify_ed.fp (mul_up, mul_down, div_up, add_up, add_down, sub_down, sub_up,
gamma_dot_up), certify_ed.eigenspace (quantum_number_bound, certify_eigenspace, certify_quantum_numbers) and
certify_ed.variational (state_from_mps, certify_variational: the record entry theta_source_vs_contracted).

What is exact. Every pass/fail decision on Lemmas N, G, Q, E and on the inequality of Lemma V is a comparison of
rational numbers: binary64 values are read exactly (float.as_integer_ratio, fractions.Fraction) and compared by
integer cross-multiplication or Fraction arithmetic. The worst-case perturbation check of Lemma V (the final claim
|theta(psi) - theta(psi_hat)| <= theta_d) is exact as well (rational psi). Two checks use mpmath: the spectral
quantities of Corollary S4 (s, eta, eigenvalues of X^H S X; 50 significant digits) and the chain of Lemma V through
Lemma 5 of E-05 (norm of H, of psi_hat and the residual; 40 digits). There a comparison whose sides are closer than
10^-30 (relative) is counted as undecided, not as a pass. Extremes in units of u are floats evaluated from exact
rationals and are not pass/fail. The floating-point search that picks the perturbation direction is a selector; the
picked perturbation is then checked exactly.

Usage: python docs/proofs/independent/adversarial_s4_quantum-numbers.py [--scale 1.0] [--out FILE] [--seed N]
"""
import argparse
import dataclasses
import math
import os
import platform
import sys
import time
import warnings
from collections import Counter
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
import certify_ed.eigenspace as eig                    # noqa: E402
import certify_ed.fp as fp                             # noqa: E402
import certify_ed.variational as var                   # noqa: E402

INF = math.inf
NAN = math.nan
OMEGA = sys.float_info.max
OMEGA_INT = int(OMEGA)
TMIN = 5e-324
U = 2.0 ** -53
UF = F(1, 2 ** 53)
OVF = 2 ** 1024 - 2 ** 970          # round to nearest sends |z| >= OVF to inf, |z| in (Omega, OVF) to Omega

LINES = []


def P(s=""):
    print(s, flush=True)
    LINES.append(s)


def hx(v):
    v = float(v)
    return v.hex() if v == v else "nan"


# ----------------------------------------------------------------------------------------------------------------
# exact helpers
# ----------------------------------------------------------------------------------------------------------------
def cmpq(r, p, q):
    """sign of r - p/q for a float r (+-inf allowed) and an exact rational p/q with q > 0; None for nan"""
    r = float(r)
    if r != r:
        return None
    if r == INF:
        return 1
    if r == -INF:
        return -1
    a, b = r.as_integer_ratio()
    lhs, rhs = a * q, p * b
    return (lhs > rhs) - (lhs < rhs)


def exact_op(op, a, b):
    pa, qa = float(a).as_integer_ratio()
    pb, qb = float(b).as_integer_ratio()
    if op == "mul":
        return pa * pb, qa * qb
    if op == "div":
        p, q = pa * qb, qa * pb
        return (-p, -q) if q < 0 else (p, q)
    if op == "add":
        return pa * qb + pb * qa, qa * qb
    return pa * qb - pb * qa, qa * qb


def region(p, q):
    """where the exact result lies (coverage counts of Lemma N)"""
    ap = abs(p)
    if ap == 0:
        return "exact zero"
    if ap * 2 ** 1075 < q:
        return "0 < |z| < 2^-1075 (rounds to 0)"
    if ap * 2 ** 1075 == q:
        return "|z| = 2^-1075 (tie, rounds to 0)"
    if ap * 2 ** 1022 < q:
        return "2^-1075 < |z| < 2^-1022 (subnormal)"
    if ap <= OMEGA_INT * q:
        return "2^-1022 <= |z| <= Omega (normal)"
    if ap < OVF * q:
        return "Omega < |z| < 2^1024 - 2^970 (rounds to Omega)"
    return "|z| >= 2^1024 - 2^970 (overflow to inf)"


def nearest_ok(zh, p, q):
    """is zh a nearest binary64 value of p/q under IEEE round to nearest (overflow rule included)?"""
    zh = float(zh)
    if zh != zh:
        return False
    if zh == INF:
        return p >= OVF * q
    if zh == -INF:
        return -p >= OVF * q
    z = F(p, q)
    if abs(zh) == OMEGA:
        if zh > 0 and not z < OVF:
            return False
        if zh < 0 and not z > -OVF:
            return False
    lo = math.nextafter(zh, -INF)
    hi = math.nextafter(zh, INF)
    zf = F(zh)
    if lo != -INF and z < (zf + F(lo)) / 2:
        return False
    if hi != INF and z > (zf + F(hi)) / 2:
        return False
    return True


# ----------------------------------------------------------------------------------------------------------------
# Lemma N: one step outward bounds the exact result of +, -, *, /
# ----------------------------------------------------------------------------------------------------------------
def mk(E, mant):
    with np.errstate(all="ignore"):
        return np.ldexp(np.asarray(mant, dtype=np.float64), np.asarray(E).astype(np.int32))


def rmant(rng, n):
    return 1.0 + rng.integers(0, 1 << 52, n).astype(np.float64) * 2.0 ** -52


def sgn(rng, n):
    return rng.choice(np.array([-1.0, 1.0]), n)


def lemma_n_sets(rng, scale):
    S = []
    ri = rng.integers

    def add(name, a, b):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        keep = np.isfinite(a) & np.isfinite(b)
        S.append((name, a[keep], b[keep]))

    n = max(500, int(40000 * scale))
    add("N1 random signs and exponents over the whole range", sgn(rng, n) * mk(ri(-1074, 1024, n), rmant(rng, n)),
        sgn(rng, n) * mk(ri(-1074, 1024, n), rmant(rng, n)))
    n = max(500, int(25000 * scale))
    ea = ri(-700, 50, n)
    add("N2a products near the subnormal range and 2^-1075 (exponent sum -1130..-1018)",
        sgn(rng, n) * mk(ea, rmant(rng, n)), sgn(rng, n) * mk(ri(-1130, -1017, n) - ea, rmant(rng, n)))
    ea = ri(-1074, -300, n)
    add("N2b quotients near the subnormal range (exponent difference -1130..-1018)",
        sgn(rng, n) * mk(ea, rmant(rng, n)), sgn(rng, n) * mk(ea - ri(-1130, -1017, n), rmant(rng, n)))
    ea = ri(500, 1024, n)
    add("N3a products at the overflow border (exponent sum 1018..1026)",
        sgn(rng, n) * mk(ea, rmant(rng, n)), sgn(rng, n) * mk(ri(1018, 1027, n) - ea, rmant(rng, n)))
    ea = ri(0, 1024, n)
    add("N3b quotients at the overflow border (exponent difference 1018..1026)",
        sgn(rng, n) * mk(ea, rmant(rng, n)), sgn(rng, n) * mk(ea - ri(1018, 1027, n), rmant(rng, n)))
    s = sgn(rng, n)
    add("N3c sums at the overflow border (same sign, both in [2^1022, Omega])",
        s * mk(np.full(n, 1022), 1.0 + rng.random(n) * (1 - 2.0 ** -52)),
        s * mk(np.full(n, 1022), 1.0 + rng.random(n) * (1 - 2.0 ** -52)))
    # exact ties of round to nearest
    a = 1.0 + ri(0, 1 << 52, n) * 2.0 ** -52
    b = (2 * ri(0, 1 << 20, n) + 1) * 2.0 ** -53
    j = ri(-1021, 970, n)
    add("N4a sums that are exact midpoints (a in [1, 2), b = odd 2^-53), scaled by 2^j",
        sgn(rng, n) * mk(j, a), sgn(rng, n) * mk(j, b))
    m1 = 2 * ri(1 << 25, 1 << 26, n) + 1                      # odd, in [2^26, 2^27)
    lo = (2 ** 53 + m1 - 1) // m1
    hi = (2 ** 54 - 1) // m1
    m2 = lo + (rng.random(n) * (hi - lo)).astype(np.int64)
    m2 = np.where(m2 % 2 == 0, np.where(m2 + 1 <= hi, m2 + 1, m2 - 1), m2)
    ja = ri(-600, 500, n)
    jb = ri(-1200, 1000, n) - ja
    add("N4b products that are exact midpoints (54-bit odd mantissa products), scaled across the range",
        sgn(rng, n) * mk(ja, m1.astype(np.float64)), sgn(rng, n) * mk(jb, m2.astype(np.float64)))
    k = 2 * ri(0, 1 << 20, n) + 1
    add("N4c quotients that are subnormal midpoints or round on the subnormal grid (odd k 2^-1074 / 2^j)",
        sgn(rng, n) * k * TMIN, sgn(rng, n) * mk(ri(1, 60, n), np.ones(n)))
    tie = [(134217727.0 * 2.0 ** 485, 134217729.0 * 2.0 ** 485),
           (-134217727.0 * 2.0 ** 485, 134217729.0 * 2.0 ** 485),
           (134217727.0 * 2.0 ** 486, 134217729.0 * 2.0 ** 484),
           (134217727.0 * 2.0 ** 485, 134217727.0 * 2.0 ** 485)]
    add("N4d the overflow tie (2^27 - 1)(2^27 + 1) 2^970 = 2^1024 - 2^970 and neighbours",
        [t[0] for t in tie], [t[1] for t in tie])
    E = ri(-1074, 1024, n)
    a = sgn(rng, n) * mk(E, rmant(rng, n))
    b = a * (1.0 + mk(-ri(1, 61, n), rmant(rng, n)) * sgn(rng, n))
    add("N5 cancellation: b = a(1 +- 2^-k r), k = 1..60, every exponent (subnormal differences included)", a, -b)
    sv = [0.0, TMIN, 2 * TMIN, 3 * TMIN, 2.0 ** -1023, 2.0 ** -1022 - TMIN, 2.0 ** -1022, 2.0 ** -1021,
          2.0 ** -1000, 2.0 ** -600, 2.0 ** -537, 2.0 ** -53, 2.0 ** -52, 0.5, 1.0 - 2.0 ** -53, 1.0,
          1.0 + 2.0 ** -52, 1.5, 2.0, 3.0, 2.0 ** 52, 2.0 ** 53, 2.0 ** 512, 2.0 ** 1000, 2.0 ** 1023, OMEGA / 2,
          math.nextafter(OMEGA, 0), OMEGA, math.sqrt(OMEGA), 1.0 / 3.0, math.pi]
    sv = sv + [-v for v in sv]
    add("N6 special values, all ordered pairs (both signs, zeros of both signs)",
        [x for x in sv for y in sv], [y for x in sv for y in sv])
    add("N7 division by subnormal and tiny numbers, and of tiny by huge",
        np.concatenate([sgn(rng, n) * mk(ri(-200, 1024, n), rmant(rng, n)), sgn(rng, n) * k * TMIN]),
        np.concatenate([sgn(rng, n) * mk(ri(-1074, -1000, n), rmant(rng, n)),
                        sgn(rng, n) * mk(ri(0, 1024, n), rmant(rng, n))]))
    return S


OPS = [("mul", "mul_up", "mul_down", np.multiply), ("div", "div_up", None, np.divide),
       ("add", "add_up", "add_down", np.add), ("sub", "sub_up", "sub_down", np.subtract)]


def run_lemma_n(rng, scale):
    C = Counter()
    REG = Counter()
    EX = {}

    def ex(key, s):
        lst = EX.setdefault(key, [])
        if len(lst) < 3:
            lst.append(s)

    names = []
    for name, a, b in lemma_n_sets(rng, scale):
        tag = name.split()[0]
        names.append((name, a.size))
        for op, fup, fdn, plain in OPS:
            aa, bb = a, b
            if op == "div":
                nz = bb != 0.0
                aa, bb = aa[nz], bb[nz]
            with np.errstate(all="ignore"):
                rup = getattr(fp, fup)(aa, bb).tolist()
                rdn = getattr(fp, fdn)(aa, bb).tolist() if fdn else None
                zh = plain(aa, bb).tolist()
            al, bl = aa.tolist(), bb.tolist()
            for i in range(len(al)):
                p, q = exact_op(op, al[i], bl[i])
                C["checked:" + op] += 1
                REG[op + ": " + region(p, q)] += 1
                c = cmpq(rup[i], p, q)
                C[fup + ":checked"] += 1
                if c is None or c < 0:
                    C[fup + ":viol"] += 1
                    ex(fup, "[%s] a=%s b=%s r=%s" % (tag, hx(al[i]), hx(bl[i]), hx(rup[i])))
                if rdn is not None:
                    c = cmpq(rdn[i], p, q)
                    C[fdn + ":checked"] += 1
                    if c is None or c > 0:
                        C[fdn + ":viol"] += 1
                        ex(fdn, "[%s] a=%s b=%s r=%s" % (tag, hx(al[i]), hx(bl[i]), hx(rdn[i])))
                z = zh[i]
                lo, hi = math.nextafter(z, -INF), math.nextafter(z, INF)
                c1, c2 = cmpq(lo, p, q), cmpq(hi, p, q)
                if c1 is None or c2 is None or c1 > 0 or c2 < 0:
                    C["two-sided viol:" + op] += 1
                    ex("two-sided " + op, "[%s] a=%s b=%s zh=%s" % (tag, hx(al[i]), hx(bl[i]), hx(z)))
                if not nearest_ok(z, p, q):
                    C["host: numpy result not a nearest value:" + op] += 1
                    ex("nearest " + op, "[%s] a=%s b=%s zh=%s" % (tag, hx(al[i]), hx(bl[i]), hx(z)))
                cz = cmpq(z, p, q)
                if cz is not None and cz < 0:
                    C["NC plain result below z:" + op] += 1
                if cz is not None and cz > 0:
                    C["NC plain result above z:" + op] += 1
                if cz == 0:
                    C["exact results:" + op] += 1
    return C, REG, EX, names


# ----------------------------------------------------------------------------------------------------------------
# Lemma G: gamma_dot_up(n, c) >= gamma_m (real) or 2 gamma_{n+4} (complex)
# ----------------------------------------------------------------------------------------------------------------
def run_lemma_g(rng, scale):
    C = Counter()
    EX = {}
    ext = [INF, -INF]
    ns = list(range(1, 30001))
    nr = max(200, int(20000 * scale))
    ns += sorted(set(int(v) for v in np.exp2(rng.random(nr) * 52.0)))
    top = 2 ** 52
    ns += [top - 9 - k for k in range(0, 200)] + [top - 8, top - 7, top - 6, top - 5, top - 4, top - 3, top - 2,
                                                   top - 1, top, top + 1]
    for c in (False, True):
        for n in ns:
            m = n + 4 if c else n
            if m >= top:
                try:
                    fp.gamma_dot_up(n, c)
                    C["G: mu >= 1/2 but no ValueError"] += 1
                except ValueError:
                    C["G: mu >= 1/2 raises ValueError (expected)"] += 1
                continue
            G = fp.gamma_dot_up(n, c)
            Grn = fp.gamma_dot(n, c)
            k = 2 if c else 1
            C["G: checked"] += 1
            pg, qg = float(G).as_integer_ratio()
            if not (math.isfinite(G) and pg * (TWO53 - m) >= k * m * qg):
                C["G: viol"] += 1
                EX.setdefault("G", []).append("n=%d c=%s G=%s" % (n, c, hx(G)))
            pr, qr = float(Grn).as_integer_ratio()
            if pr * (TWO53 - m) < k * m * qr:
                C["NC gamma_dot (round to nearest) below the exact constant"] += 1
            r = float((F(G) / (F(k * m, TWO53 - m)) - 1) / UF)
            ext = [min(ext[0], r), max(ext[1], r)]
    for n in (0, -3):
        for c in (False, True):
            C["G: n <= 0 treated as n = 1"] += fp.gamma_dot_up(n, c) == fp.gamma_dot_up(1, c)
    return C, EX, ext


TWO53 = 2 ** 53


# ----------------------------------------------------------------------------------------------------------------
# Lemma Q: q = succ(fl(eta / pred(fl(1 - eta)))) >= eta / (1 - eta), finite, for binary64 eta in [0, 1)
# ----------------------------------------------------------------------------------------------------------------
def eta_sets(rng, scale):
    S = []
    ri = rng.integers
    S.append(("Q1 zero of both signs", np.array([0.0, -0.0])))
    n = max(200, int(20000 * scale))
    S.append(("Q2 subnormal: k 2^-1074, k = 1..2000, and random subnormal",
              np.concatenate([np.arange(1, 2001) * TMIN, ri(1, 1 << 52, n) * TMIN])))
    mants = np.array([1.0, 1.0 + 2.0 ** -52, 1.5, 2.0 - 2.0 ** -52])
    E = np.repeat(np.arange(-1074, 0), mants.size + 3)
    M = np.concatenate([np.tile(mants, 1074).reshape(1074, -1), rmant(rng, 1074 * 3).reshape(1074, 3)], axis=1)
    v = mk(E, M.ravel())
    S.append(("Q3 every binade 2^-1074..2^-1 with mantissas 1, 1 + 2^-52, 1.5, 2 - 2^-52 and 3 random",
              v[(v > 0) & (v < 1)]))
    w = []
    for base in (2.0 ** -54, 2.0 ** -53, 2.0 ** -52, 0.5, 0.25):
        x = base
        for _ in range(2000):
            x = math.nextafter(x, 0.0)
            w.append(x)
        x = base
        for _ in range(2001):
            w.append(x)
            x = math.nextafter(x, 1.0)
    S.append(("Q4 2000 neighbours on each side of 2^-54, 2^-53, 2^-52, 1/4, 1/2", np.array(w)))
    kk = np.arange(1, max(2001, int(100000 * scale)) + 1)
    S.append(("Q5 eta = 1 - k 2^-53 for k = 1..%d (every binary64 number just below 1)" % kk.size,
              1.0 - kk * 2.0 ** -53))
    n = max(500, int(50000 * scale))
    S.append(("Q6 random uniform in [0, 1) and log-uniform in [2^-1074, 1)",
              np.concatenate([rng.random(n), mk(-ri(1, 1075, n), rmant(rng, n)) / 2.0])))
    out = []
    for name, x in S:
        x = np.asarray(x, dtype=np.float64)
        out.append((name, x[(x >= 0) & (x < 1)]))
    return out


def run_lemma_q(rng, scale):
    C = Counter()
    EX = {}
    ext = [INF, -INF]
    old_short = (-INF, "")
    old_rel = (-INF, "")
    for name, x in eta_sets(rng, scale):
        with np.errstate(all="ignore"):
            q = fp.div_up(x, fp.sub_down(1.0, x))            # the line of quantum_number_bound, on arrays
            qrn = np.divide(x, np.subtract(1.0, x))
        ql, xl, qrl = q.tolist(), x.tolist(), qrn.tolist()
        for i in range(len(xl)):
            e = xl[i]
            a, b = e.as_integer_ratio()
            C["Q: checked"] += 1
            qq = ql[i]
            if not math.isfinite(qq):
                C["Q: q not finite"] += 1
                EX.setdefault("Q not finite", []).append(hx(e))
                continue
            c, d = qq.as_integer_ratio()
            if c * (b - a) < a * d:
                C["Q: viol"] += 1
                EX.setdefault("Q", []).append("eta=%s q=%s" % (hx(e), hx(qq)))
            if e >= 2.0 ** -1000:
                r = float((F(qq) * (1 - F(e)) / F(e) - 1) / UF)
                ext = [min(ext[0], r), max(ext[1], r)]
            c, d = float(qrl[i]).as_integer_ratio()
            if c * (b - a) < a * d:
                C["NC q to nearest, no steps: below eta/(1 - eta)"] += 1
            # the pre-3.3.1 evaluation of 2 kappa + kappa^2 (kappa = 1/sqrt(1 - eta) - 1, to nearest)
            kap = 1 / math.sqrt(1 - e) - 1
            k2 = 2 * kap + kap ** 2
            c, d = float(k2).as_integer_ratio()
            if c * (b - a) < a * d:
                C["NC old kappa formula below eta/(1 - eta)"] += 1
                if 0 < e < 2.0 ** -54:
                    C["NC old kappa formula below eta/(1 - eta), 0 < eta < 2^-54"] += 1
            if 0 < e < 2.0 ** -54 and kap == 0.0:
                C["old kappa = 0 for 0 < eta < 2^-54"] += 1
            if 0 < e < 2.0 ** -54:
                C["0 < eta < 2^-54"] += 1
            # shortfall of the old kappa term (2 kappa + kappa^2)(1 + eta) S with S = 1: absolute, in units of u,
            # for eta <= 1/2; relative, in units of u, for all eta > 0
            t_old = (2 * kap + kap ** 2) * (1 + e)
            exk = F(e) * (1 + F(e)) / (1 - F(e))
            if e <= 0.5:
                sh = float((exk - F(t_old)) / UF)
                if sh > old_short[0]:
                    old_short = (sh, hx(e))
            if e > 0:
                rs = float((1 - F(t_old) / exk) / UF)
                if rs > old_rel[0]:
                    old_rel = (rs, hx(e))
    # scalar calls agree with the array calls
    for e in [0.0, TMIN, 2.0 ** -54, 0.3, 0.5, 1 - 2.0 ** -53]:
        qa = float(fp.div_up(np.array([e]), fp.sub_down(1.0, np.array([e])))[0])
        qs = float(fp.div_up(e, fp.sub_down(1.0, e)))
        C["Q: scalar call differs from array call"] += qa != qs
    return C, EX, ext, (old_short, old_rel)


# ----------------------------------------------------------------------------------------------------------------
# Lemma E: quantum_number_bound(s, eta, S, g, n, w, c) is +inf or >= E (exact)
# ----------------------------------------------------------------------------------------------------------------
def gamma_exact(n, w, c):
    m = w + n + 4 + (4 if c else 0)
    return F(m, TWO53 - m) * (2 if c else 1)


def exact_E(s, eta, S, g, n, w, c):
    """E of Lemma E as a Fraction; None when s or S is infinite (then B must be +inf)"""
    if not (math.isfinite(s) and math.isfinite(S)):
        return None
    s_, e_, S_ = F(s), F(eta), F(S)
    return S_ * (2 * s_ * s_ + e_ * (1 + e_) / (1 - e_) + gamma_exact(n, w, c) * (1 + e_) * g
                 + 10 * g * g * UF * (1 + e_))


def sum_before_guard(s, eta, S, g, n, w, c):
    """the sum of quantum_number_bound before its final guard, in the order of the code (code excerpt, 34eaf64)"""
    with np.errstate(all="ignore"):
        q = fp.div_up(eta, fp.sub_down(1.0, eta))
        one = float(fp.add_up(1.0, eta))
        ts = fp.mul_up(2.0 * float(fp.mul_up(s, s)), S)
        tk = fp.mul_up(fp.mul_up(q, one), S)
        r1 = fp.mul_up(fp.mul_up(fp.mul_up(fp.gamma_dot_up(w + n + 4, c), S), one), float(g))
        r2 = fp.add_up(r1, fp.mul_up(fp.mul_up(10.0 * g * g * U, S), one))
        return float(fp.add_up(fp.add_up(ts, tk), r2))


def old_bound(s, eta, S, g, n, w, c):
    """the evaluation before 3.3.1.dev0 (context of the statement): one up() over a to-nearest expression"""
    kappa = 1 / math.sqrt(1 - eta) - 1
    rnd = fp.gamma_dot(w + n + 4, c) * S * (1 + eta) * g + 10 * g * g * U * S * (1 + eta)
    return fp.up(2 * s ** 2 * S + (2 * kappa + kappa ** 2) * (1 + eta) * S + rnd), \
        (2 * kappa + kappa ** 2) * (1 + eta) * S


def e_cases(rng, scale):
    """(set name, list of (s, eta, S, g, n, w, c))"""
    ri = rng.integers
    sets = []

    def logu(lo, hi, k):
        return mk(ri(lo, hi, k), rmant(rng, k))

    def ints(k, lo, hi):
        return [int(v) for v in np.exp2(lo + rng.random(k) * (hi - lo)).astype(np.int64)]

    k = max(300, int(30000 * scale))
    s = np.where(rng.random(k) < 0.1, 0.0, logu(-60, -1, k))
    e = np.where(rng.random(k) < 0.1, 0.0, logu(-80, -1, k))
    S = logu(-10, 10, k)
    g = ints(k, 0, 6)
    n = ints(k, 0, 20)
    w = [int(min(nn, v)) for nn, v in zip(n, ints(k, 0, 20))]
    c = (rng.random(k) < 0.5).tolist()
    sets.append(("E1 typical: s in [2^-60, 1/2) or 0, eta in [2^-80, 1/2) or 0, S in [2^-10, 2^10], g <= 64, "
                 "n, w <= 2^20", list(zip(s.tolist(), e.tolist(), S.tolist(), g, n, w, c))))
    k = max(300, int(10000 * scale))
    e = np.concatenate([np.zeros(10), np.arange(1, 1001) * TMIN, mk(-ri(54, 1075, k), rmant(rng, k)),
                        2.0 ** -54 + ri(-500, 500, k) * 2.0 ** -106])
    e = e[(e >= 0) & (e < 1)]
    kk = e.size
    sm = rng.random(kk) < 0.5
    cases = list(zip(np.where(sm, 0.0, logu(-80, -27, kk)).tolist(), e.tolist(), logu(-3, 4, kk).tolist(),
                     np.where(sm, 1, ints(kk, 0, 3)).tolist(), np.where(sm, 1, ints(kk, 0, 10)).tolist(),
                     [1] * kk, (rng.random(kk) < 0.3).tolist()))
    sets.append(("E2 tiny eta (0, subnormal, 2^-1074..2^-54, 2^-54 +- 500 ulps), half of them with s = 0 and "
                 "g = n = w = 1 (the smallest allowance)", cases))
    k = max(300, int(10000 * scale))
    kk = np.unique(np.exp2(rng.random(k) * 52).astype(np.int64))
    e = 1.0 - kk * 2.0 ** -53
    cases = list(zip(logu(-40, -1, e.size).tolist(), e.tolist(), logu(-5, 5, e.size).tolist(),
                     ints(e.size, 0, 4), ints(e.size, 0, 12), [1] * e.size, (rng.random(e.size) < 0.5).tolist()))
    sets.append(("E3 eta = 1 - k 2^-53, k log-uniform in [1, 2^52]", cases))
    k = max(300, int(20000 * scale))
    S = np.concatenate([ri(1, 1 << 20, k // 2) * TMIN, logu(-1074, -950, k - k // 2)])
    s = np.where(rng.random(k) < 0.3, 0.0, logu(-1074, -1, k))
    e = np.where(rng.random(k) < 0.3, 0.0, np.where(rng.random(k) < 0.5, logu(-1074, -1, k), rng.random(k)))
    cases = list(zip(s.tolist(), e.tolist(), S.tolist(), ints(k, 0, 3), ints(k, 0, 8), [1] * k,
                     (rng.random(k) < 0.5).tolist()))
    sets.append(("E4 tiny S (subnormal and [2^-1074, 2^-950]): products underflow; s and eta from 0 to 1", cases))
    k = max(300, int(10000 * scale))
    # S chosen so that the computed sum lands within a few ulps of Omega: S = Omega / (c (1 + 16u)) (1 - j 2^-53),
    # c = eta (1 + eta)/(1 - eta) + 2 s^2, j = -5..60, g = n = w = 1 (allowance 16u); and random S in [2^1000, Omega]
    cases = []
    nb = max(5, k // 66)
    for eta_, s_ in zip((0.2 + 0.7 * rng.random(nb)).tolist(), np.where(rng.random(nb) < 0.5, 0.0,
                                                                         0.5 * rng.random(nb)).tolist()):
        cc = eta_ * (1 + eta_) / (1 - eta_) + 2 * s_ * s_
        for jj in range(-5, 61):
            S_ = OMEGA / (cc * (1 + 16 * U)) * (1 - jj * 2.0 ** -53)
            if math.isfinite(S_):
                cases.append((s_, eta_, S_, 1, 1, 1, False))
    kk = max(100, k // 3)
    sm = rng.random(kk) < 0.5
    cases += list(zip(np.where(sm, 0.0, logu(-60, -20, kk)).tolist(), np.where(sm, 0.0, logu(-80, -1, kk)).tolist(),
                      logu(1000, 1024, kk).tolist(), np.where(sm, 1, ints(kk, 0, 3)).tolist(),
                      np.where(sm, 1, ints(kk, 0, 6)).tolist(), [1] * kk, (rng.random(kk) < 0.5).tolist()))
    sets.append(("E5 the overflow edge: sums within a few ulps of Omega, and S in [2^1000, Omega]", cases))
    k = max(300, int(10000 * scale))
    s = np.concatenate([logu(-1074, -500, k // 2), logu(500, 1024, k - k // 2)])
    S = np.where(rng.random(k) < 0.25, 0.0, np.where(rng.random(k) < 0.5, logu(-1074, -1000, k),
                                                     logu(-10, 10, k)))
    cases = list(zip(s.tolist(), logu(-60, -1, k).tolist(), S.tolist(), [1] * k, ints(k, 0, 6), [1] * k,
                     (rng.random(k) < 0.5).tolist()))
    sets.append(("E6 s with an underflowing or overflowing square; S = 0, tiny or moderate", cases))
    cases = []
    top = 2 ** 52
    for c in (False, True):
        for tot in (top - 1, top - 2, top - 3, 2 ** 51, 2 ** 40, 2 ** 26 + 5):
            for g in (1, 2, 4096, 2 ** 24 - 1):
                for split in (0.0, 0.5, 1.0):
                    n = max(1, int((tot - 9) * split))
                    w = tot - 8 - n
                    for (s, e, S) in ((0.0, 0.0, 1.0), (1e-3, 1e-9, 2.0), (0.3, 0.6, 1e-300), (1e-200, 0.0, 1e300)):
                        cases.append((s, e, S, g, n, w, c))
    sets.append(("E7 integer extremes: (w + n + 8) up to 2^52 - 1, g up to 2^24 - 1, real and complex", cases))
    cases = []
    for S in (0.0, -0.0, TMIN, 1.0, OMEGA, INF):
        for s in (0.0, TMIN, 1.0, 2.0 ** 600, INF):
            for e in (0.0, -0.0, TMIN, 0.5, 1 - 2.0 ** -53):
                cases.append((s, e, S, 1, 1, 1, False))
                cases.append((s, e, S, 3, 7, 5, True))
    sets.append(("E8 special values: S in {0, -0, 2^-1074, 1, Omega, inf}, s in {0, 2^-1074, 1, 2^600, inf}", cases))
    return sets


def run_lemma_e(rng, scale):
    C = Counter()
    EX = {}
    ext = [INF, -INF]
    allcases = []

    def ex(key, s):
        lst = EX.setdefault(key, [])
        if len(lst) < 3:
            lst.append(s)

    per = []
    for name, cases in e_cases(rng, scale):
        tag = name.split()[0]
        cs = Counter()
        for (s, e, S, g, n, w, c) in cases:
            cs["cases"] += 1
            try:
                B = eig.quantum_number_bound(s, e, S, g, n, w, c)
            except ValueError as exc:
                cs["viol: ValueError inside the hypotheses"] += 1
                ex("viol", "[%s] %r: %s" % (tag, (s, e, S, g, n, w, c), exc))
                continue
            Bf = float(B)
            sm = sum_before_guard(s, e, S, g, n, w, c)
            if not (Bf == fp.up(sm) or (Bf == INF and not math.isfinite(fp.up(sm)))):
                cs["code differs from up(sum) of the excerpt"] += 1
                ex("code != model", "[%s] %r" % (tag, (s, e, S, g, n, w, c)))
            if Bf != Bf:
                cs["B is nan"] += 1
            if Bf == INF:
                cs["B = inf"] += 1
                if math.isfinite(sm):
                    cs["B = inf while the sum before the guard is finite"] += 1
                    ex("B inf, sum finite", "[%s] S=%s s=%s eta=%s g=%d n=%d w=%d c=%s sum=%s"
                       % (tag, hx(S), hx(s), hx(e), g, n, w, c, hx(sm)))
            elif not math.isfinite(sm):
                cs["B finite while the sum before the guard is not finite"] += 1
            Ex = exact_E(s, e, S, g, n, w, c)
            if Ex is None:
                if Bf != INF:
                    cs["viol: s or S infinite but B finite"] += 1
                    ex("viol", "[%s] %r B=%s" % (tag, (s, e, S, g, n, w, c), hx(Bf)))
                continue
            cs["exact checks"] += 1
            if Bf != INF:
                Bq = F(Bf)
                if Bq < Ex:
                    cs["viol: B < E"] += 1
                    ex("viol", "[%s] %r B=%s" % (tag, (s, e, S, g, n, w, c), hx(Bf)))
                if math.isfinite(sm) and F(sm) < Ex:
                    cs["viol: sum before the guard < E"] += 1
                    ex("viol sum", "[%s] %r" % (tag, (s, e, S, g, n, w, c)))
                if Ex >= F(2) ** -1000:
                    r = float((Bq / Ex - 1) / UF)
                    ext = [min(ext[0], r), max(ext[1], r)]
            allcases.append((s, e, S, g, n, w, c, Ex))
        per.append((name, cs))
        C.update(cs)
    # eta outside [0, 1) and nan: B = +inf; and the hypothesis (w + n + 8) u < 1/2
    for e in (NAN, 1.0, 1.0 + 2.0 ** -52, -TMIN, -0.5, INF, -INF):
        for (s, S) in ((0.0, 1.0), (0.1, 0.0), (1e-300, 1e300)):
            C["eta outside [0, 1) or nan: checked"] += 1
            C["eta outside [0, 1) or nan: B != inf"] += eig.quantum_number_bound(s, e, S, 2, 3, 3, False) != INF
    for (s, S) in ((NAN, 1.0), (0.1, NAN)):
        C["nan s or S: B = inf"] += eig.quantum_number_bound(s, 0.1, S, 2, 3, 3, False) == INF
    for c, n, w in ((False, 2 ** 52 - 5, 2), (True, 2 ** 52 - 9, 2), (True, 2 ** 51, 2 ** 51)):
        try:
            eig.quantum_number_bound(0.1, 0.1, 1.0, 1, n, w, c)
            C["outside (w + n + 8)u < 1/2: no exception"] += 1
        except ValueError:
            C["outside (w + n + 8)u < 1/2: ValueError"] += 1
    # numpy error handling: the default (warnings off for underflow) against np.errstate(all='raise')
    kinds = Counter()
    for (s, e, S) in ((0.0, 0.5, TMIN), (0.0, 0.0, OMEGA), (1e-200, 1e-300, 1.0), (0.1, 0.1, 1.0)):
        with np.errstate(all="raise"):
            try:
                eig.quantum_number_bound(s, e, S, 1, 1, 1, False)
                kinds["returns"] += 1
            except FloatingPointError as exc:
                kinds["FloatingPointError: " + str(exc).split(" encountered")[0]] += 1
    return C, EX, ext, per, allcases, kinds


SHORT = {}


def negative_controls_e(allcases):
    """NC-E1: the library with the outward steps removed (round to nearest, final guard kept);
    NC-E2: the evaluation before 3.3.1.dev0."""
    C = Counter()
    saved = {}
    plain = {"mul_up": np.multiply, "mul_down": np.multiply, "div_up": np.divide, "add_up": np.add,
             "sub_down": np.subtract, "add_down": np.add}
    for mod in (fp, eig):
        for name, fn in plain.items():
            if hasattr(mod, name):
                saved[(mod, name)] = getattr(mod, name)
                setattr(mod, name, fn)
    try:
        for (s, e, S, g, n, w, c, Ex) in allcases:
            with np.errstate(all="ignore"):
                B = float(eig.quantum_number_bound(s, e, S, g, n, w, c))
            C["NC-E1 checked"] += 1
            if B != INF and F(B) < Ex:
                C["NC-E1 steps removed: B < E"] += 1
    finally:
        for (mod, name), fn in saved.items():
            setattr(mod, name, fn)
    for (s, e, S, g, n, w, c, Ex) in allcases:
        with np.errstate(all="ignore"):
            try:
                B, tk = old_bound(s, e, S, g, n, w, c)
            except (OverflowError, ValueError):
                continue
        C["NC-E2 checked"] += 1
        if math.isfinite(B) and F(B) < Ex:
            C["NC-E2 old evaluation: B < E"] += 1
            if S >= 2.0 ** -1000 and e <= 0.5:
                sh = float((Ex - F(B)) / (UF * F(S)))
                key = "g = n = w = 1, real" if (g, n, w, c) == (1, 1, 1, False) else "other"
                SHORT[key] = max(SHORT.get(key, -INF), sh)
        if math.isfinite(tk) and F(tk) < F(S) * F(e) * (1 + F(e)) / (1 - F(e)):
            C["NC-E2 old evaluation: kappa term below its exact value"] += 1
    return C


# ----------------------------------------------------------------------------------------------------------------
# Corollary S4: certify_quantum_numbers end to end, against Proposition 7 at the exact quantities plus rnd
# ----------------------------------------------------------------------------------------------------------------
TRIPLES = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 40, 41), (12, 35, 37),
           (11, 60, 61), (28, 45, 53), (33, 56, 65)]


def rational_orthogonal(rng, k, rotations=True):
    """an exactly orthogonal k x k matrix of Fractions (Givens rotations with Pythagorean cosines, signs)"""
    Q = [[F(int(i == j)) for j in range(k)] for i in range(k)]
    if rotations and k > 1:
        for _ in range(2 * k):
            i, j = (int(v) for v in rng.choice(k, 2, replace=False))
            a, b, c = TRIPLES[int(rng.integers(len(TRIPLES)))]
            cs, sn = F(a, c), F(b, c) * (1 if rng.random() < 0.5 else -1)
            for r in range(k):
                qi, qj = Q[r][i], Q[r][j]
                Q[r][i], Q[r][j] = cs * qi - sn * qj, sn * qi + cs * qj
    for j in range(k):
        if rng.random() < 0.5:
            for r in range(k):
                Q[r][j] = -Q[r][j]
    return Q


def s4_case(rng, kind):
    """labels of S = diag(labels), exact orthogonal R (block diagonal in the sectors of S, so R's columns are exact
    eigenvectors of S), cluster columns Cl, and a binary64 X: R rounded, cluster columns mixed with columns of other
    sectors (s > 0) and rescaled (eta > 0); complex: cluster columns times the phase 0.6 + 0.8i"""
    nsec = int(rng.integers(2, 5))
    sizes = [int(v) for v in rng.integers(1, 3 if kind == "unit basis" else 4, nsec)]
    labels = [int(v) for v in rng.choice(np.arange(-3, 4), nsec, replace=False)]
    N = sum(sizes)
    lab = []
    R = [[F(0)] * N for _ in range(N)]
    o = 0
    for L, k in zip(labels, sizes):
        Q = rational_orthogonal(rng, k, rotations=(kind != "unit basis"))
        for i in range(k):
            for j in range(k):
                R[o + i][o + j] = Q[i][j]
        lab += [L] * k
        o += k
    g = int(rng.integers(1, min(4, N - 1) + 1))
    Cl = sorted(int(v) for v in rng.choice(N, g, replace=False))
    Rf = np.array([[float(v) for v in row] for row in R])
    X = Rf.copy()
    others = [j for j in range(N) if j not in Cl]
    snorm = max(abs(v) for v in lab)
    for cidx in Cl:
        diff = [j for j in others if lab[j] != lab[cidx]]
        if kind == "near threshold" and diff:
            # bound about 3 t^2 ||S||: aim at 0.3 to 1.5 times half the lattice spacing
            oj = diff[int(rng.integers(len(diff)))]
            t = math.sqrt((0.15 + 0.6 * float(rng.random())) / (3 * snorm))
            X[:, cidx] = X[:, cidx] + t * Rf[:, oj]
        elif diff and rng.random() < 0.85:
            oj = diff[int(rng.integers(len(diff)))]
            t = float(rng.random()) * 2.0 ** -int(rng.integers(1, 41))
            X[:, cidx] = X[:, cidx] + t * Rf[:, oj]
        if kind != "near threshold" and rng.random() < 0.6:
            eps = (1 if rng.random() < 0.5 else -1) * float(rng.random()) * 2.0 ** -int(rng.integers(2, 71))
            X[:, cidx] = X[:, cidx] * (1.0 + eps)
    if kind == "complex":
        X = X.astype(complex)
        for cidx in Cl:
            X[:, cidx] = X[:, cidx] * complex(0.6, 0.8)
    return np.array(lab, dtype=float), R, Cl, X


def mpf_of(v):
    if isinstance(v, F):
        return mp.mpf(v.numerator) / v.denominator
    v = complex(v)
    return mp.mpc(v.real, v.imag) if v.imag != 0 else mp.mpf(v.real)


def mp_eigvals(A):
    A = (A + A.H) / 2
    if any(mp.im(A[i, j]) != 0 for i in range(A.rows) for j in range(A.cols)):
        w = mp.eighe(A, eigvals_only=True)
    else:
        w = mp.eigsy(mp.matrix([[mp.re(A[i, j]) for j in range(A.cols)] for i in range(A.rows)]), eigvals_only=True)
    return [mp.re(w[i]) for i in range(len(w))]


def s4_exact(lab, R, Cl, X):
    """exact-quantity side (mpmath, 50 digits): s = ||Qhat Qhat^H - P||_2, eta = ||X^H X - I||_2, the eigenvalues m of
    X^H S X, ||S||_2"""
    N, g = len(lab), len(Cl)
    Xc = mp.matrix(N, g)
    for i in range(N):
        for j, c in enumerate(Cl):
            Xc[i, j] = mpf_of(X[i, c])
    G = Xc.H * Xc
    G = (G + G.H) / 2
    cplx = np.iscomplexobj(X)
    if cplx:
        w, V = mp.eighe(G)
    else:
        w, V = mp.eigsy(G)
    w = [mp.re(w[i]) for i in range(g)]
    eta = max(abs(v - 1) for v in w)
    Gis = V * mp.diag([1 / mp.sqrt(v) for v in w]) * V.H
    Qh = Xc * Gis
    Pm = mp.matrix(N, N)
    for i in range(N):
        for k in range(N):
            Pm[i, k] = mpf_of(sum((R[i][c] * R[k][c] for c in Cl), F(0)))
    s = max(abs(v) for v in mp_eigvals(Qh * Qh.H - Pm))
    Sm = mp.diag([mp.mpf(float(v)) for v in lab])
    m = sorted(mp_eigvals(Xc.H * Sm * Xc))
    return s, eta, m, mp.mpf(float(max(abs(v) for v in lab)))


def run_corollary_s4(rng, scale):
    mp.mp.dps = 50
    C = Counter()
    EX = {}
    ncase = max(30, int(240 * scale))
    tight = INF
    for it in range(ncase):
        kind = ("rotated real", "complex", "unit basis", "near threshold")[it % 4]
        lab, R, Cl, X = s4_case(rng, kind)
        N, g = len(lab), len(Cl)
        s_ex, eta_ex, m, Sn2 = s4_exact(lab, R, Cl, X)
        q = sorted(float(lab[c]) for c in Cl)
        dev = max(abs(mv - qv) for mv, qv in zip(m, q))
        C["S4 cases"] += 1
        C["S4 cases: " + kind] += 1
        if eta_ex < mp.mpf(2) ** -54:
            C["S4 cases with eta < 2^-54"] += 1
        p7 = 2 * s_ex ** 2 * Sn2 + eta_ex * (1 + eta_ex) / (1 - eta_ex) * Sn2
        if dev > p7 * (1 + mp.mpf(10) ** -30):
            C["INFO Proposition 7 itself violated (not re-derived here)"] += 1
        s_b = float(np.nextafter(np.nextafter(float(s_ex), INF), INF))
        eta_b = float(np.nextafter(np.nextafter(float(eta_ex), INF), INF))
        if not (s_b < 1 and eta_b < 1):
            C["S4 skipped: s or eta >= 1"] += 1
            continue
        ec = eig.certify_eigenspace(X, Cl, np.zeros(N), s_b, eta_b, 1.0)
        if ec is None:
            C["S4 skipped: certify_eigenspace returned None"] += 1
            continue
        sparse = rng.random() < 0.4
        S = sp.diags(lab, format="csr") if sparse else np.diag(lab)
        use_av = rng.random() < 0.3
        if use_av:
            rec = eig.certify_quantum_numbers(ec, X, S, "S", commutation_certified=True,
                                              allowed_values=np.arange(-4.0, 5.0))
        else:
            rec = eig.certify_quantum_numbers(ec, X, S, "S", lattice=1.0, commutation_certified=True)
        B = float(rec["bound"])
        C["S4 status " + rec["status"]] += 1
        Snorm = float(fp.inf_norm_upper(S))
        width = int(np.diff(sp.csr_matrix(S).indptr).max()) if sparse else N
        c = bool(np.iscomplexobj(X[:, Cl]))
        Ex = exact_E(ec.sin_theta, ec.eta, Snorm, g, N, width, c)
        C["S4 exact Lemma E checks"] += 1
        if B != INF and (Ex is None or F(B) < Ex):
            C["S4 viol: B < E at the certificate's s, eta and S"] += 1
            EX.setdefault("S4 E", []).append("case %d B=%s" % (it, hx(B)))
        # Corollary S4: B >= Proposition 7 at the exact quantities + rnd at the given bounds
        gam = gamma_exact(N, width, c)
        eg = mp.mpf(F(ec.eta).numerator) / F(ec.eta).denominator
        Sg = mp.mpf(Snorm)
        rnd = mpf_of(gam) * Sg * (1 + eg) * g + 10 * g * g * mp.mpf(2) ** -53 * Sg * (1 + eg)
        rhs = p7 + rnd
        Bm = mp.mpf(B) if B != INF else mp.inf
        if Bm < rhs:
            if (rhs - Bm) <= rhs * mp.mpf(10) ** -30:
                C["S4 corollary undecided (within 10^-30)"] += 1
            else:
                C["S4 viol: B < Prop. 7 (exact quantities) + rnd"] += 1
                EX.setdefault("S4 corollary", []).append("case %d B=%s rhs=%s" % (it, hx(B), mp.nstr(rhs, 20)))
        if B != INF and rhs > 0:
            tight = min(tight, float((Bm - rhs) / Bm / mp.mpf(2) ** -53))
        if dev > Bm:
            C["S4 viol: |m_j - q_j| > B (exact eigenvalues of X^H S X)"] += 1
        if rec["status"] == "CERTIFIED" and sorted(rec["certified_values"]) != q:
            C["S4 viol: CERTIFIED with wrong values"] += 1
            EX.setdefault("S4 wrong", []).append("case %d %s vs %s" % (it, rec["certified_values"], q))
        est = sorted(rec["estimates"])
        if max(abs(a - b) for a, b in zip(est, q)) > B:
            C["INFO |est_j - q_j| > B (computed eigenvalues; rests on the eigensolver allowance)"] += 1
        # NC-S4: the bound without the kappa term (2 s^2 ||S|| + rnd): the exact deviations must exceed it somewhere
        nc = 2 * mp.mpf(s_b) ** 2 * Sg + rnd
        if dev > nc:
            C["NC-S4 no kappa term: |m_j - q_j| > 2 s^2 S + rnd"] += 1
    return C, EX, tight


# ----------------------------------------------------------------------------------------------------------------
# Lemma V: the Lemma 5 term of certify_variational on MPS trial states with a raised contraction error
# ----------------------------------------------------------------------------------------------------------------
def make_H(rng, N, kind, hexp):
    if kind == "dense complex":
        A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
        H = A + A.conj().T
    elif kind == "sparse real":
        A = sp.random(N, N, density=0.35, random_state=int(rng.integers(1 << 30)), format="csr")
        A.data = rng.standard_normal(A.data.size)
        H = (A + A.T).tocsr()
    else:
        A = rng.standard_normal((N, N))
        H = A + A.T
    return H * 2.0 ** hexp


def make_mps(rng, L, cplx, xexp):
    dims = [1] + [int(rng.integers(1, 4)) for _ in range(L - 1)] + [1]
    T = []
    for j in range(L):
        A = rng.standard_normal((dims[j], 2, dims[j + 1]))
        if cplx:
            A = A + 1j * rng.standard_normal(A.shape)
        T.append(A * (2.0 ** xexp if j == 0 else 1.0))
    return T


def exact_contraction(T):
    """the source MPS psi in exact arithmetic (Fractions; real tensors), same index order as state_from_mps"""
    cur = [[F(float(v)) for v in row] for row in T[0][0]]                  # (d1, D1)
    for A in T[1:]:
        D0, d, D1 = A.shape
        Af = [[[F(float(A[a, s, b])) for b in range(D1)] for s in range(d)] for a in range(D0)]
        nxt = []
        for row in cur:
            for s in range(d):
                nxt.append([sum((row[a] * Af[a][s][b] for a in range(D0)), F(0)) for b in range(D1)])
        cur = nxt
    return [row[0] for row in cur]


def rq_exact(Hf, y):
    """exact Rayleigh quotient of a rational vector y for a rational symmetric matrix Hf (lists of Fractions)"""
    n = len(y)
    num = F(0)
    for i in range(n):
        if y[i]:
            num += y[i] * sum((Hf[i][j] * y[j] for j in range(n) if Hf[i][j] and y[j]), F(0))
    return num / sum((v * v for v in y), F(0))


def lemma_v_statement(r, xn, xl, e, Hn, M):
    """theta_d as the statement of Lemma V writes it (one directed step per operation), binary64 e"""
    e = float(e)
    with np.errstate(all="ignore"):
        d = float(np.nextafter(np.subtract(xl, e), -INF))
        if not d > 0:
            return INF
        den = float(np.nextafter(np.multiply(d, d), -INF))
        if not den > 0:
            return INF
        a = np.nextafter(np.multiply(2.0 * r, xn), INF)
        a = np.nextafter(np.multiply(a, e), INF)
        b = np.nextafter(np.add(Hn, M), INF)
        b = np.nextafter(np.multiply(b, e), INF)
        b = np.nextafter(np.multiply(b, e), INF)
        t = float(np.nextafter(np.divide(np.nextafter(np.add(a, b), INF), den), INF))
        t = float(fp.up(t))
    return t if math.isfinite(t) else INF


def lemma_v_nearest(r, xn, xl, e, Hn, M):
    """NC-V1: the same expression rounded to nearest, no steps, no guard"""
    e = float(e)
    d = xl - e
    den = d * d
    if not den > 0:
        return INF
    return ((2.0 * r * xn) * e + ((Hn + M) * e) * e) / den


def worst_delta(Hd, x, e, sign, rng, iters=60):
    """a selector: d with ||d|| = e that makes sign * (theta(x + d) - theta(x)) large (projected gradient ascent
    from the residual, the extreme eigenvectors and a random start)"""
    th0 = x @ Hd @ x / (x @ x)
    w, V = np.linalg.eigh(Hd)
    starts = [Hd @ x - th0 * x, V[:, -1], V[:, 0], rng.standard_normal(x.size)]
    best, bestf = None, -INF

    def f(d):
        y = x + d
        return sign * (y @ Hd @ y / (y @ y) - th0)

    for v in starts:
        nv = np.linalg.norm(v)
        if not nv > 0:
            continue
        for sv in (1.0, -1.0):
            d = sv * v * (e / nv)
            fd = f(d)
            step = 0.5 * e
            for _ in range(iters):
                y = x + d
                yy = y @ y
                grad = sign * 2 * (Hd @ y - (y @ Hd @ y / yy) * y) / yy
                gp = grad - (grad @ d) / (d @ d) * d
                ng = np.linalg.norm(gp)
                if not ng > 0:
                    break
                dn = d + step * gp / ng
                dn = dn * (e / np.linalg.norm(dn))
                fn = f(dn)
                if fn > fd:
                    d, fd = dn, fn
                    step *= 1.5
                else:
                    step *= 0.5
                    if step < e * 2.0 ** -40:
                        break
            if fd > bestf:
                best, bestf = d, fd
    return best


def sqrt_upper(q, K=120):
    """a rational >= sqrt(q) for a Fraction q > 0"""
    p, d = q.numerator, q.denominator
    return F(math.isqrt((p * d) << (2 * K)) + 1, d << K)


def exact_perturbed_rq(Hf, xF, d, e):
    """y = x + t d with the rational t = e / sqrt_upper(||d||^2) <= e / ||d|| (so ||t d|| <= e exactly), and
    theta(y) exactly"""
    dF = [F(float(v)) for v in d]
    nd2 = sum((v * v for v in dF), F(0))
    if nd2 == 0:
        return None
    tF = F(float(e)) / sqrt_upper(nd2)
    y = [a + tF * b for a, b in zip(xF, dF)]
    return rq_exact(Hf, y)


F32MAX = [0.0]


def run_lemma_v(rng, scale):
    mp.mp.dps = 40
    C = Counter()
    EX = {}
    closest = (-INF, INF, "")

    def ex(key, s):
        lst = EX.setdefault(key, [])
        if len(lst) < 3:
            lst.append(s)

    nstate = max(6, int(24 * scale))
    kinds = ("dense real", "sparse real", "dense complex")
    hexps = (0, 0, 0, 40, -40, 300, -300, 900)
    xexps = (0, 0, 0, 30, -30, 200, -200, -500)
    f32_notes = Counter()
    for it in range(nstate):
        kind = kinds[it % 3]
        L = 3 + (it % 2)
        N = 2 ** L
        hexp = hexps[it % len(hexps)]
        xexp = xexps[(it // 3) % len(xexps)]
        H = make_H(rng, N, kind, hexp)
        T = make_mps(rng, L, kind == "dense complex", xexp)
        st = var.state_from_mps(T)
        x = st.vector
        uc = not (hexp < -100 or xexp < -100)
        xn, xl = float(fp.norm2_upper(x)), float(fp.norm2_lower(x))
        Hd = H.toarray() if sp.issparse(H) else np.asarray(H)
        real = not np.iscomplexobj(Hd) and not np.iscomplexobj(x)
        # exact-quantity side of Lemma 5 (mpmath, 40 digits)
        xm = [mpf_of(v) for v in x]
        Hm = mp.matrix([[mpf_of(Hd[i, j]) for j in range(N)] for i in range(N)])
        normx = mp.sqrt(mp.fsum(abs(v) ** 2 for v in xm))
        Hx = [mp.fsum(Hm[i, j] * xm[j] for j in range(N)) for i in range(N)]
        thx = mp.re(mp.fsum(mp.conj(xm[i]) * Hx[i] for i in range(N))) / normx ** 2
        rtrue = mp.sqrt(mp.fsum(abs(Hx[i] - thx * xm[i]) ** 2 for i in range(N))) / normx
        Hnorm = max(abs(v) for v in mp_eigvals(Hm))
        if real:
            Hf = [[F(float(Hd[i, j])) for j in range(N)] for i in range(N)]
            xF = [F(float(v)) for v in x]
            thF = rq_exact(Hf, xF)
            src = exact_contraction(T)
            thsrc = rq_exact(Hf, src)
            dist2 = sum(((a - b) ** 2 for a, b in zip(src, xF)), F(0))
        es = [("xl 2^-%d" % k, xl * 2.0 ** -k) for k in (1, 2, 3, 6, 10, 20, 30, 40, 53, 60, 100)]
        es += [("xl (1 - 2^-%d)" % k, xl * (1 - 2.0 ** -k)) for k in (1, 4, 10, 20, 30, 40, 50)]
        es += [("pred(xl)", math.nextafter(xl, 0.0)), ("xl", xl), ("succ(xl)", math.nextafter(xl, INF)),
               ("2 xl", 2 * xl), ("1e300", 1e300), ("2^-1074", TMIN), ("2^-1060", 2.0 ** -1060),
               ("2^-600", 2.0 ** -600), ("original contraction error", st.contraction_error)]
        es += [("special inf", INF), ("special nan", NAN), ("special -1", -1.0), ("special 0", 0.0)]
        x32 = np.float32(xl)
        f32_notes["float32 rounding of xl upward" if float(x32) > xl else "float32 rounding of xl not upward"] += 1
        e32 = x32
        for k in (1, 2, 3):
            e32 = np.nextafter(e32, np.float32(-np.inf))
            if float(e32) > 0:
                es.append(("FINDING np.float32 e, %d float32 steps below fl32(xl)" % k, e32))
        if real and st.contraction_error > 0:
            C["V: source MPS within the original contraction error (Lemma 4 of E-05, info)"] += \
                dist2 <= F(st.contraction_error) ** 2
            C["V: source MPS checked (info)"] += 1
        for (lbl, e) in es:
            st2 = dataclasses.replace(st, contraction_error=e)
            try:
                with np.errstate(all="ignore"):
                    rec = var.certify_variational(H, st2, underflow_check=uc)
            except Exception as exc:                     # noqa: BLE001 (counted and shown)
                C["V: certify_variational raised %s" % type(exc).__name__] += 1
                ex("raised", "state %d %s: %s" % (it, lbl, exc))
                continue
            th = rec.get("theta")
            if th is None:
                C["V: no Rayleigh data (statements not checked)"] += 1
                continue
            td = rec["state"].get("theta_source_vs_contracted")
            ef = float(e)
            special = lbl.startswith("special")
            finding = lbl.startswith("FINDING")
            if special:
                key = "V special e = %s: " % lbl.split()[1]
                C[key + ("term recorded as %r" % td if td is not None else "no term recorded")] += 1
                if lbl == "special nan":
                    C[key + "contraction_error in the record is nan"] += \
                        rec["state"]["contraction_error"] != rec["state"]["contraction_error"]
                continue
            if td is None:
                C["V: no term recorded for e > 0"] += 1
                ex("no term", "state %d %s" % (it, lbl))
                continue
            r = th["residual_radius_stored"]
            lo = th["lower"] if th["lower"] is not None else NAN
            hi = th["upper"] if th["upper"] is not None else NAN
            Hn = rec["operator"]["norm_upper_bound"] or INF
            M = max(abs(lo), abs(hi))
            grp = "FINDING" if finding else "V"
            C[grp + ": cases"] += 1
            model = lemma_v_statement(r, xn, xl, ef, Hn, M)
            if not (model == td):
                C[grp + ": code differs from the statement's formula"] += 1
                ex(grp + " code != statement", "state %d %s td=%s model=%s" % (it, lbl, hx(td), hx(model)))
            if td == INF:
                C[grp + ": theta_d = inf"] += 1
                continue
            C[grp + ": finite theta_d"] += 1
            if not F(xl) > F(ef):
                C[grp + " viol: theta_d finite but xl <= e"] += 1
            if not all(math.isfinite(v) for v in (r, xn, Hn, M)):
                C[grp + " viol: theta_d finite with an infinite input"] += 1
                continue
            eF = F(ef)
            rhs = (2 * F(r) * F(xn) * eF + (F(Hn) + F(M)) * eF * eF) / (F(xl) - eF) ** 2
            if F(td) < rhs:
                C[grp + " viol: theta_d < (2 r xbar e + (Hbar + M) e^2)/(xl - e)^2"] += 1
                if finding:
                    F32MAX[0] = max(F32MAX[0], float(rhs / F(td)))
                ex(grp + " formula", "state %d %s e=%s td=%s rhs/td-1=%.3e" % (it, lbl, hx(ef), hx(td),
                                                                              float(rhs / F(td) - 1)))
            nr = lemma_v_nearest(r, xn, xl, ef, Hn, M)
            if math.isfinite(nr) and F(nr) < rhs:
                C["NC-V1 to nearest, no steps: below the exact right-hand side"] += 1
            C["NC-V1 checked"] += 1
            # the chain through Lemma 5 of E-05 (mpmath)
            em = mp.mpf(ef)
            if normx > em:
                l5 = (2 * rtrue * normx * em + (Hnorm + abs(thx)) * em ** 2) / (normx - em) ** 2
                tdm = mp.mpf(td)
                if tdm < l5:
                    if l5 - tdm <= l5 * mp.mpf(10) ** -30:
                        C[grp + ": Lemma 5 chain undecided"] += 1
                    else:
                        C[grp + " viol: theta_d < Lemma 5 bound at the exact quantities"] += 1
                        ex(grp + " L5", "state %d %s" % (it, lbl))
                C[grp + ": Lemma 5 chain checked"] += 1
            hyp = (mp.mpf(xn) >= normx >= mp.mpf(xl), mp.mpf(r) >= rtrue, mp.mpf(Hn) >= Hnorm, mp.mpf(M) >= abs(thx))
            for hk, ok in zip(("xbar >= ||psi_hat|| >= xl", "r_stored >= r(psi_hat)", "Hbar >= ||H||",
                               "M >= |theta(psi_hat)|"), hyp):
                if not ok:
                    C[grp + " hypothesis of Lemma V failed: " + hk] += 1
            # the final claim, exactly: |theta(psi) - theta(psi_hat)| <= theta_d for chosen psi, ||psi - psi_hat|| <= e
            if real:
                for sign in (1.0, -1.0):
                    d = worst_delta(Hd, x, ef, sign, rng)
                    if d is None:
                        continue
                    thy = exact_perturbed_rq(Hf, xF, d, ef)
                    if thy is None:
                        continue
                    dth = abs(thy - thF)
                    C[grp + ": worst-case perturbations checked exactly"] += 1
                    if dth > F(td):
                        C[grp + " viol: |theta(psi) - theta(psi_hat)| > theta_d"] += 1
                        ex(grp + " final", "state %d %s" % (it, lbl))
                    ratio = float(dth / F(td)) if td > 0 else 0.0
                    if ratio > closest[0] and not finding:
                        closest = (ratio, float((1 - dth / F(td)) / UF), "state %d (%s), e = %s" % (it, lbl, hx(ef)))
                    nc2 = (2 * F(r) * F(xn) * eF + (F(Hn) + F(M)) * eF * eF) / (F(xn) + eF) ** 2
                    C["NC-V2 checked"] += 1
                    if dth > nc2:
                        C["NC-V2 denominator (xbar + e)^2: |theta(psi) - theta(psi_hat)| above it"] += 1
                if st.contraction_error > 0 and ef >= st.contraction_error:
                    C[grp + ": exact source MPS checked"] += 1
                    if abs(thsrc - thF) > F(td):
                        C[grp + " viol: source MPS outside theta_d"] += 1
    return C, EX, closest, f32_notes



# ----------------------------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------------------------
def show(C, keys=None, width=100):
    for k in sorted(C) if keys is None else keys:
        P("  %-*s %d" % (width, k, C[k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    warnings.simplefilter("ignore", RuntimeWarning)      # overflow/invalid warnings of the code under test
    rng = np.random.default_rng(args.seed)
    P("adversarial_s4_quantum-numbers.py -- independent exact check of Lemmas N, G, Q, E, Corollary S4 and Lemma V")
    P("(independent re-derivation, rule D-12; UNVERIFIED (D-12); not a human check)")
    try:
        import subprocess
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=REPO).stdout.strip() or "unknown"
    except OSError:
        rev = "unknown"
    P("code under test: certify_ed %s at commit %s" % (getattr(certify_ed, "__version__", "?"), rev))
    P("host: Python %s, NumPy %s, SciPy %s, mpmath %s, %s; scale %.3g, seed %d"
      % (platform.python_version(), np.__version__, scipy.__version__, mp.__version__, platform.platform(),
         args.scale, args.seed))
    P()
    P("== 0. Environment named by the model (M-RN) ==")
    pr = fp.probe_float_environment()
    P("  fp.probe_float_environment(): hypotheses hold = %s; checks = %s" % (pr["standard_model_hypotheses_hold"],
                                                                             sorted(pr["checks"])))
    has_ofr = "ops_full_range" in pr["checks"]
    P("  check named 'ops_full_range' present: %s; 'gradual_underflow' present: %s"
      % (has_ofr, "gradual_underflow" in pr["checks"]))
    edges = [("nextafter(+inf, -inf) == Omega", float(np.nextafter(np.inf, -np.inf)) == OMEGA),
             ("nextafter(0, +inf) == 2^-1074", float(np.nextafter(0.0, np.inf)) == TMIN),
             ("nextafter(-0, +inf) == 2^-1074", float(np.nextafter(-0.0, np.inf)) == TMIN),
             ("nextafter(+0, -inf) == -2^-1074", float(np.nextafter(0.0, -np.inf)) == -TMIN),
             ("nextafter(+inf, +inf) == +inf", float(np.nextafter(np.inf, np.inf)) == INF),
             ("nextafter(-inf, +inf) == -Omega", float(np.nextafter(-np.inf, np.inf)) == -OMEGA)]
    for d, ok in edges:
        P("  %-40s %s" % (d, ok))
    P("  NumPy promotion of a Python float with np.float32 (NEP 50): np.subtract(0.9, np.float32(0.1)).dtype = %s"
      % np.subtract(0.9, np.float32(0.1)).dtype)
    P()
    exp = []

    def E(desc, ok):
        exp.append((desc, bool(ok)))

    P("== 1. Lemma N: one outward step bounds +, -, *, / (exact integer comparison) ==")
    CN, REG, EXN, names = run_lemma_n(rng, args.scale)
    for nm, k in names:
        P("  %s: %d pairs" % (nm, k))
    P("  regions of the exact results reached:")
    show(REG, width=70)
    keys = [k for k in sorted(CN) if not k.startswith("NC") and not k.startswith("exact")]
    show(CN, keys, width=70)
    P("  negative control (the plain round-to-nearest result taken as the bound):")
    show(CN, [k for k in sorted(CN) if k.startswith("NC") or k.startswith("exact")], width=70)
    for k, v in EXN.items():
        P("  example %s: %s" % (k, v[:2]))
    vN = sum(v for k, v in CN.items() if k.endswith(":viol") or k.startswith("two-sided viol"))
    E("Lemma N: 0 violations of the six library functions and of pred(zh) <= z <= succ(zh) (%d checks)"
      % sum(v for k, v in CN.items() if k.startswith("checked:")), vN == 0)
    E("host: every numpy +, -, *, / result is a nearest value (M-RN), 0 deviations",
      sum(v for k, v in CN.items() if k.startswith("host")) == 0)
    E("negative control: plain round to nearest is below z somewhere for each of *, /, +, -",
      all(CN["NC plain result below z:" + op] > 0 for op in ("mul", "div", "add", "sub")))
    P()
    P("== 2. Lemma G: gamma_dot_up(n, c) >= gamma_n (real), 2 gamma_{n+4} (complex) ==")
    CG, EXG, extG = run_lemma_g(rng, args.scale)
    show(CG, width=70)
    P("  (G/gamma - 1)/u over the checked cases: min %.4f, max %.4f (not pass/fail)" % tuple(extG))
    E("Lemma G: 0 violations in %d exact checks" % CG["G: checked"], CG["G: viol"] == 0 and CG["G: checked"] > 0)
    E("Lemma G: mu >= 1/2 raises ValueError", CG["G: mu >= 1/2 but no ValueError"] == 0)
    E("negative control: gamma_dot (to nearest) is below the exact constant somewhere (%d)"
      % CG["NC gamma_dot (round to nearest) below the exact constant"],
      CG["NC gamma_dot (round to nearest) below the exact constant"] > 0)
    P()
    P("== 3. Lemma Q: q = div_up(eta, sub_down(1, eta)) >= eta/(1 - eta) = 2 kappa + kappa^2, finite ==")
    CQ, EXQ, extQ, oldsh = run_lemma_q(rng, args.scale)
    show(CQ, width=80)
    P("  (q (1 - eta)/eta - 1)/u over eta >= 2^-1000: min %.4f, max %.4f (not pass/fail; below, the subnormal grid "
      "makes q up to twice eta/(1 - eta))" % tuple(extQ))
    P("  old kappa term (2 kappa + kappa^2)(1 + eta), S = 1: largest absolute shortfall for eta <= 1/2 %.4f u at eta "
      "= %s; largest relative shortfall %.4f u at eta = %s (not pass/fail)" % (oldsh[0] + oldsh[1]))
    E("Lemma Q: 0 violations and 0 non-finite q in %d exact checks" % CQ["Q: checked"],
      CQ["Q: viol"] == 0 and CQ["Q: q not finite"] == 0)
    E("negative control: q to nearest without steps falls below eta/(1 - eta) (%d)"
      % CQ["NC q to nearest, no steps: below eta/(1 - eta)"],
      CQ["NC q to nearest, no steps: below eta/(1 - eta)"] > 0)
    E("negative control: the old kappa formula falls below eta/(1 - eta), in particular for every 0 < eta < 2^-54 "
      "(%d of %d)" % (CQ["NC old kappa formula below eta/(1 - eta), 0 < eta < 2^-54"], CQ["0 < eta < 2^-54"]),
      CQ["NC old kappa formula below eta/(1 - eta), 0 < eta < 2^-54"] == CQ["0 < eta < 2^-54"] > 0)
    P()
    P("== 4. Lemma E: quantum_number_bound is +inf or >= E (exact Fractions) ==")
    CE, EXE, extE, per, allcases, kinds = run_lemma_e(rng, args.scale)
    for nm, cs in per:
        P("  %s" % nm)
        P("      " + "; ".join("%s %d" % (k, v) for k, v in sorted(cs.items())))
    show(CE, [k for k in sorted(CE) if not k.startswith("code")], width=80)
    P("  code differs from up(sum) of the excerpt: %d" % CE["code differs from up(sum) of the excerpt"])
    P("  (B/E - 1)/u over finite B and E >= 2^-1000: min %.4f, max %.4f (not pass/fail)" % tuple(extE))
    P("  np.errstate(all='raise') around the call: %s" % dict(kinds))
    for k, v in EXE.items():
        P("  example %s: %s" % (k, v[:2]))
    CNC = negative_controls_e(allcases)
    show(CNC, width=80)
    P("  NC-E2, eta <= 1/2 and S >= 2^-1000: largest (E - B_old)/(u S) where B_old < E: %s (not pass/fail; E "
      "contains the allowance rnd, 16u(1 + eta)S for g = n = w = 1 real)" % {k: round(v, 4) for k, v in SHORT.items()})
    vE = sum(v for k, v in CE.items() if k.startswith("viol"))
    E("Lemma E: 0 violations (B < E, sum before the guard < E, finite B with infinite s or S) in %d exact checks"
      % CE["exact checks"], vE == 0 and CE["exact checks"] > 0)
    E("Lemma E: B is never nan; eta outside [0, 1) or nan gives +inf",
      CE["B is nan"] == 0 and CE["eta outside [0, 1) or nan: B != inf"] == 0)
    E("Lemma E: the code equals up() of the excerpt's sum bit for bit",
      CE["code differs from up(sum) of the excerpt"] == 0)
    E("Lemma E: no finite B from a non-finite sum", CE["B finite while the sum before the guard is not finite"] == 0)
    E("negative control NC-E1 (outward steps removed, guard kept): B < E somewhere (%d)"
      % CNC["NC-E1 steps removed: B < E"], CNC["NC-E1 steps removed: B < E"] > 0)
    E("negative control NC-E2 (evaluation before 3.3.1): kappa term below its exact value somewhere (%d)"
      % CNC["NC-E2 old evaluation: kappa term below its exact value"],
      CNC["NC-E2 old evaluation: kappa term below its exact value"] > 0)
    P("  OBSERVATION (statement: 'B = +inf exactly when the computed sum is not finite'): B = +inf while the sum "
      "before the guard is finite in %d cases" % CE["B = inf while the sum before the guard is finite"])
    P()
    P("== 5. Corollary S4: certify_quantum_numbers end to end (mpmath 50 digits for the exact quantities) ==")
    CS, EXS, tight = run_corollary_s4(rng, args.scale)
    show(CS, width=90)
    P("  smallest (B - Prop. 7 at the exact quantities - rnd)/B in units of u: %.4f (not pass/fail)" % tight)
    for k, v in EXS.items():
        P("  example %s: %s" % (k, v[:2]))
    vS = sum(v for k, v in CS.items() if k.startswith("S4 viol"))
    E("Corollary S4: 0 violations (B >= E, B >= Prop. 7 + rnd, |m_j - q_j| <= B, no wrong CERTIFIED) in %d cases"
      % CS["S4 exact Lemma E checks"], vS == 0 and CS["S4 exact Lemma E checks"] > 0)
    E("Corollary S4: some cases CERTIFIED (%d) and some INCONCLUSIVE (%d)"
      % (CS["S4 status CERTIFIED"], CS["S4 status INCONCLUSIVE"]),
      CS["S4 status CERTIFIED"] > 0 and CS["S4 status INCONCLUSIVE"] > 0)
    E("negative control NC-S4 (no kappa term): exact deviations exceed it (%d)"
      % CS["NC-S4 no kappa term: |m_j - q_j| > 2 s^2 S + rnd"],
      CS["NC-S4 no kappa term: |m_j - q_j| > 2 s^2 S + rnd"] > 0)
    P()
    P("== 6. Lemma V: theta_source_vs_contracted of certify_variational, MPS states, raised contraction error ==")
    CV, EXV, closest, f32 = run_lemma_v(rng, args.scale)
    show(CV, width=100)
    P("  float32 rounding of xl: %s" % dict(f32))
    P("  closest approach |theta(psi) - theta(psi_hat)| / theta_d (exact, binary64 e): %.9f (1 - ratio = %.2f u) at %s"
      % closest)
    for k, v in EXV.items():
        P("  example %s: %s" % (k, v[:2]))
    vV = sum(v for k, v in CV.items() if k.startswith("V viol"))
    E("Lemma V: 0 violations for binary64 e (theta_d >= RHS, xl > e when finite, Lemma 5 chain, final claim) in %d "
      "cases" % CV["V: cases"], vV == 0 and CV["V: cases"] > 0)
    E("Lemma V: the code equals the statement's formula bit for bit (binary64 e)",
      CV["V: code differs from the statement's formula"] == 0)
    E("Lemma V: the final claim was checked exactly (%d perturbations)"
      % CV["V: worst-case perturbations checked exactly"],
      CV["V: worst-case perturbations checked exactly"] > 0)
    E("negative control NC-V1 (to nearest, no steps): below the exact right-hand side (%d of %d)"
      % (CV["NC-V1 to nearest, no steps: below the exact right-hand side"], CV["NC-V1 checked"]),
      CV["NC-V1 to nearest, no steps: below the exact right-hand side"] > 0)
    E("negative control NC-V2 (denominator (xbar + e)^2): exceeded by an exact perturbation (%d of %d)"
      % (CV["NC-V2 denominator (xbar + e)^2: |theta(psi) - theta(psi_hat)| above it"], CV["NC-V2 checked"]),
      CV["NC-V2 denominator (xbar + e)^2: |theta(psi) - theta(psi_hat)| above it"] > 0)
    fV = CV["FINDING viol: theta_d < (2 r xbar e + (Hbar + M) e^2)/(xl - e)^2"]
    fL5 = CV["FINDING viol: theta_d < Lemma 5 bound at the exact quantities"]
    P("  FINDING (outside the statement's hypothesis 'e binary64'; the code accepts it): np.float32 contraction error,"
      " theta_d below the right-hand side of Lemma V in %d of %d cases (%d of them also below the Lemma 5 bound at"
      " the exact quantities); largest right-hand side / theta_d = %.4f" % (fV, CV["FINDING: cases"], fL5, F32MAX[0]))
    P()
    P("== 7. Expectations ==")
    for d, ok in exp:
        P("  [%s] %s" % ("ok" if ok else "FAIL", d))
    nbad = sum(not ok for _, ok in exp)
    total_viol = vN + CG["G: viol"] + CQ["Q: viol"] + CQ["Q: q not finite"] + vE + vS + vV
    nchk = (sum(v for k, v in CN.items() if k.startswith("checked:")) + CG["G: checked"] + CQ["Q: checked"]
            + CE["exact checks"] + CS["S4 exact Lemma E checks"] + CV["V: cases"])
    P()
    P("violations inside the hypotheses: %d (Lemma N %d, G %d, Q %d, E %d, S4 %d, V %d); exact checks: %d "
      "(N %d, G %d, Q %d, E %d, S4 %d, V %d); findings outside the hypotheses: float32 e %d, B = inf with a finite sum"
      " %d; expectations not met: %d; wall time %.0f s"
      % (total_viol, vN, CG["G: viol"], CQ["Q: viol"] + CQ["Q: q not finite"], vE, vS, vV, nchk,
         sum(v for k, v in CN.items() if k.startswith("checked:")), CG["G: checked"], CQ["Q: checked"],
         CE["exact checks"], CS["S4 exact Lemma E checks"], CV["V: cases"], fV,
         CE["B = inf while the sum before the guard is finite"], nbad, time.time() - t0))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(LINES) + "\n")
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
