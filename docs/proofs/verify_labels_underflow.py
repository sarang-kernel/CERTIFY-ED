"""Computational verification of docs/proofs/labels_underflow.md, in exact rational arithmetic (fractions.Fraction).

Checked, with no rounding anywhere in the checks:
  Lemma X  eigenspace._label_decision decides exactly: ok equals the condition B < h and |label - e| <= B evaluated by
           an independent oracle in integers and Fractions, the labels are the nearest lattice points or allowed values,
           and when ok every lattice point or allowed value within B of e is the label (lattices 1/2, 1, 1/3, 1/10, the
           float 0.1, Decimal('0.1'), small and huge powers of two; allowed values S(S+1), random Fractions and floats;
           computed values placed at, one ulp inside and one ulp outside a decision boundary); on the lattices 1/2 and 1
           and the sets S(S+1) the decisions and values equal those of the 3.3.1 binary64 code;
  Lemma A  fp.umin_term(c) >= c 2^-1075 for integers and floats over the whole range;
  Lemma I  fp.inf_norm_upper(W) >= ||W||_inf for real and complex W with entries in and below the normal range;
  Lemma K  davis_kahan.commutator_bound(H, S)['bound'] >= ||HS - SH||_inf for random sparse Hermitian H, S, real and
           complex, at scales whose products underflow (2^-480 to 2^-559) and of ordinary size, and for the 2 x 2 case
           H = [[0, a], [a, 0]], S = diag(b, -b) with ab near 2^-1076;
  Lemma F  the formation of X^H S X as the label functions do it: ||M_hat - X^H S X||_F <= gamma S_r (1 + eta) g with
           eta >= ||X^H X - I||_F, for S with every nonzero component at least 2^-900 and vectors with entries whose
           products underflow, real and complex; the largest ratio of the error to the bound is printed.
Negative controls (each must be detected at least once, or the run fails): (a) the 3.3.1 binary64 decision differs from
the exact one on a general lattice or general allowed values; (b) math.ldexp(c, -1075) without + ULP_MIN is below
c 2^-1075; (c) row sums of numpy.abs without the factors of inf_norm_upper are below ||W||_inf for complex entries in
the subnormal range; (d) the 3.3.1 commutator bound (one guard over relative errors) is below ||HS - SH||_inf; (e) the
commutator bound with umin_term set to 0 is below ||HS - SH||_inf; (f) the formation error exceeds gamma S_r (1 + eta) g
for S = 5000 2^-1074 I on 256 sites and the uniform unit vector (the condition on S is needed).

Usage: python docs/proofs/verify_labels_underflow.py [--cases 20000] [--seed 7]
"""
from __future__ import annotations

import argparse
import decimal
import math
import os
import sys
from fractions import Fraction as F
from math import isqrt

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from certify_ed import davis_kahan as dk  # noqa: E402
from certify_ed import fp  # noqa: E402
from certify_ed.eigenspace import _label_decision  # noqa: E402
from certify_ed.fp import gamma_dot, inf_norm_upper, umin_term, up  # noqa: E402

UMIN = F(1, 2 ** 1075)
UF = F(1, 2 ** 53)
TINY = 2.0 ** -1074


class Tally:
    def __init__(self):
        self.rows = []

    def add(self, name, cases, violations, note=""):
        self.rows.append((name, cases, violations, note))
        print(f"{name:62s} cases {cases:8d}  violations {violations:6d}  {note}")


def sqrt_up(q: F) -> F:
    """A Fraction >= sqrt(q) for q >= 0, within 2^-64 relative."""
    if q == 0:
        return F(0)
    p, r = q.numerator, q.denominator
    if isqrt(p) ** 2 == p and isqrt(r) ** 2 == r:
        return F(isqrt(p), isqrt(r))                         # exact (a real entry, or a Pythagorean modulus)
    k = r.bit_length() + p.bit_length() // 2 + 64
    return F(isqrt(p * r * 4 ** k) + 1, r * 2 ** k)


def ex(z):
    """(re, im) of a binary64 real or complex number as Fractions."""
    return F(float(np.real(z))), F(float(np.imag(z)))


def gamma_exact(m):
    return m * UF / (1 - m * UF)


# ------------------------------------------------------------------------------------------------------ Lemma X

def oracle(e, B, lattice=None, values=None):
    """Independent exact decision: integers for the lattice, a scan for the values."""
    e, B = [F(x) for x in e], F(B)
    if values is None:
        L = F(lattice)
        labels = []
        for x in e:
            q = x / L
            k = q.numerator // q.denominator                 # floor
            r = q - k
            k = k + 1 if (r > F(1, 2) or (r == F(1, 2) and k % 2 == 1)) else k
            labels.append(k * L)
        ok = B < L / 2 and all(abs(lb - x) <= B for lb, x in zip(labels, e))
        return ok, labels
    V = sorted(F(v) for v in values)
    labels = []
    for x in e:
        d = [abs(v - x) for v in V]
        labels.append(V[d.index(min(d))])
    h = min(b - a for a, b in zip(V, V[1:])) / 2 if len(V) > 1 else None
    ok = (h is None or B < h) and all(abs(lb - x) <= B for lb, x in zip(labels, e))
    return ok, labels


def old_decision(est, B, lattice=None, values=None):
    """The 3.3.1 binary64 decision (eigenspace.certify_quantum_numbers at main 8a60887)."""
    est = np.asarray(est, dtype=float)
    if values is not None:
        av = np.asarray(values, dtype=float)
        snapped = av[np.argmin(np.abs(est[:, None] - av[None, :]), axis=1)]
        half = np.min(np.diff(np.sort(av))) / 2 if av.size > 1 else np.inf
        return bool(B < half and np.all(np.abs(snapped - est) <= B)), snapped.tolist()
    snapped = np.round(est / lattice) * lattice
    return bool(B < lattice / 2 and np.all(np.abs(snapped - est) <= B)), snapped.tolist()


def boundary_case(rng, lab, half):
    """A computed value and a bound near a decision boundary of the label lab (a Fraction) and half spacing half."""
    kind = rng.integers(6)
    if kind == 0:                                            # B = h exactly (refused) or one ulp below
        B = float(half) if rng.random() < 0.5 else float(np.nextafter(float(half), -np.inf))
        e = float(lab)
    else:
        d = F(float(rng.uniform(0, 0.99))) * half
        e = float(lab + d * (1 if rng.random() < 0.5 else -1))
        dist = abs(F(e) - lab)
        B = float(dist)                                      # nearest to the distance
        B = float(np.nextafter(B, np.inf)) if kind == 1 else float(np.nextafter(B, -np.inf)) if kind == 2 else B
    return e, B


def lemma_x(rng, k, T):
    bad = mism = consq = 0
    ctl_old = 0
    same_old = cases_old = 0
    lattices = [0.5, 1.0, F(1, 3), F(1, 10), 0.1, decimal.Decimal("0.1"), 2.0 ** -60, 2.0 ** 40, F(7, 4)]
    casimir = [s * (s + 1) for s in np.arange(0, 6, 0.5)]
    for i in range(k):
        g = int(rng.integers(1, 4))
        if i % 2 == 0:
            L = lattices[i % len(lattices)]
            Lf = F(L)
            labs = [int(rng.integers(-20, 21)) * Lf for _ in range(g)]
            pairs = [boundary_case(rng, lb, Lf / 2) for lb in labs]
            e = [p[0] for p in pairs]
            B = max(p[1] for p in pairs) if rng.random() < 0.7 else pairs[0][1]
            dec = _label_decision(np.array(e), B, lattice=L)
            ok, labels = oracle(e, B, lattice=Lf)
            dyadic = isinstance(L, float) and L in (0.5, 1.0)
        else:
            choice = i % 4
            if choice == 1:
                V = sorted(casimir[: int(rng.integers(2, len(casimir)))])
            elif choice == 3:
                V = sorted({F(int(rng.integers(-60, 60)), int(rng.integers(1, 7))) for _ in range(5)})
            else:
                V = sorted({float(rng.standard_normal()) * 10.0 ** float(rng.integers(-20, 3)) for _ in range(4)})
            Vf = [F(v) for v in V]
            h = min(b - a for a, b in zip(Vf, Vf[1:])) / 2 if len(Vf) > 1 else F(1)
            labs = [Vf[int(rng.integers(len(Vf)))] for _ in range(g)]
            pairs = [boundary_case(rng, lb, h) for lb in labs]
            e = [p[0] for p in pairs]
            B = max(p[1] for p in pairs)
            dec = _label_decision(np.array(e), B, allowed_values=V)
            ok, labels = oracle(e, B, values=V)
            dyadic = choice == 1
        bad += dec["ok"] != ok
        mism += dec["exact"] != labels
        if dec["ok"]:                                        # the consequence: the only declared point within B
            for x, lb in zip(e, dec["exact"]):
                if i % 2 == 0:
                    near = [(round(F(x) / Lf) + j) * Lf for j in (-2, -1, 0, 1, 2)]
                else:
                    near = Vf
                consq += any(abs(q - F(x)) <= F(B) and q != lb for q in near)
        if not isinstance(L if i % 2 == 0 else V[0], (F, decimal.Decimal)):
            try:
                o_ok, o_vals = old_decision(e, B, lattice=float(L) if i % 2 == 0 else None,
                                            values=None if i % 2 == 0 else [float(v) for v in V])
            except Exception:
                o_ok, o_vals = None, None
            if dyadic:
                cases_old += 1
                same_old += o_ok == dec["ok"] and (not o_ok or o_vals == dec["values"])
            elif o_ok is not None and (o_ok != ok or (ok and [F(v) for v in o_vals] != labels)):
                ctl_old += 1
    T.add("Lemma X decision equals the exact oracle", k, bad)
    T.add("Lemma X labels are the nearest lattice points or values", k, mism)
    T.add("Lemma X consequence: no other declared point within B", k, consq)
    T.add("Lemma X equals 3.3.1 on 1/2, 1 and S(S+1) (decision, values)", cases_old, cases_old - same_old)
    T.add("control (a) 3.3.1 decision wrong on a general set: detected", k, 0, f"in {ctl_old} cases")
    return ctl_old


# ------------------------------------------------------------------------------------------------------ Lemma A, I

def lemma_a(rng, k, T):
    bad = ctl = 0
    for i in range(k):
        c = (int(rng.integers(0, 2 ** 62)) >> int(rng.integers(0, 62))) if i % 2 else \
            float(np.ldexp(rng.random(), int(rng.integers(-60, 1020))))
        t = umin_term(c)
        bad += not (t == math.inf or F(t) >= F(c) * UMIN)
        ctl += F(math.ldexp(float(c), -1075)) < F(c) * UMIN
    T.add("Lemma A umin_term(c) >= c 2^-1075", k, bad)
    T.add("control (b) ldexp without + ULP_MIN is below: detected", k, 0, f"in {ctl} cases")
    return ctl


def lemma_i(rng, k, T):
    bad = ctl = 0
    for i in range(k):
        n = int(rng.integers(1, 9))
        cplx = i % 2 == 1
        scale = 2.0 ** -float(rng.integers(1000, 1075)) if i % 3 else 2.0 ** float(rng.integers(-60, 60))
        W = rng.standard_normal((n, n)) * scale + (1j * rng.standard_normal((n, n)) * scale if cplx else 0)
        W[rng.random((n, n)) < 0.3] = 0
        if i % 4 == 0:
            W = sp.csr_matrix(W)
        dense = W.toarray() if sp.issparse(W) else W
        exact_rows = [sum(sqrt_up(ex(z)[0] ** 2 + ex(z)[1] ** 2) for z in row) for row in dense]
        T_ = inf_norm_upper(W)
        bad += not (F(T_) >= max(exact_rows))
        if cplx:
            plain = float(np.max(np.abs(dense).sum(axis=1)))
            ctl += F(plain) < max(_rows_lower(dense))
    T.add("Lemma I inf_norm_upper(W) >= ||W||_inf", k, bad)
    T.add("control (c) numpy.abs row sums below ||W||_inf: detected", k, 0, f"in {ctl} cases")
    return ctl


def sqrt_down(q: F) -> F:
    if q == 0:
        return F(0)
    p, r = q.numerator, q.denominator
    if isqrt(p) ** 2 == p and isqrt(r) ** 2 == r:
        return F(isqrt(p), isqrt(r))
    k = r.bit_length() + p.bit_length() // 2 + 64
    return F(isqrt(p * r * 4 ** k), r * 2 ** k)


def _rows_lower(dense):
    return [sum(sqrt_down(ex(z)[0] ** 2 + ex(z)[1] ** 2) for z in row) for row in dense]


# ------------------------------------------------------------------------------------------------------ Lemma K

def exact_commutator_inf(H, S):
    Hd, Sd = H.toarray(), S.toarray()
    n = Hd.shape[0]
    Hf = [[ex(z) for z in row] for row in Hd]
    Sf = [[ex(z) for z in row] for row in Sd]

    def mul(A, B, i, j):
        re = im = F(0)
        for k in range(n):
            a, b = A[i][k], B[k][j]
            if (a[0] or a[1]) and (b[0] or b[1]):
                re += a[0] * b[0] - a[1] * b[1]
                im += a[0] * b[1] + a[1] * b[0]
        return re, im

    best = F(0)
    for i in range(n):
        row = F(0)
        for j in range(n):
            a, b = mul(Hf, Sf, i, j), mul(Sf, Hf, i, j)
            row += sqrt_up((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
        best = max(best, row)
    return best


def old_commutator_bound(H, S):
    """The 3.3.1 evaluation (davis_kahan.commutator_bound at main 8a60887)."""
    H, S = sp.csr_matrix(H), sp.csr_matrix(S)
    cplx = np.iscomplexobj(H.data) or np.iscomplexobj(S.data)
    C = (H @ S - S @ H).tocsr()
    wH = int(np.diff(H.indptr).max()) if H.shape[0] else 1
    wS = int(np.diff(S.indptr).max()) if S.shape[0] else 1
    aH, aS = fp.abs_up(H), fp.abs_up(S)
    gH, gS = gamma_dot(wH + 1, cplx), gamma_dot(wS + 1, cplx)
    E = ((aH @ aS) * (gH * up(1.0 / (1.0 - gH))) + (aS @ aH) * (gS * up(1.0 / (1.0 - gS)))).tocsr()
    return float(up(float(inf_norm_upper((fp.abs_up(C) + E).tocsr()))))


def herm(rng, n, scale, cplx, density=0.4, floor=0.0):
    """A Hermitian matrix placed entry by entry (no rounding): the upper triangle random with the given density, the
    diagonal real; every nonzero component has modulus in [scale, 4 scale] (and at least floor)."""
    A = np.zeros((n, n), dtype=complex if cplx else float)
    for i in range(n):
        for j in range(i, n):
            if rng.random() > density:
                continue
            sign = 1 if rng.random() < 0.5 else -1
            re = max(float(rng.uniform(1, 4) * scale), floor) * sign
            im = 0.0
            if cplx and i != j:
                im = max(float(rng.uniform(1, 4) * scale), floor) * (1 if rng.random() < 0.5 else -1)
            A[i, j] = complex(re, im) if cplx else re
            A[j, i] = complex(re, -im) if cplx else re
    return sp.csr_matrix(A)


def lemma_k(rng, k, T):
    bad = ctl_old = ctl_zero = 0
    cases = 0
    for i in range(k):
        n = int(rng.integers(2, 7))
        cplx = i % 2 == 1
        sH = 2.0 ** -float(rng.integers(480, 560)) if i % 3 else 2.0 ** float(rng.integers(-20, 20))
        sS = 2.0 ** -float(rng.integers(480, 560)) if i % 3 else 2.0 ** float(rng.integers(-20, 20))
        H, S = herm(rng, n, sH, cplx), herm(rng, n, sS, cplx)
        cases += 1
        exact = exact_commutator_inf(H, S)
        c = dk.commutator_bound(H, S)["bound"]
        bad += not (c == math.inf or F(c) >= exact)
        ctl_old += F(old_commutator_bound(H, S)) < exact
        saved = dk.umin_term
        dk.umin_term = lambda count: 0.0
        try:
            ctl_zero += F(dk.commutator_bound(H, S)["bound"]) < exact
        finally:
            dk.umin_term = saved
    for e in range(1070, 1082):                                # the 2 x 2 case, ab near 2^-1076
        a, b = 2.0 ** -538, 2.0 ** -(e - 538)
        H = sp.csr_matrix(np.array([[0.0, a], [a, 0.0]]))
        S = sp.csr_matrix(np.diag([b, -b]))
        exact = exact_commutator_inf(H, S)
        cases += 1
        bad += not (F(dk.commutator_bound(H, S)["bound"]) >= exact)
        ctl_old += F(old_commutator_bound(H, S)) < exact
    for i in range(12):                                        # every product below 2^-1075: computed C and E vanish
        n = (6, 8, 12)[i % 3]
        A = np.sign(rng.standard_normal((n, n)))
        B = np.sign(rng.standard_normal((n, n)))
        H = sp.csr_matrix(np.triu(A) + np.triu(A, 1).T) * 2.0 ** -538
        S = sp.csr_matrix(np.triu(B) + np.triu(B, 1).T) * 2.0 ** -(538 + i % 2)
        exact = exact_commutator_inf(H, S)
        cases += 1
        bad += not (F(dk.commutator_bound(H, S)["bound"]) >= exact)
        ctl_old += F(old_commutator_bound(H, S)) < exact
        saved = dk.umin_term
        dk.umin_term = lambda count: 0.0
        try:
            ctl_zero += F(dk.commutator_bound(H, S)["bound"]) < exact
        finally:
            dk.umin_term = saved
    T.add("Lemma K commutator_bound >= ||HS - SH||_inf", cases, bad)
    T.add("control (d) 3.3.1 commutator bound below: detected", cases, 0, f"in {ctl_old} cases")
    T.add("control (e) umin_term set to 0, bound below: detected", cases, 0, f"in {ctl_zero} cases")
    return ctl_old, ctl_zero


# ------------------------------------------------------------------------------------------------------ Lemma F

def formation_error(X, S):
    """(||M_hat - X^H S X||_F^2 exact, M_hat) with M_hat formed as certify_quantum_numbers forms it."""
    M = X.conj().T @ (S @ X)
    M = (M + M.conj().T) / 2
    n, g = X.shape
    Sd = S.toarray() if sp.issparse(S) else S
    Xf = [[ex(z) for z in row] for row in X]
    nz = [(i, j, ex(Sd[i, j])) for i in range(n) for j in range(n) if Sd[i, j] != 0]
    err = F(0)
    for a in range(g):
        for b in range(g):
            re = im = F(0)
            for i, j, s in nz:                                 # conj(x_ia) s_ij x_jb
                xa, xb = Xf[i][a], Xf[j][b]
                t = (xa[0] * s[0] + xa[1] * s[1], xa[0] * s[1] - xa[1] * s[0])      # conj(xa) s
                re += t[0] * xb[0] - t[1] * xb[1]
                im += t[0] * xb[1] + t[1] * xb[0]
            m = ex(M[a, b])
            err += (m[0] - re) ** 2 + (m[1] - im) ** 2
    return err


def eta_up(X):
    n, g = X.shape
    Xf = [[ex(z) for z in row] for row in X]
    q = F(0)
    for a in range(g):
        for b in range(g):
            re = sum(Xf[k][a][0] * Xf[k][b][0] + Xf[k][a][1] * Xf[k][b][1] for k in range(n)) - (1 if a == b else 0)
            im = sum(Xf[k][a][0] * Xf[k][b][1] - Xf[k][a][1] * Xf[k][b][0] for k in range(n))
            q += re * re + im * im
    return sqrt_up(q)


def lemma_f(rng, k, T):
    bad = 0
    worst = 0.0
    for i in range(k):
        n = int(rng.integers(2, 12))
        g = int(rng.integers(1, min(n, 3) + 1))
        cplx = i % 2 == 1
        scale = 2.0 ** -float(rng.integers(820, 901)) if i % 3 else 2.0 ** float(rng.integers(-30, 30))
        Ssp = herm(rng, n, scale, cplx, density=0.5, floor=2.0 ** -900)   # every nonzero component >= 2^-900
        if i % 4 == 0:
            Ssp = Ssp.toarray()
        Q = rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0)
        rows = rng.random(n) < 0.5
        Q[rows] = Q[rows] * 2.0 ** -float(rng.integers(100, 250))          # rows whose products with S underflow
        Q = np.linalg.qr(Q)[0]
        eta = eta_up(Q)
        if not eta < 1:
            continue
        w = n if not sp.issparse(Ssp) else int(np.diff(Ssp.indptr).max())
        m = w + n + 8 if cplx else w + n + 4
        gam = (2 if cplx else 1) * gamma_exact(m)
        Sr = F(inf_norm_upper(Ssp))
        bound = gam * Sr * (1 + eta) * g
        err2 = formation_error(Q, Ssp)
        bad += not (err2 <= bound * bound)
        if bound:
            worst = max(worst, math.sqrt(float(err2 / (bound * bound))))
    T.add("Lemma F ||M_hat - X^H S X||_F <= gamma S_r (1 + eta) g", k, bad, f"largest ratio {worst:.3e}")
    n = 256                                                     # control (f): S below the threshold
    X = np.full((n, 1), 1 / 16)
    S = sp.identity(n, format="csr") * (5000 * TINY)
    err2 = formation_error(X, S)
    bound = gamma_exact(n + 1 + 4) * F(inf_norm_upper(S)) * 1
    fired = err2 > bound * bound
    T.add("control (f) subnormal S, error above the bound: detected", 1, 0, f"in {int(fired)} cases")
    return int(fired)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20000)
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
    print(f"python docs/proofs/verify_labels_underflow.py --cases {a.cases} --seed {a.seed}; "
          f"{datetime.date.today().isoformat()}; commit {rev}; {platform.system()}; "
          f"Python {platform.python_version()}; NumPy {np.__version__}")
    T = Tally()
    det = [lemma_x(rng, a.cases, T), lemma_a(rng, a.cases, T), lemma_i(rng, max(a.cases // 10, 4), T)]
    det += list(lemma_k(rng, max(a.cases // 50, 4), T))
    det.append(lemma_f(rng, max(a.cases // 100, 4), T))
    total = sum(r[2] for r in T.rows)
    print(f"violations {total}; controls detected {det}")
    if total or not all(det):
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
