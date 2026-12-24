"""Computational verification of docs/proofs/thm6_projector.md (Theorem 6, Proposition 7, Lemmas R and S).

T  Theorem 6: random Hermitian matrices with a planted cluster, exact projector at 60 digits; the bounds of
   eigenspace.certify_eigenspace for the outward rounded inputs against the same projector (T.code);
Q  Proposition 7: operators that share the eigenvectors of A;
S  Lemma S: the bound for a matrix that differs from A by a given norm;
R  Lemma R: eigenspace.certify_observable against the trace in exact rational arithmetic;
N  negative controls, each of which must be detected.
Usage: python docs/proofs/verify_thm6_projector.py [--cases 400] [--seed 20261222]
"""
from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _common import TOL, eigh, herm, norm2, to_mp  # noqa: E402

from certify_ed.eigenspace import (EigenspaceCertificate, certify_eigenspace, certify_observable, shifted_cluster_bound,  # noqa: E402
                                   trace_rounding)  # noqa: E402
from certify_ed.fp import ULP_MIN, gamma_dot  # noqa: E402

VIOL, COUNT = [], {}


def tally(key, ok, info=""):
    COUNT[key] = COUNT.get(key, 0) + 1
    if not ok:
        VIOL.append((key, info))


def rand_unitary(rng, n, cplx):
    G = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    M = to_mp(G)
    Q = mp.matrix(n, n)                                   # Gram-Schmidt at 60 digits, twice
    for j in range(n):
        v = M[:, j]
        for _ in range(2):
            for i in range(j):
                c = sum(mp.conj(Q[r, i]) * v[r] for r in range(n))
                v = mp.matrix([v[r] - c * Q[r, i] for r in range(n)])
        nv = mp.sqrt(sum(abs(v[r]) ** 2 for r in range(n)))
        for r in range(n):
            Q[r, j] = v[r] / nv
    return Q


def mdiag(vals):
    return mp.diag([mp.mpf(v) for v in vals])


def power_half(G, sign):
    w, Q = eigh(G)
    return Q * mp.diag([mp.sqrt(x) if sign > 0 else 1 / mp.sqrt(x) for x in w]) * herm(Q)


def quantities(A, X, mu, V, inside):
    """Exact quantities of the statement: eta, rho := ||A X - X Lam|| / sqrt(1 - eta), Y = ||(I - P) Q||, P, Q."""
    n, g = X.rows, X.cols
    G = herm(X) * X
    eta = norm2(G - mp.eye(g))
    Q = X * power_half(G, -1)
    R = A * X - X * mdiag(mu)
    U = mp.matrix(n, g)
    for j, c in enumerate(inside):
        for r in range(n):
            U[r, j] = V[r, c]
    P = U * herm(U)
    return dict(eta=eta, rho=norm2(R) / mp.sqrt(1 - eta), P=P, Q=Q, U=U, Y=norm2(Q - P * Q))


def case(rng, cplx, small):
    n = int(rng.integers(2, 9))
    g = int(rng.integers(1, min(4, n - 1) + 1)) if n > 2 else 1
    levels = np.sort(rng.uniform(-3, 3, n - g))
    centre = 0.0
    levels = np.where(np.abs(levels) < 0.6, levels + np.sign(levels + 1e-9) * 0.8, levels)     # both sides of the cluster
    spread = 10.0 ** rng.uniform(-6, -1)
    clus = np.sort(centre + spread * rng.uniform(-1, 1, g)) if rng.random() < 0.6 else np.zeros(g)
    vals = [mp.mpf(float(v)) for v in list(clus) + list(levels)]
    V = rand_unitary(rng, n, cplx)
    A = V * mp.diag(vals) * herm(V)
    A = (A + herm(A)) / 2
    amp = 10.0 ** rng.uniform(-8, -1.5 if small else -0.7)
    T = np.eye(g) + 0.3 * rng.uniform(0, 1) * rng.standard_normal((g, g)) * (rng.random() < 0.5)
    X = mp.matrix(n, g)
    Un = V[:, 0:g] * to_mp(T)
    E = to_mp(rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0))
    for r in range(n):
        for c in range(g):
            X[r, c] = Un[r, c] + amp * E[r, c]
    for c in range(g):
        nv = mp.sqrt(sum(abs(X[r, c]) ** 2 for r in range(n)))
        for r in range(n):
            X[r, c] /= nv
    mu = np.sort(np.array([float(v) for v in vals[:g]]) + amp * rng.standard_normal(g))
    return A, X, mu, V, vals, g


def part_t(rng, cases):
    used = 0
    for k in range(cases):
        A, X, mu, V, vals, g = case(rng, bool(k % 2), True)
        if norm2(herm(X) * X - mp.eye(g)) >= mp.mpf("0.95"):
            continue
        q = quantities(A, X, mu, V, range(g))
        outer = vals[g:]
        lo, hi = mp.mpf(float(mu.min())), mp.mpf(float(mu.max()))
        dist = min(max(lo - v, v - hi) for v in outer)             # from the claimed values to the other eigenvalues
        if dist <= 0 or q["rho"] / dist >= 1:
            continue
        used += 1
        s = q["rho"] / dist
        tally("T.angle", q["Y"] <= s + TOL, k)
        tally("T.projector", norm2(q["Q"] * herm(q["Q"]) - q["P"]) <= s + TOL, k)
        D = X * herm(X) - q["P"]
        tally("T.stored", norm2(D) <= s + q["eta"] + TOL, k)
        up1 = lambda v: float(np.nextafter(float(v), np.inf))  # noqa: E731
        c = certify_eigenspace(np.zeros((A.rows, g)), list(range(g)), mu, up1(q["rho"]), up1(q["eta"]),
                               float(np.nextafter(float(dist), 0)))
        if c is not None:
            tally("T.code", q["Y"] <= mp.mpf(c.sin_theta) + TOL and norm2(D) <= mp.mpf(c.projector_error) + TOL, k)
        n = A.rows
        O = to_mp(rng.standard_normal((n, n)))
        O = (O + herm(O)) / 2
        no = norm2(O)
        t = D * O
        tr = abs(sum(t[i, i] for i in range(n)))
        tally("T.trace", tr <= 2 * g * no * (s + q["eta"]) + TOL, k)
    # the equality family: A = diag(0, d), X = r (cos t, sin t), claimed value 0
    for r, t in ((1.0, 1e-3), (0.7, 1e-2), (0.2, 0.3), (0.99, 1.2)):
        r, t = mp.mpf(r), mp.mpf(t)
        A, X = mp.diag([0, 3]), mp.matrix([[r * mp.cos(t)], [r * mp.sin(t)]])
        q = quantities(A, X, [0.0], mp.eye(2), [0])
        s = q["rho"] / 3
        tally("T.equality", q["Y"] <= s + TOL and abs(q["Y"] - s) <= TOL, str((r, t)))
        up1 = lambda v: float(np.nextafter(float(v), np.inf))  # noqa: E731
        c = certify_eigenspace(np.zeros((2, 1)), [0], np.zeros(1), up1(q["rho"]), up1(q["eta"]), 3.0)
        tally("T.code", c is not None and q["Y"] <= mp.mpf(c.sin_theta) + TOL, "equality " + str((r, t)))
    return used


def part_q(rng, cases):
    used = 0
    for k in range(cases):
        A, X, mu, V, vals, g = case(rng, bool(k % 2), False)
        eta = norm2(herm(X) * X - mp.eye(g))
        if eta >= mp.mpf("0.95"):
            continue
        q = quantities(A, X, mu, V, range(g))
        s = q["Y"]                                            # the statement holds for every s >= ||(I - P)Q||
        if s >= 1:
            continue
        used += 1
        n = A.rows
        qs = [mp.mpf(int(rng.integers(-3, 4))) / 2 for _ in range(n)]
        S = V * mp.diag(qs) * herm(V)
        S = (S + herm(S)) / 2
        nS = max(abs(x) for x in qs)
        N = herm(X) * S * X
        m, _ = eigh((N + herm(N)) / 2)
        want = sorted(qs[:g])
        bound = 2 * s ** 2 * nS + eta / (1 - eta) * (1 + eta) * nS
        tally("Q.bound", all(abs(a - b) <= bound + TOL for a, b in zip(m, want)), k)
        half = mp.mpf(1) / 4
        if bound < half:
            tally("Q.label", all(mp.nint(2 * a) / 2 == b for a, b in zip(m, want)), k)
    return used


def exact_trace(X, O):
    n, g = X.shape
    fr = lambda z: (Fraction(float(np.real(z))), Fraction(float(np.imag(z))))
    XF = [[fr(X[i, j]) for j in range(g)] for i in range(n)]
    O = sp.coo_matrix(O)
    tot = Fraction(0)
    for i, l, v in zip(O.row, O.col, O.data):
        vr, vi = fr(v)
        for j in range(g):
            a, b = XF[i][j]
            c, d = XF[l][j]
            pr, pi = vr * c - vi * d, vr * d + vi * c
            tot += a * pr + b * pi
    return tot


def dummy(g):
    return EigenspaceCertificate(list(range(g)), [0.0] * g, 1.0, 0.0, 0.0, 0.0, 0.0)


def shift_case(rng, k):
    """(rho, eta, sigma, true ||H X - X Lam|| / sqrt(1 - eta)) for a Hermitian H with ||H - A|| = sigma. In half of the cases
    H - A is a multiple of a reflection that maps the first cluster vector towards its residual direction."""
    A, X, mu, V, vals, g = case(rng, bool(k % 2), True)
    n = A.rows
    q = quantities(A, X, mu, V, range(g))
    if q["eta"] >= mp.mpf("0.9"):
        return None
    sigma = 10.0 ** rng.uniform(-8, 0)
    if k % 4 < 2:
        x = q["Q"][:, 0]
        r = (A * q["Q"] - q["Q"] * mdiag(mu))[:, 0]
        nr = mp.sqrt(sum(abs(v) ** 2 for v in r))
        E = mp.matrix(n, n)
        if nr > 0:
            y = r / nr
            c = (herm(x) * y)[0]
            ph = c / abs(c) if abs(c) > 0 else mp.mpf(1)
            y = y / ph                                           # <x, y> real: the reflection that maps x to y
            d = x - y
            nd = mp.sqrt(sum(abs(v) ** 2 for v in d))
            d = d / nd if nd > 0 else d
            E = (mp.eye(n) - 2 * d * herm(d)) * mp.mpf(sigma)
    else:
        G = to_mp(rng.standard_normal((n, n)))
        E = (G + herm(G)) / 2
        E = E * (mp.mpf(sigma) / norm2(E))
    H = A + E
    return q["rho"], q["eta"], sigma, norm2(H * X - X * mdiag(mu)) / mp.sqrt(1 - q["eta"])


def part_s(rng, cases):
    used = 0
    for k in range(cases):
        c = shift_case(rng, k)
        if c is None:
            continue
        used += 1
        rho, eta, sigma, true = c
        up1 = lambda v: float(np.nextafter(float(v), np.inf))  # noqa: E731
        tally("S.residual", true <= mp.mpf(shifted_cluster_bound(up1(rho), up1(eta), sigma)) + TOL, k)
    return used


def part_r(rng, cases):
    worst = 0.0
    for k in range(cases):
        cplx = bool(k % 2)
        n = int(rng.integers(2, 14))
        g = int(rng.integers(1, min(n, 10) + 1))
        X = rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0)
        X = X / np.linalg.norm(X, axis=0)
        O = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
        O = (O + O.conj().T) / 2
        kind = k % 4
        if kind == 1:
            O = sp.csr_matrix(np.where(rng.random((n, n)) < 0.4, O, 0))
            O = ((O + O.conj().T) / 2).tocsr()
        elif kind == 2:                                        # subnormal products
            O = O * 2.0 ** -int(rng.integers(960, 1050))
        elif kind == 3:                                        # cancelling traces
            O = O - np.eye(n) * float(np.trace(X.conj().T @ O @ X).real / g)
        r = certify_observable(dummy(g), X, O, "O")   # projector part 0: the bound is Lemma R alone
        err = abs(Fraction(r["value"]) - exact_trace(X, O))
        tally("R.bound", err <= Fraction(r["bound"]), (k, float(err), r["bound"]))
        if r["bound"] > 0:
            worst = max(worst, float(err / Fraction(r["bound"])))
    # adversarial: g columns whose partial traces round the same way (every trace addition is a half-ulp loss)
    for g in (2, 4, 8, 16, 64, 256, 1024):
        X = np.eye(g + 1)[:, :g]
        d = np.full(g + 1, 2.0 ** -53 * (1 + 2.0 ** -40))
        d[0] = 1.0
        r = certify_observable(dummy(g), X, sp.diags(d).tocsr(), "O")
        err = abs(Fraction(r["value"]) - exact_trace(X, sp.diags(d)))
        tally("R.trace_sum", err <= Fraction(r["bound"]), (g, float(err), r["bound"]))
    return worst


def controls(rng):
    out = {}
    # equality family: s halved is undercut by the true angle
    hit = 0
    for t in (1e-2, 1e-3, 1e-4, 1e-5):
        t = mp.mpf(t)
        A = mp.diag([0, 1])
        X = mp.matrix([[mp.cos(t)], [mp.sin(t)]])
        hit += mp.sin(t) > norm2(A * X) / 2                                # claimed value 0, distance 1
    out["s halved"] = (hit, 4)
    # rho without the factor 1 / sqrt(1 - eta): a vector of length r < 1
    hit = 0
    for _ in range(20):
        r, t = mp.mpf(float(rng.uniform(0.2, 0.9))), mp.mpf(float(rng.uniform(0.01, 0.5)))
        hit += mp.sin(t) > norm2(mp.diag([0, 1]) * mp.matrix([[r * mp.cos(t)], [r * mp.sin(t)]]))
    out["rho without 1 / sqrt(1 - eta)"] = (hit, 20)
    # the bound without eta: X = sqrt(1 + e) v with an exact eigenvector v, so s = 0 and the bound without eta is 0
    hit = 0
    for _ in range(20):
        e = mp.mpf(float(rng.uniform(0.01, 0.2)))
        X = mp.matrix([[mp.sqrt(1 + e)], [0]])
        s = norm2(mp.diag([0, 1]) * X)                                     # rho / dist for the level 0 and distance 1
        hit += norm2(X * herm(X) - mp.diag([1, 0])) > s
    out["||XX^H - P|| <= s without eta"] = (hit, 20)
    # Proposition 7 without its eta term: S = I, the same X; m = ||X||^2, q = 1, bound 2 s^2 ||S|| with s = 0
    hit = 0
    for _ in range(20):
        e = mp.mpf(float(rng.uniform(0.01, 0.2)))
        X = mp.matrix([[mp.sqrt(1 + e)], [0]])
        s = norm2(mp.diag([0, 1]) * X)
        m = (herm(X) * X)[0]
        hit += abs(m - 1) > 2 * s ** 2
    out["Proposition 7 without the eta term"] = (hit, 20)
    # Lemma S: the bound of A used for H
    hit = tot = 0
    for k in range(200):
        c = shift_case(rng, k)
        if k % 4 >= 2 or c is None or c[2] < 10 * c[0]:                    # aligned shifts that dominate the bound of A
            continue
        tot += 1
        hit += c[3] > c[0]
    out["Lemma S without the shift"] = (hit, tot)
    # Lemma R: the rounding error exceeds a hundredth of the allowance in the trace-sum family
    hit = tot = 0
    for g in (64, 256, 1024):
        X = np.eye(g + 1)[:, :g]
        d = np.full(g + 1, 2.0 ** -53 * (1 + 2.0 ** -40))
        d[0] = 1.0
        O = sp.diags(d).tocsr()
        val = float(np.trace(X.T @ (O @ X)))
        err = abs(Fraction(val) - exact_trace(X, O))
        rnd = trace_rounding(O, X, 1, False)
        tot += 1
        # the same bound with the count w + n, without g - 1: total and spare counts as in trace_rounding
        total = Fraction(1) + (g - 1) * Fraction(float(d[1]))
        assert Fraction(rnd) >= err
        hit += err > Fraction(gamma_dot(2, False)) * total             # each entry: one product; n - 1 sums with zeros are exact
    out["Lemma R without the count g - 1"] = (hit, tot)
    # Lemma R without its additive term
    O = np.array([[2.0 ** -1000]])
    X = np.array([[2.0 ** -40 * (1 + 2.0 ** -52)]])
    val = float((X.T @ (O @ X))[0, 0])
    err = abs(Fraction(val) - exact_trace(X, O))
    out["Lemma R without the additive term"] = (int(err > Fraction(gamma_dot(5, False)) * exact_trace(X, O)), 1)
    assert 16 * ULP_MIN > 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print("reference arithmetic: mpmath, 60 digits (parts T, Q); fractions.Fraction (part R)")
    print("T used", part_t(rng, a.cases), "of", a.cases)
    print("S used", part_s(rng, a.cases), "of", a.cases)
    print("Q used", part_q(rng, a.cases), "of", a.cases)
    print("R largest error / bound %.3f" % part_r(rng, 2 * a.cases))
    for k in sorted(COUNT):
        print(f"  {k:14s} {COUNT[k]:6d} checks, {sum(1 for v in VIOL if v[0] == k)} violations")
    ctl = controls(rng)
    bad = 0
    for k, (h, t) in ctl.items():
        print(f"  negative control: {k}: detected in {h}/{t} cases")
        bad += h != t
    print(f"TOTAL: {sum(COUNT.values())} checks, {len(VIOL)} violations, controls missed: {bad}")
    for v in VIOL[:10]:
        print("  VIOLATION", v)
    sys.exit(1 if VIOL or bad else 0)


if __name__ == "__main__":
    main()
