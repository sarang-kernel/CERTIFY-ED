"""Computational verification of docs/proofs/thm2_polar-factor.md (Theorem 2, the sharp form of Kahan's inclusion
theorem, and the polar factor of a nearly orthonormal matrix).

Ground truth: mpmath at 60 or 120 digits on the binary64 inputs taken exactly (eigenvalues of A, singular values, the
polar factor, spectral norms). Implemented bounds: enclosure._cluster_bound, certify._subspace_shift and
eigenspace.shifted_cluster_bound on the same data.

Checks per case (X n x g with eta = ||X^H X - I|| < 1, Lambda = diag(mu), R = A X - X Lambda, M = (X^H X)^(1/2),
Qhat = X M^(-1), delta = 1 - sqrt(1 - eta), rho = ||R|| / sqrt(1 - eta)):
  T2  bottleneck matching distance between mu and the eigenvalues of A <= ||R|| / sigma_min(X); for g = n the sorted
      pairing
  S   sigma_min(X) >= sqrt(1 - eta), so ||R|| / sigma_min(X) <= rho
  L   ||M^(-1)|| <= (1 - eta)^(-1/2),  ||M - I|| <= delta,  ||X - Qhat|| <= delta,  Qhat^H Qhat = I
  G   Theorem 2 for a random X of full rank (any eta) and a Hermitian Lambda that is not diagonal
  C   the code's eta and radius >= the exact ones; _subspace_shift and shifted_cluster_bound >= the exact values
Usage: python docs/proofs/verify_thm2_polar-factor.py [--cases 20000] [--seed 1]
"""
from __future__ import annotations

import argparse
import os
import sys

import mpmath as mp
import numpy as np
import scipy.linalg as la

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _common import Counter, TOL, bottleneck, eigh, func_herm, herm, norm2, to_mp  # noqa: E402

from certify_ed.enclosure import OperatorAdapter, residuals, _cluster_bound  # noqa: E402
from certify_ed.certify import _subspace_shift  # noqa: E402
from certify_ed.eigenspace import shifted_cluster_bound  # noqa: E402


def random_case(rng, adversarial=None):
    """(A, X, mu, tag). A Hermitian n x n, X n x g, mu real g."""
    cplx = bool(rng.random() < 0.3)
    n = int(rng.integers(2, 7))
    g = int(rng.integers(1, min(4, n) + 1))
    M = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0.0)
    A = (M + M.conj().T) / 2
    w, V = la.eigh(A)
    spread = rng.choice([0.0, 1e-9, 1e-4, 1e-1, 1.0, 10.0])
    w = w.copy()
    w[:g] = w[0] + spread * rng.random(g)
    A = (V * w) @ V.conj().T
    A = (A + A.conj().T) / 2
    w, V = la.eigh(A)
    C = np.eye(g) + rng.choice([0.0, 1e-6, 1e-2, 0.2, 0.5, 0.9]) * rng.standard_normal((g, g))
    X = V[:, :g] @ C
    noise = rng.choice([0.0, 1e-10, 1e-5, 1e-2, 0.3])
    X = X + noise * (rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0.0))
    if rng.random() < 0.7:
        X = X / np.linalg.norm(X, axis=0)
    mu = w[:g] + rng.choice([0.0, 1e-8, 1e-3, 1.0]) * rng.standard_normal(g)
    tag = "random"
    if adversarial == "eta_near_1":
        X[:, -1] = X[:, 0] * (1 + rng.choice([1e-3, 1e-6, 1e-9])) if g > 1 else X[:, 0] * (1 + 1e-7)
        tag = adversarial
    elif adversarial == "exact_orthonormal":
        X = np.zeros((n, g), dtype=X.dtype)
        for j in range(g):
            X[j, j] = rng.choice([-1.0, 1.0])
        tag = adversarial
    elif adversarial == "far_lambda":
        mu = mu + rng.choice([-1e3, 1e3, 1e6])
        tag = adversarial
    elif adversarial == "zero_operator":
        A = np.zeros_like(A)
        tag = adversarial
    elif adversarial == "scalar_operator":
        A = np.eye(n, dtype=A.dtype) * rng.choice([-2.0, 0.5, 7.0])
        tag = adversarial
    elif adversarial == "square":
        g = n
        C = np.eye(n) + 0.3 * rng.standard_normal((n, n))
        X = V @ C
        mu = w + 1e-3 * rng.standard_normal(n)
        tag = adversarial
    elif adversarial == "large_spread":
        mu = np.sort(w)[:g] * 0 + np.linspace(-50.0, 50.0, g)
        tag = adversarial
    elif adversarial == "scaled":
        s = rng.choice([1e-150, 1e-40, 1e40, 1e150])
        A = A * s
        mu = mu * s
        tag = adversarial
    elif adversarial == "column_scale":
        X = X * rng.choice([0.5, 0.9, 1.1, 1.3])
        tag = adversarial
    elif adversarial == "attained":                    # section 5, item (iv)
        d, sz = float(rng.uniform(1, 9)), float(rng.uniform(0.05, 1))
        A, X, mu = np.diag([0.0, d]), np.array([[sz], [0.0]]), np.array([d * float(rng.uniform(0.01, 0.45))])
        tag = adversarial
    elif adversarial == "one_dim":
        A = np.array([[rng.standard_normal()]])
        X = np.array([[rng.standard_normal()]])
        mu = np.array([rng.standard_normal()])
        tag = adversarial
    return A, X, mu, tag


def check_case(A, X, mu, tag, counters, adversarial):
    n, g = X.shape
    Am, Xm = to_mp(A), to_mp(X)
    G = herm(Xm) * Xm
    I = mp.eye(g)
    eta = norm2(G - I)
    # eta within 1e-20 of 1 is the hypothesis boundary (a singular Gram matrix has eta = 1 exactly; the 30-digit
    # value may fall on either side): such a case is counted as 'hypothesis not met'
    if not 1 - eta > mp.mpf("1e-20"):
        counters["L"].skipped += 1
        return
    # the polar factor amplifies rounding by 1/(1 - eta): raise the working precision when eta is close to 1
    with mp.workdps(60 if 1 - eta > mp.mpf("1e-6") else 120):
        _check_case(A, X, mu, tag, counters, adversarial, Am, Xm, G, I, eta)


def _check_case(A, X, mu, tag, counters, adversarial, Am, Xm, G, I, eta):
    n, g = X.shape
    Lm = mp.diag([mp.mpf(float(m)) for m in mu])
    eta = norm2(G - I)
    if not 1 - eta > mp.mpf("1e-20"):
        counters["L"].skipped += 1
        return
    lamA, _ = eigh(Am)
    mus = [mp.mpf(float(m)) for m in mu]
    tol = TOL * (1 + norm2(Am) + max(abs(m) for m in mus))
    M = func_herm(G, mp.sqrt)
    Minv = func_herm(G, lambda v: 1 / mp.sqrt(v))
    Q = Xm * Minv
    delta = 1 - mp.sqrt(1 - eta)
    # L is scale-free in A and mu (it concerns X alone): absolute slack TOL; the others use tol
    parts = (norm2(M - I) <= delta + TOL, norm2(Minv) <= 1 / mp.sqrt(1 - eta) * (1 + TOL),
             norm2(Xm - Q) <= delta + TOL, norm2(herm(Q) * Q - I) <= TOL)
    counters["L"].add(adversarial, all(parts), f"L {tag}: parts={[bool(t) for t in parts]} eta={mp.nstr(eta, 12)}")
    nR = norm2(Am * Xm - Xm * Lm)
    smin = mp.sqrt(eigh(G)[0][0])
    counters["S"].add(adversarial, smin >= mp.sqrt(1 - eta) - TOL, f"S {tag}: smin={smin} eta={eta}")
    d = bottleneck(mus, lamA)
    counters["T2"].add(adversarial, d <= nR / smin + tol / smin, f"T2 {tag}: d={d} bound={nR / smin}")
    if g == n:
        ds = max(abs(a - b) for a, b in zip(sorted(mus), lamA))
        counters["T2"].add(adversarial, ds <= nR / smin + tol / smin, f"T2 sorted {tag}: d={ds} bound={nR / smin}")
    # C: the implemented bounds
    res = residuals(OperatorAdapter(A), np.asarray(mu, dtype=float), X)
    cb = _cluster_bound(X, res, list(range(g)))
    if cb is None:
        counters["C"].skipped += 1
    else:
        rho_c, eta_c, info = cb
        ok = mp.mpf(eta_c) >= eta and mp.mpf(rho_c) >= nR / mp.sqrt(1 - eta) and mp.mpf(rho_c) >= d and info["eps"] == rho_c
        counters["C"].add(adversarial, ok, f"C {tag}: rho_code={rho_c} eta_code={eta_c} eta={eta} d={d}")
    iso, inv = float(eta) * (1 + 1e-15), float(nR) * (1 + 1e-15)
    e = _subspace_shift(iso, inv)
    if e is not None:
        ok = mp.mpf(e) >= mp.mpf(inv) / mp.sqrt(1 - mp.mpf(iso))
        counters["C"].add(adversarial, ok, f"C subspace_shift {tag}: e={e}")
        for sigma in (0.0, inv, 1e3 * inv + 1e-300):
            v = shifted_cluster_bound(e, iso, sigma)
            ok = mp.mpf(v) >= mp.mpf(e) + mp.sqrt((1 + mp.mpf(iso)) / (1 - mp.mpf(iso))) * mp.mpf(sigma)
            counters["C"].add(adversarial, ok, f"C shifted_cluster_bound {tag}: {v}")


def general(rng, counters, adversarial):
    """X of full column rank, not nearly orthonormal, and Lambda Hermitian and not diagonal; mp throughout."""
    cplx = bool(rng.random() < 0.3)
    n = int(rng.integers(2, 7))
    g = int(rng.integers(1, min(4, n) + 1))
    M = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0.0)
    A = to_mp((M + M.conj().T) / 2)
    X = to_mp((rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0.0)) * 10.0 ** rng.uniform(-3, 3, g))
    Hr = rng.standard_normal((g, g)) * rng.choice([0.1, 1.0, 10.0])
    L = to_mp((Hr + Hr.T) / 2)
    if adversarial:                                        # an invariant subspace, sheared, and Lambda near the pullback
        w, V = eigh(A)
        V = V[:, :g]
        X = V * X[:g, :]
        L = to_mp(np.diag([float(v) for v in w[:g]])) + to_mp(1e-3 * (Hr + Hr.T))
    G = herm(X) * X
    smin2 = eigh((G + herm(G)) / 2)[0][0]
    if smin2 <= mp.mpf("1e-24"):
        counters["G"].skipped += 1
        return
    smin = mp.sqrt(smin2)
    th, _ = eigh(L)
    lam, _ = eigh(A)
    r = norm2(A * X - X * L) / smin
    d = bottleneck(th, lam)
    counters["G"].add(adversarial, d <= r * (1 + TOL) + TOL * (1 + norm2(A) + norm2(L)), f"G: d={d} r={r} n={n} g={g}")


def controls(rng):
    """The weakened bounds against the family that attains Theorem 2."""
    hit = {"without 1/sigma_min(X)": 0, "nine tenths of the bound": 0, "code with sqrt(1 + eta) for 1/sqrt(1 - eta)": 0}
    for _ in range(50):
        A, X, mu, _tag = random_case(rng, "attained")
        nR = abs(mp.mpf(float(mu[0])) * mp.mpf(float(X[0, 0])))
        d, smin = mp.mpf(float(mu[0])), mp.mpf(float(X[0, 0]))
        eta = 1 - smin ** 2
        hit["without 1/sigma_min(X)"] += d > nR
        hit["nine tenths of the bound"] += d > nR / smin * mp.mpf("0.9")
        hit["code with sqrt(1 + eta) for 1/sqrt(1 - eta)"] += d > nR * mp.sqrt(1 + eta)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    counters = {k: Counter() for k in ("T2", "S", "L", "G", "C")}
    advs = ["eta_near_1", "exact_orthonormal", "far_lambda", "zero_operator", "scalar_operator", "square",
            "large_spread", "scaled", "column_scale", "one_dim", "attained"]
    for i in range(args.cases):
        A, X, mu, tag = random_case(rng)
        check_case(A, X, mu, tag, counters, False)
        if i % 4 == 0:
            general(rng, counters, False)
        if i % 2000 == 0:
            print(f"  ... {i} random cases", flush=True)
    for a in advs:
        for _ in range(60):
            A, X, mu, tag = random_case(rng, a)
            check_case(A, X, mu, tag, counters, True)
    for _ in range(600):
        general(rng, counters, True)
    ok = True
    for k, name in (("T2", "Theorem 2, ||R|| / sigma_min(X)"), ("S", "sigma_min(X) >= sqrt(1 - eta)"),
                    ("L", "polar factor (a), (b), (c)"), ("G", "Theorem 2, general X and Lambda"),
                    ("C", "implemented bounds >= exact")):
        ok &= counters[k].report(name)
    for name, hit in controls(rng).items():
        print(f"negative control: {name}: detected in {hit}/50 cases")
        ok = ok and hit > 0
    print("RESULT:", "0 violations" if ok else "VIOLATIONS FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
