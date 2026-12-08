"""Computational verification of docs/proofs/moments_underflow.md, in exact rational arithmetic (fractions.Fraction).

Checked, with no rounding anywhere in the checks (norms compared through their squares):
  Lemma P  float(up(x * y)) + ULP_MIN >= x y for binary64 x, y >= 0 whose products are normal, subnormal, below the
           smallest subnormal and near the overflow threshold;
  Lemma V  for fl(B z) as B @ Z forms it (B sparse or dense, real or complex, scales 1 to 1e-300, vectors with entries
           down to 1e-300): every component of the exact error |fl(B z) - B z| is at most v_k + a u_min with v and a as
           moments._apply_error_bounds forms them, and the bound it returns is at least ||fl(B z) - B z||_2;
  Lemma W  the same for fl(s (fl(H z) - fl(c z))) against s (H - c I) z, with c and s of chebyshev_interval for the B
           of Lemma V (scales 1 to 1e-300; s at most about 1e12, the interval being padded by at least 2^-40);
  Lemma M1 the M1 interval of moments.certified_moments contains the exact (1/g) sum_i <O x_i, H^k O x_i> of the
           binary64 inputs (s = eta = 0), in the three regimes of tests/test_underflow_observations.py (||O|| near 1e-170
           and 5e-159, and ||H|| near 1e-10 with K = 27 and ||O|| from 1e-30 to 1e-100) and in random regimes; with
           s, eta > 0 the recorded projector term is at least (2 g s + g eta) O_bar^2 h_k exactly;
  Lemma M5 the M5 interval of spectral_bounds.certified_chebyshev_moments contains the exact
           (1/g) sum_i <O x_i, T_j((H - c) s) O x_i> (s = eta = 0), with ||O|| near 1e-170 and 5e-160 and in random
           regimes; with s, eta > 0 the recorded projector term is at least (2 g s + g eta) O_bar^2.
Negative controls (each must be detected at least once, or the run fails): (a) up(x * y) without + ULP_MIN is below x y;
(b) in Lemmas V and W the relative part v alone is below a component of the exact error (the additive term is needed);
(c) the 3.3.1 evaluation of the projector term, up(p O_bar O_bar h_k), is below its exact value for a tiny ||O||;
(d) with the term 2^-966 of exact_dot set to 0 (fp.TINY_BOUND) an M1 or M5 interval misses its exact moment near
||O|| = 5e-159 (the regime the observations attribute to that term).

Usage: python docs/proofs/verify_moments_underflow.py [--cases 200] [--seed 7]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from fractions import Fraction as F

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from certify_ed import fp  # noqa: E402
from certify_ed import moments as mo  # noqa: E402
from certify_ed import spectral_bounds as sb  # noqa: E402
from certify_ed.fp import U, ULP_MIN, abs_up, modulus_up, up  # noqa: E402

UMIN = F(1, 2 ** 1075)


class Tally:
    def __init__(self):
        self.rows = []

    def add(self, name, cases, violations, note=""):
        self.rows.append((name, cases, violations, note))
        print(f"{name:62s} cases {cases:8d}  violations {violations:6d}  {note}")


def nx(x):
    return float(np.nextafter(x, np.inf))


def nxd(x):
    return float(np.nextafter(x, -np.inf))


def g_up(m, cplx):
    k = m + 4 if cplx else m
    v = nx(k * U / nxd(1.0 - k * U))
    return 2.0 * v if cplx else v


def fc(z):
    return F(float(np.real(z))), F(float(np.imag(z)))


def rows(A):
    A = A.toarray() if sp.issparse(A) else np.asarray(A)
    return [[fc(v) for v in r] for r in A]


def mv(M, v):
    out = []
    for r in M:
        re = im = F(0)
        for a, b in zip(r, v):
            if a[0] or a[1]:
                re += a[0] * b[0] - a[1] * b[1]
                im += a[0] * b[1] + a[1] * b[0]
        out.append((re, im))
    return out


def vec(z):
    return [fc(v) for v in z]


def dot_re(u, v):
    return sum(a[0] * b[0] + a[1] * b[1] for a, b in zip(u, v))


def sq(u, v):
    return [(a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in zip(u, v)]


def herm(rng, n, scale, cplx, density=0.5):
    A = np.zeros((n, n), dtype=complex if cplx else float)
    for i in range(n):
        for j in range(i, n):
            if rng.random() > density:
                continue
            re = float(rng.standard_normal()) * scale
            im = float(rng.standard_normal()) * scale if cplx and i != j else 0.0
            A[i, j] = complex(re, im) if cplx else re
            A[j, i] = complex(re, -im) if cplx else re
    return sp.csr_matrix(A)


# ------------------------------------------------------------------------------------------------------ Lemma P

def lemma_p(rng, k, T):
    bad = ctl = 0
    for _ in range(k):
        ex = int(rng.integers(-1100, 1030))
        x = float(np.ldexp(rng.random(), int(rng.integers(-1074, 1023))))
        y = float(np.ldexp(rng.random(), max(min(ex - int(np.frexp(x)[1]), 1023), -1074)))
        with np.errstate(over="ignore", under="ignore"):
            r = float(up(x * y)) + ULP_MIN
            plain = float(up(x * y))
        bad += not (r == math.inf or F(r) >= F(x) * F(y))
        ctl += plain != math.inf and F(plain) < F(x) * F(y)
    T.add("Lemma P up(x y) + ULP_MIN >= x y", k, bad)
    T.add("control (a) up(x y) alone below x y: detected", k, 0, f"in {ctl} cases")
    return ctl


# ------------------------------------------------------------------------------------------------------ Lemmas V, W

def parts(absB, Z, w, cplx, scale=None, shift=0.0):
    """v (per column, the relative part) and a (the count per entry), as moments._apply_error_bounds forms them."""
    kappa = 6.0 if cplx else 1.0
    w1 = w + 1 if scale is not None else w
    d = nxd(1.0 - g_up(w1, False))
    if scale is None:
        rel = g_up(w, cplx)
        a = nx(kappa * w * nx(1.0 + g_up(w, False)))
    else:
        rel = nx(scale * g_up(w + 2, cplx))
        a = nx(nx(nx(nx(scale * (1.0 + 4 * U)) * (kappa * w1)) * nx(1.0 + g_up(w, False))) + kappa)
    a = nx(nx(nx(rel * float(w1)) / d) + a)
    vs = []
    for i in range(Z.shape[1]):
        m = modulus_up(Z[:, i])
        t = absB @ m
        if scale is not None:
            t = t + shift * m
        vs.append(np.nextafter(np.nextafter(t * rel, np.inf) / d, np.inf))
    return vs, a


def lemma_vw(rng, k, T):
    badV = badW = badVn = badWn = ctlV = ctlW = 0
    nV = nW = 0
    for i in range(k):
        n = int(rng.integers(5, 10))
        cplx = i % 2 == 1
        bscale = 10.0 ** -float(rng.integers(0, 301)) if i % 3 else 1.0
        B = herm(rng, n, bscale, cplx)
        if i % 5 == 0:
            B = B.toarray()                                     # dense B (B @ Z with a NumPy array)
        Z = rng.standard_normal((n, 2)) + (1j * rng.standard_normal((n, 2)) if cplx else 0)
        Z = Z * 10.0 ** -rng.integers(0, 301, size=(n, 2))
        w = fp.max_nnz_per_row(B)
        Bf = rows(B)
        # Lemma V
        nV += 1
        Y = B @ Z
        bound = mo._apply_error_bounds(abs_up(B), Z, w, cplx)
        vs, a = parts(abs_up(B), Z, w, cplx)
        for c in range(2):
            err = sq(vec(Y[:, c]), mv(Bf, vec(Z[:, c])))
            badV += not all(e <= (F(float(v)) + F(a) * UMIN) ** 2 for e, v in zip(err, vs[c]))
            badVn += not (F(bound[c]) ** 2 >= sum(err))
            ctlV += any(e > F(float(v)) ** 2 for e, v in zip(err, vs[c]))
        # Lemma W, with the centre and scale of chebyshev_interval
        iv = sb.chebyshev_interval(B)
        cc, s = iv["center"], iv["scale"]
        nW += 1
        Az = ((B @ Z) - cc * Z) * s
        boundW = mo._apply_error_bounds(abs_up(B), Z, w, cplx, scale=s, shift_abs=abs(cc))
        vsW, aW = parts(abs_up(B), Z, w, cplx, scale=s, shift=abs(cc))
        cf, sf = F(cc), F(s)
        for c in range(2):
            zc = vec(Z[:, c])
            exact = [((p[0] - cf * q[0]) * sf, (p[1] - cf * q[1]) * sf) for p, q in zip(mv(Bf, zc), zc)]
            err = sq(vec(Az[:, c]), exact)
            badW += not all(e <= (F(float(v)) + F(aW) * UMIN) ** 2 for e, v in zip(err, vsW[c]))
            badWn += not (F(boundW[c]) ** 2 >= sum(err))
            ctlW += any(e > F(float(v)) ** 2 for e, v in zip(err, vsW[c]))
    T.add("Lemma V componentwise |error| <= v_k + a u_min", nV, badV)
    T.add("Lemma V bound >= ||fl(B z) - B z||", nV, badVn)
    T.add("Lemma W componentwise |error| <= v_k + a u_min", nW, badW)
    T.add("Lemma W bound >= ||fl(A z) - A z||", nW, badWn)
    T.add("control (b) relative part alone below an error: detected", nV + nW, 0, f"in {ctlV + ctlW} cases")
    return ctlV + ctlW


# ------------------------------------------------------------------------------------------------------ M1, M5

def case(seed, n, g, hscale, oscale, cplx=False):
    rng = np.random.default_rng(seed)

    def sym(scale):
        A = rng.standard_normal((n, n)) * scale
        if cplx:
            A = A + 1j * rng.standard_normal((n, n)) * scale
        A = A + A.conj().T
        A[np.abs(A) < 0.3 * scale] = 0
        return sp.csr_matrix(A)

    X = rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0)
    return sym(hscale), sym(oscale), np.linalg.qr(X)[0]


def exact_m1(H, O, X, K):
    Hf, Of = rows(H), rows(O)
    ys = [mv(Of, vec(X[:, i])) for i in range(X.shape[1])]
    zs, out = [list(y) for y in ys], []
    for k in range(K + 1):
        if k:
            zs = [mv(Hf, z) for z in zs]
        out.append(sum(dot_re(y, z) for y, z in zip(ys, zs)) / len(ys))
    return out


def exact_m5(H, O, X, K, c, s):
    Hf, Of, c, s = rows(H), rows(O), F(c), F(s)
    ys = [mv(Of, vec(X[:, i])) for i in range(X.shape[1])]

    def A(v):
        return [((p[0] - c * q[0]) * s, (p[1] - c * q[1]) * s) for p, q in zip(mv(Hf, v), v)]

    out, zm, z = [], None, [list(y) for y in ys]
    for j in range(K + 1):
        if j == 1:
            zm, z = z, [A(t) for t in z]
        elif j >= 2:
            zm, z = z, [[(2 * p[0] - q[0], 2 * p[1] - q[1]) for p, q in zip(A(t), tm)] for t, tm in zip(z, zm)]
        out.append(sum(dot_re(y, t) for y, t in zip(ys, z)) / len(ys))
    return out


def inside(iv, e):
    return iv[0] is not None and F(iv[0]) <= e <= F(iv[1])


def m1_check(seed, hscale, oscale, K, cplx=False):
    H, O, X = case(seed, 7, 2, hscale, oscale, cplx)
    rec = mo.certified_moments(H, O, X, 0.0, 0.0, K=K, sum_rules=False)
    st = {s["id"]: s["status"] for s in rec["statements"]}["M1.moments"]
    ex = exact_m1(H, O, X, K)
    return st, sum(not inside(m["interval"], e) for m, e in zip(rec["moments"], ex))


def m5_check(seed, oscale, K, cplx=False, hscale=1.0):
    H, O, X = case(100 + seed, 7, 2, hscale, oscale, cplx)
    rec = sb.certified_chebyshev_moments(H, O, X, 0.0, 0.0, K=K)
    st = {s["id"]: s["status"] for s in rec["statements"]}["M5.chebyshev_moments"]
    ch = rec["chebyshev"]
    ex = exact_m5(H, O, X, K, ch["center"], ch["scale"])
    return st, sum(not inside(m["interval"], e) for m, e in zip(ch["moments"], ex))


def lemma_m(rng, k, T):
    regimes1 = ([(1.0, 0.5e-170, 3), (1.0, 5e-159, 3)] + [(1e-10, o, 27) for o in (0.5e-30, 0.5e-50, 0.5e-100)])
    bad1 = n1 = bad5 = n5 = notcert = 0
    for i in range(k):
        hs, os_, K = regimes1[i % len(regimes1)] if i % 2 == 0 else (10.0 ** -float(rng.integers(0, 140)),
                                                                      10.0 ** -float(rng.integers(0, 170)), 4)
        st, out = m1_check(int(rng.integers(1 << 30)), hs, os_, K, cplx=i % 4 == 1)
        n1 += 1
        bad1 += out
        notcert += st != "CERTIFIED"
        os5 = (0.5e-170, 5e-160)[i % 2] if i % 3 else 10.0 ** -float(rng.integers(0, 170))
        st, out = m5_check(int(rng.integers(1 << 30)), os5, 9, cplx=i % 4 == 3)
        n5 += 1
        bad5 += out
        notcert += st != "CERTIFIED"
    T.add("Lemma M1 exact moments inside the intervals", n1, bad1)
    T.add("Lemma M5 exact moments inside the intervals", n5, bad5)
    T.add("M1 and M5 CERTIFIED in every case (no scan of h_k)", n1 + n5, notcert)
    # the projector term with s, eta > 0 and a tiny ||O||
    badp = ctl = 0
    for _ in range(k):
        H, O, X = case(int(rng.integers(1 << 30)), 7, 2, 1.0, 10.0 ** -float(rng.integers(150, 175)))
        s, eta = float(rng.uniform(0, 0.5)), float(rng.uniform(0, 0.5))
        rec = mo.certified_moments(H, O, X, s, eta, K=3, sum_rules=False)
        g, On, Hn = 2, F(rec["operator"]["O_norm_upper"]), rec["operator"]["H_norm_upper"]
        eta_u = rec["state"]["eta_used"]
        hk = 1.0
        for kk, m in enumerate(rec["moments"]):
            if kk:
                hk = float(up(hk * Hn)) + ULP_MIN
            exact = (2 * g * F(s) + g * F(eta_u)) * On * On * F(hk)
            badp += not (F(m["terms"]["projector"]) * g >= exact)
            with np.errstate(under="ignore"):
                old = float(up(float(up(2 * g * s + g * eta_u)) * float(On) * float(On) * hk))
            ctl += F(old) < exact
        rec5 = sb.certified_chebyshev_moments(H, O, X, s, eta, K=2)
        eta5 = rec5["state"]["eta_used"]
        On5 = F(rec5["operator"]["O_norm_upper"])
        exact5 = (2 * g * F(s) + g * F(eta5)) * On5 * On5
        badp += not all(F(m["terms"]["projector"]) * g >= exact5 for m in rec5["chebyshev"]["moments"])
    T.add("projector term >= (2 g s + g eta) O_bar^2 h_k (M1, M5)", k, badp)
    T.add("control (c) 3.3.1 projector term below exact: detected", k, 0, f"in {ctl} cases")
    # control (d): the term of exact_dot carries the 5e-159 regime
    saved = fp.TINY_BOUND
    fp.TINY_BOUND = 0.0
    try:
        fired = sum(m1_check(sd, 1.0, 5e-159, 3)[1] > 0 for sd in range(3)) + \
            sum(m5_check(sd, 5e-160, 9)[1] > 0 for sd in range(3))
    finally:
        fp.TINY_BOUND = saved
    T.add("control (d) TINY_BOUND 0, an interval misses: detected", 6, 0, f"in {fired} cases")
    return ctl, fired


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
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
    print(f"python docs/proofs/verify_moments_underflow.py --cases {a.cases} --seed {a.seed}; "
          f"{datetime.date.today().isoformat()}; commit {rev}; {platform.system()}; "
          f"Python {platform.python_version()}; NumPy {np.__version__}")
    T = Tally()
    det = [lemma_p(rng, 100 * a.cases, T), lemma_vw(rng, a.cases, T)]
    det += list(lemma_m(rng, max(a.cases // 4, 6), T))
    total = sum(r[2] for r in T.rows)
    print(f"violations {total}; controls detected {det}")
    if total or not all(det):
        print("FAILED")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
