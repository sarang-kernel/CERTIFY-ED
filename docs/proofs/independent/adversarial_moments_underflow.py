#!/usr/bin/env python3
"""Adversarial checks for docs/proofs/moments_underflow.md (Lemmas P, V, W, M1 and M5).

This is the independent leg of rule D-12. Every claim is tested against exact rational arithmetic (fractions.Fraction)
computed from the binary64 inputs. Norms are compared through their squares, so no square root is taken.

Checks:
  Lemma P   r = up(x*y) + ULP_MIN >= xy for products in and below the subnormal range, near the overflow threshold,
            on the subnormal grid and with an infinite factor; the chain h_k >= Hbar^k for Hbar in [0, +inf].
  Lemma V   _apply_error_bounds(abs_up(B), Z, w, complex) >= ||fl(Bz) - Bz||_2 (sparse B, 6 x 6 to 9 x 9, real and
            complex, scales from 1 down to 1e-300, vectors near 1e-300 and subnormal, stored zeros, near overflow).
  Lemma W   the same with scale s and shift |c| against ||a_hat(z) - s(H - cI)z||_2. This covers small H with large s,
            s up to 2^900 with subnormal z, and subnormal s with H near 1e300.
  Lemma 5   chebyshev_interval in any range: exact Gershgorin discs lie in [lo, hi] and (lo - c)s >= -1,
            (hi - c)s <= 1 (exact moduli bounded above through integer square roots).
  M1, M5    end to end, the stored-vector moments (1/g) sum_i <O x_i, H^k O x_i> and (1/g) sum_i <O x_i, T_j(A) O x_i>
            lie in the recorded intervals. Regimes: ||O|| ~ 1e-170; ||O|| ~ 5e-159 (M1) or 5e-160 (M5);
            ||H|| ~ 1e-10 with K = 27 and ||O|| in 1e-100..1e-30; random scales; s, eta > 0 with a tiny ||O||.
            The recorded projector term must be >= the exact (2gs + g eta) On^2 h_k (M1) or (2gs + g eta) On^2 (M5).

Negative controls (each must fire at least once):
  C1   umin_term = 0 (certify_ed.moments.umin_term) puts the bound of _apply_error_bounds below the exact error.
       Without a scale (Lemma V) the additive term T_N of norm2_upper (>= 1.5e-162) dominates every count of u_min,
       so C1 cannot fire there. It fires through Lemma W with a large scale s. The split is printed as info.
  C1b  umin_term = 0 and fp.norm_underflow_term = 0: the Lemma V bound (no scale) falls below the exact error.
  C2   the 3.3.1 evaluation up(p*On*On*h_k), up(x) = x*(1 + 2^-50), falls below its exact value for a tiny ||O||.
  C3   fp.TINY_BOUND = 0 and umin_term = 0: an M1 interval misses an exact moment in the regime ||O|| ~ 5e-159.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import platform
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp

import certify_ed
from certify_ed import fp, moments, spectral_bounds

ZERO = Fraction(0)
OMEGA = float(np.finfo(np.float64).max)
OMEGA_FR = Fraction(OMEGA)
ULP_MIN = math.ldexp(1.0, -1074)
GUARD_331 = 1.0 + 2.0 ** -50
ABS_UP = getattr(fp, "abs_up", None) or getattr(moments, "abs_up", None) or spectral_bounds.abs_up

R_O170 = "||O|| ~ 1e-170"
R_O159 = "||O|| ~ 5e-159 (M1) / 5e-160 (M5)"
R_H10 = "||H|| ~ 1e-10, K = 27"
R_RAND = "random scales"
R_PROJ = "s, eta > 0, tiny ||O||"
REGIMES = (R_O170, R_O159, R_H10, R_RAND, R_PROJ)

C1 = "C1 umin_term = 0: bound of Lemma V/W below the exact error"
C1B = "C1b umin_term = 0 and norm_underflow_term = 0: bound of Lemma V below the exact error"
C2 = "C2 3.3.1 projector term up(p*On*On*h_k) below its exact value"
C3 = "C3 TINY_BOUND = 0 and umin_term = 0: M1 interval misses an exact moment (||O|| ~ 5e-159)"


def F(x) -> Fraction:
    return Fraction(float(x))


def _zero(*_args, **_kwargs) -> float:
    return 0.0


@contextlib.contextmanager
def quiet():
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@contextlib.contextmanager
def patched(*triples):
    saved = []
    try:
        for obj, name, value in triples:
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, old in reversed(saved):
            setattr(obj, name, old)


class Tally:
    def __init__(self):
        self.checks = {}
        self.controls = {C1: [0, 0], C1B: [0, 0], C2: [0, 0], C3: [0, 0]}
        self.info = {"V": [0, 0], "W": [0, 0]}
        self.errors = []

    def check(self, name, ok):
        d = self.checks.setdefault(name, [0, 0, 0])
        d[0] += 1
        d[1] += 0 if ok else 1

    def skip(self, name):
        self.checks.setdefault(name, [0, 0, 0])[2] += 1

    def fail(self, name, exc):
        self.check(name, False)
        self.errors.append(f"{name}: {type(exc).__name__}: {exc}")

    def control(self, name, fired):
        d = self.controls.setdefault(name, [0, 0])
        d[0] += 1
        d[1] += 1 if fired else 0


# ---- exact arithmetic on complex numbers as pairs of Fractions

def cpair(z):
    z = complex(z)
    return (Fraction(z.real), Fraction(z.imag))


def frac_vec(v):
    return [cpair(x) for x in v]


def frac_rows(M):
    M = M.tocsr()
    rows = []
    for i in range(M.shape[0]):
        rows.append([(int(M.indices[q]), cpair(M.data[q])) for q in range(M.indptr[i], M.indptr[i + 1])])
    return rows


def matvec(rows, v):
    out = []
    for r in rows:
        re = im = ZERO
        for j, (br, bi) in r:
            vr, vi = v[j]
            re += br * vr - bi * vi
            im += br * vi + bi * vr
        out.append((re, im))
    return out


def re_inner(y, z):
    return sum((yr * zr + yi * zi for (yr, yi), (zr, zi) in zip(y, z)), ZERO)


def err2(computed, exact):
    tot = ZERO
    for cval, (er, ei) in zip(computed, exact):
        cz = complex(cval)
        dr, di = Fraction(cz.real) - er, Fraction(cz.imag) - ei
        tot += dr * dr + di * di
    return tot


def modulus_ub(re, im):
    """An upper bound on sqrt(re^2 + im^2), exact when one component is zero."""
    if not im:
        return abs(re)
    if not re:
        return abs(im)
    q = re * re + im * im
    a, b = q.numerator, q.denominator
    prec = 200
    return Fraction(math.isqrt(a * b * 4 ** prec) + 1, b * 2 ** prec)


def ok_bound(b, e2):
    b = float(b)
    if math.isnan(b) or b < 0:
        return False
    return math.isinf(b) or F(b) * F(b) >= e2


# ---- random inputs

def mags(rng, size, lo, hi):
    return 10.0 ** rng.uniform(lo, hi, size) * rng.choice((-1.0, 1.0), size)


def entries(rng, size, cplx, lo, hi):
    re = mags(rng, size, lo, hi)
    if not cplx:
        return re
    out = np.empty(size, dtype=complex)
    out.real = re
    out.imag = mags(rng, size, lo, hi) * (rng.random(size) < 0.8)
    return out


def rand_sparse(rng, n, cplx, lo, hi, stored_zero):
    mask = rng.random((n, n)) < rng.uniform(0.2, 0.7)
    for i in range(n):
        if not mask[i].any():
            mask[i, int(rng.integers(n))] = True
    r, c = np.nonzero(mask)
    B = sp.csr_matrix((entries(rng, r.size, cplx, lo, hi), (r, c)), shape=(n, n))
    if stored_zero and B.nnz > 1:
        B.data[int(rng.integers(B.nnz))] = 0
    return B


def rand_Z(rng, n, p, cplx, lo, hi):
    Z = entries(rng, n * p, cplx, lo, hi).reshape(n, p)
    Z[rng.random((n, p)) < 0.15] = 0
    return Z


def rand_hermitian(rng, n, cplx, density=0.45):
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(complex(rng.uniform(-1, 1), 0.0) if cplx else rng.uniform(-1, 1))
        for j in range(i + 1, n):
            if rng.random() < density:
                v = complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) if cplx else rng.uniform(-1, 1)
                rows += [i, j]
                cols += [j, i]
                vals += [v, v.conjugate()]
    dtype = complex if cplx else float
    return sp.csr_matrix((np.array(vals, dtype=dtype), (rows, cols)), shape=(n, n))


def scale_to(M, target):
    nrm = float(np.linalg.norm(M.toarray(), 2))
    return (M * (target / nrm)).tocsr()


def width(B):
    return int(np.diff(B.tocsr().indptr).max())


# ---- Lemmas V and W

V_MODES = ("sub", "o-scale", "near-1e-300", "mixed", "big")
W_MODES = ("small-h", "big-s", "sub-s", "random")


def gen_V(rng, mode):
    n, p = int(rng.integers(6, 10)), int(rng.integers(1, 4))
    cb, cz = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
    if mode == "sub":
        blo, bhi, zlo, zhi = -20.0, 0.0, -323.5, -290.0
    elif mode == "o-scale":
        e0 = rng.uniform(-300, 0)
        blo, bhi = e0 - 1.5, e0
        zlo, zhi = (-1.0, 0.0) if rng.random() < 0.5 else (-301.0, -299.0)
    elif mode == "near-1e-300":
        blo, bhi, zlo, zhi = -12.0, 0.0, -301.0, -299.0
    elif mode == "mixed":
        blo, bhi, zlo, zhi = -160.0, 0.0, -323.0, 0.0
    else:
        blo, bhi, zlo, zhi = 140.0, 160.0, 140.0, 155.0
    B = rand_sparse(rng, n, cb, blo, bhi, rng.random() < 0.3)
    return B, rand_Z(rng, n, p, cz, zlo, zhi), cb or cz


def gen_W(rng, mode):
    n, p = int(rng.integers(6, 10)), int(rng.integers(1, 4))
    ch, cz = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
    sign = float(rng.choice((-1.0, 1.0)))
    if mode == "small-h":
        eh = rng.uniform(-160, -10)
        hlo, hhi = eh - 1.0, eh
        s = float(10.0 ** (-eh + rng.uniform(-1, 1)))
        c = 0.0 if rng.random() < 0.3 else sign * float(10.0 ** (eh + rng.uniform(-2, 0)))
        zlo, zhi = ((-1.0, 0.0), (-301.0, -299.0), (-323.0, -290.0))[int(rng.integers(3))]
    elif mode == "big-s":
        hlo, hhi, zlo, zhi = -1.0, 0.0, -323.5, -315.0
        s = math.ldexp(1.0, int(rng.integers(300, 900)))
        c = float(rng.uniform(-1, 1))
    elif mode == "sub-s":
        hlo, hhi, zlo, zhi = 290.0, 300.0, -1.0, 0.0
        s = float(10.0 ** rng.uniform(-320, -296))
        c = sign * float(10.0 ** rng.uniform(290, 300))
    else:
        hlo, hhi, zlo, zhi = -50.0, 50.0, -50.0, 50.0
        s = float(10.0 ** rng.uniform(-20, 20))
        c = sign * float(10.0 ** rng.uniform(-50, 50))
    s = s if s > 0 else ULP_MIN
    H = rand_sparse(rng, n, ch, hlo, hhi, rng.random() < 0.3)
    return H, rand_Z(rng, n, p, cz, zlo, zhi), ch or cz, s, c


def apply_fl(B, Z, scale, c):
    with quiet():
        if scale is None:
            return B @ Z
        return ((B @ Z) - c * Z) * scale                 # apply_A of _chebyshev_moments


def exact_errors(B, Z, scale, c):
    FZ = apply_fl(B, Z, scale, c)
    rows = frac_rows(B)
    fc = F(c)
    fs = None if scale is None else F(scale)
    out = []
    for col in range(Z.shape[1]):
        comp = FZ[:, col]
        if not np.all(np.isfinite(comp)):
            out.append(None)
            continue
        z = frac_vec(Z[:, col])
        bz = matvec(rows, z)
        if fs is not None:
            bz = [(fs * (br - fc * zr), fs * (bi - fc * zi)) for (br, bi), (zr, zi) in zip(bz, z)]
        out.append(err2(comp, bz))
    return out


def bounds(B, Z, cplx, scale, c):
    absB = ABS_UP(B)
    with quiet():
        if scale is None:
            b = moments._apply_error_bounds(absB, Z, width(B), cplx)
        else:
            b = moments._apply_error_bounds(absB, Z, width(B), cplx, scale=scale, shift_abs=abs(c))
    return np.asarray(b, dtype=float)


def vw_check(tally, name, B, Z, cplx, scale, c):
    errs = exact_errors(B, Z, scale, c)
    try:
        b = bounds(B, Z, cplx, scale, c)
    except Exception as exc:  # noqa: BLE001 - every exception is reported as a failure
        tally.fail(name, exc)
        return None
    for e2, bi in zip(errs, b):
        if e2 is None:
            tally.skip(name)
        else:
            tally.check(name, ok_bound(bi, e2))
    return errs


def vw_fires(B, Z, cplx, scale, c, errs, patches):
    try:
        with patched(*patches):
            b = bounds(B, Z, cplx, scale, c)
    except Exception:  # noqa: BLE001 - a control that cannot run does not fire
        return False
    return any(e2 is not None and not ok_bound(x, e2) for e2, x in zip(errs, b))


# ---- Lemma P

def ldexp_m(rng, e):
    return math.ldexp(float(rng.uniform(1.0, 2.0)), int(e))


def gen_pair(rng, mode):
    if mode in ("sub", "over"):
        te = int(rng.integers(-1135, -1005)) if mode == "sub" else int(rng.integers(1010, 1031))
        e1 = int(rng.integers(max(-1074, te - 1023), min(1023, te + 1074) + 1))
        e2 = min(max(te - e1, -1074), 1023)
        return ldexp_m(rng, e1), ldexp_m(rng, e2)
    if mode == "grid":
        return math.ldexp(float(rng.integers(1, 2 ** 20)), -1074), float(rng.uniform(0.0, 4.0))
    if mode == "edge":
        y = ldexp_m(rng, int(rng.integers(0, 60)))
        target = OMEGA_FR / F(y)
        if rng.random() < 0.5:
            target = target / Fraction(GUARD_331)
        x = float(target)
        for _ in range(int(rng.integers(-4, 5)) % 9):
            x = math.nextafter(x, math.inf if rng.random() < 0.5 else 0.0)
        return x, y
    if mode == "inf":
        return math.inf, ldexp_m(rng, int(rng.integers(-1074, 1024)))
    return ldexp_m(rng, int(rng.integers(-1074, 1024))), ldexp_m(rng, int(rng.integers(-1074, 1024)))


def check_P(tally, rng, ncases, nchain):
    name = "Lemma P: up(x*y) + ULP_MIN >= xy (+inf above the range)"
    modes = ("sub", "sub", "over", "grid", "edge", "inf", "any")
    for idx in range(ncases):
        x, y = gen_pair(rng, modes[idx % len(modes)])
        if rng.random() < 0.5:
            x, y = y, x
        r = float(fp.up(x * y)) + ULP_MIN
        if math.isnan(r):
            tally.check(name, False)
        elif math.isinf(x) or math.isinf(y):
            tally.check(name, r == math.inf)
        else:
            ex = F(x) * F(y)
            if ex > OMEGA_FR:
                tally.check(name, r == math.inf)
            else:
                tally.check(name, math.isinf(r) or F(r) >= ex)
    cname = "Lemma P: chain h_k >= Hbar^k, Hbar in [0, +inf]"
    for _ in range(nchain):
        kind = int(rng.integers(6))
        hb = (0.0, math.ldexp(float(rng.integers(1, 1000)), -1074), float(10.0 ** rng.uniform(-300, -1)),
              float(10.0 ** rng.uniform(-0.5, 0.5)), float(10.0 ** rng.uniform(1, 15)), math.inf)[kind]
        hk, ok = 1.0, True
        for k in range(1, int(rng.integers(1, 41)) + 1):
            hk = float(fp.up(hk * hb)) + ULP_MIN
            if math.isnan(hk):
                ok = False
            elif math.isinf(hb):
                ok = ok and math.isinf(hk)
            elif math.isfinite(hk):
                ok = ok and F(hk) >= F(hb) ** k
        tally.check(cname, ok)


# ---- Lemma 5 (the spectral interval)

def gersh_ok(H, lo, hi, c, sc):
    flo, fhi, fc, fs = F(lo), F(hi), F(c), F(sc)
    if not (fs > 0 and (flo - fc) * fs >= -1 and (fhi - fc) * fs <= 1):
        return False
    for i, r in enumerate(frac_rows(H)):
        d = sum((v[0] for j, v in r if j == i), ZERO)
        rad = sum((modulus_ub(*v) for j, v in r if j != i), ZERO)
        if d - rad < flo or d + rad > fhi:
            return False
    return True


def check_L5(tally, rng, ncases):
    name = "Lemma 5: chebyshev_interval holds every exact Gershgorin disc, any range"
    for _ in range(ncases):
        n, cplx = int(rng.integers(6, 10)), bool(rng.random() < 0.5)
        H = (rand_hermitian(rng, n, cplx) * float(10.0 ** rng.uniform(-322, 300))).tocsr()
        try:
            with quiet():
                iv = spectral_bounds.chebyshev_interval(H)
        except ValueError:
            tally.skip(name)
            continue
        except Exception as exc:  # noqa: BLE001
            tally.fail(name, exc)
            continue
        tally.check(name, gersh_ok(H, iv["interval"][0], iv["interval"][1], iv["center"], iv["scale"]))


# ---- M1 and M5 end to end

def gen_cluster(rng, regime, m5):
    n, g, cplx = int(rng.integers(6, 10)), int(rng.integers(1, 4)), bool(rng.random() < 0.5)
    s = eta = 0.0
    hn = float(10.0 ** rng.uniform(-0.3, 0.3))
    K = int(rng.integers(2, 7))
    if regime == R_O170:
        on = 1e-170 * float(10.0 ** rng.uniform(-0.5, 0.5))
    elif regime == R_O159:
        on = (5e-160 if m5 else 5e-159) * float(rng.uniform(0.7, 1.3))
    elif regime == R_H10:
        hn, K, on = 1e-10 * float(rng.uniform(0.5, 2.0)), 27, float(10.0 ** rng.uniform(-100, -30))
    elif regime == R_RAND:
        hn, on = float(10.0 ** rng.uniform(-160, 0)), float(10.0 ** rng.uniform(-250, 0))
        K = int(rng.integers(1, 9))
    else:
        on = float(10.0 ** rng.uniform(-200, -150))
        s, eta = float(10.0 ** rng.uniform(-10, -1)), float(10.0 ** rng.uniform(-12, -3))
        K = int(rng.integers(1, 5))
    H = scale_to(rand_hermitian(rng, n, cplx), hn)
    O = scale_to(rand_hermitian(rng, n, cplx), on)
    A = rng.standard_normal((n, g))
    if cplx:
        A = A + 1j * rng.standard_normal((n, g))
    X, _ = np.linalg.qr(A)
    return H, O, np.ascontiguousarray(X), s, eta, K


def exact_m1(H, O, X, K):
    rh, ro = frac_rows(H), frac_rows(O)
    g = X.shape[1]
    acc = [ZERO] * (K + 1)
    for i in range(g):
        y = matvec(ro, frac_vec(X[:, i]))
        z = y
        for k in range(K + 1):
            if k:
                z = matvec(rh, z)
            acc[k] += re_inner(y, z)
    return [a / g for a in acc]


def exact_m5(H, O, X, K, c, sc):
    rh, ro = frac_rows(H), frac_rows(O)
    fc, fs = F(c), F(sc)
    g = X.shape[1]

    def amul(v):
        return [(fs * (a - fc * vr), fs * (b - fc * vi)) for (a, b), (vr, vi) in zip(matvec(rh, v), v)]

    acc = [ZERO] * (K + 1)
    for i in range(g):
        y = matvec(ro, frac_vec(X[:, i]))
        tprev, t = None, y
        for j in range(K + 1):
            if j == 1:
                tprev, t = y, amul(y)
            elif j >= 2:
                at = amul(t)
                tprev, t = t, [(2 * ar - pr, 2 * ai - pi) for (ar, ai), (pr, pi) in zip(at, tprev)]
            acc[j] += re_inner(y, t)
    return [a / g for a in acc]


def contains(m, ex):
    lo, hi = m["interval"]
    if lo is None or hi is None:
        return None
    return F(lo) <= ex <= F(hi)


def m1_case(tally, rng, regime):
    H, O, X, s, eta, K = gen_cluster(rng, regime, False)
    name = f"Lemma M1: interval holds the exact moment [{regime}]"
    try:
        with quiet():
            rec = moments.certified_moments(H, O, X, s, eta, K=K, sum_rules=False)
    except ValueError:
        tally.skip(name)
        return
    except Exception as exc:  # noqa: BLE001
        tally.fail(name, exc)
        return
    mom = rec.get("moments")
    if not mom:
        tally.skip(name)
        return
    exact = exact_m1(H, O, X, K)
    g = X.shape[1]
    On, Hn = float(rec["operator"]["O_norm_upper"]), float(rec["operator"]["H_norm_upper"])
    eta_used = float(rec["state"].get("eta_used", eta))
    p = 2 * g * F(s) + g * F(eta_used)
    p_f = 2.0 * g * s + g * eta_used
    hk = 1.0
    for k, m in enumerate(mom):
        if k:
            hk = float(fp.up(hk * Hn)) + ULP_MIN
        ok = contains(m, exact[k])
        if ok is None:
            tally.skip(name)
        else:
            tally.check(name, ok)
        if not (math.isfinite(On) and math.isfinite(hk)):
            continue
        proj = float(m["terms"]["projector"])
        if math.isfinite(proj):
            tally.check("Lemma M1: projector term >= exact (2gs + g eta) On^2 h_k",
                        g * F(proj) >= p * F(On) ** 2 * F(hk))
        mn = float(m["M_norm_upper"])
        if math.isfinite(mn) and math.isfinite(Hn):
            tally.check("Lemma M1: M_norm_upper >= On^2 Hn^k", F(mn) >= F(On) ** 2 * F(Hn) ** k)
        if p > 0:
            old = (p_f * On * On * hk) * GUARD_331
            if math.isfinite(old):
                tally.control(C2, F(old) < p * F(On) ** 2 * F(hk))


def c3_case(tally, rng):
    H, O, X, s, eta, K = gen_cluster(rng, R_O159, False)
    try:
        with patched((fp, "TINY_BOUND", 0.0), (moments, "umin_term", _zero)), quiet():
            rec = moments.certified_moments(H, O, X, s, eta, K=K, sum_rules=False)
    except Exception:  # noqa: BLE001 - a control that cannot run does not fire
        tally.control(C3, False)
        return
    mom = rec.get("moments") or []
    exact = exact_m1(H, O, X, K) if mom else []
    tally.control(C3, any(contains(m, ex) is False for m, ex in zip(mom, exact)))


def m5_case(tally, rng, regime):
    H, O, X, s, eta, K = gen_cluster(rng, regime, True)
    name = f"Lemma M5: interval holds the exact moment [{regime}]"
    try:
        with quiet():
            rec = spectral_bounds.certified_chebyshev_moments(H, O, X, s, eta, K=K)
    except ValueError:
        tally.skip(name)
        return
    except Exception as exc:  # noqa: BLE001
        tally.fail(name, exc)
        return
    ch = rec.get("chebyshev", {})
    mom = ch.get("moments")
    if not mom:
        tally.skip(name)
        return
    c, sc = ch["center"], ch["scale"]
    tally.check("Lemma M5: spectral interval holds the exact Gershgorin discs",
                gersh_ok(H, ch["spectrum_interval"][0], ch["spectrum_interval"][1], c, sc))
    exact = exact_m5(H, O, X, K, c, sc)
    g = X.shape[1]
    On = float(rec["operator"]["O_norm_upper"])
    p = 2 * g * F(s) + g * F(float(rec["state"].get("eta_used", eta)))
    for j, m in enumerate(mom):
        ok = contains(m, exact[j])
        if ok is None:
            tally.skip(name)
        else:
            tally.check(name, ok)
        proj = float(m["terms"]["projector"])
        if math.isfinite(proj) and math.isfinite(On):
            tally.check("Lemma M5: projector term >= exact (2gs + g eta) On^2", g * F(proj) >= p * F(On) ** 2)


# ---- driver

def commit_id():
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, default=40, help="size of the run (default 40: well under 15 minutes)")
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args(argv)
    cases = max(1, args.cases)
    rng = np.random.default_rng(args.seed)
    tally = Tally()

    print("adversarial_moments_underflow.py: independent re-derivation of docs/proofs/moments_underflow.md (D-12)")
    print(f"commit: {commit_id()}")
    print(f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
          f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}")
    print(f"seed {args.seed}, cases {cases}")

    check_P(tally, rng, 150 * cases, 10 * cases)

    umin0 = [(moments, "umin_term", _zero)]
    tn0 = umin0 + [(fp, "norm_underflow_term", _zero)]
    for idx in range(6 * cases):
        mode = V_MODES[idx % len(V_MODES)]
        B, Z, cplx = gen_V(rng, mode)
        errs = vw_check(tally, f"Lemma V [{mode}]", B, Z, cplx, None, 0.0)
        if errs is not None and mode == "sub":
            fired = vw_fires(B, Z, cplx, None, 0.0, errs, umin0)
            tally.control(C1, fired)
            tally.info["V"][0] += 1
            tally.info["V"][1] += int(fired)
            tally.control(C1B, vw_fires(B, Z, cplx, None, 0.0, errs, tn0))
    for idx in range(6 * cases):
        mode = W_MODES[idx % len(W_MODES)]
        H, Z, cplx, s, c = gen_W(rng, mode)
        errs = vw_check(tally, f"Lemma W [{mode}]", H, Z, cplx, s, c)
        if errs is not None and mode == "big-s":
            fired = vw_fires(H, Z, cplx, s, c, errs, umin0)
            tally.control(C1, fired)
            tally.info["W"][0] += 1
            tally.info["W"][1] += int(fired)

    check_L5(tally, rng, 3 * cases)
    for idx in range(cases):
        m1_case(tally, rng, REGIMES[idx % len(REGIMES)])
    for _ in range(max(3, cases // 5)):
        c3_case(tally, rng)
    for idx in range(cases):
        m5_case(tally, rng, REGIMES[idx % len(REGIMES)])

    nviol = 0
    for name, (n, v, sk) in tally.checks.items():
        nviol += v
        print(f"check {name}: cases {n}, violations {v} (not finite or inconclusive: {sk})")
    notfired = 0
    for name, (n, f) in tally.controls.items():
        notfired += 1 if f == 0 else 0
        print(f"control {name}: cases {n}, fired {f}")
    print(f"info C1 split: Lemma V (no scale) fired {tally.info['V'][1]} of {tally.info['V'][0]}; "
          f"Lemma W (large s) fired {tally.info['W'][1]} of {tally.info['W'][0]}")
    for msg in tally.errors[:10]:
        print(f"exception: {msg}")
    print(f"violations: {nviol}, controls not fired: {notfired}")
    return 1 if nviol or notfired else 0


if __name__ == "__main__":
    sys.exit(main())
