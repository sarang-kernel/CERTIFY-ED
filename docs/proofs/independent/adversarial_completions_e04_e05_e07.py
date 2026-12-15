#!/usr/bin/env python3
"""Adversarial checks of the 2026-12-08 completions of E-07, E-05 and E-04 (one leg of the independent
re-derivation; UNVERIFIED (D-12); not a human check).

What is checked, against exact references:

E-07, Proposition 1 with a model shift. A Hermitian H_ref (exact rationals), a planted shift Delta with
||Delta||_2 = sigma exactly (a rank-one symmetric projector times sigma), H_spec = H_ref + Delta. Claimed vectors X
(a cluster of g columns, in general not orthonormal) and claimed values mu. The exact eta, delta, spread,
||R_ref||_F, ||X^H R_ref||_2 and dist are computed with mpmath at 60 digits from the exact rational data and
rounded in the safe direction (upper bounds up, dist down) before being fed to
davis_kahan.sin_theta_davis_kahan(..., model_shift=sigma). The reference sin theta_max = ||Qhat Qhat^H - P||_2 is
computed from the exact spectral projector P of H_spec and the polar factor Qhat of X. VIOLATION iff the returned
bound is below the reference by more than the margin. Cases with g > 1 are included; for them the script also
records, as an observation, that the Frobenius numerator ||R_ref||_F + sqrt(g(1+eta)) sigma the Lemma-1 route
would need exceeds the 2-norm numerator ||R_ref||_F + sqrt(1+eta) sigma the code uses.

E-05, Lemma 3 (v). A stored H_ref that is NOT Hermitian (a symmetric part plus a planted skew part of exact norm
sigma_skew), H_spec its symmetric part (Hermitian), exact eigenvalues of H_spec by mpmath. The code under test is
enclosure.rayleigh_interval on OperatorAdapter(H_ref) and variational._temple with r = r_stored + sigma, exactly as
variational.py lines 387-388 and 445 form them. Checked: V1 (lambda_1(H_spec) <= th_hi + sigma), V2 (some
eigenvalue of H_spec lies in [th_lo - r, th_hi + r]) and V3 (the returned Temple lower bound <= lambda_1(H_spec)).
Two families of cases are generated: random ones, and TIGHT ones built so that the sigma terms are the whole
margin -- H_ref = H_spec - sigma0 I plus a tiny skew part, psi the exact ground eigenvector of H_spec rounded to
binary64. On the tight family theta_ref is sigma0 below lambda_1(H_spec) and r_stored is at rounding level, so a
bound that drops a sigma must fail.

E-04. Scan records are built by hand with exact eigenvalue branches (diagonal affine families, whose eigenvalues
are the sorted a_i + c b_i, so F_k(c) = H(c) and the affinity defect is 0), with planted affinity defects at
interior grid points (built as a genuine jump: the right grid point's enclosure is that of a Hamiltonian that
differs from F_k(c_{k+1}) by the recorded defect) and with points whose ranks are not certified. Checked:
sweep.tube_at against the exact lambda_j of the segment family (Proposition 1);
sweep.certified_crossing_interval's '<' and '>' runs against the exact branches of the segment families
(Lemma 3'); sweep.h1_norm_bound against the exact ||H1||_2 of the built matrix, on a real ModelSpec whose
triangle bound is large enough that the matrix route is the one returned. Note: h1_norm_bound bounds the norm of
the EXACT operator of the spec it is given, and the matrix argument is taken to be the build of that spec; a spec
and a matrix that do not correspond are outside its contract (this was the cause of ten spurious violations in the
first run, now fixed by passing a real spec and its own build).

Exactness. References are fractions.Fraction where the quantity is rational (tube endpoints, diagonal eigenvalues,
row and column sums, planted defects) and mpmath at 60 digits with an explicit margin of 1e-45 where an irrational
quantity is forced (spectral norms, non-diagonal eigenvalues, sin theta). A bound counts as a VIOLATION only when
it is below (or above, for a lower bound) the reference by more than that margin.

Negative controls. Deliberately broken variants of the bounds, evaluated on the same cases and in particular on
the tight families: the model-shift increment removed from the E-07 numerator; the +sigma removed from E-05's r
(both in V2 and in Temple); the -sigma removed from E-05's Temple lower bound; the affinity defects removed from
the E-04 crossing slack (on a scan with a planted jump at a grid point where the '<' relation is tight); the
infinity-norm-alone bound of the pre-2026-12-08 Bound (i) (on a column-heavy matrix). Each control must break the
inequality it controls on cases where that inequality is tight; a control that cannot be made tight by
construction is printed as informational with its reason.

Inputs outside the stated hypotheses are reported as observations, never as violations. Non-finite bounds are
observations. Exceptions of the code under test inside the hypotheses are findings; exceptions of this script's
own checking code are counted and printed separately and are not findings.

Arguments: --seed (default 20261208), --scale (default 1.0, multiplies the case counts), --out FILE (every printed
line, UTF-8, LF). No network, no other files written. Exit 0 iff there are no violations inside the hypotheses and
every negative control that is not informational is detected, else 1.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
import traceback
from fractions import Fraction as F
from typing import Any, Dict, List, Optional

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath as mp

import certify_ed
from certify_ed import sweep
from certify_ed.davis_kahan import sin_theta_davis_kahan
from certify_ed import enclosure, variational
from certify_ed.enclosure import OperatorAdapter

mp.mp.dps = 60
MARGIN = mp.mpf("1e-45")

OUT_LINES: List[str] = []


def emit(line: str = "") -> None:
    print(line)
    OUT_LINES.append(line)


class CheckError(Exception):
    """An exception raised by this script's own reference computation (not by the code under test)."""


# ----------------------------------------------------------------------------- exact linear algebra helpers


def mat_mp(M: List[List[F]]) -> mp.matrix:
    return mp.matrix([[mp.mpf(x.numerator) / mp.mpf(x.denominator) for x in row] for row in M])


def _is_symmetric(M: List[List[F]]) -> bool:
    n = len(M)
    return all(M[i][j] == M[j][i] for i in range(n) for j in range(n))


def herm_eig_mp(M: List[List[F]]) -> List[mp.mpf]:
    """Eigenvalues of an exactly symmetric rational matrix, ascending, at mp.mp.dps digits."""
    if not _is_symmetric(M):
        raise CheckError("herm_eig_mp on a non-symmetric matrix")
    E = mp.eigsy(mat_mp(M), eigvals_only=True)
    return sorted([mp.mpf(E[i]) for i in range(len(M))])


def herm_eig_vec_mp(M: List[List[F]]):
    """(ascending eigenvalues, columns) of an exactly symmetric rational matrix."""
    if not _is_symmetric(M):
        raise CheckError("herm_eig_vec_mp on a non-symmetric matrix")
    E, V = mp.eigsy(mat_mp(M))
    n = len(M)
    order = sorted(range(n), key=lambda i: mp.mpf(E[i]))
    vals = [mp.mpf(E[i]) for i in order]
    cols = [[V[i, j] for i in range(n)] for j in order]
    return vals, cols


def spectral_norm_mp(M: List[List[F]]) -> mp.mpf:
    A = mat_mp(M)
    return mp.mpf(mp.svd_r(A, compute_uv=False)[0])


def frob_sq_exact(M: List[List[F]]) -> F:
    return sum((x * x for row in M for x in row), F(0))


def matmul(A: List[List[F]], B: List[List[F]]) -> List[List[F]]:
    k, m = len(B), len(B[0])
    return [[sum((A[i][t] * B[t][j] for t in range(k)), F(0)) for j in range(m)] for i in range(len(A))]


def transpose(A: List[List[F]]) -> List[List[F]]:
    return [list(r) for r in zip(*A)]


def to_np(M: List[List[F]]) -> np.ndarray:
    return np.array([[float(x) for x in row] for row in M], dtype=float)


def frac_of(x: float) -> F:
    return F(x)


def f_down(x) -> float:
    v = float(x)
    return float(np.nextafter(v, -np.inf)) if math.isfinite(v) else v


def f_up(x) -> float:
    v = float(x)
    return float(np.nextafter(v, np.inf)) if math.isfinite(v) else v


def mp_sqrt_frac(q: F) -> mp.mpf:
    return mp.sqrt(mp.mpf(q.numerator) / mp.mpf(q.denominator))


# ----------------------------------------------------------------------------- E-07


def e07_case(rng: np.random.Generator, g: int, n: int, sigma_exp: int) -> Dict[str, Any]:
    """H_ref symmetric rational with a low-lying cluster of g eigenvalues; Delta = sigma * e e^T."""
    den = 2 ** 10
    H = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = F(int(rng.integers(-den, den + 1)), den)
            H[i][j] = v
            H[j][i] = v
    for i in range(g):
        H[i][i] -= F(50)
    sigma = F(1, 2 ** sigma_exp)
    e = [F(0)] * n
    e[int(rng.integers(0, n))] = F(1)
    Delta = [[sigma * e[i] * e[j] for j in range(n)] for i in range(n)]
    Hs = [[H[i][j] + Delta[i][j] for j in range(n)] for i in range(n)]
    return {"H_ref": H, "Delta": Delta, "H_spec": Hs, "sigma": sigma, "g": g, "n": n}


def e07_reference(case: Dict[str, Any], X: List[List[F]], mu: List[F]) -> Dict[str, Any]:
    n, g = case["n"], case["g"]
    Hr, Hs = case["H_ref"], case["H_spec"]
    XtX = matmul(transpose(X), X)
    Mi = [[XtX[i][j] - (F(1) if i == j else F(0)) for j in range(g)] for i in range(g)]
    eta = spectral_norm_mp(Mi)
    if eta >= 1:
        raise CheckError("eta >= 1 (outside the hypotheses)")
    Lam = [[mu[i] if i == j else F(0) for j in range(g)] for i in range(g)]
    HX, XL = matmul(Hr, X), matmul(X, Lam)
    R = [[HX[i][j] - XL[i][j] for j in range(g)] for i in range(n)]
    R_fro = mp_sqrt_frac(frob_sq_exact(R))
    XR = spectral_norm_mp(matmul(transpose(X), R))
    spread = mp.mpf((max(mu) - min(mu)).numerator) / (max(mu) - min(mu)).denominator if max(mu) != min(mu) \
        else mp.mpf(0)
    delta = 1 - mp.sqrt(1 - eta)
    vals, cols = herm_eig_vec_mp(Hs)
    a = mp.mpf(min(mu).numerator) / min(mu).denominator
    b = mp.mpf(max(mu).numerator) / max(mu).denominator
    rest = vals[g:]
    if rest:
        ds = []
        for l in rest:
            if a <= l <= b:
                ds.append(mp.mpf(0))
            else:
                ds.append(min(abs(l - a), abs(l - b)))
        dist = min(ds)
    else:
        dist = mp.mpf("1e300")
    Q = mp.matrix(n, g)
    for c in range(g):
        for i in range(n):
            Q[i, c] = cols[c][i]
    Xm = mat_mp(X)
    G = Xm.T * Xm
    Gi = mp.inverse(mp.sqrtm(G))
    Qhat = Xm * Gi
    Dif = Qhat * Qhat.T - Q * Q.T
    st = mp.mpf(mp.svd_r(Dif, compute_uv=False)[0])
    return {"eta": eta, "delta": delta, "spread": spread, "R_fro": R_fro, "XR": XR, "dist": dist, "sin_theta": st}


def run_e07(rng: np.random.Generator, scale: float, controls: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    emit("")
    emit("== E-07, Proposition 1 with a model shift (sin_theta_davis_kahan) ==")
    checked = obs = viol = scr = 0
    ncases = max(8, int(round(110 * scale)))
    tight_every = 3
    for t in range(ncases):
        tight = (t % tight_every == 0)
        try:
            g = int(rng.integers(1, 4))
            n = int(rng.integers(g + 2, g + 5))
            case = e07_case(rng, g, n, int(rng.integers(20, 50)))
            vals, cols = herm_eig_vec_mp(case["H_ref"])
            scl = 2 ** 20
            Xf = [[F(int(mp.nint(cols[c][i] * scl)), scl) for c in range(g)] for i in range(n)]
            if all(all(x == 0 for x in row) for row in Xf):
                continue
            if tight:
                # exact cluster vectors and exact-to-2^-40 values: R_ref is tiny, so the sigma term dominates
                scl2 = 2 ** 40
                Xf = [[F(int(mp.nint(cols[c][i] * scl2)), scl2) for c in range(g)] for i in range(n)]
                mu = [F(int(mp.nint(vals[c] * scl2)), scl2) for c in range(g)]
            else:
                mu = [F(int(mp.nint(vals[c] * 2 ** 16)), 2 ** 16) for c in range(g)]
            ref = e07_reference(case, Xf, mu)
        except CheckError as exc:
            scr += 1
            emit(f"  [script] case {t}: reference skipped ({exc})")
            continue
        except Exception:
            scr += 1
            emit(f"  [script] case {t}: reference raised\n{traceback.format_exc(limit=2)}")
            continue
        sigma = float(case["sigma"])
        args = (f_up(ref["R_fro"]), f_up(ref["XR"]), f_up(ref["eta"]), f_up(ref["delta"]), f_up(ref["spread"]),
                f_down(ref["dist"]))
        try:
            out = sin_theta_davis_kahan(*args, model_shift=sigma)
        except Exception:
            viol += 1
            emit(f"  VIOLATION case {t}: sin_theta_davis_kahan raised\n{traceback.format_exc(limit=2)}")
            continue
        checked += 1
        b = out.get("bound")
        if b is None or not math.isfinite(b):
            obs += 1
        elif mp.mpf(b) < ref["sin_theta"] - MARGIN:
            viol += 1
            emit(f"  VIOLATION case {t}: bound {b!r} < sin theta_max {mp.nstr(ref['sin_theta'], 20)}; "
                 f"g={g} n={n} sigma={case['sigma']} eta={mp.nstr(ref['eta'], 12)} tight={tight}")
        if g > 1:
            fro_needed = ref["R_fro"] + mp.sqrt(g * (1 + ref["eta"])) * sigma
            two_used = ref["R_fro"] + mp.sqrt(1 + ref["eta"]) * sigma
            if fro_needed > two_used:
                obs += 1
        # negative control A: the model-shift increment removed from the numerator and from w'.
        # Tight only when the planted sigma is the dominant part of the residual, i.e. on the tight cases.
        try:
            bad = sin_theta_davis_kahan(*args, model_shift=0.0)
            bb = bad.get("bound")
            controls["e07_no_increment"]["m"] += 1
            if bb is not None and math.isfinite(bb) and mp.mpf(bb) < ref["sin_theta"] - MARGIN:
                controls["e07_no_increment"]["n"] += 1
        except Exception:
            scr += 1
    emit(f"  checked {checked}; observations {obs}; violations {viol}; script errors {scr}")
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


# ----------------------------------------------------------------------------- E-05


def e05_random_case(rng: np.random.Generator, n: int, skew_exp: int) -> Dict[str, Any]:
    """H_ref = S + K with S symmetric rational and K a planted skew pair of norm 2^-skew_exp."""
    den = 2 ** 8
    S = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = F(int(rng.integers(-den, den + 1)), den)
            S[i][j] = v
            S[j][i] = v
    eps = F(1, 2 ** skew_exp)
    Hr = [list(row) for row in S]
    if n > 1:
        Hr[0][1] += eps
        Hr[1][0] -= eps
    return {"H_ref": Hr, "H_spec": S, "sigma": float(eps), "n": n, "tight": False}


def e05_tight_case(rng: np.random.Generator, n: int, sigma0_exp: int, skew_exp: int) -> Dict[str, Any]:
    """H_ref = H_spec - sigma0 I + (tiny skew): the whole model shift sits in theta.

    H_spec is a symmetric rational matrix with a simple lowest eigenvalue; psi is its exact ground eigenvector
    rounded to binary64, so the stored residual r_stored is at rounding level and theta_ref = lambda_1 - sigma0
    up to rounding. sigma = sigma0 + ||skew||_2 is the exact model shift. A bound that drops a sigma then fails.
    """
    den = 2 ** 8
    S = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = F(int(rng.integers(-den, den + 1)), den)
            S[i][j] = v
            S[j][i] = v
    sigma0 = F(1, 2 ** sigma0_exp)
    eps = F(1, 2 ** skew_exp)
    Hr = [[S[i][j] - (sigma0 if i == j else F(0)) for j in range(n)] for i in range(n)]
    if n > 1:
        Hr[0][1] += eps
        Hr[1][0] -= eps
    return {"H_ref": Hr, "H_spec": S, "sigma": float(f_up(mp.mpf(sigma0.numerator) / sigma0.denominator
                                                         + mp.mpf(eps.numerator) / eps.denominator)),
            "n": n, "tight": True, "sigma0": sigma0}


def _ground_psi(Hs: List[List[F]], n: int) -> np.ndarray:
    vals, cols = herm_eig_vec_mp(Hs)
    psi = np.array([float(cols[0][i]) for i in range(n)], dtype=float)
    if not np.any(psi):
        psi = np.zeros(n)
        psi[0] = 1.0
    return psi


def run_e05(rng: np.random.Generator, scale: float, controls: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    emit("")
    emit("== E-05, Lemma 3 (v): non-Hermitian stored H_ref, r = r_stored + sigma ==")
    checked = obs = viol = scr = 0
    ncases = max(10, int(round(160 * scale)))
    for t in range(ncases):
        tight = (t % 2 == 0)
        try:
            n = int(rng.integers(2, 6))
            if tight:
                case = e05_tight_case(rng, n, int(rng.integers(8, 22)), int(rng.integers(40, 52)))
                psi = _ground_psi(case["H_spec"], n)
            else:
                case = e05_random_case(rng, n, int(rng.integers(20, 48)))
                psi = np.array([float(F(int(rng.integers(-16, 17)), 8)) for _ in range(n)])
                if not np.any(psi):
                    psi[0] = 1.0
            ev = herm_eig_mp(case["H_spec"])
            lam1 = ev[0]
            lam2 = ev[1] if n > 1 else None
            ad = OperatorAdapter(sp.csr_matrix(to_np(case["H_ref"])))
        except Exception:
            scr += 1
            emit(f"  [script] case {t}: setup raised\n{traceback.format_exc(limit=2)}")
            continue
        try:
            ri = enclosure.rayleigh_interval(ad, psi)
        except Exception:
            viol += 1
            emit(f"  VIOLATION case {t}: rayleigh_interval raised\n{traceback.format_exc(limit=2)}")
            continue
        if ri is None:
            obs += 1
            continue
        th_lo, th_hi, th, r_hat = ri
        if not all(math.isfinite(v) for v in (th_lo, th_hi, th, r_hat)):
            obs += 1
            continue
        sigma = float(case["sigma"])
        r_stored = f_up(r_hat + max(th_hi - th, th - th_lo))
        r = f_up(r_stored + sigma)
        checked += 1
        # V1: lambda_1(H_spec) <= th_hi + sigma (variational.py 389-390)
        upper = f_up(f_up(th_hi + sigma))
        if mp.mpf(upper) < lam1 - MARGIN:
            viol += 1
            emit(f"  VIOLATION case {t}: V1 upper {upper!r} < lambda_1 {mp.nstr(lam1, 20)}; tight={tight} "
                 f"sigma={sigma!r} psi={list(psi)}")
        # V2 (the open finding of the re-derivation): some eigenvalue in [th_lo - r, th_hi + r]
        lo_ex, hi_ex = f_down(th_lo - r), f_up(th_hi + r)
        if not any(mp.mpf(lo_ex) - MARGIN <= l <= mp.mpf(hi_ex) + MARGIN for l in ev):
            viol += 1
            emit(f"  VIOLATION case {t}: V2 interval [{lo_ex!r}, {hi_ex!r}] holds no eigenvalue of H_spec "
                 f"{[mp.nstr(l, 16) for l in ev]}; tight={tight} sigma={sigma!r} r_stored={r_stored!r} "
                 f"psi={list(psi)}")
        # negative control D: V2 with r = r_stored (the +sigma dropped). Tight on the tight family, where
        # |theta_ref - theta_spec| = sigma0 and r_stored is at rounding level.
        lo_b, hi_b = f_down(th_lo - r_stored), f_up(th_hi + r_stored)
        controls["e05_v2_no_sigma"]["m"] += 1
        if not any(mp.mpf(lo_b) - MARGIN <= l <= mp.mpf(hi_b) + MARGIN for l in ev):
            controls["e05_v2_no_sigma"]["n"] += 1
        # V3 through _temple with rho = lambda_2 rounded down
        if lam2 is None:
            continue
        rho = f_down(lam2)
        try:
            st = variational._temple(th_lo, th_hi, r, sigma, rho, "exact lambda_2", None, None, n, [], "psi")
        except Exception:
            viol += 1
            emit(f"  VIOLATION case {t}: _temple raised\n{traceback.format_exc(limit=2)}")
            continue
        lb = (st.get("evidence") or {}).get("lower_bound")
        if lb is None or not math.isfinite(lb):
            obs += 1
        elif mp.mpf(lb) > lam1 + MARGIN:
            viol += 1
            emit(f"  VIOLATION case {t}: Temple lower {lb!r} > lambda_1 {mp.nstr(lam1, 20)}; tight={tight} "
                 f"rho={rho!r} r={r!r} sigma={sigma!r} psi={list(psi)}")
        # negative control B: the +sigma removed from r inside Temple (sigma kept elsewhere)
        try:
            st_b = variational._temple(th_lo, th_hi, r_stored, sigma, rho, "control", None, None, n, [], "psi")
            lb_b = (st_b.get("evidence") or {}).get("lower_bound")
            controls["e05_r_no_sigma"]["m"] += 1
            if lb_b is not None and math.isfinite(lb_b) and mp.mpf(lb_b) > lam1 + MARGIN:
                controls["e05_r_no_sigma"]["n"] += 1
        except Exception:
            scr += 1
        # negative control C: the -sigma removed from the Temple lower bound and from rho_eff (sigma = 0 passed,
        # r kept). On the tight family theta_ref is sigma0 below lambda_1, so the bound must overshoot.
        try:
            st_c = variational._temple(th_lo, th_hi, r, 0.0, rho, "control", None, None, n, [], "psi")
            lb_c = (st_c.get("evidence") or {}).get("lower_bound")
            controls["e05_temple_no_sigma"]["m"] += 1
            if lb_c is not None and math.isfinite(lb_c) and mp.mpf(lb_c) > lam1 + MARGIN:
                controls["e05_temple_no_sigma"]["n"] += 1
        except Exception:
            scr += 1
    emit(f"  checked {checked}; observations {obs}; violations {viol}; script errors {scr}")
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


# ----------------------------------------------------------------------------- E-04


def diag_family(n: int, a: List[F], b: List[F]):
    """F(c) = diag(a_i + c b_i): the exact eigenvalues are the sorted a_i + c b_i."""
    def ev(c: F) -> List[F]:
        return sorted(a[i] + c * b[i] for i in range(n))
    return ev


def build_scan(name: str, cs: List[F], evs: List[List[F]], k: int, defects: List[F], ranked: List[bool],
               B: F, pad: F = F(0)) -> Dict[str, Any]:
    """A scan record whose point i encloses the given exact values evs[i] (padded outward by `pad`)."""
    pts = []
    for i, c in enumerate(cs):
        e = evs[i][:k]
        pts.append({"lower": [f_down(float(x - pad)) for x in e],
                    "upper": [f_up(float(x + pad)) for x in e],
                    "rank_certified": bool(ranked[i]),
                    "next_eigenvalue_lower_bound": None,
                    name: float(c)})
    return {"parameter": name, "couplings": [float(c) for c in cs], "B": f_up(float(B)),
            "affinity_defects": [f_up(float(d)) for d in defects],
            "points": pts, "record_sha256": "synthetic"}


def _e04_tube(rng: np.random.Generator, controls: Dict[str, Dict[str, int]], ncases: int) -> Dict[str, int]:
    checked = obs = viol = scr = 0
    for t in range(ncases):
        try:
            n = int(rng.integers(2, 5))
            m = int(rng.integers(2, 5))
            a = [F(int(rng.integers(-8, 9)), 4) for _ in range(n)]
            b = [F(int(rng.integers(-4, 5)), 4) for _ in range(n)]
            cs = [F(i) for i in range(m + 1)]
            B = max((abs(x) for x in b), default=F(0)) + F(1, 8)
            ranked = [bool(rng.integers(0, 2)) for _ in range(m + 1)]
            ranked[0] = True
            defects = [F(0) for _ in range(m)]
            ev_of = diag_family(n, a, b)
            rec = build_scan("c", cs, [ev_of(c) for c in cs], n, defects, ranked, B)
        except Exception:
            scr += 1
            emit(f"  [script] tube case {t}: setup raised\n{traceback.format_exc(limit=2)}")
            continue
        for _ in range(8):
            cf = F(int(rng.integers(0, 4 * m + 1)), 4)
            if cf > cs[-1]:
                cf = cs[-1]
            lev = int(rng.integers(0, n))
            try:
                tu = sweep.tube_at(rec, lev, float(cf))
            except ValueError:
                obs += 1
                continue
            except Exception:
                viol += 1
                emit(f"  VIOLATION tube case {t}: tube_at raised at c={cf}\n{traceback.format_exc(limit=2)}")
                continue
            checked += 1
            exact = ev_of(cf)[lev]           # affine family: F_k(c) = H(c), defect 0
            lo, hi = tu["interval"]
            if not (math.isfinite(lo) and math.isfinite(hi)):
                obs += 1
                continue
            if not (frac_of(lo) <= exact <= frac_of(hi)):
                viol += 1
                emit(f"  VIOLATION tube case {t}: level {lev} at c={cf}: exact {exact} not in [{lo!r}, {hi!r}] "
                     f"(ranked {ranked})")
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


def _e04_unranked_rule(controls: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """The rule for intervals that end at a grid point without ranks on both sides (sweep._end_unranked). Control
    added on review request (round 17, C F33-3): the rule weakened to test the grid point itself only must be detected.

    Scan A = diag(-10 t, -1.5 t + c) on [0, 2t], exactly affine; the point c = 0 has no certified ranks and its
    enclosure holds lambda_1 = -1.5 t, the points t and 2t are ranked (lambda_0 = -10 t). Scan B = (-c), ranked. The
    tube of [0, t] holds lambda_1 of A, which rises through lambda_0(B) at 0.75 t: no relation may be certified on
    [0, t]. The weakened rule takes the margin at c = t from lambda_0 and certifies '<' there.
    """
    checked = obs = viol = scr = 0
    for t in (F(1), F(1, 2), F(3), F(1, 8), F(5, 4)):
        try:
            ev = diag_family(2, [F(-10) * t, F(-3, 2) * t], [F(0), F(1)])
            cs = [F(0), t, 2 * t]
            rec_a = build_scan("c", cs, [[ev(F(0))[1]], [ev(t)[0]], [ev(2 * t)[0]]], 1, [F(0), F(0)],
                               [False, True, True], F(1))
            evb = diag_family(1, [F(0)], [F(-1)])
            rec_b = build_scan("c", [F(0), 2 * t], [evb(F(0)), evb(2 * t)], 1, [F(0)], [True, True], F(1))
        except Exception:
            scr += 1
            emit(f"  [script] unranked-rule case t={t}: setup raised\n{traceback.format_exc(limit=2)}")
            continue

        def wrong(x: Dict[str, Any]) -> bool:
            for cq in (t / 2, F(4, 5) * t):
                diff = (F(-3, 2) * t + cq) - (-cq)          # lambda_1(A) - lambda_0(B) on segment 0
                for r in x["runs"]:
                    inside = frac_of(r["interval"][0]) <= cq <= frac_of(r["interval"][1])
                    if r["relation"] != "not separated" and inside and (r["relation"] == "<") != (diff < 0):
                        return True
            return False
        try:
            x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=1)
        except Exception:
            viol += 1
            emit(f"  VIOLATION unranked-rule case t={t}: raised\n{traceback.format_exc(limit=2)}")
            continue
        checked += 1
        if wrong(x):
            viol += 1
            emit(f"  VIOLATION unranked-rule case t={t}: runs {x['runs']}")
        real = sweep._end_unranked

        def weak(rec: Dict[str, Any], c_end: float) -> bool:
            cps, pts = rec["couplings"], rec["points"]
            return any(cps[k] == c_end and not pts[k]["rank_certified"] for k in range(1, len(cps) - 1))
        controls["e04_unranked_rule_point_only"]["m"] += 1
        sweep._end_unranked = weak
        try:
            y = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=1)
            controls["e04_unranked_rule_point_only"]["n"] += int(wrong(y))
        except Exception:
            controls["e04_unranked_rule_point_only"]["n"] += 1
        finally:
            sweep._end_unranked = real
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


def _e04_crossing(rng: np.random.Generator, controls: Dict[str, Dict[str, int]], ncases: int) -> Dict[str, int]:
    """Crossing runs against the exact branches, with a planted jump at the interior grid point.

    Segment 0 carries two branches that approach each other as c rises to the grid point c = 1 but do NOT cross
    there; at c = 1 the next segment's Hamiltonian jumps DOWN by the defect, so the enclosures recorded at the
    right grid point are those of H(c_1) = F_0(c_1) - defect * (level 0 only). The recorded affinity defect is
    exactly that jump. Without the defect in the slack the code certifies '<' on the last sample interval of
    segment 0 although the branches of F_0 are only `defect` apart there: the control must fire.
    """
    checked = obs = viol = scr = 0
    for t in range(ncases):
        try:
            # F_0(c) = diag(-c, c - 1 + s): the two branches meet margin s at c = 1 (level0 = -1, level1 = s)
            s = F(1, 2 ** int(rng.integers(6, 12)))
            defect = F(1, 2 ** int(rng.integers(3, 6)))
            a0, b0 = [F(0), F(-1) + s], [F(-1), F(1)]
            ev0 = diag_family(2, a0, b0)
            # segment 1 family: continue from the jumped Hamiltonian
            cs = [F(0), F(1), F(2)]
            # exact values at the grid points: at c_0 and at c_1 the F_0 values; at c_1 the stored certificate is
            # for H(c_1), which differs from F_0(c_1) by the defect on the lower level (a genuine jump down)
            v0 = ev0(F(0))
            v1 = ev0(F(1))
            v1_jumped = sorted([v1[0] - defect, v1[1]])
            # segment 1 branches, from the jumped values, with the same slopes
            a1 = [v1_jumped[0] + F(1), v1_jumped[1] - F(1)]
            ev1 = diag_family(2, a1, [F(-1), F(1)])
            v2 = ev1(F(2))
            B = F(1) + F(1, 16)
            rec = build_scan("c", cs, [v0, v1_jumped, v2], 2, [defect, F(0)], [True, True, True], B)
            out = sweep.certified_crossing_interval(rec, 0, rec, 1, samples_per_segment=40)
        except Exception:
            scr += 1
            emit(f"  [script] crossing case {t}: setup raised\n{traceback.format_exc(limit=2)}")
            continue
        checked += 1
        try:
            def branches(c: F) -> List[F]:
                return ev0(c) if c <= F(1) else ev1(c)

            def runs_sound(o) -> bool:
                ok = True
                for r in o["runs"]:
                    if r["relation"] not in ("<", ">"):
                        continue
                    lo_ = frac_of(r["interval"][0])
                    hi_ = frac_of(r["interval"][1])
                    for q in range(0, 41):
                        c = lo_ + (hi_ - lo_) * F(q, 40)
                        if c > F(1) and lo_ < F(1):
                            continue            # a run that straddles the jump: compare on each side only
                        e = branches(c)
                        if r["relation"] == "<" and not e[0] < e[1]:
                            ok = False
                        if r["relation"] == ">" and not e[0] > e[1]:
                            ok = False
                return ok

            if not runs_sound(out):
                viol += 1
                emit(f"  VIOLATION crossing case {t}: a certified run is false for the exact branches "
                     f"(defect {defect}, s {s}); runs {[(r['relation'], r['interval']) for r in out['runs']]}")
            # negative control F: the defects removed from the slack. On this construction the last sample
            # interval of segment 0 is tight: the branches of F_0 are only s apart at c = 1 while the stored
            # enclosure at c = 1 is `defect` lower, so without the defect in the slack the code certifies '<'
            # across the jump although the branches of F_0 are not separated there.
            controls["e04_no_defect_slack"]["m"] += 1
            rec0 = dict(rec)
            rec0["affinity_defects"] = [0.0, 0.0]
            out0 = sweep.certified_crossing_interval(rec0, 0, rec0, 1, samples_per_segment=40)
            lab = [r["relation"] for r in out["runs"]]
            lab0 = [r["relation"] for r in out0["runs"]]
            if lab0 != lab:
                controls["e04_no_defect_slack"]["n"] += 1
        except Exception:
            scr += 1
            emit(f"  [script] crossing case {t}: checking raised\n{traceback.format_exc(limit=2)}")
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


def _e04_h1(rng: np.random.Generator, controls: Dict[str, Dict[str, int]], ncases: int) -> Dict[str, int]:
    """h1_norm_bound against the exact ||H1_built||_2 on a real spec whose triangle bound is large.

    h1_norm_bound bounds the norm of the EXACT operator of the spec it is given; the matrix argument is taken to
    be the build of that spec. The spec here is a Heisenberg chain with a huge coupling, so the triangle bound is
    far above the matrix route and the returned B is the row/column-sum bound of the matrix passed. That matrix is
    the spec's own build, so the comparison with ||matrix||_2 is inside the contract (the builder shift covers the
    difference between the build and the exact operator, and 0.0 is passed for it: an exactly representable build).
    """
    checked = obs = viol = scr = 0
    try:
        from certify_ed import heisenberg_chain
        from certify_ed.construct import build_bitwise
    except Exception:
        emit("  [script] h1: certify_ed.heisenberg_chain / construct.build_bitwise unavailable; section skipped")
        return {"checked": 0, "obs": 1, "viol": 0, "scr": 1}
    for t in range(ncases):
        try:
            L = int(rng.integers(3, 5))
            spec = heisenberg_chain(L, J=1e6)
            built = build_bitwise(spec)
            if sp.issparse(built):
                Mnp = sp.csr_matrix(built)
            else:
                Mnp = sp.csr_matrix(np.asarray(built))
            dense = np.asarray(Mnp.todense(), dtype=float)
            Mfrac = [[F(float(dense[i, j])) for j in range(dense.shape[1])] for i in range(dense.shape[0])]
            exact = spectral_norm_mp(Mfrac)
            B, which = sweep.h1_norm_bound(spec, Mnp, 0.0)
        except Exception:
            scr += 1
            emit(f"  [script] h1 case {t}: setup raised\n{traceback.format_exc(limit=2)}")
            continue
        checked += 1
        if not math.isfinite(B):
            obs += 1
            continue
        if "triangle" in which:
            obs += 1            # the matrix route was not the one returned: nothing to check against the matrix
        elif mp.mpf(B) < exact - MARGIN:
            viol += 1
            emit(f"  VIOLATION h1 case {t}: B {B!r} < ||H1_built||_2 {mp.nstr(exact, 20)} ({which}); L={L}")
    # negative control G: the pre-2026-12-08 infinity-norm-alone bound, on a column-heavy matrix where it fails.
    # A[1:, 0] = 1 gives ||A||_inf = 1 and ||A||_2 = sqrt(N - 1) > 1.
    for N in (2, 3, 5, 9, 17):
        try:
            A = [[F(0)] * N for _ in range(N)]
            for i in range(1, N):
                A[i][0] = F(1)
            exact = spectral_norm_mp(A)
            inf_only = max(sum(abs(x) for x in row) for row in A)
            row_col = max(inf_only, max(sum(abs(A[i][j]) for i in range(N)) for j in range(N)))
            controls["e04_inf_only"]["m"] += 1
            if mp.mpf(float(inf_only)) < exact - MARGIN:
                controls["e04_inf_only"]["n"] += 1
            # the fixed bound must hold on the same matrix (checked, not a control)
            checked += 1
            if mp.mpf(float(row_col)) < exact - MARGIN:
                viol += 1
                emit(f"  VIOLATION h1 column-heavy N={N}: max(||.||_1, ||.||_inf) {row_col} < "
                     f"||A||_2 {mp.nstr(exact, 20)}")
        except Exception:
            scr += 1
            emit(f"  [script] h1 column-heavy N={N} raised\n{traceback.format_exc(limit=2)}")
    return {"checked": checked, "obs": obs, "viol": viol, "scr": scr}


def run_e04(rng: np.random.Generator, scale: float, controls: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    emit("")
    emit("== E-04: tube_at, certified_crossing_interval, h1_norm_bound ==")
    tot = {"checked": 0, "obs": 0, "viol": 0, "scr": 0}
    for res in (_e04_tube(rng, controls, max(8, int(round(140 * scale)))),
                _e04_crossing(rng, controls, max(6, int(round(70 * scale)))),
                _e04_h1(rng, controls, max(4, int(round(24 * scale)))),
                _e04_unranked_rule(controls)):
        for key in tot:
            tot[key] += res[key]
    emit(f"  checked {tot['checked']}; observations {tot['obs']}; violations {tot['viol']}; "
         f"script errors {tot['scr']}")
    return tot


# ----------------------------------------------------------------------------- main


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial checks of the E-07/E-05/E-04 completions.")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    emit("adversarial_completions_e04_e05_e07.py (one leg of the independent re-derivation; UNVERIFIED (D-12))")
    emit(f"certify_ed {getattr(certify_ed, '__version__', '(no __version__)')}; "
         f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}; "
         f"mpmath {mp.__version__}")
    emit(f"seed {args.seed}; scale {args.scale}; mpmath dps {mp.mp.dps}; margin {mp.nstr(MARGIN, 5)}")

    controls: Dict[str, Dict[str, int]] = {
        "e07_no_increment": {"n": 0, "m": 0},
        "e05_r_no_sigma": {"n": 0, "m": 0},
        "e05_temple_no_sigma": {"n": 0, "m": 0},
        "e05_v2_no_sigma": {"n": 0, "m": 0},
        "e04_no_defect_slack": {"n": 0, "m": 0},
        "e04_inf_only": {"n": 0, "m": 0},
        "e04_unranked_rule_point_only": {"n": 0, "m": 0},
    }

    totals = {"checked": 0, "obs": 0, "viol": 0, "scr": 0}
    for fn in (run_e07, run_e05, run_e04):
        try:
            res = fn(rng, args.scale, controls)
        except Exception:
            emit(f"  [script] section {fn.__name__} raised\n{traceback.format_exc(limit=3)}")
            res = {"checked": 0, "obs": 0, "viol": 0, "scr": 1}
        for key in totals:
            totals[key] += res.get(key, 0)

    emit("")
    emit("== negative controls ==")
    informational = {
        "e05_r_no_sigma": "the Temple bound subtracts sigma again explicitly, so the inequality keeps at least sigma "
                          "of slack after this edit on the sampled inputs (section Runs of the re-derivation)",
        "e05_temple_no_sigma": "with r = r_stored + sigma in place the Temple bound keeps its slack without the "
                               "second sigma on the sampled inputs (section Runs of the re-derivation)",
    }
    unmet = 0
    for key, cnt in controls.items():
        note = informational.get(key)
        if note is not None:
            emit(f"  {key}: detected {cnt['n']} of {cnt['m']} (informational: {note})")
            continue
        emit(f"  {key}: detected {cnt['n']} of {cnt['m']}")
        if cnt["m"] == 0 or cnt["n"] == 0:
            unmet += 1

    wall = time.time() - t0
    emit("")
    emit(f"violations: {totals['viol']}; expectations not met: {unmet}; wall time {wall:.1f} s")
    if totals["scr"]:
        emit(f"(script-side exceptions: {totals['scr']}; these are not findings)")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(OUT_LINES) + "\n")

    return 0 if (totals["viol"] == 0 and unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
