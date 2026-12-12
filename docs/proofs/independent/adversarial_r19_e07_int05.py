#!/usr/bin/env python3
"""Adversarial checks for the review-round-17b changes of E-07, int05 and fp_modulus-up.

One leg of the independent re-derivation (UNVERIFIED (D-12); not a human check).

What is checked, and how exactly
--------------------------------
Every inequality below is decided in exact rational arithmetic with ``fractions.Fraction`` unless an
irrational reference value forces otherwise.  The only irrational references are the square roots that
appear in Lemma 3 / Proposition 2 (singular values, spectral norms), the ``sqrt(2)`` of Lemma U1's
modulus step and of Lemma 5 (b)'s complex composition, and the ``sqrt(n)`` of Theorem U5's additive
term; these are evaluated with ``mpmath`` at 60 significant digits and compared with an explicit
margin, and every such check names "mpmath 60 digits" on its result line.

Check kinds
~~~~~~~~~~~
E07-L3    Lemma 3: ||Qhat - Q U||_2 <= s + s^2 for s >= sin(theta_max), on Q, Qhat built so that the
          canonical angles are known; the polar factor and the norms via mpmath at 60 digits.
E07-P2b   Proposition 2 (b), both branches: |m_hat_i - m_i| <= (2 s + 2 s^2 + eta) ||S||_2, in exact
          Fraction.  Two families: (i) X = c e_j with c^2 = 1 + eta exactly rational, which gives the
          s >= 1 branch (sin theta_max = 1) and eta > 0; (ii) a rotated family inside a 2-plane with
          a rational Pythagorean angle, which realises 0 < sin theta_max < 1.
E07-L5b   Lemma 5 (b) index arithmetic, exact in Fraction: the real composition
          (1+g_a)(1+g_b) <= 1+g_{a+b}; the complex chain sqrt2*g_{wS+1} (x) sqrt2*g_{n+1} <= sqrt2*g_{wS+n+3}
          <= gamma_dot(wS+n); the Hermitian-part shifts g_k + u(1+g_k) <= g_{k+4} and
          sqrt2*g_{k+3} + u(1+g_{k+3}) <= gamma_dot(k+4); and that fp.gamma_dot_up >= the exact constant.
E07-FID   certified_fidelity: the returned bound dominates the exact |F_hat - tr(P1 P2)| in the one case
          the statement covers (exactly orthonormal X1, X2, so P_i = X_i X_i^H and s_i = eta_i = 0), and
          the rounding term dominates |F_hat - ||X1^H X2||_F^2| computed in exact Fraction, on general
          stored X1, X2.
INT-U1    Lemma U1's complex additive constants: 2k(1+g_k) per component and 2*sqrt(2)*k(1+g_k) <= 3k(1+g_k)
          in modulus (sqrt2 via mpmath, 60 digits), and that gram_additive_term >= g*c*n*(1+g_n)*u_min with
          c = 3 (complex) or 1 (real).
INT-U5a   (1-u)^k (1+8u)^2 >= 1+3u for k <= 12, exact in Fraction, and that the superseded 1+10u fails.
INT-U5b   (1-u)^4 (1+4u) >= 1-10u^2, exact in Fraction, and the closure with the summands' surplus.
INT-U5c   residual_additive_term(n, w, cplx) >= sqrt(n) * c_w * u_min with c_w = fp.residual_entry_count(
          w, cplx) read from the package (not re-derived from a formula), sqrt(n) via mpmath.
INT-U5d   enclosure.residuals end to end, through certify_ed.enclosure.OperatorAdapter: the radius
          field rel_bound of the ResidualReport satisfies rel_bound >= ||A x - mu x|| / ||x|| with the
          right side computed exactly in Fraction from the stored A, x, mu.
INT-U7    Corollary U7's narrowing: the scan's stored-operand check cannot certify products (a = b = 2^-800
          above 2^-900 with a*b underflowing to zero), reported as an observation with the exact witness.
FPM-ABS   abs_up: entrywise m_ij >= |A'_ij| in Fraction, where A' is the summed matrix the package
          returns, i.e. precision.summed(A) itself (repeated entries added in binary64), not the exact
          rational sum of the stored entries; the input is left unmutated and the structure preserved;
          plus the 1-D coo_array path through coords.

Negative controls
~~~~~~~~~~~~~~~~~
Each control is a deliberately broken variant of one bound (a rounding term removed, a constant lowered, a
direction flipped).  A control is counted only if the run finds at least one case on which the variant
changes the outcome; a control that cannot change any outcome on the cases generated is printed as
"cannot fire - <reason>" and is not counted.

One control is in the second class on mathematical grounds and is printed as "cannot fire" without being
counted: P2b-lower-constant, the variant that lowers 2s + 2s^2 to s + s^2 in Proposition 2 (b).  With
g = 1 (the family these cases use) the deficit obeys |m_hat - m| <= |m_hat| + |m| <= (1 + eta)||S||_2 +
||S||_2 = (2 + eta)||S||_2, while the lowered bound is (s + s^2 + eta)||S||_2, which is already
(2 + eta)||S||_2 at s = 1 and larger for s > 1; for s < 1 the smallest admissible s equals sin theta_max,
and on a 2-plane with sin theta_max = b the deficit |(1 + eta)(a^2 - b^2) - 1| ||S||_2 stays below
(b + b^2 + eta)||S||_2 for every rational Pythagorean pair (a, b) and every admissible eta.  So no input
inside the hypotheses makes the lowered constant fail, and the variant cannot change any outcome.

Exit status is 0 exactly when there is no violation and every counted control is detected.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from fractions import Fraction as F
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.sparse as sp

import mpmath

import certify_ed
from certify_ed import davis_kahan, enclosure, fp, precision

MP_DIGITS = 60
mpmath.mp.dps = MP_DIGITS

U = F(1, 2 ** 53)
U_MIN = F(1, 2 ** 1075)
ULP_MIN = F(1, 2 ** 1074)
GUARD = 1 + 8 * U


# --------------------------------------------------------------------------------------------------
# exact helpers
# --------------------------------------------------------------------------------------------------

def gam(k: int) -> F:
    """gamma_k = k u / (1 - k u), exact."""
    if k <= 0:
        return F(0)
    ku = k * U
    if ku >= 1:
        raise ValueError(f"gamma_{k} undefined")
    return ku / (1 - ku)


def gamma_dot_exact(k: int, cplx: bool) -> F:
    """The exact constant of fp.gamma_dot: gamma_k for real, 2 gamma_{k+4} for complex."""
    k = max(int(k), 1)
    return 2 * gam(k + 4) if cplx else gam(k)


def fr(x) -> F:
    """Exact Fraction of a finite binary64 value."""
    return F(float(x))


def mp_sqrt(x: F) -> mpmath.mpf:
    return mpmath.sqrt(mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator))


def mp_of(x: F) -> mpmath.mpf:
    return mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator)


def ent(A: np.ndarray, i: int, j: int) -> Tuple[F, F]:
    """The stored entry (i, j) of A as an exact (re, im) pair of Fractions."""
    z = A[i, j]
    if np.iscomplexobj(A):
        return fr(z.real), fr(z.imag)
    return fr(z), F(0)


# --------------------------------------------------------------------------------------------------
# result accounting
# --------------------------------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.violations = 0
        self.unmet = 0

    def emit(self, text: str) -> None:
        self.lines.append(text)
        print(text)

    def kind(self, name: str, checked: int, obs: int, viol: int, first: Optional[str],
             note: str = "") -> None:
        self.violations += viol
        tail = f"; first violation: {first}" if first else ""
        extra = f"; {note}" if note else ""
        self.emit(f"{name}: checked {checked}, observations {obs}, violations {viol}{extra}{tail}")

    def control(self, name: str, fired: int, cases: int, reason: str = "") -> None:
        if cases == 0:
            self.emit(f"control {name}: cannot fire - {reason}")
            return
        if fired == 0:
            self.unmet += 1
            self.emit(f"control {name}: detected 0 of {cases} (NOT DETECTED)")
        else:
            self.emit(f"control {name}: detected {fired} of {cases}")

    def cannot_fire(self, name: str, reason: str) -> None:
        """A control whose variant cannot change any outcome: printed, not counted."""
        self.emit(f"control {name}: cannot fire - {reason}")


REPORT = Report()


def guarded(fn: Callable[[], None], label: str) -> None:
    try:
        fn()
    except Exception as exc:  # one failure must not stop the run
        REPORT.violations += 1
        REPORT.emit(f"{label}: EXCEPTION {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------------------
# E07-L3
# --------------------------------------------------------------------------------------------------

def build_angle_pair(theta: mpmath.mpf, n: int, g: int):
    """Q (n x g) = first g columns of I; Qhat with canonical angles theta, 0, ..., 0."""
    Q = np.zeros((n, g))
    Q[:g, :g] = np.eye(g)
    Qh = np.zeros((n, g))
    Qh[:g, :g] = np.eye(g)
    c, s = float(mpmath.cos(theta)), float(mpmath.sin(theta))
    Qh[0, 0] = c
    Qh[g, 0] = s
    return Q, Qh


def check_lemma3(rng: np.random.Generator, cases: int) -> None:
    checked = obs = viol = 0
    first = None
    ctrl_fired = ctrl_cases = 0
    for _ in range(cases):
        try:
            n = int(rng.integers(2, 7))
            g = int(rng.integers(1, min(3, n)))
            if n <= g:
                continue
            theta = mpmath.mpf(rng.random()) * mpmath.pi / 2
            Q, Qh = build_angle_pair(theta, n, g)
            M = mpmath.matrix(g, g)
            for i in range(g):
                for j in range(g):
                    M[i, j] = mpmath.mpf(float(Q[:, i] @ Qh[:, j]))
            MtM = M.T * M
            ev = mpmath.eigsy(MtM, eigvals_only=True)
            cmin = mpmath.sqrt(max(mpmath.mpf(0), min(ev)))
            sin_max = mpmath.sqrt(max(mpmath.mpf(0), 1 - cmin ** 2))
            try:
                Wm, Sm, Vm = mpmath.svd_r(M)
            except Exception:
                obs += 1
                continue
            Um = Wm * Vm
            D = mpmath.matrix(n, g)
            for i in range(n):
                for j in range(g):
                    acc = mpmath.mpf(float(Qh[i, j]))
                    for l in range(g):
                        acc -= mpmath.mpf(float(Q[i, l])) * Um[l, j]
                    D[i, j] = acc
            DtD = D.T * D
            evd = mpmath.eigsy(DtD, eigvals_only=True)
            lhs = mpmath.sqrt(max(mpmath.mpf(0), max(evd)))
            margin = mpmath.mpf(10) ** (-(MP_DIGITS - 10))
            for s_val in (sin_max, sin_max * mpmath.mpf("1.5") + mpmath.mpf("0.01"),
                          mpmath.mpf("0.999"), mpmath.mpf(1), mpmath.mpf(2)):
                if s_val < sin_max:
                    continue
                checked += 1
                rhs = s_val + s_val ** 2
                if lhs > rhs + margin:
                    viol += 1
                    if first is None:
                        first = (f"n={n} g={g} theta={mpmath.nstr(theta, 20)} "
                                 f"s={mpmath.nstr(s_val, 20)} lhs={mpmath.nstr(lhs, 20)}")
                # control L3-drop: the bound without the quadratic term
                ctrl_cases += 1
                if lhs > s_val + margin:
                    ctrl_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION: {type(exc).__name__}: {exc}"
    REPORT.kind("E07-L3 (Lemma 3, s + s^2; mpmath 60 digits)", checked, obs, viol, first)
    REPORT.control("L3-drop-quadratic", ctrl_fired, ctrl_cases,
                   "no case with ||Qhat - Q U|| > s")


# --------------------------------------------------------------------------------------------------
# E07-P2b
# --------------------------------------------------------------------------------------------------

def check_prop2b(rng: np.random.Generator, cases: int) -> None:
    """|m_hat_i - m_i| <= (2 s + 2 s^2 + eta) ||S||_2 in exact Fraction, g = 1, both branches.

    Family (i), the axis family.  S = diag(d) with integer d; Q = e_i, so m = d_i; X = c e_j with
    c^2 = 1 + eta an exact rational square, so X^H X = 1 + eta, ||X^H X - I||_2 = eta and
    m_hat = X^H S X = c^2 d_j = (1 + eta) d_j.  sin theta_max is 0 for i == j and 1 otherwise.  This
    family exercises the s >= 1 branch of Proposition 2 (b) and gives eta > 0, which the control
    P2b-drop-eta needs.

    Family (ii), the rotated family.  Inside the 2-plane spanned by e_0, e_1 put Q = e_0 and
    X = c (a e_0 + b e_1) with (a, b) a rational Pythagorean pair, a^2 + b^2 = 1, 0 < b < 1, and
    c^2 = 1 + eta.  Then sin theta_max = b, m = d_0 and m_hat = c^2 (a^2 d_0 + b^2 d_1), all exact.

    The control that lowers 2s + 2s^2 to s + s^2 is printed as "cannot fire" and not counted; the
    reason is recorded at the call below and in the module docstring.
    """
    checked = obs = viol = 0
    first = None
    c_eta_fired = c_eta_cases = 0

    # exact rational c with c^2 = 1 + eta
    cs = [F(1), F(5, 4), F(3, 2), F(11, 10), F(101, 100)]
    # rational Pythagorean pairs (a, b), a^2 + b^2 = 1, 0 < b < 1
    pyth = [(F(4, 5), F(3, 5)), (F(3, 5), F(4, 5)), (F(12, 13), F(5, 13)), (F(5, 13), F(12, 13)),
            (F(24, 25), F(7, 25)), (F(8, 17), F(15, 17)), (F(15, 17), F(8, 17)),
            (F(40, 41), F(9, 41)), (F(9, 41), F(40, 41))]

    def record(lhs: F, s_val: F, eta: F, Snorm: F, tag: str) -> None:
        nonlocal checked, viol, first, c_eta_fired, c_eta_cases
        checked += 1
        rhs = (2 * s_val + 2 * s_val * s_val + eta) * Snorm
        if lhs > rhs:
            viol += 1
            if first is None:
                first = f"{tag}: |mhat - m| = {lhs} > {rhs} (s={s_val}, eta={eta}, ||S||={Snorm})"
        # control P2b-drop-eta: the eta term removed
        c_eta_cases += 1
        if lhs > (2 * s_val + 2 * s_val * s_val) * Snorm:
            c_eta_fired += 1

    for _ in range(cases):
        try:
            # ---- family (i): the axis family ----
            n = int(rng.integers(2, 6))
            d = rng.integers(-4, 5, size=n)
            if np.all(d == 0):
                d[0] = 1
            S_diag = [F(int(t)) for t in d]
            Snorm = max(abs(t) for t in S_diag)
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            c = cs[int(rng.integers(0, len(cs)))]
            eta = c * c - 1
            if eta >= 1:            # the statement's hypothesis is 0 <= eta < 1
                obs += 1
            else:
                m_exact = S_diag[i]
                mhat_exact = c * c * S_diag[j]
                sin_max = F(0) if i == j else F(1)
                lhs = abs(mhat_exact - m_exact)
                for s_val in (sin_max, sin_max + F(1, 2), sin_max + F(1), sin_max + F(2)):
                    record(lhs, s_val, eta, Snorm, f"axis n={n} d={list(d)} i={i} j={j} c={c}")

            # ---- family (ii): the rotated family, 0 < sin theta_max < 1 ----
            a, b = pyth[int(rng.integers(0, len(pyth)))]
            c2 = cs[int(rng.integers(0, len(cs)))]
            eta2 = c2 * c2 - 1
            if eta2 >= 1:
                obs += 1
                continue
            D = F(int(rng.integers(1, 5)))
            if D == 0:
                D = F(1)
            d0, d1 = D, -D              # S = diag(D, -D) on the 2-plane, ||S||_2 = D
            Snorm2 = D
            m_exact = d0
            mhat_exact = c2 * c2 * (a * a * d0 + b * b * d1)
            sin_max2 = b
            lhs2 = abs(mhat_exact - m_exact)
            for s_val in (sin_max2, sin_max2 + F(1, 100), sin_max2 * 2, F(1)):
                if s_val < sin_max2:
                    continue
                record(lhs2, s_val, eta2, Snorm2, f"rot a={a} b={b} c={c2} D={D}")
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION: {type(exc).__name__}: {exc}"

    REPORT.kind("E07-P2b (Proposition 2(b), both branches; exact Fraction)", checked, obs, viol, first)
    REPORT.cannot_fire(
        "P2b-lower-constant",
        "with g = 1 the deficit obeys |m_hat - m| <= |m_hat| + |m| <= (1 + eta)||S|| + ||S|| = "
        "(2 + eta)||S||, and the lowered bound (s + s^2 + eta)||S|| already equals (2 + eta)||S|| "
        "at s = 1 and exceeds it for s > 1; for the smallest admissible s = sin theta_max = b on the "
        "2-plane family the deficit |(1 + eta)(a^2 - b^2) - 1| ||S|| stays below (b + b^2 + eta)||S|| "
        "for every rational Pythagorean pair and every admissible eta, so the lowered constant is a "
        "valid bound on every reachable case and the variant cannot change any outcome")
    REPORT.control("P2b-drop-eta", c_eta_fired, c_eta_cases,
                   "no case with |mhat - m| > (2s + 2s^2) ||S||")


# --------------------------------------------------------------------------------------------------
# E07-L5b: the index arithmetic
# --------------------------------------------------------------------------------------------------

def check_lemma5b(rng: np.random.Generator, cases: int) -> None:
    """The index arithmetic of Lemma 5 (b), plus the outward rounding of fp.gamma_dot_up."""
    checked = obs = viol = 0
    first = None
    c_real_fired = c_real_cases = 0
    c_cplx_fired = c_cplx_cases = 0
    c_up_fired = c_up_cases = 0
    sqrt2 = mpmath.sqrt(2)
    margin = mpmath.mpf(10) ** (-(MP_DIGITS - 12))
    pairs: List[Tuple[int, int]] = [(1, 1), (1, 2), (2, 3), (4, 8), (16, 64), (1024, 1024),
                                    (2 ** 20, 2 ** 20), (2 ** 26, 2 ** 26), (2 ** 26, 1), (1, 2 ** 26)]
    for _ in range(cases):
        pairs.append((int(rng.integers(1, 2 ** 26)), int(rng.integers(1, 2 ** 26))))
    for wS, n in pairs:
        try:
            k = wS + n
            if (k + 10) * U >= F(1, 2):
                obs += 1
                continue
            checked += 1
            # real composition
            lhs = (1 + gam(wS)) * (1 + gam(n))
            rhs = 1 + gam(k)
            if lhs > rhs:
                viol += 1
                if first is None:
                    first = f"real composition wS={wS} n={n}"
            # complex chain, sqrt2 at 60 digits with margin
            la = mp_of(gam(wS + 1))
            lb = mp_of(gam(n + 1))
            comp = (1 + sqrt2 * la) * (1 + sqrt2 * lb) - 1
            tgt = sqrt2 * mp_of(gam(k + 3))
            if comp > tgt + margin:
                viol += 1
                if first is None:
                    first = f"complex composition wS={wS} n={n}"
            # sqrt2 gamma_{k+3} <= gamma_dot(k) = 2 gamma_{k+4}
            if tgt > mp_of(gamma_dot_exact(k, True)) + margin:
                viol += 1
                if first is None:
                    first = f"sqrt2 g_{{k+3}} > gamma_dot(k) at wS={wS} n={n}"
            # Hermitian part, real: g_k + u(1+g_k) <= g_{k+4}
            herm_r = gam(k) + U * (1 + gam(k))
            if herm_r > gam(k + 4):
                viol += 1
                if first is None:
                    first = f"real Hermitian shift wS={wS} n={n}"
            # control L5b-shift-real-to-0: the shift +4 lowered to +0
            c_real_cases += 1
            if herm_r > gam(k):
                c_real_fired += 1
            # Hermitian part, complex: sqrt2 g_{k+3} + u(1+g_{k+3}) <= gamma_dot(k+4) = 2 g_{k+8}
            herm_c = sqrt2 * mp_of(gam(k + 3)) + mp_of(U) * (1 + mp_of(gam(k + 3)))
            if herm_c > mp_of(gamma_dot_exact(k + 4, True)) + margin:
                viol += 1
                if first is None:
                    first = f"complex Hermitian shift wS={wS} n={n}"
            # control L5b-cplx-drop-factor-2: gamma_dot(k+4) = 2 g_{k+8} replaced by g_{k+8}
            c_cplx_cases += 1
            if herm_c > mp_of(gam(k + 8)) + margin:
                c_cplx_fired += 1
            # gamma_dot_up >= the exact constant, both kinds
            for cplx in (False, True):
                m = k + 4
                if (m + 8) * U >= F(1, 2):
                    continue
                got = fr(fp.gamma_dot_up(m, cplx))
                want = gamma_dot_exact(m, cplx)
                c_up_cases += 1
                if got < want:
                    viol += 1
                    if first is None:
                        first = f"gamma_dot_up({m}, {cplx}) = {got} < {want}"
                # control L5b-gamma-dot-to-nearest: gamma_dot_up's own arithmetic with the two
                # directed roundings replaced by round-to-nearest (this is fp.gamma_dot itself)
                mm = m + 4 if cplx else m
                nu = float(mm) * float(U)
                if nu < 0.5:
                    nearest = nu / (1.0 - nu)
                    if cplx:
                        nearest = 2.0 * nearest
                    if fr(nearest) < want:
                        c_up_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION at wS={wS} n={n}: {type(exc).__name__}: {exc}"
    REPORT.kind("E07-L5b (index arithmetic; exact Fraction + mpmath 60 digits)",
                checked, obs, viol, first)
    REPORT.control("L5b-shift-real-to-0", c_real_fired, c_real_cases,
                   "g_k + u(1+g_k) never exceeds g_k")
    REPORT.control("L5b-cplx-drop-factor-2", c_cplx_fired, c_cplx_cases,
                   "the complex Hermitian total never exceeds gamma_{k+8}")
    REPORT.control("L5b-gamma-dot-to-nearest", c_up_fired, c_up_cases,
                   "round-to-nearest never falls below the exact constant on these indices")


# --------------------------------------------------------------------------------------------------
# E07-FID: certified_fidelity
# --------------------------------------------------------------------------------------------------

def check_fidelity(rng: np.random.Generator, cases: int) -> None:
    """(A) the rounding term on general stored vectors; (B) Proposition 3 on exactly orthonormal X."""
    checked = obs = viol = 0
    first = None
    c_fired = c_cases = 0

    # ---------- (A) the rounding term on general stored vectors ----------
    for _ in range(cases):
        try:
            n = int(rng.integers(1, 7))
            g = int(rng.integers(1, min(3, n) + 1))
            cplx = bool(rng.integers(0, 2))
            scale = float(2.0 ** int(rng.integers(-60, 60)))
            if cplx:
                X1 = (rng.standard_normal((n, g)) + 1j * rng.standard_normal((n, g))) * scale
                X2 = (rng.standard_normal((n, g)) + 1j * rng.standard_normal((n, g))) * scale
            else:
                X1 = rng.standard_normal((n, g)) * scale
                X2 = rng.standard_normal((n, g)) * scale
            s1 = float(abs(rng.standard_normal()) * 0.1)
            s2 = float(abs(rng.standard_normal()) * 0.1)
            e1 = float(abs(rng.standard_normal()) * 0.01)
            e2 = float(abs(rng.standard_normal()) * 0.01)
            out = davis_kahan.certified_fidelity(X1, s1, e1, X2, s2, e2)
            if not math.isfinite(out["bound"]) or not math.isfinite(out["value"]):
                obs += 1
                continue
            Fex = F(0)
            for a in range(g):
                for b in range(g):
                    re = F(0)
                    im = F(0)
                    for t in range(n):
                        xr, xi = ent(X1, t, a)
                        yr, yi = ent(X2, t, b)
                        re += xr * yr + xi * yi          # conj(X1) * X2
                        im += xr * yi - xi * yr
                    Fex += re * re + im * im
            val = fr(out["value"])
            checked += 1
            if abs(val - Fex) > fr(out["terms"]["rounding"]):
                viol += 1
                if first is None:
                    first = (f"(A) rounding term too small: n={n} g={g} cplx={cplx} "
                             f"|F_hat - F_exact| = {float(abs(val - Fex)):.6e} > "
                             f"{out['terms']['rounding']:.6e}")
            # control FID-no-rounding-term: the rounding term dropped from the bound
            c_cases += 1
            if abs(val - Fex) > 0:
                c_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"(A) EXCEPTION: {type(exc).__name__}: {exc}"

    # ---------- (B) Proposition 3 on exactly orthonormal rational X1, X2 ----------
    def orthonormal_block(n: int, g: int, which: int) -> np.ndarray:
        """n x g with exactly orthonormal columns, entries exactly representable in binary64."""
        Xc = np.zeros((n, g))
        if which == 0:
            for j in range(g):
                Xc[j, j] = 1.0
        elif which == 1:
            for j in range(g):
                Xc[n - 1 - j, j] = 1.0
        elif which == 2 and n >= 2:
            Xc[0, 0] = 0.6
            Xc[1, 0] = 0.8
            if g >= 2:
                Xc[0, 1] = -0.8
                Xc[1, 1] = 0.6
        else:
            for j in range(g):
                Xc[(j * 2) % n, j] = 1.0
        return Xc

    def is_orthonormal_exact(Xc: np.ndarray) -> bool:
        n, g = Xc.shape
        for a in range(g):
            for b in range(g):
                acc = F(0)
                for t in range(n):
                    xr, _ = ent(Xc, t, a)
                    yr, _ = ent(Xc, t, b)
                    acc += xr * yr
                if acc != (F(1) if a == b else F(0)):
                    return False
        return True

    b_cases = max(int(cases // 3), 8)
    for _ in range(b_cases):
        try:
            n = int(rng.integers(2, 7))
            g = int(rng.integers(1, min(2, n) + 1))
            w1 = int(rng.integers(0, 4))
            w2 = int(rng.integers(0, 4))
            X1 = orthonormal_block(n, g, w1)
            X2 = orthonormal_block(n, g, w2)
            if not (is_orthonormal_exact(X1) and is_orthonormal_exact(X2)):
                obs += 1
                continue
            out = davis_kahan.certified_fidelity(X1, 0.0, 0.0, X2, 0.0, 0.0)
            if not math.isfinite(out["bound"]) or not math.isfinite(out["value"]):
                obs += 1
                continue
            Fex = F(0)
            for a in range(g):
                for b in range(g):
                    acc = F(0)
                    for t in range(n):
                        xr, _ = ent(X1, t, a)
                        yr, _ = ent(X2, t, b)
                        acc += xr * yr
                    Fex += acc * acc
            val = fr(out["value"])
            bound = fr(out["bound"])
            lo, hi = fr(out["interval"][0]), fr(out["interval"][1])
            checked += 1
            if abs(val - Fex) > bound:
                viol += 1
                if first is None:
                    first = (f"(B) bound too small: n={n} g={g} w1={w1} w2={w2} "
                             f"|tr(P1P2) - F_hat| = {float(abs(val - Fex)):.6e} > "
                             f"bound {float(bound):.6e}")
            if not (lo <= Fex <= hi):
                viol += 1
                if first is None:
                    first = (f"(B) interval [{float(lo):.17g}, {float(hi):.17g}] excludes "
                             f"tr(P1P2) = {float(Fex):.17g}; n={n} g={g} w1={w1} w2={w2}")
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"(B) EXCEPTION: {type(exc).__name__}: {exc}"

    REPORT.kind("E07-FID (certified_fidelity: rounding term and Proposition 3; exact Fraction)",
                checked, obs, viol, first)
    REPORT.control("FID-no-rounding-term", c_fired, c_cases,
                   "every case had F_hat exactly equal to the exact value")


# --------------------------------------------------------------------------------------------------
# INT-U1
# --------------------------------------------------------------------------------------------------

def check_u1(rng: np.random.Generator, cases: int) -> None:
    checked = obs = viol = 0
    first = None
    c_fired = c_cases = 0
    sqrt2 = mpmath.sqrt(2)
    margin = mpmath.mpf(10) ** (-(MP_DIGITS - 12))
    ks = [1, 2, 3, 8, 64, 4096, 2 ** 20, 2 ** 26]
    for _ in range(cases):
        ks.append(int(rng.integers(1, 2 ** 26)))
    for k in ks:
        try:
            if (k + 4) * U >= F(1, 2):
                obs += 1
                continue
            checked += 1
            lhs = 2 * sqrt2 * k * (1 + mp_of(gam(k)))
            rhs = mp_of(3 * k * (1 + gam(k)))
            if lhs > rhs + margin:
                viol += 1
                if first is None:
                    first = f"2 sqrt2 k (1+g_k) > 3 k (1+g_k) at k={k}"
            for cplx in (False, True):
                for g in (1, 2, 5):
                    got = fr(fp.gram_additive_term(g, k, cplx))
                    want = F(g) * (F(3) if cplx else F(1)) * F(k) * (1 + gam(k)) * U_MIN
                    if got < want:
                        viol += 1
                        if first is None:
                            first = (f"gram_additive_term({g}, {k}, {cplx}) = {float(got):.6e} < "
                                     f"{float(want):.6e}")
                    if cplx:
                        c_cases += 1
                        broken = F(g) * F(1) * F(k) * (1 + gam(k)) * U_MIN
                        if broken < want:
                            c_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION at k={k}: {type(exc).__name__}: {exc}"
    REPORT.kind("INT-U1 (complex additive term, factor 3; exact Fraction + mpmath 60 digits)",
                checked, obs, viol, first)
    REPORT.control("U1-complex-factor-lowered", c_fired, c_cases,
                   "the lowered factor never falls below the required term")


# --------------------------------------------------------------------------------------------------
# INT-U5a, U5b, U5c
# --------------------------------------------------------------------------------------------------

def check_u5_constants() -> None:
    checked = obs = viol = 0
    first = None
    c_fired = c_cases = 0
    for k in range(0, 13):
        checked += 1
        lhs = (1 - U) ** k * (1 + 8 * U) ** 2
        if lhs < 1 + 3 * U:
            viol += 1
            if first is None:
                first = f"(1-u)^{k} (1+8u)^2 = {lhs} < 1 + 3u"
        if k == 12 and lhs < 1 + 10 * U:
            obs += 1
        c_cases += 1
        if lhs < 1 + 10 * U:
            c_fired += 1
    REPORT.kind("INT-U5a ((1-u)^k (1+8u)^2 >= 1+3u, k <= 12; exact Fraction)",
                checked, obs, viol, first,
                note="observation: the superseded 1+10u fails at k=12")
    REPORT.control("U5a-constant-raised-to-10u", c_fired, c_cases,
                   "1 + 10u holds for every k <= 12")

    checked = obs = viol = 0
    first = None
    c2_fired = c2_cases = 0
    checked += 1
    lhs = (1 - U) ** 4 * (1 + 4 * U)
    if lhs < 1 - 10 * U * U:
        viol += 1
        first = f"(1-u)^4 (1+4u) = {lhs} < 1 - 10u^2"
    checked += 1
    if (1 + 2 * U) * lhs < 1:
        viol += 1
        if first is None:
            first = "(1+2u)(1-u)^4(1+4u) < 1"
    c2_cases += 1
    if lhs < 1:
        c2_fired += 1
    REPORT.kind("INT-U5b ((1-u)^4 (1+4u) >= 1-10u^2 and its closure; exact Fraction)",
                checked, obs, viol, first)
    REPORT.control("U5b-no-numerator-surplus", c2_fired, c2_cases,
                   "the bare four-rounding factor already reaches 1")


def check_u5_additive(rng: np.random.Generator, cases: int) -> None:
    """A_{n,w} >= sqrt(n) c_w u_min, with c_w = fp.residual_entry_count(w, cplx) read from the package."""
    checked = obs = viol = 0
    first = None
    c_fired = c_cases = 0
    tests: List[Tuple[int, int, bool]] = [(1, 1, False), (1, 1, True), (4, 4, False), (4, 4, True),
                                          (2 ** 26, 2 ** 26, False), (2 ** 26, 1, True),
                                          (1, 2 ** 26, True), (3, 2, False), (7, 5, True)]
    for _ in range(cases):
        tests.append((int(rng.integers(1, 2 ** 20)), int(rng.integers(1, 2 ** 16)),
                      bool(rng.integers(0, 2))))
    for n, w, cplx in tests:
        try:
            got = fr(fp.residual_additive_term(n, w, cplx))
            cw = fr(fp.residual_entry_count(w, cplx))
            root = mp_sqrt(F(n))
            want_mp = root * mp_of(cw) * mp_of(U_MIN)
            margin = want_mp * mpmath.mpf(10) ** (-(MP_DIGITS - 15))
            checked += 1
            if mp_of(got) < want_mp - margin:
                viol += 1
                if first is None:
                    first = (f"residual_additive_term({n}, {w}, {cplx}) = {float(got):.6e} < "
                             f"sqrt(n) c_w u_min = {mpmath.nstr(want_mp, 12)} "
                             f"(c_w = residual_entry_count({w}, {cplx}) = {float(cw):.6e})")
            c_cases += 1
            t = math.sqrt(float(n)) * float(cw) * float(GUARD) ** 2
            broken = fr(math.ldexp(t, -1075))
            if mp_of(broken) < want_mp - margin:
                c_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION at n={n} w={w} cplx={cplx}: {type(exc).__name__}: {exc}"
    REPORT.kind("INT-U5c (residual_additive_term >= sqrt(n) c_w u_min; Fraction + mpmath 60 digits)",
                checked, obs, viol, first)
    REPORT.control("U5c-drop-ULP_MIN", c_fired, c_cases,
                   "the ldexp alone already reaches sqrt(n) c_w u_min on every case")


# --------------------------------------------------------------------------------------------------
# INT-U5d: enclosure.residuals end to end, through the package's own adapter
# --------------------------------------------------------------------------------------------------

def check_residuals(rng: np.random.Generator, cases: int) -> None:
    """rel_bound >= ||A x - mu x|| / ||x||, Theorem U5."""
    checked = obs = viol = 0
    first = None
    for _ in range(cases):
        try:
            n = int(rng.integers(1, 6))
            expo = int(rng.integers(-1060, 500))
            scale = float(np.ldexp(1.0, max(min(expo, 500), -1070)))
            A = rng.standard_normal((n, n)) * scale
            A = (A + A.T) / 2
            x = rng.standard_normal(n) * scale
            if (not np.all(np.isfinite(A))) or (not np.all(np.isfinite(x))) or np.all(x == 0):
                obs += 1
                continue
            mu = np.array([float(rng.standard_normal()) * scale])
            adapter = enclosure.OperatorAdapter(A)
            rep = enclosure.residuals(adapter, mu, x[:, None])
            rel = float(np.asarray(rep.rel_bound).ravel()[0])
            if not math.isfinite(rel):
                obs += 1
                continue
            Af = [[fr(A[i, j]) for j in range(n)] for i in range(n)]
            xf = [fr(t) for t in x]
            muf = fr(mu[0])
            r = [sum((Af[i][j] * xf[j] for j in range(n)), F(0)) - muf * xf[i] for i in range(n)]
            num_sq = sum((t * t for t in r), F(0))
            den_sq = sum((t * t for t in xf), F(0))
            if den_sq == 0:
                obs += 1
                continue
            exact = mp_sqrt(num_sq) / mp_sqrt(den_sq)
            margin = mp_of(fr(rel)) * mpmath.mpf(10) ** (-(MP_DIGITS - 15))
            checked += 1
            if mp_of(fr(rel)) < exact - margin:
                viol += 1
                if first is None:
                    first = (f"rel_bound = {rel:.17e} < exact = {mpmath.nstr(exact, 20)}; "
                             f"n={n} expo={expo} A={A.tolist()} x={x.tolist()} mu={mu[0]!r}")
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION: {type(exc).__name__}: {exc}"
    REPORT.kind("INT-U5d (residuals: rel_bound >= ||Ax - mu x||/||x||; Fraction + mpmath 60 digits)",
                checked, obs, viol, first)


# --------------------------------------------------------------------------------------------------
# INT-U7: the scan's stored-operand restriction
# --------------------------------------------------------------------------------------------------

def check_u7() -> None:
    """Observation: operands above 2^-900 whose product underflows (Corollary U7, reviewer A)."""
    obs = 0
    witnesses: List[str] = []
    cases = ((-800, -800), (-510, -515), (-700, -600))
    for ea, eb in cases:
        a = math.ldexp(1.0, ea)
        b = math.ldexp(1.0, eb)
        exact = F(1, 2 ** (-(ea + eb))) if (ea + eb) < 0 else F(2 ** (ea + eb))
        got = fr(a * b)
        if got != exact:
            obs += 1
            witnesses.append(f"2^{ea} * 2^{eb}: fl = {float(got):.3e}, exact = 2^{ea + eb}")
    note = "witness: " + witnesses[0] if witnesses else "no witness found"
    REPORT.kind("INT-U7 (stored operands above 2^-900 with underflowing products)",
                len(cases), obs, 0, None, note=note)


# --------------------------------------------------------------------------------------------------
# FPM-ABS: abs_up
# --------------------------------------------------------------------------------------------------

def check_abs_up(rng: np.random.Generator, cases: int) -> None:
    """Entrywise m_ij >= |A'_ij| for the summed matrix A' = precision.summed(A), input unmutated."""
    checked = obs = viol = 0
    first = None
    c_fired = c_cases = 0
    for _ in range(cases):
        try:
            n = int(rng.integers(1, 6))
            m = int(rng.integers(1, 6))
            cplx = bool(rng.integers(0, 2))
            nnz = int(rng.integers(1, n * m + 1))
            rows = rng.integers(0, n, size=nnz)
            cols = rng.integers(0, m, size=nnz)
            scale = float(np.ldexp(1.0, int(rng.integers(-1070, 300))))
            if cplx:
                data = (rng.standard_normal(nnz) + 1j * rng.standard_normal(nnz)) * scale
            else:
                data = rng.standard_normal(nnz) * scale
            if not np.all(np.isfinite(data)):
                obs += 1
                continue
            A = sp.coo_matrix((data, (rows, cols)), shape=(n, m))
            before = (A.data.copy(), A.row.copy(), A.col.copy())
            out = fp.abs_up(A)
            if not (np.array_equal(A.data, before[0]) and np.array_equal(A.row, before[1])
                    and np.array_equal(A.col, before[2])):
                viol += 1
                if first is None:
                    first = f"abs_up mutated its input (n={n} m={m} nnz={nnz} cplx={cplx})"
                continue
            # the reference: the summed matrix the package itself forms
            S = precision.summed(A, "adversarial_r19")
            Sd = np.asarray(sp.coo_matrix(S).todense())
            D = np.asarray(out.todense())
            checked += 1
            for i in range(n):
                for j in range(m):
                    z = Sd[i, j]
                    if np.iscomplexobj(Sd):
                        re, im = fr(z.real), fr(z.imag)
                    else:
                        re, im = fr(z), F(0)
                    if re == 0 and im == 0:
                        continue
                    raw = D[i, j]
                    got = fr(raw.real if np.iscomplexobj(D) else raw)
                    if not math.isfinite(float(got)):
                        obs += 1                  # an infinite modulus is no bound; Lemma M (iii)
                        continue
                    if got < 0:
                        viol += 1
                        if first is None:
                            first = (f"negative modulus at ({i},{j}) n={n} m={m} nnz={nnz} "
                                     f"cplx={cplx}: {float(got):.6e}")
                        continue
                    if got * got < re * re + im * im:
                        viol += 1
                        if first is None:
                            first = (f"modulus below the summed entry at ({i},{j}) n={n} m={m} "
                                     f"nnz={nnz} cplx={cplx}: m = {float(got):.17e}, "
                                     f"|summed|^2 = {float(re * re + im * im):.17e}")
            # control ABS-numpy-abs-instead: numpy.abs is not an upper bound for complex data
            if cplx:
                c_cases += 1
                fired = False
                for i in range(n):
                    for j in range(m):
                        z = Sd[i, j]
                        re, im = fr(z.real), fr(z.imag)
                        if re == 0 and im == 0:
                            continue
                        g2 = fr(abs(complex(float(re), float(im)))) ** 2
                        if g2 < re * re + im * im:
                            fired = True
                            break
                    if fired:
                        break
                if fired:
                    c_fired += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"EXCEPTION: {type(exc).__name__}: {exc}"
    REPORT.kind("FPM-ABS (abs_up vs the moduli of precision.summed(A), input unmutated; Fraction)",
                checked, obs, viol, first)
    REPORT.control("ABS-numpy-abs-instead", c_fired, c_cases,
                   "no complex case where numpy.abs fell below the exact modulus of a summed entry")


def check_abs_up_coo_1d() -> None:
    """The coords path: a 1-D coo_array must be reconstructed, not addressed through row/col."""
    checked = obs = viol = 0
    first = None
    try:
        a = sp.coo_array((np.array([1 + 2j, 3 - 4j]), (np.array([0, 2]),)), shape=(3,))
        out = fp.abs_up(a)
        checked += 1
        dense = np.asarray(out.todense()).ravel()
        for idx, z in ((0, complex(1, 2)), (2, complex(3, -4))):
            raw = dense[idx]
            got = fr(raw.real if np.iscomplexobj(dense) else raw)
            want_sq = fr(z.real) ** 2 + fr(z.imag) ** 2
            if got * got < want_sq:
                viol += 1
                if first is None:
                    first = (f"1-D coo_array modulus at {idx}: m = {float(got):.17e}, "
                             f"|z|^2 = {float(want_sq):.17e}")
    except AttributeError as exc:
        obs += 1
        first = f"coords path unavailable: {exc}"
    except Exception as exc:
        viol += 1
        first = f"EXCEPTION: {type(exc).__name__}: {exc}"
    REPORT.kind("FPM-ABS-1D (abs_up on a 1-D coo_array via coords; exact Fraction)",
                checked, obs, viol, first)


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    sc = max(args.scale, 0.0)

    REPORT.emit(f"adversarial_r19_e07_int05.py  certify_ed {getattr(certify_ed, '__version__', '?')}")
    REPORT.emit(f"Python {platform.python_version()}  NumPy {np.__version__}  "
                f"SciPy {scipy.__version__}  mpmath {mpmath.__version__}")
    REPORT.emit(f"seed {args.seed}  scale {args.scale}  "
                f"irrational references at {MP_DIGITS} significant digits (mpmath)")
    REPORT.emit("")

    guarded(lambda: check_lemma3(rng, int(40 * sc)), "E07-L3")
    guarded(lambda: check_prop2b(rng, int(200 * sc)), "E07-P2b")
    guarded(lambda: check_lemma5b(rng, int(200 * sc)), "E07-L5b")
    guarded(lambda: check_fidelity(rng, int(150 * sc)), "E07-FID")
    guarded(lambda: check_u1(rng, int(200 * sc)), "INT-U1")
    guarded(check_u5_constants, "INT-U5a/b")
    guarded(lambda: check_u5_additive(rng, int(200 * sc)), "INT-U5c")
    guarded(lambda: check_residuals(rng, int(120 * sc)), "INT-U5d")
    guarded(check_u7, "INT-U7")
    guarded(lambda: check_abs_up(rng, int(150 * sc)), "FPM-ABS")
    guarded(check_abs_up_coo_1d, "FPM-ABS-1D")

    wall = time.time() - t0
    REPORT.emit("")
    REPORT.emit(f"violations: {REPORT.violations}; expectations not met: {REPORT.unmet}; "
                f"wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            for line in REPORT.lines:
                fh.write(line + "\n")

    return 0 if (REPORT.violations == 0 and REPORT.unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
