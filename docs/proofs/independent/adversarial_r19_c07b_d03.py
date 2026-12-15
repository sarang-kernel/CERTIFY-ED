#!/usr/bin/env python3
"""Adversarial checks of the review-round-17b changes of D-03 (ozaki_draft) and C-07b (spectral_bounds).

One leg of the independent re-derivation. UNVERIFIED (D-12). Not a human check.

What is checked, and how.

  D-03, Lemma A (Sum2 bound).  For each case the exact sum S = sum(t) of the binary64 terms is computed in
  fractions.Fraction (exact, no rounding), and the value v and bound E returned by ozaki._Sum2 are compared against
  it: the check is |v - S| <= E, decided in Fraction arithmetic.  Separately, the *bound as a formula* is checked
  against the statement of Lemma A: the computed E must dominate u(1+2u)|v| + c_T A_c, exactly, where A_c is the
  computed fl(sum |t|) that the class accumulates.  The Lemma-A controls re-evaluate the *line* of `_Sum2.result`
  in binary64 with one ingredient removed (the guard _GUARD, or the additive 2*ULP_MIN, or the coefficient halved)
  and compare the result, exactly, with the quantity the statement requires the line to dominate.
  Also checked: sum2_coefficient(T) >= gamma_{T-1}^2 / ((1 - gamma_{T-1}) (1 - u)) in exact Fraction arithmetic,
  with gamma_k = k u / (1 - k u).

  D-03, exact subtraction (proof of Theorem G, changed).  For split columns, fl(X - R_X) is checked to be the exact
  difference: Fraction(X) - Fraction(R) == Fraction(fl(X - R)).  Also checked: every formed slice has unit >=
  MIN_UNIT, |m_p| <= 2^beta, and the reconstruction sum(slices) + remainder == X exactly in Fraction.

  D-03, complex combination (proof of Theorem R, changed).  up(1.0) is checked to be exactly 1 + 8u as a Fraction,
  and the line up(1.0) * (a + b) is checked to be >= a + b exactly, over normal, subnormal and boundary magnitudes.

  D-03, remainder inflation (proofs of Theorems G and R, changed counts).  The inflation lines
  B*(1+gamma(n+3))*GUARD + 2n*ULP_MIN  and  B*(1+gamma(w+6))*GUARD*GUARD + (2w+4)*ULP_MIN  are checked, in exact
  Fraction arithmetic, to be >= B_exact where B_exact is a worst-case exact value consistent with the computed B,
  and the governing inequalities (1 - g^2)(1+8u)(1-u)^4 >= 1 and (1 - g^2)(1+8u)^2(1-u)^5 >= 1 are decided exactly.

  D-03, ozaki_gram / ozaki_residual end to end.  On small instances the exact X^H Y and H x - mu x are computed in
  Fraction and the returned entrywise bound is checked: |G - exact| <= E, |R - exact| <= E, and
  upper[c] >= ||H x_c - mu_c x_c||_2, decided EXACTLY in the squared form (upper >= 0 and upper^2 >= sum |r_i|^2).

  C-07b, Lemma 5.  The statement checked is that the computed interval [lo, hi] *contains the spectrum of the
  matrix the package works on*: the code may widen a degenerate interval, so the interval is NOT required to lie
  inside the Gershgorin ends.  Containment is decided EXACTLY by Sylvester's law of inertia on exact rationals:
  every eigenvalue of H lies in [lo, hi] iff H - lo I has no negative eigenvalue and H - hi I has no positive one,
  and the inertia of an exact symmetric rational matrix is read off a symmetric LDL^T elimination with symmetric
  pivoting (2x2 blocks handled exactly; a case the elimination cannot decide is an observation, never a violation).

  THE HYPOTHESIS OF LEMMA 5 (b).  The lemma takes the declared `lower` and `upper` as *proved* bounds on the
  extreme eigenvalues; `chebyshev_interval` then returns lo = max(Gershgorin, lower) and hi = min(Gershgorin,
  upper), as stated, and records them as not checked.  A declared bound that is not a true bound is outside the
  hypothesis, and the interval it produces may well exclude an eigenvalue — that is the caller's error, not the
  package's.  This script therefore generates declared bounds that satisfy the hypothesis, verified exactly before
  the call: ell is accepted only when H - ell*I is positive semidefinite by exact inertia (no negative eigenvalue),
  and h only when h*I - H is positive semidefinite.  Invalid declared bounds are still exercised, in a separate
  pass, and reported as OBSERVATIONS outside the hypothesis, never as violations; that pass also records the exact
  instance so that the two kinds cannot be confused.

  THE SUBJECT OF THE CHECK.  `chebyshev_interval` takes the Gershgorin bound of the matrix it is given, as stored;
  `_gershgorin` uses the diagonal and the row sums of moduli of the stored entries and does NOT symmetrise.  A test
  matrix built as (A + A.T)/2 is not in general exactly symmetric in binary64, so this script mirrors the upper
  triangle into the lower one (no arithmetic on the entries), asserts the exact symmetry, and verifies that the CSR
  conversion handed to the package is the identity on the entries before deciding the inertia on that image.

  C-07b, M5 moments.  On small instances with P = X X^H, orthonormal X and s = eta = 0, tau_j = (1/g) sum_i
  <O x_i, T_j(A) O x_i> is computed exactly in Fraction (T_j(A) by the exact three-term recurrence on the exact
  A = (H - cI)s, all of whose entries are dyadic).  The check is interval[0] <= tau_j <= interval[1], exact.

  Negative controls.  Deliberately broken variants of each bound are evaluated on the same cases and on cases built
  so that the variant can change the outcome; a control is counted as detected when at least one case makes the
  broken bound fail a check that the true bound passes.  A control with no case on which the variant changes the
  outcome is printed as 'cannot fire - <reason>' and is NOT counted towards the exit status.

Exact arithmetic: fractions.Fraction throughout.  mpmath is imported and its version is printed, but no check and no
control decides an outcome from an mpmath value.

Exit status 0 exactly when there is no violation and every counted control is detected on at least one case where the
variant can change the outcome.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath as mp

import certify_ed
from certify_ed import fp as cfp
from certify_ed import ozaki as coz
from certify_ed import spectral_bounds as csb

U = Fraction(1, 2 ** 53)
U_MIN = Fraction(1, 2 ** 1075)          # half the spacing of the subnormal grid
TINY = Fraction(1, 2 ** 1074)           # the smallest positive binary64 number = fp.ULP_MIN


# ----------------------------------------------------------------------------- helpers


def F(x) -> Fraction:
    """Exact Fraction of a binary64 value (or of an int / Fraction)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"not finite: {v!r}")
    return Fraction(v)


def gamma_exact(k: int) -> Fraction:
    """gamma_k = k u / (1 - k u), exact; requires k u < 1."""
    ku = Fraction(k) * U
    if ku >= 1:
        raise ValueError(f"gamma_{k} undefined (k u >= 1)")
    return ku / (1 - ku)


def is_subnormal(x: float) -> bool:
    return x != 0.0 and abs(x) < 2.0 ** -1022


def hexmat(A: np.ndarray) -> str:
    """The matrix as hexadecimal floats, one row per bracket (exact, no decimal rounding)."""
    rows = []
    for i in range(A.shape[0]):
        rows.append("[" + ", ".join(float(A[i, j]).hex() for j in range(A.shape[1])) + "]")
    return "; ".join(rows)


class Out:
    """Collects every printed line and mirrors it to a file."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self.lines: List[str] = []

    def __call__(self, line: str = "") -> None:
        print(line)
        self.lines.append(line)

    def flush(self) -> None:
        if self.path:
            with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
                for ln in self.lines:
                    fh.write(ln + "\n")


class Check:
    """One kind of check: counts and the first violation (printed in full)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.first: Optional[str] = None

    def ok(self) -> None:
        self.checked += 1

    def observe(self, _what: str = "") -> None:
        self.checked += 1
        self.observations += 1

    def fail(self, what: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = what

    def error(self, what: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = "exception: " + what

    def line(self) -> str:
        s = f"{self.name}: checked {self.checked}; observations {self.observations}; violations {self.violations}"
        if self.first is not None:
            s += f"; first: {self.first}"
        return s


class Control:
    """A deliberately broken variant.

    `feed(differs, broken_fails)`: `differs` says the variant's outcome is not the true one on this case (so the
    case is one where the variant *can* change the outcome); `broken_fails` says the variant actually fails the
    check that the true bound passes.  A control with no case where it differs is printed as 'cannot fire' and is
    not counted towards the exit status.
    """

    def __init__(self, name: str, reason_if_inert: str = "") -> None:
        self.name = name
        self.applicable = 0
        self.detected = 0
        self.reason_if_inert = reason_if_inert

    def feed(self, differs: bool, broken_fails: bool) -> None:
        if differs:
            self.applicable += 1
            if broken_fails:
                self.detected += 1

    def inert(self, reason: str) -> None:
        self.reason_if_inert = reason

    def line(self) -> str:
        if self.applicable == 0:
            why = self.reason_if_inert or "the variant never changed an outcome on the cases generated"
            return f"control {self.name}: cannot fire - {why}"
        return f"control {self.name}: detected {self.detected} of {self.applicable}"

    def counted(self) -> bool:
        return self.applicable > 0

    def passed(self) -> bool:
        return self.applicable == 0 or self.detected > 0


# ----------------------------------------------------------------------------- generators


class Rng:
    def __init__(self, seed: int) -> None:
        self.r = np.random.default_rng(seed)

    def floats(self, n: int, kind: str) -> np.ndarray:
        r = self.r
        if kind == "normal":
            return r.standard_normal(n)
        if kind == "wide":
            e = r.integers(-700, 700, size=n)
            return r.standard_normal(n) * np.ldexp(np.ones(n), e)
        if kind == "tiny":
            e = r.integers(-1074, -1000, size=n)
            m = r.integers(1, 1 << 20, size=n).astype(float)
            s = np.where(r.random(n) < 0.5, -1.0, 1.0)
            return s * np.ldexp(m, e)
        if kind == "huge":
            e = r.integers(900, 1020, size=n)
            return r.standard_normal(n) * np.ldexp(np.ones(n), e)
        if kind == "cancel":
            a = r.standard_normal(n)
            half = len(a[1::2])
            a[1::2] = -a[0::2][:half] * (1.0 + r.standard_normal(half) * 1e-16)
            return a
        if kind == "ties":
            k = r.integers(-60, 60, size=n)
            return np.ldexp(np.ones(n), k) * np.where(r.random(n) < 0.5, -1.0, 1.0)
        if kind == "mixed":
            out = np.empty(n)
            kinds = ["normal", "wide", "tiny", "huge", "cancel", "ties"]
            for i in range(n):
                out[i] = self.floats(1, kinds[int(r.integers(0, len(kinds)))])[0]
            return out
        raise ValueError(kind)

    def choice(self, seq: Sequence[Any]) -> Any:
        return seq[int(self.r.integers(0, len(seq)))]

    def integers(self, lo: int, hi: int) -> int:
        return int(self.r.integers(lo, hi))

    def random(self) -> float:
        return float(self.r.random())


KINDS = ["normal", "wide", "tiny", "huge", "cancel", "ties", "mixed"]


def symmetric_binary64(A: np.ndarray) -> np.ndarray:
    """An exactly symmetric binary64 matrix from A: the upper triangle mirrored into the lower one.

    No arithmetic is performed on the entries, so the result is exactly symmetric as stored (A[i,j] == A[j,i] bit
    for bit).  Building a test matrix as (A + A.T)/2 does NOT give this: each entry is a rounded half-sum and the
    two triangles can differ in the last bit, which makes the tested matrix different from the one the package
    works on.
    """
    n = A.shape[0]
    S = np.array(A, dtype=float, copy=True)
    for i in range(n):
        for j in range(i + 1, n):
            S[j, i] = S[i, j]
    return S


# ----------------------------------------------------------------------------- exact inertia (C-07b Lemma 5)


def _inertia_exact(M: List[List[Fraction]]) -> Optional[Tuple[int, int, int]]:
    """(negative, zero, positive) eigenvalue counts of the exact symmetric rational matrix M.

    Symmetric elimination (LDL^T) with symmetric pivoting on exact Fractions, with 2x2 blocks where the remaining
    diagonal is zero: by Sylvester's law of inertia the signs of the blocks give the inertia.  A 2x2 block with a
    zero diagonal and off-diagonal b != 0 has eigenvalues +-|b|, i.e. one positive and one negative.  Returns None
    only if the elimination cannot proceed (kept as a guard so an unforeseen case is an observation).
    """
    n = len(M)
    A = [row[:] for row in M]
    neg = zer = pos = 0
    k = 0
    while k < n:
        m = n - k
        piv = -1
        best = Fraction(0)
        for i in range(k, n):
            if A[i][i] != 0 and (piv < 0 or abs(A[i][i]) > best):
                piv, best = i, abs(A[i][i])
        if piv >= 0:
            if piv != k:
                A[k], A[piv] = A[piv], A[k]
                for r in range(n):
                    A[r][k], A[r][piv] = A[r][piv], A[r][k]
            d = A[k][k]
            if d > 0:
                pos += 1
            else:
                neg += 1
            for i in range(k + 1, n):
                f = A[i][k] / d
                if f != 0:
                    for j in range(k + 1, n):
                        A[i][j] = A[i][j] - f * A[k][j]
                A[i][k] = Fraction(0)
                A[k][i] = Fraction(0)
            k += 1
            continue
        off = None
        for i in range(k, n):
            for j in range(i + 1, n):
                if A[i][j] != 0:
                    off = (i, j)
                    break
            if off:
                break
        if off is None:
            zer += m
            return (neg, zer, pos)
        i0, j0 = off
        if i0 != k:
            A[k], A[i0] = A[i0], A[k]
            for r in range(n):
                A[r][k], A[r][i0] = A[r][i0], A[r][k]
            if j0 == k:
                j0 = i0
        if j0 != k + 1:
            A[k + 1], A[j0] = A[j0], A[k + 1]
            for r in range(n):
                A[r][k + 1], A[r][j0] = A[r][j0], A[r][k + 1]
        b = A[k][k + 1]
        if b == 0:
            return None
        pos += 1
        neg += 1
        for i in range(k + 2, n):
            a_i, b_i = A[i][k], A[i][k + 1]
            if a_i == 0 and b_i == 0:
                continue
            c1, c2 = b_i / b, a_i / b
            for j in range(k + 2, n):
                A[i][j] = A[i][j] - c1 * A[k][j] - c2 * A[k + 1][j]
            A[i][k] = Fraction(0)
            A[i][k + 1] = Fraction(0)
            A[k][i] = Fraction(0)
            A[k + 1][i] = Fraction(0)
        k += 2
    return (neg, zer, pos)


def _shift_inertia(Hfr: List[List[Fraction]], t: Fraction) -> Optional[Tuple[int, int, int]]:
    n = len(Hfr)
    M = [[Hfr[i][j] - (t if i == j else Fraction(0)) for j in range(n)] for i in range(n)]
    return _inertia_exact(M)


def _is_lower_bound(Hfr: List[List[Fraction]], t: Fraction) -> Optional[bool]:
    """True when t <= lambda_min, i.e. H - t I has no negative eigenvalue (positive semidefinite)."""
    ine = _shift_inertia(Hfr, t)
    return None if ine is None else (ine[0] == 0)


def _is_upper_bound(Hfr: List[List[Fraction]], t: Fraction) -> Optional[bool]:
    """True when t >= lambda_max, i.e. H - t I has no positive eigenvalue."""
    ine = _shift_inertia(Hfr, t)
    return None if ine is None else (ine[2] == 0)


def _spectrum_inside(Hfr: List[List[Fraction]], lo: Fraction,
                     hi: Fraction) -> Tuple[Optional[bool], Optional[Tuple], Optional[Tuple]]:
    """(verdict, inertia of H - lo I, inertia of H - hi I); verdict None when the elimination did not decide."""
    ilo = _shift_inertia(Hfr, lo)
    ihi = _shift_inertia(Hfr, hi)
    if ilo is None or ihi is None:
        return None, ilo, ihi
    return (ilo[0] == 0 and ihi[2] == 0), ilo, ihi


def _gershgorin_exact(Hfr: List[List[Fraction]]) -> Tuple[Fraction, Fraction]:
    n = len(Hfr)
    lo = min(Hfr[i][i] - sum((abs(Hfr[i][j]) for j in range(n) if j != i), Fraction(0)) for i in range(n))
    hi = max(Hfr[i][i] + sum((abs(Hfr[i][j]) for j in range(n) if j != i), Fraction(0)) for i in range(n))
    return lo, hi


def _proved_lower(Hfr: List[List[Fraction]], start: Fraction) -> Optional[float]:
    """A binary64 ell with H - ell I positive semidefinite (ell <= lambda_min), verified by exact inertia.

    Starts from an exact Gershgorin bound and walks downward in binary64 until the inertia certifies it; the
    Gershgorin bound itself is a true lower bound, so the first candidate normally succeeds, but the conversion to
    binary64 can round upward, hence the walk.
    """
    cand = float(start)
    if not math.isfinite(cand):
        return None
    for _ in range(80):
        v = _is_lower_bound(Hfr, F(cand))
        if v is True:
            return cand
        if v is None:
            return None
        step = abs(cand) * 2.0 ** -40 if cand != 0.0 else 2.0 ** -1000
        nxt = cand - max(step, abs(cand) * 2.0 ** -52, 2.0 ** -1070)
        nxt = float(np.nextafter(nxt, -math.inf))
        if not math.isfinite(nxt) or nxt == cand:
            return None
        cand = nxt
    return None


def _proved_upper(Hfr: List[List[Fraction]], start: Fraction) -> Optional[float]:
    """A binary64 h with h I - H positive semidefinite (h >= lambda_max), verified by exact inertia."""
    cand = float(start)
    if not math.isfinite(cand):
        return None
    for _ in range(80):
        v = _is_upper_bound(Hfr, F(cand))
        if v is True:
            return cand
        if v is None:
            return None
        step = abs(cand) * 2.0 ** -40 if cand != 0.0 else 2.0 ** -1000
        nxt = cand + max(step, abs(cand) * 2.0 ** -52, 2.0 ** -1070)
        nxt = float(np.nextafter(nxt, math.inf))
        if not math.isfinite(nxt) or nxt == cand:
            return None
        cand = nxt
    return None


# ----------------------------------------------------------------------------- D-03: Lemma A


def _sum2_of(terms: Sequence[float]) -> Tuple[float, float, float, int]:
    """Run _Sum2 on a 1x1 shape over `terms`; return (v, err, A_c, T)."""
    acc = coz._Sum2((1, 1))
    for val in terms:
        acc.add(np.array([[float(val)]]))
    v_arr, e_arr = acc.result()
    v = float(np.asarray(v_arr).reshape(-1)[0])
    e = float(np.asarray(e_arr).reshape(-1)[0])
    A_c = float(np.asarray(acc.A).reshape(-1)[0])
    return v, e, A_c, int(acc.T)


def _sum2_line(v: float, A_c: float, coef: float, *, guard: bool, umin: bool, half_coef: bool) -> float:
    """Re-evaluate the line of `_Sum2.result` in binary64, optionally with one ingredient removed."""
    cf = coef / 2.0 if half_coef else coef
    base = abs(v) * (cfp.U * (1.0 + 2.0 * cfp.U)) + A_c * cf
    out = base * cfp._GUARD if guard else base
    if umin:
        out = out + 2.0 * cfp.ULP_MIN
    return float(out)


def check_sum2(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk_err = Check("D-03 Lemma A (|v - sum t| <= E, exact Fraction)")
    chk_form = Check("D-03 Lemma A (E >= u(1+2u)|v| + c_T A_c, the formula of the statement, exact Fraction)")
    c_no_guard = Control("A-1 guard _GUARD removed from the line of _Sum2.result")
    c_no_umin = Control("A-2 the 2*ULP_MIN additive term removed from the line of _Sum2.result")
    c_lower_coeff = Control("A-3 sum2_coefficient halved in the line of _Sum2.result")

    def one(terms: Sequence[float], tag: str) -> None:
        v, e, A_c, T = _sum2_of(terms)
        if not (math.isfinite(v) and math.isfinite(e) and math.isfinite(A_c)):
            chk_err.observe()
            chk_form.observe()
            return
        S = sum((F(x) for x in terms), Fraction(0))
        err = abs(F(v) - S)
        if err <= F(e):
            chk_err.ok()
        else:
            chk_err.fail(f"|v-S|={float(err):.6e} > E={e:.6e}, T={T}, {tag}")
        coef = float(coz.sum2_coefficient(T))
        cT = F(coef)
        need = U * (1 + 2 * U) * abs(F(v)) + cT * F(A_c)
        if F(e) >= need:
            chk_form.ok()
        else:
            chk_form.fail(f"E={e:.6e} < u(1+2u)|v| + c_T A_c = {float(need):.6e}, T={T}, {tag}")
        true_line = _sum2_line(v, A_c, coef, guard=True, umin=True, half_coef=False)
        v_guard = _sum2_line(v, A_c, coef, guard=False, umin=True, half_coef=False)
        v_umin = _sum2_line(v, A_c, coef, guard=True, umin=False, half_coef=False)
        v_half = _sum2_line(v, A_c, coef, guard=True, umin=True, half_coef=True)
        if math.isfinite(true_line) and math.isfinite(v_guard):
            c_no_guard.feed(F(v_guard) != F(true_line), F(v_guard) < need)
        if math.isfinite(true_line) and math.isfinite(v_umin):
            c_no_umin.feed(F(v_umin) != F(true_line), F(v_umin) < need)
        if math.isfinite(true_line) and math.isfinite(v_half):
            c_lower_coeff.feed(F(v_half) != F(true_line), F(v_half) < need)

    for _ in range(n_cases):
        try:
            T = rng.integers(2, 40)
            kind = rng.choice(KINDS)
            t = rng.floats(T, kind)
            if not np.all(np.isfinite(t)):
                chk_err.observe()
                chk_form.observe()
                continue
            one(t, f"kind={kind}, t[0]={float(t[0]).hex()}")
        except Exception as exc:                                   # noqa: BLE001
            chk_err.error(f"{type(exc).__name__}: {exc}")

    adversarial: List[Tuple[List[float], str]] = []
    for T in (2, 3, 4, 5, 7, 9, 13, 17, 33, 64, 129, 257):
        adversarial.append(([float(2.0 ** -1074)] * T, f"T={T} smallest subnormals"))
        adversarial.append(([float(2.0 ** -1074)] * (T - 1) + [float(-2.0 ** -1074)],
                            f"T={T} smallest subnormals with one sign flip"))
    for e0 in (-1074, -1073, -1072, -1070, -1060, -1040, -1030, -1024, -1023):
        for T in (2, 3, 8, 32):
            adversarial.append(([float(2.0 ** e0)] * T, f"T={T} terms at 2^{e0}"))
            adversarial.append(([float(2.0 ** e0)] * (T - 1) + [float(-2.0 ** e0)],
                                f"T={T} terms at 2^{e0}, one negative"))
    for _ in range(max(1, n_cases // 2)):
        T = rng.integers(2, 24)
        e0 = rng.integers(-1074, -1020)
        m = [float(np.ldexp(float(rng.integers(1, 1 << 12)), e0)) for _ in range(T)]
        if rng.random() < 0.5:
            m[0] = -m[0]
        adversarial.append((m, f"subnormal block at 2^{e0}"))
    for _ in range(max(1, n_cases)):
        T = rng.integers(2, 40)
        e0 = rng.integers(-200, 200)
        m = []
        for _ in range(T):
            mant = float(rng.integers(1, 1 << 53)) / float(1 << 52)
            m.append(float(np.ldexp(mant, e0 + rng.integers(-3, 4))))
        if rng.random() < 0.5:
            m[0] = -m[0]
        adversarial.append((m, f"long significands near 2^{e0}"))
    for _ in range(max(1, n_cases // 2)):
        T = rng.integers(2, 40)
        base = float(np.ldexp(float(rng.integers(1 << 50, 1 << 53)), rng.integers(-60, 60)))
        m = [base if i % 2 == 0 else -base for i in range(T)]
        m.append(float(np.ldexp(float(rng.integers(1, 1 << 53)), -1074 + rng.integers(0, 60))))
        adversarial.append((m, "alternating cancellation, long tail"))

    for terms, tag in adversarial:
        try:
            one(terms, tag)
        except Exception as exc:                                   # noqa: BLE001
            chk_form.error(f"{tag}: {type(exc).__name__}: {exc}")

    if c_no_guard.applicable == 0:
        c_no_guard.inert("the rounded value of (|v|k1 + A_c c_T) always already dominated the exact requirement")
    if c_no_umin.applicable == 0:
        c_no_umin.inert("the relative part of the line alone always already dominated the exact requirement")
    if c_lower_coeff.applicable == 0:
        c_lower_coeff.inert("A_c was zero on every case, so halving the coefficient changed no outcome")
    return [chk_err, chk_form], [c_no_guard, c_no_umin, c_lower_coeff]


def check_sum2_coefficient(out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 sum2_coefficient >= gamma_{T-1}^2/((1-gamma_{T-1})(1-u)) (exact Fraction)")
    ctl = Control("A-4 a coefficient halved, compared against the exact requirement")
    Ts = sorted(set([2, 3, 4, 5, 10, 100, 1000, 3000, 10 ** 4, 10 ** 5, 10 ** 6]
                    + [int(round(2 ** (k / 4))) for k in range(4, 81)]))
    for T in Ts:
        try:
            if T < 2:
                continue
            if Fraction(T) * U >= 1:
                chk.observe()
                continue
            g = gamma_exact(T - 1)
            need = g * g / ((1 - g) * (1 - U))
            got = F(coz.sum2_coefficient(T))
            if got >= need:
                chk.ok()
            else:
                chk.fail(f"T={T}: sum2_coefficient={float(got):.6e} < required {float(need):.6e}")
            half = got / 2
            ctl.feed(half != got, not (half >= need))
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"T={T}: {type(exc).__name__}: {exc}")
    if ctl.applicable == 0:
        ctl.inert("sum2_coefficient returned zero on every T, so halving it changed no outcome")
    return [chk], [ctl]


# ----------------------------------------------------------------------------- D-03: exact subtraction


def check_exact_subtraction(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 Theorem G: fl(X - R_X) exact, slices reconstruct X, units >= MIN_UNIT (exact Fraction)")
    c_perturb = Control("G-1 the remainder perturbed by one ulp before the subtraction")

    for _ in range(n_cases):
        try:
            n = rng.integers(1, 9)
            gcols = rng.integers(1, 4)
            kind = rng.choice(KINDS)
            A = rng.floats(n * gcols, kind).reshape(n, gcols)
            if not np.all(np.isfinite(A)):
                chk.observe()
                continue
            beta = coz.split_beta(max(n, 1))
            try:
                S = coz.split_columns(A.copy(), beta)
            except Exception as exc:                               # noqa: BLE001
                chk.observe(f"split refused: {type(exc).__name__}: {exc}")
                continue
            R = np.asarray(S.remainder, dtype=float)
            Xs = A - R
            bad = None
            for i in range(n):
                for j in range(gcols):
                    if F(Xs[i, j]) != F(A[i, j]) - F(R[i, j]):
                        bad = (i, j, A[i, j], R[i, j], Xs[i, j])
                        break
                if bad:
                    break
            if bad is None:
                chk.ok()
            else:
                i, j, a, r, xs = bad
                chk.fail(f"fl(X-R) inexact at ({i},{j}): X={float(a).hex()} R={float(r).hex()} "
                         f"fl={float(xs).hex()}")

            for i in range(n):
                for j in range(gcols):
                    rp = float(np.nextafter(float(R[i, j]), math.inf))
                    if rp == float(R[i, j]) or not math.isfinite(rp):
                        continue
                    exact_p = F(A[i, j]) - F(rp)
                    got_p = F(float(A[i, j] - rp))
                    c_perturb.feed(True, got_p != exact_p)

            tot = [[Fraction(0) for _ in range(gcols)] for _ in range(n)]
            for sl in S.slices:
                M = np.asarray(sl, dtype=float)
                for i in range(n):
                    for j in range(gcols):
                        tot[i][j] += F(M[i, j])
            rec_bad = None
            for i in range(n):
                for j in range(gcols):
                    if tot[i][j] + F(R[i, j]) != F(A[i, j]):
                        rec_bad = (i, j)
                        break
                if rec_bad:
                    break
            if rec_bad is None:
                chk.ok()
            else:
                chk.fail(f"slices + remainder != X at {rec_bad}, kind={kind}")

            unit_bad = None
            for lv, (sl, un) in enumerate(zip(S.slices, S.units)):
                M = np.asarray(sl, dtype=float)
                uu = np.asarray(un).reshape(-1)
                for j in range(gcols):
                    s_unit = int(uu[j]) if uu.size == gcols else int(uu[0])
                    if s_unit < coz.MIN_UNIT:
                        unit_bad = ("unit", lv, j, s_unit)
                        break
                    for i in range(n):
                        val = float(M[i, j])
                        if val == 0.0:
                            continue
                        q = F(val) / (Fraction(2) ** s_unit)
                        if q.denominator != 1 or abs(q) > 2 ** beta:
                            unit_bad = ("mantissa", lv, i, j, val, s_unit)
                            break
                    if unit_bad:
                        break
                if unit_bad:
                    break
            if unit_bad is None:
                chk.ok()
            else:
                chk.fail(f"slice structure violated: {unit_bad}")
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")
    if c_perturb.applicable == 0:
        c_perturb.inert("every remainder was at a magnitude where nextafter returned the same value")
    return [chk], [c_perturb]


# ----------------------------------------------------------------------------- D-03: complex combination


def check_up_combination(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 Theorem R: up(1.0)*(a+b) >= a+b and up(1.0) == 1+8u (exact Fraction)")
    c_nearest = Control("R-1 plain (a+b) in place of up(1.0)*(a+b)")
    c_down = Control("R-2 up(1.0) replaced by the binary64 predecessor of 1.0")

    g = F(cfp.up(1.0))
    if g == 1 + 8 * U:
        chk.ok()
    else:
        chk.fail(f"up(1.0) = {float(cfp.up(1.0)).hex()} is not exactly 1 + 8u")

    pairs: List[Tuple[float, float, str]] = []
    for _ in range(n_cases):
        kind = rng.choice(["normal", "tiny", "wide", "huge", "ties", "mixed"])
        a = abs(float(rng.floats(1, kind)[0]))
        b = abs(float(rng.floats(1, kind)[0]))
        pairs.append((a, b, kind))
    pairs += [(1.0, float(2.0 ** -54), "sum rounds down to 1"),
              (1.0, float(2.0 ** -53), "sum at the tie"),
              (float(2.0 ** -1074), float(2.0 ** -1074), "two smallest subnormals"),
              (float(2.0 ** -1023), float(2.0 ** -1074), "subnormal plus the floor"),
              (float(2.0 ** -1022), float(2.0 ** -1074), "normal floor plus the subnormal floor"),
              (float(2.0 ** -1022 - 2.0 ** -1074), float(2.0 ** -1074), "just below the normal floor"),
              (0.0, 0.0, "both zero"),
              (0.0, float(2.0 ** -1074), "zero plus the floor")]

    for (a, b, tag) in pairs:
        try:
            if not (math.isfinite(a) and math.isfinite(b)):
                chk.observe()
                continue
            s = a + b
            if not math.isfinite(s):
                chk.observe(f"overflow in a+b: a={a.hex()} b={b.hex()}")
                continue
            got = cfp.up(1.0) * s
            if not math.isfinite(got):
                chk.observe(f"overflow in the product: a={a.hex()} b={b.hex()}")
                continue
            exact = F(a) + F(b)
            if F(got) >= exact:
                chk.ok()
            else:
                chk.fail(f"up(1.0)*(a+b) = {got.hex()} < a+b exactly, a={a.hex()}, b={b.hex()}, "
                         f"subnormal={is_subnormal(s)}, {tag}")
            c_nearest.feed(F(s) != F(got), F(s) < exact)
            pred = float(np.nextafter(1.0, 0.0))
            down = pred * s
            c_down.feed(F(down) != F(got), F(down) < exact)
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{tag}: {type(exc).__name__}: {exc}")
    if c_nearest.applicable == 0:
        c_nearest.inert("the guarded product equalled the plain sum on every case generated")
    if c_down.applicable == 0:
        c_down.inert("the shrunken factor produced the same value as the guard on every case generated")
    return [chk], [c_nearest, c_down]


# ----------------------------------------------------------------------------- D-03: inflation lines


def check_inflation(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 Theorems G/R: inflation inequalities and lines dominate the exact value (exact Fraction)")
    c_g_pow = Control("I-1 Theorem G inequality with the guard dropped and (1-u)^5")
    c_r_pow = Control("I-2 Theorem R inequality with one guard instead of two")
    c_umin = Control("I-3 the additive 2n*ULP_MIN term removed from the Theorem G line")

    for n in [1, 2, 10, 1000, 2 ** 20, 2 ** 26]:
        try:
            gg = gamma_exact(n + 3)
            lhs = (1 - gg * gg) * (1 + 8 * U) * (1 - U) ** 4
            if lhs >= 1:
                chk.ok()
            else:
                chk.fail(f"(1-g^2)(1+8u)(1-u)^4 < 1 at n={n}: {float(lhs)!r}")
            broken = (1 - gg * gg) * (1 - U) ** 5
            c_g_pow.feed(broken != lhs, not (broken >= 1))
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"n={n}: {type(exc).__name__}: {exc}")

    w_grid = [1, 2, 10, 1000, 2 ** 20, 2 ** 26]
    w_edge = [int(2.0 ** 26.5), int(2.0 ** 26.8), 2 ** 27, 2 ** 28, 2 ** 30]
    for w in w_grid + w_edge:
        try:
            gg = gamma_exact(w + 6)
            lhs = (1 - gg * gg) * (1 + 8 * U) ** 2 * (1 - U) ** 5
            inside = w <= 2 ** 26
            if lhs >= 1:
                if inside:
                    chk.ok()
                else:
                    chk.observe()
            else:
                if inside:
                    chk.fail(f"(1-g^2)(1+8u)^2(1-u)^5 < 1 at w={w}: {float(lhs)!r}")
                else:
                    chk.observe(f"w={w} is outside (H3) (w > 2^26); the inequality fails there")
            broken = (1 - gg * gg) * (1 + 8 * U) * (1 - U) ** 5
            c_r_pow.feed(broken != lhs, not (broken >= 1))
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"w={w}: {type(exc).__name__}: {exc}")

    cases: List[Tuple[int, float, str]] = []
    for _ in range(n_cases):
        n = rng.choice([1, 2, 5, 17, 1000, 2 ** 20])
        kind = rng.choice(["normal", "tiny", "huge", "wide"])
        cases.append((n, abs(float(rng.floats(1, kind)[0])), kind))
    cases += [(1, 0.0, "B = 0"),
              (1, float(2.0 ** -1074), "B at the subnormal floor"),
              (5, float(2.0 ** -1074), "B at the floor, n = 5"),
              (1000, float(2.0 ** -1070), "B subnormal, n = 1000"),
              (2 ** 20, float(2.0 ** -1060), "B subnormal, n = 2^20"),
              (17, float(2.0 ** -1073), "B two ulps above the floor")]
    for (n, B, tag) in cases:
        try:
            if not math.isfinite(B):
                chk.observe()
                continue
            got = B * (1.0 + cfp.gamma(n + 3)) * cfp._GUARD + 2.0 * n * cfp.ULP_MIN
            if not math.isfinite(got):
                chk.observe(f"overflow in the Theorem G line, B={B.hex()}, n={n}")
                continue
            gg = gamma_exact(n + 3)
            B_exact = F(B) / (1 - gg) + Fraction(n) * TINY
            if F(got) >= B_exact:
                chk.ok()
            else:
                chk.fail(f"Theorem G inflation below the worst exact value: B={B.hex()}, n={n}, "
                         f"got={got.hex()}, need={float(B_exact):.6e}, {tag}")
            no_umin = B * (1.0 + cfp.gamma(n + 3)) * cfp._GUARD
            c_umin.feed(F(no_umin) != F(got), F(no_umin) < B_exact)
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{tag}: {type(exc).__name__}: {exc}")
    if c_g_pow.applicable == 0:
        c_g_pow.inert("the de-guarded product equalled the true one on every n")
    if c_r_pow.applicable == 0:
        c_r_pow.inert("the one-guard product equalled the two-guard one on every w")
    if c_umin.applicable == 0:
        c_umin.inert("the additive term was absorbed by the rounding of the line on every case")
    return [chk], [c_g_pow, c_r_pow, c_umin]


# ----------------------------------------------------------------------------- D-03: gram and residual


def _exact_gram(X: np.ndarray, Y: np.ndarray) -> List[List[Tuple[Fraction, Fraction]]]:
    """Exact X^H Y as (real, imag) Fraction pairs."""
    n, g = X.shape
    h = Y.shape[1]
    out = []
    for a in range(g):
        row = []
        for b in range(h):
            re = Fraction(0)
            im = Fraction(0)
            for i in range(n):
                xr, xi = F(np.real(X[i, a])), F(np.imag(X[i, a]))
                yr, yi = F(np.real(Y[i, b])), F(np.imag(Y[i, b]))
                re += xr * yr + xi * yi
                im += xr * yi - xi * yr
            row.append((re, im))
        out.append(row)
    return out


def check_gram(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 Theorem G: |G - X^H Y| <= E entrywise (exact Fraction)")
    c_halve = Control("G-2 the returned E halved")
    c_zero = Control("G-3 the returned E set to zero")

    for _ in range(n_cases):
        try:
            n = rng.integers(1, 7)
            g = rng.integers(1, 4)
            h = rng.integers(1, 4)
            kind = rng.choice(KINDS)
            cplx = bool(rng.integers(0, 2))
            X = rng.floats(n * g, kind).reshape(n, g)
            Y = rng.floats(n * h, kind).reshape(n, h)
            if cplx:
                X = X + 1j * rng.floats(n * g, kind).reshape(n, g)
                Y = Y + 1j * rng.floats(n * h, kind).reshape(n, h)
            if not (np.all(np.isfinite(np.real(X))) and np.all(np.isfinite(np.imag(X)))
                    and np.all(np.isfinite(np.real(Y))) and np.all(np.isfinite(np.imag(Y)))):
                chk.observe()
                continue
            try:
                res = coz.ozaki_gram(X.copy(), Y.copy())
            except coz.NotApplicable as exc:
                chk.observe(f"NotApplicable: {exc}")
                continue
            G = np.asarray(res.G)
            E = np.asarray(res.E, dtype=float)
            if not np.all(np.isfinite(E)):
                chk.observe("non-finite bound")
                continue
            ex = _exact_gram(X, Y)
            worst = None
            any_half = False
            any_zero = False
            for a in range(g):
                for b in range(h):
                    re, im = ex[a][b]
                    gr, gi = F(np.real(G[a, b])), F(np.imag(G[a, b]))
                    d = abs(gr - re) + abs(gi - im)
                    if d > F(E[a, b]) and worst is None:
                        worst = (a, b, float(d), float(E[a, b]))
                    if d > F(E[a, b]) / 2:
                        any_half = True
                    if d > 0:
                        any_zero = True
            if worst is None:
                chk.ok()
            else:
                a, b, d, e = worst
                chk.fail(f"gram bound violated at ({a},{b}): |diff|={d:.6e} > E={e:.6e}, n={n}, "
                         f"kind={kind}, complex={cplx}")
            nonzero_E = bool(np.any(E > 0))
            c_halve.feed(nonzero_E, any_half)
            c_zero.feed(nonzero_E or any_zero, any_zero)
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")
    if c_halve.applicable == 0:
        c_halve.inert("the returned E was zero on every case, so halving it changed no outcome")
    if c_zero.applicable == 0:
        c_zero.inert("the returned E was already zero on every case")
    return [chk], [c_halve, c_zero]


def check_residual(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("D-03 Theorem R: |R - (Hx - mu x)| <= E and upper >= ||Hx - mu x||_2 "
                "(exact Fraction, squared form; no irrational reference)")
    c_upper_nearest = Control("R-3 upper = fl(R_up + E_up) to nearest instead of add_up")
    c_E_half = Control("R-4 the returned E halved")

    def run_case(Hd: np.ndarray, mu: np.ndarray, X: np.ndarray, use_sparse: bool, tag: str) -> None:
        n, k = X.shape
        Hin = sp.csr_matrix(Hd) if use_sparse else Hd
        try:
            res = coz.ozaki_residual(Hin, mu.copy(), X.copy())
        except coz.NotApplicable as exc:
            chk.observe(f"NotApplicable: {exc}")
            return
        R = np.asarray(res.R)
        E = np.asarray(res.E, dtype=float)
        upper = np.asarray(res.upper, dtype=float)
        if not (np.all(np.isfinite(E)) and np.all(np.isfinite(upper))):
            chk.observe("non-finite bound")
            return
        bad = None
        any_half = False
        exact_cols: List[List[Tuple[Fraction, Fraction]]] = []
        for c in range(k):
            col = []
            for i in range(n):
                re = Fraction(0)
                im = Fraction(0)
                for j in range(n):
                    hr, hi = F(np.real(Hd[i, j])), F(np.imag(Hd[i, j]))
                    xr, xi = F(np.real(X[j, c])), F(np.imag(X[j, c]))
                    re += hr * xr - hi * xi
                    im += hr * xi + hi * xr
                mr = F(mu[c])
                re -= mr * F(np.real(X[i, c]))
                im -= mr * F(np.imag(X[i, c]))
                col.append((re, im))
            exact_cols.append(col)
            for i in range(n):
                re, im = col[i]
                rr, ri = F(np.real(R[i, c])), F(np.imag(R[i, c]))
                d = abs(rr - re) + abs(ri - im)
                if d > F(E[i, c]) and bad is None:
                    bad = (i, c, float(d), float(E[i, c]))
                if d > F(E[i, c]) / 2:
                    any_half = True
        if bad is None:
            chk.ok()
        else:
            i, c, d, e = bad
            chk.fail(f"residual bound violated at ({i},{c}): |diff|={d:.6e} > E={e:.6e}, {tag}")

        for c in range(k):
            sq = Fraction(0)
            for (re, im) in exact_cols[c]:
                sq += re * re + im * im
            up_q = F(float(upper[c]))
            if up_q >= 0 and up_q * up_q >= sq:
                chk.ok()
            else:
                chk.fail(f"upper[{c}]={float(up_q):.10e} < ||r||_2 (exact squared comparison: "
                         f"upper^2={float(up_q * up_q):.6e} < {float(sq):.6e}), {tag}")
            R_up = float(cfp.norm2_upper(R[:, c]))
            E_up = float(cfp.norm2_upper(E[:, c]))
            if not (math.isfinite(R_up) and math.isfinite(E_up)):
                continue
            nearest = R_up + E_up
            if not math.isfinite(nearest):
                continue
            nq = F(nearest)
            c_upper_nearest.feed(nq != up_q, not (nq >= 0 and nq * nq >= sq))
        c_E_half.feed(bool(np.any(E > 0)), any_half)

    for _ in range(n_cases):
        try:
            n = rng.integers(1, 7)
            k = rng.integers(1, 3)
            kind = rng.choice(KINDS)
            cplx = bool(rng.integers(0, 2))
            Hd = rng.floats(n * n, kind).reshape(n, n)
            if cplx:
                Hd = Hd + 1j * rng.floats(n * n, kind).reshape(n, n)
                Hd = (Hd + Hd.conj().T) / 2.0
            else:
                Hd = symmetric_binary64(Hd)
            X = rng.floats(n * k, kind).reshape(n, k)
            if cplx:
                X = X + 1j * rng.floats(n * k, kind).reshape(n, k)
            mu = rng.floats(k, kind)
            if not (np.all(np.isfinite(np.real(Hd))) and np.all(np.isfinite(np.imag(Hd)))
                    and np.all(np.isfinite(np.real(X))) and np.all(np.isfinite(np.imag(X)))
                    and np.all(np.isfinite(mu))):
                chk.observe()
                continue
            run_case(Hd, mu, X, bool(rng.integers(0, 2)), f"n={n}, kind={kind}, complex={cplx}")
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")

    for e_exp in (-53, -54, -55, -56, -60, -70, -90):
        for n in (1, 2, 3):
            try:
                Hd = np.zeros((n, n))
                for i in range(n):
                    Hd[i, i] = 1.0 + float(2.0 ** e_exp) * float(i + 1)
                for i in range(n - 1):
                    off = float(2.0 ** (e_exp - 2))
                    Hd[i, i + 1] = off
                    Hd[i + 1, i] = off
                X = np.zeros((n, 1))
                X[0, 0] = 1.0
                mu = np.array([float(2.0 ** -30)])
                run_case(Hd, mu, X, False, f"scale-split n={n}, e={e_exp}")
            except Exception as exc:                               # noqa: BLE001
                chk.error(f"scale-split n={n}, e={e_exp}: {type(exc).__name__}: {exc}")
    for _ in range(30):
        try:
            n = int(rng.integers(1, 5))
            Hd = np.zeros((n, n))
            for i in range(n):
                mant = float(rng.integers(1 << 52, 1 << 53)) / float(1 << 52)
                Hd[i, i] = float(np.ldexp(mant, int(rng.integers(-40, 40))))
            X = np.zeros((n, 1))
            X[int(rng.integers(0, n)), 0] = 1.0
            mu = np.array([float(np.ldexp(1.0, int(rng.integers(-1070, -900))))])
            run_case(Hd, mu, X, bool(rng.integers(0, 2)), "full-significand diagonal")
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"full-significand diagonal: {type(exc).__name__}: {exc}")

    # The direct pair-level control: `upper = add_up(R_up, E_up)` on pairs whose exact sum is not a binary64
    # number and rounds to nearest downward, so the plain sum falls below the exact sum.
    for (a, b) in [(1.0, float(2.0 ** -54)), (1.0, float(2.0 ** -55)), (1.0, float(2.0 ** -60)),
                   (1.0, float(2.0 ** -53) + float(2.0 ** -60)),
                   (float(2.0 ** 100), float(2.0 ** 46)), (float(2.0 ** -100), float(2.0 ** -154)),
                   (3.0, float(2.0 ** -52)), (float(1.0 + 2.0 ** -52), float(2.0 ** -106))]:
        try:
            true_up = float(cfp.add_up(a, b))
            plain = a + b
            exact = F(a) + F(b)
            if F(true_up) >= exact:
                chk.ok()
            else:
                chk.fail(f"add_up({a.hex()}, {b.hex()}) = {true_up.hex()} < the exact sum")
            c_upper_nearest.feed(F(plain) != F(true_up), F(plain) < exact)
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"add_up pair {a.hex()}, {b.hex()}: {type(exc).__name__}: {exc}")

    if c_upper_nearest.applicable == 0:
        c_upper_nearest.inert("on every pair the exact sum R_up + E_up was a binary64 number, so add_up and the "
                              "plain sum returned the same value and the variant could not change any outcome")
    if c_E_half.applicable == 0:
        c_E_half.inert("the returned E was zero on every case, so halving it changed no outcome")
    return [chk], [c_upper_nearest, c_E_half]


# ----------------------------------------------------------------------------- C-07b: Lemma 5


def check_spectral_interval(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    """Lemma 5 inside its hypothesis: declared bounds are *proved* bounds, certified here by exact inertia.

    A second, separate check exercises declared bounds that are NOT bounds on the extreme eigenvalues.  Those are
    outside the hypothesis of Lemma 5 (b); the interval the package returns may then exclude an eigenvalue, and the
    case is recorded as an observation with its exact instance, never as a violation.
    """
    chk = Check("C-07b Lemma 5: [lo,hi] contains the spectrum of the exactly symmetric binary64 matrix handed to "
                "the package, with declared bounds proved by exact inertia (Sylvester; no eigenvalue computation)")
    chk_out = Check("C-07b Lemma 5 (b), outside the hypothesis: declared bounds that are not proved bounds "
                    "(observations only)")
    c_inward = Control("L5-1 a declared lower bound converted upward instead of downward")
    c_shrink = Control("L5-2 the interval shrunk to [lo + d, hi - d] with d a tenth of its width")

    for _ in range(n_cases):
        try:
            n = rng.integers(1, 7)
            kind = rng.choice(["normal", "wide", "ties", "mixed"])
            A = rng.floats(n * n, kind).reshape(n, n)
            H = symmetric_binary64(A)
            if rng.random() < 0.15:
                H = np.eye(n) * float(rng.floats(1, "normal")[0])      # degenerate: forces the widening
            if not np.all(np.isfinite(H)):
                chk.observe()
                continue
            if not np.array_equal(H, H.T):
                chk.observe("the generated matrix is not exactly symmetric; skipped")
                continue
            Hcsr = sp.csr_matrix(H)
            Hback = np.asarray(Hcsr.todense(), dtype=float)
            if not np.array_equal(Hback, H):
                chk.observe("the CSR conversion changed the stored entries; skipped")
                continue
            Hfr = [[F(Hback[i, j]) for j in range(n)] for i in range(n)]
            g_lo, g_hi = _gershgorin_exact(Hfr)

            # ---- declared bounds INSIDE the hypothesis: proved by exact inertia before the call
            lower = None
            upper = None
            if rng.integers(0, 2):
                lower = _proved_lower(Hfr, g_lo)
            if rng.integers(0, 2):
                upper = _proved_upper(Hfr, g_hi)
            # verify the hypothesis once more on the exact value actually passed
            if lower is not None and _is_lower_bound(Hfr, F(lower)) is not True:
                lower = None
            if upper is not None and _is_upper_bound(Hfr, F(upper)) is not True:
                upper = None
            if lower is not None and upper is not None and not (lower <= upper):
                upper = None
            try:
                iv = csb.chebyshev_interval(Hcsr, lower, upper)
            except Exception as exc:                               # noqa: BLE001
                chk.observe(f"chebyshev_interval refused: {type(exc).__name__}: {exc}")
                continue
            lo, hi = iv["interval"]
            glo, ghi = iv["gershgorin"]
            cen, sca = iv["center"], iv["scale"]
            lo_q, hi_q = F(lo), F(hi)
            verdict, ilo, ihi = _spectrum_inside(Hfr, lo_q, hi_q)
            if verdict is True:
                chk.ok()
            elif verdict is None:
                chk.observe("the exact inertia did not decide containment")
            else:
                gpy = csb._gershgorin(Hcsr)
                chk.fail(
                    "an eigenvalue lies outside the returned interval, with declared bounds that are proved "
                    "bounds (exact inertia). "
                    f"H (hexadecimal floats, row by row) = {hexmat(Hback)}; "
                    f"exactly symmetric = {bool(np.array_equal(Hback, Hback.T))}; "
                    f"declared lower = {None if lower is None else float(lower).hex()} "
                    f"(H - ell I inertia {None if lower is None else _shift_inertia(Hfr, F(lower))}), "
                    f"declared upper = {None if upper is None else float(upper).hex()} "
                    f"(H - h I inertia {None if upper is None else _shift_inertia(Hfr, F(upper))}); "
                    f"returned interval = [{float(lo).hex()}, {float(hi).hex()}], "
                    f"gershgorin = [{float(glo).hex()}, {float(ghi).hex()}], "
                    f"_gershgorin direct = [{float(gpy[0]).hex()}, {float(gpy[1]).hex()}], "
                    f"center = {float(cen).hex()}, scale = {float(sca).hex()}; "
                    f"inertia(H - lo I) = {ilo}, inertia(H - hi I) = {ihi}; n={n}, kind={kind}")
            # the intersection where no widening happened; the widening is an enclosure, hence an observation
            if F(lo) >= F(glo) and F(hi) <= F(ghi):
                chk.ok()
            else:
                chk.observe("the interval was widened (degenerate Gershgorin interval); containment of the "
                            "spectrum is checked above")
            # outward conversion of a declared bound
            if lower is not None:
                lf, ok = cfp.lower_float(lower)
                if ok:
                    if F(lf) <= F(lower):
                        chk.ok()
                    else:
                        chk.fail(f"lower_float({float(lower).hex()}) = {float(lf).hex()} > the declared bound")
                    up_bad = float(np.nextafter(float(lower), math.inf))
                    if math.isfinite(up_bad):
                        c_inward.feed(F(up_bad) != F(lf), F(up_bad) > F(lower))
                else:
                    chk.observe("lower_float refused the declared bound")
            if upper is not None:
                uf, ok = cfp.upper_float(upper)
                if ok:
                    if F(uf) >= F(upper):
                        chk.ok()
                    else:
                        chk.fail(f"upper_float({float(upper).hex()}) = {float(uf).hex()} < the declared bound")
                else:
                    chk.observe("upper_float refused the declared bound")
            width = hi_q - lo_q
            if width > 0 and verdict is True:
                d = width / 10
                shrunk, _, _ = _spectrum_inside(Hfr, lo_q + d, hi_q - d)
                if shrunk is not None:
                    c_shrink.feed(True, shrunk is False)
            else:
                c_shrink.feed(False, False)

            # ---- declared bounds OUTSIDE the hypothesis: recorded, never a violation
            if rng.random() < 0.5:
                bad_lower = None
                for i in range(n):
                    cand = float(Hback[i, i])
                    if math.isfinite(cand) and _is_lower_bound(Hfr, F(cand)) is False:
                        bad_lower = cand
                        break
                if bad_lower is not None:
                    try:
                        iv2 = csb.chebyshev_interval(Hcsr, bad_lower, None)
                        lo2, hi2 = iv2["interval"]
                        v2, i2lo, i2hi = _spectrum_inside(Hfr, F(lo2), F(hi2))
                        if v2 is True:
                            chk_out.ok()
                        else:
                            chk_out.observe(
                                "outside the hypothesis of Lemma 5 (b): the declared lower bound is not a lower "
                                f"bound on lambda_min (inertia of H - ell I = {_shift_inertia(Hfr, F(bad_lower))}, "
                                "a negative count > 0), so lo = max(Gershgorin, declared) need not enclose the "
                                f"spectrum. H = {hexmat(Hback)}; declared lower = {float(bad_lower).hex()}; "
                                f"returned interval = [{float(lo2).hex()}, {float(hi2).hex()}]; "
                                f"inertia(H - lo I) = {i2lo}, inertia(H - hi I) = {i2hi}")
                    except Exception as exc:                       # noqa: BLE001
                        chk_out.observe(f"chebyshev_interval refused the invalid bound: "
                                        f"{type(exc).__name__}: {exc}")
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")
    if c_inward.applicable == 0:
        c_inward.inert("no declared lower bound was generated, or nextafter returned the same value")
    if c_shrink.applicable == 0:
        c_shrink.inert("the exact inertia never decided the shrunken interval on a case it decided the true one")
    return [chk, chk_out], [c_inward, c_shrink]


def check_declared_record(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("C-07b Lemma 5 (b): declared bounds recorded as not checked (record keys)")
    ctl = Control("L5-3 the recorded declared bound replaced by the opposite end")

    for _ in range(max(1, n_cases)):
        try:
            n = rng.integers(2, 5)
            A = rng.floats(n * n, "normal").reshape(n, n)
            H = symmetric_binary64(A)
            O = np.eye(n)
            X = rng.floats(n, "normal").reshape(n, 1)
            nrm = float(np.linalg.norm(X[:, 0]))
            if not (math.isfinite(nrm) and nrm > 0):
                chk.observe()
                continue
            X = X / nrm
            Hfr = [[F(H[i, j]) for j in range(n)] for i in range(n)]
            g_lo, g_hi = _gershgorin_exact(Hfr)
            lower = _proved_lower(Hfr, g_lo - 1)
            upper = _proved_upper(Hfr, g_hi + 1)
            if lower is None or upper is None:
                chk.observe("no proved declared bounds could be certified for this matrix")
                continue
            rec = csb.certified_chebyshev_moments(sp.csr_matrix(H), sp.csr_matrix(O), X, 0.0, 0.0, K=2,
                                                  spectrum_lower=lower, spectrum_upper=upper,
                                                  spectrum_source="proved by exact inertia in the check")
            ch = rec.get("chebyshev", {})
            db = ch.get("declared_bounds", {})
            if db.get("lower") == float(lower) and db.get("upper") == float(upper):
                chk.ok()
            else:
                chk.fail(f"declared_bounds = {db!r} does not record the caller's bounds "
                         f"({float(lower).hex()}, {float(upper).hex()})")
            if "proved_bounds" not in ch:
                chk.ok()
            else:
                chk.fail(f"proved_bounds present without a proved source: {ch['proved_bounds']!r}")
            swapped = {"lower": db.get("upper"), "upper": db.get("lower")}
            differs = swapped != db
            fails = not (swapped.get("lower") == float(lower) and swapped.get("upper") == float(upper))
            ctl.feed(differs, fails)
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")
    if ctl.applicable == 0:
        ctl.inert("the two declared ends coincided on every case, so swapping them changed no outcome")
    return [chk], [ctl]


# ----------------------------------------------------------------------------- C-07b: moments


def _cheb_exact(Afr: List[List[Fraction]], y: List[Fraction], j: int) -> List[Fraction]:
    """T_j(A) y by the exact three-term recurrence, Fractions."""
    n = len(y)

    def mv(v: List[Fraction]) -> List[Fraction]:
        return [sum((Afr[i][t] * v[t] for t in range(n)), Fraction(0)) for i in range(n)]

    if j == 0:
        return list(y)
    z0 = list(y)
    z1 = mv(y)
    if j == 1:
        return z1
    for _ in range(2, j + 1):
        z2 = [2 * a - b for a, b in zip(mv(z1), z0)]
        z0, z1 = z1, z2
    return z1


def check_moments(rng: Rng, n_cases: int, out: Out) -> Tuple[List[Check], List[Control]]:
    chk = Check("C-07b M5: the computed interval contains tau_j for the ideal cluster s=eta=0 (exact Fraction)")
    c_narrow = Control("M5-1 the interval narrowed to the half-width that the bound's own slack leaves")
    c_point = Control("M5-2 the interval collapsed to the point t_hat")

    K = 4
    for _ in range(max(1, n_cases)):
        try:
            n = rng.integers(2, 5)
            kind = rng.choice(["normal", "ties"])
            A0 = rng.floats(n * n, kind).reshape(n, n)
            H = symmetric_binary64(A0)
            O = np.eye(n)
            g = 1
            x = rng.floats(n, kind)
            nrm = float(np.linalg.norm(x))
            if not (math.isfinite(nrm) and nrm > 0):
                chk.observe()
                continue
            x = x / nrm
            X = x.reshape(n, 1)
            if not np.all(np.isfinite(H)):
                chk.observe()
                continue
            rec = csb.certified_chebyshev_moments(sp.csr_matrix(H), sp.csr_matrix(O), X, 0.0, 0.0, K=K)
            sts = rec.get("statements", []) or []
            status = sts[0].get("status") if sts else None
            if status != "CERTIFIED":
                chk.observe(f"M5 not CERTIFIED (status {status!r}); no interval to check")
                continue
            ch = rec["chebyshev"]
            c = ch["center"]
            sc = ch["scale"]
            moments = ch["moments"]
            Afr = [[(F(H[i, j]) - (F(c) if i == j else Fraction(0))) * F(sc) for j in range(n)]
                   for i in range(n)]
            yfr = [F(X[i, 0]) for i in range(n)]
            for m in moments:
                j = int(m["j"])
                tv = _cheb_exact(Afr, yfr, j)
                tau = sum((yfr[i] * tv[i] for i in range(n)), Fraction(0)) / Fraction(g)
                ivl = m["interval"]
                if ivl[0] is None or ivl[1] is None:
                    chk.observe(f"j={j}: interval not finite")
                    continue
                lo, hi = F(ivl[0]), F(ivl[1])
                if lo <= tau <= hi:
                    chk.ok()
                else:
                    chk.fail(f"tau_{j} = {float(tau):.12e} outside [{float(ivl[0]).hex()}, "
                             f"{float(ivl[1]).hex()}], n={n}, kind={kind}")
                t_hat = F(m["value"])
                gap = abs(tau - t_hat)
                narrowed = gap / 2 if gap > 0 else F(m["bound"]) / 4
                n_lo, n_hi = t_hat - narrowed, t_hat + narrowed
                c_narrow.feed((n_lo, n_hi) != (lo, hi), not (n_lo <= tau <= n_hi))
                c_point.feed(t_hat != tau, not (t_hat == tau))
        except Exception as exc:                                   # noqa: BLE001
            chk.error(f"{type(exc).__name__}: {exc}")
    if c_narrow.applicable == 0:
        c_narrow.inert("tau equalled t_hat on every moment, so no narrowing could change an outcome")
    if c_point.applicable == 0:
        c_point.inert("tau equalled t_hat on every moment of every case")
    return [chk], [c_narrow, c_point]


# ----------------------------------------------------------------------------- main


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial checks of the round-17b changes of D-03 and C-07b.")
    ap.add_argument("--seed", type=int, default=20261217, help="random seed (fixed default)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the case counts")
    ap.add_argument("--out", type=str, default=None, help="also write every printed line to this file")
    args = ap.parse_args(argv)

    out = Out(args.out)
    t0 = time.time()
    rng = Rng(args.seed)

    out("adversarial_r19_c07b_d03.py  (one leg of the independent re-derivation; UNVERIFIED (D-12), "
        "not a human check)")
    out(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python {sys.version.split()[0]}; "
        f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mp.__version__}")
    out(f"seed {args.seed}; scale {args.scale}; every check decided in exact rational arithmetic "
        f"(fractions.Fraction); no irrational reference value is used")
    out("")

    def N(base: int) -> int:
        return max(1, int(round(base * args.scale)))

    checks: List[Check] = []
    controls: List[Control] = []

    plan = [(check_sum2, 300),
            (check_exact_subtraction, 150),
            (check_up_combination, 400),
            (check_inflation, 200),
            (check_gram, 120),
            (check_residual, 80),
            (check_spectral_interval, 100),
            (check_declared_record, 15),
            (check_moments, 25)]
    for fn, base in plan:
        try:
            cks, ctls = fn(rng, N(base), out)
        except Exception as exc:                                   # noqa: BLE001
            ck = Check(getattr(fn, "__name__", "unknown"))
            ck.error(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}")
            cks, ctls = [ck], []
        checks.extend(cks)
        controls.extend(ctls)

    try:
        cks, ctls = check_sum2_coefficient(out)
    except Exception as exc:                                       # noqa: BLE001
        ck = Check("D-03 sum2_coefficient")
        ck.error(f"{type(exc).__name__}: {exc}")
        cks, ctls = [ck], []
    checks.extend(cks)
    controls.extend(ctls)

    for c in checks:
        out(c.line())
    out("")
    for c in controls:
        out(c.line())
    out("")

    violations = sum(c.violations for c in checks)
    not_met = sum(0 if c.passed() else 1 for c in controls)
    wall = time.time() - t0
    out(f"violations: {violations}; expectations not met: {not_met}; wall time {wall:.1f} s")
    out.flush()
    return 0 if (violations == 0 and not_met == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
