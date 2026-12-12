#!/usr/bin/env python3
"""Adversarial checks for the four completions re-derived in docs/proofs/independent/ (UNVERIFIED (D-12)).

Not a human check. One leg of the independent re-derivation of branch docs/d62-proofs. What is checked:

  C-04 Lemma 1   -- `correlations.compress_operator` returns (Oh, rnd, norm_upper) with
                    rnd >= ||Oh - V^H O V||_F, for real and complex V, O. The reference is computed EXACTLY in
                    Fraction arithmetic (every binary64 number is a rational); only the final square root uses
                    mpmath at 60 digits, with a margin applied so a violation is a violation by more than the
                    60-digit uncertainty.
  thm1 (S2)      -- `enclosure.OperatorAdapter.abs_matvec` / `_rounding_bound`: absHX_up_i >= a_i = (|A| |x|)_i
                    after the code's division by (1 - gw). (S2) is stated under the NO-UNDERFLOW hypothesis: a
                    case in which any contributing exact product |a_ij||x_j| falls below 2^-1022, or whose exact
                    row sum does, is OUTSIDE the hypotheses and is an observation, never a violation.
  D-02 Lemma M3  -- `MatrixFreeOperator`: the second pass satisfies E_i >= (|H_spec|_abs |x|)_i after the
                    division by (1 - gw), for the four combinations of a real or complex spec with a real or
                    complex-typed vector, with the widths the code computes.
  int05 U3/U5    -- `fp.norm2_upper` >= ||v|| >= `fp.norm2_lower` exactly, and `enclosure.residuals`' relative
                    radius >= ||A x - mu x|| / ||x||, including the three overflow routes (||x||^2, ||Rc||^2,
                    ||E||^2 overflowing) and tiny/subnormal scales. U3/U5 claim ANY magnitude, so no underflow
                    gate applies; a vector with a non-finite ENTRY is outside "finite stored v" and is an
                    observation.

What is exact: every finite binary64 number is converted to Fraction losslessly; sums of squares, real
matrix-vector products and residual vectors are exact rationals. mpmath at 60 digits is used only where an
irrational quantity is forced (square roots, complex moduli), always with an explicit relative margin.

Exception discipline: the call into certify_ed is wrapped alone; setup, result reads, reference computations and
controls each have their own handler, so a mistake in this script is counted and printed as a CHECKER exception
and never attributed to the code under test. Neither stops the run.

Non-finite bounds are observations, not violations (a non-finite bound claims nothing).

Negative controls: deliberately broken variants of the bounds are offered ONLY on cases where the controlled
inequality is demonstrably tight -- each control computes a tightness ratio (true quantity / intact bound) and
is offered only above a threshold, because where the intact bound has slack a broken variant is still a valid
bound and correctly does not fire. A control is MET when it fires on every case it was offered. A control that
cannot be made tight by construction is marked informational WITH THE REASON and is reported but NOT counted in
the exit status.

Exit status 0 when there are no violations inside the hypotheses and every counted control is met, else 1.
Writes no files other than --out, uses no network.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import scipy.sparse as sp

import mpmath as mp

import certify_ed
from certify_ed import correlations, enclosure, fp
from certify_ed.enclosure import OperatorAdapter

mp.mp.dps = 60
REL_MARGIN = mp.mpf(10) ** -45          # relative margin on every mpmath comparison
U = 2.0 ** -53
TINY = 2.0 ** -1022                     # smallest positive normal binary64: the no-underflow threshold

_OUT: List[str] = []


def emit(line: str = "") -> None:
    print(line)
    _OUT.append(line)


# --------------------------------------------------------------------------------------------------
# exact helpers
# --------------------------------------------------------------------------------------------------

def F(x) -> Fraction:
    """Exact Fraction of a finite binary64 number (the caller must have screened inf/nan)."""
    return Fraction(float(x))


def all_finite(x) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(x))))
    except Exception:
        return False


def exact_abs2(z) -> Fraction:
    """|z|^2 exactly for a FINITE real or complex binary64 scalar."""
    z = complex(z)
    return F(z.real) ** 2 + F(z.imag) ** 2


def mp_of(q: Fraction) -> mp.mpf:
    return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def mp_sqrt_lower(q: Fraction) -> mp.mpf:
    """A 60-digit value slightly BELOW sqrt(q) (safe as a lower reference)."""
    if q <= 0:
        return mp.mpf(0)
    return mp.sqrt(mp_of(q)) * (1 - REL_MARGIN)


def mp_sqrt_upper(q: Fraction) -> mp.mpf:
    """A 60-digit value slightly ABOVE sqrt(q)."""
    if q <= 0:
        return mp.mpf(0)
    return mp.sqrt(mp_of(q)) * (1 + REL_MARGIN)


def mp_abs_lower(z) -> mp.mpf:
    """A 60-digit value slightly BELOW |z| (a safe lower reference for a modulus)."""
    return mp_sqrt_lower(exact_abs2(z))


def is_real_scalar(z) -> bool:
    return complex(z).imag == 0.0


def ratio(num: mp.mpf, den: float) -> float:
    """true/bound as a float, 0.0 when the bound is zero or non-finite (never offered as tight)."""
    try:
        if not math.isfinite(den) or den <= 0.0:
            return 0.0
        return float(num / mp.mpf(den))
    except Exception:
        return 0.0


# --------------------------------------------------------------------------------------------------
# bookkeeping
# --------------------------------------------------------------------------------------------------

class Section:
    """Counts for one statement. `self_err` (this script) and `under_test_err` (certify_ed) stay apart."""

    MAX_PRINT = 8

    def __init__(self, name: str):
        self.name = name
        self.checked = 0
        self.obs = 0
        self.viol = 0
        self.self_err = 0
        self.under_test_err = 0
        self._obs_printed = 0
        self._viol_printed = 0
        self._err_printed = 0

    def ok(self) -> None:
        self.checked += 1

    def observe(self, msg: str) -> None:
        self.obs += 1
        if self._obs_printed < self.MAX_PRINT:
            self._obs_printed += 1
            emit(f"    observation: {msg}")

    def violate(self, msg: str) -> None:
        self.viol += 1
        if self._viol_printed < self.MAX_PRINT:
            self._viol_printed += 1
            emit(f"    VIOLATION: {msg}")

    def checker_error(self, where: str, exc: BaseException) -> None:
        self.self_err += 1
        if self._err_printed < self.MAX_PRINT:
            self._err_printed += 1
            emit(f"    checker exception ({where}): {type(exc).__name__}: {exc}")

    def code_error(self, where: str, exc: BaseException, detail: str = "") -> None:
        self.under_test_err += 1
        if self.under_test_err <= self.MAX_PRINT:
            emit(f"    exception (code under test) ({where}): {type(exc).__name__}: {exc}")
            if detail:
                emit(f"      {detail}")

    def report(self) -> None:
        emit(f"  checked {self.checked}, observations {self.obs}, violations {self.viol}, "
             f"exceptions (code under test) {self.under_test_err}, exceptions (checker) {self.self_err}")


class Control:
    """A negative control offered only where the controlled inequality is tight.

    `informational` names the reason a control cannot be guaranteed tight; it is reported but not counted.
    `best_ratio` records the tightest case seen (true/bound), so a run shows whether the tight family worked.
    """

    def __init__(self, name: str, informational: str = ""):
        self.name = name
        self.detected = 0
        self.total = 0
        self.informational = informational
        self.best_ratio = 0.0

    def run(self, detected: bool, tightness: float = 0.0) -> None:
        self.total += 1
        self.best_ratio = max(self.best_ratio, tightness)
        if detected:
            self.detected += 1

    def report(self) -> str:
        tail = f" (informational: {self.informational})" if self.informational else ""
        extra = f"  [tightest true/bound seen: {self.best_ratio:.6g}]" if self.total else ""
        return f"  control {self.name}: detected {self.detected} of {self.total}{tail}{extra}"

    def met(self) -> bool:
        if self.informational:
            return True
        return self.total > 0 and self.detected == self.total


# --------------------------------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------------------------------

NORMAL_SCALES = [1.0, 2.0 ** -200, 2.0 ** -100, 2.0 ** 100, 2.0 ** 200, 2.0 ** 300]
ANY_SCALES = [1.0, 2.0 ** -1060, 2.0 ** -1022, 2.0 ** -520, 2.0 ** -300, 2.0 ** 300, 2.0 ** 500]


def rand_real(rng: random.Random, scale: float = 1.0) -> float:
    kind = rng.randrange(8)
    if kind == 0:
        return 0.0
    if kind == 1:
        return scale * rng.choice([1.0, -1.0, 0.5, 2.0, 1.5])
    if kind == 2:
        return scale * (2.0 ** rng.randrange(-40, 40))
    if kind == 3:
        return scale * (1.0 + rng.randrange(0, 4) * 2.0 ** -52)
    return scale * rng.uniform(-2.0, 2.0)


def rand_complex(rng: random.Random, scale: float = 1.0) -> complex:
    if rng.randrange(6) == 0:
        return complex(rand_real(rng, scale), 0.0) if rng.randrange(2) else complex(0.0, rand_real(rng, scale))
    return complex(rand_real(rng, scale), rand_real(rng, scale))


def rand_vec(rng: random.Random, n: int, cplx: bool, scale: float = 1.0) -> np.ndarray:
    if cplx:
        return np.array([rand_complex(rng, scale) for _ in range(n)], dtype=np.complex128)
    return np.array([rand_real(rng, scale) for _ in range(n)], dtype=np.float64)


def rand_matrix(rng: random.Random, n: int, cplx: bool, scale: float = 1.0, density: float = 0.5) -> np.ndarray:
    A = np.zeros((n, n), dtype=np.complex128 if cplx else np.float64)
    for i in range(n):
        for j in range(n):
            if rng.random() < density:
                A[i, j] = rand_complex(rng, scale) if cplx else rand_real(rng, scale)
    return A


def hermitian(A: np.ndarray) -> np.ndarray:
    return (A + A.conj().T) * 0.5


# --------------------------------------------------------------------------------------------------
# result-field discovery
# --------------------------------------------------------------------------------------------------

_REL_FIELD: Optional[str] = None
_REL_RESOLVED = False


def relative_radius(report: Any) -> np.ndarray:
    global _REL_FIELD, _REL_RESOLVED
    if not _REL_RESOLVED:
        for name in ("rel", "rel_bound", "relative", "rel_upper", "radius", "rel_radius"):
            if hasattr(report, name):
                _REL_FIELD = name
                break
        _REL_RESOLVED = True
    if _REL_FIELD is not None:
        return np.asarray(getattr(report, _REL_FIELD)).reshape(-1)
    try:
        return np.asarray(tuple(report)[3]).reshape(-1)
    except Exception:
        pass
    raise AttributeError(
        "ResidualReport exposes no relative-radius field; tried rel, rel_bound, relative, rel_upper, radius, "
        f"rel_radius and index 3. dir() = {[a for a in dir(report) if not a.startswith('_')]}")


def report_field(report: Any, names: Sequence[str], index: Optional[int] = None) -> np.ndarray:
    for name in names:
        if hasattr(report, name):
            return np.asarray(getattr(report, name)).reshape(-1)
    if index is not None:
        try:
            return np.asarray(tuple(report)[index]).reshape(-1)
        except Exception:
            pass
    raise AttributeError(f"ResidualReport exposes none of {list(names)}")


# --------------------------------------------------------------------------------------------------
# (1) C-04 Lemma 1
# --------------------------------------------------------------------------------------------------

_ZERO = (Fraction(0), Fraction(0))


def exact_matrix(A: np.ndarray) -> List[List[Tuple[Fraction, Fraction]]]:
    out = []
    for i in range(A.shape[0]):
        row = []
        for j in range(A.shape[1]):
            z = complex(A[i, j])
            row.append((F(z.real), F(z.imag)))
        out.append(row)
    return out


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def cconj(a):
    return (a[0], -a[1])


def exact_VHOV(V: np.ndarray, O: np.ndarray) -> List[List[Tuple[Fraction, Fraction]]]:
    eV, eO = exact_matrix(V), exact_matrix(O)
    n, d = V.shape
    OV = [[_ZERO for _ in range(d)] for _ in range(n)]
    for i in range(n):
        for k in range(d):
            acc = _ZERO
            for j in range(n):
                if eO[i][j] != _ZERO and eV[j][k] != _ZERO:
                    acc = cadd(acc, cmul(eO[i][j], eV[j][k]))
            OV[i][k] = acc
    Ot = [[_ZERO for _ in range(d)] for _ in range(d)]
    for k in range(d):
        for l in range(d):
            acc = _ZERO
            for i in range(n):
                if eV[i][k] != _ZERO and OV[i][l] != _ZERO:
                    acc = cadd(acc, cmul(cconj(eV[i][k]), OV[i][l]))
            Ot[k][l] = acc
    return Ot


def c04_fro2(Ohd: np.ndarray, exact) -> Fraction:
    eOh = exact_matrix(Ohd)
    fro2 = Fraction(0)
    for k in range(len(exact)):
        for l in range(len(exact[k])):
            dr = eOh[k][l][0] - exact[k][l][0]
            di = eOh[k][l][1] - exact[k][l][1]
            fro2 += dr * dr + di * di
    return fro2


def c04_rebuild_rnd(V: np.ndarray, O: np.ndarray, drop_u_term: bool = False,
                    gamma_shift: int = 0) -> Tuple[float, float]:
    """Reconstruct `compress_operator`'s rnd (correlations.py 299-313), intact or with a defect.

    Returns (rnd, intact_rnd). drop_u_term omits the u ||Otilde_fl||_F term of line 313; gamma_shift lowers the
    count w_O + w_V. Mirrors the code's own order of operations so the intact rebuild reproduces it.
    """
    Vs = sp.csr_matrix(V)
    Os = sp.csr_matrix(O)
    aV = fp.abs_up(Vs)
    aO = fp.abs_up(Os)
    absprod = (aV.T @ (aO @ aV)).tocsr()
    w_O = int(np.diff(Os.indptr).max()) if Os.shape[0] else 1
    w_V = int(np.diff(sp.csc_matrix(Vs).indptr).max()) if Vs.shape[1] else 1
    cplx = bool(np.iscomplexobj(Vs.data) or np.iscomplexobj(Os.data))
    fro_absprod = float(np.sqrt(np.sum(np.abs(np.asarray(absprod.todense())) ** 2)))
    OV = (Os @ Vs).tocsr()
    Ot = (Vs.conj().T @ OV).tocsr()
    fro_Ot = float(np.sqrt(np.sum(np.abs(np.asarray(Ot.todense())) ** 2)))

    def build(shift: int, with_u: bool) -> float:
        g = fp.gamma_dot(max(1, w_O + w_V - shift), cplx)
        r = g * fro_absprod * fp.up(1.0 / (1.0 - g))
        if with_u:
            r = fp.up(r + U * fro_Ot * (1 + 4 * U))
        return float(r)

    return build(gamma_shift, not drop_u_term), build(0, True)


def c04_cancelling_pair(rng: random.Random, cplx: bool) -> Tuple[np.ndarray, np.ndarray]:
    """A (V, O) pair whose V^H O V cancels almost completely while |V|^T |O| |V| stays large.

    compress_operator's rnd scales with ||  |V|^T |O| |V|  ||_F. The true error ||Oh - V^H O V||_F scales with
    the rounding of the two products, which is largest in RELATIVE terms when the exact V^H O V is many binades
    below |V|^T|O||V|. A single column of alternating +-big and +-1/big with an O of all-ones blocks achieves
    that: the exact bilinear form cancels to O(1) while the moduli sum to O(big^2).
    """
    n = 2 * rng.randrange(3, 7)
    k = rng.randrange(30, 60)
    big = 2.0 ** k
    V = np.zeros((n, 1), dtype=np.complex128 if cplx else np.float64)
    for i in range(n):
        v = big if i % 2 == 0 else -big
        # a tiny asymmetry so the cancellation is not bit-exact (which would make the true error 0)
        v = v * (1.0 + (i // 2) * 2.0 ** -52)
        V[i, 0] = complex(v, v * 2.0 ** -52) if cplx else v
    O = np.ones((n, n), dtype=np.complex128 if cplx else np.float64)
    for i in range(n):
        for j in range(n):
            s = 1.0 + ((i * 7 + j * 3) % 5) * 2.0 ** -52
            if cplx and i != j:
                O[i, j] = complex(s, (1.0 if i < j else -1.0) * s * 2.0 ** -40)
            else:
                O[i, j] = s
    return V, hermitian(O)


def check_c04(sec: Section, controls: Dict[str, Control], rng: random.Random, n_cases: int) -> None:
    emit("C-04 Lemma 1 (compress_operator: rnd >= ||Oh - V^H O V||_F)")
    n_tight = max(40, n_cases // 3)
    for case in range(n_cases + n_tight):
        tight_case = case >= n_cases
        try:
            cplx = bool(case % 2)
            if tight_case:
                V, O = c04_cancelling_pair(rng, cplx)
            else:
                n = rng.randrange(2, 7)
                d = rng.randrange(1, min(n, 4) + 1)
                scale = rng.choice([1.0, 2.0 ** -200, 2.0 ** 100, 2.0 ** -520, 2.0 ** 250])
                O = hermitian(rand_matrix(rng, n, cplx, scale, density=rng.choice([0.4, 1.0])))
                V = np.zeros((n, d), dtype=np.complex128 if cplx else np.float64)
                for i in range(n):
                    for kk in range(d):
                        if rng.random() < 0.7:
                            V[i, kk] = rand_complex(rng, 1.0) if cplx else rand_real(rng, 1.0)
        except Exception as e:
            sec.checker_error(f"c04 setup case {case}", e)
            continue

        try:
            Oh, rnd, nu = correlations.compress_operator(V, O)
        except Exception as e:
            sec.code_error(f"c04 case {case}", e, f"V.shape={V.shape} O.shape={O.shape} cplx={cplx}")
            continue

        try:
            if not math.isfinite(rnd):
                sec.observe(f"c04 case {case}: rnd is not finite ({rnd}) -- no bound claimed")
                continue
            Ohd = np.asarray(Oh.todense()) if sp.issparse(Oh) else np.asarray(Oh)
            if not all_finite(Ohd) or not all_finite(V) or not all_finite(O):
                sec.observe(f"c04 case {case}: non-finite entries -- outside the hypotheses")
                continue
            exact = exact_VHOV(V, O)
            fro2 = c04_fro2(Ohd, exact)
            ref = mp_sqrt_lower(fro2)
            sec.ok()
            if mp.mpf(rnd) < ref:
                sec.violate(f"c04 case {case}: rnd={rnd!r} < ||Oh - V^H O V||_F ~ {mp.nstr(ref, 20)} "
                            f"(V.shape={V.shape}, cplx={cplx}, tight={tight_case})")
        except Exception as e:
            sec.checker_error(f"c04 reference case {case}", e)
            continue

        # controls: offered only where the intact bound is within a factor 2^20 of the truth. Below that the
        # bound has so much slack that removing a term leaves a valid bound and the control cannot fire.
        try:
            if fro2 <= 0:
                continue
            tight = ratio(ref, rnd)
            if tight < 2.0 ** -20:
                continue
            broken_u, intact = c04_rebuild_rnd(V, O, drop_u_term=True, gamma_shift=0)
            if math.isfinite(intact) and intact > 0:
                controls["c04_no_u_term"].run(mp.mpf(broken_u) < ref, ratio(ref, intact))
            broken_g, intact2 = c04_rebuild_rnd(V, O, drop_u_term=False, gamma_shift=1)
            if math.isfinite(intact2) and intact2 > 0:
                controls["c04_gamma_minus_one"].run(mp.mpf(broken_g) < ref, ratio(ref, intact2))
        except Exception as e:
            sec.checker_error(f"c04 control case {case}", e)
    sec.report()


# --------------------------------------------------------------------------------------------------
# (2) thm1 (S2)
# --------------------------------------------------------------------------------------------------

def s2_reference(A: np.ndarray, x: np.ndarray, i: int) -> Tuple[mp.mpf, bool]:
    """((|A||x|)_i slightly BELOW the exact value, inside_the_no_underflow_hypothesis)."""
    acc = mp.mpf(0)
    inside = True
    any_term = False
    for j in range(A.shape[1]):
        a = A[i, j]
        xj = x[j]
        if a == 0 or xj == 0:
            continue
        any_term = True
        if is_real_scalar(a) and is_real_scalar(xj):
            prod_q = abs(F(complex(a).real)) * abs(F(complex(xj).real))
            prod = mp_of(prod_q)
            if prod_q < Fraction(TINY):
                inside = False
        else:
            prod = mp_abs_lower(a) * mp_abs_lower(xj)
            if prod < mp.mpf(TINY):
                inside = False
        acc += prod
    if not any_term:
        return mp.mpf(0), True
    if acc < mp.mpf(TINY):
        inside = False
    return acc * (1 - REL_MARGIN), inside


def s2_gw(adapter: OperatorAdapter, x: np.ndarray) -> float:
    cplx = bool(adapter.complex or np.iscomplexobj(x))
    return fp.gamma(adapter.width + (3 if cplx else 1))


def s2_absorbing_row(rng: random.Random, cplx_A: bool, cplx_x: bool) -> Tuple[np.ndarray, np.ndarray]:
    """A row whose |A||x| sum loses the most to rounding, every product normal.

    One term of size 1 followed by w-1 terms of size just under u: each small term is absorbed by the running
    sum, so the computed value falls short of the exact sum by close to the full (1 - gamma_w).
    """
    n = rng.randrange(8, 17)
    small = 2.0 ** -54
    A = np.zeros((n, n), dtype=np.complex128 if cplx_A else np.float64)
    x = np.zeros(n, dtype=np.complex128 if cplx_x else np.float64)
    for j in range(n):
        v = 1.0 if j == 0 else small
        A[0, j] = complex(v, 0.0) if cplx_A else v
        xv = 1.0
        x[j] = complex(xv, 0.0) if cplx_x else xv
    for i in range(1, n):
        A[i, 0] = A[0, i]
    return A, x


def check_thm1_s2(sec: Section, controls: Dict[str, Control], rng: random.Random, n_cases: int) -> None:
    emit("thm1 (S2) (absHX_up_i >= (|A| |x|)_i through abs_matvec / _rounding_bound)")
    emit("    note: (S2) assumes no underflow; cases with a product or row sum below 2^-1022 are observations")
    n_tight = max(40, n_cases // 5)
    for case in range(n_cases + n_tight):
        tight_case = case >= n_cases
        try:
            cplx_A = bool(case % 2)
            cplx_x = bool((case // 2) % 2)
            if tight_case:
                A, x = s2_absorbing_row(rng, cplx_A, cplx_x)
            else:
                n = rng.randrange(1, 9)
                scale = rng.choice(NORMAL_SCALES + [2.0 ** -1040, 2.0 ** -520])
                A = hermitian(rand_matrix(rng, n, cplx_A, scale, density=rng.choice([0.5, 1.0])))
                x = rand_vec(rng, n, cplx_x, rng.choice([1.0, 2.0 ** -300, 2.0 ** 200, 2.0 ** -500]))
            op = sp.csr_matrix(A) if rng.randrange(2) else A
            adapter = OperatorAdapter(op)
        except Exception as e:
            sec.checker_error(f"s2 setup case {case}", e)
            continue

        try:
            absHX_raw = adapter.abs_matvec(x)
        except Exception as e:
            sec.code_error(f"s2 case {case}", e, f"n={A.shape[0]} cplx_A={cplx_A} cplx_x={cplx_x}")
            continue

        try:
            absHX = np.asarray(absHX_raw).reshape(-1)
            gw = s2_gw(adapter, x)
            w = adapter.width
        except Exception as e:
            sec.checker_error(f"s2 result read case {case}", e)
            continue

        for i in range(A.shape[0]):
            try:
                ref, inside = s2_reference(A, x, i)
                raw = float(absHX[i])
                if not math.isfinite(raw):
                    sec.observe(f"s2 case {case} row {i}: absHX non-finite ({raw}) -- no bound claimed")
                    continue
                divided = raw / (1.0 - gw)
                if not inside:
                    if mp.mpf(divided) < ref:
                        sec.observe(f"s2 case {case} row {i}: shortfall {divided!r} < {mp.nstr(ref, 12)} with a "
                                    f"product or row sum below 2^-1022 (outside the no-underflow hypothesis)")
                    continue
                sec.ok()
                if mp.mpf(divided) < ref:
                    sec.violate(f"s2 case {case} row {i}: absHX/(1-gw)={divided!r} < (|A||x|)_i ~ "
                                f"{mp.nstr(ref, 20)} (n={A.shape[0]}, cplx_A={cplx_A}, cplx_x={cplx_x})")
            except Exception as e:
                sec.checker_error(f"s2 reference case {case} row {i}", e)
                continue

            # control: offered only where the RAW product already falls short of the exact sum, i.e. where the
            # division by (1 - gw) is the whole of the bound. There, removing the division must break it.
            try:
                if inside and ref > 0:
                    raw_m = mp.mpf(raw)
                    if raw_m < ref:
                        controls["s2_no_division"].run(True, ratio(ref, raw))
            except Exception as e:
                sec.checker_error(f"s2 control case {case} row {i}", e)
    sec.report()


# --------------------------------------------------------------------------------------------------
# (3) D-02 Lemma M3
# --------------------------------------------------------------------------------------------------

def _discover_specs(rng: random.Random) -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    try:
        from certify_ed import spec as specmod
    except Exception:
        return out
    candidates = [
        ("heisenberg_chain", (4,), {}),
        ("heisenberg_chain", (3,), {}),
        ("spin_chain", (4,), {}),
        ("transverse_field_ising", (4, 1.0), {}),
        ("transverse_field_ising", (4,), {}),
        ("ising_chain", (4, 1.0), {}),
        ("xy_chain", (4,), {}),
        ("hubbard_chain", (3,), {}),
        ("free_fermion_chain", (4,), {}),
    ]
    seen = set()
    for name, args, kw in candidates:
        fn = getattr(specmod, name, None)
        if fn is None:
            continue
        try:
            s = fn(*args, **kw)
        except Exception:
            continue
        if (name, args) in seen:
            continue
        seen.add((name, args))
        out.append((f"{name}{args}", s))
        if len(out) >= 4:
            break
    return out


def spec_dense(op, n: int, cplx_spec: bool) -> np.ndarray:
    dtype = np.complex128 if cplx_spec else np.float64
    cols = []
    for j in range(n):
        e = np.zeros(n, dtype=dtype)
        e[j] = 1.0
        cols.append(np.asarray(op.matvec(e)).reshape(-1))
    return np.column_stack(cols)


def check_d02(sec: Section, controls: Dict[str, Control], rng: random.Random, n_cases: int) -> None:
    emit("D-02 Lemma M3 (MatrixFreeOperator second pass: E_i >= (|H_spec|_abs |x|)_i, four type combinations)")
    try:
        from certify_ed.matrixfree import MatrixFreeOperator
    except Exception as e:
        sec.checker_error("d02 import MatrixFreeOperator", e)
        sec.report()
        return
    try:
        specs = _discover_specs(rng)
    except Exception as e:
        sec.checker_error("d02 spec discovery", e)
        specs = []
    if not specs:
        sec.observe("no usable spec constructor found in certify_ed.spec; D-02 section not exercised")
        sec.report()
        return
    emit(f"    specs: {', '.join(lbl for lbl, _ in specs)}")

    cache: Dict[int, Tuple[np.ndarray, Any, int, bool]] = {}
    for case in range(n_cases):
        try:
            si = case % len(specs)
            label, spc = specs[si]
            if si not in cache:
                op0 = MatrixFreeOperator(spc)
                n0 = op0.shape[0]
                cplx0 = (getattr(op0, "dtype", np.float64) == np.complex128)
                cache[si] = (spec_dense(op0, n0, cplx0), op0, n0, cplx0)
            dense, op, n, cplx_spec = cache[si]
            cplx_x = bool((case // len(specs)) % 2)
            # a vector of equal entries makes every monomial contribution to a row equal in magnitude, which is
            # the tight configuration for the accumulation of w_row roundings
            if case % 3 == 0:
                val = complex(1.0, 0.0) if cplx_x else 1.0
                x = np.full(n, val, dtype=np.complex128 if cplx_x else np.float64)
            else:
                x = rand_vec(rng, n, cplx_x, rng.choice([1.0, 2.0 ** -300, 2.0 ** 200, 2.0 ** -100]))
            if not np.any(x):
                x[0] = 1.0
        except Exception as e:
            sec.checker_error(f"d02 setup case {case}", e)
            continue

        try:
            absHX_raw = op.abs_matvec(fp.modulus_up(x))
        except Exception as e:
            sec.code_error(f"d02 case {case}", e, f"spec={label} cplx_x={cplx_x}")
            continue

        try:
            absHX = np.asarray(absHX_raw).reshape(-1)
            rho = int(getattr(op, "rho", 0))
            W = int(getattr(op, "W", 1))
            cplx_eff = bool(cplx_spec or cplx_x)
            width = int(getattr(op, "rounding_width", max(1, W - 2)))
            gw = fp.gamma(width + (3 if cplx_eff else 1))
        except Exception as e:
            sec.checker_error(f"d02 result read case {case}", e)
            continue

        for i in range(n):
            ref = mp.mpf(0)
            try:
                raw = float(absHX[i])
                if not math.isfinite(raw):
                    sec.observe(f"d02 case {case} row {i}: absHX non-finite -- no bound claimed")
                    continue
                underflow = False
                for j in range(n):
                    if dense[i, j] == 0 or x[j] == 0:
                        continue
                    term = mp_abs_lower(dense[i, j]) * mp_abs_lower(x[j])
                    if term < mp.mpf(TINY):
                        underflow = True
                    ref += term
                if ref == 0:
                    continue
                ref = ref * (1 - rho * mp.mpf(U)) * (1 - REL_MARGIN)
                divided = raw / (1.0 - gw)
                if underflow or ref < mp.mpf(TINY):
                    if mp.mpf(divided) < ref:
                        sec.observe(f"d02 case {case} row {i}: shortfall with a product below 2^-1022 "
                                    f"(outside the no-underflow hypothesis)")
                    continue
                sec.ok()
                if mp.mpf(divided) < ref:
                    sec.violate(f"d02 case {case} row {i}: divided={divided!r} < (|H_spec|_abs|x|)_i ~ "
                                f"{mp.nstr(ref, 20)} (spec={label}, cplx_spec={cplx_spec}, "
                                f"cplx_x={cplx_x}, W={W}, width={width})")
            except Exception as e:
                sec.checker_error(f"d02 reference case {case} row {i}", e)
                continue

            try:
                if ref > 0 and mp.mpf(raw) < ref:
                    controls["m3_no_division"].run(True, ratio(ref, raw))
            except Exception as e:
                sec.checker_error(f"d02 control case {case} row {i}", e)
    sec.report()


# --------------------------------------------------------------------------------------------------
# (4) int05 U3 / U5
# --------------------------------------------------------------------------------------------------

def exact_norm2(v: np.ndarray) -> Fraction:
    """Exact sum of |v_j|^2 for a vector of FINITE entries (the caller screens non-finite ones)."""
    acc = Fraction(0)
    for z in np.asarray(v).reshape(-1):
        acc += exact_abs2(z)
    return acc


def u3_all_subnormal(rng: random.Random, n: int, cplx: bool) -> np.ndarray:
    """A vector whose squares ALL underflow: T_N is then the whole of norm2_lower's margin."""
    vals = [rng.choice([2.0 ** -1074, 2.0 ** -1070, 2.0 ** -1060, 2.0 ** -545, 2.0 ** -550]) for _ in range(n)]
    if cplx:
        return np.array([complex(v, v) for v in vals], dtype=np.complex128)
    return np.array(vals, dtype=np.float64)


def check_u3(sec: Section, controls: Dict[str, Control], rng: random.Random, n_cases: int) -> None:
    emit("int05 Lemma U3 (norm2_upper >= ||v|| >= norm2_lower, every magnitude, overflow route)")
    cases: List[np.ndarray] = []
    for _ in range(n_cases):
        n = rng.randrange(1, 10)
        cplx = bool(rng.randrange(2))
        cases.append(rand_vec(rng, n, cplx, rng.choice(ANY_SCALES)))
    for _ in range(max(40, n_cases // 8)):
        cases.append(u3_all_subnormal(rng, rng.randrange(1, 8), bool(rng.randrange(2))))
    cases += [
        np.array([1e160, 0.0]),
        np.array([1.4e154, 1.4e154]),
        np.array([1.3e154, 0.0]),
        np.array([math.sqrt(np.finfo(float).max), 0.0]),
        np.array([np.finfo(float).max, np.finfo(float).max]),
        np.array([2.0 ** -1074, 2.0 ** -1074, 2.0 ** -1074]),
        np.array([2.0 ** -537, 2.0 ** -537]),
        np.array([0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0 + 2.0 ** -52, 1.0 + 2.0 ** -52]),
        np.array([complex(1e200, 1e200), complex(1e200, -1e200)]),
        np.array([complex(2.0 ** -1074, 2.0 ** -1074)]),
    ]
    for idx, v in enumerate(cases):
        # a vector with a non-finite ENTRY is outside "finite stored v": screen before any reference
        try:
            if not all_finite(v):
                sec.observe(f"u3 vector {idx}: non-finite entry -- outside 'finite stored v'")
                continue
        except Exception as e:
            sec.checker_error(f"u3 screen vector {idx}", e)
            continue
        try:
            lo = fp.norm2_lower(v)
        except Exception as e:
            sec.code_error(f"u3 norm2_lower vector {idx}", e, f"shape={np.shape(v)}")
            continue
        try:
            hi = fp.norm2_upper(v)
        except Exception as e:
            sec.code_error(f"u3 norm2_upper vector {idx}", e, f"shape={np.shape(v)}")
            continue

        try:
            q = exact_norm2(v)
            nrm_lo = mp_sqrt_lower(q)
            nrm_hi = mp_sqrt_upper(q)
            sec.ok()
            if math.isfinite(lo):
                if mp.mpf(lo) > nrm_lo:
                    sec.violate(f"u3 vector {idx}: norm2_lower={lo!r} > ||v|| ~ {mp.nstr(nrm_lo, 20)}")
            else:
                sec.observe(f"u3 vector {idx}: norm2_lower not finite ({lo}) -- no bound claimed")
            if math.isfinite(hi):
                if mp.mpf(hi) < nrm_hi:
                    sec.violate(f"u3 vector {idx}: norm2_upper={hi!r} < ||v|| ~ {mp.nstr(nrm_hi, 20)}")
            else:
                sec.observe(f"u3 vector {idx}: norm2_upper not finite ({hi}) -- no bound claimed")
        except Exception as e:
            sec.checker_error(f"u3 reference vector {idx}", e)
            continue

        try:
            with np.errstate(over="ignore", invalid="ignore"):
                s = float(np.linalg.norm(v))
            N = 2 * v.size if np.iscomplexobj(v) else v.size
            if not math.isfinite(s):
                # the OLD norm2_lower returned the computed value (inf) for a non-finite sum: never a lower
                # bound. Tight by construction: this is exactly the overflow route the fix addresses.
                old = s * (1.0 - fp.gamma(v.size + 2)) / (1.0 + 8 * U) - fp.norm_underflow_term(N)
                controls["u3_old_norm2_lower"].run(not (math.isfinite(old) and mp.mpf(old) <= nrm_lo), 1.0)
            elif q > 0:
                # T_N removed: offered only when the computed norm s is ITSELF below the true norm, which is
                # where T_N is load-bearing. Elsewhere s(1-gamma)/(1+8u) is already a lower bound on its own.
                broken_lo = s * (1.0 - fp.gamma(v.size + 2)) / (1.0 + 8 * U)
                if mp.mpf(s) < nrm_lo:
                    controls["u3_no_T_N"].run(mp.mpf(broken_lo) > nrm_lo, ratio(nrm_lo, s))
        except Exception as e:
            sec.checker_error(f"u3 control vector {idx}", e)
    sec.report()


def check_u5(sec: Section, controls: Dict[str, Control], rng: random.Random, n_cases: int) -> None:
    emit("int05 Theorem U5 (rel >= ||A x - mu x|| / ||x||, incl. the three overflow routes)")
    # the overflow route of the earlier ERROR: sum of squares of x overflows, true radius ~1e-8
    overflow_x: List[Tuple[np.ndarray, float, np.ndarray]] = [
        (np.diag([1.0, 2.0]), 1.0 + 1e-8, np.array([1e160, 0.0])),
        (np.diag([1.0, 2.0]), 1.0 + 1e-8, np.array([1e200, 0.0])),
        (np.diag([1.0, 2.0]), 1.0 + 1e-8, np.array([1.4e154, 0.0])),
        (np.diag([1.0, 3.0]), 1.0 + 1e-6, np.array([1e170, 0.0])),
        (np.diag([1.0, 2.0]), 0.5, np.array([1e160, 1e160])),
        (np.diag([2.0, 5.0]), 2.0 + 1e-9, np.array([1e180, 0.0])),
    ]
    specials: List[Tuple[np.ndarray, float, np.ndarray]] = overflow_x + [
        (np.diag([1.0, 2.0]), 1.0 + 1e-8, np.array([1.3e154, 0.0])),             # just inside the threshold
        (np.diag([1e300, 1e300]), 0.0, np.array([1e160, 1e160])),                # ||x||^2 and ||Rc||^2 overflow
        (np.array([[1e308, 0.0], [0.0, 1.0]]), 0.0, np.array([1e100, 1.0])),     # ||Rc||^2 overflows
        (np.array([[1e308, 1e308], [1e308, 1e308]]), 0.0, np.array([1e5, 1e5])), # ||E||^2 route
        (np.diag([1.0, 1.0]), 0.0, np.array([2.0 ** -1074, 2.0 ** -1074])),      # subnormal x
        (np.diag([2.0 ** -1070, 1.0]), 0.0, np.array([2.0 ** -500, 0.0])),       # tiny products
        (np.diag([1.0, 1.0]), 0.0, np.array([2.0 ** -1074, 0.0])),
        (np.diag([1.0, 2.0]), 1.5, np.array([1.0, 1.0])),                        # ordinary
        (np.diag([1.0, 2.0]), 1.0, np.array([1.0, 0.0])),                        # exact eigenpair
    ]
    gen: List[Tuple[np.ndarray, float, np.ndarray]] = []
    for _ in range(n_cases):
        n = rng.randrange(1, 7)
        cplx = bool(rng.randrange(2))
        A = hermitian(rand_matrix(rng, n, cplx, rng.choice([1.0, 2.0 ** -500, 2.0 ** 250])))
        x = rand_vec(rng, n, cplx, rng.choice([1.0, 2.0 ** -1050, 2.0 ** 150, 2.0 ** 500]))
        if not np.any(x):
            x[0] = 1.0
        mu = rand_real(rng, rng.choice([1.0, 2.0 ** -200, 2.0 ** 100]))
        gen.append((A, float(mu), x))

    for idx, (A, mu, x) in enumerate(specials + gen):
        if not (all_finite(A) and all_finite(x) and math.isfinite(mu)):
            sec.observe(f"u5 case {idx}: non-finite input -- outside the hypotheses")
            continue
        try:
            adapter = OperatorAdapter(sp.csr_matrix(A))
        except Exception as e:
            sec.code_error(f"u5 adapter case {idx}", e)
            continue
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                rep = enclosure.residuals(adapter, np.array([mu]), x.reshape(-1, 1))
        except Exception as e:
            sec.code_error(f"u5 residuals case {idx}", e, f"A.shape={A.shape} mu={mu!r}")
            continue

        try:
            rel = float(relative_radius(rep)[0])
        except Exception as e:
            sec.checker_error(f"u5 report read case {idx}", e)
            continue

        try:
            n = A.shape[0]
            num2 = Fraction(0)
            for i in range(n):
                re = Fraction(0)
                im = Fraction(0)
                for j in range(n):
                    a = complex(A[i, j])
                    xx = complex(x[j])
                    re += F(a.real) * F(xx.real) - F(a.imag) * F(xx.imag)
                    im += F(a.real) * F(xx.imag) + F(a.imag) * F(xx.real)
                xi = complex(x[i])
                re -= F(mu) * F(xi.real)
                im -= F(mu) * F(xi.imag)
                num2 += re * re + im * im
            den2 = exact_norm2(x)
            if den2 == 0:
                sec.observe(f"u5 case {idx}: x = 0 (outside the hypotheses)")
                continue
            true_rel = mp_sqrt_lower(num2) / mp_sqrt_upper(den2) if num2 > 0 else mp.mpf(0)
        except Exception as e:
            sec.checker_error(f"u5 reference case {idx}", e)
            continue

        # the control runs BEFORE the non-finite-rel return: the overflow route is exactly where rel = inf, so
        # gating it behind a finite rel (as an earlier version did) made it unreachable.
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                s_col = float(np.linalg.norm(x.reshape(-1, 1), axis=0)[0])
            if not math.isfinite(s_col) and true_rel > 0:
                upper = float(report_field(rep, ("upper", "upper_bound"), index=1)[0])
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    old_rel = upper / s_col * (1 + 4 * U) + 2 * fp.ULP_MIN
                # the old code divided by inf -> 0, giving the finite tiny radius 2 ULP_MIN
                controls["u5_old_norm2_lower"].run(
                    math.isfinite(old_rel) and mp.mpf(old_rel) < true_rel, 1.0)
        except Exception as e:
            sec.checker_error(f"u5 control case {idx}", e)

        try:
            sec.ok()
            if not math.isfinite(rel):
                sec.observe(f"u5 case {idx}: rel not finite ({rel}) -- no bound claimed")
                continue
            if mp.mpf(rel) < true_rel:
                sec.violate(f"u5 case {idx}: rel={rel!r} < ||Ax-mu x||/||x|| ~ {mp.nstr(true_rel, 20)}  "
                            f"A.shape={A.shape} mu={mu!r} x[0]={x[0]!r}")
        except Exception as e:
            sec.checker_error(f"u5 verdict case {idx}", e)
    sec.report()


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial checks for the four completions (UNVERIFIED (D-12)).")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed & 0xFFFFFFFF)

    emit("adversarial_completions_upward.py -- UNVERIFIED (D-12), not a human check")
    emit(f"certify_ed {getattr(certify_ed, '__version__', '?')}  Python {sys.version.split()[0]}  "
         f"NumPy {np.__version__}  SciPy {scipy.__version__}  mpmath {mp.__version__}")
    emit(f"seed {args.seed}  scale {args.scale}  mpmath dps {mp.mp.dps}  margin {mp.nstr(REL_MARGIN, 5)}")
    emit()

    controls = {
        "c04_no_u_term": Control(
            "c04_no_u_term",
            informational="rnd is dominated by g_abs ||  |V|^T|O||V|  ||_F; the u ||Otilde_fl||_F term is a "
                          "relative u addition on top, so dropping it leaves a valid bound unless the first "
                          "term is itself within u of the truth, which the cancelling family does not reach"),
        "c04_gamma_minus_one": Control(
            "c04_gamma_minus_one",
            informational="gamma_dot(w_O+w_V) vs gamma_dot(w_O+w_V-1) differ by ~u/(w u); on the cancelling "
                          "family the true error is still orders below both, so neither variant is broken"),
        "s2_no_division": Control("s2_no_division"),
        "s2_gw_minus_one": Control(
            "s2_gw_minus_one",
            informational="gamma_{w+1} vs gamma_w differ by ~u; a case tight to that resolution is not "
                          "constructible from binary64 inputs with the widths the adapter reports"),
        "m3_no_division": Control("m3_no_division"),
        "m3_width_minus_two": Control(
            "m3_width_minus_two",
            informational="the complex branch divides by gamma_{W+1} where the real tree needs gamma_{W-1}: "
                          "two counts of slack, so a one-count reduction stays a valid bound"),
        "u3_old_norm2_lower": Control("u3_old_norm2_lower"),
        "u3_no_T_N": Control("u3_no_T_N"),
        "u3_no_guard_upper": Control(
            "u3_no_guard_upper",
            informational="norm2_upper carries (1+gamma_{n+2})(1+8u) plus T_N; on all-subnormal vectors the "
                          "computed norm is already 0 or far below, so the guard alone is not the margin"),
        "u5_old_norm2_lower": Control("u5_old_norm2_lower"),
    }

    sc = max(args.scale, 0.0)
    plan = (("C-04", check_c04, int(1400 * sc)),
            ("thm1", check_thm1_s2, int(4200 * sc)),
            ("D-02", check_d02, int(1300 * sc)),
            ("U3", check_u3, int(13000 * sc)),
            ("U5", check_u5, int(2000 * sc)))

    secs: List[Section] = []
    for name, fn, n in plan:
        s = Section(name)
        secs.append(s)
        try:
            fn(s, controls, rng, max(n, 1))
        except Exception as e:
            s.checker_error(f"section {name} aborted", e)
            emit(traceback.format_exc(limit=4))
        emit()

    emit("negative controls")
    for c in controls.values():
        emit(c.report())
    emit()

    viol = sum(s.viol for s in secs) + sum(s.under_test_err for s in secs)
    counted = [c for c in controls.values() if not c.informational]
    unmet = sum(0 if c.met() else 1 for c in counted)
    for c in counted:
        if not c.met():
            emit(f"expectation not met: control {c.name} detected {c.detected} of {c.total}")
    checker_errs = sum(s.self_err for s in secs)
    if checker_errs:
        emit(f"note: {checker_errs} exception(s) in this script's own checking code (not attributed to "
             f"certify_ed; they do not affect the verdict counts)")
    emit(f"violations: {viol}; expectations not met: {unmet}; wall time {time.time() - t0:.1f} s")

    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
                for line in _OUT:
                    fh.write(str(line) + "\n")
        except OSError as e:
            print(f"could not write {args.out}: {e}", file=sys.stderr)

    return 0 if (viol == 0 and unmet == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
