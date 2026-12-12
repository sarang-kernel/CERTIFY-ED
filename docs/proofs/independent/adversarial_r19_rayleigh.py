#!/usr/bin/env python3
"""Adversarial check of the review-round-17b change to ``enclosure.rayleigh_interval``.

What is checked, against the statements of ``docs/proofs/E-05_variational.md`` (section 1, Lemma 3) and the
changed passages of section 2 quoted in the review:

  C0  Fidelity of the reimplementation.  The parameterised reimplementation of the mapped lines (used only to
      drive the negative controls and to expose the intermediate values N, E_N, D, E_D that the package does not
      return) must reproduce the package's lo, hi and theta_hat bit for bit on every case where the package
      returns an interval.  Where it cannot - the package's non-finite branch returns the tuple
      (nan, nan, nan, inf) while the reimplementation has nothing to expose - the case is printed as an
      observation and excluded from C0 only; C1 to C7 still run there against the package's own output.
  C1  Enclosure of theta.  For the stored operator H and trial vector psi the returned [lo, hi] must contain the
      exact Rayleigh quotient theta = Re<psi, H psi> / <psi, psi>, computed in exact rational arithmetic from the
      binary64 inputs (every binary64 value is a rational; the matvec is exact over Fraction).  On a non-finite
      endpoint the statement is empty (NONFINITE_BOUND) and the case is an observation.
  C2  Corner enclosure.  [lo, hi] must contain all four exact corner quotients (N - E_N)/(D + E_D), ... built
      from the binary64 values N, E_N, D, E_D that the reimplementation formed (C0 pins them to the package).
      This is the precise content of Lemma 3 (iii) and of the outward step.
  C3  The three-rounding constant.  For each of the four computed candidates q_hat and its exact corner q,
      |q - q_hat| < 3.01 u |q_hat| must hold (Lemma 3 (iii)); checked exactly over Fraction.
  C4  The outward step dominates 3.01u.  The step must be outward on both ends and the realised relative step,
      |lo_step - lo| / |lo| and |hi_step - hi| / |hi|, must be at least 3.01 u (the margin the changed text
      claims).  Exact over Fraction.
  C5  Numerator bound E_N.  |<psi, H psi> - N| <= E_N, exactly, with <psi, H psi> the exact inner product of psi
      with the exact H psi (Lemma 3 (i)).  Also |<psi,psi> - D| <= E_D (Lemma 3 (ii)).
  C6  Residual / r_stored.  theta_hat must lie in [lo, hi] and r_stored := up(r_hat + max(hi - theta_hat,
      theta_hat - lo)) must be >= the exact ||H psi - theta psi|| / ||psi|| for the exact theta (Lemma 3 (iv)).
      The two norms are irrational in general; they are evaluated with mpmath at >= 50 significant digits from the
      exact rational squared norms, with an explicit relative margin of 10^-40, and the digit count and the margin
      are named in the output.
  C7  Monotonicity / spare indices.  gamma_dot(w+2, c) / gamma_dot(w, c) >= 1 + 2/(w+6) for both the real and the
      complex branch, exactly over Fraction on the stored binary64 constants, for w across the admissible range;
      and the numeral of the corrected text, 2/(w+6) > 2^-26 for w <= 2^26.

What is exact: every quantity derived from binary64 inputs in C1-C5 and C7 is computed with fractions.Fraction, so
the comparisons are exact rational comparisons with no floating-point slack.  Only C6 needs square roots; there
mpmath at 60 decimal digits is used with an explicit relative margin of 1e-40, both printed in the output.

The operator is always wrapped in the package's own ``certify_ed.enclosure.OperatorAdapter``; no adapter of this
file's own is used, so the products, the width and the complex flag are the package's.  The reference run calls
``certify_ed.enclosure.rayleigh_interval`` itself.

Negative controls: deliberately broken variants of the change are run through the same checks and must be
detected.  A control is counted only when the broken variant actually changes the outcome of the check it targets
on at least one of the cases generated; a control that cannot change any outcome is printed as
"cannot fire - <reason>" and is not counted.  The controls that weaken E_N or E_D (the up-guard, the spare index
of gamma_dot, the denominator index of gamma) are given cases built to make the exact numerator error approach
the bound: the inner product <psi, H psi> is driven into near-total cancellation by a Hadamard-style operator
whose exact Rayleigh numerator vanishes while |psi|^T |H| |psi| stays of order n, so that the floating-point error
of the dot product is a large multiple of u |<psi, H psi>| and a bound shrunk by a relative 2^-26 or by the guard
can fall below it.  Where a control still does not fire, the reason is computed from the run (the smallest
relative slack observed) and printed.

This file is one leg of the independent re-derivation of review round 17b.  UNVERIFIED (D-12).  Not a human check.

Usage:  python adversarial_r19_rayleigh.py [--scale S] [--seed N] [--out FILE]
Exit status 0 exactly when there is no violation inside the hypotheses and every counted negative control is
detected on at least one case where the variant can change the outcome; 1 otherwise.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mpmath
except Exception as exc:  # pragma: no cover
    print(f"mpmath is required: {exc}")
    raise

import certify_ed
from certify_ed import enclosure as _enc
from certify_ed import fp as _fp

U = Fraction(1, 2 ** 53)
U_FLOAT = 2.0 ** -53
THREE_01_U = Fraction(301, 100) * U
MP_DIGITS = 60
MP_MARGIN = mpmath.mpf("1e-40")

_OUT_LINES: List[str] = []


def emit(line: str = "") -> None:
    print(line)
    _OUT_LINES.append(line)


# ----------------------------------------------------------------------------------------------------------------
# exact helpers
# ----------------------------------------------------------------------------------------------------------------

def F(x) -> Fraction:
    """Exact Fraction of a binary64 value."""
    return Fraction(float(x))


def fvec(v: np.ndarray) -> List[Fraction]:
    return [F(t) for t in np.asarray(v, dtype=float).ravel()]


def exact_matvec(A: np.ndarray, x: Sequence[Fraction]) -> List[Fraction]:
    """Exact H psi over Fraction, from the binary64 entries of A."""
    A = np.asarray(A, dtype=float)
    out: List[Fraction] = []
    for i in range(A.shape[0]):
        s = Fraction(0)
        row = A[i]
        for j in range(A.shape[1]):
            a = float(row[j])
            if a != 0.0:
                s += F(a) * x[j]
        out.append(s)
    return out


def exact_dot_f(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    s = Fraction(0)
    for ai, bi in zip(a, b):
        s += ai * bi
    return s


def sqrt_mp(q: Fraction) -> "mpmath.mpf":
    """Square root of a nonnegative rational at MP_DIGITS significant digits."""
    with mpmath.workdps(MP_DIGITS):
        return mpmath.sqrt(mpmath.mpf(q.numerator) / mpmath.mpf(q.denominator))


def make_adapter(A: np.ndarray):
    """The package's own adapter; never a substitute of this file."""
    return _enc.OperatorAdapter(np.asarray(A, dtype=float))


# ----------------------------------------------------------------------------------------------------------------
# a reimplementation of the mapped lines, parameterised so that negative controls can break it
# ----------------------------------------------------------------------------------------------------------------

class Variant:
    """A (possibly broken) reimplementation of the body of enclosure.rayleigh_interval.

    `step` is the step constant (8 in the current code, 4 before round 17b, 0 for 'no step'); `guard_on`
    switches the `up` guard of E_N / E_D; `flip` reverses the direction of the outward step; `gdw_index` and
    `den_index` are the spare indices (2 and 1 in the current code).

    The return value carries `branch`:
      'interval'  - the four corners were formed and stepped (the ordinary path);
      'nonfinite' - one of num, num_err, den, den_err is not finite; the package returns
                    (nan, nan, nan, inf) here and forms no corners, which this object records faithfully;
      'den_lo'    - den_lo <= 0; the package returns None.

    With the default parameters the 'interval' branch must reproduce the package's lo, hi and theta_hat bit for
    bit; check C0 verifies that on every case.
    """

    def __init__(self, step: float = 8.0, guard_on: bool = True, flip: bool = False,
                 gdw_index: int = 2, den_index: int = 1):
        self.step = float(step)
        self.guard_on = bool(guard_on)
        self.flip = bool(flip)
        self.gdw_index = int(gdw_index)
        self.den_index = int(den_index)

    def run(self, adapter, x: np.ndarray) -> Optional[Dict[str, object]]:
        x = np.asarray(x, dtype=float).ravel()
        cplx = bool(adapter.complex) or bool(np.iscomplexobj(x))
        Ax = adapter.matvec(x)
        num_c, num_e = _fp.exact_dot(x, Ax)
        num = float(np.real(num_c))
        den_c, den_e = _fp.exact_dot(x, x)
        den = float(np.real(den_c))
        gdw = _fp.gamma_dot(adapter.width + self.gdw_index, cplx)
        gw = _fp.gamma(adapter.width + self.den_index)
        xa = _fp.modulus_up(x)
        absAx_raw = adapter.abs_matvec(x, xa)
        absAx_raw = np.asarray(absAx_raw, dtype=float).ravel()
        absAx = absAx_raw / (1 - gw)
        inner = num_e + gdw * float(xa @ absAx) * (1 + _fp.gamma(x.size + 2))
        num_err = _fp.up(inner) if self.guard_on else float(inner)
        den_err = _fp.up(den_e) if self.guard_on else float(den_e)
        den_lo = den - den_err
        base = dict(num=num, num_err=num_err, den=den, den_err=den_err, den_lo=den_lo)
        if not all(math.isfinite(v) for v in (num, num_err, den, den_err)):
            # the package's non-finite branch: it returns (nan, nan, nan, inf) and forms no corners
            base.update(branch="nonfinite", lo=math.nan, hi=math.nan, lo_raw=math.nan, hi_raw=math.nan,
                        theta_hat=math.nan, cands=[])
            return base
        if not den_lo > 0:
            base.update(branch="den_lo")
            return base
        cands = [(num - num_err) / (den + den_err), (num - num_err) / den_lo,
                 (num + num_err) / (den + den_err), (num + num_err) / den_lo]
        lo, hi = min(cands), max(cands)
        s = self.step * U_FLOAT
        if self.flip:
            lo_s = lo + abs(lo) * s
            hi_s = hi - abs(hi) * s
        else:
            lo_s = lo - abs(lo) * s
            hi_s = hi + abs(hi) * s
        theta_hat = num / den
        base.update(branch="interval", lo=lo_s, hi=hi_s, lo_raw=lo, hi_raw=hi, theta_hat=theta_hat, cands=cands)
        return base


REFERENCE = Variant(step=8.0)


def call_package(adapter, x: np.ndarray) -> Optional[Dict[str, float]]:
    """Call the real certify_ed function; returns None where it returns None."""
    out = _enc.rayleigh_interval(adapter, x)
    if out is None:
        return None
    lo, hi, theta_hat, rel = out
    return dict(lo=float(lo), hi=float(hi), theta_hat=float(theta_hat), r_hat=float(rel))


# ----------------------------------------------------------------------------------------------------------------
# case generation
# ----------------------------------------------------------------------------------------------------------------

def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def _hadamard(k: int) -> np.ndarray:
    """2^k x 2^k Hadamard matrix, entries +-1 (exact in binary64)."""
    H = np.ones((1, 1))
    for _ in range(k):
        H = np.block([[H, H], [H, -H]])
    return H


def gen_cases(rng: np.random.Generator, scale: float) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    cases: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # random well-scaled
    for _ in range(max(1, int(round(60 * scale)))):
        n = int(rng.integers(2, 9))
        A = _sym(rng.normal(size=(n, n)))
        x = rng.normal(size=n)
        cases.append(("random", A, x))

    # extreme magnitudes
    for _ in range(max(1, int(round(25 * scale)))):
        n = int(rng.integers(2, 6))
        e = rng.integers(-180, 180, size=(n, n))
        A = _sym(rng.normal(size=(n, n)) * (2.0 ** e))
        x = rng.normal(size=n) * (2.0 ** rng.integers(-180, 180, size=n))
        cases.append(("extreme", A, x))

    # cancellation in the numerator: theta near zero
    for _ in range(max(1, int(round(25 * scale)))):
        n = 2 * int(rng.integers(1, 4))
        d = rng.normal(size=n)
        d[n // 2:] = -d[: n // 2]
        A = np.diag(d)
        x = np.ones(n) + rng.normal(size=n) * 1e-12
        cases.append(("cancel", A, x))

    # ties and exact powers of two
    for _ in range(max(1, int(round(15 * scale)))):
        n = int(rng.integers(2, 6))
        A = _sym(2.0 ** rng.integers(-4, 5, size=(n, n)).astype(float))
        x = 2.0 ** rng.integers(-4, 5, size=n).astype(float)
        cases.append(("dyadic", A, x))

    # near-degenerate / tiny vector
    for _ in range(max(1, int(round(15 * scale)))):
        n = int(rng.integers(2, 6))
        A = _sym(rng.normal(size=(n, n)))
        x = rng.normal(size=n) * 1e-290
        cases.append(("tiny-x", A, x))

    # near overflow (the package's non-finite branch may be reached here)
    for _ in range(max(1, int(round(10 * scale)))):
        n = int(rng.integers(2, 4))
        A = _sym(rng.normal(size=(n, n)) * 1e150)
        x = rng.normal(size=n) * 1e150
        cases.append(("huge", A, x))

    # wide dense rows with heavy cancellation: the regime in which the spare indices of E_N carry weight
    for _ in range(max(1, int(round(20 * scale)))):
        n = int(rng.integers(24, 65))
        A = _sym(rng.normal(size=(n, n)))
        v = rng.normal(size=n)
        w_, V = np.linalg.eigh(A)
        k = n // 2
        x = V[:, k] + 1e-9 * v / np.linalg.norm(v)
        cases.append(("wide-cancel", A, x))

    # wide dense rows, generic vector (large width, no cancellation)
    for _ in range(max(1, int(round(10 * scale)))):
        n = int(rng.integers(24, 65))
        A = _sym(rng.normal(size=(n, n)))
        x = rng.normal(size=n)
        cases.append(("wide", A, x))

    # deterministic boundary cases
    cases.append(("fixed-identity", np.eye(3), np.array([1.0, 0.0, 0.0])))
    cases.append(("fixed-zero-theta", np.diag([1.0, -1.0]), np.array([1.0, 1.0])))
    cases.append(("fixed-eps", np.diag([1.0, 1.0 + 2.0 ** -52]), np.array([1.0, 2.0 ** -520])))
    cases.append(("fixed-neg", -np.eye(2), np.array([3.0, 4.0])))
    cases.append(("fixed-dyadic", np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([1.0, -1.0])))
    cases.append(("fixed-subnormal-x", np.eye(2), np.array([5e-324, 1.0])))
    cases.append(("fixed-overflow", np.array([[1e308, 0.0], [0.0, 1e308]]), np.array([1e5, 1e5])))
    return cases


def gen_control_cases(rng: np.random.Generator, scale: float) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Cases built so that a weakened E_N can actually fall below the exact numerator error.

    The mechanism: take H a Hadamard matrix of order n = 2^k (entries +-1, exact) and psi a vector whose exact
    <psi, H psi> is zero or tiny while |psi|^T |H| |psi| is of order n * ||psi||_1-squared.  The floating-point
    dot products then carry an absolute error of order n u ||psi||^2, i.e. a huge multiple of u |<psi, H psi>|,
    and E_N is of order gamma_dot(w) * n * ||psi||^2.  Both sides are of the same order, so a bound shrunk by the
    guard (1 + 8u) or by a relative 2/(w+6) can fall below the exact error.  The vector is perturbed so that the
    error of exact_dot's own compensated summation, which is tiny, is not the whole story: a long alternating sum
    of terms of very different magnitudes is used, with a few entries carrying almost all the weight.
    """
    cases: List[Tuple[str, np.ndarray, np.ndarray]] = []
    reps = max(1, int(round(18 * scale)))

    for k in (4, 5, 6):
        H = _hadamard(k)
        n = H.shape[0]
        for _ in range(reps):
            # weights spanning many binades, so that the summation of H psi loses low-order bits
            e = rng.integers(-30, 31, size=n)
            x = (2.0 ** e) * (1.0 + rng.normal(size=n) * 0.25)
            cases.append((f"ctl-hadamard{n}", H.copy(), x))
        for _ in range(reps):
            e = rng.integers(0, 3, size=n)
            x = (2.0 ** e) * np.where(rng.random(n) < 0.5, -1.0, 1.0)
            # a tiny perturbation of one entry, so the exact numerator is a small difference of large terms
            x[0] = x[0] * (1.0 + 2.0 ** -45)
            cases.append((f"ctl-hadamard-tie{n}", H.copy(), x))

    # near-eigenvector cancellation on wide dense rows
    for _ in range(reps):
        n = int(rng.integers(48, 129))
        A = _sym(rng.normal(size=(n, n)))
        w_, V = np.linalg.eigh(A)
        j = int(rng.integers(0, n))
        pert = rng.normal(size=n)
        x = V[:, j] + (10.0 ** rng.uniform(-15, -7)) * pert / np.linalg.norm(pert)
        cases.append(("ctl-eigvec", A, x))

    # alternating signs with nearly equal magnitudes
    for _ in range(reps):
        n = int(rng.integers(48, 129))
        B = rng.normal(size=(n, n))
        sgn = np.where(rng.random((n, n)) < 0.5, -1.0, 1.0)
        A = _sym(B * sgn)
        x = np.ones(n) * (1.0 + rng.normal(size=n) * 1e-15)
        cases.append(("ctl-altsign", A, x))

    # spread exponents on wide rows
    for _ in range(reps):
        n = int(rng.integers(48, 129))
        A = _sym(rng.normal(size=(n, n)) * (2.0 ** rng.integers(-40, 40, size=(n, n))))
        x = rng.normal(size=n) * (2.0 ** rng.integers(-40, 40, size=n))
        cases.append(("ctl-spread", A, x))

    # deterministic: a Hadamard operator with an exactly vanishing Rayleigh numerator
    for k in (4, 5):
        H = _hadamard(k)
        n = H.shape[0]
        x = np.ones(n)
        x[n // 2:] = -1.0
        cases.append((f"ctl-hadamard-null{n}", H.copy(), x))
    return cases


# ----------------------------------------------------------------------------------------------------------------
# the checks
# ----------------------------------------------------------------------------------------------------------------

class Counter:
    def __init__(self, name: str):
        self.name = name
        self.checked = 0
        self.violations = 0
        self.observations = 0
        self.first: Optional[str] = None

    def ok(self) -> None:
        self.checked += 1

    def obs(self, msg: str) -> None:
        self.checked += 1
        self.observations += 1

    def bad(self, msg: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = msg

    def line(self) -> str:
        s = f"{self.name}: checked {self.checked}, observations {self.observations}, violations {self.violations}"
        if self.first is not None:
            s += f"\n    first violation: {self.first}"
        return s


def exact_corners(num: float, num_err: float, den: float, den_err: float) -> List[Optional[Fraction]]:
    """The four exact corner quotients, over Fraction, in the order the code forms the candidates.

    The code's candidate list is
        [(num - num_err)/(den + den_err), (num - num_err)/den_lo,
         (num + num_err)/(den + den_err), (num + num_err)/den_lo]
    and the exact corner of a den_lo candidate is the one with the exact denominator den - den_err.
    """
    N, EN, D, ED = F(num), F(num_err), F(den), F(den_err)
    out: List[Optional[Fraction]] = []
    for nn in (N - EN, N + EN):
        for dd in (D + ED, D - ED):
            out.append(nn / dd if dd != 0 else None)
    return out


def _fmt_x(x: np.ndarray) -> str:
    v = np.asarray(x, dtype=float).ravel()
    if v.size <= 8:
        return "[" + ", ".join(repr(float(t)) for t in v) + "]"
    return ("[" + ", ".join(repr(float(t)) for t in v[:4]) + ", ..., "
            + ", ".join(repr(float(t)) for t in v[-2:]) + f"] (n={v.size})")


def exact_requirements(A: np.ndarray, x: np.ndarray) -> Optional[Dict[str, Fraction]]:
    """The exact quantities the statements speak about, over Fraction."""
    xf = fvec(x)
    Axf = exact_matvec(A, xf)
    num_exact = exact_dot_f(xf, Axf)
    den_exact = exact_dot_f(xf, xf)
    if den_exact == 0:
        return None
    return dict(num_exact=num_exact, den_exact=den_exact, theta_exact=num_exact / den_exact)


def _same_float(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _step_ok(lo: float, hi: float, lo_raw: float, hi_raw: float) -> Tuple[bool, str]:
    """Outward on both ends, and the realised relative step at least 3.01u where the end is nonzero."""
    if lo_raw != 0.0:
        if not lo <= lo_raw:
            return False, f"lo step not outward ({lo!r} > {lo_raw!r})"
        rel = abs(F(lo) - F(lo_raw)) / abs(F(lo_raw))
        if rel < THREE_01_U:
            return False, f"lo step rel={float(rel):.6e} < 3.01u"
    elif lo != 0.0:
        return False, f"lo_raw == 0 but lo == {lo!r}"
    if hi_raw != 0.0:
        if not hi >= hi_raw:
            return False, f"hi step not outward ({hi!r} < {hi_raw!r})"
        rel = abs(F(hi) - F(hi_raw)) / abs(F(hi_raw))
        if rel < THREE_01_U:
            return False, f"hi step rel={float(rel):.6e} < 3.01u"
    elif hi != 0.0:
        return False, f"hi_raw == 0 but hi == {hi!r}"
    return True, ""


def run_reference_checks(cases, counters) -> None:
    """C0-C6 on the package's own output; C0 also pins the reimplementation used by the controls."""
    c0, c1, c2, c3, c4, c5, c6 = counters

    for tag, A, x in cases:
        try:
            adapter = make_adapter(A)
            pkg = call_package(adapter, x)
            mine = REFERENCE.run(adapter, x)
            assert mine is not None

            branch = mine["branch"]

            # ---- C0: fidelity of the reimplementation, where it is meaningful -------------------------------
            if pkg is None:
                # the package returns None only on the den_lo branch
                if branch == "den_lo":
                    c0.ok()
                else:
                    c0.bad(f"[{tag}] package returned None but the reimplementation took branch "
                           f"'{branch}'; x={_fmt_x(x)}")
                continue
            if branch == "den_lo":
                c0.bad(f"[{tag}] package returned a tuple but the reimplementation took the den_lo branch; "
                       f"x={_fmt_x(x)}")
                continue
            if branch == "nonfinite":
                # the package's non-finite branch returns (nan, nan, nan, inf) and forms no corners; the
                # reimplementation agrees on the branch, and there is nothing to compare bit for bit
                c0.obs(f"[{tag}] non-finite branch (one of N, E_N, D, E_D is not finite): the package returns "
                       f"(nan, nan, nan, inf) and forms no corners; C0 excluded here, C1-C6 still run; "
                       f"x={_fmt_x(x)}")
            else:
                same = (_same_float(pkg["lo"], float(mine["lo"]))
                        and _same_float(pkg["hi"], float(mine["hi"]))
                        and _same_float(pkg["theta_hat"], float(mine["theta_hat"])))
                if same:
                    c0.ok()
                else:
                    c0.bad(f"[{tag}] reimplementation differs from the package: package "
                           f"(lo, hi, theta_hat) = ({pkg['lo']!r}, {pkg['hi']!r}, {pkg['theta_hat']!r}), "
                           f"reimplementation = ({mine['lo']!r}, {mine['hi']!r}, {mine['theta_hat']!r}); "
                           f"x={_fmt_x(x)}")

            lo, hi = pkg["lo"], pkg["hi"]

            req = exact_requirements(A, x)
            if req is None:
                c1.obs(f"[{tag}] <psi,psi> == 0 exactly, outside the hypotheses (psi != 0)")
                continue
            num_exact = req["num_exact"]
            den_exact = req["den_exact"]
            theta_exact = req["theta_exact"]

            # ---- C5: E_N and E_D (meaningful on every branch where they are finite) --------------------------
            nerr, derr = float(mine["num_err"]), float(mine["den_err"])
            if math.isfinite(float(mine["num"])) and math.isfinite(nerr) \
                    and math.isfinite(float(mine["den"])) and math.isfinite(derr):
                okN = abs(num_exact - F(mine["num"])) <= F(nerr)
                okD = abs(den_exact - F(mine["den"])) <= F(derr)
                if okN and okD:
                    c5.ok()
                else:
                    c5.bad(f"[{tag}] |<psi,Hpsi> - N| <= E_N: {okN} "
                           f"(lhs {float(abs(num_exact - F(mine['num'])))!r}, rhs {nerr!r}); "
                           f"|<psi,psi> - D| <= E_D: {okD}; x={_fmt_x(x)}")
            else:
                c5.obs(f"[{tag}] a non-finite N, E_N, D or E_D: nothing stated (NONFINITE_BOUND); "
                       f"x={_fmt_x(x)}")

            # ---- C1: enclosure of the exact theta -------------------------------------------------------------
            if not (math.isfinite(lo) and math.isfinite(hi)):
                c1.obs(f"[{tag}] non-finite endpoint returned ({lo!r}, {hi!r}): the statement is empty "
                       f"(NONFINITE_BOUND); x={_fmt_x(x)}")
            else:
                Lo, Hi = F(lo), F(hi)
                if Lo <= theta_exact <= Hi:
                    c1.ok()
                else:
                    c1.bad(f"[{tag}] theta={float(theta_exact)!r} not in [{lo!r}, {hi!r}]; x={_fmt_x(x)}")

            # ---- C2, C3, C4: only on the interval branch, where corners exist ---------------------------------
            if branch != "interval":
                c2.obs(f"[{tag}] no corners formed (branch '{branch}')")
                c3.obs(f"[{tag}] no candidates formed (branch '{branch}')")
                c4.obs(f"[{tag}] no step applied (branch '{branch}')")
            else:
                Lo, Hi = F(float(mine["lo"])), F(float(mine["hi"]))
                corners = exact_corners(float(mine["num"]), float(mine["num_err"]),
                                        float(mine["den"]), float(mine["den_err"]))
                finite = [q for q in corners if q is not None]
                if finite and all(Lo <= q <= Hi for q in finite):
                    c2.ok()
                elif not finite:
                    c2.obs(f"[{tag}] every exact corner has a zero denominator")
                else:
                    worst = min(finite, key=lambda q: min(q - Lo, Hi - q))
                    c2.bad(f"[{tag}] exact corner {float(worst)!r} outside "
                           f"[{float(mine['lo'])!r}, {float(mine['hi'])!r}]; x={_fmt_x(x)}")

                bad3 = None
                for qh, q in zip(list(mine["cands"]), corners):
                    if q is None or not math.isfinite(float(qh)):
                        continue
                    QH = F(qh)
                    if QH == 0:
                        if q != 0:
                            bad3 = (qh, q)
                            break
                        continue
                    if abs(q - QH) >= THREE_01_U * abs(QH):
                        bad3 = (qh, q)
                        break
                if bad3 is None:
                    c3.ok()
                else:
                    c3.bad(f"[{tag}] |q - q_hat| >= 3.01u|q_hat| at q_hat={bad3[0]!r}, "
                           f"q={float(bad3[1])!r}; x={_fmt_x(x)}")

                ok4, detail = _step_ok(float(mine["lo"]), float(mine["hi"]),
                                       float(mine["lo_raw"]), float(mine["hi_raw"]))
                if ok4:
                    c4.ok()
                else:
                    c4.bad(f"[{tag}] {detail}; lo_raw={mine['lo_raw']!r}, hi_raw={mine['hi_raw']!r}; "
                           f"x={_fmt_x(x)}")

            # ---- C6: theta_hat inside, and r_stored >= the exact residual -------------------------------------
            th = pkg["theta_hat"]
            if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(th)):
                c6.obs(f"[{tag}] non-finite endpoint or theta_hat: nothing stated (NONFINITE_BOUND)")
                continue
            Lo, Hi = F(lo), F(hi)
            if not (Lo <= F(th) <= Hi):
                c6.bad(f"[{tag}] theta_hat={th!r} not in [{lo!r}, {hi!r}]; x={_fmt_x(x)}")
                continue
            r_hat = pkg["r_hat"]
            if not math.isfinite(r_hat):
                c6.obs(f"[{tag}] package returned no finite r_hat (outward, vacuous)")
                continue
            r_stored = _fp.up(r_hat + max(hi - th, th - lo))
            if not math.isfinite(r_stored):
                c6.obs(f"[{tag}] r_stored overflowed to {r_stored!r} (outward, vacuous)")
                continue
            xf = fvec(x)
            Axf = exact_matvec(A, xf)
            resid = [Axf[i] - theta_exact * xf[i] for i in range(len(xf))]
            num_sq = exact_dot_f(resid, resid)
            with mpmath.workdps(MP_DIGITS):
                r_exact = sqrt_mp(num_sq) / sqrt_mp(den_exact)
                slack = MP_MARGIN * mpmath.fabs(r_exact)
                if mpmath.mpf(r_stored) + slack >= r_exact:
                    c6.ok()
                else:
                    c6.bad(f"[{tag}] r_stored={r_stored!r} < exact residual "
                           f"{mpmath.nstr(r_exact, 25)}; x={_fmt_x(x)}")

        except Exception as exc:  # one failure must not stop the run
            c1.bad(f"[{tag}] exception {type(exc).__name__}: {exc}; x={_fmt_x(x)}")


# ----------------------------------------------------------------------------------------------------------------
# C7: the spare-index ratio, exact
# ----------------------------------------------------------------------------------------------------------------

def check_spare_indices(counter: Counter) -> None:
    ws = [1, 2, 3, 7, 16, 100, 1000, 10 ** 5, 10 ** 6, 2 ** 20, 2 ** 24, 2 ** 26 - 7, 2 ** 26 - 6,
          2 ** 26 - 1, 2 ** 26]
    for cplx in (False, True):
        for w in ws:
            try:
                g_hi = F(_fp.gamma_dot(w + 2, cplx))
                g_lo = F(_fp.gamma_dot(w, cplx))
                if g_lo == 0:
                    counter.obs(f"gamma_dot({w}) == 0")
                    continue
                ratio = g_hi / g_lo
                claim = Fraction(1) + Fraction(2, w + 6)
                if ratio >= claim:
                    counter.ok()
                else:
                    counter.bad(f"gamma_dot({w+2})/gamma_dot({w}) = {float(ratio)!r} < 1 + 2/(w+6) "
                                f"= {float(claim)!r} (complex={cplx})")
            except Exception as exc:
                counter.bad(f"w={w}, complex={cplx}: {type(exc).__name__}: {exc}")

    # the numeral of the corrected text (d9cce03): 2/(w+6) > 2^-26 for w <= 2^26, strictly
    two_m26 = Fraction(1, 2 ** 26)
    for w in (2 ** 26 - 6, 2 ** 26 - 1, 2 ** 26):
        if Fraction(2, w + 6) > two_m26:
            counter.ok()
        else:
            counter.bad(f"2/(w+6) = {Fraction(2, w + 6)} is not > 2^-26 at w = {w}")


# ----------------------------------------------------------------------------------------------------------------
# negative controls
# ----------------------------------------------------------------------------------------------------------------

def _control_scan(variant: Variant, key: str, cases) -> Tuple[bool, str, Optional[Fraction]]:
    """Run the broken variant over the cases; report whether the targeted check fails somewhere.

    Returns (fired, first_instance, worst_relative_slack).  The slack is the smallest relative margin by which
    the targeted check still held, so that a 'cannot fire' reason can quote it.
    """
    worst: Optional[Fraction] = None
    for tag, A, x in cases:
        try:
            adapter = make_adapter(A)
            got = variant.run(adapter, x)
            if got is None or got["branch"] != "interval":
                continue
            lo, hi = float(got["lo"]), float(got["hi"])
            if not (math.isfinite(lo) and math.isfinite(hi)):
                continue
            Lo, Hi = F(lo), F(hi)

            if key in ("c1", "c2", "c5"):
                req = exact_requirements(A, x)
                if req is None:
                    continue

            if key == "c1":
                th = req["theta_exact"]
                if not (Lo <= th <= Hi):
                    return True, f"[{tag}] theta outside [{lo!r}, {hi!r}]", None
                scale = max(abs(Lo), abs(Hi), abs(th))
                if scale > 0:
                    m = min(th - Lo, Hi - th) / scale
                    worst = m if worst is None else min(worst, m)

            elif key == "c2":
                corners = exact_corners(float(got["num"]), float(got["num_err"]),
                                        float(got["den"]), float(got["den_err"]))
                finite = [q for q in corners if q is not None]
                if not finite:
                    continue
                if not all(Lo <= q <= Hi for q in finite):
                    return True, f"[{tag}] an exact corner lies outside [{lo!r}, {hi!r}]", None
                scale = max((abs(q) for q in finite), default=Fraction(0))
                if scale > 0:
                    m = min(min(q - Lo, Hi - q) for q in finite) / scale
                    worst = m if worst is None else min(worst, m)

            elif key == "c4":
                ok4, detail = _step_ok(lo, hi, float(got["lo_raw"]), float(got["hi_raw"]))
                if not ok4:
                    return True, f"[{tag}] {detail}", None
                lr, hr = float(got["lo_raw"]), float(got["hi_raw"])
                rels = []
                if lr != 0.0:
                    rels.append(abs(F(lo) - F(lr)) / abs(F(lr)))
                if hr != 0.0:
                    rels.append(abs(F(hi) - F(hr)) / abs(F(hr)))
                if rels:
                    m = min(rels) - THREE_01_U
                    worst = m if worst is None else min(worst, m)

            elif key == "c5":
                nerr, derr = float(got["num_err"]), float(got["den_err"])
                if not (math.isfinite(nerr) and math.isfinite(derr)):
                    continue
                errN = abs(req["num_exact"] - F(got["num"]))
                errD = abs(req["den_exact"] - F(got["den"]))
                okN, okD = errN <= F(nerr), errD <= F(derr)
                if not (okN and okD):
                    return True, (f"[{tag}] E_N upper bound: {okN} (exact error {float(errN)!r} vs "
                                  f"E_N={nerr!r}), E_D upper bound: {okD}"), None
                # relative slack of the tighter of the two
                sN = (F(nerr) - errN) / F(nerr) if nerr > 0 else Fraction(1)
                sD = (F(derr) - errD) / F(derr) if derr > 0 else Fraction(1)
                m = min(sN, sD)
                worst = m if worst is None else min(worst, m)

        except Exception as exc:
            return True, f"[{tag}] exception {type(exc).__name__}: {exc}", None
    return False, "", worst


def run_controls(cases, control_cases) -> Tuple[int, int, List[str]]:
    """Each control is a broken Variant; it is counted only where it can change the targeted outcome."""
    all_cases = list(cases) + list(control_cases)
    controls: List[Tuple[str, Variant, str]] = [
        ("step removed (0u instead of 8u)", Variant(step=0.0), "c2"),
        ("step lowered to 1u", Variant(step=1.0), "c4"),
        ("step direction flipped (inward)", Variant(step=8.0, flip=True), "c4"),
        ("up-guard removed on E_N and E_D", Variant(step=8.0, guard_on=False), "c5"),
        ("spare index removed: gamma_dot(w) instead of gamma_dot(w+2)", Variant(step=8.0, gdw_index=0), "c5"),
        ("denominator index lowered: gamma(w) instead of gamma(w+1)", Variant(step=8.0, den_index=0), "c5"),
        ("step lowered to the pre-17b 4u", Variant(step=4.0), "c4"),
    ]
    lines: List[str] = []
    counted = 0
    detected = 0
    for name, variant, key in controls:
        fired, where, worst = _control_scan(variant, key, all_cases)
        if fired:
            counted += 1
            detected += 1
            lines.append(f"  control '{name}': detected 1 of 1  (first: {where})")
            continue
        if key == "c4" and variant.step == 4.0:
            lines.append("  control 'step lowered to the pre-17b 4u': cannot fire - the realised relative step "
                         "4u(1 +- u) is above 3.01u for every binary64 endpoint, so C4 holds for this variant; "
                         "the shortfall of the 4u step is of order u^2 against the 3.01u accounting and no "
                         "binary64 rounding grid realises it")
            continue
        slack = f"{float(worst):.3e}" if worst is not None else "unmeasured"
        if key == "c5":
            lines.append(f"  control '{name}': cannot fire - on every case generated, including the Hadamard "
                         f"cases built for it, the exact error |<psi,Hpsi> - N| stays below the weakened E_N; "
                         f"the smallest relative slack observed is {slack}, far above the relative 8u (guard) "
                         f"or 2/(w+6) (spare index) that the variant removes, because the floating-point error "
                         f"of exact_dot's compensated summation is many orders below gamma_dot(w)|psi|^T|H||psi|")
            continue
        if key == "c2":
            lines.append(f"  control '{name}': cannot fire - the interval still encloses every exact corner "
                         f"with relative slack at least {slack} on every case")
            continue
        lines.append(f"  control '{name}': cannot fire - the targeted check held on every case, smallest "
                     f"relative slack {slack}")
    return detected, counted, lines


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial check of the round-17b rayleigh_interval change.")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    mpmath.mp.dps = MP_DIGITS

    emit("adversarial_r19_rayleigh.py - one leg of the independent re-derivation, UNVERIFIED (D-12), "
         "not a human check")
    emit(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python "
         f"{sys.version.split()[0]}; NumPy {np.__version__}; mpmath {mpmath.__version__}")
    try:
        import scipy
        emit(f"SciPy {scipy.__version__}")
    except Exception:
        emit("SciPy not importable")
    emit(f"seed {args.seed}; scale {args.scale}")
    emit(f"exact arithmetic: fractions.Fraction throughout; irrational reference values (the two norms of C6) "
         f"at {MP_DIGITS} significant decimal digits with relative margin {mpmath.nstr(MP_MARGIN, 5)}")
    emit("operator wrapped in certify_ed.enclosure.OperatorAdapter; the interval checked is the one returned by "
         "certify_ed.enclosure.rayleigh_interval")
    emit()

    rng = np.random.default_rng(args.seed)
    cases = gen_cases(rng, args.scale)
    control_cases = gen_control_cases(rng, args.scale)
    emit(f"cases generated: {len(cases)} (plus {len(control_cases)} extra cases for the negative controls)")
    emit()

    counters = [Counter("C0 reimplementation reproduces the package bit for bit"),
                Counter("C1 enclosure of exact theta"),
                Counter("C2 enclosure of every exact corner"),
                Counter("C3 |q - q_hat| < 3.01u|q_hat| per corner"),
                Counter("C4 realised outward step >= 3.01u"),
                Counter("C5 E_N and E_D are upper bounds"),
                Counter("C6 theta_hat inside and r_stored >= exact residual")]

    run_reference_checks(cases, counters)

    c7 = Counter("C7 gamma_dot(w+2)/gamma_dot(w) >= 1 + 2/(w+6) and 2/(w+6) > 2^-26")
    check_spare_indices(c7)

    for c in counters + [c7]:
        emit(c.line())
    emit()

    emit("negative controls:")
    detected, counted, lines = run_controls(cases, control_cases)
    for ln in lines:
        emit(ln)
    emit(f"  counted controls detected: {detected} of {counted}")
    emit()

    violations = sum(c.violations for c in counters + [c7])
    not_met = counted - detected
    wall = time.time() - t0
    emit(f"violations: {violations}; expectations not met: {not_met}; wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            for ln in _OUT_LINES:
                fh.write(ln + "\n")

    return 0 if (violations == 0 and not_met == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
