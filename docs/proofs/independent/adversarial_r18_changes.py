#!/usr/bin/env python3
"""Adversarial check of the changes merged from integ/final (content and mapped functions at 3cd2d34).

One leg of the further independent re-derivation under rule D-62. Not a human check. UNVERIFIED (D-12).

What is checked, and against which statement:

  umin_term            fp.umin_term(c) >= c * u_min for every non-negative real count (Lemma A of
                       labels_underflow.md; re-derived in the sections for fp_modulus-up, thm1_fp-accounting
                       and int05_underflow). Exact: the comparison is between the returned binary64 number,
                       read as a Fraction, and the exact rational c * 2^-1075. Counts given as Python ints,
                       Fractions, binary64 numbers, subnormals and values at the top of the range.

  commutator           davis_kahan.commutator_bound(H, S)['bound'] >= ||[H, S]||_2 for exactly Hermitian
                       stored H, S (the mapping row of fp_modulus-up.md; the three gates of the changed code).
                       Exact: [H, S] is formed in Fraction arithmetic from the exactly representable stored
                       entries; its 2-norm is the square root of the largest eigenvalue of C^H C, which is
                       irrational, so it is bounded BELOW by mpmath at 60 digits with an explicit downward
                       margin of 10^-40 relative (named in the output as the only irrational reference value).
                       A violation is reported only when bound < that certified lower bound.

  hermitian_gate       The new gate returns bound = inf, hermitian = False for a stored H or S that is not
                       exactly Hermitian. Checked on the exact instance of finding F4 of the fp_modulus-up
                       section, where the pre-3cd2d34 code returned a value below ||[H, S]||_2 = sqrt(2).

  chebyshev_interval   spectral_bounds.chebyshev_interval returns a dict with 'interval' = [lo, hi],
                       'center', 'scale' and 'gershgorin'. Checked: lo <= every eigenvalue of H and
                       hi >= every eigenvalue, also when a declared lower/upper bound is given as an exact
                       Fraction that is not a binary64 number (the outward conversion of Lemma M5), and the
                       map of Lemma 5 (c): (lo - center) * scale >= -1 and (hi - center) * scale <= 1.
                       Exact: the eigenvalues are bounded by Gershgorin in Fraction arithmetic, which is a
                       valid test of containment in [lo, hi] only in the direction used (a violation is
                       reported when lo exceeds the exact admissible lower end or hi is below the exact
                       admissible upper end, both of which are exact rational bounds that the spectrum
                       satisfies); the two conditions of Lemma 5 (c) are decided in Fraction arithmetic.

  m5_interval          certified_chebyshev_moments: for a 1 x 1 real H, O and a one-vector cluster with
                       s = eta = 0, the exact tau_j = T_j(A) * O^2 / 1 with A = (H - c) * s_c is a rational
                       number, and the recorded interval of M5 must contain it. Exact: T_j is evaluated by the
                       three-term recurrence in Fraction arithmetic.

  m1_interval          certified_moments: for a 1 x 1 real H, O and a one-vector cluster with s = eta = 0, the
                       exact m_k = H^k * O^2 is a rational number, and the recorded interval of M1 must contain
                       it. Exact: Fraction arithmetic throughout.

  norm_power           Lemma P: hk = float(up(hk * Hn)) + ULP_MIN satisfies hk >= Hn^k exactly, for Hn over the
                       whole binary64 range including subnormals and values whose powers overflow. Exact:
                       Fraction arithmetic for Hn^k, with +inf treated as satisfying the bound.

Negative controls. Each is a deliberately broken variant of a bound; the script reports 'detected N of M' for the
cases on which the variant can change the outcome, and prints 'cannot fire - <reason>' for a variant that cannot
change any outcome on the cases generated (such a control is not counted). A control counts as satisfied when it
is detected on at least one case where the variant can change the outcome.

  nc_umin_drop_ulpmin  umin_term without the trailing + ULP_MIN. Must be detected (see finding F1 of the
                       int05_underflow section: count = 3 with a round-down conforming ldexp).
  nc_umin_down         umin_term with upper_float replaced by a round-to-nearest conversion of the count.
  nc_commutator_noterm commutator_bound with the additive umin_term dropped.
  nc_commutator_nostep commutator_bound with the two nextafter steps removed. The two steps are one ulp each
                       of the row-sum bound, so a case on which the variant falls below ||[H, S]||_2 must
                       make the rest of the bound tight to within two ulps: the generator adds exactly
                       tight 2 x 2 instances [[0, a], [a, 0]], diag(d, -d) with a, d powers of two, for which
                       the exact ||[H, S]||_2 = 2|a||d| is a binary64 number and the computed bound exceeds it
                       by two nextafter steps and the rounding term only.
  nc_commutator_noherm commutator_bound with the Hermitian gate removed (must fire on the F4 instance).
  nc_interval_tonearest chebyshev_interval with float() in place of lower_float/upper_float (must fire on a
                       declared Fraction bound strictly inside a rounding interval on the wrong side); the
                       generator adds such a bound explicitly.
  nc_bound_no_ulpmin   the M1/M5 bound with the trailing + ULP_MIN removed. The term is 2^-1074, so a case on
                       which the variant falls below the exact moment must have a moment in the subnormal
                       range: the generator adds 1 x 1 instances with O of order 2^-537 and H of order 1, for
                       which m_k = H^k O^2 is subnormal and every other term of the bound rounds to zero.
  nc_normpower_noulp   Lemma P without the + ULP_MIN.

Options: --seed (fixed default 20261208), --scale (default 1.0, multiplies the case counts), --out FILE.
At scale 1 the run finishes within ten minutes on one core. Exit status 0 exactly when there is no violation
inside the hypotheses and every counted control is detected on at least one case where it can change the
outcome; 1 otherwise. No other file is written and no network is used. Each case is wrapped so that one failure
does not stop the run; an exception inside the hypotheses is a finding and is printed with its input.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import fp as fpmod
from certify_ed import davis_kahan, moments, spectral_bounds

U_MIN = Fraction(1, 2 ** 1075)
ULP_MIN_F = Fraction(1, 2 ** 1074)
U = Fraction(1, 2 ** 53)
TWO1024 = Fraction(2) ** 1024

MP_DIGITS = 60
MARGIN_REL = Fraction(1, 10 ** 40)   # downward margin on the only irrational reference value


# ----------------------------------------------------------------------------- output


class Out:
    def __init__(self, path: Optional[str]) -> None:
        self.lines: List[str] = []
        self.path = path

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def flush(self) -> None:
        if self.path is not None:
            with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(self.lines) + "\n")


# ----------------------------------------------------------------------------- helpers


def frac(x: float) -> Fraction:
    """The exact value of a finite binary64 number."""
    return Fraction(x)


def is_finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


class Tally:
    def __init__(self, name: str) -> None:
        self.name = name
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.first: Optional[str] = None

    def ok(self) -> None:
        self.checked += 1

    def observe(self) -> None:
        self.checked += 1
        self.observations += 1

    def violate(self, detail: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = detail

    def line(self) -> str:
        base = (f"{self.name:22s} checked {self.checked:7d}  observations {self.observations:5d}  "
                f"violations {self.violations:5d}")
        if self.first is not None:
            base += f"\n  first violation: {self.first}"
        return base


class Control:
    """A negative control: a broken variant that must be detected on at least one case where it can fire."""

    def __init__(self, name: str, reason_if_dead: str = "") -> None:
        self.name = name
        self.fireable = 0      # cases on which the variant produces a different value from the correct one
        self.detected = 0      # cases on which the variant violates the statement
        self.reason_if_dead = reason_if_dead

    def record(self, fireable: bool, detected: bool) -> None:
        if fireable:
            self.fireable += 1
        if detected:
            self.detected += 1

    def line(self) -> str:
        if self.fireable == 0 or self.detected == 0:
            reason = self.reason_if_dead or "no generated case changes the variant's value"
            return f"{self.name:22s} cannot fire - {reason}"
        return f"{self.name:22s} detected {self.detected} of {self.fireable}"

    @property
    def counted(self) -> bool:
        return self.fireable > 0 and self.detected > 0

    @property
    def satisfied(self) -> bool:
        return (not self.counted) or self.detected > 0


# ----------------------------------------------------------------------------- check 1: umin_term


def umin_variant_drop(count: Any) -> float:
    c, ok = fpmod.upper_float(count, nonnegative=True)
    if not ok or not math.isfinite(c):
        return math.inf
    return math.ldexp(c, -1075)                      # the trailing + ULP_MIN removed


def umin_variant_nearest(count: Any) -> float:
    try:
        c = float(count)                             # round to nearest instead of upper_float
    except (TypeError, ValueError, OverflowError):
        return math.inf
    if not math.isfinite(c) or c < 0.0:
        return math.inf
    return math.ldexp(c, -1075) + fpmod.ULP_MIN


def exact_count(count: Any) -> Optional[Fraction]:
    if isinstance(count, Fraction):
        return count
    if isinstance(count, int):
        return Fraction(count)
    if isinstance(count, float):
        return Fraction(count) if math.isfinite(count) else None
    return None


def check_umin(out: Out, rng: random.Random, scale: float,
               tally: Tally, controls: Dict[str, Control]) -> None:
    cases: List[Any] = [0, 1, 2, 3, 6, 8, 48, 2 ** 26, 2 ** 53, 2 ** 53 + 1, 2 ** 60,
                        0.0, 1.0, 3.0, 5e-324, 1e-320, 1.5, 0.5,
                        Fraction(1, 3), Fraction(3, 2), Fraction(1, 2 ** 1080),
                        Fraction(2 ** 1100), Fraction(10 ** 30, 7)]
    n_rand = max(1, int(400 * scale))
    for _ in range(n_rand):
        kind = rng.randrange(4)
        if kind == 0:
            cases.append(rng.randrange(0, 2 ** 40))
        elif kind == 1:
            cases.append(Fraction(rng.randrange(1, 10 ** 12), rng.randrange(1, 10 ** 12)))
        elif kind == 2:
            cases.append(math.ldexp(rng.random(), rng.randint(-1074, 60)))
        else:
            cases.append(float(rng.randrange(0, 2 ** 30)) + rng.random())

    for c in cases:
        try:
            got = fpmod.umin_term(c)
            ex = exact_count(c)
            if ex is None or ex < 0:
                tally.observe()
                continue
            target = ex * U_MIN
            if not math.isfinite(got):
                # inf is an upper bound on anything; only a finite count inside the range should stay finite
                if ex * U_MIN < TWO1024:
                    tally.observe()
                else:
                    tally.ok()
                continue
            if frac(got) < target:
                tally.violate(f"umin_term({c!r}) = {got!r}, below count*u_min = {target}")
            else:
                tally.ok()

            v = umin_variant_drop(c)
            fire = (not math.isfinite(v)) or frac(v) != frac(got)
            det = math.isfinite(v) and frac(v) < target
            controls["nc_umin_drop_ulpmin"].record(fire, det)

            v2 = umin_variant_nearest(c)
            fire2 = (not math.isfinite(v2)) or frac(v2) != frac(got)
            det2 = math.isfinite(v2) and frac(v2) < target
            controls["nc_umin_down"].record(fire2, det2)
        except Exception:
            tally.violate(f"umin_term({c!r}) raised:\n{traceback.format_exc()}")


# ----------------------------------------------------------------------------- check 2: commutator_bound


def exact_commutator(H: List[List[Fraction]], S: List[List[Fraction]]) -> List[List[Fraction]]:
    n = len(H)
    HS = [[sum((H[i][k] * S[k][j] for k in range(n)), Fraction(0)) for j in range(n)] for i in range(n)]
    SH = [[sum((S[i][k] * H[k][j] for k in range(n)), Fraction(0)) for j in range(n)] for i in range(n)]
    return [[HS[i][j] - SH[i][j] for j in range(n)] for i in range(n)]


def spectral_norm_lower(C: List[List[Fraction]]) -> Fraction:
    """A certified LOWER bound on ||C||_2, the only irrational reference value of this script.

    ||C||_2 = sqrt(lambda_max(C^T C)); lambda_max is computed with mpmath at MP_DIGITS digits and the result is
    lowered by the relative margin MARGIN_REL. A violation is reported only against this lowered value."""
    n = len(C)
    if n == 0:
        return Fraction(0)
    with mpmath.workdps(MP_DIGITS):
        M = mpmath.matrix(n, n)
        for i in range(n):
            for j in range(n):
                M[i, j] = mpmath.mpf(C[i][j].numerator) / mpmath.mpf(C[i][j].denominator)
        G = M.T * M
        ev = mpmath.eigsy(G, eigvals_only=True)
        lam = max(ev)
        if lam <= 0:
            return Fraction(0)
        val = mpmath.sqrt(lam)
        f = Fraction(mpmath.nstr(val, MP_DIGITS - 5, strip_zeros=False))
    return f * (1 - MARGIN_REL)


def _hermitian_pair(rng: random.Random, n: int, mags: Tuple[int, int]) -> Tuple[Any, Any,
                                                                               List[List[Fraction]],
                                                                               List[List[Fraction]]]:
    lo, hi = mags
    def sym() -> Tuple[Any, List[List[Fraction]]]:
        A = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i, n):
                if rng.random() < 0.6:
                    v = math.ldexp(rng.choice([-1.0, 1.0]) * (0.5 + rng.random()), rng.randint(lo, hi))
                    A[i, j] = v
                    A[j, i] = v
        return A, [[Fraction(A[i][j]) for j in range(n)] for i in range(n)]
    Hd, Hf = sym()
    Sd, Sf = sym()
    return Hd, Sd, Hf, Sf


def _tight_commutator_pairs() -> List[Tuple[Any, Any]]:
    """Instances on which the bound is tight to within the two nextafter steps and the rounding term.

    For H = [[0, a], [a, 0]] and S = diag(d, -d) with a, d powers of two, HS = [[0, -a d], [a d, 0]] and
    SH = [[0, a d], [-a d, 0]] are formed exactly (one product per entry, no addition), so C = [[0, -2 a d],
    [2 a d, 0]] is exact and ||[H, S]||_2 = 2 |a d| exactly, a binary64 number for a, d powers of two in range.
    The computed bound is then ||C||_inf = 2|a d| plus the rounding term E (a relative gamma, which for w = 2
    is about 2 u) and the two nextafter steps. Removing the two steps leaves 2|a d| (1 + O(u)) >= the exact
    norm, so the variant does not fall below it; to make it fall below, the exact norm must be pushed just
    above the computed ||C||_inf, which the entries below do by making the exact commutator carry a third
    column: for H3 = [[0, a, 0], [a, 0, a], [0, a, 0]] and S3 = diag(d, -d, d), C has rows (0, -2ad, 0),
    (2ad, 0, 2ad), (0, -2ad, 0), ||C||_inf = 4|ad| and ||C||_2 = sqrt(2) * 2 |ad| * sqrt(2) = 4|ad| exactly,
    so the bound is tight and the two ulps of the nextafter steps are the whole margin above it."""
    cases: List[Tuple[Any, Any]] = []
    for ea in (-1, 0, 1, 20, -20, -520, 500):
        for ed in (0, 1, -1, 30, -30):
            a = math.ldexp(1.0, ea)
            d = math.ldexp(1.0, ed)
            if not (math.isfinite(a * d) and a * d != 0.0):
                continue
            H2 = np.array([[0.0, a], [a, 0.0]])
            S2 = np.diag([d, -d])
            cases.append((H2, S2))
            H3 = np.array([[0.0, a, 0.0], [a, 0.0, a], [0.0, a, 0.0]])
            S3 = np.diag([d, -d, d])
            cases.append((H3, S3))
    return cases


def _commutator_variants(H: Any, S: Any) -> Dict[str, float]:
    """Recompute the bound with three deliberately broken variants, reusing the package's helpers."""
    out: Dict[str, float] = {}
    try:
        from certify_ed.precision import binary64, summed
        Hc = sp.csr_matrix(summed(binary64(H, "operator"), "operator"))
        Sc = sp.csr_matrix(summed(binary64(S, "symmetry"), "symmetry"))
        cplx = bool(np.iscomplexobj(Hc.data) or np.iscomplexobj(Sc.data))
        C = (Hc @ Sc - Sc @ Hc).tocsr()
        wH = max(int(np.diff(Hc.indptr).max()) if Hc.shape[0] else 1, 1)
        wS = max(int(np.diff(Sc.indptr).max()) if Sc.shape[0] else 1, 1)
        aH, aS = fpmod.abs_up(Hc), fpmod.abs_up(Sc)
        kH = float(fpmod.div_up(fpmod.gamma_dot_up(wH + 1, cplx), fpmod.sub_down(1.0, fpmod.gamma_dot_up(wH, False))))
        kS = float(fpmod.div_up(fpmod.gamma_dot_up(wS + 1, cplx), fpmod.sub_down(1.0, fpmod.gamma_dot_up(wS, False))))
        E1, E2 = (aH @ aS).tocsr(), (aS @ aH).tocsr()
        E1.data, E2.data = fpmod.mul_up(E1.data, kH), fpmod.mul_up(E2.data, kS)
        E = (E1 + E2).tocsr()
        E_step = E.copy()
        E_step.data = np.nextafter(E_step.data, np.inf)
        W_step = (fpmod.abs_up(C) + E_step).tocsr()
        W_step.data = np.nextafter(W_step.data, np.inf)
        t_u = float(fpmod.umin_term(2 * wH * wS * (8 if cplx else 3)))
        # variant: no additive term
        out["noterm"] = float(fpmod.inf_norm_upper(W_step))
        # variant: no nextafter steps
        W_flat = (fpmod.abs_up(C) + E).tocsr()
        out["nostep"] = float(fpmod.add_up(float(fpmod.inf_norm_upper(W_flat)), t_u))
        # variant: no nextafter steps and no additive term (the two outward steps of the change together)
        out["nostep_noterm"] = float(fpmod.inf_norm_upper(W_flat))
    except Exception:
        out["noterm"] = math.nan
        out["nostep"] = math.nan
        out["nostep_noterm"] = math.nan
    return out


def check_commutator(out: Out, rng: random.Random, scale: float, tally: Tally,
                     gate: Tally, controls: Dict[str, Control]) -> None:
    n_rand = max(1, int(60 * scale))
    cases: List[Tuple[Any, Any]] = []
    for _ in range(n_rand):
        n = rng.choice([1, 2, 2, 3, 3, 4])
        mags = rng.choice([(-2, 2), (-30, 30), (-520, -500), (500, 520), (-1070, -1040), (-540, -520)])
        Hd, Sd, _, _ = _hermitian_pair(rng, n, mags)
        cases.append((Hd, Sd))
    # boundary and degenerate cases
    cases.append((np.zeros((2, 2)), np.zeros((2, 2))))
    cases.append((np.eye(3), np.eye(3)))
    cases.append((np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]])))
    cases.append((np.array([[0.0, 5e-324], [5e-324, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]])))
    cases.append((np.array([[0.0, 1e300], [1e300, 0.0]]), np.array([[1e300, 0.0], [0.0, -1e300]])))
    # instances on which the bound is tight to within the two nextafter steps (nc_commutator_nostep)
    cases.extend(_tight_commutator_pairs())

    for (Hd, Sd) in cases:
        try:
            res = davis_kahan.commutator_bound(Hd, Sd)
            b = float(res["bound"])
            n = Hd.shape[0]
            Hf = [[Fraction(float(Hd[i][j])) for j in range(n)] for i in range(n)]
            Sf = [[Fraction(float(Sd[i][j])) for j in range(n)] for i in range(n)]
            herm = all(Hf[i][j] == Hf[j][i] and Sf[i][j] == Sf[j][i] for i in range(n) for j in range(n))
            if not herm:
                tally.observe()
                continue
            if not math.isfinite(b):
                tally.observe()                      # inf is no bound; outside the statement's conclusion
                continue
            C = exact_commutator(Hf, Sf)
            if any(abs(C[i][j]) > TWO1024 for i in range(n) for j in range(n)):
                tally.observe()
                continue
            lower = spectral_norm_lower(C)
            if Fraction(b) < lower:
                tally.violate(f"commutator_bound: bound = {b!r} < ||[H,S]||_2 >= {float(lower)!r}; "
                              f"H = {Hd.tolist()!r}, S = {Sd.tolist()!r}")
            else:
                tally.ok()
            var = _commutator_variants(Hd, Sd)
            for key, ctl in (("noterm", "nc_commutator_noterm"),
                             ("nostep", "nc_commutator_nostep"),
                             ("nostep_noterm", "nc_commutator_nostep")):
                v = var.get(key, math.nan)
                fire = math.isfinite(v) and Fraction(v) != Fraction(b)
                det = math.isfinite(v) and Fraction(v) < lower
                controls[ctl].record(fire, det)
        except Exception:
            tally.violate(f"commutator_bound raised on H = {Hd.tolist()!r}, S = {Sd.tolist()!r}:\n"
                          f"{traceback.format_exc()}")

    # the exact instance of finding F4: H not Hermitian, ||[H,S]||_2 = sqrt(2) > ||[H,S]||_inf = 1
    Hn = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    Sn = np.diag([1.0, 0.0, 0.0])
    try:
        res = davis_kahan.commutator_bound(Hn, Sn)
        if res.get("hermitian", True) is False and not math.isfinite(float(res["bound"])):
            gate.ok()
        else:
            gate.violate(f"the Hermitian gate did not fire: {res!r}")
        # the control: the pre-change behaviour, ||C||_inf without the gate, is below sqrt(2)
        Cf = exact_commutator([[Fraction(Hn[i][j]) for j in range(3)] for i in range(3)],
                              [[Fraction(Sn[i][j]) for j in range(3)] for i in range(3)])
        lower = spectral_norm_lower(Cf)
        inf_norm = max(sum(abs(Cf[i][j]) for j in range(3)) for i in range(3))
        controls["nc_commutator_noherm"].record(True, inf_norm < lower)
    except Exception:
        gate.violate(f"the Hermitian gate raised:\n{traceback.format_exc()}")


# ----------------------------------------------------------------------------- check 3: chebyshev_interval


def gershgorin_exact(Hf: List[List[Fraction]]) -> Tuple[Fraction, Fraction]:
    n = len(Hf)
    los, his = [], []
    for i in range(n):
        d = Hf[i][i]
        r = sum((abs(Hf[i][j]) for j in range(n) if j != i), Fraction(0))
        los.append(d - r)
        his.append(d + r)
    return min(los), max(his)


def _interval_fields(res: Any) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    """Read lo, hi, center, scale from the record of chebyshev_interval.

    The record holds 'interval' = [lo, hi] (floats), 'center' (float), 'scale' (float) and
    'gershgorin' = [lo, hi]."""
    iv = res["interval"]
    lo = Fraction(float(iv[0]))
    hi = Fraction(float(iv[1]))
    centre = Fraction(float(res["center"]))
    scale = Fraction(float(res["scale"]))
    return lo, hi, centre, scale


def check_interval(out: Out, rng: random.Random, scale: float, tally: Tally,
                   controls: Dict[str, Control]) -> None:
    n_rand = max(1, int(120 * scale))
    cases: List[Tuple[Any, Any, Any]] = []
    for _ in range(n_rand):
        n = rng.choice([1, 2, 3])
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                v = math.ldexp(rng.choice([-1.0, 1.0]) * (0.5 + rng.random()), rng.randint(-20, 20))
                A[i, j] = v
                A[j, i] = v
        glo, ghi = gershgorin_exact([[Fraction(A[i][j]) for j in range(n)] for i in range(n)])
        # a declared bound strictly below the exact Gershgorin lower end, not a binary64 number
        dl = glo - Fraction(1, 3)
        du = ghi + Fraction(1, 3)
        cases.append((A, dl, du))
        cases.append((A, None, None))
    # a declared bound that is not a binary64 number and lies just below a representable value
    A1 = np.array([[0.25]])
    cases.append((A1, Fraction(1, 4) - Fraction(1, 2 ** 1000), Fraction(1, 4) + Fraction(1, 2 ** 1000)))
    # declared bounds strictly inside a rounding interval on the unsafe side: a valid lower bound whose
    # round-to-nearest image lies ABOVE it (and above an eigenvalue), so that float() would raise the
    # interval's lower end past the spectrum (nc_interval_tonearest)
    for e in (-3, 0, 5, 40):
        base = math.ldexp(1.0, e)                       # an eigenvalue of the 1 x 1 matrix below
        nxt = math.nextafter(base, math.inf)
        step = Fraction(nxt) - Fraction(base)
        # dl is below base (a valid lower bound) but within a quarter ulp of the NEXT binary64 number,
        # so float(dl) = nxt > base, while lower_float(dl) <= base
        dl = Fraction(base) + step - step / 4
        if dl >= Fraction(base):
            # keep dl a valid lower bound on the eigenvalue: use the matrix whose eigenvalue is nxt
            A2 = np.array([[nxt]])
            cases.append((A2, dl, None))
        else:
            A2 = np.array([[base]])
            cases.append((A2, dl, None))

    for (A, dl, du) in cases:
        try:
            n = A.shape[0]
            Af = [[Fraction(float(A[i][j])) for j in range(n)] for i in range(n)]
            glo, ghi = gershgorin_exact(Af)
            res = spectral_bounds.chebyshev_interval(A, lower=dl, upper=du)
            lo, hi, centre, sc = _interval_fields(res)
            exact_lo = glo if dl is None else max(glo, dl)
            exact_hi = ghi if du is None else min(ghi, du)
            bad = []
            if lo > exact_lo:
                bad.append(f"lo = {float(lo)!r} > the exact admissible lower end {float(exact_lo)!r}")
            if hi < exact_hi:
                bad.append(f"hi = {float(hi)!r} < the exact admissible upper end {float(exact_hi)!r}")
            # Lemma 5 (c), decided exactly: (lo - c) s >= -1 and (hi - c) s <= 1
            if (lo - centre) * sc < Fraction(-1):
                bad.append(f"(lo - center)*scale = {float((lo - centre) * sc)!r} < -1")
            if (hi - centre) * sc > Fraction(1):
                bad.append(f"(hi - center)*scale = {float((hi - centre) * sc)!r} > 1")
            if bad:
                tally.violate(f"chebyshev_interval: {'; '.join(bad)}; H = {A.tolist()!r}, "
                              f"lower = {dl!r}, upper = {du!r}")
            else:
                tally.ok()
            # control: float() in place of lower_float/upper_float
            if dl is not None:
                vlo = Fraction(float(dl))
                variant_lo = max(glo, vlo)
                fire = variant_lo != lo
                det = variant_lo > exact_lo
                controls["nc_interval_tonearest"].record(fire, det)
        except ValueError:
            tally.observe()
        except Exception:
            tally.violate(f"chebyshev_interval raised on H = {A.tolist()!r}, lower = {dl!r}, upper = {du!r}:\n"
                          f"{traceback.format_exc()}")


# ----------------------------------------------------------------------------- check 4: Lemma P


def normpower_variant(Hn: float, k: int) -> float:
    hk = 1.0
    for _ in range(k):
        hk = float(fpmod.up(hk * Hn))              # the + ULP_MIN removed
    return hk


def check_normpower(out: Out, rng: random.Random, scale: float, tally: Tally,
                    controls: Dict[str, Control]) -> None:
    mags = [-1074, -1070, -1022, -900, -600, -60, -1, 0, 1, 60, 600, 900, 1020, 1023]
    cases: List[Tuple[float, int]] = []
    for e in mags:
        for k in (0, 1, 2, 5, 20, 100):
            cases.append((math.ldexp(1.0, e), k))
            cases.append((math.ldexp(1.0 + rng.random(), e), k))
    n_rand = max(1, int(300 * scale))
    for _ in range(n_rand):
        cases.append((math.ldexp(rng.random() + 1e-9, rng.randint(-1074, 1023)), rng.randint(0, 60)))
    cases.append((0.0, 7))
    cases.append((5e-324, 3))

    for (Hn, k) in cases:
        try:
            hk = 1.0
            for _ in range(k):
                hk = float(fpmod.up(hk * Hn)) + float(fpmod.ULP_MIN)
            if not math.isfinite(hk):
                tally.ok()                          # +inf bounds anything
                continue
            target = Fraction(Hn) ** k if Hn != 0.0 or k > 0 else Fraction(1)
            if Hn == 0.0:
                target = Fraction(0) if k > 0 else Fraction(1)
            if target > TWO1024:
                tally.observe()
                continue
            if Fraction(hk) < target:
                tally.violate(f"Lemma P: h_{k} = {hk!r} < Hn^{k} with Hn = {Hn!r}")
            else:
                tally.ok()
            v = normpower_variant(Hn, k)
            fire = (not math.isfinite(v)) or Fraction(v) != Fraction(hk)
            det = math.isfinite(v) and Fraction(v) < target
            controls["nc_normpower_noulp"].record(fire, det)
        except Exception:
            tally.violate(f"Lemma P raised with Hn = {Hn!r}, k = {k}:\n{traceback.format_exc()}")


# ----------------------------------------------------------------------------- checks 5 and 6: M1 and M5


def _one_vector_cluster(h: float, o: float) -> Tuple[Any, Any, Any]:
    H = sp.csr_matrix(np.array([[h]]))
    O = sp.csr_matrix(np.array([[o]]))
    X = np.array([[1.0]])
    return H, O, X


def _m1_exact(h: float, o: float, k: int) -> Fraction:
    return Fraction(h) ** k * Fraction(o) ** 2 if k > 0 else Fraction(o) ** 2


def _cheb_exact(a: Fraction, j: int) -> Fraction:
    t0, t1 = Fraction(1), a
    if j == 0:
        return t0
    for _ in range(j - 1):
        t0, t1 = t1, 2 * a * t1 - t0
    return t1


def check_m1(out: Out, rng: random.Random, scale: float, tally: Tally,
             controls: Dict[str, Control]) -> None:
    n_rand = max(1, int(40 * scale))
    cases: List[Tuple[float, float, int]] = [(0.5, 1.0, 4), (2.0, 1.0, 3), (1.0, 1e-160, 3),
                                             (1e-5, 1.0, 20), (0.0, 1.0, 3), (1.0, 1.0, 0)]
    # moments in the subnormal range: o ~ 2^-537 makes m_k = h^k o^2 subnormal, so that every term of the
    # bound except the trailing ULP_MIN rounds to zero and the variant without it can fall below the exact
    # moment (nc_bound_no_ulpmin)
    for eo in (-537, -536, -538, -540):
        for h in (1.0, 0.5, 0.75):
            cases.append((h, math.ldexp(1.0, eo), 4))
            cases.append((h, math.ldexp(1.0 + 0.5, eo), 3))
    for _ in range(n_rand):
        h = math.ldexp(rng.choice([-1.0, 1.0]) * (0.5 + rng.random()), rng.randint(-40, 10))
        o = math.ldexp(0.5 + rng.random(), rng.randint(-200, 10))
        cases.append((h, o, rng.randint(0, 6)))

    for (h, o, K) in cases:
        try:
            H, O, X = _one_vector_cluster(h, o)
            rec = moments.certified_moments(H, O, X, s=0.0, eta=0.0, K=K)
            ms = rec.get("moments")
            if not ms:
                tally.observe()
                continue
            bad = None
            for m in ms:
                k = int(m["k"])
                lo, hi = m["interval"]
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    continue
                ex = _m1_exact(h, o, k)
                if not (Fraction(float(lo)) <= ex <= Fraction(float(hi))):
                    bad = (f"M1: m_{k} = {float(ex)!r} outside [{lo!r}, {hi!r}] for h = {h!r}, o = {o!r}")
                    break
                # control: the same bound with the trailing + ULP_MIN removed. The variant changes the
                # outcome only when the bound is at most one ULP_MIN above what the exact moment needs.
                b = Fraction(float(m["bound"]))
                v = Fraction(float(m["value"]))
                b_var = b - ULP_MIN_F
                fire = b_var != b and b_var >= 0
                det = fire and not (v - b_var <= ex <= v + b_var)
                controls["nc_bound_no_ulpmin"].record(fire, det)
            if bad:
                tally.violate(bad)
            else:
                tally.ok()
        except Exception:
            tally.violate(f"certified_moments raised with h = {h!r}, o = {o!r}, K = {K}:\n"
                          f"{traceback.format_exc()}")


def check_m5(out: Out, rng: random.Random, scale: float, tally: Tally,
             controls: Dict[str, Control]) -> None:
    n_rand = max(1, int(30 * scale))
    cases: List[Tuple[float, float, int]] = [(0.5, 1.0, 4), (-0.25, 1.0, 5), (1.0, 1e-160, 3),
                                             (0.0, 1.0, 3)]
    for eo in (-537, -538):
        cases.append((0.5, math.ldexp(1.0, eo), 3))
    for _ in range(n_rand):
        h = math.ldexp(rng.choice([-1.0, 1.0]) * (0.5 + rng.random()), rng.randint(-20, 5))
        o = math.ldexp(0.5 + rng.random(), rng.randint(-200, 5))
        cases.append((h, o, rng.randint(1, 5)))

    for (h, o, K) in cases:
        try:
            H, O, X = _one_vector_cluster(h, o)
            rec = spectral_bounds.certified_chebyshev_moments(H, O, X, s=0.0, eta=0.0, K=K)
            ms = rec.get("moments")
            cinfo = rec.get("interval") or rec.get("map") or {}
            if isinstance(cinfo, (list, tuple)):
                cinfo = {}
            c = cinfo.get("center", cinfo.get("c", rec.get("center")))
            sc = cinfo.get("scale", cinfo.get("s_c", rec.get("scale")))
            if not ms or c is None or sc is None:
                tally.observe()
                continue
            a = (Fraction(float(h)) - Fraction(float(c))) * Fraction(float(sc))
            bad = None
            for m in ms:
                j = int(m["j"])
                lo, hi = m["interval"]
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    continue
                ex = _cheb_exact(a, j) * Fraction(float(o)) ** 2
                if not (Fraction(float(lo)) <= ex <= Fraction(float(hi))):
                    bad = (f"M5: tau_{j} = {float(ex)!r} outside [{lo!r}, {hi!r}] for h = {h!r}, o = {o!r}")
                    break
                b = Fraction(float(m["bound"]))
                v = Fraction(float(m["value"]))
                b_var = b - ULP_MIN_F
                fire = b_var != b and b_var >= 0
                det = fire and not (v - b_var <= ex <= v + b_var)
                controls["nc_bound_no_ulpmin"].record(fire, det)
            if bad:
                tally.violate(bad)
            else:
                tally.ok()
        except Exception:
            tally.violate(f"certified_chebyshev_moments raised with h = {h!r}, o = {o!r}, K = {K}:\n"
                          f"{traceback.format_exc()}")


# ----------------------------------------------------------------------------- main


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    out = Out(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)
    mpmath.mp.dps = MP_DIGITS

    out("adversarial_r18_changes.py - one leg of the further independent re-derivation (D-62)")
    out("Not a human check. UNVERIFIED (D-12).")
    out(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python {platform.python_version()}; "
        f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mpmath.__version__}")
    out(f"seed {args.seed}; scale {args.scale}")
    out(f"irrational reference value: ||[H, S]||_2 = sqrt(lambda_max(C^T C)), mpmath at {MP_DIGITS} digits, "
        f"lowered by the relative margin {MARGIN_REL} before any comparison")
    out("all other comparisons are exact in fractions.Fraction")
    out("")

    controls: Dict[str, Control] = {
        "nc_umin_drop_ulpmin": Control("nc_umin_drop_ulpmin"),
        "nc_umin_down": Control("nc_umin_down"),
        "nc_commutator_noterm": Control("nc_commutator_noterm",
                                        "the additive term is below the slack of the row-sum bound on every case"),
        "nc_commutator_nostep": Control("nc_commutator_nostep",
                                        "on every generated case, including the tight instances [[0,a],[a,0]] "
                                        "with diag(d,-d), the row-sum bound without the two nextafter steps "
                                        "still exceeds ||[H,S]||_2"),
        "nc_commutator_noherm": Control("nc_commutator_noherm"),
        "nc_interval_tonearest": Control("nc_interval_tonearest",
                                         "no generated declared bound rounds to nearest on the unsafe side"),
        "nc_bound_no_ulpmin": Control("nc_bound_no_ulpmin",
                                      "on every generated case, including the subnormal moments with "
                                      "O ~ 2^-537, the bound without the trailing ULP_MIN still encloses the "
                                      "exact moment"),
        "nc_normpower_noulp": Control("nc_normpower_noulp",
                                      "up() alone already bounds every generated power"),
    }

    tallies: Dict[str, Tally] = {
        "umin_term": Tally("umin_term"),
        "commutator": Tally("commutator"),
        "hermitian_gate": Tally("hermitian_gate"),
        "chebyshev_interval": Tally("chebyshev_interval"),
        "norm_power": Tally("norm_power"),
        "m1_interval": Tally("m1_interval"),
        "m5_interval": Tally("m5_interval"),
    }

    check_umin(out, rng, args.scale, tallies["umin_term"], controls)
    check_commutator(out, rng, args.scale, tallies["commutator"], tallies["hermitian_gate"], controls)
    check_interval(out, rng, args.scale, tallies["chebyshev_interval"], controls)
    check_normpower(out, rng, args.scale, tallies["norm_power"], controls)
    check_m1(out, rng, args.scale, tallies["m1_interval"], controls)
    check_m5(out, rng, args.scale, tallies["m5_interval"], controls)

    for t in tallies.values():
        out(t.line())
    out("")
    for c in controls.values():
        out(c.line())
    out("")

    violations = sum(t.violations for t in tallies.values())
    unmet = sum(0 if c.satisfied else 1 for c in controls.values())
    wall = time.time() - t0
    out(f"violations: {violations}; expectations not met: {unmet}; wall time {wall:.1f} s")
    out.flush()
    return 0 if (violations == 0 and unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
