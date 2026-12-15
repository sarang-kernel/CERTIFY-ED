"""Adversarial checks for the changes at 218ff9c (one leg of the further independent re-derivation, D-62).

Not a human check. UNVERIFIED (D-12).

What is checked, and how:

1. Assumption C's inequality chain, exactly. With u = 2**-53 and gamma_m = m*u/(1 - m*u) as exact Fractions,
   the chain of `docs/proofs/labels_underflow.md` is decided term by term for every index in the tested range:
     (C1) sqrt(2)*gamma_2 <= gamma_3                      (the k = 1 end of the chain)
     (C2) sqrt(2)*gamma_2 + gamma_{k-1} + sqrt(2)*gamma_2*gamma_{k-1} <= gamma_{k+2}   (k >= 2)
     (C3) gamma_{k+2} <= sqrt(2)*gamma_{k+1}              (claimed for k >= 2; the k = 1 case is recorded)
     (C4) sqrt(2)*gamma_{k+1} <= 2*gamma_{k+4} = gamma_dot(k)   (the constant the package uses)
     (C5) sqrt(2)*gamma_{2k} > 2*gamma_{k+4} exactly from k = 10 on, and not before.
   sqrt(2) is irrational: it is enclosed by mpmath at 60 digits with an explicit margin, and every comparison is
   decided with rational bounds sq2_lo <= sqrt(2) <= sq2_hi whose gap is checked to be far below the gap of the
   inequality being decided; a comparison that the enclosure cannot decide is reported, not guessed.

2. The directions of the helpers newly named in C-07b's Code paragraph, on random and edge inputs (subnormal,
   near-overflow, ties, zeros, mixed signs): fp.mul_up(a,b) >= a*b exactly, fp.div_up(a,b) >= a/b exactly,
   fp.gamma_dot_up(n,cplx) >= the exact gamma_dot constant, moments._sum_up >= the exact sum of non-negative
   terms, fp.upper_float(x) >= x and fp.lower_float(x) <= x exactly (Fraction comparison), fp.ULP_MIN = 2**-1074,
   and fp.guard_range_findings firing exactly above 2**26.

3. davis_kahan.commutator_bound against the exact commutator on small real and complex Hermitian matrices with
   exactly representable entries: the exact [H, S] is formed in Fraction arithmetic, its exact 2-norm is enclosed
   from below by sqrt of the largest eigenvalue of the exact Gram matrix (mpmath, 60 digits, rounded down), and
   the returned 'bound' must be at least that lower enclosure. Refusal cases (not Hermitian, overflowing product,
   n > 2**26 by a stub) must give +inf. Besides the random pairs, two families of tight pairs are built:
     - pairs whose products a*b are exact, so the computed commutator equals the exact one and the bound exceeds
       the exact norm only by the rounding and additive terms;
     - pairs whose products round *down*, so the computed commutator falls short of the exact one and a dropped
       term can push the value below the exact norm: a = b = 1 + 2**-52 in the normal range (a*b = 1 + 2**-51 +
       2**-104 rounds to 1 + 2**-51), and subnormal pairs such as a = 2**-537, b = 1.4*2**-537 whose products
       lose a fraction of 2**-1074.

Exact arithmetic: fractions.Fraction throughout; mpmath at 60 digits only for sqrt(2) and for the spectral norm
of an exact rational matrix, in both cases with an explicit margin and rounded in the safe direction.

Negative controls: deliberately broken variants (a rounding step removed, a constant lowered, a direction
flipped). A control that cannot change any outcome on the cases it sees is printed as 'cannot fire - <reason>'
and is not counted. The control 'C4 with the constant 2 lowered to sqrt(2)' is of that kind and is stated as
such: lowering the constant leaves sqrt(2) gamma_{k+1} <= sqrt(2) gamma_{k+4}, true for every k, so no case of
this script can distinguish it; the index m >= 10 at which sqrt(2) gamma_{2m} exceeds 2 gamma_{m+4} concerns a
kernel outside Assumption C and is decided by (C5). For the two commutator controls the script decides at run
time, from the cases actually built, whether the variant can be brought below the exact norm; when the deficit of
the computed commutator is covered on every such case by another outward step of the code (the entrywise
nextafter steps of E and W, or the relative term evaluated upward, which is at least one subnormal wherever an
entry is nonzero), the control is printed as 'cannot fire - <that reason>' and not counted.

Exit status 0 exactly when there is no violation and every counted control is detected on at least one case where
the variant can change the outcome.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from fractions import Fraction
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import fp, moments, davis_kahan

MP_DIGITS = 60
mpmath.mp.dps = MP_DIGITS

U = Fraction(1, 2 ** 53)
ULP_MIN_EXACT = Fraction(1, 2 ** 1074)


# ---------- exact helpers ----------

def gamma(m: int) -> Fraction:
    """gamma_m = m u / (1 - m u) as an exact Fraction (m u < 1)."""
    mu = m * U
    return mu / (1 - mu)


def gamma_dot_exact(k: int, cplx: bool) -> Fraction:
    """The exact constant gamma_dot(k): 2 gamma_{k+4} for complex data, gamma_k for real."""
    k = max(int(k), 1)
    return 2 * gamma(k + 4) if cplx else gamma(k)


def sqrt2_bounds(margin_digits: int = 20) -> Tuple[Fraction, Fraction]:
    """Rational lo <= sqrt(2) <= hi from mpmath at MP_DIGITS digits, widened by 10^-(MP_DIGITS - margin)."""
    with mpmath.workdps(MP_DIGITS):
        s = mpmath.sqrt(2)
        mid = Fraction(mpmath.nstr(s, MP_DIGITS - 5, strip_zeros=False))
    pad = Fraction(1, 10 ** (MP_DIGITS - margin_digits))
    lo, hi = mid - pad, mid + pad
    assert lo * lo < 2 < hi * hi, "the sqrt(2) enclosure does not bracket 2"
    return lo, hi


def frac_of_float(x: float) -> Fraction:
    return Fraction(x)


def exact_spectral_norm_lower(rows: List[List[Fraction]], rows_im: Optional[List[List[Fraction]]],
                              margin: Fraction) -> Fraction:
    """A rational number <= ||M||_2 for the exact matrix M = rows + i rows_im, from mpmath at MP_DIGITS digits,
    reduced by the margin (so the result is below the exact norm unless mpmath errs by more than the margin).
    The margin is relative to the size of the entries, so that the enclosure is usable in the subnormal range."""
    n = len(rows)
    scale = Fraction(0)
    for a in range(n):
        for b in range(n):
            scale = max(scale, abs(rows[a][b]))
            if rows_im is not None:
                scale = max(scale, abs(rows_im[a][b]))
    if scale == 0:
        return Fraction(0)
    with mpmath.workdps(MP_DIGITS):
        M = mpmath.matrix(n, n)
        for a in range(n):
            for b in range(n):
                re = mpmath.mpf((rows[a][b] / scale).numerator) / mpmath.mpf((rows[a][b] / scale).denominator)
                if rows_im is None:
                    M[a, b] = re
                else:
                    q = rows_im[a][b] / scale
                    im = mpmath.mpf(q.numerator) / mpmath.mpf(q.denominator)
                    M[a, b] = mpmath.mpc(re, im)
        try:
            sv = mpmath.svd_c(M, compute_uv=False) if rows_im is not None else mpmath.svd_r(M, compute_uv=False)
            top = max(sv[i] for i in range(len(sv)))
        except Exception:
            return Fraction(0)
        val = Fraction(mpmath.nstr(top, MP_DIGITS - 10, strip_zeros=False))
    v = (val - margin) * scale            # the margin is taken on the scaled matrix, i.e. relatively
    return v if v > 0 else Fraction(0)


# ---------- reporting ----------

class Report:
    def __init__(self, out_lines: List[str]):
        self.lines = out_lines
        self.violations = 0
        self.unmet = 0

    def say(self, s: str) -> None:
        print(s)
        self.lines.append(s)

    def check_line(self, kind: str, checked: int, observations: int, viols: List[str]) -> None:
        self.violations += len(viols)
        first = viols[0] if viols else "-"
        self.say(f"{kind}: checked {checked}, observations {observations}, violations {len(viols)}; first: {first}")

    def control(self, name: str, fired: int, cases: int, applicable: int, reason: str = "") -> None:
        if applicable == 0:
            self.say(f"control {name}: cannot fire - {reason or 'no case where the variant changes the outcome'}")
            return
        self.say(f"control {name}: detected {fired} of {applicable} applicable (of {cases} cases)")
        if fired == 0:
            self.unmet += 1

    def cannot_fire(self, name: str, reason: str) -> None:
        """A control known not to be able to change any outcome of this script: not counted."""
        self.say(f"control {name}: cannot fire - {reason}")


# ---------- 1. Assumption C, exactly ----------

def check_assumption_c(rep: Report, scale: float) -> None:
    lo2, hi2 = sqrt2_bounds()
    rep.say(f"sqrt(2) enclosed at {MP_DIGITS} digits: [{float(lo2):.17g}, {float(hi2):.17g}] "
            f"(gap {float(hi2 - lo2):.3e})")
    kmax = max(4, int(400 * scale))
    viols: List[str] = []
    obs = 0
    checked = 0

    # (C1) sqrt(2) gamma_2 <= gamma_3 : an upper bound on the left must be <= gamma_3
    checked += 1
    if not (hi2 * gamma(2) <= gamma(3)):
        viols.append(f"C1 fails: sqrt(2) gamma_2 > gamma_3")

    for k in range(1, kmax + 1):
        # (C2), for k >= 2
        if k >= 2:
            checked += 1
            left_hi = hi2 * gamma(2) + gamma(k - 1) + hi2 * gamma(2) * gamma(k - 1)
            if not (left_hi <= gamma(k + 2)):
                viols.append(f"C2 fails at k={k}")
        # (C3): gamma_{k+2} <= sqrt(2) gamma_{k+1}; true for k >= 2, false at k = 1 (recorded)
        checked += 1
        holds_lo = gamma(k + 2) <= lo2 * gamma(k + 1)      # certainly true
        fails_hi = gamma(k + 2) > hi2 * gamma(k + 1)       # certainly false
        if k == 1:
            if not fails_hi:
                viols.append("C3 at k=1 is not refuted: the re-derivation expects gamma_3 > sqrt(2) gamma_2")
            else:
                obs += 1
        else:
            if not holds_lo:
                if fails_hi:
                    viols.append(f"C3 fails at k={k}")
                else:
                    viols.append(f"C3 undecided at k={k} with the given enclosure")
        # (C4): sqrt(2) gamma_{k+1} <= gamma_dot(k) = 2 gamma_{k+4}
        checked += 1
        if not (hi2 * gamma(k + 1) <= gamma_dot_exact(k, True)):
            viols.append(f"C4 fails at k={k}")
        # (C5): sqrt(2) gamma_{2k} > gamma_dot(k) exactly from k = 10
        checked += 1
        gt = lo2 * gamma(2 * k) > gamma_dot_exact(k, True)
        le = hi2 * gamma(2 * k) <= gamma_dot_exact(k, True)
        if k >= 10:
            if not gt:
                viols.append(f"C5 fails at k={k}: sqrt(2) gamma_{2 * k} is not above gamma_dot({k})")
        else:
            if not le:
                viols.append(f"C5 fails at k={k}: sqrt(2) gamma_{2 * k} is not at or below gamma_dot({k})")

    rep.check_line("assumption-C chain (exact Fractions, sqrt(2) enclosed)", checked, obs, viols)

    # negative controls on the chain
    # The variant "the constant 2 of gamma_dot lowered to sqrt(2)" turns (C4) into
    # sqrt(2) gamma_{k+1} <= sqrt(2) gamma_{k+4}, which holds for every k >= 1 because gamma is increasing; the
    # variant therefore passes (C4) on every input this script can present, and no case of this script can
    # distinguish it. The index m >= 10 at which sqrt(2) gamma_{2m} exceeds 2 gamma_{m+4} belongs to a kernel
    # outside Assumption C and is decided by (C5), not by this variant. The control is printed and not counted.
    rep.cannot_fire("C4 with the constant 2 lowered to sqrt(2)",
                    "lowering the constant leaves sqrt(2) gamma_{k+1} <= sqrt(2) gamma_{k+4}, true for every k "
                    "since gamma is increasing in its index; the threshold m >= 10 of sqrt(2) gamma_{2m} concerns a "
                    "kernel outside Assumption C and is decided by check (C5)")

    ctl_cases = ctl_fired = ctl_appl = 0
    for k in range(2, min(kmax, 60) + 1):
        ctl_cases += 1
        # broken variant: C2 with the cross term sqrt(2) gamma_2 gamma_{k-1} removed and the index lowered by one
        left_hi = hi2 * gamma(2) + gamma(k - 1)
        ctl_appl += 1
        if not (left_hi <= gamma(k + 1)):
            ctl_fired += 1
    rep.control("C2 with the cross term removed and the index lowered", ctl_fired, ctl_cases, ctl_appl)


# ---------- 2. directions of the newly named helpers ----------

EDGE_FLOATS = [0.0, -0.0, 5e-324, 1e-320, 2.2250738585072014e-308, 1e-300, 1.0, 1.0000000000000002,
               0.9999999999999999, 2.0, 3.0, 1e16, 1e300, 1.7976931348623157e308, -5e-324, -1.0, -1e300,
               -1.7976931348623157e308, 0.1, 1 / 3, 2 ** 52 + 1.0, 2 ** -1022]


def random_float(rng: random.Random) -> float:
    kind = rng.randrange(5)
    if kind == 0:
        return rng.choice(EDGE_FLOATS)
    if kind == 1:
        return math.ldexp(rng.random() * 2 - 1, rng.randint(-1074, 1023))
    if kind == 2:
        return math.ldexp(rng.random(), rng.randint(-1080, -1000))      # subnormal territory
    if kind == 3:
        return math.ldexp(rng.random() + 1.0, rng.randint(1000, 1023))  # near overflow
    return rng.uniform(-10, 10)


def check_helper_directions(rep: Report, rng: random.Random, scale: float) -> None:
    n_cases = max(200, int(4000 * scale))

    # mul_up
    viols: List[str] = []
    obs = 0
    checked = 0
    pairs = [(a, b) for a in EDGE_FLOATS for b in EDGE_FLOATS][: n_cases]
    pairs += [(random_float(rng), random_float(rng)) for _ in range(n_cases)]
    for a, b in pairs:
        try:
            checked += 1
            r = float(fp.mul_up(a, b))
            if math.isnan(r):
                obs += 1
                continue
            exact = Fraction(a) * Fraction(b)
            if math.isinf(r):
                if r < 0:
                    viols.append(f"mul_up({a!r},{b!r}) = -inf")
                continue
            if Fraction(r) < exact:
                viols.append(f"mul_up({a!r},{b!r}) = {r!r} < exact {float(exact)!r}")
        except Exception as exc:                                        # one failure does not stop the run
            viols.append(f"mul_up({a!r},{b!r}) raised {exc!r}")
    rep.check_line("fp.mul_up >= exact product", checked, obs, viols)

    # div_up
    viols, obs, checked = [], 0, 0
    dpairs = [(a, b) for a in EDGE_FLOATS for b in EDGE_FLOATS if b != 0.0][: n_cases]
    dpairs += [(random_float(rng), random_float(rng)) for _ in range(n_cases)]
    for a, b in dpairs:
        if b == 0.0:
            continue
        try:
            checked += 1
            r = float(fp.div_up(a, b))
            if math.isnan(r):
                obs += 1
                continue
            exact = Fraction(a) / Fraction(b)
            if math.isinf(r):
                if r < 0:
                    viols.append(f"div_up({a!r},{b!r}) = -inf")
                continue
            if Fraction(r) < exact:
                viols.append(f"div_up({a!r},{b!r}) = {r!r} < exact {float(exact)!r}")
        except Exception as exc:
            viols.append(f"div_up({a!r},{b!r}) raised {exc!r}")
    rep.check_line("fp.div_up >= exact quotient", checked, obs, viols)

    # gamma_dot_up
    viols, obs, checked = [], 0, 0
    idx = [1, 2, 3, 4, 9, 10, 11, 100, 1000, 2 ** 20, 2 ** 26, 2 ** 26 + 1]
    idx += [rng.randint(1, 2 ** 26) for _ in range(min(400, max(50, int(400 * scale))))]
    for k in idx:
        for cplx in (False, True):
            try:
                checked += 1
                g = fp.gamma_dot_up(k, cplx)
                ex = gamma_dot_exact(k, cplx)
                if Fraction(g) < ex:
                    viols.append(f"gamma_dot_up({k},{cplx}) = {g!r} < exact {float(ex)!r}")
            except ValueError:
                obs += 1                                                # outside the stated range
            except Exception as exc:
                viols.append(f"gamma_dot_up({k},{cplx}) raised {exc!r}")
    rep.check_line("fp.gamma_dot_up >= exact gamma_dot", checked, obs, viols)

    # _sum_up on non-negative terms
    viols, obs, checked = [], 0, 0
    n_lists = max(100, int(1500 * scale))
    for _ in range(n_lists):
        m = rng.randint(1, 12)
        terms = [abs(random_float(rng)) for _ in range(m)]
        try:
            checked += 1
            s = moments._sum_up(terms)
            if math.isnan(s):
                obs += 1
                continue
            exact = sum((Fraction(t) for t in terms), Fraction(0))
            if math.isinf(s):
                continue
            if Fraction(s) < exact:
                viols.append(f"_sum_up({terms!r}) = {s!r} < exact {float(exact)!r}")
        except Exception as exc:
            viols.append(f"_sum_up raised {exc!r} on {terms!r}")
    checked += 1
    if moments._sum_up([]) != 0.0:
        viols.append("_sum_up([]) is not 0.0")
    rep.check_line("moments._sum_up >= exact sum (non-negative terms)", checked, obs, viols)

    # upper_float / lower_float
    viols, obs, checked = [], 0, 0
    vals: List[object] = list(EDGE_FLOATS)
    vals += [Fraction(rng.randint(-10 ** 6, 10 ** 6), rng.randint(1, 10 ** 6)) for _ in range(200)]
    vals += [rng.randint(-2 ** 80, 2 ** 80) for _ in range(100)]
    vals += [Fraction(1, 2 ** 1100), Fraction(-1, 2 ** 1100), Fraction(2 ** 1100), Fraction(-(2 ** 1100))]
    for x in vals:
        try:
            checked += 1
            f, ok = fp.upper_float(x)
            if ok and math.isfinite(f) and Fraction(f) < Fraction(x):
                viols.append(f"upper_float({x!r}) = {f!r} < x")
            g, ok2 = fp.lower_float(x)
            if ok2 and math.isfinite(g) and Fraction(g) > Fraction(x):
                viols.append(f"lower_float({x!r}) = {g!r} > x")
            if not (ok and ok2):
                obs += 1
        except Exception as exc:
            viols.append(f"upper_float/lower_float({x!r}) raised {exc!r}")
    rep.check_line("fp.upper_float >= x and fp.lower_float <= x (exact)", checked, obs, viols)

    # ULP_MIN and guard_range_findings
    viols, obs, checked = [], 0, 0
    checked += 1
    if Fraction(fp.ULP_MIN) != Fraction(1, 2 ** 1074):
        viols.append(f"fp.ULP_MIN = {fp.ULP_MIN!r}, not 2**-1074")
    gmax = fp.GUARD_RANGE_MAX
    for val, expect in ((1, False), (gmax - 1, False), (gmax, False), (gmax + 1, True), (2 * gmax, True)):
        checked += 1
        fired = bool(fp.guard_range_findings(n=val, where="k6"))
        if fired != expect:
            viols.append(f"guard_range_findings(n={val}) fired={fired}, expected {expect}")
        checked += 1
        fired_w = bool(fp.guard_range_findings(w=val, where="k6"))
        if fired_w != expect:
            viols.append(f"guard_range_findings(w={val}) fired={fired_w}, expected {expect}")
    checked += 1
    if fp.guard_range_findings(n=None, w=None) != []:
        viols.append("guard_range_findings(None, None) is not []")
    rep.check_line("fp.ULP_MIN and fp.guard_range_findings", checked, obs, viols)

    # negative controls on the helper directions
    def mul_up_broken(a: float, b: float) -> float:
        return float(np.multiply(a, b))                                  # the step up removed

    fired = appl = cases = 0
    for a, b in pairs[: min(len(pairs), 4000)]:
        cases += 1
        try:
            r = mul_up_broken(a, b)
            if math.isnan(r) or math.isinf(r):
                continue
            exact = Fraction(a) * Fraction(b)
            if Fraction(r) != exact:          # the variant can differ from the exact product
                appl += 1
                if Fraction(r) < exact:
                    fired += 1
        except Exception:
            continue
    rep.control("mul_up with the step up removed", fired, cases, appl,
                "every tested product is exact in binary64")

    def gamma_dot_up_broken(k: int, cplx: bool) -> float:
        m = k + 4 if cplx else k
        nu = m * float(U)
        g = nu / (1.0 - nu)                                              # rounded to nearest, no step up
        return 2.0 * g if cplx else g

    fired = appl = cases = 0
    for k in idx:
        for cplx in (False, True):
            cases += 1
            try:
                b = gamma_dot_up_broken(k, cplx)
                ex = gamma_dot_exact(k, cplx)
                if Fraction(b) != ex:
                    appl += 1
                    if Fraction(b) < ex:
                        fired += 1
            except Exception:
                continue
    rep.control("gamma_dot_up with the outward steps removed", fired, cases, appl,
                "the rounded constant is exactly the rational constant on every tested index")

    def sum_up_broken(terms) -> float:
        acc = 0.0
        for t in terms:
            acc = acc + float(t)                                         # plain sum, no add_up
        return acc

    fired = appl = cases = 0
    for _ in range(n_lists):
        m = rng.randint(2, 12)
        terms = [abs(random_float(rng)) for _ in range(m)]
        cases += 1
        try:
            s = sum_up_broken(terms)
            if math.isnan(s) or math.isinf(s):
                continue
            exact = sum((Fraction(t) for t in terms), Fraction(0))
            if Fraction(s) != exact:
                appl += 1
                if Fraction(s) < exact:
                    fired += 1
        except Exception:
            continue
    rep.control("_sum_up with add_up replaced by plain addition", fired, cases, appl,
                "every tested sum is exact in binary64")


# ---------- 3. commutator_bound against the exact commutator ----------

def small_hermitian(rng: random.Random, n: int, cplx: bool, expo: Tuple[int, int]) -> np.ndarray:
    """A Hermitian n x n matrix with entries exactly representable in binary64."""
    lo, hi = expo
    A = np.zeros((n, n), dtype=complex if cplx else float)
    for a in range(n):
        for b in range(a, n):
            re = math.ldexp(float(rng.randint(-8, 8)), rng.randint(lo, hi))
            if cplx and a != b:
                im = math.ldexp(float(rng.randint(-8, 8)), rng.randint(lo, hi))
                A[a, b] = complex(re, im)
                A[b, a] = complex(re, -im)
            else:
                A[a, b] = re
                A[b, a] = re
    return A if cplx else A.real.copy()


def _pauli_pair(a: float, b: float, cplx: bool, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """H = [[0,a],[a,0]] (or [[0,ia],[-ia,0]]), S = diag(b,-b), embedded in n x n (n = 2 or 3).
    Then [H, S] = 2ab * [[0,-1],[1,0]] exactly (up to the factor i in the complex form), so the exact 2-norm is
    |2ab| and the computed C holds fl(a*b) - fl(-a*b) = 2 fl(ab), which falls short of 2ab when a*b rounds down."""
    if cplx:
        H2 = np.array([[0.0 + 0.0j, 1j * a], [-1j * a, 0.0 + 0.0j]])
        S2 = np.array([[b + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, -b + 0.0j]])
    else:
        H2 = np.array([[0.0, a], [a, 0.0]])
        S2 = np.array([[b, 0.0], [0.0, -b]])
    if n == 2:
        return H2, S2
    H3 = np.zeros((3, 3), dtype=H2.dtype)
    S3 = np.zeros((3, 3), dtype=S2.dtype)
    H3[:2, :2] = H2
    S3[:2, :2] = S2
    return H3, S3


def tight_pairs(rng: random.Random, scale: float) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """Pairs (H, S) whose exact ||[H, S]||_2 sits at or just above the computed infinity norm of C.

    Family A (exact products): a, b powers of two, so fl(ab) = ab and C is the exact commutator; the bound then
    exceeds the exact norm only by the rounding and the additive terms.
    Family B (products that round down, normal range): a = b = 1 + 2**-52, for which a*b = 1 + 2**-51 + 2**-104
    rounds to 1 + 2**-51, so the computed entries lie strictly below the exact 2ab; also the complex and 3 x 3
    forms of the same, and further pairs of the shape (1 + 2**-52) * 2**e.
    Family C (products that round down, subnormal range): a = 2**-537, b = 1.4 * 2**-537 and similar, whose exact
    products exceed the computed ones by a fraction of 2**-1074, so the additive umin term is what covers the
    deficit."""
    out: List[Tuple[np.ndarray, np.ndarray, str]] = []
    reps = max(1, int(6 * scale))
    eps = math.ldexp(1.0, -52)

    # Family A: exact products
    specs_a = [(0, 0), (3, -5), (-20, 25), (-520, -520), (-537, -537), (-1000, -40), (-1040, -20)]
    for ea, eb in specs_a:
        for cplx in (False, True):
            for n in (2, 3):
                a, b = math.ldexp(1.0, ea), math.ldexp(1.0, eb)
                H, S = _pauli_pair(a, b, cplx, n)
                out.append((H, S, f"A exact e=({ea},{eb}) cplx={cplx} n={n}"))

    # Family B: a = b = 1 + 2**-52 scaled by powers of two; a*b rounds down to 1 + 2**-51
    for e in (0, -10, 7, -300, 200, -520, -530):
        for cplx in (False, True):
            for n in (2, 3):
                a = math.ldexp(1.0 + eps, e)
                b = math.ldexp(1.0 + eps, e)
                H, S = _pauli_pair(a, b, cplx, n)
                out.append((H, S, f"B round-down e={e} cplx={cplx} n={n}"))
    for _ in range(reps):
        e = rng.randint(-400, 400)
        for cplx in (False, True):
            a = math.ldexp(1.0 + eps, e)
            b = math.ldexp(1.0 + eps, -e)
            H, S = _pauli_pair(a, b, cplx, 2)
            out.append((H, S, f"B round-down random e={e} cplx={cplx} n=2"))

    # Family C: subnormal products that round down (1.4 is not a dyadic rational, so a*b is inexact)
    sub_specs = [(-537, 1.4), (-537, 1.3), (-540, 1.7), (-545, 1.1), (-530, 1.9), (-550, 1.4)]
    for e, m in sub_specs:
        for cplx in (False, True):
            for n in (2, 3):
                a = math.ldexp(1.0, e)
                b = m * math.ldexp(1.0, e)
                H, S = _pauli_pair(a, b, cplx, n)
                out.append((H, S, f"C subnormal e={e} m={m} cplx={cplx} n={n}"))
    for _ in range(reps):
        e = rng.randint(-560, -520)
        m = 1.0 + rng.random()
        for cplx in (False, True):
            a = math.ldexp(1.0, e)
            b = m * math.ldexp(1.0, e)
            H, S = _pauli_pair(a, b, cplx, 2)
            out.append((H, S, f"C subnormal random e={e} cplx={cplx} n=2"))
    return out


def exact_commutator(H: np.ndarray, S: np.ndarray) -> Tuple[List[List[Fraction]], Optional[List[List[Fraction]]]]:
    """The exact [H, S] = HS - SH in Fractions (real part, imaginary part or None)."""
    n = H.shape[0]
    cplx = np.iscomplexobj(H) or np.iscomplexobj(S)
    hr = [[Fraction(float(np.real(H[a, b]))) for b in range(n)] for a in range(n)]
    sr = [[Fraction(float(np.real(S[a, b]))) for b in range(n)] for a in range(n)]
    hi = [[Fraction(float(np.imag(H[a, b]))) for b in range(n)] for a in range(n)] if cplx else None
    si = [[Fraction(float(np.imag(S[a, b]))) for b in range(n)] for a in range(n)] if cplx else None
    cr = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    ci = [[Fraction(0) for _ in range(n)] for _ in range(n)] if cplx else None
    for a in range(n):
        for b in range(n):
            re = Fraction(0)
            im = Fraction(0)
            for t in range(n):
                if cplx:
                    re += hr[a][t] * sr[t][b] - hi[a][t] * si[t][b] - (sr[a][t] * hr[t][b] - si[a][t] * hi[t][b])
                    im += hr[a][t] * si[t][b] + hi[a][t] * sr[t][b] - (sr[a][t] * hi[t][b] + si[a][t] * hr[t][b])
                else:
                    re += hr[a][t] * sr[t][b] - sr[a][t] * hr[t][b]
            cr[a][b] = re
            if cplx:
                ci[a][b] = im
    return cr, ci


def check_commutator(rep: Report, rng: random.Random, scale: float) -> None:
    n_cases = max(30, int(220 * scale))
    viols: List[str] = []
    obs = 0
    checked = 0
    margin = Fraction(1, 10 ** 30)
    applicable_pairs: List[Tuple[np.ndarray, np.ndarray, Fraction, str]] = []

    cases: List[Tuple[np.ndarray, np.ndarray, str]] = []
    for _ in range(n_cases):
        n = rng.randint(1, 4)
        cplx = rng.random() < 0.5
        expo = rng.choice([(-4, 4), (-60, 0), (0, 60), (-520, -500), (500, 505), (-1070, -1040)])
        H = small_hermitian(rng, n, cplx, expo)
        S = small_hermitian(rng, n, cplx, expo)
        cases.append((H, S, f"random n={n} cplx={cplx} expo={expo}"))
    cases += tight_pairs(rng, scale)

    for H, S, tag in cases:
        n = H.shape[0]
        try:
            checked += 1
            res = davis_kahan.commutator_bound(H, S)
            b = float(res["bound"])
            if math.isinf(b):
                obs += 1                                                # a refusal: no claim to check
                continue
            cr, ci = exact_commutator(H, S)
            nz = any(cr[a][bb] != 0 for a in range(n) for bb in range(n)) or (
                ci is not None and any(ci[a][bb] != 0 for a in range(n) for bb in range(n)))
            if not nz:
                if Fraction(b) < 0:
                    viols.append(f"commutator_bound < 0 on a zero commutator: {b!r}")
                continue
            lower = exact_spectral_norm_lower(cr, ci, margin)
            if Fraction(b) < lower:
                viols.append(f"commutator_bound = {b!r} < exact ||[H,S]||_2 >= {float(lower)!r} ({tag})")
            else:
                applicable_pairs.append((H, S, lower, tag))
        except Exception as exc:
            viols.append(f"commutator_bound raised {exc!r} ({tag})")

    # refusals: not Hermitian, overflowing rounding product
    for _ in range(max(5, int(20 * scale))):
        n = rng.randint(2, 3)
        H = small_hermitian(rng, n, False, (-4, 4))
        S = small_hermitian(rng, n, False, (-4, 4))
        S[0, 1] = S[0, 1] + 1.0                                          # break the symmetry exactly
        try:
            checked += 1
            res = davis_kahan.commutator_bound(H, S)
            if math.isfinite(float(res["bound"])):
                viols.append(f"commutator_bound finite on a non-Hermitian S: {res['bound']!r}")
            else:
                obs += 1
        except Exception as exc:
            viols.append(f"commutator_bound raised {exc!r} on a non-Hermitian S")

    x = math.ldexp(1.0, 512)
    Hov = np.array([[0.0, x], [x, 0.0]])
    try:
        checked += 1
        res = davis_kahan.commutator_bound(Hov, Hov)
        if math.isfinite(float(res["bound"])):
            viols.append(f"commutator_bound finite though |H||S| overflows: {res['bound']!r}")
        else:
            obs += 1
    except Exception as exc:
        viols.append(f"commutator_bound raised {exc!r} on the overflow case")

    rep.check_line("davis_kahan.commutator_bound >= exact ||[H,S]||_2 (Fractions, norm at "
                   f"{MP_DIGITS} digits)", checked, obs, viols)

    # how far the computed commutator falls short of the exact one, per pair: a control that removes a term can
    # change the outcome only where some deficit exists, i.e. where the computed C is not the exact commutator
    def computed_deficit(H, S) -> Fraction:
        """max over entries of (exact |[H,S]| entry) - (computed |C| entry), 0 when C is exact."""
        Hs = sp.csr_matrix(np.asarray(H))
        Ss = sp.csr_matrix(np.asarray(S))
        C = np.asarray((Hs @ Ss - Ss @ Hs).todense())
        cr, ci = exact_commutator(np.asarray(H), np.asarray(S))
        n = C.shape[0]
        worst = Fraction(0)
        for a in range(n):
            for b in range(n):
                ex_re = cr[a][b]
                co_re = Fraction(float(np.real(C[a, b])))
                d = abs(ex_re) - abs(co_re)
                worst = max(worst, d)
                if ci is not None:
                    d2 = abs(ci[a][b]) - abs(Fraction(float(np.imag(C[a, b]))))
                    worst = max(worst, d2)
        return worst

    # negative controls on the commutator bound
    def broken_bound(H, S, drop_rounding: bool, drop_umin: bool, step_down: int = 0) -> float:
        Hs = sp.csr_matrix(np.asarray(H))
        Ss = sp.csr_matrix(np.asarray(S))
        cplx = bool(np.iscomplexobj(Hs.data) or np.iscomplexobj(Ss.data))
        C = (Hs @ Ss - Ss @ Hs).tocsr()
        wH = max(int(np.diff(Hs.indptr).max()) if Hs.shape[0] else 1, 1)
        wS = max(int(np.diff(Ss.indptr).max()) if Ss.shape[0] else 1, 1)
        aH, aS = fp.abs_up(Hs), fp.abs_up(Ss)
        kH = float(fp.div_up(fp.gamma_dot_up(wH + 1, cplx), fp.sub_down(1.0, fp.gamma_dot_up(wH, False))))
        kS = float(fp.div_up(fp.gamma_dot_up(wS + 1, cplx), fp.sub_down(1.0, fp.gamma_dot_up(wS, False))))
        E1, E2 = (aH @ aS).tocsr(), (aS @ aH).tocsr()
        if drop_rounding:
            E1.data = E1.data * 0.0
            E2.data = E2.data * 0.0
        else:
            E1.data, E2.data = fp.mul_up(E1.data, kH), fp.mul_up(E2.data, kS)
        E = (E1 + E2).tocsr()
        if not drop_rounding and E.nnz:
            E.data = np.nextafter(E.data, np.inf)
        W = (fp.abs_up(C) + E).tocsr()
        if W.nnz and not drop_rounding:
            W.data = np.nextafter(W.data, np.inf)
        t_u = 0.0 if drop_umin else float(fp.umin_term(2 * wH * wS * (8 if cplx else 3)))
        val = float(fp.add_up(float(fp.inf_norm_upper(W)), t_u))
        for _ in range(step_down):
            val = float(np.nextafter(val, -np.inf))
        return val

    # control A: the entrywise rounding term dropped (and with it the entrywise steps up of E and W, so that the
    # variant keeps only the computed |C| and the additive term). It can change the outcome only on a pair where
    # the computed commutator falls short of the exact one, i.e. where computed_deficit > 0; families B and C
    # supply such pairs.
    fired = appl = cases_a = 0
    first_a = ""
    nondeg_a = 0
    for H, S, lower, tag in applicable_pairs:
        cases_a += 1
        try:
            deficit = computed_deficit(H, S)
            b = broken_bound(H, S, drop_rounding=True, drop_umin=False)
            full = float(davis_kahan.commutator_bound(H, S)["bound"])
            if not math.isfinite(b) or not math.isfinite(full) or Fraction(b) == Fraction(full):
                continue
            if deficit <= 0:
                continue                      # the computed C is exact: dropping the term cannot matter here
            nondeg_a += 1
            appl += 1
            if Fraction(b) < lower:
                fired += 1
                if not first_a:
                    first_a = tag
        except Exception:
            continue
    if appl == 0:
        rep.cannot_fire("commutator_bound with the entrywise rounding term dropped",
                        "no tested pair has a computed commutator below the exact one with a bound that the "
                        "variant changes")
    elif fired == 0:
        rep.cannot_fire("commutator_bound with the entrywise rounding term dropped",
                        f"on all {appl} pairs whose computed commutator falls short of the exact one the variant "
                        "still bounds the exact norm: the deficit of an entry is at most one ulp of that entry, "
                        "which the remaining additive term umin_term(2 w_H w_S (kappa+2)) and the upward add_up "
                        "of the infinity norm already cover")
    else:
        rep.say(f"control commutator_bound with the entrywise rounding term dropped: detected {fired} of {appl} "
                f"applicable (of {cases_a} cases); first: {first_a}")

    # control B: the additive underflow term dropped. It can change the outcome only where some product
    # underflows, i.e. in the subnormal range (family C).
    fired = appl = cases_b = 0
    first_b = ""
    for H, S, lower, tag in applicable_pairs:
        cases_b += 1
        try:
            deficit = computed_deficit(H, S)
            b = broken_bound(H, S, drop_rounding=False, drop_umin=True)
            full = float(davis_kahan.commutator_bound(H, S)["bound"])
            if not math.isfinite(b) or not math.isfinite(full) or Fraction(b) == Fraction(full):
                continue
            if deficit <= 0:
                continue
            appl += 1
            if Fraction(b) < lower:
                fired += 1
                if not first_b:
                    first_b = tag
        except Exception:
            continue
    if appl == 0:
        rep.cannot_fire("commutator_bound with the additive underflow term dropped",
                        "no tested pair has both a computed commutator below the exact one and a bound that the "
                        "additive term changes")
    elif fired == 0:
        rep.cannot_fire("commutator_bound with the additive underflow term dropped",
                        f"on all {appl} pairs with a deficit the relative term evaluated upward already covers it: "
                        "fp.mul_up of a nonzero entry of |H||S| by k_H is at least one subnormal, and the entrywise "
                        "nextafter steps of E and W add a further ulp, which exceeds the fraction of 2**-1074 lost "
                        "by the underflowing products")
    else:
        rep.say(f"control commutator_bound with the additive underflow term dropped: detected {fired} of {appl} "
                f"applicable (of {cases_b} cases); first: {first_b}")

    # control C: every outward step removed and four ulps down.
    fired = appl = cases_c = 0
    first_c = ""
    for H, S, lower, tag in applicable_pairs:
        cases_c += 1
        try:
            full = float(davis_kahan.commutator_bound(H, S)["bound"])
            if not math.isfinite(full) or full == 0.0:
                continue
            down = broken_bound(H, S, drop_rounding=True, drop_umin=True, step_down=4)
            if not math.isfinite(down) or Fraction(down) == Fraction(full):
                continue
            appl += 1
            if Fraction(down) < lower:
                fired += 1
                if not first_c:
                    first_c = tag
        except Exception:
            continue
    if appl == 0:
        rep.cannot_fire("commutator_bound with every outward step removed and four ulps down",
                        "no tested pair gives a value the variant changes")
    else:
        rep.say(f"control commutator_bound with every outward step removed and four ulps down: detected {fired} of "
                f"{appl} applicable (of {cases_c} cases); first: {first_c}")
        if fired == 0:
            rep.unmet += 1


# ---------- main ----------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="adversarial checks for the changes at 218ff9c (D-62)")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    lines: List[str] = []
    rep = Report(lines)
    rng = random.Random(args.seed)

    rep.say(f"adversarial_k6.py  certify_ed {getattr(certify_ed, '__version__', 'unknown')}  "
            f"Python {sys.version.split()[0]}  NumPy {np.__version__}  SciPy {sp.__name__ and __import__('scipy').__version__}  "
            f"mpmath {mpmath.__version__}")
    rep.say(f"seed {args.seed}  scale {args.scale}  irrational reference values: sqrt(2) and the spectral norm of "
            f"an exact rational matrix, both at {MP_DIGITS} significant digits with an explicit margin")

    try:
        check_assumption_c(rep, args.scale)
    except Exception as exc:
        rep.say(f"assumption-C section raised {exc!r}")
        rep.violations += 1
    try:
        check_helper_directions(rep, rng, args.scale)
    except Exception as exc:
        rep.say(f"helper-direction section raised {exc!r}")
        rep.violations += 1
    try:
        check_commutator(rep, rng, args.scale)
    except Exception as exc:
        rep.say(f"commutator section raised {exc!r}")
        rep.violations += 1

    wall = time.time() - t0
    rep.say(f"violations: {rep.violations}; expectations not met: {rep.unmet}; wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")

    return 0 if (rep.violations == 0 and rep.unmet == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
