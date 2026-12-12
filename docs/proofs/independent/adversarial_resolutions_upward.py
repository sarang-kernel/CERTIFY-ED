"""Adversarial checks of the resolutions of three derivation documents (UNVERIFIED (D-12), not a human check).

One leg of the independent re-derivation of branch docs/d62-proofs. Three sections:

  A. fp_modulus-up.md, the corollary with the term w*2^-1075 and the refusals of modulus_up.
     Checked exactly (fractions.Fraction) for every stored entry: m >= |z| (Lemma M (i)), the tightness
     m <= |z|(1+12u) + 2^-1073, and the corollary's inequality
         fl(sum_j m_ij m_j) >= (1 - gamma_w) sum_j |a_ij||x_j| - w*2^-1075
     for finite moduli, evaluated with Fractions on the exact binary64 values; the no-underflow variant drops the
     additive term. Refusals (object arrays, scipy sparse, complex256) are checked to raise TypeError.

  B. s4_quantum-numbers.md, Lemma C, Lemma V and Corollary S4 through the code, including the earlier nan and
     np.float32 contraction-error cases. upper_float is compared with the exact least binary64 >= x computed
     from a Fraction (the comparison is made in Fractions, never through float(), so that values beyond the
     binary64 range do not raise); quantum_number_bound is compared with E evaluated exactly in Fractions; the
     Lemma V expression is evaluated exactly from the binary64 inputs.

  C. c12_labels.md, Corollary C12 and the call site, including the earlier subnormal case and J with exact ends.
     symmetry_label_bound is compared with D evaluated exactly from the converted arguments (Fraction), gamma_0
     is checked to be <= the exact sep + w/2 and width >= the exact w; the underflow scan is exercised on the
     earlier counterexample.

Exactness: every comparison of a computed binary64 bound with the quantity it must dominate is done in
fractions.Fraction, on the exact values of the binary64 inputs. mpmath (50 digits, with an explicit margin of
2^-45) is used only for the tightness bound of Lemma M (ii), where a square root forces an irrational quantity.

What is exact and what is an observation: a case whose inputs leave the stated hypotheses (a non-finite computed
value, a non-finite bound, a product of the row sum in the subnormal range where the no-underflow variant of the
corollary does not apply, an argument the code refuses) is counted as an observation, not as a violation. A
violation is a finite computed bound that is below the exact quantity it must dominate, with every input inside
the hypotheses.

Negative controls: for each section, deliberately broken re-implementations of the bounds (a rounding step
removed, a constant lowered, a direction flipped) that the script must detect on cases where the controlled
inequality is tight; such cases are constructed, not drawn at random. A control that cannot fire because the
bound has slack there is marked informational with its reason and is not counted.

Exit status 0 when there are no violations inside the hypotheses and every counted negative control is detected.
"""

from __future__ import annotations

import argparse
import decimal
import math
import random
import sys
import time
import traceback
import warnings
from fractions import Fraction

import mpmath
import numpy as np
import scipy
import scipy.sparse as sp

import certify_ed
from certify_ed import fp
from certify_ed.fp import (ULP_MIN, U, add_up, add_down, div_up, lower_float, mul_down, mul_up, modulus_up,
                           sub_down, sub_up, upper_float)
from certify_ed.eigenspace import quantum_number_bound
from certify_ed.davis_kahan import symmetry_label_bound

OMEGA = float(np.finfo(np.float64).max)
TINY = 2.0 ** -1022
FU = Fraction(1, 2 ** 53)
F_OMEGA = Fraction(OMEGA)
F_TINY = Fraction(2) ** -1022
F_ULP = Fraction(2) ** -1074

_OUT = []


def emit(line: str = "") -> None:
    print(line)
    _OUT.append(line)


class Tally:
    """Counts of one section. Script errors are kept apart from errors of the code under test."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.self_errors = 0
        self.code_errors = 0

    def ok(self) -> None:
        self.checked += 1

    def obs(self, msg: str) -> None:
        self.checked += 1
        self.observations += 1
        if self.observations <= 6:
            emit(f"    observation [{self.name}]: {msg}")

    def bad(self, msg: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.violations <= 12:
            emit(f"    VIOLATION [{self.name}]: {msg}")

    def code_exc(self, msg: str) -> None:
        """An exception raised by the code under test, inside the hypotheses: a finding."""
        self.checked += 1
        self.code_errors += 1
        self.violations += 1
        if self.code_errors <= 8:
            emit(f"    VIOLATION [{self.name}] exception in the code under test: {msg}")

    def oops(self, msg: str) -> None:
        """An exception in the script's own checking code: reported, never a violation, never fatal."""
        self.self_errors += 1
        if self.self_errors <= 8:
            emit(f"    script error [{self.name}]: {msg}")

    def report(self) -> None:
        emit(f"  {self.name}: checked {self.checked}, observations {self.observations}, "
             f"violations {self.violations} (of them {self.code_errors} exceptions of the code under test), "
             f"script errors {self.self_errors}")


# ------------------------------------------------------------- exact helpers


def to_fraction(x):
    """The exact value of x as a Fraction, or None when x has no exact finite rational value.

    Takes Python int/float/Fraction/Decimal and NumPy integer/floating scalars. Every other object, among them
    np.timedelta64 and np.datetime64 (which NumPy counts as integers in some operations but which have no
    rational value here), gives None. Never calls float() or int() on a value that may leave the binary64 range
    or that is not a number, so huge integers, Fractions, Decimals and date-like scalars do not raise.
    """
    if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return None
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        return Fraction(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        try:
            return Fraction(int(x))
        except (TypeError, ValueError, OverflowError):
            return None
    if isinstance(x, np.floating):
        try:
            v = x.item()
        except (TypeError, ValueError):
            return None
        if isinstance(v, float):
            return Fraction(v) if math.isfinite(v) else None
        return None                                   # longdouble: item() is not a Python float on every host
    if isinstance(x, decimal.Decimal):
        if x.is_nan() or x.is_infinite():
            return None
        try:
            return Fraction(x)
        except (TypeError, ValueError, ArithmeticError):
            return None
    return None


def is_real_scalar(x) -> bool:
    """True for the input types Lemma C covers (and Lemma L): a real Python or NumPy number, not a bool,
    not a duration or a date, not a string or a complex value."""
    if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    return isinstance(x, (int, float, Fraction, decimal.Decimal, np.integer, np.floating))


def F(x) -> Fraction:
    """Exact Fraction of a finite binary64 number (the script's own operands are always finite here)."""
    return Fraction(float(x))


def frac_or_none(x):
    """Fraction of a float, or None when it is not finite (so that no comparison raises)."""
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return Fraction(v) if math.isfinite(v) else None


def least_binary64_ge(q: Fraction):
    """The least element of F that is >= q, exactly, without any float() of an out-of-range value.

    Returns +inf when q > Omega. For q < -Omega the least element of F that is >= q is -Omega.
    """
    if q > F_OMEGA:
        return math.inf
    if q < -F_OMEGA:
        return -OMEGA
    f = float(q)                                      # in range: float() of a Fraction rounds to nearest
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def greatest_binary64_le(q: Fraction):
    if q < -F_OMEGA:
        return -math.inf
    if q > F_OMEGA:
        return OMEGA
    f = float(q)
    if Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def gamma_exact(n: int) -> Fraction:
    nu = Fraction(n) * FU
    if nu >= Fraction(1, 2):
        raise ValueError("gamma undefined")
    return nu / (1 - nu)


def rand_float(rng: random.Random, kind: str = "any") -> float:
    """A binary64 number from a mixture that reaches the subnormal and the near-overflow ends."""
    r = rng.random()
    if kind == "small" or (kind == "any" and r < 0.18):
        return math.ldexp(rng.randrange(1, 1 << 20), rng.randrange(-1074, -1000))
    if kind == "big" or (kind == "any" and r < 0.30):
        return math.ldexp(1.0 + rng.random(), rng.randrange(960, 1024))
    if r < 0.38:
        return 0.0
    if r < 0.50:
        return math.ldexp(rng.random() + 1e-9, rng.randrange(-700, 700))
    return rng.random() * rng.choice([1.0, 1e-3, 1e3])


# ---------------------------------------------------------------- section A


def section_a(rng: random.Random, scale: float) -> Tally:
    emit("A. fp_modulus-up.md: the corollary (w*2^-1075) and the refusals")
    t = Tally("A")

    # A1: Lemma M (i) m >= |z| and (ii) the tightness, exactly (mpmath only for the irrational |z|).
    n1 = max(1, int(6000 * scale))
    for _ in range(n1):
        x = y = None
        try:
            x = rng.choice([0.0, rand_float(rng), rand_float(rng, "small"), rand_float(rng, "big")])
            y = rng.choice([0.0, rand_float(rng), rand_float(rng, "small"), rand_float(rng, "big")])
            m = float(modulus_up(np.complex128(complex(x, y))))
        except Exception as exc:
            t.code_exc(f"modulus_up on ({x!r},{y!r}): {exc!r}")
            continue
        try:
            sq = F(x) ** 2 + F(y) ** 2
            if not math.isfinite(m):
                if sq <= F_OMEGA ** 2 and not (math.isinf(x) or math.isinf(y)):
                    t.obs(f"non-finite modulus for a finite z: x={x!r} y={y!r} -> {m}")
                else:
                    t.obs(f"non-finite modulus (overflow) for x={x!r} y={y!r}")
                continue
            if Fraction(m) ** 2 < sq:
                t.bad(f"m < |z|: x={x!r} y={y!r} m={m!r}")
                continue
            # (ii) m <= |z|(1+12u) + 2^-1073; the square root forces mpmath, with an explicit margin.
            if Fraction(m) ** 2 > sq * (1 + 12 * FU) ** 2:
                with mpmath.workdps(60):
                    az = mpmath.sqrt(mpmath.mpf(sq.numerator) / mpmath.mpf(sq.denominator))
                    rhs = az * (1 + 12 * mpmath.mpf(2) ** -53) + mpmath.mpf(2) ** -1073
                    if mpmath.mpf(m) > rhs * (1 + mpmath.mpf(2) ** -45):
                        t.bad(f"m above the tightness bound of Lemma M (ii): x={x!r} y={y!r} m={m!r}")
                        continue
            t.ok()
        except Exception:
            t.oops(f"A1 checking code: {traceback.format_exc(limit=1).strip()}")

    # A2: the corollary on rows of finite non-negative moduli, exactly.
    def corollary_rhs(a, b, w, no_uf):
        s = sum((Fraction(p) * Fraction(q) for p, q in zip(a, b)), Fraction(0))
        rhs = (1 - gamma_exact(w)) * s
        if not no_uf:
            rhs -= Fraction(w) * Fraction(2) ** -1075
        return rhs

    def no_underflow(a, b) -> bool:
        for p, q in zip(a, b):
            pr = Fraction(p) * Fraction(q)
            if pr != 0 and pr < F_TINY:
                return False
        return True

    n2 = max(1, int(5000 * scale))
    for _ in range(n2):
        a = b = None
        w = 0
        try:
            w = rng.randrange(1, 13)
            mode = rng.random()
            if mode < 0.30:                            # products in the subnormal range (the additive term)
                a = [math.ldexp(1.0 + rng.random(), rng.randrange(-700, -530)) for _ in range(w)]
                b = [math.ldexp(1.0 + rng.random(), rng.randrange(-700, -530)) for _ in range(w)]
            elif mode < 0.45:                          # exactly at the subnormal boundary
                a = [math.ldexp(1.0, -511) for _ in range(w)]
                b = [math.ldexp(1.0, rng.choice([-511, -512, -513, -560])) for _ in range(w)]
            elif mode < 0.60:                          # near overflow
                a = [abs(rand_float(rng, "big")) for _ in range(w)]
                b = [abs(rand_float(rng)) for _ in range(w)]
            elif mode < 0.75:                          # wide spread: cancellation-free but badly scaled
                a = [abs(rand_float(rng)) for _ in range(w)]
                b = [abs(rand_float(rng, "small")) for _ in range(w)]
            else:
                a = [abs(rand_float(rng)) for _ in range(w)]
                b = [abs(rand_float(rng)) for _ in range(w)]
            if not all(math.isfinite(v) for v in a + b):
                continue
            got = 0.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for p, q in zip(a, b):
                    got = got + p * q
        except Exception as exc:
            t.oops(f"A2 row construction: {exc!r}")
            continue
        try:
            if not math.isfinite(got):
                t.obs(f"non-finite row sum (w={w}): outside the hypotheses (finite moduli, finite sum)")
                continue
            nu = no_underflow(a, b)
            if Fraction(got) < corollary_rhs(a, b, w, nu):
                t.bad(f"corollary fails: w={w} a={a!r} b={b!r} got={got!r} (no_underflow={nu})")
                continue
            if not nu and Fraction(got) < corollary_rhs(a, b, w, True):
                t.obs(f"the additive term w*2^-1075 is needed here (w={w}): a product underflows, so the "
                      f"no-underflow variant does not apply (outside its hypothesis)")
                continue
            t.ok()
        except Exception:
            t.oops(f"A2 checking code: {traceback.format_exc(limit=1).strip()}")

    # A3: the refusals.
    for obj, what in ((np.array([1 + 1j], dtype=object), "object array"),
                      (np.array(["a"], dtype=object), "object array of strings"),
                      (sp.csr_matrix(np.eye(2)), "sparse matrix"),
                      (sp.csr_matrix(np.eye(2), dtype=np.complex128), "complex sparse matrix")):
        try:
            modulus_up(obj)
            t.bad(f"modulus_up accepted a {what}")
        except TypeError:
            t.ok()
        except Exception as exc:
            t.bad(f"modulus_up raised {exc!r} (not TypeError) on a {what}")
    if hasattr(np, "clongdouble") and np.finfo(np.clongdouble).nmant > 52:
        try:
            modulus_up(np.array([1 + 1j], dtype=np.clongdouble))
            t.bad("modulus_up accepted a complex256 array")
        except TypeError:
            t.ok()
        except Exception as exc:
            t.bad(f"modulus_up raised {exc!r} (not TypeError) on complex256")
    else:
        t.obs("np.clongdouble is not wider than binary64 on this host: the refusal is untested")

    # A4: integers and booleans, including the most negative int64 (np.abs would wrap).
    ints = [-(2 ** 63), -(2 ** 63) + 1, 2 ** 53, 2 ** 53 + 1, 2 ** 53 - 1, -(2 ** 60) - 7, 0, 5, 2 ** 62 + 3]
    for _ in range(max(1, int(400 * scale))):
        ints.append(rng.randrange(-(2 ** 63), 2 ** 63))
    for v in ints:
        try:
            m = float(modulus_up(np.int64(v)))
        except Exception as exc:
            t.code_exc(f"modulus_up on np.int64({v}): {exc!r}")
            continue
        try:
            if not math.isfinite(m):
                t.obs(f"non-finite integer modulus for v={v}")
            elif Fraction(m) < abs(Fraction(v)):
                t.bad(f"integer modulus below |z|: v={v} m={m!r}")
            else:
                t.ok()
        except Exception:
            t.oops(f"A4 checking code: {traceback.format_exc(limit=1).strip()}")

    # A5: complex arrays through the blocked path, with zero, subnormal and infinite components.
    n5 = max(1, int(60 * scale))
    for _ in range(n5):
        k = 0
        try:
            k = rng.randrange(1, 300)
            re = np.array([rng.choice([0.0, rand_float(rng), rand_float(rng, "small"),
                                       rand_float(rng, "big"), math.inf]) for _ in range(k)])
            im = np.array([rng.choice([0.0, rand_float(rng), rand_float(rng, "small"),
                                       rand_float(rng, "big")]) for _ in range(k)])
            m = modulus_up(re + 1j * im)
        except Exception as exc:
            t.code_exc(f"modulus_up on an array: {exc!r}")
            continue
        try:
            bad = 0
            for j in range(k):
                mj = float(m[j])
                xr, xi = float(re[j]), float(im[j])
                if math.isinf(xr) or math.isinf(xi):
                    if not math.isinf(mj):
                        bad += 1
                    continue
                if not math.isfinite(mj):
                    continue                           # overflow: outside the finite-bound claim
                if Fraction(mj) ** 2 < Fraction(xr) ** 2 + Fraction(xi) ** 2:
                    bad += 1
            if bad:
                t.bad(f"array path: {bad} of {k} entries below |z| or not inf for an infinite component")
            else:
                t.ok()
        except Exception:
            t.oops(f"A5 checking code: {traceback.format_exc(limit=1).strip()}")

    t.report()
    return t


def controls_a(rng: random.Random, scale: float) -> list:
    """Negative controls for section A, each on constructed cases where the controlled inequality is tight."""
    out = []

    # NC-A1: the corollary without the additive term w*2^-1075, on products that underflow (tight: the exact
    # sum is positive, the computed sum is exactly 0).
    det = tot = 0
    for _ in range(max(1, int(600 * scale))):
        try:
            w = rng.randrange(1, 9)
            k = rng.randrange(-700, -545)
            a = [math.ldexp(1.0 + rng.random(), k) for _ in range(w)]
            b = [math.ldexp(1.0 + rng.random(), rng.randrange(-700, -545)) for _ in range(w)]
            got = 0.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for p, q in zip(a, b):
                    got = got + p * q
            s = sum((Fraction(p) * Fraction(q) for p, q in zip(a, b)), Fraction(0))
            if s == 0:
                continue
            tot += 1
            if Fraction(got) < (1 - gamma_exact(w)) * s:        # the broken variant: no -w*2^-1075
                det += 1
        except Exception:
            continue
    out.append(("NC-A1 corollary without the term w*2^-1075 (underflowing products)", det, tot, True, ""))

    # NC-A2: modulus_up without the (1+8u) guard, on tight cases: x = y so that x^2 + y^2 = 2x^2 and the
    # square root is irrational, hence rounded, half the time downward.
    det = tot = 0
    for _ in range(max(1, int(4000 * scale))):
        try:
            x = math.ldexp(1.0 + rng.random(), rng.randrange(-200, 200))
            y = x if rng.random() < 0.5 else math.ldexp(1.0 + rng.random(), rng.randrange(-200, 200))
            if not (math.isfinite(x) and math.isfinite(y)) or x == 0.0 or y == 0.0:
                continue
            raw = math.sqrt(x * x + y * y)                       # the unguarded value
            if not math.isfinite(raw):
                continue
            tot += 1
            if Fraction(raw) ** 2 < Fraction(x) ** 2 + Fraction(y) ** 2:
                det += 1
        except Exception:
            continue
    out.append(("NC-A2 modulus without the (1+8u) guard", det, tot, True, ""))

    # NC-A3: the corollary with no relative slack at all (gamma_w -> 0), on tight rows: operands whose products
    # are not representable, so that at least one rounding goes down.
    det = tot = 0
    for _ in range(max(1, int(600 * scale))):
        try:
            w = rng.randrange(3, 13)
            a = [1.0 + rng.random() for _ in range(w)]
            b = [1.0 + rng.random() for _ in range(w)]
            got = 0.0
            for p, q in zip(a, b):
                got = got + p * q
            s = sum((Fraction(p) * Fraction(q) for p, q in zip(a, b)), Fraction(0))
            tot += 1
            if Fraction(got) < s:
                det += 1
        except Exception:
            continue
    out.append(("NC-A3 corollary with no relative slack (gamma_w -> 0)", det, tot, True, ""))

    # NC-A4: the integer path without the step up from 2^53 (plain conversion), on tight cases: odd integers
    # above 2^53 whose conversion rounds down.
    det = tot = 0
    for _ in range(max(1, int(1500 * scale))):
        try:
            v = rng.randrange(2 ** 53 + 1, 2 ** 62)
            raw = float(np.float64(v))                          # the broken variant: no nextafter
            tot += 1
            if Fraction(raw) < Fraction(v):
                det += 1
        except Exception:
            continue
    out.append(("NC-A4 integer conversion without the step up from 2^53", det, tot, True, ""))
    return out


# ---------------------------------------------------------------- section B


def section_b(rng: random.Random, scale: float) -> Tally:
    emit("B. s4_quantum-numbers.md: Lemma C, Lemma V, Corollary S4 through the code")
    t = Tally("B")

    # B1: Lemma C (upper_float), exactly, with no float() of an out-of-range value in the checking code.
    cases = [0, 1, -1, 2 ** 53, 2 ** 53 + 1, 2 ** 60 + 1, -(2 ** 53) - 1, 10 ** 400, -(10 ** 400),
             2 ** 1024, 2 ** 1024 - 1, -(2 ** 1024), (2 ** 53 + 1) * 2 ** 970,
             Fraction(1, 3), Fraction(-1, 3), Fraction(2 ** 1024), Fraction(1, 2 ** 1080),
             Fraction(2 ** 1024 - 2 ** 970), Fraction(-1, 2 ** 1080),
             0.0, -0.0, 1.0, ULP_MIN, 2.0 * ULP_MIN, TINY, math.nextafter(TINY, 0.0), OMEGA,
             math.inf, -math.inf, float("nan"),
             np.float32(1.1), np.float32(0.1), np.float16(0.1), np.float64(0.1),
             np.int64(-(2 ** 63)), np.int64(2 ** 63 - 1), np.uint64(2 ** 64 - 1), np.int32(-7),
             decimal.Decimal("1E400"), decimal.Decimal("-1E400"), decimal.Decimal("1E-400"),
             decimal.Decimal("-1E-400"), decimal.Decimal("0.1"), decimal.Decimal("NaN"),
             decimal.Decimal("Infinity"), decimal.Decimal("-Infinity"),
             True, False, "1.5", 3 + 1j, None, np.timedelta64(3, "s"), np.datetime64("2026-01-01")]
    for _ in range(max(1, int(3000 * scale))):
        pick = rng.random()
        if pick < 0.35:
            cases.append(Fraction(rng.randrange(-(10 ** 15), 10 ** 15), rng.randrange(1, 10 ** 15)))
        elif pick < 0.55:
            cases.append(Fraction(rng.randrange(1, 10 ** 6), 2 ** rng.randrange(1000, 1100)))
        elif pick < 0.70:
            cases.append(rng.randrange(-(2 ** 70), 2 ** 70))
        elif pick < 0.85:
            cases.append(rand_float(rng) * rng.choice([1.0, -1.0]))
        else:
            cases.append(np.float32(rng.random() * rng.choice([1.0, 1e3, 1e-3])))

    for x in cases:
        f = ok = None
        try:
            f, ok = upper_float(x)
        except Exception as exc:
            t.code_exc(f"upper_float on {type(x).__name__} {x!r}: {exc!r}")
            continue
        try:
            if not is_real_scalar(x):                  # a bool, a duration, a date, a string, a complex, None
                (t.ok() if (ok is False and f == math.inf)
                 else t.bad(f"upper_float({type(x).__name__} {x!r}) = {(f, ok)}; the statement refuses it"))
                continue
            q = to_fraction(x)
            if q is None:                              # nan or an infinity of a real type
                if isinstance(x, float) and math.isnan(x):
                    (t.ok() if (ok is False and f == math.inf) else t.bad(f"nan -> {(f, ok)}"))
                elif isinstance(x, decimal.Decimal) and x.is_nan():
                    (t.ok() if (ok is False and f == math.inf) else t.bad(f"Decimal nan -> {(f, ok)}"))
                elif isinstance(x, np.floating) and np.isnan(x):
                    (t.ok() if (ok is False and f == math.inf) else t.bad(f"NumPy nan -> {(f, ok)}"))
                else:                                  # +-inf, float or Decimal
                    pos = (float(x) > 0) if isinstance(x, float) else (not x.is_signed())
                    if pos:
                        (t.ok() if (ok and f == math.inf) else t.bad(f"+inf -> {(f, ok)}"))
                    else:
                        (t.ok() if (ok and f == -math.inf) else t.obs(f"-inf -> {(f, ok)}"))
                continue
            if not ok:
                t.obs(f"upper_float refused a real value {x!r} -> {(f, ok)}")
                continue
            if f == math.inf:
                (t.ok() if q > F_OMEGA
                 else t.bad(f"upper_float({x!r}) = inf although the least binary64 >= x is finite"))
                continue
            fq = frac_or_none(f)
            if fq is None:
                t.bad(f"upper_float({x!r}) = {f!r}, not a finite binary64 number nor +inf")
                continue
            if fq < q:
                if q < -F_OMEGA:
                    t.obs(f"upper_float({x!r}) = {f!r} (-Omega) is below x < -Omega; outside the "
                          f"nonnegative call sites of the two bounds (Lemma C wording)")
                else:
                    t.bad(f"upper_float({x!r}) = {f!r} < x")
                continue
            want = least_binary64_ge(q)
            if isinstance(want, float) and math.isfinite(want) and f != want:
                t.obs(f"upper_float({x!r}) = {f!r} is a bound but not the least ({want!r})")
            else:
                t.ok()
        except Exception:
            t.oops(f"B1 checking code on {type(x).__name__}: {traceback.format_exc(limit=1).strip()}")

    # B1b: the sign test of Lemma C on the exact value (nonnegative=True).
    neg_cases = [-1, -0.5, Fraction(-1, 2 ** 1080), decimal.Decimal("-1E-400"), np.float32(-1e-45),
                 -(10 ** 400), np.int64(-1), decimal.Decimal("-0.0000")]
    for x in neg_cases:
        try:
            f, ok = upper_float(x, nonnegative=True)
        except Exception as exc:
            t.code_exc(f"upper_float(nonnegative=True) on {x!r}: {exc!r}")
            continue
        try:
            q = to_fraction(x)
            if q is None:
                t.obs(f"no exact value for {x!r}")
            elif q < 0:
                (t.ok() if (ok is False and f == math.inf)
                 else t.bad(f"upper_float({x!r}, nonnegative=True) = {(f, ok)}; a negative exact value "
                            f"must be refused"))
            else:
                t.obs(f"{x!r} has exact value {q} >= 0")
        except Exception:
            t.oops(f"B1b checking code: {traceback.format_exc(limit=1).strip()}")

    # B2: Lemma V, the call-site expression on binary64 operands, compared exactly.
    from certify_ed.variational import _contraction_error_upper

    def lemma_v(r, xn, xl, e, Hn, M):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = float(sub_down(xl, e))
            den = float(mul_down(d, d)) if d > 0 else 0.0
            if not den > 0:
                return math.inf
            num = add_up(mul_up(mul_up(2.0 * r, xn), e), mul_up(mul_up(add_up(Hn, M), e), e))
            v = float(fp.up(float(div_up(num, den))))
        return v if math.isfinite(v) else math.inf

    n_v = max(1, int(6000 * scale))
    for i in range(n_v):
        r = xn = xl = e = Hn = M = None
        try:
            mode = i % 5
            if mode == 0:                              # e just below xl: the denominator is tiny (tight)
                xl = math.ldexp(1.0 + rng.random(), rng.randrange(-60, 60))
                e = xl * (1 - rng.choice([2.0 ** -52, 2.0 ** -40, 2.0 ** -20]))
                xn = xl * (1 + 2.0 ** -52)
                r, Hn, M = rng.random(), rng.random(), rng.random()
            elif mode == 1:                            # subnormal error
                xl = rng.random() + 0.5
                e = math.ldexp(1.0 + rng.random(), rng.randrange(-1074, -1020))
                xn = xl * (1 + 2.0 ** -52)
                r, Hn, M = abs(rand_float(rng)), abs(rand_float(rng)), abs(rand_float(rng))
            elif mode == 2:                            # near overflow
                r = math.ldexp(1.0 + rng.random(), rng.randrange(1000, 1023))
                xn = math.ldexp(1.0 + rng.random(), rng.randrange(900, 1023))
                xl = xn * 0.5
                e = abs(rand_float(rng))
                Hn, M = abs(rand_float(rng, "big")), abs(rand_float(rng, "big"))
            elif mode == 3:                            # exact ties: powers of two throughout
                k = rng.randrange(-200, 200)
                xl = math.ldexp(1.0, k)
                xn = xl
                e = math.ldexp(1.0, k - rng.randrange(1, 60))
                r = math.ldexp(1.0, rng.randrange(-60, 60))
                Hn = math.ldexp(1.0, rng.randrange(-60, 60))
                M = math.ldexp(1.0, rng.randrange(-60, 60))
            else:
                r = abs(rand_float(rng))
                xn = abs(rand_float(rng)) or 1.0
                xl = xn * rng.choice([1.0, 0.5, 1 - 2 ** -40])
                e = abs(rand_float(rng, "small")) if rng.random() < 0.5 else abs(rand_float(rng)) * 1e-3
                Hn, M = abs(rand_float(rng)), abs(rand_float(rng))
            if not all(math.isfinite(v) for v in (r, xn, xl, e, Hn, M)) or e <= 0:
                continue
            th = lemma_v(r, xn, xl, e, Hn, M)
        except Exception as exc:
            t.code_exc(f"Lemma V path (r={r!r} xn={xn!r} xl={xl!r} e={e!r}): {exc!r}")
            continue
        try:
            if not math.isfinite(th):
                t.obs("theta_d is not finite: outside the claim (the statement allows +inf)")
                continue
            if Fraction(xl) <= Fraction(e):
                t.bad(f"finite theta_d although xl <= e: xl={xl!r} e={e!r} theta={th!r}")
                continue
            exact = (2 * F(r) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
            if Fraction(th) < exact:
                t.bad(f"theta_d below the exact value: r={r!r} xn={xn!r} xl={xl!r} e={e!r} "
                      f"Hn={Hn!r} M={M!r} theta={th!r}")
            else:
                t.ok()
        except Exception:
            t.oops(f"B2 checking code: {traceback.format_exc(limit=1).strip()}")

    # B3: the earlier nan and np.float32 contraction-error cases.
    for bad_e in (float("nan"), np.float64("nan"), np.float32("nan"), -1.0, np.float32(-1.0),
                  Fraction(-1, 3), decimal.Decimal("-1"), True, False, "x", 3 + 1j, None,
                  np.timedelta64(1, "s")):
        try:
            f, ok = _contraction_error_upper(bad_e)
        except Exception as exc:
            t.code_exc(f"_contraction_error_upper on {bad_e!r}: {exc!r}")
            continue
        try:
            (t.ok() if (not ok and f == math.inf)
             else t.bad(f"_contraction_error_upper({bad_e!r}) = {(f, ok)}, expected (inf, False)"))
        except Exception:
            t.oops(f"B3 checking code: {traceback.format_exc(limit=1).strip()}")
    for good_e in (np.float32(1e-3), np.float32(0.1), np.float16(0.1), np.float32(1e-40), 0.0, 1e-300,
                   ULP_MIN, 1.0, Fraction(1, 3), decimal.Decimal("0.1"), 7):
        try:
            f, ok = _contraction_error_upper(good_e)
        except Exception as exc:
            t.code_exc(f"_contraction_error_upper on {good_e!r}: {exc!r}")
            continue
        try:
            q = to_fraction(good_e)
            if not ok:
                t.obs(f"_contraction_error_upper refused {good_e!r}")
            elif not isinstance(f, float):
                t.bad(f"_contraction_error_upper({good_e!r}) returned {type(f).__name__}, not a Python float")
            elif q is not None and Fraction(f) < q:
                t.bad(f"_contraction_error_upper({good_e!r}) = {f!r} is below the value")
            else:
                d = sub_down(1.0, f)                   # the earlier np.float32 case: binary64 subtraction
                dv = float(d)
                if np.asarray(d).dtype != np.float64:
                    t.bad(f"sub_down(1.0, {f!r}) ran in {np.asarray(d).dtype}, not binary64")
                elif q is not None and Fraction(dv) > 1 - q:
                    t.bad(f"sub_down(1.0, {f!r}) = {dv!r} is not a lower bound on 1 - e")
                else:
                    t.ok()
        except Exception:
            t.oops(f"B3b checking code: {traceback.format_exc(limit=1).strip()}")

    # B4: Lemma E / quantum_number_bound against E, exactly.
    def E_exact(s, eta, S, Sr, g, n, w, cplx):
        m = (w + n + 8) if cplx else (w + n + 4)
        gam = 2 * gamma_exact(m) if cplx else gamma_exact(m)
        e = Fraction(eta)
        return (2 * F(s) ** 2 * F(S) + e * (1 + e) / (1 - e) * F(S)
                + gam * F(Sr) * (1 + e) * Fraction(g) + 10 * Fraction(g) ** 2 * FU * F(Sr) * (1 + e))

    n4 = max(1, int(6000 * scale))
    for i in range(n4):
        s = eta = S = Sr = None
        g = n = w = 1
        cplx = False
        try:
            mode = i % 4
            if mode == 0:                              # eta at the edges of [0, 1)
                eta = rng.choice([0.0, 2.0 ** -60, 2.0 ** -54, 2.0 ** -53, 0.5,
                                  1 - 2.0 ** -53, math.nextafter(1.0, 0.0)])
            elif mode == 1:
                eta = rng.random()
            else:
                eta = rng.choice([0.0, 0.25, 0.75, 0.9999999999])
            if mode == 2:                              # near overflow in the terms
                s = math.ldexp(1.0 + rng.random(), rng.randrange(400, 512))
                S = math.ldexp(1.0 + rng.random(), rng.randrange(0, 100))
                Sr = math.ldexp(1.0 + rng.random(), rng.randrange(0, 100))
            elif mode == 3:                            # subnormal magnitudes
                s = abs(rand_float(rng, "small"))
                S = abs(rand_float(rng, "small"))
                Sr = abs(rand_float(rng, "small"))
            else:
                s = abs(rand_float(rng)) if rng.random() < 0.85 else 0.0
                S = abs(rand_float(rng))
                Sr = abs(rand_float(rng))
            g, n, w = rng.randrange(1, 60), rng.randrange(1, 60), rng.randrange(1, 60)
            cplx = rng.random() < 0.5
            if not all(math.isfinite(v) for v in (s, eta, S, Sr)) or not (0.0 <= eta < 1.0):
                continue
            if (w + n + 8) * 2.0 ** -53 >= 0.5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                B = quantum_number_bound(s, eta, S, g, n, w, cplx, S_round=Sr)
        except Exception as exc:
            t.code_exc(f"quantum_number_bound(s={s!r}, eta={eta!r}, S={S!r}, Sr={Sr!r}, g={g}, n={n}, "
                       f"w={w}, cplx={cplx}): {exc!r}")
            continue
        try:
            if not math.isfinite(B):
                t.obs("B is not finite: the statement allows +inf (a term overflowed or a guard fired)")
                continue
            want = E_exact(s, eta, S, Sr, g, n, w, cplx)
            if Fraction(B) < want:
                t.bad(f"B below E: s={s!r} eta={eta!r} S={S!r} Sr={Sr!r} g={g} n={n} w={w} "
                      f"cplx={cplx} B={B!r}")
            else:
                t.ok()
        except Exception:
            t.oops(f"B4 checking code: {traceback.format_exc(limit=1).strip()}")

    # B5: the refusals of Lemma E.
    for args, why, expect_inf in (((-1.0, 0.0, 1.0), "negative s", True),
                                  ((0.0, 1.0, 1.0), "eta = 1", True),
                                  ((0.0, math.nextafter(1.0, 2.0), 1.0), "eta > 1", True),
                                  ((0.0, -1e-300, 1.0), "negative eta", True),
                                  ((0.0, 0.0, -1.0), "negative S", True),
                                  ((float("nan"), 0.0, 1.0), "nan s", True),
                                  ((0.0, float("nan"), 1.0), "nan eta", True),
                                  ((0.0, 0.0, float("nan")), "nan S", True),
                                  ((Fraction(-1, 3), 0.0, 1.0), "negative Fraction s", True),
                                  ((0.0, -0.0, 1.0), "eta = -0.0 (exact value 0, accepted)", False)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                B = quantum_number_bound(args[0], args[1], args[2], 1, 1, 1, False)
        except Exception as exc:
            t.code_exc(f"quantum_number_bound on {why}: {exc!r}")
            continue
        try:
            if expect_inf:
                (t.ok() if not math.isfinite(B) else t.bad(f"{why}: expected inf, got {B!r}"))
            else:
                t.obs(f"{why}: B = {B!r}")
        except Exception:
            t.oops(f"B5 checking code: {traceback.format_exc(limit=1).strip()}")

    t.report()
    return t


def controls_b(rng: random.Random, scale: float) -> list:
    out = []

    # NC-B1: upper_float without the step up, on tight cases: Fractions whose nearest binary64 is below them.
    det = tot = 0
    for _ in range(max(1, int(3000 * scale))):
        try:
            q = Fraction(rng.randrange(1, 10 ** 15), rng.randrange(1, 10 ** 15))
            f = float(q)                                        # the broken variant: no nextafter
            tot += 1
            if Fraction(f) < q:
                det += 1
        except Exception:
            continue
    out.append(("NC-B1 upper_float without the step up", det, tot, True, ""))

    # NC-B2: Lemma V with the denominator rounded to nearest (sub_down and mul_down replaced by the plain
    # subtraction and the plain square), on cases built to be tight.
    #
    # The earlier version of this control drew xl a power of two and e below half an ulp of xl, so that
    # xl - e rounded up to xl. It never fired, and the reason is the final guard up() = (1 + 8u) of line 414
    # of variational.py: the broken denominator exceeds (xl - e)^2 by a relative 2*(e/xl) <= 2^-53 only,
    # while the numerator is formed with three upward steps and the quotient with one, and up() then adds
    # 8u on top. The slack of about 12u swallows a deficit of at most about 1u, so no case of that family is
    # tight.
    #
    # A tight family exists one step further out: make the relative error of the broken denominator as large
    # as the subtraction allows. Take xl = 1 and e just above 2^-53 (half an ulp of 1), so that fl(xl - e)
    # rounds up to 1 - 2^-53 + 2^-53 = 1 ... which is the same family. The subtraction of two binary64
    # numbers of the same binade is exact (Sterbenz) whenever e/2 <= xl <= 2e, and outside that range the
    # relative error of one subtraction is at most u. Squaring adds at most u. So the broken denominator
    # exceeds (xl - e)^2 by at most a factor (1 + u)^3 < 1 + 3.1u, against the guard's 1 + 8u plus the four
    # upward steps of the numerator and the quotient: the stated bound keeps a relative margin of at least
    # about 9u over the broken one on every input of the lemma's hypotheses. The control therefore cannot
    # fire, and no tight case exists for it while up() is in the expression.
    #
    # It is kept, without the final guard, as the sharper control NC-B2' below, which does have tight cases:
    # there the only slack is the four directed steps, and a denominator rounded up by a full ulp beats them
    # when the numerator's steps happen to be exact (powers of two).
    det = tot = 0
    for _ in range(max(1, int(1500 * scale))):
        try:
            k = rng.randrange(-200, 200)
            xl = math.ldexp(1.0, k)
            e = math.ldexp(1.0, k - 54) * (1 + rng.random() * 0.5)
            if not (0 < e < xl):
                continue
            r, xn, Hn, M = 1.0, xl, 1.0, 1.0
            d = xl - e
            den = d * d
            if not den > 0 or not math.isfinite(den):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                num = add_up(mul_up(mul_up(2.0 * r, xn), e), mul_up(mul_up(add_up(Hn, M), e), e))
                th = float(fp.up(float(div_up(num, den))))
            if not math.isfinite(th):
                continue
            exact = (2 * F(r) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
            tot += 1
            if Fraction(th) < exact:
                det += 1
        except Exception:
            continue
    out.append(("NC-B2 Lemma V with the denominator rounded to nearest (with the guard up())", det, tot, False,
                "informational: the guard up() = (1+8u) of variational.py:414 and the four directed steps of "
                "the numerator and the quotient leave about 9u of relative slack, while one subtraction and "
                "one squaring rounded to nearest can lose at most about 3.1u, so no input of the lemma makes "
                "this inequality tight"))

    # NC-B2': the same broken denominator, without the final guard up(): the four directed steps are the only
    # slack, and on exact-power-of-two numerators (where those steps still move by one ulp each, but the
    # quotient is exact) a denominator rounded up by a full ulp wins. Tight by construction: xl and e powers
    # of two with e = 2^-53 * xl * (1 + delta), so that fl(xl - e) = xl exactly and the broken denominator is
    # xl^2 against the exact (xl - e)^2 = xl^2 (1 - 2^-53(1+delta))^2.
    det = tot = 0
    for _ in range(max(1, int(4000 * scale))):
        try:
            k = rng.randrange(-120, 120)
            xl = math.ldexp(1.0, k)
            j = rng.randrange(54, 80)                           # e far below half an ulp of xl
            e = math.ldexp(1.0, k - j)
            if not (0 < e < xl):
                continue
            r = math.ldexp(1.0, rng.randrange(-40, 40))
            xn = xl
            Hn = math.ldexp(1.0, rng.randrange(-40, 40))
            M = Hn                                              # Hn + M = 2 Hn, exact
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d_ok = float(sub_down(xl, e))
                den_ok = float(mul_down(d_ok, d_ok)) if d_ok > 0 else 0.0
                d_bk = xl - e                                   # broken: rounds up to xl
                den_bk = d_bk * d_bk                            # broken: no step down
                if not (den_ok > 0 and den_bk > 0) or not math.isfinite(den_bk):
                    continue
                num = add_up(mul_up(mul_up(2.0 * r, xn), e), mul_up(mul_up(add_up(Hn, M), e), e))
                th_bk = float(div_up(num, den_bk))              # no up(): the sharper control
            if not math.isfinite(th_bk):
                continue
            exact = (2 * F(r) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
            tot += 1
            if Fraction(th_bk) < exact:
                det += 1
        except Exception:
            continue
    out.append(("NC-B2' Lemma V, denominator to nearest, without the final guard up()", det, tot, True, ""))

    # NC-B3: the cancelling kappa formula of 3.3.0, on tight cases: eta below 2^-53, where 2k + k^2 is 0 or
    # short of eta/(1 - eta).
    det = tot = 0
    for _ in range(max(1, int(2000 * scale))):
        try:
            eta = math.ldexp(1.0 + rng.random(), rng.randrange(-70, -50))
            kappa = 1.0 / math.sqrt(1.0 - eta) - 1.0
            q_broken = 2 * kappa + kappa * kappa                 # the 3.3.0 formula, rounded to nearest
            tot += 1
            if Fraction(q_broken) < Fraction(eta) / (1 - Fraction(eta)):
                det += 1
        except Exception:
            continue
    out.append(("NC-B3 the cancelling kappa formula of 3.3.0", det, tot, True, ""))

    # NC-B4: the quotient eta/(1 - eta) rounded to nearest instead of div_up(eta, sub_down(1, eta)), on tight
    # cases: eta a random value in (0, 1) for which the quotient is not representable.
    det = tot = 0
    for _ in range(max(1, int(3000 * scale))):
        try:
            eta = rng.random()
            if not 0.0 < eta < 1.0:
                continue
            q_broken = eta / (1.0 - eta)                         # broken: both steps to nearest
            tot += 1
            if Fraction(q_broken) < Fraction(eta) / (1 - Fraction(eta)):
                det += 1
        except Exception:
            continue
    out.append(("NC-B4 eta/(1-eta) rounded to nearest (no directed steps)", det, tot, True, ""))

    # NC-B5: the eigensolver allowance lowered from 10 g^2 u to g^2 u. The two sides differ by a factor 10 with
    # no rounding involved, so the comparison is a tautology on every case rather than a test of a tight
    # inequality: informational, not counted.
    det = tot = 0
    for _ in range(max(1, int(400 * scale))):
        g = rng.randrange(2, 60)
        Sr = 1.0 + rng.random()
        tot += 1
        if Fraction(g) ** 2 * FU * F(Sr) < 10 * Fraction(g) ** 2 * FU * F(Sr):
            det += 1
    out.append(("NC-B5 the eigensolver allowance lowered to g^2 u", det, tot, False,
                "informational: the constant is an assumption, not a rounded quantity, so no tight case "
                "exists and the comparison is a tautology"))
    return out


# ---------------------------------------------------------------- section C


def section_c(rng: random.Random, scale: float) -> Tally:
    emit("C. c12_labels.md: Corollary C12, Lemma D and the call site")
    t = Tally("C")

    def D_exact(s, eta, S, Sr, c, JL_q, JU_q, sep, g, n, wS, cplx):
        m = (wS + n + 8) if cplx else (wS + n + 4)
        gam = 2 * gamma_exact(m) if cplx else gamma_exact(m)
        e = Fraction(eta)
        w = JU_q - JL_q
        g0 = Fraction(sep) + w / 2
        if g0 <= 0:
            return None
        return ((2 * F(s) + 2 * F(s) ** 2 + e) * F(S)
                + gam * F(Sr) * (1 + e) * Fraction(g) * (1 + 4 * FU)
                + 10 * Fraction(g) ** 2 * FU * F(Sr) * (1 + e)
                + (F(c) + F(S) * w / 2) / g0)

    def check_c(args, JL_q, JU_q, out, t):
        """The checks of Lemma D on one case; args are the binary64 (or exact) arguments."""
        s, eta, S, Sr, c, sep, g, n, wS, cplx = args
        if not out["valid"]:
            t.obs("the bound is not valid for this case (an argument is refused): outside the claim")
            return
        w = JU_q - JL_q
        wf = frac_or_none(out["width"])
        if wf is None:
            t.obs("width is not finite: outside the claim")
        elif wf < w:
            t.bad(f"width below the exact w: JL={JL_q} JU={JU_q} width={out['width']!r}")
            return
        g0f = frac_or_none(out["gamma_0"])
        if g0f is not None and g0f > Fraction(sep) + w / 2:
            t.bad(f"gamma_0 above the exact sep + w/2: sep={sep!r} JL={JL_q} JU={JU_q} "
                  f"gamma_0={out['gamma_0']!r}")
            return
        if not math.isfinite(out["bound"]):
            t.obs("the bound is not finite: the statement allows +inf")
            return
        want = D_exact(s, eta, S, Sr, c, JL_q, JU_q, sep, g, n, wS, cplx)
        if want is None:
            t.obs("the exact gamma_0 is not positive although the code returned a finite bound")
            return
        if Fraction(out["bound"]) < want:
            t.bad(f"bound below D: s={s!r} eta={eta!r} S={S!r} Sr={Sr!r} c={c!r} JL={JL_q} JU={JU_q} "
                  f"sep={sep!r} g={g} n={n} wS={wS} cplx={cplx} bound={out['bound']!r}")
        else:
            t.ok()

    # C1: Lemma D on binary64 arguments, with the ends and the separation at the edges.
    n1 = max(1, int(7000 * scale))
    for i in range(n1):
        try:
            mode = i % 5
            s = abs(rand_float(rng)) if rng.random() < 0.85 else 0.0
            eta = rng.choice([0.0, 2.0 ** -60, 0.25, 0.75, 1 - 2.0 ** -53, rng.random()])
            S = abs(rand_float(rng))
            Sr = abs(rand_float(rng))
            c = abs(rand_float(rng)) if rng.random() < 0.8 else 0.0
            if mode == 0:                              # a tiny width against a tiny separation
                JL = math.ldexp(1.0 + rng.random(), rng.randrange(-60, 60))
                JU = math.nextafter(JL, math.inf)
                sep = math.ldexp(1.0 + rng.random(), rng.randrange(-1074, -1000))
            elif mode == 1:                            # zero width (J a point)
                JL = JU = rand_float(rng) * rng.choice([1.0, -1.0])
                sep = abs(rand_float(rng)) or 1.0
            elif mode == 2:                            # a wide interval near overflow
                JL = -math.ldexp(1.0 + rng.random(), rng.randrange(1000, 1023))
                JU = -JL
                sep = abs(rand_float(rng))
            elif mode == 3:                            # subnormal separation and width
                JL = math.ldexp(1.0, -1074) * rng.randrange(1, 1000)
                JU = JL + math.ldexp(1.0, -1074) * rng.randrange(0, 1000)
                sep = math.ldexp(1.0, -1074) * rng.randrange(0, 1000)
            else:
                JL = rand_float(rng) * rng.choice([1.0, -1.0])
                JU = JL + abs(rand_float(rng)) * rng.choice([1.0, 0.0, 1e-9])
                sep = abs(rand_float(rng)) if rng.random() < 0.9 else 0.0
            g, n, wS = rng.randrange(1, 40), rng.randrange(1, 40), rng.randrange(1, 40)
            cplx = rng.random() < 0.5
            if not all(math.isfinite(v) for v in (s, eta, S, Sr, c, JL, JU, sep)) or JL > JU:
                continue
            if not (0.0 <= eta < 1.0) or (wS + n + 8) * 2.0 ** -53 >= 0.5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = symmetry_label_bound(s, eta, S, c, JL, JU, sep, g, n, wS, cplx, S_round=Sr)
        except Exception as exc:
            t.code_exc(f"symmetry_label_bound raised: {exc!r}")
            continue
        try:
            check_c((s, eta, S, Sr, c, sep, g, n, wS, cplx), Fraction(JL), Fraction(JU), out, t)
        except Exception:
            t.oops(f"C1 checking code: {traceback.format_exc(limit=1).strip()}")

    # C2: J with exact ends (Fractions), as certify passes them (J = [a - eps, b + eps]).
    n2 = max(1, int(2500 * scale))
    for _ in range(n2):
        try:
            a = Fraction(rng.randrange(-10 ** 9, 10 ** 9), rng.randrange(1, 10 ** 9))
            b = a + Fraction(rng.randrange(0, 10 ** 6), rng.randrange(1, 10 ** 9))
            eps = Fraction(rng.randrange(1, 10 ** 6), rng.randrange(1, 10 ** 12))
            JL_q, JU_q = a - eps, b + eps
            sep = abs(rand_float(rng)) or 1.0
            s = abs(rand_float(rng)) if rng.random() < 0.5 else 0.0
            eta = rng.choice([0.0, 0.25, rng.random()])
            S = abs(rand_float(rng)) or 1.0
            Sr = S
            c = abs(rand_float(rng)) if rng.random() < 0.7 else 0.0
            g, n, wS = rng.randrange(1, 20), rng.randrange(1, 20), rng.randrange(1, 20)
            if not all(math.isfinite(v) for v in (s, eta, S, Sr, c, sep)) or not (0.0 <= eta < 1.0):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = symmetry_label_bound(s, eta, S, c, JL_q, JU_q, sep, g, n, wS, False, S_round=Sr)
        except Exception as exc:
            t.code_exc(f"symmetry_label_bound on Fraction ends: {exc!r}")
            continue
        try:
            check_c((s, eta, S, Sr, c, sep, g, n, wS, False), JL_q, JU_q, out, t)
        except Exception:
            t.oops(f"C2 checking code: {traceback.format_exc(limit=1).strip()}")

    # C3: the refusals and the gamma_0 guard.
    refusals = ((-1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, "negative s"),
                (0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, "eta = 1"),
                (0.0, math.nextafter(1.0, 2.0), 1.0, 0.0, 0.0, 1.0, 1.0, "eta > 1"),
                (0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, "negative c"),
                (0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0, "negative S"),
                (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, "JL > JU"),
                (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, "sep = 0 and w = 0 (gamma_0 = 0)"),
                (0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0, "negative sep with a point J"),
                (float("nan"), 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, "nan s"),
                (0.0, 0.0, float("nan"), 0.0, 0.0, 1.0, 1.0, "nan S"))
    for s_, e_, S_, c_, JL_, JU_, sep_, why in refusals:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = symmetry_label_bound(s_, e_, S_, c_, JL_, JU_, sep_, 1, 1, 1, False)
        except Exception as exc:
            t.code_exc(f"symmetry_label_bound on {why}: {exc!r}")
            continue
        try:
            (t.ok() if not math.isfinite(out["bound"])
             else t.bad(f"{why}: expected an infinite bound, got {out['bound']!r}"))
        except Exception:
            t.oops(f"C3 checking code: {traceback.format_exc(limit=1).strip()}")

    # C4: the earlier subnormal case through fp.underflow_scan, and the pair that the 2^-900 scan does not see.
    try:
        S = sp.diags([5000 * ULP_MIN] * 8).tocsr()
        X = np.full((8, 1), 1.0 / math.sqrt(8.0))
        uf = fp.underflow_scan([("S", S), ("eigenvectors", X)])
        (t.ok() if uf
         else t.bad("underflow_scan missed 5000*2^-1074 in S (the earlier counterexample of C12)"))
    except Exception as exc:
        t.code_exc(f"underflow_scan on the earlier counterexample: {exc!r}")
    for k in (-600, -550, -520, -901, -899):
        try:
            S2 = sp.diags([math.ldexp(1.0, k)] * 4).tocsr()
            X2 = np.full((4, 1), math.ldexp(1.0, k))
            uf2 = fp.underflow_scan([("S", S2), ("eigenvectors", X2)])
            prod_underflows = Fraction(2) ** (2 * k) < F_TINY
            if uf2:
                t.ok() if k <= -901 else t.obs(f"the scan fires at 2^-{-k} (threshold 2^-900)")
            elif prod_underflows:
                t.obs(f"entries at 2^-{-k} pass the 2^-900 scan although their products underflow: INT-01 "
                      f"is not decided by the scan, which the statement concedes (a residual hypothesis)")
            else:
                t.ok()
        except Exception as exc:
            t.code_exc(f"underflow_scan at 2^{k}: {exc!r}")

    # C5: lower_float, exactly, with no float() of an out-of-range value.
    low_cases = [0, -0.0, 0.0, Fraction(1, 3), Fraction(-1, 3), 10 ** 400, -(10 ** 400), 2 ** 1024,
                 -(2 ** 1024), math.inf, -math.inf, float("nan"), decimal.Decimal("-1E400"),
                 decimal.Decimal("1E400"), decimal.Decimal("1E-400"), decimal.Decimal("-1E-400"),
                 np.int64(-(2 ** 63)), np.uint64(2 ** 64 - 1), np.float32(0.1), np.float16(0.1),
                 True, "x", 3 + 1j, None, np.timedelta64(3, "s"), np.datetime64("2026-01-01")]
    for _ in range(max(1, int(1500 * scale))):
        low_cases.append(Fraction(rng.randrange(-(10 ** 15), 10 ** 15), rng.randrange(1, 10 ** 15)))
    for x in low_cases:
        try:
            f, ok = lower_float(x)
        except Exception as exc:
            t.code_exc(f"lower_float on {type(x).__name__} {x!r}: {exc!r}")
            continue
        try:
            if not is_real_scalar(x):
                (t.ok() if (ok is False and f == -math.inf)
                 else t.bad(f"lower_float({type(x).__name__} {x!r}) = {(f, ok)}; the statement refuses it"))
                continue
            q = to_fraction(x)
            if q is None:                              # nan or an infinity of a real type
                t.obs(f"lower_float({x!r}) = {(f, ok)} (nan or an infinity)")
                continue
            if not ok:
                t.obs(f"lower_float refused a real value {x!r}")
                continue
            if f == -math.inf:
                (t.ok() if q < -F_OMEGA
                 else t.bad(f"lower_float({x!r}) = -inf although a finite bound exists"))
                continue
            fq = frac_or_none(f)
            if fq is None:
                t.bad(f"lower_float({x!r}) = {f!r}, neither finite nor -inf")
            elif fq > q:
                t.bad(f"lower_float({x!r}) = {f!r} > x")
            elif f == 0.0 and math.copysign(1.0, f) < 0:
                t.bad(f"lower_float({x!r}) returned -0.0; the statement says +0.0")
            else:
                want = greatest_binary64_le(q)
                (t.ok() if (not isinstance(want, float) or not math.isfinite(want) or f == want)
                 else t.obs(f"lower_float({x!r}) = {f!r} is a bound but not the greatest ({want!r})"))
        except Exception:
            t.oops(f"C5 checking code on {type(x).__name__}: {traceback.format_exc(limit=1).strip()}")

    t.report()
    return t


def controls_c(rng: random.Random, scale: float) -> list:
    out = []

    # NC-C1: gamma_0 rounded upward (add_up/mul_up instead of add_down/mul_down), on tight cases: sep and w/2
    # of very different magnitudes, so that sep + w/2 is not representable and rounds up.
    det = tot = 0
    for _ in range(max(1, int(4000 * scale))):
        try:
            k = rng.randrange(-30, 30)
            sep = math.ldexp(1.0 + rng.random(), k)
            w = math.ldexp(1.0 + rng.random(), k - rng.randrange(54, 70))   # below an ulp of sep
            c = 1.0 + rng.random()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g0_up = float(add_up(sep, mul_up(w, 0.5)))                  # broken direction
            g0_ex = Fraction(sep) + Fraction(w) / 2
            if g0_ex <= 0:
                continue
            tot += 1
            if Fraction(g0_up) > g0_ex and Fraction(c) / Fraction(g0_up) < Fraction(c) / g0_ex:
                det += 1
        except Exception:
            continue
    out.append(("NC-C1 gamma_0 rounded upward (the symmetry term too small)", det, tot, True, ""))

    # NC-C2: the width taken downward in the numerator, on tight cases: JU - JL not representable.
    det = tot = 0
    for _ in range(max(1, int(4000 * scale))):
        try:
            JL = -math.ldexp(1.0 + rng.random(), rng.randrange(-30, 30))
            JU = -JL * (1 + rng.choice([2.0 ** -52, 2.0 ** -51, 3 * 2.0 ** -53]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w_dn = float(sub_down(JU, JL))                              # broken: downward
            if not math.isfinite(w_dn):
                continue
            tot += 1
            if Fraction(w_dn) < Fraction(JU) - Fraction(JL):
                det += 1
        except Exception:
            continue
    out.append(("NC-C2 the width rounded downward in the numerator", det, tot, True, ""))

    # NC-C3: the rounding term formed with the plain operations instead of mul_up, on tight cases: factors
    # whose product is not representable, so that at least one rounding goes down below the exact term.
    det = tot = 0
    for _ in range(max(1, int(4000 * scale))):
        try:
            g = rng.randrange(1, 40)
            Sr = 1.0 + rng.random()
            eta = rng.random() * 0.5
            m = rng.randrange(6, 100)
            gam_up = float(fp.gamma_dot_up(m - 4, False))
            one_eta = 1.0 + eta
            broken = gam_up * Sr * one_eta * float(g) * (1.0 + 4 * U)       # broken: all steps to nearest
            exact = (gamma_exact(m) * F(Sr) * (1 + Fraction(eta)) * Fraction(g) * (1 + 4 * FU))
            if not math.isfinite(broken):
                continue
            tot += 1
            if Fraction(broken) < exact:
                det += 1
        except Exception:
            continue
    out.append(("NC-C3 the rounding term with all steps to nearest", det, tot, True, ""))

    # NC-C4: the (1 + 4u) factor of the rounding term removed. The factor is a fixed multiplicative allowance
    # that no rounding can recover, so the broken value is below the stated term on every nonzero case: the
    # comparison is a tautology rather than a tight inequality, hence informational.
    det = tot = 0
    for _ in range(max(1, int(400 * scale))):
        g = rng.randrange(1, 40)
        Sr = 1.0 + rng.random()
        gam = gamma_exact(rng.randrange(6, 100))
        tot += 1
        if gam * F(Sr) * Fraction(g) < gam * F(Sr) * Fraction(g) * (1 + 4 * FU):
            det += 1
    out.append(("NC-C4 the (1 + 4u) factor of the rounding term removed", det, tot, False,
                "informational: a fixed allowance, not a rounded quantity, so every case is a tautology "
                "and no tight case exists"))

    # NC-C5: the hull (JL, JU) of certify instead of J = [a - eps, b + eps]. The hull is not passed any more
    # (certify.py:1712 passes J_c), so the variant is not in the code: informational.
    det = tot = 0
    for _ in range(max(1, int(200 * scale))):
        a, b, eps = 0.0, 1.0, math.ldexp(1.0, -30)
        w_exact = Fraction(b) + Fraction(eps) - (Fraction(a) - Fraction(eps))
        w_hull = w_exact * (1 + Fraction(1, 1000))
        sep = 1.0
        tot += 1
        if Fraction(sep) + w_hull / 2 > Fraction(sep) + w_exact / 2:
            det += 1
    out.append(("NC-C5 gamma_0 from the hull instead of J = [a - eps, b + eps]", det, tot, False,
                "informational: certify passes J_c with exact ends, so this variant is not in the code"))
    return out


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Adversarial checks of three resolutions (UNVERIFIED, D-12)")
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args(argv)

    t0 = time.time()
    rng = random.Random(a.seed)
    mpmath.mp.dps = 50
    np.seterr(all="ignore")

    emit("adversarial_resolutions_upward.py (UNVERIFIED (D-12); not a human check)")
    emit(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python {sys.version.split()[0]}; "
         f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mpmath.__version__}")
    emit(f"seed {a.seed}; scale {a.scale}")
    emit("")

    tallies = []
    for section in (section_a, section_b, section_c):
        try:
            tallies.append(section(rng, a.scale))
        except Exception:
            t = Tally(section.__name__)
            t.oops(f"the section itself: {traceback.format_exc(limit=3).strip()}")
            t.report()
            tallies.append(t)
        emit("")

    emit("negative controls")
    unmet = 0
    control_errors = 0
    for maker in (controls_a, controls_b, controls_c):
        try:
            results = maker(rng, a.scale)
        except Exception:
            control_errors += 1
            emit(f"  script error in {maker.__name__}: {traceback.format_exc(limit=2).strip()}")
            continue
        for name, det, tot, counted, why in results:
            if counted:
                emit(f"  {name}: detected {det} of {tot}")
                if det == 0:
                    unmet += 1
            else:
                emit(f"  {name}: detected {det} of {tot} (informational, not counted: {why})")
    emit("")

    viol = sum(t.violations for t in tallies)
    code_exc = sum(t.code_errors for t in tallies)
    errs = sum(t.self_errors for t in tallies) + control_errors
    emit(f"exceptions of the code under test (counted as violations): {code_exc}")
    emit(f"exceptions of the script's own checking code (not violations): {errs}")
    emit(f"violations: {viol}; expectations not met: {unmet}; wall time {time.time() - t0:.1f} s")

    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(_OUT) + "\n")
    return 0 if (viol == 0 and unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
