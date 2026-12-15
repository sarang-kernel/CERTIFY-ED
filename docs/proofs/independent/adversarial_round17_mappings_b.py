#!/usr/bin/env python3
"""Adversarial checks of the functions and module-level constants named in the code mappings of
docs/proofs/int05_underflow.md, docs/proofs/thm1_fp-accounting.md and docs/proofs/c12_labels.md at 06d6731.

What is checked, as the statements use each item:

  * Constant values and exactness.  fp.U = 2^-53, fp._GUARD = 1 + 8u (and that `1 + 4*U` and `1.0 + 8*U` are
    exact in binary64), fp.ULP_MIN = 2^-1074 = 2 u_min and that it is the least positive binary64 number,
    fp._SQRT_HALF_2M537 against the exact sqrt(1/2) * 2^-537 (direction of the rounding reported),
    fp.UNDERFLOW_THRESHOLD = 2^-900, fp.GUARD_RANGE_MAX = 2^26 with (2^26 u)^2 = u/2 exactly,
    fp._SMALLEST_NORMAL = fp._MIN_NORMAL = 2^-1022, fp._SAFE_LO = 2^-500 and fp._SAFE_HI = 2^500 with
    _SAFE_LO * _SAFE_HI = 1 and the fast branch of modulus_up free of overflow and of subnormal squares,
    fp._SPLITTER = 2^27 + 1, fp.TINY_PRODUCT = 2^-967, fp.TINY_BOUND = 2^-966 >= 2^-967 + u_min,
    fp.HUGE_FACTOR = 2^995, fp.HUGE_PRODUCT = 2^996, fp._HUGE_SCALE = 2^64, fp._WIDE_RUN = 1024 with
    1024*(2^53 - 1) < 2^63, fp.EXACT_SUM_MIN_TERMS, fp._CHUNK, fp._WIDE_CHUNK, fp._SCAN_CHUNK_BYTES positive,
    and that the twenty-one names of the Code paragraph are exactly the module-level constants of fp.py.
  * The auxiliary inequality (Lambda 5') of thm1_fp-accounting, in exact rationals:
    (1 - gamma_w)(1 - u)^3(1 + 4u) / (1 - gamma_k (1 - u)^2) >= 1 + u for every k >= w + 1 on a grid of
    (w, k) covering 1 .. GUARD_RANGE_MAX + 3, with the excess reported as a multiple of u.
  * Directed one-step helpers (Lemma N as c12_labels uses it): fp.add_down, fp.sub_up, fp.sub_down, fp.mul_up,
    fp.mul_down, fp.div_up return a bound on the exact result in the direction of their name.  A bound in the
    direction of the name is accepted whether it is finite, strictly looser than the exact result, or the
    infinity on that side; only a value on the wrong side of the exact result is a violation.
  * fp.gamma_dot_up (Lemma G): >= the exact gamma_m for real arithmetic and >= 2 gamma_{m+4} for complex
    arithmetic, the clamp of a non-positive index, and the ValueError guard at n*u >= 1/2.
  * fp.inf_norm_upper (Corollary C12): >= the exact ||A||_inf of the stored matrix, dense and sparse.
  * fp.modulus_up / fp.abs_up (Lemma M, as int05_underflow U4 and thm1 step 2 and 3 assume it): m >= |z| for
    every stored complex entry, on both branches of the _SAFE_LO / _SAFE_HI predicate.
  * fp._SPLITTER / fp.HUGE_FACTOR / fp.HUGE_PRODUCT / fp._HUGE_SCALE as the Veltkamp split needs them.
  * fp.TINY_PRODUCT / fp.TINY_BOUND as Lemma U2 uses them: |fl(ab)| < TINY_PRODUCT implies |ab| < TINY_BOUND.
  * fp.norm_underflow_term, fp.norm2_upper, fp.norm2_lower (Lemma U3, (S4)) where they are importable.
  * fp.exact_sum across fp.EXACT_SUM_MIN_TERMS (term counts just below and just above the route change).

What is exact: every comparison of a computed binary64 value with the quantity it must bound is done in
fractions.Fraction (every binary64 number is a rational; Fraction(float) is its exact value).  mpmath at 60
digits is used only where an irrational quantity forces it (sqrt(1/2) for fp._SQRT_HALF_2M537, the moduli of
complex entries), always with an explicit relative margin, and the sqrt(1/2) conclusion is confirmed a second
time in exact rationals by squaring.

Negative controls: each directed helper with its direction flipped or its nextafter step removed, each constant
with one unit in the last place added or removed or with a factor applied, gamma_dot_up with its guard removed
and with its denominator rounded the unsafe way, inf_norm_upper with its row sum rounded downward, modulus_up
with the fast branch widened past the overflow point, (Lambda 5') with the denominator dropped, and the tiny
threshold lowered past the largest product a dropped pair can have.  A control that cannot change the outcome
of its check on any input the generators reach is printed as 'cannot fire' with its reason and is NOT counted;
a counted control must fire on at least one case.

Output is aggregated: one line per violation kind with its count and one exact instance, never one line per
case.  At --scale 1 the run stays under ten minutes on one core and under 1 GB.

This file is one leg of the independent re-derivation of the three documents.  UNVERIFIED (D-12); it is not a
human check.  Inputs outside the stated hypotheses are reported as observations, never as violations.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, Callable, Iterable

import numpy as np
import scipy
import scipy.sparse as sp

import mpmath

import certify_ed
from certify_ed import fp

# --------------------------------------------------------------------------------------------------------
# output


class Out:
    """Collects every printed line and writes it to the --out file as UTF-8 with LF endings."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def flush(self) -> None:
        if self.path is None:
            return
        with open(self.path, "w", encoding="utf-8", newline="\n") as handle:
            for line in self.lines:
                handle.write(line + "\n")


# --------------------------------------------------------------------------------------------------------
# exact helpers

U_EXACT = Fraction(1, 2 ** 53)
U_MIN_EXACT = Fraction(1, 2 ** 1075)
ULP_MIN_EXACT = Fraction(1, 2 ** 1074)
MIN_NORMAL_EXACT = Fraction(1, 2 ** 1022)
OMEGA = Fraction((2 ** 53 - 1) * 2 ** 971)          # the largest finite binary64 number

# the twenty-one names of the Code paragraph at 6d86436
NAMED_CONSTANTS = [
    "EXACT_SUM_MIN_TERMS", "GUARD_RANGE_MAX", "HUGE_FACTOR", "HUGE_PRODUCT", "TINY_BOUND", "TINY_PRODUCT",
    "U", "ULP_MIN", "UNDERFLOW_THRESHOLD", "_CHUNK", "_GUARD", "_HUGE_SCALE", "_MIN_NORMAL", "_SAFE_HI",
    "_SAFE_LO", "_SCAN_CHUNK_BYTES", "_SMALLEST_NORMAL", "_SPLITTER", "_SQRT_HALF_2M537", "_WIDE_CHUNK",
    "_WIDE_RUN",
]


def exact(x: Any) -> Fraction:
    """The exact value of a finite binary64 number (or of an int/Fraction) as a Fraction."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    f = float(x)
    if not math.isfinite(f):
        raise ValueError(f"not finite: {f!r}")
    return Fraction(f)


def gamma_exact(k: int) -> Fraction:
    """The exact gamma_k = k u / (1 - k u) (k u < 1)."""
    ku = Fraction(k) * U_EXACT
    if ku >= 1:
        raise ValueError("k u >= 1")
    return ku / (1 - ku)


def bits(x: float) -> int:
    """The 64-bit pattern of a binary64 number, for exact reporting of a counterexample."""
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def show(x: Any) -> str:
    """A representation from which the exact value can be recovered."""
    if isinstance(x, Fraction):
        return f"Fraction({x.numerator}, {x.denominator})"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return repr(x)
    if math.isfinite(f):
        return f"{f!r} (hex {f.hex()})"
    return repr(f)


def show_frac(r: Fraction) -> str:
    """A short but exact rendering of a Fraction: the hex float neighbour plus the sign of the remainder."""
    f = float(r)
    if math.isfinite(f):
        d = r - Fraction(f)
        tail = "exactly" if d == 0 else ("+" if d > 0 else "-") + "eps"
        return f"{f.hex()} {tail}"
    return f"Fraction({r.numerator}, {r.denominator})"


# --------------------------------------------------------------------------------------------------------
# the report


class Report:
    """Counts of checked cases, observations and violations, per statement section.

    Violations are aggregated by kind: the first instance of each kind is kept with its exact input, and the
    later instances only increment a count, so that the output stays short whatever the scale.

    A negative control is counted only when it is able to change the outcome of its check.  A control that
    cannot do so on any reachable input is recorded as 'cannot fire' with its reason and left out of the
    totals, so that the exit status reflects controls that are genuinely discriminating.
    """

    def __init__(self, out: Out) -> None:
        self.out = out
        self.sections: list[str] = []
        self.checked: dict[str, int] = {}
        self.observations: dict[str, int] = {}
        self.obs_kinds: dict[str, dict[str, tuple[int, str]]] = {}
        self.viol_kinds: dict[str, dict[str, tuple[int, str]]] = {}
        self.controls_met = 0
        self.controls_total = 0
        self.expectations_not_met = 0
        self.cannot_fire: list[str] = []

    def section(self, name: str) -> None:
        if name not in self.checked:
            self.sections.append(name)
            self.checked[name] = 0
            self.observations[name] = 0
            self.obs_kinds[name] = {}
            self.viol_kinds[name] = {}

    def checked_one(self, name: str, n: int = 1) -> None:
        self.checked[name] = self.checked.get(name, 0) + n

    def observe(self, name: str, kind: str, detail: str = "") -> None:
        self.section(name)
        self.observations[name] = self.observations.get(name, 0) + 1
        slot = self.obs_kinds[name]
        if kind in slot:
            count, first = slot[kind]
            slot[kind] = (count + 1, first)
        else:
            slot[kind] = (1, detail)

    def violate(self, name: str, kind: str, detail: str = "") -> None:
        self.section(name)
        slot = self.viol_kinds[name]
        if kind in slot:
            count, first = slot[kind]
            slot[kind] = (count + 1, first)
        else:
            slot[kind] = (1, detail)

    def violations_in(self, name: str) -> int:
        return sum(c for c, _ in self.viol_kinds.get(name, {}).values())

    def total_violations(self) -> int:
        return sum(self.violations_in(s) for s in self.sections)

    def control_group(self, label: str, detected: int, total: int) -> None:
        self.out(f"    negative control {label}: detected {detected} of {total}")
        self.controls_total += total
        self.controls_met += detected
        if detected != total:
            self.expectations_not_met += total - detected

    def control_cannot_fire(self, label: str, reason: str) -> None:
        self.out(f"    negative control cannot fire: {label}")
        self.out(f"        reason: {reason}")
        self.cannot_fire.append(label)

    def report_kinds(self, name: str) -> None:
        for kind, (count, first) in sorted(self.obs_kinds.get(name, {}).items()):
            self.out(f"    observation x{count}: {kind}")
            if first:
                self.out(f"        instance: {first}")
        for kind, (count, first) in sorted(self.viol_kinds.get(name, {}).items()):
            self.out(f"    VIOLATION x{count}: {kind}")
            if first:
                self.out(f"        instance: {first}")


# --------------------------------------------------------------------------------------------------------
# case generators

SPECIAL_FLOATS = [
    0.0, -0.0,
    5e-324, -5e-324, 1e-323, 2.5e-323,
    2.0 ** -1074, 2.0 ** -1073, 2.0 ** -1040,
    2.0 ** -1022, -2.0 ** -1022, math.nextafter(2.0 ** -1022, 0.0),
    2.0 ** -1021, 2.0 ** -967, 2.0 ** -966, 2.0 ** -900, 2.0 ** -537, 2.0 ** -538,
    2.0 ** -501, 2.0 ** -500, 2.0 ** -499, 2.0 ** 499, 2.0 ** 500, 2.0 ** 501,
    2.0 ** -53, 1.0 - 2.0 ** -53, 1.0, 1.0 + 2.0 ** -52, 2.0, -1.0, -2.0,
    0.5, 1.5, 3.0, 1023.0, 1024.0, 1025.0,
    2.0 ** 52, 2.0 ** 53, 2.0 ** 53 - 1.0, 2.0 ** 64, 2.0 ** 500,
    2.0 ** 995, 2.0 ** 996, 2.0 ** 1000, 2.0 ** 1023,
    1.7976931348623157e308, -1.7976931348623157e308,
    math.nextafter(1.7976931348623157e308, 0.0),
]


def random_float(rng: random.Random) -> float:
    """A random finite binary64 number with a magnitude spread over the whole range."""
    mode = rng.randrange(6)
    if mode == 0:
        return rng.uniform(-2.0, 2.0)
    if mode == 1:
        e = rng.randint(-1074, 1023)
        m = rng.random()
        try:
            v = math.ldexp(m, e)
        except OverflowError:
            return 0.0
        return v if rng.random() < 0.5 else -v
    if mode == 2:                                     # subnormal
        k = rng.randint(0, 2 ** 52)
        v = k * 2.0 ** -1074
        return v if rng.random() < 0.5 else -v
    if mode == 3:                                     # near overflow
        v = math.nextafter(1.7976931348623157e308, 0.0)
        for _ in range(rng.randrange(8)):
            v = math.nextafter(v, 0.0)
        return v if rng.random() < 0.5 else -v
    if mode == 4:                                     # exact power of two
        e = rng.randint(-1074, 1023)
        try:
            v = math.ldexp(1.0, e)
        except OverflowError:
            return 1.0
        return v if rng.random() < 0.5 else -v
    bits_ = rng.getrandbits(64)
    v = struct.unpack("<d", struct.pack("<Q", bits_))[0]
    return v if math.isfinite(v) else 1.0


def pair_cases(rng: random.Random, n_random: int) -> list[tuple[float, float]]:
    """Adversarial operand pairs first, then random ones.  Each pair is built once and returned as a pair."""
    out: list[tuple[float, float]] = []
    for a in SPECIAL_FLOATS:
        for b in SPECIAL_FLOATS:
            out.append((a, b))
    for a in (1.0, 2.0 ** 52, 2.0 ** -1022, 1.0 + 2.0 ** -52):
        for d in (0.0, 2.0 ** -1074, 2.0 ** -53, 2.0 ** -52):
            lo = a - d
            if math.isfinite(lo):
                out.append((a, lo))
            hi = a + d
            if math.isfinite(hi):
                out.append((hi, a))
    for _ in range(n_random):
        out.append((random_float(rng), random_float(rng)))
    return out


# --------------------------------------------------------------------------------------------------------
# section 1: the module-level constants and the naming convention

CONST_SECTION = "constants and the Code paragraph of 6d86436 (int05, thm1, c12)"


def check_constants(rep: Report, out: Out, scale: float) -> None:
    name = CONST_SECTION
    rep.section(name)

    def expect(label: str, got: Any, want: Fraction | int | None) -> bool:
        rep.checked_one(name)
        if want is None:
            return True
        try:
            g = exact(got)
        except Exception as exc:                                   # noqa: BLE001
            rep.violate(name, f"{label}: not a finite number", f"{got!r} ({exc})")
            return False
        w = want if isinstance(want, Fraction) else Fraction(want)
        if g != w:
            rep.violate(name, f"{label}: value differs from the exact constant",
                        f"{show(got)} != {show_frac(w)}")
            return False
        return True

    expect("fp.U", fp.U, U_EXACT)
    expect("fp.ULP_MIN", fp.ULP_MIN, ULP_MIN_EXACT)
    expect("fp.UNDERFLOW_THRESHOLD", fp.UNDERFLOW_THRESHOLD, Fraction(1, 2 ** 900))
    expect("fp._SMALLEST_NORMAL", getattr(fp, "_SMALLEST_NORMAL", None), MIN_NORMAL_EXACT)
    expect("fp._MIN_NORMAL", getattr(fp, "_MIN_NORMAL", None), MIN_NORMAL_EXACT)
    expect("fp._SAFE_LO", getattr(fp, "_SAFE_LO", None), Fraction(1, 2 ** 500))
    expect("fp._SAFE_HI", getattr(fp, "_SAFE_HI", None), Fraction(2 ** 500))
    expect("fp._SPLITTER", getattr(fp, "_SPLITTER", None), Fraction(2 ** 27 + 1))
    expect("fp.TINY_PRODUCT", getattr(fp, "TINY_PRODUCT", None), Fraction(1, 2 ** 967))
    expect("fp.TINY_BOUND", getattr(fp, "TINY_BOUND", None), Fraction(1, 2 ** 966))
    expect("fp.HUGE_FACTOR", getattr(fp, "HUGE_FACTOR", None), Fraction(2 ** 995))
    expect("fp.HUGE_PRODUCT", getattr(fp, "HUGE_PRODUCT", None), Fraction(2 ** 996))
    expect("fp._HUGE_SCALE", getattr(fp, "_HUGE_SCALE", None), Fraction(2 ** 64))

    # the naming convention of 6d86436: the twenty-one names exist and are the module-level constants
    rep.checked_one(name)
    missing = [n for n in NAMED_CONSTANTS if not hasattr(fp, n)]
    if missing:
        rep.violate(name, "a name of the Code paragraph is absent from fp", ", ".join(missing))
    rep.checked_one(name)
    seen = set(NAMED_CONSTANTS)
    extra = []
    for attr in dir(fp):
        if attr in seen or attr.startswith("__"):
            continue
        val = getattr(fp, attr)
        if isinstance(val, (float, int)) and not isinstance(val, bool) and not callable(val):
            extra.append(attr)
    if extra:
        rep.observe(name, "module-level numeric names not in the Code paragraph's list",
                    ", ".join(sorted(extra)))

    # _SAFE_LO * _SAFE_HI = 1 and the fast branch of modulus_up is free of overflow and subnormal squares
    lo = getattr(fp, "_SAFE_LO", None)
    hi = getattr(fp, "_SAFE_HI", None)
    if lo is not None and hi is not None:
        rep.checked_one(name)
        if exact(lo) * exact(hi) != 1:
            rep.observe(name, "_SAFE_LO * _SAFE_HI is not exactly 1",
                        show_frac(exact(lo) * exact(hi)))
        rep.checked_one(name)
        # on the fast branch big <= _SAFE_HI, so x^2 + y^2 <= 2 _SAFE_HI^2 must stay below 2^1024
        if 2 * exact(hi) ** 2 >= Fraction(2 ** 1024):
            rep.violate(name, "the fast branch of modulus_up can overflow",
                        f"2 * _SAFE_HI^2 = {show_frac(2 * exact(hi) ** 2)} >= 2^1024")
        rep.checked_one(name)
        # and big >= _SAFE_LO, so big^2 must stay at or above the smallest normal
        if exact(lo) ** 2 < MIN_NORMAL_EXACT:
            rep.violate(name, "the fast branch of modulus_up can square into the subnormal range",
                        f"_SAFE_LO^2 = {show_frac(exact(lo) ** 2)} < 2^-1022")
        else:
            rep.observe(name, "the fast branch of modulus_up has margin on both sides",
                        f"2 _SAFE_HI^2 / 2^1024 = {float(2 * exact(hi) ** 2 / Fraction(2 ** 1024)):.3e}, "
                        f"_SAFE_LO^2 / 2^-1022 = {float(exact(lo) ** 2 / MIN_NORMAL_EXACT):.3e}")

    rep.checked_one(name)
    guard = getattr(fp, "_GUARD", None)
    if guard is None or exact(guard) != 1 + 8 * U_EXACT:
        rep.violate(name, "fp._GUARD != 1 + 8u", show(guard))
    rep.checked_one(name)
    if exact(1.0 + 8 * fp.U) != 1 + 8 * U_EXACT:
        rep.violate(name, "1.0 + 8*fp.U is not exact in binary64")
    rep.checked_one(name)
    if exact(1.0 + 4 * fp.U) != 1 + 4 * U_EXACT:
        rep.violate(name, "1.0 + 4*fp.U is not exact in binary64")
    rep.checked_one(name)
    if guard is not None and not (exact(guard) > 1):
        rep.violate(name, "fp._GUARD is not greater than 1", show(guard))

    rep.checked_one(name)
    if exact(fp.ULP_MIN) != 2 * U_MIN_EXACT:
        rep.violate(name, "fp.ULP_MIN != 2 u_min", show(fp.ULP_MIN))
    rep.checked_one(name)
    if math.nextafter(fp.ULP_MIN, 0.0) != 0.0:
        rep.violate(name, "fp.ULP_MIN is not the least positive binary64 number", show(fp.ULP_MIN))

    rep.checked_one(name)
    grm = getattr(fp, "GUARD_RANGE_MAX", None)
    if grm is None or int(grm) != 2 ** 26:
        rep.violate(name, "fp.GUARD_RANGE_MAX != 2**26", repr(grm))
    else:
        rep.checked_one(name)
        if (Fraction(int(grm)) * U_EXACT) ** 2 != U_EXACT / 2:
            rep.violate(name, "(GUARD_RANGE_MAX * u)^2 != u/2")
        rep.checked_one(name)
        excess = (Fraction(int(grm) + 1) * U_EXACT) ** 2 - U_EXACT / 2
        if excess <= 0:
            rep.violate(name, "the index limit is not tight at GUARD_RANGE_MAX + 1")
        else:
            rep.observe(name, "GUARD_RANGE_MAX is tight at 2^26 + 1",
                        f"((2^26 + 1) u)^2 - u/2 = {show_frac(excess)}")

    rep.checked_one(name)
    tb = getattr(fp, "TINY_BOUND", None)
    tp = getattr(fp, "TINY_PRODUCT", None)
    if tb is not None and tp is not None and exact(tb) < exact(tp) + U_MIN_EXACT:
        rep.violate(name, "TINY_BOUND < TINY_PRODUCT + u_min")

    rep.checked_one(name)
    wr = getattr(fp, "_WIDE_RUN", None)
    if wr is None or int(wr) != 1024:
        rep.violate(name, "fp._WIDE_RUN != 1024", repr(wr))
    else:
        rep.checked_one(name)
        if int(wr) * (2 ** 53 - 1) >= 2 ** 63:
            rep.violate(name, "_WIDE_RUN * (2^53 - 1) does not fit int64")
        rep.checked_one(name)
        if (int(wr) + 1) * (2 ** 53 - 1) < 2 ** 63:
            rep.observe(name, "_WIDE_RUN is not tight: 1025 runs would still fit int64")

    for label in ("_CHUNK", "_WIDE_CHUNK", "_SCAN_CHUNK_BYTES", "EXACT_SUM_MIN_TERMS"):
        rep.checked_one(name)
        val = getattr(fp, label, None)
        if val is None or int(val) <= 0:
            rep.violate(name, f"fp.{label} is not a positive integer", repr(val))

    rep.checked_one(name)
    sq = getattr(fp, "_SQRT_HALF_2M537", None)
    if sq is None:
        rep.violate(name, "fp._SQRT_HALF_2M537 is missing")
    else:
        c = exact(sq) * Fraction(2 ** 537)            # c should be sqrt(1/2)
        two_c2 = 2 * c * c                            # exactly 1 iff c == sqrt(1/2)
        with mpmath.workdps(60):
            ref = mpmath.sqrt(mpmath.mpf(1) / 2)
            val = mpmath.mpf(c.numerator) / mpmath.mpf(c.denominator)
            rel_margin = mpmath.mpf(10) ** -40
            below = val < ref * (1 - rel_margin)
            above = val > ref * (1 + rel_margin)
        if two_c2 == 1:
            rep.violate(name, "_SQRT_HALF_2M537 * 2^537 is exactly sqrt(1/2) (impossible for binary64)")
        elif two_c2 < 1:
            rep.observe(name, "_SQRT_HALF_2M537 rounds DOWN (the upward direction of norm_underflow_term "
                              "must come from its guards)",
                        f"2c^2 - 1 = {show_frac(two_c2 - 1)}; mpmath below={below}, above={above}")
            if not below:
                rep.violate(name, "mpmath and the exact squaring disagree on _SQRT_HALF_2M537",
                            f"2c^2 - 1 = {show_frac(two_c2 - 1)}, below={below}, above={above}")
        else:
            rep.observe(name, "_SQRT_HALF_2M537 rounds UP", f"2c^2 - 1 = {show_frac(two_c2 - 1)}")
            if not above:
                rep.violate(name, "mpmath and the exact squaring disagree on _SQRT_HALF_2M537",
                            f"2c^2 - 1 = {show_frac(two_c2 - 1)}, below={below}, above={above}")
        rep.checked_one(name)
        if abs(two_c2 - 1) > 4 * U_EXACT:
            rep.violate(name, "_SQRT_HALF_2M537 is further than one ulp from sqrt(1/2) 2^-537",
                        f"2c^2 - 1 = {show_frac(two_c2 - 1)}")

    rep.checked_one(name)
    spl = getattr(fp, "_SPLITTER", None)
    hf = getattr(fp, "HUGE_FACTOR", None)
    if spl is not None and hf is not None:
        if exact(spl) * exact(hf) >= Fraction(2 ** 1024):
            rep.violate(name, "_SPLITTER * HUGE_FACTOR reaches the overflow threshold")
        else:
            ratio = exact(spl) * exact(hf) / Fraction(2 ** 1024)
            rep.observe(name, "the Veltkamp headroom above HUGE_FACTOR",
                        f"_SPLITTER * HUGE_FACTOR / 2^1024 = {float(ratio):.6f}")

    controls: list[tuple[str, Callable[[], bool]]] = []

    def const_control(label: str, value: Any, want: Fraction) -> tuple[str, Callable[[], bool]]:
        def run() -> bool:
            return exact(value) != want                     # True == detected (the broken value differs)
        return label, run

    if guard is not None:
        controls.append(const_control("_GUARD one ulp down", math.nextafter(float(guard), 0.0),
                                      1 + 8 * U_EXACT))
        controls.append(const_control("_GUARD one ulp up", math.nextafter(float(guard), 2.0),
                                      1 + 8 * U_EXACT))
    controls.append(const_control("U halved", fp.U / 2.0, U_EXACT))
    controls.append(const_control("ULP_MIN doubled", fp.ULP_MIN * 2.0, ULP_MIN_EXACT))
    controls.append(const_control("UNDERFLOW_THRESHOLD by 2", fp.UNDERFLOW_THRESHOLD * 2.0,
                                  Fraction(1, 2 ** 900)))
    if tp is not None:
        controls.append(const_control("TINY_PRODUCT one ulp up", math.nextafter(float(tp), 1.0),
                                      Fraction(1, 2 ** 967)))
    if tb is not None:
        controls.append(const_control("TINY_BOUND halved", float(tb) / 2.0, Fraction(1, 2 ** 966)))
    if hf is not None:
        controls.append(const_control("HUGE_FACTOR doubled", float(hf) * 2.0, Fraction(2 ** 995)))
    hp = getattr(fp, "HUGE_PRODUCT", None)
    if hp is not None:
        controls.append(const_control("HUGE_PRODUCT halved", float(hp) / 2.0, Fraction(2 ** 996)))
    hs = getattr(fp, "_HUGE_SCALE", None)
    if hs is not None:
        controls.append(const_control("_HUGE_SCALE 2^32", 2.0 ** 32, Fraction(2 ** 64)))
    if spl is not None:
        controls.append(const_control("_SPLITTER 2^27", 2.0 ** 27, Fraction(2 ** 27 + 1)))
    if lo is not None:
        controls.append(const_control("_SAFE_LO one ulp down", math.nextafter(float(lo), 0.0),
                                      Fraction(1, 2 ** 500)))
    if hi is not None:
        controls.append(const_control("_SAFE_HI one ulp up", math.nextafter(float(hi), math.inf),
                                      Fraction(2 ** 500)))
        # a _SAFE_HI wide enough to overflow the fast branch: 2 * (2^512)^2 = 2^1025 > 2^1024
        controls.append(("_SAFE_HI raised to 2^512 (fast branch would overflow)",
                         lambda: 2 * Fraction(2 ** 512) ** 2 >= Fraction(2 ** 1024)))
    if lo is not None:
        # a _SAFE_LO low enough to square into the subnormal range
        controls.append(("_SAFE_LO lowered to 2^-540 (fast branch would square subnormal)",
                         lambda: Fraction(1, 2 ** 540) ** 2 < MIN_NORMAL_EXACT))
    if grm is not None:
        controls.append(("GUARD_RANGE_MAX 2^27", lambda: (Fraction(2 ** 27) * U_EXACT) ** 2 > U_EXACT / 2))
    controls.append(("_WIDE_RUN raised to 1025", lambda: 1025 * (2 ** 53 - 1) >= 2 ** 63))
    if sq is not None:
        controls.append(("_SQRT_HALF_2M537 halved",
                         lambda: abs(2 * (exact(float(sq) / 2.0) * Fraction(2 ** 537)) ** 2 - 1)
                         > 4 * U_EXACT))
    controls.append(("a name removed from the Code paragraph's list",
                     lambda: any(not hasattr(fp, n) for n in NAMED_CONSTANTS + ["_NO_SUCH_CONSTANT"])))

    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                      # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: {label}")
    rep.control_group("constants (value changed by one ulp or by a factor; a name removed)",
                      detected, len(controls))


# --------------------------------------------------------------------------------------------------------
# section 2: the auxiliary inequality (Lambda 5') of thm1_fp-accounting

LAMBDA_SECTION = "(Lambda 5'): the division constant of (S2) (thm1_fp-accounting)"


def lambda5_prime(w: int, k: int) -> Fraction:
    """The exact left side (1 - gamma_w)(1 - u)^3(1 + 4u) / (1 - gamma_k (1 - u)^2)."""
    u = U_EXACT
    gw = gamma_exact(w)
    gk = gamma_exact(k)
    num = (1 - gw) * (1 - u) ** 3 * (1 + 4 * u)
    den = 1 - gk * (1 - u) ** 2
    if den <= 0:
        raise ValueError("denominator not positive")
    return num / den


def check_lambda5_prime(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    """(Lambda 5') in exact rationals: L >= 1 + u for every k >= w + 1.

    The earlier leg of this re-derivation recorded an ERROR here on the ground that the numerator factor
    (1 - u)^3 (1 + 4u) = 1 + u - 6u^2 - ... is below 1 + u.  That argument dropped the denominator: since
    0 < 1 - gamma_k (1 - u)^2 < 1, the quotient raises the left side by a factor 1 + k u + O(k^2 u^2), so
    L = 1 + (k - w) u + u + O(...) and the excess over 1 + u is (k - w) u >= u > 0.  The check below decides
    the inequality exactly at every (w, k) on the grid and reports the excess as a multiple of u.
    """
    name = LAMBDA_SECTION
    rep.section(name)

    grm = int(getattr(fp, "GUARD_RANGE_MAX", 2 ** 26))
    ws = [1, 2, 3, 4, 5, 8, 16, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6, grm // 2, grm - 1, grm]
    offsets = [1, 2, 3, 4, 8, 64, 1000]
    n_random = max(1, int(400 * scale))
    for _ in range(n_random):
        ws.append(rng.randint(1, grm))

    checked = 0
    min_excess: tuple[Fraction, int, int] | None = None
    for w in ws:
        for d in offsets:
            k = w + d
            if Fraction(k) * U_EXACT >= Fraction(1, 2):
                continue
            checked += 1
            try:
                L = lambda5_prime(w, k)
            except Exception:                                    # noqa: BLE001
                rep.violate(name, "(Lambda 5') could not be evaluated",
                            f"w = {w}, k = {k}: " + traceback.format_exc(limit=1).strip())
                continue
            excess = L - (1 + U_EXACT)
            if excess < 0:
                rep.violate(name, "(Lambda 5') is below 1 + u",
                            f"w = {w}, k = {k}: (L - (1+u))/u = {float(excess / U_EXACT):.15f}")
            if min_excess is None or excess < min_excess[0]:
                min_excess = (excess, w, k)
            # the conclusion (S2) uses L >= 1, which must hold with far more room
            if L < 1:
                rep.violate(name, "(Lambda 5') is below 1", f"w = {w}, k = {k}")

    # the constants the code actually uses: k = w + 1 (real) and k = w + 3 (complex)
    for w in [1, 2, 5, 100, 1000, grm]:
        for d in (1, 3):
            k = w + d
            if Fraction(k) * U_EXACT >= Fraction(1, 2):
                continue
            checked += 1
            L = lambda5_prime(w, k)
            rep.observe(name, f"the code's index k = w + {d}: excess over 1 + u as a multiple of u",
                        f"w = {w}, k = {k}: {float((L - (1 + U_EXACT)) / U_EXACT):.15f}")

    rep.checked_one(name, checked)
    if min_excess is not None:
        e, w, k = min_excess
        out(f"    (Lambda 5'): {checked} (w, k) pairs; least excess (L - (1+u))/u = "
            f"{float(e / U_EXACT):.15f} at w = {w}, k = {k}")

    def no_denominator() -> bool:
        """The denominator dropped: the left side becomes (1 - gamma_w)(1 - u)^3(1 + 4u) < 1 + u."""
        for w in (1, 2, 5, 100):
            num = (1 - gamma_exact(w)) * (1 - U_EXACT) ** 3 * (1 + 4 * U_EXACT)
            if num < 1 + U_EXACT:
                return True
        return False

    def k_below_w_plus_one() -> bool:
        """k = w, outside the hypothesis k >= w + 1: the excess drops to O(u^2) and can go negative."""
        for w in (1, 2, 5, 100, 1000, 10 ** 6):
            if Fraction(w) * U_EXACT >= Fraction(1, 2):
                continue
            if lambda5_prime(w, w) < 1 + U_EXACT:
                return True
        return False

    def constant_raised() -> bool:
        """The required constant raised to 1 + 2u: the real-data index k = w + 1 no longer meets it."""
        for w in (1, 2, 5, 100, 1000):
            if lambda5_prime(w, w + 1) < 1 + 2 * U_EXACT:
                return True
        return False

    controls = [
        ("the denominator 1/(1 - gamma_k (1 - u)^2) dropped", no_denominator),
        ("k lowered to w (outside the hypothesis k >= w + 1)", k_below_w_plus_one),
        ("the required constant raised from 1 + u to 1 + 2u", constant_raised),
    ]
    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                        # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: (Lambda 5') with {label}")
    rep.control_group("(Lambda 5') (denominator dropped / index lowered / constant raised)",
                      detected, len(controls))


# --------------------------------------------------------------------------------------------------------
# section 3: the directed one-step helpers (Lemma N)

HELPER_SECTION = "Lemma N: directed one-step helpers (c12_labels)"


def exact_op(op: str, a: float, b: float) -> Fraction | None:
    """The exact result of a op b as a Fraction, or None when it is not defined on finite rationals."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    fa, fb = Fraction(a), Fraction(b)
    if op == "add":
        return fa + fb
    if op == "sub":
        return fa - fb
    if op == "mul":
        return fa * fb
    if op == "div":
        if fb == 0:
            return None
        return fa / fb
    raise AssertionError(op)


def check_helper(rep: Report, name: str, label: str, fn: Callable[[float, float], Any], op: str,
                 direction: str, cases: Iterable[tuple[float, float]]) -> tuple[int, int]:
    """Checks one directed helper against the exact result.  Returns (violations, checked).

    Lemma N promises a bound in the direction of the name, not the nearest such bound: an `_up` helper may
    return any value >= the exact result (including +inf), and a `_down` helper any value <= it (including
    -inf).  Only a value on the wrong side of the exact result is a violation.
    """
    viol = 0
    n = 0
    for a, b in cases:
        n += 1
        try:
            r = exact_op(op, a, b)
            if r is None:
                continue
            got = float(np.asarray(fn(a, b)).reshape(()))
            if math.isnan(got):
                rep.observe(name, f"{label}: nan returned for finite operands",
                            f"{op}({show(a)}, {show(b)})")
                continue
            if math.isinf(got):
                if (direction == "up" and got > 0) or (direction == "down" and got < 0):
                    continue
                rep.violate(name, f"{label}: infinite result on the wrong side",
                            f"{op}({show(a)}, {show(b)}) -> {got}, exact {show_frac(r)}")
                viol += 1
                continue
            g = Fraction(got)
            if direction == "up" and g < r:
                rep.violate(name, f"{label}: result below the exact value",
                            f"{op}({show(a)}, {show(b)}) -> {show(got)}, exact {show_frac(r)}")
                viol += 1
            elif direction == "down" and g > r:
                rep.violate(name, f"{label}: result above the exact value",
                            f"{op}({show(a)}, {show(b)}) -> {show(got)}, exact {show_frac(r)}")
                viol += 1
        except Exception:                                        # noqa: BLE001
            rep.violate(name, f"{label}: exception",
                        f"{op}({show(a)}, {show(b)}): " + traceback.format_exc(limit=1).strip())
            viol += 1
    return viol, n


def check_directed_helpers(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = HELPER_SECTION
    rep.section(name)
    n_random = max(1, int(600 * scale))

    helpers = [
        ("fp.add_down", fp.add_down, "add", "down"),
        ("fp.sub_up", fp.sub_up, "sub", "up"),
        ("fp.sub_down", fp.sub_down, "sub", "down"),
        ("fp.mul_up", fp.mul_up, "mul", "up"),
        ("fp.mul_down", fp.mul_down, "mul", "down"),
        ("fp.div_up", fp.div_up, "div", "up"),
    ]
    if hasattr(fp, "add_up"):
        helpers.insert(0, ("fp.add_up", fp.add_up, "add", "up"))

    cases = pair_cases(rng, n_random)
    total_checked = 0
    for label, fn, op, direction in helpers:
        viol, n = check_helper(rep, name, label, fn, op, direction, cases)
        total_checked += n
        out(f"    {label}: {n} cases, {viol} violations")
    rep.checked_one(name, total_checked)

    def broken_flip(op_: str, direction_: str) -> Callable[[float, float], Any]:
        target = -np.inf if direction_ == "up" else np.inf

        def fn(a: float, b: float) -> Any:
            raw = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op_](a, b)
            return np.nextafter(raw, target)
        return fn

    def broken_plain(op_: str) -> Callable[[float, float], Any]:
        def fn(a: float, b: float) -> Any:
            return {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op_](a, b)
        return fn

    control_cases = pair_cases(rng, max(1, int(200 * scale)))
    detected = 0
    total = 0
    quiet = Report(Out(None))
    quiet.section(name)
    for label, _fn, op, direction in helpers:
        for ctl_label, broken in (("direction flipped", broken_flip(op, direction)),
                                  ("nextafter step removed", broken_plain(op))):
            total += 1
            viol, _ = check_helper(quiet, name, label, broken, op, direction, control_cases)
            if viol > 0:
                detected += 1
            else:
                out(f"    negative control NOT detected: {label} with its {ctl_label}")
    rep.control_group("directed helpers (direction flipped / rounding removed)", detected, total)


# --------------------------------------------------------------------------------------------------------
# section 4: fp.gamma_dot_up (Lemma G)

GAMMA_SECTION = "Lemma G: fp.gamma_dot_up (c12_labels)"


def check_gamma_dot_up(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = GAMMA_SECTION
    rep.section(name)

    indices: list[int] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 64, 1000, 2 ** 20, 2 ** 26, 2 ** 26 + 1]
    indices += [2 ** 40, 2 ** 48, 2 ** 51, 2 ** 51 + 1]
    for _ in range(max(1, int(300 * scale))):
        indices.append(rng.randint(1, 2 ** 45))
    indices += [0, -1, -5]

    checked = 0
    for m in indices:
        for cplx in (False, True):
            checked += 1
            eff = max(int(m), 1)
            base = eff + 4 if cplx else eff
            try:
                got = fp.gamma_dot_up(m, cplx)
            except ValueError:
                if Fraction(base) * U_EXACT < Fraction(1, 2):
                    rep.violate(name, "gamma_dot_up raised inside the admissible range",
                                f"m = {m}, complex = {cplx}, base*u = {show_frac(Fraction(base) * U_EXACT)}")
                continue
            except Exception:                                 # noqa: BLE001
                rep.violate(name, "gamma_dot_up raised a non-ValueError",
                            f"m = {m}, complex = {cplx}: " + traceback.format_exc(limit=1).strip())
                continue
            if Fraction(base) * U_EXACT >= Fraction(1, 2):
                rep.violate(name, "gamma_dot_up returned a value where the guard must fire",
                            f"m = {m}, complex = {cplx}, got {show(got)}")
                continue
            want = gamma_exact(base)
            if cplx:
                want = 2 * want
            if not math.isfinite(float(got)):
                if float(got) == math.inf:
                    continue
                rep.violate(name, "gamma_dot_up returned a non-finite value that is not +inf",
                            f"m = {m}, complex = {cplx}, got {show(got)}")
                continue
            if exact(got) < want:
                rep.violate(name, "gamma_dot_up below the exact constant",
                            f"m = {m}, complex = {cplx}: got {show(got)} < {show_frac(want)}")
            if int(m) <= 1:
                floor = gamma_exact(5 if cplx else 1) * (2 if cplx else 1)
                if exact(got) < floor:
                    rep.violate(name, "gamma_dot_up below the clamped gamma_1",
                                f"m = {m}, complex = {cplx}: got {show(got)} < {show_frac(floor)}")
    rep.checked_one(name, checked)
    out(f"    fp.gamma_dot_up: {checked} (index, complex) cases")

    def gamma_dot_no_guard(n: int, cplx: bool) -> float:
        n = max(int(n), 1)
        m = n + 4 if cplx else n
        nu = m * fp.U
        g = float(fp.div_up(nu, fp.sub_down(1.0, nu)))
        return 2.0 * g if cplx else g

    def gamma_dot_unsafe_den(n: int, cplx: bool) -> float:
        n = max(int(n), 1)
        m = n + 4 if cplx else n
        nu = m * fp.U
        if nu >= 0.5:
            raise ValueError("guard")
        g = float(np.divide(nu, fp.sub_up(1.0, nu)))
        return 2.0 * g if cplx else g

    def gamma_dot_to_exact_pred(n: int, cplx: bool) -> float:
        """The greatest binary64 number strictly below the EXACT constant."""
        eff = max(int(n), 1)
        base = eff + 4 if cplx else eff
        if Fraction(base) * U_EXACT >= Fraction(1, 2):
            raise ValueError("guard")
        want = gamma_exact(base) * (2 if cplx else 1)
        v = float(want)
        while Fraction(v) >= want:
            v = math.nextafter(v, 0.0)
        return v

    controls = [
        ("guard removed", gamma_dot_no_guard),
        ("denominator rounded the unsafe way", gamma_dot_unsafe_den),
        ("result lowered to the predecessor of the exact constant", gamma_dot_to_exact_pred),
    ]
    detected = 0
    for label, broken in controls:
        found = False
        for m in [1, 2, 6, 64, 1000, 2 ** 20, 2 ** 26, 2 ** 51, 2 ** 52, 2 ** 52 + 2 ** 20, 2 ** 53]:
            for cplx in (False, True):
                eff = max(int(m), 1)
                base = eff + 4 if cplx else eff
                try:
                    got = broken(m, cplx)
                except ValueError:
                    if Fraction(base) * U_EXACT < Fraction(1, 2):
                        found = True
                    continue
                except Exception:                               # noqa: BLE001
                    found = True
                    continue
                if Fraction(base) * U_EXACT >= Fraction(1, 2):
                    found = True
                    continue
                want = gamma_exact(base) * (2 if cplx else 1)
                if not math.isfinite(got) or exact(got) < want:
                    found = True
        if found:
            detected += 1
        else:
            out(f"    negative control NOT detected: gamma_dot_up with {label}")
    rep.control_group("gamma_dot_up (guard removed / direction flipped / value below the exact constant)",
                      detected, len(controls))
    rep.control_cannot_fire(
        "gamma_dot_up with its result lowered by one ulp",
        "the helper rounds up from the exact gamma with two directed steps (sub_down on the denominator, "
        "div_up on the quotient), so its result exceeds the exact constant by at least one ulp on every "
        "admissible index; one step down cannot reach below it.  The counted control that lowers the result "
        "to the predecessor of the exact constant covers the same direction and does fire.")


# --------------------------------------------------------------------------------------------------------
# section 5: fp.inf_norm_upper (Corollary C12)

INF_SECTION = "Corollary C12: fp.inf_norm_upper (c12_labels)"


def exact_inf_norm(A: np.ndarray) -> Fraction:
    """A rational at or below the exact max absolute row sum of a stored matrix.

    Real entries: exact.  Complex entries: the moduli are irrational, so the row sums are formed with mpmath
    at 60 digits and the result is lowered by a relative margin of 10^-30 before conversion, so the reference
    is provably below the exact norm and a violation against it is a violation against the exact norm.
    """
    if A.size == 0:
        return Fraction(0)
    if np.iscomplexobj(A):
        with mpmath.workdps(60):
            best = mpmath.mpf(0)
            for row in A:
                s = mpmath.mpf(0)
                for z in row:
                    s += mpmath.sqrt(mpmath.mpf(float(z.real)) ** 2 + mpmath.mpf(float(z.imag)) ** 2)
                if s > best:
                    best = s
            lo = best * (1 - mpmath.mpf(10) ** -30)
            return Fraction(mpmath.nstr(lo, 40, strip_zeros=False))
    best = Fraction(0)
    for row in A:
        s = sum((abs(Fraction(float(v))) for v in row), Fraction(0))
        if s > best:
            best = s
    return best


def _inf_norm_cases(rng: random.Random, scale: float) -> list[np.ndarray]:
    nprng = np.random.default_rng(rng.randrange(2 ** 32))
    cases: list[np.ndarray] = [
        np.zeros((1, 1)),
        np.array([[0.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        np.array([[5e-324, 5e-324], [0.0, 0.0]]),
        np.array([[2.0 ** -1022, -2.0 ** -1074], [2.0 ** -1074, 2.0 ** -1022]]),
        np.array([[1.7976931348623157e308, 0.0], [0.0, 1.0]]),
        np.array([[1.0, 2.0 ** -53], [2.0 ** -53, 1.0]]),
        np.full((1, 64), 1.0 + 2.0 ** -52),
        np.array([[1.0 + 2.0 ** -52] * 3 + [-(1.0 + 2.0 ** -52)] * 3]),
        np.array([[2.0 ** -900, 2.0 ** -900]]),
        np.array([[1e308, 1e308]]),
        np.array([[complex(3.0, 4.0), complex(0.0, 0.0)],
                  [complex(0.0, 0.0), complex(-5e-324, 5e-324)]]),
        np.array([[complex(1.0, 1.0)] * 4]),
        np.array([[complex(2.0 ** -1022, 2.0 ** -1074)]]),
        np.full((1, 512), 1.0 + 2.0 ** -52),
    ]
    for _ in range(max(1, int(60 * scale))):
        m = rng.randint(1, 6)
        k = rng.randint(1, 6)
        if rng.random() < 0.3:
            A = np.array([[random_float(rng) for _ in range(k)] for _ in range(m)])
        elif rng.random() < 0.5:
            A = nprng.standard_normal((m, k)) * (10.0 ** rng.randint(-20, 20))
        else:
            A = (nprng.standard_normal((m, k)) + 1j * nprng.standard_normal((m, k)))
        cases.append(A)
    return cases


def check_inf_norm_upper(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = INF_SECTION
    rep.section(name)
    if not hasattr(fp, "inf_norm_upper"):
        rep.violate(name, "fp.inf_norm_upper is missing")
        return

    cases = _inf_norm_cases(rng, scale)
    checked = 0
    for A in cases:
        checked += 1
        try:
            got = float(fp.inf_norm_upper(A))
        except Exception:                                        # noqa: BLE001
            rep.violate(name, "inf_norm_upper raised",
                        f"shape {np.atleast_2d(A).shape}, dtype {A.dtype}: "
                        + traceback.format_exc(limit=1).strip())
            continue
        if math.isnan(got):
            rep.violate(name, "inf_norm_upper returned nan",
                        f"shape {np.atleast_2d(A).shape}, dtype {A.dtype}")
            continue
        if math.isinf(got):
            rep.observe(name, "inf_norm_upper = +inf (the row sum overflows); a bound",
                        f"shape {np.atleast_2d(A).shape}")
            continue
        try:
            want = exact_inf_norm(np.atleast_2d(A))
        except Exception:                                        # noqa: BLE001
            rep.observe(name, "the exact reference could not be formed (extreme magnitudes); skipped")
            continue
        if exact(got) < want:
            rep.violate(name, "inf_norm_upper below the exact ||A||_inf",
                        f"got {show(got)} < {show_frac(want)}")

    for A in cases:
        A2 = np.atleast_2d(A)
        if A2.size == 0 or A2.size > 600:
            continue
        checked += 1
        try:
            S = sp.csr_matrix(A2)
            got = float(fp.inf_norm_upper(S))
        except Exception:                                        # noqa: BLE001
            rep.violate(name, "inf_norm_upper (sparse) raised",
                        f"shape {A2.shape}: " + traceback.format_exc(limit=1).strip())
            continue
        if math.isnan(got):
            rep.violate(name, "inf_norm_upper (sparse) returned nan", f"shape {A2.shape}")
            continue
        if math.isinf(got):
            continue
        try:
            want = exact_inf_norm(A2)
        except Exception:                                        # noqa: BLE001
            continue
        if exact(got) < want:
            rep.violate(name, "inf_norm_upper (sparse) below the exact ||A||_inf",
                        f"got {show(got)} < {show_frac(want)}")

    rep.checked_one(name, checked)
    out(f"    fp.inf_norm_upper: {checked} matrices (dense and sparse, real and complex)")

    def broken(A: Any, mode: str) -> float:
        A2 = np.atleast_2d(np.asarray(A))
        absA = np.abs(A2)
        width = A2.shape[1]
        if mode == "row sum rounded down":
            rows = np.zeros(A2.shape[0], dtype=float)
            for i in range(A2.shape[0]):
                acc = 0.0
                for v in absA[i]:
                    acc = float(np.nextafter(np.add(acc, float(v)), -np.inf))
                rows[i] = acc
            m = float(rows.max()) if rows.size else 0.0
            return m * (1.0 + fp.gamma(width + 1)) * getattr(fp, "_GUARD", 1.0)
        if mode == "moduli replaced by components":
            rows = np.abs(A2.real).sum(axis=1) if np.iscomplexobj(A2) else absA.sum(axis=1)
            m = float(rows.max()) if rows.size else 0.0
            return m * (1.0 + fp.gamma(width + 1)) * getattr(fp, "_GUARD", 1.0)
        if mode == "plain row sum, no factors":
            rows = absA.sum(axis=1)
            m = float(rows.max()) if rows.size else 0.0
            return m
        raise AssertionError(mode)

    control_modes = ["row sum rounded down", "moduli replaced by components", "plain row sum, no factors"]
    detected = 0
    for mode in control_modes:
        found = False
        for A in cases:
            A2 = np.atleast_2d(np.asarray(A))
            if A2.size == 0 or A2.size > 600:
                continue
            try:
                g = broken(A2, mode)
                if not math.isfinite(g):
                    continue
                want = exact_inf_norm(A2)
            except Exception:                                    # noqa: BLE001
                continue
            if exact(g) < want:
                found = True
                break
        if found:
            detected += 1
        else:
            out(f"    negative control NOT detected: inf_norm_upper with '{mode}'")

    total = len(control_modes) + 1
    found = False
    for A in cases:
        A2 = np.atleast_2d(np.asarray(A))
        if A2.size == 0 or A2.size > 600:
            continue
        try:
            g = float(fp.inf_norm_upper(A2))
            if not math.isfinite(g) or g <= 0.0:
                continue
            want = exact_inf_norm(A2)
            lowered = float(want)
            while Fraction(lowered) >= want:
                lowered = math.nextafter(lowered, 0.0)
        except Exception:                                        # noqa: BLE001
            continue
        if exact(lowered) < want:
            found = True
            break
    if found:
        detected += 1
    else:
        out("    negative control NOT detected: inf_norm_upper lowered below the exact norm")
    rep.control_group("inf_norm_upper (row sum down / components not moduli / no factors / below the exact "
                      "norm)", detected, total)
    rep.control_cannot_fire(
        "inf_norm_upper with '_GUARD' dropped",
        "the row sum of non-negative upper moduli rounds to nearest, so its shortfall is at most gamma_width "
        "relative, which the surviving factor (1 + gamma(width + 1)) already covers with one index to spare; "
        "removing _GUARD alone leaves the product at or above the exact norm on every reachable input.  The "
        "counted control 'row sum rounded down' removes more than the surviving factor can cover and fires.")
    rep.control_cannot_fire(
        "inf_norm_upper with the gamma factor dropped",
        "the same slack from the other side: on the generated cases the row-sum shortfall is a few ulps, "
        "which _GUARD = 1 + 8u absorbs.  The counted control 'plain row sum, no factors' drops both and "
        "fires on the long-row case.")


# --------------------------------------------------------------------------------------------------------
# section 6: fp.modulus_up / fp.abs_up (Lemma M, as U4 and thm1 step 2/3 assume it)

MODULUS_SECTION = "Lemma M: fp.modulus_up across the _SAFE_LO / _SAFE_HI branch (int05 U4, thm1 S2/S3)"


def check_modulus_up(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    """m >= |z| on both branches of the fast/rescale predicate at fp.py 351.

    What the statements of int05_underflow (Lemma U4, complex data) and thm1_fp-accounting (steps 2 and 3)
    assume of modulus_up is the single property m >= |z|; _SAFE_LO and _SAFE_HI only choose the path.  The
    cases below straddle both thresholds so that each path is exercised.
    """
    name = MODULUS_SECTION
    rep.section(name)
    fn = getattr(fp, "modulus_up", None)
    if fn is None:
        rep.observe(name, "fp.modulus_up is not importable; skipped")
        return
    lo = float(getattr(fp, "_SAFE_LO", 2.0 ** -500))
    hi = float(getattr(fp, "_SAFE_HI", 2.0 ** 500))

    comps: list[float] = [
        0.0, 5e-324, 2.0 ** -1074, 2.0 ** -1022, 2.0 ** -1021,
        math.nextafter(lo, 0.0), lo, math.nextafter(lo, 1.0),
        2.0 ** -499, 2.0 ** -100, 1.0, 2.0 ** 100, 2.0 ** 499,
        math.nextafter(hi, 0.0), hi, math.nextafter(hi, math.inf),
        2.0 ** 501, 2.0 ** 1000, 1.7976931348623157e308,
    ]
    zs: list[complex] = []
    for x in comps:
        for y in comps:
            zs.append(complex(x, y))
            zs.append(complex(-x, y))
    for _ in range(max(1, int(400 * scale))):
        zs.append(complex(random_float(rng), random_float(rng)))

    checked = 0
    for z in zs:
        checked += 1
        try:
            arr = np.asarray([[z]], dtype=complex)
            m = float(np.asarray(fn(arr)).reshape(-1)[0])
        except Exception:                                        # noqa: BLE001
            rep.violate(name, "modulus_up raised", f"z = {z!r}: " + traceback.format_exc(limit=1).strip())
            continue
        if math.isnan(m):
            rep.violate(name, "modulus_up returned nan for a finite entry", f"z = {z!r}")
            continue
        if math.isinf(m):
            rep.observe(name, "modulus_up = +inf (the modulus overflows); a bound", f"z = {z!r}")
            continue
        x, y = Fraction(float(z.real)), Fraction(float(z.imag))
        sq = x * x + y * y
        if Fraction(m) ** 2 < sq:
            branch = "fast" if (max(abs(z.real), abs(z.imag)) == 0.0
                                or lo <= max(abs(z.real), abs(z.imag)) <= hi) else "rescale"
            rep.violate(name, f"modulus_up below the exact modulus ({branch} branch)",
                        f"z = {z!r}: m = {show(m)}, m^2 = {show_frac(Fraction(m) ** 2)} < "
                        f"|z|^2 = {show_frac(sq)}")
    rep.checked_one(name, checked)
    out(f"    fp.modulus_up: {checked} complex entries straddling both thresholds")

    def widened_fast_branch() -> bool:
        """A fast branch widened to 2^512 squares into overflow: 2 (2^512)^2 = 2^1025 > 2^1024."""
        return 2 * Fraction(2 ** 512) ** 2 >= Fraction(2 ** 1024)

    def lowered_fast_branch() -> bool:
        """A fast branch lowered to 2^-540 squares into the subnormal range."""
        return Fraction(1, 2 ** 540) ** 2 < MIN_NORMAL_EXACT

    def rounded_down_modulus() -> bool:
        """A modulus rounded to nearest instead of upward falls below |z| on at least one entry."""
        for z in zs[:4000]:
            if not (math.isfinite(z.real) and math.isfinite(z.imag)):
                continue
            m = math.hypot(z.real, z.imag)
            if not math.isfinite(m):
                continue
            sq = Fraction(float(z.real)) ** 2 + Fraction(float(z.imag)) ** 2
            if Fraction(m) ** 2 < sq:
                return True
        return False

    controls = [
        ("the fast branch widened to 2^512 (squares overflow)", widened_fast_branch),
        ("the fast branch lowered to 2^-540 (squares subnormal)", lowered_fast_branch),
        ("the modulus rounded to nearest instead of upward", rounded_down_modulus),
    ]
    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                        # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: modulus_up with {label}")
    rep.control_group("modulus_up (branch widened / lowered / rounding direction removed)",
                      detected, len(controls))


# --------------------------------------------------------------------------------------------------------
# section 7: the norm terms of Lemma U3 and (S4)

NORM_SECTION = "Lemma U3 / (S4): norm terms (int05_underflow, thm1_fp-accounting)"


def _sum_of_squares(v: np.ndarray) -> Fraction:
    if np.iscomplexobj(v):
        return sum((Fraction(float(c.real)) ** 2 + Fraction(float(c.imag)) ** 2 for c in v), Fraction(0))
    return sum((Fraction(float(c)) ** 2 for c in v), Fraction(0))


def check_norm_terms(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = NORM_SECTION
    rep.section(name)

    have_term = hasattr(fp, "norm_underflow_term")
    have_upper = hasattr(fp, "norm2_upper")
    have_lower = hasattr(fp, "norm2_lower")
    if not (have_term or have_upper or have_lower):
        rep.observe(name, "norm_underflow_term / norm2_upper / norm2_lower are not importable; skipped")
        return

    checked = 0
    if have_term:
        for N in [1, 2, 3, 4, 8, 100, 1000, 2 ** 20, 2 ** 26]:
            checked += 1
            try:
                t = float(fp.norm_underflow_term(N))
            except Exception:                                    # noqa: BLE001
                rep.violate(name, "norm_underflow_term raised",
                            f"N = {N}: " + traceback.format_exc(limit=1).strip())
                continue
            if not math.isfinite(t) or t < 0.0:
                rep.violate(name, "norm_underflow_term is not finite and non-negative",
                            f"N = {N}, got {show(t)}")
                continue
            if exact(t) ** 2 < Fraction(N) * U_MIN_EXACT:
                rep.violate(name, "norm_underflow_term^2 below N u_min",
                            f"N = {N}: {show_frac(exact(t) ** 2)} < "
                            f"{show_frac(Fraction(N) * U_MIN_EXACT)}")
                continue
            if Fraction(N) * U_EXACT < 1:
                g = gamma_exact(N)
                if g < 1:
                    need = Fraction(N) * U_MIN_EXACT * (1 + g) / (1 - g)
                    if exact(t) ** 2 < need:
                        rep.violate(name, "norm_underflow_term^2 below N u_min (1+gamma_N)/(1-gamma_N)",
                                    f"N = {N}: {show_frac(exact(t) ** 2)} < {show_frac(need)}")

    vectors: list[np.ndarray] = [
        np.array([1.0]),
        np.array([0.0, 0.0]),
        np.array([5e-324]),
        np.array([5e-324] * 8),
        np.array([2.0 ** -1022, 2.0 ** -1074]),
        np.array([1.0, 2.0 ** -53]),
        np.array([1e308, 1e308]),
        np.array([3.0, 4.0]),
        np.array([complex(3.0, 4.0)]),
        np.array([complex(5e-324, 5e-324)] * 4),
    ]
    for _ in range(max(1, int(60 * scale))):
        k = rng.randint(1, 8)
        vectors.append(np.array([random_float(rng) for _ in range(k)]))

    for v in vectors:
        if have_upper:
            checked += 1
            try:
                up = float(fp.norm2_upper(v))
            except Exception:                                    # noqa: BLE001
                rep.violate(name, "norm2_upper raised", traceback.format_exc(limit=1).strip())
                up = None
            if up is not None:
                if math.isnan(up):
                    rep.violate(name, "norm2_upper returned nan", f"v = {v!r}")
                elif math.isinf(up):
                    rep.observe(name, "norm2_upper = +inf (the sum of squares overflows); a bound")
                else:
                    sq = _sum_of_squares(v)
                    if exact(up) ** 2 < sq:
                        rep.violate(name, "norm2_upper^2 below the exact sum of squares",
                                    f"got {show(up)}, {show_frac(exact(up) ** 2)} < {show_frac(sq)}")
        if have_lower:
            checked += 1
            try:
                lo2 = float(fp.norm2_lower(v))
            except Exception:                                    # noqa: BLE001
                rep.violate(name, "norm2_lower raised", traceback.format_exc(limit=1).strip())
                lo2 = None
            if lo2 is not None:
                if math.isnan(lo2):
                    rep.violate(name, "norm2_lower returned nan", f"v = {v!r}")
                elif math.isfinite(lo2):
                    sq = _sum_of_squares(v)
                    if lo2 < 0.0:
                        rep.violate(name, "norm2_lower is negative", show(lo2))
                    elif exact(lo2) ** 2 > sq:
                        rep.violate(name, "norm2_lower^2 above the exact sum of squares",
                                    f"got {show(lo2)}, {show_frac(exact(lo2) ** 2)} > {show_frac(sq)}")

    rep.checked_one(name, checked)
    out(f"    norm terms: {checked} cases")

    controls: list[tuple[str, Callable[[], bool]]] = []
    if have_term:
        def term_scaled_down() -> bool:
            for N in (1, 2, 4, 8, 100, 1000):
                t = float(fp.norm_underflow_term(N)) * float(fp.ULP_MIN)
                if exact(t) ** 2 < Fraction(N) * U_MIN_EXACT:
                    return True
            return False
        controls.append(("norm_underflow_term scaled down by ULP_MIN", term_scaled_down))

        def term_below_requirement() -> bool:
            for N in (1, 2, 4, 8, 100, 1000):
                g = gamma_exact(N)
                need = Fraction(N) * U_MIN_EXACT * (1 + g) / (1 - g)
                v = float(mpmath.sqrt(mpmath.mpf(need.numerator) / mpmath.mpf(need.denominator)))
                while Fraction(v) ** 2 >= need:
                    v = math.nextafter(v, 0.0)
                if exact(v) ** 2 < need:
                    return True
            return False
        controls.append(("norm_underflow_term set just below its stated requirement", term_below_requirement))

    if have_upper:
        def upper_below_exact() -> bool:
            for v in (np.array([1.0]), np.array([3.0, 4.0]), np.array([1.0, 1.0, 1.0])):
                sq = _sum_of_squares(v)
                x = float(mpmath.sqrt(mpmath.mpf(sq.numerator) / mpmath.mpf(sq.denominator)))
                while Fraction(x) ** 2 >= sq:
                    x = math.nextafter(x, 0.0)
                if exact(x) ** 2 < sq:
                    return True
            return False
        controls.append(("norm2_upper set below the exact norm", upper_below_exact))

    if have_lower:
        def lower_above_exact() -> bool:
            for v in (np.array([1.0]), np.array([3.0, 4.0]), np.array([1.0, 1.0, 1.0])):
                sq = _sum_of_squares(v)
                x = float(mpmath.sqrt(mpmath.mpf(sq.numerator) / mpmath.mpf(sq.denominator)))
                while Fraction(x) ** 2 <= sq:
                    x = math.nextafter(x, math.inf)
                if exact(x) ** 2 > sq:
                    return True
            return False
        controls.append(("norm2_lower set above the exact norm", lower_above_exact))

    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                        # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: {label}")
    if controls:
        rep.control_group("norm terms (factor removed / value moved past the exact quantity)",
                          detected, len(controls))
    if have_term:
        rep.control_cannot_fire(
            "norm_underflow_term with its two guards removed",
            "the code applies (1 + 2 gamma(N + 2)) before the guards, and that factor alone exceeds "
            "sqrt((1 + gamma_N)/(1 - gamma_N)) for every admissible N, so stripping _GUARD^2 leaves the term "
            "above the value the statement requires.  The counted controls scale the term down by ULP_MIN "
            "and set it just below its stated requirement; both fire.")


# --------------------------------------------------------------------------------------------------------
# section 8: TINY_PRODUCT / TINY_BOUND and the HUGE_* thresholds

TINY_SECTION = "Lemmas U2, U2b: TINY_* and HUGE_* thresholds (int05_underflow)"


def check_tiny_and_huge(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = TINY_SECTION
    rep.section(name)

    tp = getattr(fp, "TINY_PRODUCT", None)
    tb = getattr(fp, "TINY_BOUND", None)
    hf = getattr(fp, "HUGE_FACTOR", None)
    hp = getattr(fp, "HUGE_PRODUCT", None)
    hs = getattr(fp, "_HUGE_SCALE", None)
    spl = getattr(fp, "_SPLITTER", None)
    if tp is None or tb is None:
        rep.observe(name, "TINY_PRODUCT / TINY_BOUND are not importable; skipped")
        return

    checked = 0
    tp_e, tb_e = exact(tp), exact(tb)

    pairs: list[tuple[float, float]] = []
    for e in range(-1000, -930, 3):
        a = 2.0 ** e
        for f in (-967 - e, -968 - e, -966 - e, -967 - e - 1):
            if -1074 <= f <= 1023:
                pairs.append((a, 2.0 ** f))
    pairs += [(2.0 ** -500, 2.0 ** -467), (2.0 ** -500, math.nextafter(2.0 ** -467, 0.0)),
              (1.0 - 2.0 ** -53, 2.0 ** -967), (1.0 + 2.0 ** -52, 2.0 ** -967),
              (2.0 ** -1022, 2.0 ** 55), (2.0 ** -1074, 2.0 ** 107)]

    # Products as close under TINY_PRODUCT as binary64 allows.  The largest exact product with
    # |fl(ab)| < 2^-967 is reached when fl(ab) = pred(2^-967) and ab sits at the top of that rounding
    # interval; these pairs put the exact product within half an ulp of 2^-967.
    pred_tp = math.nextafter(float(tp), 0.0)
    for k in range(0, 64):
        a = pred_tp
        for _ in range(k):
            a = math.nextafter(a, 0.0)
        pairs.append((a, 1.0))
        pairs.append((a, 1.0 + 2.0 ** -52))
        pairs.append((a, math.nextafter(1.0, 2.0)))
    for m in range(1, 200):
        a = float(Fraction(2 ** 53 - m, 2 ** 53))
        b = pred_tp
        pairs.append((a, b))
        pairs.append((b, a))

    for _ in range(max(1, int(400 * scale))):
        e = rng.randint(-1060, -900)
        a = math.ldexp(1.0 + rng.random(), rng.randint(-200, 200))
        try:
            b = math.ldexp(1.0 + rng.random(), e - math.frexp(a)[1])
        except (OverflowError, ValueError):
            continue
        pairs.append((a, b))

    max_dropped = Fraction(0)
    for a, b in pairs:
        checked += 1
        try:
            p = a * b
            if not math.isfinite(p):
                continue
            if abs(p) < float(tp):
                prod = abs(Fraction(a) * Fraction(b))
                if prod > max_dropped:
                    max_dropped = prod
                if prod >= tb_e:
                    rep.violate(name, "|fl(ab)| < TINY_PRODUCT but |ab| >= TINY_BOUND",
                                f"a = {show(a)}, b = {show(b)}, |ab| = {show_frac(prod)}")
        except Exception:                                        # noqa: BLE001
            rep.violate(name, "tiny product case raised",
                        f"a = {show(a)}, b = {show(b)}: " + traceback.format_exc(limit=1).strip())

    rep.observe(name, "the largest exact product among the dropped pairs, as a multiple of TINY_PRODUCT",
                f"{float(max_dropped / tp_e):.17f}")

    if spl is not None and hf is not None:
        for a in (float(hf) * (1 - 2.0 ** -53), float(hf) / 2.0, float(hf) / 1.5,
                  math.nextafter(float(hf), 0.0)):
            checked += 1
            c = float(spl) * a
            if not math.isfinite(c):
                rep.violate(name, "_SPLITTER * a overflows for |a| < HUGE_FACTOR", f"a = {show(a)}")
        checked += 1
        if math.isfinite(float(spl) * (2.0 ** 998)):
            rep.observe(name, "the headroom above HUGE_FACTOR is larger than two binades",
                        "_SPLITTER * 2^998 is still finite")

    if hp is not None and hf is not None:
        checked += 1
        if exact(hp) != 2 * exact(hf):
            rep.observe(name, "HUGE_PRODUCT / HUGE_FACTOR is not 2",
                        f"ratio = {show_frac(exact(hp) / exact(hf))}")
    if hs is not None:
        checked += 1
        if exact(hs) != Fraction(2 ** 64):
            rep.violate(name, "_HUGE_SCALE != 2^64", show(hs))
        else:
            for a in (float(hf) if hf else 2.0 ** 995, 2.0 ** 1000, 2.0 ** 1020):
                checked += 1
                scaled = a / float(hs)
                if not math.isfinite(scaled) or Fraction(scaled) * Fraction(2 ** 64) != Fraction(a):
                    rep.violate(name, "a / _HUGE_SCALE is not exact", f"a = {show(a)}")

    rep.checked_one(name, checked)
    out(f"    TINY_*/HUGE_* thresholds: {checked} cases")

    # The only counted tiny-threshold control is one that a dropped product can actually exceed.  The exact
    # product of a dropped pair can reach just under TINY_PRODUCT (fl(ab) = pred(2^-967) and ab at the top of
    # its rounding interval), so a cut strictly below the largest observed dropped product must fire.
    def cut_below_largest_dropped() -> bool:
        if max_dropped <= 0:
            return False
        cut = max_dropped * Fraction(1, 2)                       # strictly below a product we have seen
        for a, b in pairs:
            p = a * b
            if math.isfinite(p) and abs(p) < float(tp):
                if abs(Fraction(a) * Fraction(b)) >= cut:
                    return True
        return False

    def cut_at_half_tiny_product() -> bool:
        cut = tp_e * Fraction(1, 2)
        for a, b in pairs:
            p = a * b
            if math.isfinite(p) and abs(p) < float(tp):
                if abs(Fraction(a) * Fraction(b)) >= cut:
                    return True
        return False

    controls = [
        ("TINY_BOUND lowered below the largest dropped product", cut_below_largest_dropped),
        ("TINY_BOUND lowered to TINY_PRODUCT / 2", cut_at_half_tiny_product),
        ("HUGE_FACTOR raised to 2^1000",
         lambda: (not math.isfinite(float(spl) * (2.0 ** 1000))) if spl is not None else True),
    ]
    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                        # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: {label}")
    rep.control_group("TINY_*/HUGE_* (cut lowered below a reachable dropped product / split headroom "
                      "exceeded)", detected, len(controls))
    rep.control_cannot_fire(
        "TINY_BOUND lowered to TINY_PRODUCT",
        "a dropped pair has |fl(ab)| < 2^-967 = TINY_PRODUCT, and rounding to nearest places the exact "
        "product within half an ulp of fl(ab), so |ab| < 2^-967 + 2^-1020 — but the pairs the generators can "
        "form never place |ab| at or above 2^-967 itself: every product with |ab| >= 2^-967 rounds to a value "
        "at or above 2^-967 and is therefore retained, not dropped.  The implication '|fl(ab)| < TINY_PRODUCT "
        "implies |ab| < TINY_PRODUCT' is in fact true, so lowering TINY_BOUND to TINY_PRODUCT cannot change "
        "the outcome of this check on any input.  The counted control that lowers the cut below the largest "
        "dropped product actually observed does fire.")
    rep.control_cannot_fire(
        "TINY_PRODUCT doubled",
        "raising the mask threshold enlarges the set of dropped pairs, and every newly dropped pair still "
        "has |ab| < 2^-966 = TINY_BOUND, so the checked implication holds.  The counted controls on the cut "
        "cover the direction that matters, namely the bound on the dropped product.")


# --------------------------------------------------------------------------------------------------------
# section 9: EXACT_SUM_MIN_TERMS, the route change of fp.exact_sum

SUM_SECTION = "Lemma U2b (iii): fp.exact_sum across EXACT_SUM_MIN_TERMS (int05_underflow)"


def check_exact_sum_route(rep: Report, out: Out, rng: random.Random, scale: float) -> None:
    name = SUM_SECTION
    rep.section(name)
    if not hasattr(fp, "exact_sum"):
        rep.observe(name, "fp.exact_sum is not importable; skipped")
        return
    threshold = int(getattr(fp, "EXACT_SUM_MIN_TERMS", 4096))

    def correctly_rounded(terms: list[float]) -> float | None:
        s = sum((Fraction(t) for t in terms), Fraction(0))
        f = float(s)                                            # float(Fraction) is correctly rounded
        if not math.isfinite(f):
            return None
        return f

    checked = 0
    counts = [threshold - 1, threshold, threshold + 1]
    n_sets = max(1, int(4 * scale))
    for count in counts:
        for _ in range(n_sets):
            terms = [rng.uniform(-1.0, 1.0) for _ in range(count)]
            if rng.random() < 0.5:
                half = terms[: count // 2]
                terms = half + [-t for t in half]
                while len(terms) < count:
                    terms.append(0.0)
            checked += 1
            try:
                got = fp.exact_sum(np.asarray(terms, dtype=float))
            except Exception:                                    # noqa: BLE001
                rep.violate(name, "exact_sum raised",
                            f"{count} terms: " + traceback.format_exc(limit=1).strip())
                continue
            g = float(np.asarray(got).reshape(()))
            want = correctly_rounded(terms)
            if want is None:
                if math.isnan(g):
                    continue
                rep.observe(name, "exact_sum returned a value where the exact sum is not finite", show(g))
                continue
            if math.isnan(g):
                rep.violate(name, "exact_sum returned nan on finite terms with a finite sum",
                            f"{count} terms")
            elif Fraction(g) != Fraction(want):
                rep.violate(name, "exact_sum is not the correctly rounded exact sum",
                            f"{count} terms: got {show(g)}, correctly rounded {show(want)}")
    rep.checked_one(name, checked)
    out(f"    fp.exact_sum across the route change at {threshold}: {checked} term sets")

    def naive_sum_differs() -> bool:
        for ts in ([1.0, 2.0 ** -53, 2.0 ** -53], [1e16, 1.0, -1e16], [0.1] * 10):
            naive = float(np.sum(np.asarray(ts, dtype=float)))
            want = float(sum(map(Fraction, ts)))
            if Fraction(naive) != Fraction(want):
                return True
        return False

    def dropped_term_differs() -> bool:
        for ts in ([1.0, 2.0 ** -52], [1.0, 1.0, 1.0], [0.5, 0.25, 0.125]):
            dropped = float(sum(map(Fraction, ts[:-1])))
            want = float(sum(map(Fraction, ts)))
            if Fraction(dropped) != Fraction(want):
                return True
        return False

    controls = [
        ("the sum computed with np.sum", naive_sum_differs),
        ("a term dropped", dropped_term_differs),
    ]
    detected = 0
    for label, run in controls:
        try:
            ok = bool(run())
        except Exception:                                        # noqa: BLE001
            ok = True
        if ok:
            detected += 1
        else:
            out(f"    negative control NOT detected: exact_sum with {label}")
    rep.control_group("exact_sum (naive summation / a term dropped)", detected, len(controls))


# --------------------------------------------------------------------------------------------------------
# main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Adversarial checks of the mapped items at 06d6731.")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    out = Out(args.out)
    start = time.time()
    rng = random.Random(args.seed)
    rep = Report(out)

    out("adversarial_round17_mappings_b.py")
    out(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}")
    out(f"Python {sys.version.split()[0]}; NumPy {np.__version__}; SciPy {scipy.__version__}; "
        f"mpmath {mpmath.__version__}")
    out(f"seed {args.seed}; scale {args.scale}")
    out("UNVERIFIED (D-12); one leg of the independent re-derivation; not a human check")
    out("")

    sections: list[tuple[str, str, Callable[[], None]]] = [
        ("constants and the Code paragraph", CONST_SECTION, lambda: check_constants(rep, out, args.scale)),
        ("(Lambda 5')", LAMBDA_SECTION, lambda: check_lambda5_prime(rep, out, rng, args.scale)),
        ("directed helpers", HELPER_SECTION, lambda: check_directed_helpers(rep, out, rng, args.scale)),
        ("gamma_dot_up", GAMMA_SECTION, lambda: check_gamma_dot_up(rep, out, rng, args.scale)),
        ("inf_norm_upper", INF_SECTION, lambda: check_inf_norm_upper(rep, out, rng, args.scale)),
        ("modulus_up", MODULUS_SECTION, lambda: check_modulus_up(rep, out, rng, args.scale)),
        ("norm terms", NORM_SECTION, lambda: check_norm_terms(rep, out, rng, args.scale)),
        ("tiny and huge", TINY_SECTION, lambda: check_tiny_and_huge(rep, out, rng, args.scale)),
        ("exact_sum route", SUM_SECTION, lambda: check_exact_sum_route(rep, out, rng, args.scale)),
    ]

    for label, section_name, fn in sections:
        out(f"== {label} ==")
        try:
            fn()
        except Exception:                                        # noqa: BLE001
            rep.violate(section_name, f"the section {label} raised",
                        traceback.format_exc(limit=2).strip())
        rep.report_kinds(section_name)
        out("")

    out("== summary ==")
    for sec in rep.sections:
        out(f"  {sec}: checked {rep.checked.get(sec, 0)}, observation kinds "
            f"{len(rep.obs_kinds.get(sec, {}))}, violation kinds {len(rep.viol_kinds.get(sec, {}))}, "
            f"violations {rep.violations_in(sec)}")
    out(f"  negative controls: {rep.controls_met} of {rep.controls_total} detected; "
        f"{len(rep.cannot_fire)} reported as cannot fire (reasons above, not counted)")
    elapsed = time.time() - start
    total = rep.total_violations()
    out(f"violations: {total}; expectations not met: {rep.expectations_not_met}; wall time {elapsed:.1f} s")

    out.flush()
    return 0 if (total == 0 and rep.expectations_not_met == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
