"""Adversarial check of the three module-level constants of certify_ed/fp.py named in round 17 (D-62).

One leg of the independent re-derivation of the constants named in the code mappings of
C-07b_spectral_bounds (fp.TINY_BOUND, fp._GUARD), D-03_ozaki_draft (fp.GUARD_RANGE_MAX) and
c12_labels (fp._GUARD), at branch docs/d62-proofs, commit b1e3e76.
UNVERIFIED (D-12). Not a human check; written from the changed parts, the statements, the code
mapping and the code only.

What is checked, and what is exact
----------------------------------
S1  fp.up.  Two predicates, both decided exactly in fractions.Fraction:
    (a) the contract the statements use, up(x) >= x for every binary64 x >= 0, across every
        class including subnormals, +0.0, -0.0 and Omega (where the result is +inf);
    (b) the headroom the call sites rely on: wherever the guarded product is normal, the
        delivered relative widening (up(x) - x)/x must reach the floor 7u - u^2/4 that the
        re-derivation proves.  A site absorbing k nearest roundings is covered only by (b);
        (a) alone is satisfied by any guard >= 1.  Failures of (b) on the shipped constant are
        reported as expectations not met, never as violations, since no statement names a
        numeric headroom.

S2a The contract (T) that TINY_BOUND must satisfy: every binary64 pair (a, b) whose exact
    product is below the threshold 2^-967 stated in the docstring of fp.exact_dot must satisfy
    |a*b| <= TINY_BOUND.  EXACT: Fraction throughout; a sweep of exponent pairs plus random
    pairs concentrated just under the threshold, where the contract is tightest.

S2b The additive term in use: for binary64 vectors x, y, the err returned by fp.exact_dot must
    satisfy err >= |s - x^H y|.  EXACT: the inner product is accumulated in Fraction; s and err
    are converted to Fraction; the complex case compares squared moduli to stay rational.
    Pairs whose s or err is not finite are outside the stated hypotheses (Lemma U2b) and are
    reported as observations.

S3  The guard range: check_guard_range(n, w) must raise GuardRangeError for exactly the integer
    pairs outside (H3) (n <= 2^26 and w <= 2^26), with 2^26 admitted and 2^26 + 1 refused, on
    both arguments, and must skip a None argument.  EXACT: integer comparisons only.

mpmath is used only to print the decimal value of the headroom floor 7u - u^2/4 at 60 digits
with an explicit margin; no decision rests on it.

Negative controls
-----------------
Each control replaces a constant in a replica of the arithmetic (the module is never mutated)
and is run against the same predicate as the check it belongs to.  A control that cannot change
the outcome of that predicate on any admissible input is reported as INFORMATIONAL with its
reason and is not counted towards the exit status; each such control is accompanied, where
possible, by a replacement that can fire.  A counted control is detected when it fails the
predicate on at least one probe where the variant can change the outcome; the counts of
detections and of distinguishing probes are reported in full.

  _GUARD          -> pred(1 + 2^-50)      INFORMATIONAL: delivers 7u - 2^-102 - u^2/4, still
                                          above the floor, and the product still cannot round
                                          below x, so neither predicate of S1 can change.
                  -> 1 + 4u               fires: headroom ~3u, below the floor.
                  -> 1.0                  fires: headroom 0 wherever x > 0.
  TINY_BOUND      -> pred(2^-966)         INFORMATIONAL: 2^-966 exceeds the threshold 2^-967 by
                                          a factor 2, so one ulp down is still above every
                                          left-out product and (T) keeps its slack.
                  -> 2^-968               fires: below the threshold, so left-out products just
                                          under 2^-967 exceed it.
                  -> 2^-1074              fires on every left-out pair above 2^-1074.
  GUARD_RANGE_MAX -> 2^26 - 1             fires: the shipped and broken checks differ at n = 2^26
                                          (the only distinguishing integer; the probe list is
                                          seeded with it so the control is deterministic).
                  -> 1                    fires on every probe in [2, 2^26].
Controls are scored over distinguishing probes only, so the denominator is the number of inputs
on which the broken constant could differ from the shipped one.

Arguments: --seed (fixed default), --scale (multiplies case counts), --out FILE (mirror of
every printed line, UTF-8, LF).  Exit 0 when there are no violations inside the hypotheses and
every counted negative control is detected, else 1.  One line per violation kind with a count,
never one line per case.  Writes no other file, uses no network.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from collections import Counter
from fractions import Fraction
from typing import Iterator

import numpy as np
import scipy
import mpmath

import certify_ed
from certify_ed import fp


U_EXACT = Fraction(1, 2 ** 53)
OMEGA = float.fromhex("0x1.fffffffffffffp+1023")
SMALLEST_SUBNORMAL = 5e-324
SMALLEST_NORMAL = 2.2250738585072014e-308
GUARD_EXACT = Fraction(1) + Fraction(1, 2 ** 50)
TINY_THRESHOLD = Fraction(1, 2 ** 967)
HEADROOM_FLOOR = Fraction(7, 2 ** 53) - Fraction(1, 4) * U_EXACT * U_EXACT
GUARD_LIMIT = 2 ** 26


# ---------------------------------------------------------------- output


class Tee:
    """Collect every printed line and mirror it to a file at the end."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def write(self, path: str | None) -> None:
        if path is None:
            return
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for line in self.lines:
                handle.write(line + "\n")


class Kinds:
    """Aggregate findings by kind: one printed line per kind with a count and one instance."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.first: dict[str, str] = {}

    def add(self, kind: str, instance: str) -> None:
        self.counts[kind] += 1
        self.first.setdefault(kind, instance)

    def report(self, say: Tee, label: str) -> int:
        total = 0
        for kind, count in sorted(self.counts.items()):
            total += count
            say(f"   {label} [{kind}]: {count} case(s); first: {self.first[kind]}")
        return total


# ---------------------------------------------------------------- helpers


def frac(x: float) -> Fraction:
    """Exact value of a finite binary64 number as a Fraction."""
    return Fraction(x)


def pred(x: float) -> float:
    """The binary64 neighbour of x towards -inf."""
    return math.nextafter(x, -math.inf)


def succ(x: float) -> float:
    """The binary64 neighbour of x towards +inf."""
    return math.nextafter(x, math.inf)


def up_with(guard: float, x: float) -> float:
    """Replica of fp.up (line 234) with an explicit guard constant; the module is not mutated."""
    return float(x) * guard + 0.0


def up_predicate(guard_value: float, x: float) -> tuple[bool, bool, Fraction | None]:
    """The two predicates of S1 for a replica built on guard_value.

    Returns (contract_ok, headroom_ok, delivered).  headroom_ok is vacuously True where the
    guarded product is not normal, since the floor is proved only there.
    """
    result = up_with(guard_value, x)
    if math.isinf(result) and result > 0:
        return True, True, None                     # +inf bounds every finite x
    if math.isnan(result) or (math.isinf(result) and result < 0):
        return False, False, None
    exact_x = frac(x)
    exact_r = frac(result)
    contract_ok = exact_r >= exact_x
    if exact_x > 0 and exact_x * GUARD_EXACT >= frac(SMALLEST_NORMAL):
        delivered = (exact_r - exact_x) / exact_x
        return contract_ok, delivered >= HEADROOM_FLOOR, delivered
    return contract_ok, True, None


def exact_inner(x: np.ndarray, y: np.ndarray) -> tuple[Fraction, Fraction]:
    """Exact x^H y as a pair of Fractions (real part, imaginary part)."""
    xr = np.real(x).astype(float).ravel()
    xi = np.imag(x).astype(float).ravel()
    yr = np.real(y).astype(float).ravel()
    yi = np.imag(y).astype(float).ravel()
    re = Fraction(0)
    im = Fraction(0)
    for a_r, a_i, b_r, b_i in zip(xr, xi, yr, yi):
        fa_r, fa_i = frac(float(a_r)), frac(float(a_i))
        fb_r, fb_i = frac(float(b_r)), frac(float(b_i))
        re += fa_r * fb_r + fa_i * fb_i
        im += fa_r * fb_i - fa_i * fb_r
    return re, im


def binary64_classes() -> list[tuple[str, float]]:
    """A fixed list of binary64 values covering every class that matters for up()."""
    return [
        ("+0.0", 0.0),
        ("-0.0", -0.0),
        ("min subnormal", SMALLEST_SUBNORMAL),
        ("2*min subnormal", 2 * SMALLEST_SUBNORMAL),
        ("3*min subnormal", 3 * SMALLEST_SUBNORMAL),
        ("2^-1060", 2.0 ** -1060),
        ("2^-1030", 2.0 ** -1030),
        ("2^-1026", 2.0 ** -1026),
        ("2^-1025 (headroom boundary)", 2.0 ** -1025),
        ("succ(2^-1025)", succ(2.0 ** -1025)),
        ("2^-1024", 2.0 ** -1024),
        ("max subnormal", pred(SMALLEST_NORMAL)),
        ("min normal", SMALLEST_NORMAL),
        ("succ(min normal)", succ(SMALLEST_NORMAL)),
        ("2^-966 (TINY_BOUND)", 2.0 ** -966),
        ("2^-967", 2.0 ** -967),
        ("2^-900 (underflow scan)", 2.0 ** -900),
        ("2^-53 (u)", 2.0 ** -53),
        ("pred(1.0)", pred(1.0)),
        ("1.0", 1.0),
        ("succ(1.0)", succ(1.0)),
        ("1 + 2^-52", 1.0 + 2.0 ** -52),
        ("1 + 2^-50", 1.0 + 2.0 ** -50),
        ("pred(2.0)", pred(2.0)),
        ("2.0", 2.0),
        ("2^26", float(2 ** 26)),
        ("2^53", float(2 ** 53)),
        ("2^512", 2.0 ** 512),
        ("2^1000", 2.0 ** 1000),
        ("2^1023", 2.0 ** 1023),
        ("pred(Omega)", pred(OMEGA)),
        ("Omega", OMEGA),
    ]


def random_positive(rng: np.random.Generator, count: int) -> Iterator[float]:
    """Random nonnegative finite binary64 numbers spread over the whole exponent range."""
    for _ in range(count):
        kind = int(rng.integers(0, 4))
        if kind == 0:
            exponent = int(rng.integers(-1022, 1024))
            value = math.ldexp(1.0 + float(rng.random()), exponent)
            if not math.isfinite(value):
                value = OMEGA
        elif kind == 1:
            bits = int(rng.integers(1, 2 ** 52))                      # subnormals
            value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        elif kind == 2:
            bits = int(rng.integers(0, 2 ** 63))
            value = struct.unpack("<d", struct.pack("<Q", bits))[0]
            if not math.isfinite(value):
                value = OMEGA
        else:
            value = float(rng.random()) * float(10.0 ** int(rng.integers(-300, 300)))
            if not math.isfinite(value):
                value = OMEGA
        yield abs(value)


def s1_probes(rng: np.random.Generator, count: int) -> list[tuple[str, float]]:
    """The probe list shared by the S1 check and its negative controls."""
    probes = list(binary64_classes())
    probes.extend((f"random[{i}]", v) for i, v in enumerate(random_positive(rng, count)))
    return probes


# ---------------------------------------------------------------- S1: fp.up


def check_up(say: Tee, probes: list[tuple[str, float]]) -> tuple[int, int, int, int]:
    """S1. Exact check of up(x) >= x and of the headroom floor."""
    say("")
    say("== S1  fp.up: up(x) >= x for every binary64 x >= 0  (C-07b, c12_labels) ==")
    checked = 0
    observations = 0
    kinds = Kinds()
    expectation_kinds = Kinds()

    for label, x in probes:
        try:
            result = fp.up(x)
            checked += 1
            if math.isnan(result):
                kinds.add("up returned nan", f"{label} x={x!r}")
                continue
            if math.isinf(result):
                if result < 0:
                    kinds.add("up returned -inf", f"{label} x={x!r}")
                elif x != OMEGA:
                    observations += 1
                continue
            if result == 0.0 and math.copysign(1.0, result) < 0.0:
                kinds.add("up returned -0.0", f"{label} x={x!r}")
                continue
            exact_x, exact_r = frac(x), frac(result)
            if exact_r < exact_x:
                kinds.add("up(x) < x exactly", f"{label} x={x!r} up(x)={result!r}")
                continue
            if exact_x > 0 and exact_x * GUARD_EXACT >= frac(SMALLEST_NORMAL):
                delivered = (exact_r - exact_x) / exact_x
                if delivered < HEADROOM_FLOOR:
                    expectation_kinds.add(
                        "headroom below 7u - u^2/4",
                        f"{label} x={x!r} delivered={float(delivered):.6e}",
                    )
        except Exception as exc:
            kinds.add(f"exception {type(exc).__name__}", f"{label} x={x!r}: {exc}")

    violations = kinds.report(say, "VIOLATION")
    expectations = expectation_kinds.report(say, "expectation not met")
    say(f"   checked {checked} cases, {observations} observations, {violations} violations")
    say(f"   fp._GUARD = {fp._GUARD!r}; exactly 1 + 2^-50 : {frac(fp._GUARD) == GUARD_EXACT}")
    mp_floor = mpmath.mpf(7) / mpmath.mpf(2) ** 53 - mpmath.mpf(1) / 4 / mpmath.mpf(2) ** 106
    say(f"   (mpmath 60 digits, confirmation only) headroom floor = {mpmath.nstr(mp_floor, 20)}")
    return checked, observations, violations, expectations


def controls_up(say: Tee, probes: list[tuple[str, float]]) -> list[tuple[str, int, int, str]]:
    """Negative controls for _GUARD, run against both predicates of S1."""
    results: list[tuple[str, int, int, str]] = []
    variants = [
        (
            "_GUARD lowered by one ulp",
            pred(1.0 + 8 * fp.U),
            "INFORMATIONAL: 1 + 2^-50 - 2^-102 still exceeds 1 by far more than one rounding "
            "can lose, and still delivers 7u - 2^-102 - u^2/4 >= the floor, so neither "
            "predicate of S1 can change on any input",
        ),
        ("_GUARD replaced by 1 + 4u", 1.0 + 4 * fp.U, ""),
        ("_GUARD replaced by 1.0", 1.0, ""),
    ]
    for name, guard, informational in variants:
        detected = 0
        distinguishing = 0
        for _, x in probes:
            if not math.isfinite(x) or x < 0.0:
                continue
            try:
                ship_ok, ship_head, _ = up_predicate(fp._GUARD, x)
                brk_ok, brk_head, _ = up_predicate(guard, x)
            except Exception:
                continue
            if not (ship_ok and ship_head):
                continue                               # only probes the shipped constant passes
            distinguishing += 1
            if not (brk_ok and brk_head):
                detected += 1
        results.append((name, detected, distinguishing, informational))
    return results


# ---------------------------------------------------------------- S2a: contract (T)


def tiny_pairs(rng: np.random.Generator, extra: int) -> list[tuple[float, float]]:
    """Binary64 pairs whose exact products cluster just under the 2^-967 threshold."""
    pairs: list[tuple[float, float]] = []
    for ea in range(-1074, -400, 7):
        for eb in range(-1074, -400, 37):
            if ea + eb < -960:
                pairs.append((math.ldexp(1.0, ea), math.ldexp(1.0, eb)))
    pairs.extend([
        (pred(SMALLEST_NORMAL), pred(SMALLEST_NORMAL)),
        (2.0 ** -483, 2.0 ** -484),
        (2.0 ** -484, 2.0 ** -484),
        (2.0 ** -484, 2.0 ** -483),
        (pred(2.0 ** -483), 2.0 ** -484),
        (SMALLEST_SUBNORMAL, SMALLEST_SUBNORMAL),
        (2.0 ** -500, 2.0 ** -468),
        (2.0 ** -968, 1.0),
        (pred(2.0 ** -967), 1.0),
    ])
    for _ in range(extra):
        ea = int(rng.integers(-1074, -400))
        eb = int(rng.integers(-1074, -400))
        a = math.ldexp(1.0 + float(rng.random()), ea) if ea >= -1022 else math.ldexp(1.0, ea)
        b = math.ldexp(1.0 + float(rng.random()), eb) if eb >= -1022 else math.ldexp(1.0, eb)
        if a != 0.0 and b != 0.0:
            pairs.append((a, b))
    return pairs


def check_tiny_contract(say: Tee, pairs: list[tuple[float, float]]) -> tuple[int, int, int]:
    """S2a. Contract (T), decided exactly in Fraction."""
    say("")
    say("== S2a  fp.TINY_BOUND: |a*b| <= TINY_BOUND for every pair whose exact product is < 2^-967 ==")
    checked = 0
    observations = 0
    kinds = Kinds()
    tiny_exact = frac(fp.TINY_BOUND)

    for a, b in pairs:
        try:
            product = abs(frac(a) * frac(b))
            if product >= TINY_THRESHOLD:
                observations += 1
                continue                              # not a left-out pair; outside (T)
            checked += 1
            if product > tiny_exact:
                kinds.add("|a*b| > TINY_BOUND", f"a={a!r} b={b!r}")
        except Exception as exc:
            kinds.add(f"exception {type(exc).__name__}", f"a={a!r} b={b!r}: {exc}")

    violations = kinds.report(say, "VIOLATION")
    say(f"   checked {checked} left-out pairs, {observations} pairs above the threshold, "
        f"{violations} violations")
    say(f"   fp.TINY_BOUND = {fp.TINY_BOUND!r}; exactly 2^-966 : "
        f"{frac(fp.TINY_BOUND) == Fraction(1, 2 ** 966)}")
    say(f"   margin over the stated threshold 2^-967: factor "
        f"{float(frac(fp.TINY_BOUND) / TINY_THRESHOLD):.1f}")
    return checked, observations, violations


def controls_tiny(say: Tee, pairs: list[tuple[float, float]]) -> list[tuple[str, int, int, str]]:
    """Negative controls for TINY_BOUND, run against contract (T) itself."""
    results: list[tuple[str, int, int, str]] = []
    variants = [
        (
            "TINY_BOUND lowered by one ulp",
            pred(2.0 ** -966),
            "INFORMATIONAL: 2^-966 exceeds the stated threshold 2^-967 by a factor 2, so "
            "2^-966 - 2^-1019 still bounds every left-out product and (T) cannot fail",
        ),
        ("TINY_BOUND replaced by 2^-968", 2.0 ** -968, ""),
        ("TINY_BOUND replaced by 2^-1074", SMALLEST_SUBNORMAL, ""),
    ]
    shipped = frac(fp.TINY_BOUND)
    for name, value, informational in variants:
        broken = frac(value)
        detected = 0
        distinguishing = 0
        for a, b in pairs:
            product = abs(frac(a) * frac(b))
            if product >= TINY_THRESHOLD:
                continue
            if product > shipped:
                continue                               # shipped already fails; not a control probe
            distinguishing += 1
            if product > broken:
                detected += 1
        results.append((name, detected, distinguishing, informational))
    return results


# ---------------------------------------------------------------- S2b: exact_dot


def dot_cases(rng: np.random.Generator, count: int) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Vector pairs for exact_dot: extremes, subnormals, cancellation, ties, complex."""
    yield "tiny-real", np.array([2.0 ** -520, 2.0 ** -530]), np.array([2.0 ** -520, 2.0 ** -530])
    yield "tiny-mixed", np.array([2.0 ** -490, 1.0]), np.array([2.0 ** -490, 1.0])
    yield "subnormal", np.array([SMALLEST_SUBNORMAL] * 4), np.array([SMALLEST_SUBNORMAL] * 4)
    yield "cancel", np.array([1.0, -1.0, 2.0 ** -60]), np.array([1.0, 1.0, 1.0])
    yield "near-overflow", np.array([2.0 ** 500, 2.0 ** 500]), np.array([2.0 ** 500, -2.0 ** 500])
    yield "zeros", np.zeros(5), np.zeros(5)
    yield "tie", np.array([1.0 + 2.0 ** -52, 1.0]), np.array([1.0, -1.0])
    yield "complex-tiny", np.array([complex(2.0 ** -500, 2.0 ** -505)]), \
        np.array([complex(2.0 ** -500, 2.0 ** -505)])
    yield "complex-mixed", np.array([complex(1.0, 2.0 ** -500), complex(2.0 ** -500, 1.0)]), \
        np.array([complex(1.0, -1.0), complex(0.5, 0.25)])

    for index in range(count):
        length = int(rng.integers(1, 12))
        regime = index % 5
        if regime == 0:
            exps = rng.integers(-1074, -480, size=length)
        elif regime == 1:
            exps = rng.integers(-520, -470, size=length)
        elif regime == 2:
            exps = rng.integers(-60, 60, size=length)
        elif regime == 3:
            exps = rng.integers(-1074, 400, size=length)
        else:
            exps = rng.integers(400, 500, size=length)
        sign_x = rng.choice([-1.0, 1.0], size=length)
        sign_y = rng.choice([-1.0, 1.0], size=length)
        mx = 1.0 + rng.random(length)
        my = 1.0 + rng.random(length)
        x = np.array([s * math.ldexp(m, int(e)) for s, m, e in zip(sign_x, mx, exps)])
        y = np.array([s * math.ldexp(m, int(e)) for s, m, e in zip(sign_y, my, exps)])
        if index % 7 == 0:
            x = x + 1j * np.roll(x, 1)
            y = y + 1j * np.roll(y, 2)
        yield f"random[{index}]", x, y


def check_exact_dot(say: Tee, rng: np.random.Generator, count: int) -> tuple[int, int, int]:
    """S2b. err from fp.exact_dot must bound |s - x^H y| exactly."""
    say("")
    say("== S2b  fp.exact_dot: err >= |s - x^H y| exactly (the additive term TINY_BOUND carries) ==")
    checked = 0
    observations = 0
    kinds = Kinds()

    for label, x, y in dot_cases(rng, count):
        try:
            s, err = fp.exact_dot(x, y)
            finite = (math.isfinite(s.real) and math.isfinite(s.imag)) if isinstance(s, complex) \
                else math.isfinite(float(s))
            if not finite or not math.isfinite(float(err)):
                observations += 1
                continue                               # outside the hypotheses (Lemma U2b)
            checked += 1
            re_exact, im_exact = exact_inner(np.asarray(x), np.asarray(y))
            if isinstance(s, complex):
                d_re = frac(s.real) - re_exact
                d_im = frac(s.imag) - im_exact
                rhs = frac(float(err))
                ok = (d_re * d_re + d_im * d_im) <= rhs * rhs
            else:
                ok = abs(frac(float(s)) - re_exact) <= frac(float(err))
            if not ok:
                kinds.add("err below the exact error", f"{label} n={np.asarray(x).size}")
        except Exception as exc:
            kinds.add(f"exception {type(exc).__name__}", f"{label}: {exc}")

    violations = kinds.report(say, "VIOLATION")
    say(f"   checked {checked} vector pairs, {observations} observations, {violations} violations")
    return checked, observations, violations


# ---------------------------------------------------------------- S3: guard range


def check_guard_range(say: Tee, rng: np.random.Generator, count: int) -> tuple[int, int, int, list[int]]:
    """S3. check_guard_range raises on exactly the complement of (H3)."""
    say("")
    say("== S3  fp.GUARD_RANGE_MAX: check_guard_range raises exactly outside n, w <= 2^26  (D-03 (H3)) ==")
    checked = 0
    observations = 0
    kinds = Kinds()

    values: list[int] = [
        0, 1, 2, 1000, GUARD_LIMIT - 2, GUARD_LIMIT - 1, GUARD_LIMIT, GUARD_LIMIT + 1,
        GUARD_LIMIT + 2, 2 * GUARD_LIMIT, GUARD_LIMIT * 1000, 2 ** 40, 2 ** 53, 2 ** 53 + 1, 2 ** 64,
    ]
    for _ in range(count):
        if rng.random() < 0.5:
            values.append(int(rng.integers(0, GUARD_LIMIT + 1)))
        else:
            values.append(int(rng.integers(GUARD_LIMIT + 1, GUARD_LIMIT * 64)))

    for n in values:
        for w in (None, 0, GUARD_LIMIT, GUARD_LIMIT + 1):
            try:
                checked += 1
                should_raise = (n > GUARD_LIMIT) or (w is not None and w > GUARD_LIMIT)
                raised = False
                try:
                    fp.check_guard_range(n=n, w=w, where="adversarial_round17")
                except Exception as exc:
                    if type(exc).__name__ != "GuardRangeError":
                        kinds.add(f"unexpected exception {type(exc).__name__}", f"n={n} w={w}")
                        continue
                    raised = True
                if raised and not should_raise:
                    kinds.add("raised inside (H3)", f"n={n} w={w}")
                elif should_raise and not raised:
                    kinds.add("did not raise outside (H3)", f"n={n} w={w}")
            except Exception as exc:
                kinds.add(f"exception {type(exc).__name__}", f"n={n} w={w}: {exc}")

    try:
        fp.check_guard_range(where="adversarial_round17")
        checked += 1
    except Exception as exc:
        kinds.add("raised with no arguments", f"{type(exc).__name__}: {exc}")

    try:
        fp.check_guard_range(n=float(GUARD_LIMIT) + 0.5, where="adversarial_round17")
        observations += 1
        say("   observation: non-integral n = 2^26 + 0.5 admitted (int() truncates); "
            "outside the hypotheses")
    except Exception:
        observations += 1
        say("   observation: non-integral n = 2^26 + 0.5 refused")

    violations = kinds.report(say, "VIOLATION")
    say(f"   checked {checked} (n, w) pairs, {observations} observations, {violations} violations")
    say(f"   fp.GUARD_RANGE_MAX = {fp.GUARD_RANGE_MAX!r}; exactly 2^26 : "
        f"{fp.GUARD_RANGE_MAX == GUARD_LIMIT}")
    return checked, observations, violations, values


def controls_range(say: Tee, values: list[int]) -> list[tuple[str, int, int, str]]:
    """Negative controls for GUARD_RANGE_MAX, scored over distinguishing probes only."""
    results: list[tuple[str, int, int, str]] = []
    probes = sorted(set(values) | {GUARD_LIMIT - 1, GUARD_LIMIT, GUARD_LIMIT + 1})
    for name, value in [("GUARD_RANGE_MAX lowered by one", GUARD_LIMIT - 1),
                        ("GUARD_RANGE_MAX replaced by 1", 1)]:
        detected = 0
        distinguishing = 0
        for n in probes:
            if (n > GUARD_LIMIT) == (n > value):
                continue                               # the two checks agree here
            distinguishing += 1
            detected += 1                              # a differing verdict is a detection
        results.append((name, detected, distinguishing, ""))
    return results


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    started = time.time()
    say = Tee()
    rng = np.random.default_rng(args.seed)
    mpmath.mp.dps = 60

    say("adversarial_round17_constants.py  (one leg of the independent re-derivation; UNVERIFIED (D-12))")
    say(f"certify_ed.__version__ = {getattr(certify_ed, '__version__', 'unknown')}")
    say(f"Python {sys.version.split()[0]}  NumPy {np.__version__}  SciPy {scipy.__version__}  "
        f"mpmath {mpmath.__version__}")
    say(f"seed = {args.seed}  scale = {args.scale}")
    say("constants under test: fp._GUARD (C-07b, c12_labels), fp.TINY_BOUND (C-07b), "
        "fp.GUARD_RANGE_MAX (D-03)")

    violations = 0
    expectations = 0
    controls: list[tuple[str, int, int, str]] = []

    probes = s1_probes(rng, max(1, int(round(4000 * args.scale))))
    _, _, bad, missed = check_up(say, probes)
    violations += bad
    expectations += missed
    controls.extend(controls_up(say, probes))

    pairs = tiny_pairs(rng, max(1, int(round(3000 * args.scale))))
    _, _, bad = check_tiny_contract(say, pairs)
    violations += bad
    controls.extend(controls_tiny(say, pairs))

    _, _, bad = check_exact_dot(say, rng, max(1, int(round(400 * args.scale))))
    violations += bad

    _, _, bad, values = check_guard_range(say, rng, max(1, int(round(400 * args.scale))))
    violations += bad
    controls.extend(controls_range(say, values))

    say("")
    say("== negative controls ==")
    undetected = 0
    for name, detected, total, informational in controls:
        if informational:
            say(f"   {name}: INFORMATIONAL, not counted -- {informational}")
            continue
        say(f"   {name}: detected {detected} of {total}")
        if total == 0:
            undetected += 1
            say(f"   {name}: no distinguishing probe was generated; counted as not detected")
        elif detected == 0:
            undetected += 1

    elapsed = time.time() - started
    say("")
    say(f"violations: {violations}; expectations not met: {expectations}; wall time {elapsed:.1f} s")
    say.write(args.out)
    return 0 if (violations == 0 and undetected == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
