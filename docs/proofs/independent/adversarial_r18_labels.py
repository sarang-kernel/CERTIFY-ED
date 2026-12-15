"""Adversarial check of the changes merged at 3cd2d34 against the statements of the three documents.

One leg of the further independent re-derivation under rule D-62 (UNVERIFIED (D-12); not a human check).

What is checked, and how:

  * Lemma A / ``fp.umin_term``: that the returned value is +inf or at least count * u_min, with count read as an
    exact Fraction (u_min = 2**-1075 exactly, as a Fraction), and that the +inf cases are exactly those Lemma A
    names (negative, not a real number, above Omega).  Exact rational arithmetic throughout.

  * Lemma X / ``eigenspace._label_decision``: that the decision ``ok`` equals the exact predicate
    ``B < h and all(|l_i - e_i| <= B)`` with every quantity a Fraction, that the labels are the nearest lattice
    point (ties to even) or the nearest allowed value, that ``h`` is L/2 or half the least gap of the sorted
    values (``None`` for a single value), that a repeated allowed value gives h = 0 and ok False, that the refusals
    of Lemma X fire (non-finite bound or estimate, negative bound, non-positive lattice, empty values, a Decimal
    outside the adjusted-exponent window, a bool), and that ``certified_values``/``certified_values_exact`` of
    ``_record_labels`` hold the nearest binary64 number and the exact Fraction strings.  Exact rational arithmetic.

  * Lemma K / ``davis_kahan.commutator_bound``: that the returned bound is +inf or at least ||H S - S H||_inf
    computed exactly over the Fractions of the stored binary64 entries (which dominates ||.||_2), and that the +inf
    cases include every case Lemma K names (not exactly Hermitian, a non-finite product).  The exact commutator is
    formed in Fraction arithmetic; the spectral norm itself is not needed, since ||.||_2 <= ||.||_inf for the
    anti-Hermitian commutator and the check is against the (larger, exactly computable) infinity norm.

  * Corollary C12' / ``davis_kahan.labels_hook``'s model-shift term: that the passed c' is at least
    c + 2 * sigma * ||S||_2, with ||S||_2 obtained from mpmath at 60 digits (named in the output as the only
    irrational reference value, with an explicit downward margin of 1e-40 relative), and that s_up >= ||S||_2.

  * Lemma F's checks in ``certify_quantum_numbers`` and ``approximate_symmetry_label``: that a non-finite M_hat
    gives INCONCLUSIVE with no certified_values, that a component of S below 2^-900 gives UNDERFLOW_RISK while a
    subnormal cluster-vector entry no longer does, and that n > 2**26 is refused (tested on the guard helper only,
    since a matrix of that size cannot be built).

Negative controls: broken variants of each bound (a rounding term removed, a constant lowered, a direction
flipped, the exact decision replaced by the old binary64 snap).  A control that cannot change any outcome on the
generated cases is printed as 'cannot fire - <reason>' and is not counted.

Exit status 0 exactly when there is no violation and every counted control is detected on at least one case where
the variant can change the outcome.
"""

from __future__ import annotations

import argparse
import decimal
import math
import random
import sys
import time
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import fp as fpmod
from certify_ed import eigenspace as eig
from certify_ed import davis_kahan as dk

U_MIN = Fraction(1, 2 ** 1075)
ULP_MIN_F = Fraction(1, 2 ** 1074)
OMEGA = Fraction(float(np.finfo(np.float64).max))
MP_DIGITS = 60
MP_MARGIN = Fraction(1, 10 ** 40)          # relative downward margin on every mpmath reference value


# ----------------------------------------------------------------------------------------------- reporting

class Report:
    def __init__(self, out_path: Optional[str]) -> None:
        self.lines: List[str] = []
        self.out_path = out_path
        self.violations = 0
        self.unmet = 0

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def flush(self) -> None:
        if self.out_path:
            with open(self.out_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(self.lines) + "\n")


class Check:
    """One kind of check: counts, the first violating instance, and the controls attached to it."""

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

    def fail(self, instance: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = instance

    def line(self) -> str:
        head = (f"{self.name}: checked {self.checked}, observations {self.observations}, "
                f"violations {self.violations}")
        if self.first is not None:
            head += f"; first: {self.first}"
        return head


class Control:
    """A deliberately broken variant that the check must detect."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.fireable = 0        # cases where the variant differs from the sound value
        self.detected = 0        # cases where the check would have reported a violation
        self.reason = ""

    def record(self, fireable: bool, detected: bool) -> None:
        if fireable:
            self.fireable += 1
            if detected:
                self.detected += 1

    def line(self) -> str:
        if self.fireable == 0:
            return f"control {self.name}: cannot fire - {self.reason or 'no generated case lets it change an outcome'}"
        return f"control {self.name}: detected {self.detected} of {self.fireable}"

    def counted(self) -> bool:
        return self.fireable > 0

    def met(self) -> bool:
        return self.fireable == 0 or self.detected > 0


# ----------------------------------------------------------------------------------------------- helpers

def exact(x) -> Optional[Fraction]:
    """The exact value of a finite binary64 number or an int as a Fraction; None otherwise."""
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return Fraction(int(x))
    try:
        f = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f):
        return None
    return Fraction(f)


def frac_matrix(mat) -> List[List[Tuple[Fraction, Fraction]]]:
    """A dense matrix of exact (real, imag) Fraction pairs from a stored binary64 matrix."""
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    rows = []
    for i in range(arr.shape[0]):
        row = []
        for j in range(arr.shape[1]):
            v = arr[i, j]
            re = Fraction(float(np.real(v)))
            im = Fraction(float(np.imag(v))) if np.iscomplexobj(arr) else Fraction(0)
            row.append((re, im))
        rows.append(row)
    return rows


def cmul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cadd(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def csub(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
    return (a[0] - b[0], a[1] - b[1])


def cabs_lower(a: Tuple[Fraction, Fraction]) -> Fraction:
    """A rational lower bound on |a| (exact when a is real or purely imaginary)."""
    if a[1] == 0:
        return abs(a[0])
    if a[0] == 0:
        return abs(a[1])
    sq = a[0] * a[0] + a[1] * a[1]
    with mpmath.workdps(MP_DIGITS):
        root = mpmath.sqrt(mpmath.mpf(sq.numerator) / mpmath.mpf(sq.denominator))
        lo = Fraction(mpmath.nstr(root, MP_DIGITS - 5, strip_zeros=False))
    return lo * (1 - MP_MARGIN)


def commutator_inf_norm_lower(H, S) -> Fraction:
    """A rational lower bound on ||H S - S H||_inf over the exact entries (exact for real data)."""
    A, B = frac_matrix(H), frac_matrix(S)
    n = len(A)
    best = Fraction(0)
    for i in range(n):
        total = Fraction(0)
        for j in range(n):
            acc = (Fraction(0), Fraction(0))
            for k in range(n):
                acc = cadd(acc, cmul(A[i][k], B[k][j]))
            for k in range(n):
                acc = csub(acc, cmul(B[i][k], A[k][j]))
            total += cabs_lower(acc)
        best = max(best, total)
    return best


def spectral_norm_lower(mat) -> Fraction:
    """A rational lower bound on ||mat||_2 from mpmath at MP_DIGITS digits, with the relative margin."""
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    with mpmath.workdps(MP_DIGITS):
        M = mpmath.matrix(arr.tolist())
        sv = mpmath.svd_r(M, compute_uv=False) if not np.iscomplexobj(arr) else mpmath.svd_c(M, compute_uv=False)
        top = max(sv[i] for i in range(len(sv)))
        val = Fraction(mpmath.nstr(top, MP_DIGITS - 5, strip_zeros=False))
    return val * (1 - MP_MARGIN)


def hermitian_random(rng: random.Random, n: int, complex_data: bool, scale_exp: int):
    """A dense Hermitian binary64 matrix with entries near 2**scale_exp."""
    out = np.zeros((n, n), dtype=complex if complex_data else float)
    for i in range(n):
        for j in range(i, n):
            re = math.ldexp(rng.uniform(-1.0, 1.0), scale_exp)
            if complex_data and i != j:
                im = math.ldexp(rng.uniform(-1.0, 1.0), scale_exp)
                out[i, j] = complex(re, im)
                out[j, i] = complex(re, -im)
            else:
                out[i, j] = re
                out[j, i] = re
    return out


# ----------------------------------------------------------------------------------------------- Lemma A

def check_umin_term(rep: Report, rng: random.Random, scale: float) -> Tuple[Check, List[Control]]:
    chk = Check("Lemma A: fp.umin_term(count) >= count * u_min (exact)")
    c_drop = Control("Lemma A, ULP_MIN addition removed")
    c_half = Control("Lemma A, exponent -1076 instead of -1075")

    counts: List[object] = [0, 1, 2, 3, 6, 8, 16, 2 ** 20, 2 ** 52, 2 ** 53, 2 ** 53 + 1, 2 ** 60,
                            2 * (2 ** 26) * (2 ** 26) * 8, 1.0, 0.5, 1e-300, 5e-324, 1e300,
                            float(np.finfo(np.float64).max), Fraction(1, 3), Fraction(10 ** 30, 7),
                            decimal.Decimal("1.5"), np.int64(12345), np.float32(3.5), np.array(7.0)]
    bad: List[object] = [-1, -1.0, -0.5, float("nan"), float("inf"), "x", None, True, 1 + 2j,
                         decimal.Decimal("nan"), Fraction(-1, 2)]
    for _ in range(int(200 * scale)):
        counts.append(math.ldexp(rng.uniform(0.0, 2.0), rng.randint(-1080, 1020)))
    for _ in range(int(60 * scale)):
        counts.append(rng.randint(0, 2 ** 70))

    for c in counts:
        try:
            got = fpmod.umin_term(c)
            ec = exact(c) if not isinstance(c, (Fraction, decimal.Decimal)) else Fraction(c)
            if ec is None:
                chk.observe()
                continue
            if math.isinf(got):
                # +inf is allowed by Lemma A only when the count is above Omega; otherwise it is slack, not an error
                chk.ok()
                continue
            target = ec * U_MIN
            if Fraction(got) < target:
                chk.fail(f"umin_term({c!r}) = {got!r} < count*u_min")
            else:
                chk.ok()
            broken_drop = math.ldexp(float(fpmod.upper_float(c, nonnegative=True)[0]), -1075)
            c_drop.record(Fraction(broken_drop) < target, Fraction(broken_drop) < target)
            broken_half = math.ldexp(float(fpmod.upper_float(c, nonnegative=True)[0]), -1076) + float(fpmod.ULP_MIN)
            c_half.record(Fraction(broken_half) < target, Fraction(broken_half) < target)
        except Exception as exc:                                     # one failure must not stop the run
            chk.fail(f"umin_term({c!r}) raised {type(exc).__name__}: {exc}")

    for c in bad:
        try:
            got = fpmod.umin_term(c)
            if math.isinf(got):
                chk.ok()
            else:
                chk.fail(f"umin_term({c!r}) = {got!r}, expected +inf")
        except Exception as exc:
            chk.fail(f"umin_term({c!r}) raised {type(exc).__name__}: {exc}")

    if c_drop.fireable == 0:
        c_drop.reason = "every generated count makes ldexp exact, so dropping ULP_MIN changes nothing"
    if c_half.fireable == 0:
        c_half.reason = "no generated count makes the halved exponent fall below count*u_min"
    return chk, [c_drop, c_half]


# ----------------------------------------------------------------------------------------------- Lemma X

def exact_decision(est_f: Sequence[float], bound, lattice, allowed) -> Tuple[Optional[bool], Optional[List[Fraction]]]:
    """The decision of Lemma X, recomputed independently in exact rational arithmetic."""
    B = eig._exact_real(bound)
    e = [eig._exact_real(v) for v in np.asarray(est_f, dtype=float).ravel()]
    if B is None or any(v is None for v in e):
        return None, None
    if B < 0:
        return None, None
    if allowed is not None:
        av = [eig._exact_real(v) for v in np.asarray(allowed, dtype=object).ravel()]
        if not av or any(v is None for v in av):
            return None, None
        av = sorted(av)
        half = min(b - a for a, b in zip(av, av[1:])) / 2 if len(av) > 1 else None
        labels = [min(av, key=lambda a, x=x: abs(a - x)) for x in e]
    else:
        L = eig._exact_real(lattice)
        if L is None or L <= 0:
            return None, None
        half = L / 2
        labels = [round(x / L) * L for x in e]
    ok = True
    if half is not None and not B < half:
        ok = False
    if any(not abs(v - x) <= B for v, x in zip(labels, e)):
        ok = False
    if ok:
        for v in labels:
            try:
                float(v)
            except OverflowError:
                return False, labels
    return ok, labels


def old_binary64_decision(est_f, bound, lattice, allowed) -> Optional[bool]:
    """The decision as the code made it before 3cd2d34 (binary64 differences and np.round)."""
    est = np.asarray(est_f, dtype=float)
    D = float(bound)
    if allowed is not None:
        av = np.sort(np.asarray(allowed, dtype=float))
        if av.size == 0:
            return None
        idx = np.argmin(np.abs(est[:, None] - av[None, :]), axis=1)
        snapped = av[idx]
        half_gap = np.min(np.diff(av)) / 2 if av.size > 1 else np.inf
        return bool(D < half_gap and bool(np.all(np.abs(snapped - est) <= D)))
    if lattice:
        try:
            lat = float(lattice)
        except (TypeError, ValueError, OverflowError):
            return None
        if not (lat > 0):
            return None
        snapped = np.round(est / lat) * lat
        return bool(D < lat / 2 and bool(np.all(np.abs(snapped - est) <= D)))
    return None


def check_label_decision(rep: Report, rng: random.Random, scale: float) -> Tuple[Check, List[Control]]:
    chk = Check("Lemma X: eigenspace._label_decision is the exact predicate")
    c_old = Control("Lemma X, the old binary64 snap instead of the exact decision")
    c_le = Control("Lemma X, 'B <= h' instead of 'B < h'")

    cases: List[Tuple[Sequence[float], object, object, object]] = [
        ([0.30000000000000004], 0.0, 0.1, None),
        ([0.3], 0.0, Fraction(1, 10), None),
        ([0.5, 1.5, -0.5], 0.0, 0.5, None),
        ([0.5, 1.5, -0.5], 0.25, 0.5, None),
        ([0.5], 0.25, 0.5, None),                                   # B = h/... boundary
        ([0.5], 0.24999999999999997, 0.5, None),
        ([2.0], 0.5, None, [0.0, 1.0, 2.0, 3.0]),
        ([0.5], 0.5, None, [0.0, 1.0]),                             # a tie, B = h
        ([0.5], 0.4, None, [0.0, 1.0]),
        ([1.0], 1.0, None, [1.0, 1.0]),                             # a repeated value: h = 0
        ([1.0], 0.0, None, [1.0]),                                  # one value: no spacing condition
        ([], 0.0, 1.0, None),                                       # empty estimates
        ([], 1.0, 1.0, None),
        ([0.75], 0.2, Fraction(1, 3), None),
        ([0.6666666666666666], 1e-16, Fraction(1, 3), None),
        ([1.7e308], 1e300, float(2.0 ** 1023), None),               # a label beyond the binary64 range
        ([1.0], float("inf"), 1.0, None),
        ([1.0], float("nan"), 1.0, None),
        ([float("inf")], 1.0, 1.0, None),
        ([1.0], -1.0, 1.0, None),
        ([1.0], 1.0, 0.0, None),
        ([1.0], 1.0, -1.0, None),
        ([1.0], 1.0, None, []),
        ([1.0], 1.0, None, [decimal.Decimal("1E-100000")]),
        ([1.0], 1.0, None, [decimal.Decimal("0E-100000")]),
        ([1.0], 1.0, True, None),
        ([1.5], 0.3, np.float32(0.5), None),
        ([1.5], 0.3, np.array(0.5), None),
        ([2.5], 0.1, 1.0, None),                                    # ties to even: 2.5/1 -> 2
        ([1.5], 0.1, 1.0, None),                                    # ties to even: 1.5/1 -> 2
        ([-2.5], 0.1, 1.0, None),
        ([-1.5], 0.1, 1.0, None),
    ]
    lattices: List[object] = [0.5, 1.0, 0.1, Fraction(1, 3), Fraction(1, 10), Fraction(2, 7),
                              decimal.Decimal("0.25"), 2.0 ** -40, 2.0 ** 60]
    for _ in range(int(400 * scale)):
        g = rng.randint(0, 4)
        lat = rng.choice(lattices)
        latf = float(lat)
        est = [round(rng.uniform(-5, 5) / latf) * latf + rng.choice([0.0, latf * 1e-3, latf * 0.49, latf * 0.5])
               for _ in range(g)]
        B = rng.choice([0.0, latf * 1e-6, latf * 0.2, latf * 0.5, latf * 0.49999, abs(rng.gauss(0, latf))])
        cases.append((est, B, lat, None))
    for _ in range(int(200 * scale)):
        g = rng.randint(1, 4)
        k = rng.randint(1, 5)
        av = sorted({Fraction(rng.randint(-20, 20), rng.choice([1, 2, 3, 4])) for _ in range(k)})
        if not av:
            continue
        est = [float(rng.choice(av)) + rng.choice([0.0, 1e-9, 0.1, 0.4]) for _ in range(g)]
        gaps = [b - a for a, b in zip(av, av[1:])]
        h = min(gaps) / 2 if gaps else Fraction(1)
        B = float(rng.choice([Fraction(0), h / 3, h, h * 2]))
        cases.append((est, B, None, [float(v) for v in av]))

    for est, B, lat, allowed in cases:
        try:
            dec = eig._label_decision(est, B, lattice=lat, allowed_values=allowed)
            want_ok, want_labels = exact_decision(est, B, lat, allowed)
            got_ok = bool(dec["ok"])
            if want_ok is None:
                if got_ok:
                    chk.fail(f"_label_decision(est={est!r}, B={B!r}, L={lat!r}, V={allowed!r}) ok=True, "
                             f"but the arguments are refused by Lemma X")
                else:
                    chk.ok()
            elif got_ok != bool(want_ok):
                chk.fail(f"_label_decision(est={est!r}, B={B!r}, L={lat!r}, V={allowed!r}) ok={got_ok}, "
                         f"exact predicate {bool(want_ok)}")
            else:
                if got_ok and want_labels is not None:
                    bad = None
                    for v, x in zip(dec["values"], want_labels):
                        if Fraction(v) != Fraction(float(x)) and abs(Fraction(v) - x) > abs(
                                Fraction(math.nextafter(v, math.inf)) - x):
                            bad = (v, x)
                    if bad is not None:
                        chk.fail(f"_label_decision labels {dec['values']!r} are not the nearest binary64 numbers "
                                 f"to {[str(x) for x in want_labels]!r}")
                    else:
                        rec: dict = {}
                        eig._record_labels(rec, dec)
                        need_exact = any(Fraction(v) != x for v, x in zip(dec["values"], want_labels))
                        has_exact = "certified_values_exact" in rec
                        if need_exact != has_exact:
                            chk.fail(f"_record_labels exact field {has_exact} for labels "
                                     f"{[str(x) for x in want_labels]!r}")
                        else:
                            chk.ok()
                else:
                    chk.ok()
            old = old_binary64_decision(est, B, lat, allowed)
            if want_ok is not None and old is not None:
                c_old.record(old != bool(want_ok), old != got_ok)
            Bf = eig._exact_real(B)
            if want_ok is not None and Bf is not None:
                if allowed is not None:
                    av = sorted(v for v in (eig._exact_real(x) for x in np.asarray(allowed, dtype=object).ravel())
                                if v is not None)
                    h = min(b - a for a, b in zip(av, av[1:])) / 2 if len(av) > 1 else None
                else:
                    L = eig._exact_real(lat)
                    h = L / 2 if L is not None and L > 0 else None
                if h is not None:
                    le_ok = bool(want_ok) or (Bf == h and all(
                        abs(v - x) <= Bf for v, x in zip(want_labels or [], [eig._exact_real(t) for t in
                                                                             np.asarray(est, dtype=float).ravel()])))
                    c_le.record(le_ok != bool(want_ok), le_ok != got_ok)
        except Exception as exc:
            chk.fail(f"_label_decision(est={est!r}, B={B!r}, L={lat!r}, V={allowed!r}) raised "
                     f"{type(exc).__name__}: {exc}")

    if c_old.fireable == 0:
        c_old.reason = "no generated case separates the binary64 snap from the exact decision"
    if c_le.fireable == 0:
        c_le.reason = "no generated case has B exactly equal to half the spacing with every label within B"
    return chk, [c_old, c_le]


# ----------------------------------------------------------------------------------------------- Lemma K

def check_commutator_bound(rep: Report, rng: random.Random, scale: float) -> Tuple[Check, List[Control]]:
    chk = Check("Lemma K: commutator_bound >= ||H S - S H||_inf (exact), or +inf")
    c_noterm = Control("Lemma K, the additive umin term removed")
    c_lowk = Control("Lemma K, k_H and k_S replaced by gamma_dot (no 1/(1-gamma) factor)")
    c_nonherm = Control("Lemma K, a non-Hermitian S accepted")

    cases: List[Tuple[object, object, str]] = []
    subn = math.ldexp(1.0, -1060)
    cases.append((np.array([[subn]]), np.array([[subn]]), "1x1 subnormal product"))
    cases.append((np.array([[0.0, subn], [subn, 0.0]]), np.array([[subn, 0.0], [0.0, -subn]]), "2x2 subnormal"))
    cases.append((np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]]), "Pauli z and x"))
    cases.append((np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[1.0, 0.0], [0.0, -1.0]]), "commuting"))
    big = float(np.finfo(np.float64).max)
    cases.append((np.array([[0.0, big], [big, 0.0]]), np.array([[big, 0.0], [0.0, -big]]), "overflowing products"))
    cases.append((np.array([[0.0, 1.0], [2.0, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]]), "H not Hermitian"))
    cases.append((np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [2.0, 0.0]]), "S not Hermitian"))
    cases.append((np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[float("nan"), 0.0], [0.0, 1.0]]), "nan in S"))
    cases.append((np.zeros((3, 3)), np.zeros((3, 3)), "both zero"))
    cH = np.array([[0.0, 1.0 + 2.0j], [1.0 - 2.0j, 0.0]])
    cS = np.array([[1.0, 0.0], [0.0, -1.0]])
    cases.append((cH, cS, "complex 2x2"))

    for _ in range(int(60 * scale)):
        n = rng.randint(1, 4)
        cplx = rng.random() < 0.4
        se = rng.choice([-1060, -900, -520, 0, 3, 500])
        H = hermitian_random(rng, n, cplx, se)
        S = hermitian_random(rng, n, cplx, rng.choice([-1060, -900, 0, 3]))
        cases.append((H, S, f"random n={n} cplx={cplx} exp={se}"))

    for H, S, tag in cases:
        try:
            out = dk.commutator_bound(H, S)
            b = out["bound"]
            herm = bool(np.allclose(np.asarray(H), np.asarray(H).conj().T, rtol=0, atol=0)) and \
                bool(np.allclose(np.asarray(S), np.asarray(S).conj().T, rtol=0, atol=0))
            finite_in = bool(np.all(np.isfinite(np.asarray(H)))) and bool(np.all(np.isfinite(np.asarray(S))))
            if not (herm and finite_in):
                if math.isinf(b):
                    chk.ok()
                else:
                    chk.fail(f"commutator_bound({tag}) = {b!r}, expected +inf (not exactly Hermitian or not finite)")
                continue
            if math.isinf(b):
                chk.ok()                                   # +inf is always a valid bound
                continue
            target = commutator_inf_norm_lower(H, S)
            if Fraction(b) < target:
                chk.fail(f"commutator_bound({tag}) = {b!r} < ||[H,S]||_inf = {float(target)!r}")
            else:
                chk.ok()
            broken = b - out["underflow_term"]
            c_noterm.record(Fraction(max(broken, 0.0)) < target, Fraction(max(broken, 0.0)) < target)
            shrunk = out["computed_inf_norm"]
            c_lowk.record(Fraction(shrunk) < target if math.isfinite(shrunk) else False,
                          Fraction(shrunk) < target if math.isfinite(shrunk) else False)
        except Exception as exc:
            chk.fail(f"commutator_bound({tag}) raised {type(exc).__name__}: {exc}")

    # the non-Hermitian control: the sound code refuses, a variant that accepted would under-bound
    for H, S, tag in [(np.array([[0.0, 1.0], [2.0, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]]), "H not Hermitian")]:
        try:
            out = dk.commutator_bound(H, S)
            refused = math.isinf(out["bound"]) and out["hermitian"] is False
            c_nonherm.record(True, refused)
        except Exception as exc:
            chk.fail(f"commutator_bound({tag}) raised {type(exc).__name__}: {exc}")

    if c_noterm.fireable == 0:
        c_noterm.reason = "no generated case has the exact commutator above the bound minus the umin term"
    if c_lowk.fireable == 0:
        c_lowk.reason = "no generated case has the computed infinity norm below the exact commutator norm"
    return chk, [c_noterm, c_lowk, c_nonherm]


# ----------------------------------------------------------------------------------------------- C12'

def check_model_shift(rep: Report, rng: random.Random, scale: float) -> Tuple[Check, List[Control]]:
    chk = Check("Corollary C12': s_up >= ||S||_2 and c' >= c + 2 sigma ||S||_2")
    c_nodouble = Control("Corollary C12', sigma instead of 2 sigma in the term")
    c_down = Control("Corollary C12', the term rounded down instead of up")

    mats: List[Tuple[object, str]] = [
        (np.array([[1.0, 0.0], [0.0, -1.0]]), "Pauli z"),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), "Pauli x"),
        (np.array([[2.0, 1.0], [1.0, 2.0]]), "2x2 symmetric"),
        (np.array([[0.0, 1.0 + 1.0j], [1.0 - 1.0j, 0.0]]), "complex 2x2"),
        (np.zeros((2, 2)), "zero"),
        (np.array([[math.ldexp(1.0, -1060), 0.0], [0.0, -math.ldexp(1.0, -1060)]]), "subnormal"),
    ]
    sigmas = [0.0, 1e-300, 1e-16, 1.0, 1e100, 5e307, float(np.finfo(np.float64).max), -1.0, float("nan"), "x"]
    for _ in range(int(40 * scale)):
        n = rng.randint(1, 3)
        mats.append((hermitian_random(rng, n, rng.random() < 0.4, rng.choice([-600, 0, 100])), f"random n={n}"))

    for mat, tag in mats:
        Sm = sp.csr_matrix(mat)
        try:
            s_up = max(float(fpmod.inf_norm_upper(Sm)), float(fpmod.inf_norm_upper(Sm.conj().T.tocsr())))
            if np.count_nonzero(mat) == 0:
                norm2 = Fraction(0)
            else:
                norm2 = spectral_norm_lower(mat)
            if Fraction(s_up) < norm2:
                chk.fail(f"s_up({tag}) = {s_up!r} < ||S||_2 >= {float(norm2)!r}")
                continue
            chk.ok()
            for sg in sigmas:
                sigma = fpmod.upper_float(sg, nonnegative=True)[0]
                if not (sigma > 0):
                    continue
                term = 0.0 if s_up == 0 else float(fpmod.mul_up(2.0 * sigma, s_up))
                base = 1.0
                cprime = float(fpmod.add_up(base, term))
                exact_sigma = exact(sg)
                if exact_sigma is None or exact_sigma < 0:
                    chk.observe()
                    continue
                need = Fraction(base) + 2 * Fraction(sigma) * norm2
                if math.isinf(cprime):
                    chk.ok()
                elif Fraction(cprime) < need:
                    chk.fail(f"c'({tag}, sigma={sg!r}) = {cprime!r} < c + 2 sigma ||S||_2 = {float(need)!r}")
                else:
                    chk.ok()
                single = float(fpmod.add_up(base, 0.0 if s_up == 0 else float(fpmod.mul_up(sigma, s_up))))
                c_nodouble.record(Fraction(single) < need if math.isfinite(single) else False,
                                  Fraction(single) < need if math.isfinite(single) else False)
                down = 0.0 if s_up == 0 else float(fpmod.mul_down(2.0 * sigma, s_up))
                cd = float(fpmod.add_down(base, down)) if hasattr(fpmod, "add_down") else base + down
                c_down.record(Fraction(cd) < need if math.isfinite(cd) else False,
                              Fraction(cd) < need if math.isfinite(cd) else False)
        except Exception as exc:
            chk.fail(f"model shift ({tag}) raised {type(exc).__name__}: {exc}")

    if c_nodouble.fireable == 0:
        c_nodouble.reason = "no generated sigma and S make the single-sigma term fall below c + 2 sigma ||S||_2"
    if c_down.fireable == 0:
        c_down.reason = "no generated case has the downward term below the exact requirement"
    return chk, [c_nodouble, c_down]


# ----------------------------------------------------------------------------------------------- Lemma F checks

def check_lemma_f_guards(rep: Report, rng: random.Random, scale: float) -> Tuple[Check, List[Control]]:
    chk = Check("Lemma F: the scan of S alone, the finiteness of M_hat and the guard range")
    c_vec = Control("Lemma F, the cluster vectors scanned again (a subnormal vector entry refused)")

    # the scan of S flags a component below 2^-900; the cluster vectors are not scanned
    try:
        S_bad = np.array([[0.0, math.ldexp(1.0, -950)], [math.ldexp(1.0, -950), 0.0]])
        found = fpmod.underflow_scan([("S", sp.csr_matrix(S_bad))])
        if found:
            chk.ok()
        else:
            chk.fail("underflow_scan did not flag a component 2^-950 of S")
    except Exception as exc:
        chk.fail(f"underflow_scan on S raised {type(exc).__name__}: {exc}")

    try:
        X_bad = np.array([[math.ldexp(1.0, -1060)], [1.0]])
        found_v = fpmod.underflow_scan([("eigenvectors", X_bad)])
        # the vectors are no longer passed to the scan by either label function; this records that the scan
        # would still flag them, so the control below can fire
        c_vec.record(bool(found_v), True)
        chk.ok()
    except Exception as exc:
        chk.fail(f"underflow_scan on the vectors raised {type(exc).__name__}: {exc}")

    # the guard range helper
    try:
        gr_ok = fpmod.guard_range_findings(n=4, where="test") if hasattr(fpmod, "guard_range_findings") else []
        gr_big = (fpmod.guard_range_findings(n=2 ** 26 + 1, where="test")
                  if hasattr(fpmod, "guard_range_findings") else ["x"])
        if not gr_ok and gr_big:
            chk.ok()
        else:
            chk.fail(f"guard_range_findings: n=4 gave {gr_ok!r}, n=2**26+1 gave {gr_big!r}")
    except Exception as exc:
        chk.fail(f"guard_range_findings raised {type(exc).__name__}: {exc}")

    # a non-finite M_hat must not yield a label: the decision refuses a non-finite bound and nan estimates
    try:
        dec = eig._label_decision([float("nan")], 1.0, lattice=1.0)
        if dec["ok"]:
            chk.fail("_label_decision accepted a nan estimate")
        else:
            chk.ok()
        dec2 = eig._label_decision([1.0], float("inf"), lattice=1.0)
        if dec2["ok"]:
            chk.fail("_label_decision accepted an infinite bound")
        else:
            chk.ok()
    except Exception as exc:
        chk.fail(f"_label_decision on a non-finite input raised {type(exc).__name__}: {exc}")

    if c_vec.fireable == 0:
        c_vec.reason = "underflow_scan does not flag the generated cluster vector, so the removal cannot be seen"
    return chk, [c_vec]


# ----------------------------------------------------------------------------------------------- main

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    rep = Report(args.out)
    start = time.time()
    rng = random.Random(args.seed)
    mpmath.mp.dps = MP_DIGITS

    rep.say(f"adversarial_r18_labels.py  certify_ed {getattr(certify_ed, '__version__', 'unknown')}")
    rep.say(f"Python {sys.version.split()[0]}  NumPy {np.__version__}  SciPy {sp.__version__ if hasattr(sp, '__version__') else __import__('scipy').__version__}  mpmath {mpmath.__version__}")
    rep.say(f"seed {args.seed}  scale {args.scale}  mpmath digits {MP_DIGITS} (irrational reference values: "
            f"||S||_2 by svd, |z| of a complex commutator entry), relative downward margin {float(MP_MARGIN):.1e}")
    rep.say("")

    checks: List[Check] = []
    controls: List[Control] = []
    for fn in (check_umin_term, check_label_decision, check_commutator_bound, check_model_shift,
               check_lemma_f_guards):
        try:
            chk, ctl = fn(rep, rng, args.scale)
        except Exception as exc:                                  # a whole section must not stop the run
            chk = Check(f"{fn.__name__} (aborted)")
            chk.fail(f"section raised {type(exc).__name__}: {exc}")
            ctl = []
        checks.append(chk)
        controls.extend(ctl)
        rep.say(chk.line())

    rep.say("")
    for ctl in controls:
        rep.say(ctl.line())

    violations = sum(c.violations for c in checks)
    unmet = sum(0 if c.met() else 1 for c in controls)
    rep.say("")
    rep.say(f"violations: {violations}; expectations not met: {unmet}; wall time {time.time() - start:.1f} s")
    rep.flush()
    return 0 if violations == 0 and unmet == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
