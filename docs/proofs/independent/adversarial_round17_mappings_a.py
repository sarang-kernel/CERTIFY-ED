#!/usr/bin/env python3
"""Adversarial contract tests for the functions and module-level constants newly named in the code mappings of
C-04_correlation_lift, C-07b_spectral_bounds, D-02_matrix-free and E-05_variational, and for hypothesis H-cdot
added at commit 6d86436 (content and mapped functions at 06d6731).

What is checked.  For each newly named item, the contract the statements assume of it:

  fp.U                    == 2**-53 exactly (the binary64 unit roundoff of the standard model).
  fp._GUARD               == 1 + 8u exactly; up(x) >= x for every finite x >= 0; and up's guard covers the
                            rounding counts the statements charge against it (four, five and six roundings:
                            (1+u)^k <= (1+8u)(1-u)), AND the C-07b identity 1 + 7u - 8u^2 >= (1-u)^-6, which
                            is the form in which the document uses the guard against six roundings.
  fp.ULP_MIN              == 2**-1074 exactly (the least positive binary64).
  fp.UNDERFLOW_THRESHOLD  == 2**-900 exactly, and is the default threshold of fp.underflow_scan.
  fp.TINY_BOUND           == 2**-966 exactly and >= 2**-967 + 2**-1075.
  fp.gamma(n)             >= gamma_n up to its three roundings ((1-u)^3); refusal for n*u >= 1/2.
  fp.gamma_dot(n, cplx)   == gamma(n) (real) and 2*gamma(n+4) (complex); monotone in n.
  H-cdot                  the chain (1 + sqrt(2) gamma_2)(1 + gamma_{m-1}) - 1 <= sqrt(2) gamma_{m+1}
                            <= 2 gamma_{m+4} = gamma_dot(m, True), in exact rationals for m up to 10**6, with
                            gamma_0 = 0 at m = 1 (where the first inequality is the EQUALITY sqrt(2) gamma_2 =
                            sqrt(2) gamma_2 after cancelling, decided as an equality, not by bracketing);
                            the step sqrt(2) gamma_2 <= sqrt(2) - 1 the first inequality needs; the
                            monotonicity gamma_{m+1} <= gamma_{m+4}; the step 1 + 2 gamma_{a+4} <=
                            (1 + gamma_{a+4})^2 <= 1 + gamma_{2(a+4)} that E-05 Lemma 4's complex M needs; the
                            excluded-kernel constant sqrt(2) gamma_{2m}, which 2 gamma_{m+4} fails to dominate
                            from some m (reported as an observation with the exact first m); and the MODEL on
                            random complex inner products evaluated with each complex product rounded as one
                            complex operation, the exact value in rationals, against gamma_dot(m, True) times
                            the sum of moduli.
  fp.add_up / sub_down / mul_up / div_up            >= a+b, <= a-b, >= a*b, >= a/b, exactly.
  fp.modulus_up / fp.abs_up                         >= |z| entrywise, exactly; abs_up refers to the SUMMED
                            matrix, so a non-canonical matrix whose repeated entries cancel is the case where
                            the summing matters for the direction C-07b Lemma 5(a) and E-05 Lemma 3 use.
  fp.fro_upper / fp.norm2_upper / fp.inf_norm_upper >= ||A||_F, ||v||_2, ||A||_inf, exactly.
  fp.max_nnz_per_row      >= the number of stored entries in any row.
  fp.exact_dot            (s, err) with |s - x^H y| <= err exactly, when the pair is finite.
  fp.underflow_scan       returns [] only when every nonzero REAL COMPONENT is at or above its threshold.
  moments._sum_bounds     the correctly rounded sum (NOT an upper bound): within a relative u.
  certify._builder_shift  forms the width T*2**L + 2L + 2 that D-02 Lemma M2 names.
  construct._apply_string enumerates prod_l (#components) monomials and multiplies once per letter.

What is exact.  Every bound comparison is made in exact rational arithmetic (fractions.Fraction is lossless for
a float).  Irrational quantities (||v||_2, ||A||_F, |z|) are decided on SQUARES as rationals, never approximated.
The single irrational constant of H-cdot, sqrt(2), is bracketed by rationals SQRT2_LO <= sqrt(2) <= SQRT2_HI
proven by squaring, tight to 2**-120, and every comparison uses the bracket end that makes the test
conservative; mpmath at 60 digits with a margin of 1e-30 is kept as a redundant witness on the bracket itself.
Where the stated inequality is an EQUALITY (m = 1, where gamma_0 = 0), it is decided as an equality in exact
rationals, since no bracketing can confirm an equality.

Negative controls.  Deliberately broken variants must be detected.  A control is counted as detected when it is
detected on at least one case where the variant CAN change the outcome.  A control that cannot change the
outcome of its own check on any input is printed as 'cannot fire' with the reason and is NOT counted.  Note in
particular that a guard variant built in binary64 as 1.0 + 7*U is NOT a distinct constant: 7u is 3.5 units of
the ulp 2u at 1.0, which rounds to even, giving exactly 1 + 8u again; the representable lowered guards are
1 + 6u, 1 + 4u, and so on, and those are the ones used below.

Exit status 0 exactly when there is no violation inside the hypotheses and every counted control is detected.

This file is one leg of the independent re-derivation; UNVERIFIED (D-12); not a human check.  Inputs outside the
stated hypotheses are reported as observations, never as violations.  Output is one line per violation KIND with
a count and the first instance, so the run stays well under 200 lines.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
import traceback
from collections import OrderedDict
from fractions import Fraction
from typing import Callable, Iterable

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import fp, moments

try:
    from certify_ed import certify as certify_mod
except Exception:                                    # pragma: no cover
    certify_mod = None
try:
    from certify_ed import construct as construct_mod
except Exception:                                    # pragma: no cover
    construct_mod = None

U_EXACT = Fraction(1, 2 ** 53)
ULP_MIN_EXACT = Fraction(1, 2 ** 1074)

# Rational bounds on sqrt(2) with a proven margin: SQRT2_LO^2 <= 2 <= SQRT2_HI^2, both tight to 2**-120.
_S2_NUM = math.isqrt(2 * (1 << 240))
SQRT2_LO = Fraction(_S2_NUM, 1 << 120)
SQRT2_HI = Fraction(_S2_NUM + 1, 1 << 120)


# ------------------------------------------------------------------------------------------------- reporting

class Report:
    def __init__(self, out_path: str | None) -> None:
        self._fh = open(out_path, "w", encoding="utf-8", newline="\n") if out_path else None
        self.violations = 0
        self.unmet = 0

    def line(self, text: str = "") -> None:
        print(text)
        if self._fh is not None:
            self._fh.write(text + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()


class Section:
    def __init__(self, rep: Report, title: str, used_by: Iterable[str]) -> None:
        self.rep = rep
        self.checked = 0
        self.observations: "OrderedDict[str, tuple[int, str]]" = OrderedDict()
        self.viol: "OrderedDict[str, tuple[int, str]]" = OrderedDict()
        rep.line("")
        rep.line(f"Section: {title}")
        for line in used_by:
            rep.line(f"  used by: {line}")

    def ok(self, k: int = 1) -> None:
        self.checked += k

    def observe(self, kind: str, detail: str = "") -> None:
        n, first = self.observations.get(kind, (0, detail))
        self.observations[kind] = (n + 1, first)

    def violate(self, kind: str, detail: str) -> None:
        self.checked += 1
        n, first = self.viol.get(kind, (0, detail))
        self.viol[kind] = (n + 1, first)

    def case(self, fn: Callable[[], None], label: str) -> None:
        try:
            fn()
        except Exception as exc:                      # noqa: BLE001
            tb = traceback.format_exc(limit=3).strip().splitlines()
            self.violate(f"exception in {label}",
                         f"{type(exc).__name__}: {exc} | {tb[-1] if tb else ''}")

    def controls(self, items: list[tuple[str, Callable[[], tuple[bool, str]]]],
                 cannot_fire: list[tuple[str, str]] | None = None) -> None:
        """Each item returns (detected, witness): `detected` means the variant failed the check on a case where
        it can change the outcome; `witness` names that case.  Items in `cannot_fire` are printed, not counted."""
        det = 0
        for name, run in items:
            try:
                ok, witness = run()
            except Exception as exc:                  # noqa: BLE001
                ok, witness = True, f"variant raised: {type(exc).__name__}"
            if ok:
                det += 1
                self.rep.line(f"    control detected: {name} | {witness}")
            else:
                self.rep.line(f"    NOT DETECTED: {name} | {witness}")
                self.rep.unmet += 1
        self.rep.line(f"  negative controls: detected {det} of {len(items)}")
        for name, reason in (cannot_fire or []):
            self.rep.line(f"    cannot fire (not counted): {name} — {reason}")

    def finish(self) -> None:
        for kind, (n, first) in self.observations.items():
            self.rep.line(f"    observation [{n}]: {kind}" + (f" | first: {first}" if first else ""))
        for kind, (n, first) in self.viol.items():
            self.rep.line(f"    VIOLATION [{n}]: {kind}")
            self.rep.line(f"      first instance: {first}")
        nviol = sum(n for n, _ in self.viol.values())
        nobs = sum(n for n, _ in self.observations.values())
        self.rep.line(f"  checked {self.checked}, observations {nobs}, violations {nviol}")
        self.rep.violations += nviol


# --------------------------------------------------------------------------------------------- exact helpers

def F(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError("non-finite value has no exact rational value")
    return Fraction(xf)


def gamma_exact(n: int) -> Fraction:
    """gamma_n = n u / (1 - n u), with gamma_0 = 0 (an empty product of roundings carries no error)."""
    if n <= 0:
        return Fraction(0)
    nu = Fraction(n) * U_EXACT
    return nu / (1 - nu)


def abs2(z) -> Fraction:
    c = complex(z)
    return F(c.real) ** 2 + F(c.imag) ** 2


def sumsq(v) -> Fraction:
    a = np.asarray(v).ravel()
    if np.iscomplexobj(a):
        return sum((abs2(e) for e in a.tolist()), Fraction(0))
    return sum((F(float(e)) ** 2 for e in a.tolist()), Fraction(0))


def abs_below(z, bits: int = 100) -> Fraction:
    a2 = abs2(z)
    if a2 == 0:
        return Fraction(0)
    scaled = a2 * (Fraction(2) ** (2 * bits))
    k = math.isqrt(scaled.numerator // scaled.denominator)
    return Fraction(k, 2 ** bits)


def abs_above(z, bits: int = 100) -> Fraction:
    """A rational q with q >= |z|, tight to 2**-bits."""
    return abs_below(z, bits) + Fraction(1, 2 ** bits)


def dense_of(A) -> np.ndarray:
    return np.asarray(A.todense()) if sp.issparse(A) else np.asarray(A)


def inf_norm_below(A) -> Fraction:
    D = dense_of(A)
    if D.size == 0:
        return Fraction(0)
    best = Fraction(0)
    for row in D.tolist():
        best = max(best, sum(((abs(F(float(e))) if not isinstance(e, complex) else abs_below(e))
                              for e in row), Fraction(0)))
    return best


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def real_components(v) -> list[float]:
    a = np.asarray(v)
    if np.iscomplexobj(a):
        return np.concatenate([np.real(a).ravel(), np.imag(a).ravel()]).tolist()
    return a.ravel().astype(float).tolist()


def has_tiny_component(v, threshold: float) -> bool:
    return any(0.0 < abs(c) < threshold for c in real_components(v))


def dot_exact_rational(x, y) -> tuple[Fraction, Fraction]:
    xs = np.asarray(x).ravel().tolist()
    ys = np.asarray(y).ravel().tolist()
    re = im = Fraction(0)
    for a, b in zip(xs, ys):
        ar, ai = (F(a.real), F(a.imag)) if isinstance(a, complex) else (F(float(a)), Fraction(0))
        br, bi = (F(b.real), F(b.imag)) if isinstance(b, complex) else (F(float(b)), Fraction(0))
        re += ar * br + ai * bi
        im += ar * bi - ai * br
    return re, im


# ------------------------------------------------------------------------------------------ case generation

SPECIALS = [
    0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 3.0,
    2.0 ** -1074, 2.0 ** -1073, 3 * 2.0 ** -1074, 2.0 ** -1022, 2.0 ** -1021,
    2.0 ** -967, 2.0 ** -966, 2.0 ** -900, 2.0 ** -901, 2.0 ** -483, 2.0 ** -484,
    2.0 ** -53, 1.0 + 2.0 ** -52, 1.0 - 2.0 ** -53,
    2.0 ** 500, 2.0 ** 1000, 2.0 ** 1023, 1.7976931348623157e308,
    math.pi, -math.e, 1e-160, 1e-170, 1e160,
]


def rfloat(rng: random.Random) -> float:
    k = rng.randrange(6)
    if k == 0:
        return rng.choice(SPECIALS)
    if k == 1:
        return rng.uniform(-1.0, 1.0)
    if k == 2:
        return float(rng.randrange(1, 1 << 20)) * 2.0 ** -1074
    if k == 3:
        return math.ldexp(rng.uniform(1.0, 2.0), rng.randrange(1000, 1024)) * rng.choice([1.0, -1.0])
    if k == 4:
        return math.ldexp(rng.uniform(1.0, 2.0), rng.randrange(-1070, -900)) * rng.choice([1.0, -1.0])
    return math.ldexp(rng.uniform(1.0, 2.0), rng.randrange(-60, 60)) * rng.choice([1.0, -1.0])


def rcomplex(rng: random.Random) -> complex:
    return complex(rfloat(rng), rfloat(rng))


def rvector(rng: random.Random, n: int, cplx: bool) -> np.ndarray:
    if cplx:
        return np.array([rcomplex(rng) for _ in range(n)], dtype=np.complex128)
    return np.array([rfloat(rng) for _ in range(n)], dtype=np.float64)


def rsparse(rng: random.Random, m: int, n: int, cplx: bool, canonical: bool = True):
    nnz = rng.randrange(0, max(1, 2 * m * n // 3) + 1)
    rows = [rng.randrange(m) for _ in range(nnz)]
    cols = [rng.randrange(n) for _ in range(nnz)]
    if canonical and nnz:
        seen, r2, c2 = set(), [], []
        for r, c in zip(rows, cols):
            if (r, c) not in seen:
                seen.add((r, c))
                r2.append(r)
                c2.append(c)
        rows, cols = r2, c2
        nnz = len(rows)
    data = [rcomplex(rng) if cplx else rfloat(rng) for _ in range(nnz)]
    dt = np.complex128 if cplx else np.float64
    A = sp.coo_matrix((np.array(data, dtype=dt), (np.array(rows, dtype=int), np.array(cols, dtype=int))),
                      shape=(m, n))
    return A.tocsr() if canonical else A


FORMATS = {"csr": lambda A: A.tocsr(), "csc": lambda A: A.tocsc(), "coo": lambda A: A.tocoo(),
           "bsr": lambda A: A.tobsr(), "lil": lambda A: A.tolil(), "dok": lambda A: A.todok(),
           "dia": lambda A: A.todia()}


# ------------------------------------------------------------------------------------- shared check routines

def check_upper(sec: Section, got, exact: Fraction, what: str, kind: str) -> None:
    if not finite(got):
        sec.observe(f"{kind}: non-finite result (+inf is a valid upper bound)", f"{what} = {got!r}")
        return
    if F(float(got)) < exact:
        sec.violate(kind, f"{what} = {float(got)!r} < exact {float(exact):.17e}")
    else:
        sec.ok()


def check_upper_sq(sec: Section, got, exact_sq: Fraction, what: str, kind: str) -> None:
    if not finite(got):
        sec.observe(f"{kind}: non-finite result", f"{what} = {got!r}")
        return
    g = F(float(got))
    if g < 0 or g * g < exact_sq:
        sec.violate(kind, f"{what} = {float(got)!r}: squared {float(g * g):.17e} < {float(exact_sq):.17e}")
    else:
        sec.ok()


def check_lower(sec: Section, got, exact: Fraction, what: str, kind: str) -> None:
    if not finite(got):
        sec.observe(f"{kind}: non-finite result", f"{what} = {got!r}")
        return
    if F(float(got)) > exact:
        sec.violate(kind, f"{what} = {float(got)!r} > exact {float(exact):.17e}")
    else:
        sec.ok()


def entrywise_modulus_ok(sec: Section, got_dense, exact_dense, what: str, kind: str) -> bool:
    if got_dense.shape != exact_dense.shape:
        sec.violate(kind, f"{what}: shape changed {exact_dense.shape} -> {got_dense.shape}")
        return False
    cplx = np.iscomplexobj(exact_dense)
    for idx in np.ndindex(exact_dense.shape):
        e = exact_dense[idx]
        g = got_dense[idx]
        g = float(g.real) if np.iscomplexobj(got_dense) else float(g)
        if not math.isfinite(g):
            continue
        if cplx:
            if F(g) < 0 or F(g) ** 2 < abs2(e):
                sec.violate(kind, f"{what}[{idx}] = {g!r} below |{complex(e)!r}|")
                return False
        elif F(g) < abs(F(float(e))):
            sec.violate(kind, f"{what}[{idx}] = {g!r} below |{float(e)!r}|")
            return False
    return True


# ------------------------------------------------------------------------------------------ broken variants

def b_add_down(a, b):
    return np.nextafter(np.add(a, b), -np.inf)


def b_add_bare(a, b):
    return np.add(a, b)


def b_sub_up(a, b):
    return np.nextafter(np.subtract(a, b), np.inf)


def b_mul_down(a, b):
    return np.nextafter(np.multiply(a, b), -np.inf)


def b_div_down(a, b):
    return np.nextafter(np.divide(a, b), -np.inf)


def b_up_shrink(x):
    return float(x) * (1.0 - 8 * fp.U)


def b_up_inverted(x):
    return float(x) / fp._GUARD


def b_gamma_bare(n):
    return float(n) * fp.U


def b_gamma_lowered(n):
    return fp.gamma(max(int(n) - 1, 1))


def b_gamma_dot_real(n, cplx):
    return fp.gamma(max(int(n), 1))


def b_modulus_npabs(z):
    return np.abs(np.asarray(z))


def b_norm2_bare(v):
    return float(np.linalg.norm(np.asarray(v)))


def b_fro_stored(A):
    vals = np.asarray(A.data).ravel() if sp.issparse(A) else np.asarray(A).ravel()
    return float(np.linalg.norm(vals))


def b_inf_bare(A):
    D = dense_of(A)
    return float(np.abs(D).sum(axis=1).max()) if D.size else 0.0


def b_abs_up_stored(A):
    """fp.abs_up with the summing of repeated entries removed: the moduli of the STORED values, left
    unsummed.  The result is read back through the sparse format's own densification, which sums them, so a
    position whose stored values cancel yields a larger entry than the represented one; the firing case for
    the direction the statements use is the opposite one, built in ctl_abs_stored below."""
    if sp.issparse(A):
        B = A.tocoo()
        return sp.coo_matrix((np.abs(B.data), (B.row, B.col)), shape=B.shape)
    return np.abs(np.asarray(A))


def b_abs_up_first_only(A):
    """fp.abs_up with the summing replaced by 'keep the first stored value at each position': what a
    canonicalisation that drops duplicates instead of summing them would produce."""
    if sp.issparse(A):
        B = A.tocoo()
        seen: dict[tuple[int, int], int] = {}
        keep = []
        for k, (r, c) in enumerate(zip(B.row.tolist(), B.col.tolist())):
            if (r, c) not in seen:
                seen[(r, c)] = k
                keep.append(k)
        idx = np.array(keep, dtype=int)
        if idx.size == 0:
            return sp.coo_matrix(B.shape)
        return sp.coo_matrix((np.abs(B.data[idx]), (B.row[idx], B.col[idx])), shape=B.shape)
    return np.abs(np.asarray(A))


def b_dot_half(x, y):
    s, err = fp.exact_dot(x, y)
    return s, (err / 2.0 if finite(err) else err)


def b_dot_quarter_no_tiny(x, y):
    s, _ = fp.exact_dot(x, y)
    mag = (abs(s.real) + abs(s.imag)) if isinstance(s, complex) else abs(s)
    return s, 0.5 * fp.U * mag


def b_dot_no_tiny(x, y):
    s, _ = fp.exact_dot(x, y)
    if isinstance(s, complex):
        return s, 2 * fp.U * (abs(s.real) + abs(s.imag))
    return s, 2 * fp.U * abs(s)


def b_scan_blind(parts, threshold=fp.UNDERFLOW_THRESHOLD):
    return []


def b_max_nnz_min(A):
    if sp.issparse(A):
        A = A.tocsr()
        return int(np.diff(A.indptr).min()) if A.shape[0] else 0
    return int(np.asarray(A).shape[1])


def b_sum_bounds_drop(terms):
    t = list(terms)
    return math.fsum(t[1:]) if t else 0.0


def b_width_no_2L(T: int, L: int) -> int:
    return T * (2 ** L) + 2


def b_hcdot_gamma_dot_lowered(m: int) -> Fraction:
    return 2 * gamma_exact(m)


def b_hcdot_no_sqrt2(m: int) -> Fraction:
    return gamma_exact(2)


# ----------------------------------------------------------------------------------- H-cdot: the new section

def hcdot_lhs(m: int, s2: Fraction) -> Fraction:
    """(1 + s2*gamma_2)(1 + gamma_{m-1}) - 1 with s2 a rational bound on sqrt(2); gamma_0 = 0 at m = 1."""
    return (1 + s2 * gamma_exact(2)) * (1 + gamma_exact(m - 1)) - 1


def sec_hcdot(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "hypothesis H-cdot (6d86436): the complex inner-product model and its chain",
                  ["C-07b Lemma 7: gamma_dot(w+1, True) = 2 gamma_{w+5} for a-hat(z); the step to gamma_dot_{w+2}",
                   "E-05 Lemma 3 (i): gamma_dot_w dominating the sqrt(2) gamma_{w+1} of Higham 2002 §3.6",
                   "E-05 Lemma 4: g_j = gamma_dot_{D_{j-1}} and the complex M = sum 2(D_{j-1} + 4)"])

    with mpmath.workdps(60):
        s2_mp = mpmath.sqrt(2)
    if not (SQRT2_LO ** 2 <= 2 <= SQRT2_HI ** 2):
        sec.violate("the rational brackets on sqrt(2) are not valid", f"{SQRT2_LO}..{SQRT2_HI}")
    else:
        sec.ok()
    if not (abs(mpmath.mpf(float(SQRT2_LO)) - s2_mp) < mpmath.mpf(10) ** -30):
        sec.observe("the rational bracket on sqrt(2) differs from the 60-digit value by more than 1e-30")
    sec.ok()

    def step_small():
        lhs = SQRT2_HI * gamma_exact(2)
        rhs = SQRT2_LO - 1
        if lhs > rhs:
            sec.violate("sqrt(2) gamma_2 <= sqrt(2) - 1 fails", f"{float(lhs):.6e} > {float(rhs):.6e}")
        else:
            sec.ok()
            sec.observe("sqrt(2) gamma_2 <= sqrt(2) - 1 holds with a wide margin",
                        f"{float(lhs):.3e} <= {float(rhs):.6f}")
    sec.case(step_small, "H-cdot: sqrt(2) gamma_2 <= sqrt(2) - 1")

    ms = sorted(set([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 32, 50, 64, 100, 128, 256, 512,
                     1000, 1024, 4096, 10 ** 4, 65536, 10 ** 5, 262144, 10 ** 6]
                    + [rng.randrange(1, 10 ** 6 + 1) for _ in range(max(1, int(2000 * scale)))]))
    for m in ms:
        def one(m=m):
            if Fraction(m + 4) * U_EXACT >= Fraction(1, 2):
                sec.observe("m outside the range where gamma_{m+4} is defined", f"m = {m}")
                return
            if m == 1:
                # gamma_0 = 0, so the first inequality reads sqrt(2) gamma_2 <= sqrt(2) gamma_2: an EQUALITY,
                # which no bracketing of sqrt(2) can confirm.  Decide it exactly, with sqrt(2) cancelled.
                lhs_coeff = gamma_exact(2)                     # the coefficient of sqrt(2) on the left
                rhs_coeff = gamma_exact(2)                     # sqrt(2) gamma_{m+1} = sqrt(2) gamma_2 at m = 1
                if lhs_coeff != rhs_coeff:
                    sec.violate("H-cdot first inequality fails as an equality at m = 1",
                                f"left coefficient {lhs_coeff} != right coefficient {rhs_coeff}")
                else:
                    sec.ok()
                    sec.observe("H-cdot first inequality at m = 1 is the equality sqrt(2) gamma_2 = "
                                "sqrt(2) gamma_2 (gamma_0 = 0), decided exactly after cancelling sqrt(2)")
            else:
                lhs = hcdot_lhs(m, SQRT2_HI)
                mid_lo = SQRT2_LO * gamma_exact(m + 1)
                if lhs > mid_lo:
                    sec.violate("H-cdot first inequality fails: (1+s2 g2)(1+g_{m-1})-1 > s2 g_{m+1}",
                                f"m = {m}: {float(lhs):.17e} > {float(mid_lo):.17e}")
                else:
                    sec.ok()
            mid_hi = SQRT2_HI * gamma_exact(m + 1)
            rhs = 2 * gamma_exact(m + 4)
            if mid_hi > rhs:
                sec.violate("H-cdot second inequality fails: s2 g_{m+1} > 2 g_{m+4}",
                            f"m = {m}: {float(mid_hi):.17e} > {float(rhs):.17e}")
            else:
                sec.ok()
            gd = fp.gamma_dot(m, True)
            if F(gd) < rhs * (1 - U_EXACT) ** 4:
                sec.violate("fp.gamma_dot(m, True) below 2 gamma_{m+4}", f"m = {m}: {gd!r}")
            else:
                sec.ok()
            model = hcdot_lhs(m, SQRT2_HI)
            if model > F(gd) * (1 + U_EXACT):
                sec.violate("fp.gamma_dot(m, True) below the H-cdot accumulated constant",
                            f"m = {m}: model {float(model):.17e} > gamma_dot {gd!r}")
            else:
                sec.ok()
        sec.case(one, f"H-cdot chain at m = {m}")

    for m in [1, 10, 10 ** 3, 10 ** 6]:
        def mono(m=m):
            if gamma_exact(m + 1) > gamma_exact(m + 4):
                sec.violate("gamma is not increasing in its index", f"m = {m}")
            else:
                sec.ok()
        sec.case(mono, f"gamma monotone at m = {m}")

    for a in [1, 2, 5, 10, 100, 10 ** 4, 10 ** 5]:
        def sq(a=a):
            g = gamma_exact(a + 4)
            if 1 + 2 * g > (1 + g) ** 2:
                sec.violate("1 + 2 gamma_{a+4} > (1 + gamma_{a+4})^2", f"a = {a}")
            else:
                sec.ok()
            if (1 + g) ** 2 > 1 + gamma_exact(2 * (a + 4)):
                sec.violate("(1 + gamma_{a+4})^2 > 1 + gamma_{2(a+4)}", f"a = {a}")
            else:
                sec.ok()
            if 2 * g > gamma_exact(2 * (a + 4)):
                sec.violate("2 gamma_{a+4} > gamma_{2(a+4)} (E-05 Lemma 4's complex M fails)", f"a = {a}")
            else:
                sec.ok()
        sec.case(sq, f"E-05 Lemma 4 squared step at a = {a}")

    def excluded():
        first = None
        for m in range(1, 200):
            if SQRT2_LO * gamma_exact(2 * m) > 2 * gamma_exact(m + 4):
                first = m
                break
        if first is None:
            sec.observe("a kernel outside H-cdot (constant sqrt(2) gamma_{2m}) is dominated by 2 gamma_{m+4} "
                        "for every m < 200")
        else:
            sec.observe("a kernel outside H-cdot (constant sqrt(2) gamma_{2m}) is NOT dominated by "
                        "2 gamma_{m+4}; this is why H-cdot is needed, not a defect inside it",
                        f"first m = {first}: sqrt(2) gamma_{{{2 * first}}} = "
                        f"{float(SQRT2_LO * gamma_exact(2 * first)):.6e} > 2 gamma_{{{first + 4}}} = "
                        f"{float(2 * gamma_exact(first + 4)):.6e}")
        sec.ok()
    sec.case(excluded, "H-cdot: the excluded-kernel constant")

    def model_runs():
        n_cases = max(1, int(400 * scale))
        for _ in range(n_cases):
            m = rng.randrange(1, 40)
            x = np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(m)],
                         dtype=np.complex128)
            y = np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(m)],
                         dtype=np.complex128)
            acc = np.complex128(0)
            for k in range(m):
                prod = np.complex128(np.conj(x[k]) * y[k])     # one rounded complex product
                acc = np.complex128(acc + prod)                # one rounded complex addition
            re_ex, im_ex = dot_exact_rational(x, y)
            dre = F(float(acc.real)) - re_ex
            dim = F(float(acc.imag)) - im_ex
            err_sq = dre * dre + dim * dim
            modsum = sum((abs_above(x[k]) * abs_above(y[k]) for k in range(m)), Fraction(0))
            allowed = F(fp.gamma_dot(m, True)) * modsum
            if err_sq > allowed * allowed:
                sec.violate("an H-cdot-model complex inner product exceeded gamma_dot(m, True) * sum|x||y|",
                            f"m = {m}: |error|^2 = {float(err_sq):.6e} > allowed^2 = "
                            f"{float(allowed * allowed):.6e}")
            else:
                sec.ok()
            tight = SQRT2_LO * gamma_exact(m + 1) * modsum
            if err_sq > tight * tight:
                sec.observe("an H-cdot-model inner product exceeded the tighter sqrt(2) gamma_{m+1} "
                            "(still inside 2 gamma_{m+4}); the slack of the chain is what absorbs it",
                            f"m = {m}")
            else:
                sec.ok()
    sec.case(model_runs, "H-cdot model on random complex inner products")

    sec.finish()

    def ctl_index() -> tuple[bool, str]:
        for m in [1, 2, 3, 5, 10, 100, 1000]:
            if hcdot_lhs(m, SQRT2_HI) > b_hcdot_gamma_dot_lowered(m):
                return True, f"fires at m = {m}: model {float(hcdot_lhs(m, SQRT2_HI)):.6e} > " \
                             f"2 gamma_{m} = {float(b_hcdot_gamma_dot_lowered(m)):.6e}"
        return False, "no m in the probe set where 2 gamma_m falls below the model constant"

    def ctl_sqrt2() -> tuple[bool, str]:
        for m in [1, 2, 3]:
            lhs_true = hcdot_lhs(m, SQRT2_LO)
            lhs_broken = (1 + b_hcdot_no_sqrt2(m)) * (1 + gamma_exact(m - 1)) - 1
            if lhs_broken < lhs_true:
                return True, f"fires at m = {m}: the variant's constant {float(lhs_broken):.6e} is below " \
                             f"the model's {float(lhs_true):.6e}, so it would under-bound the product error"
        return False, "the sqrt(2)-free constant was never below the model constant"

    def ctl_second() -> tuple[bool, str]:
        for m in [1, 2, 10, 100, 10 ** 4]:
            if SQRT2_LO * gamma_exact(m + 1) > gamma_exact(m + 4):
                return True, f"fires at m = {m}: sqrt(2) gamma_{{{m + 1}}} = " \
                             f"{float(SQRT2_LO * gamma_exact(m + 1)):.6e} > gamma_{{{m + 4}}} = " \
                             f"{float(gamma_exact(m + 4)):.6e}"
        return False, "lowering the factor 2 to 1 never broke the second inequality on the probe set"

    sec.controls([
        ("H-cdot: gamma_dot complex index shift +4 removed (2 gamma_m)", ctl_index),
        ("H-cdot: the sqrt(2) of the per-product constant removed (gamma_2)", ctl_sqrt2),
        ("H-cdot: the factor 2 of the second inequality lowered to 1", ctl_second),
    ])


# -------------------------------------------------------------------------------------------------- sections

def sec_constants(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "module constants: fp.U, fp._GUARD, fp.ULP_MIN, fp.UNDERFLOW_THRESHOLD, fp.TINY_BOUND",
                  ["C-04 (U, _GUARD, ULP_MIN, UNDERFLOW_THRESHOLD); C-07b (U, UNDERFLOW_THRESHOLD, the guard "
                   "against four, five and six roundings)",
                   "D-02 (U, _GUARD); E-05 (U, _GUARD, ULP_MIN, UNDERFLOW_THRESHOLD, TINY_BOUND)"])

    def guard_covers(g: int) -> tuple[bool, bool]:
        """(covers (1+u)^k for k <= 6 after one rounding of its own, satisfies C-07b's 1 + (g-1)u - g u^2
        >= (1-u)^-6)."""
        eff = (Fraction(1) + g * U_EXACT) * (1 - U_EXACT)
        cov = all((1 + U_EXACT) ** k <= eff for k in (4, 5, 6))
        ident = (Fraction(1) + (g - 1) * U_EXACT - g * U_EXACT ** 2) >= (1 - U_EXACT) ** -6
        return cov, ident

    def c_u():
        if F(fp.U) != U_EXACT:
            sec.violate("fp.U is not 2**-53", f"exact value {F(fp.U)}")
        else:
            sec.ok()

    def c_guard():
        if F(fp._GUARD) != Fraction(1) + 8 * U_EXACT:
            sec.violate("fp._GUARD is not 1 + 8u", f"exact value {F(fp._GUARD)}")
        else:
            sec.ok()
        for x in [0.0, 2.0 ** -1074, 2.0 ** -1022, 1.0, math.pi, 1e300, 1.7976931348623157e308]:
            check_upper(sec, fp.up(x), F(x), f"fp.up({x!r})", "fp.up below its argument")
        cov, ident = guard_covers(8)
        if not cov:
            sec.violate("fp.up's guard does not cover the rounding counts the statements charge to it",
                        "one of k = 4, 5, 6 fails (1+u)^k <= (1+8u)(1-u)")
        else:
            sec.ok()
        if not ident:
            sec.violate("C-07b's guard identity 1 + 7u - 8u^2 >= (1-u)^-6 fails", "at u = 2**-53")
        else:
            sec.ok()

    def c_ulp():
        if F(fp.ULP_MIN) != ULP_MIN_EXACT:
            sec.violate("fp.ULP_MIN is not 2**-1074", f"exact value {F(fp.ULP_MIN)}")
        else:
            sec.ok()
        if fp.ULP_MIN != np.nextafter(0.0, np.inf):
            sec.violate("fp.ULP_MIN is not the least positive binary64", f"{fp.ULP_MIN!r}")
        else:
            sec.ok()

    def c_thr():
        if F(fp.UNDERFLOW_THRESHOLD) != Fraction(1, 2 ** 900):
            sec.violate("fp.UNDERFLOW_THRESHOLD is not 2**-900", f"exact value {F(fp.UNDERFLOW_THRESHOLD)}")
        else:
            sec.ok()

    def c_tiny():
        tb = getattr(fp, "TINY_BOUND", None)
        if tb is None:
            sec.observe("fp.TINY_BOUND absent from this build (outside the material given)")
            return
        if F(tb) != Fraction(1, 2 ** 966):
            sec.violate("fp.TINY_BOUND is not 2**-966", f"exact value {F(tb)}")
        else:
            sec.ok()
        if F(tb) < Fraction(1, 2 ** 967) + Fraction(1, 2 ** 1075):
            sec.violate("fp.TINY_BOUND below 2**-967 + u_min", f"{F(tb)}")
        else:
            sec.ok()

    for fn, lbl in [(c_u, "fp.U"), (c_guard, "fp._GUARD"), (c_ulp, "fp.ULP_MIN"),
                    (c_thr, "fp.UNDERFLOW_THRESHOLD"), (c_tiny, "fp.TINY_BOUND")]:
        sec.case(fn, lbl)
    sec.finish()

    def ctl_u() -> tuple[bool, str]:
        return (F(np.nextafter(fp.U, np.inf)) != U_EXACT,
                "nextafter(U, inf) != 2**-53, caught by the exact equality test")

    def ctl_guard_6u() -> tuple[bool, str]:
        """1 + 6u IS representable (6u is 3 units of the ulp 2u at 1.0), unlike 1 + 7u, which rounds to
        1 + 8u and is therefore not a distinct variant at all."""
        built = 1.0 + 6 * fp.U
        if F(built) == Fraction(1) + 8 * U_EXACT:
            return False, "1 + 6u rounded back to 1 + 8u, so the variant is not distinct"
        if F(built) != Fraction(1) + 8 * U_EXACT:
            return True, f"fires on the exact value test: 1 + 6u = {F(built)} is a distinct binary64 " \
                         f"number and differs from 1 + 8u"
        return False, "1 + 6u passed the equality test"

    def ctl_ulp() -> tuple[bool, str]:
        return F(2.0 ** -1073) != ULP_MIN_EXACT, "2**-1073 != 2**-1074"

    def ctl_thr() -> tuple[bool, str]:
        return F(2.0 ** -901) != Fraction(1, 2 ** 900), "2**-901 != 2**-900"

    def ctl_tiny() -> tuple[bool, str]:
        want = Fraction(1, 2 ** 967) + Fraction(1, 2 ** 1075)
        return F(2.0 ** -968) < want, "2**-968 < 2**-967 + u_min"

    def ctl_up_shrink() -> tuple[bool, str]:
        for x in [1.0, math.pi, 1e300]:
            if F(b_up_shrink(x)) < F(x):
                return True, f"fires at x = {x!r}: (1 - 8u)x < x"
        return False, "the shrinking variant stayed above its argument"

    def ctl_up_inv() -> tuple[bool, str]:
        for x in [1.0, math.pi, 1e300, 2.0 ** -1022]:
            if F(b_up_inverted(x)) < F(x):
                return True, f"fires at x = {x!r}: x / (1 + 8u) < x"
        return False, "the inverted guard stayed above its argument"

    def ctl_guard_5u() -> tuple[bool, str]:
        """A guard lowered far enough to break the coverage the statements rely on: 1 + 5u cannot cover six
        roundings, so this variant changes the outcome of the coverage test, not only of the equality test."""
        cov5, ident5 = guard_covers(5)
        if not cov5 and not ident5:
            return True, "fires on both coverage tests: with 1 + 5u, (1+u)^6 > (1+5u)(1-u) and " \
                         "1 + 4u - 5u^2 < (1-u)^-6, so the six-rounding account of C-07b would fail"
        if not cov5:
            return True, "fires on the rounding-count coverage: with 1 + 5u, (1+u)^6 > (1+5u)(1-u)"
        return False, "1 + 5u still covered six roundings, which cannot be"

    sec.controls([
        ("fp.U -> nextafter(U, inf)", ctl_u),
        ("fp._GUARD -> 1 + 6u (representable; the lowered guard nearest to 1 + 8u)", ctl_guard_6u),
        ("fp._GUARD -> 1 + 5u (below the six roundings C-07b charges to the guard)", ctl_guard_5u),
        ("fp.ULP_MIN -> 2**-1073", ctl_ulp),
        ("fp.UNDERFLOW_THRESHOLD -> 2**-901", ctl_thr),
        ("fp.TINY_BOUND -> 2**-968", ctl_tiny),
        ("fp.up -> multiply by 1 - 8u", ctl_up_shrink),
        ("fp.up -> guard inverted (divide by 1 + 8u)", ctl_up_inv),
    ], [("fp._GUARD -> 1 + 7u",
         "in binary64 the ulp at 1.0 is 2u, so 7u is 3.5 ulp units and 1.0 + 7*U rounds to even, giving "
         "exactly 1 + 8u = fp._GUARD; the variant built in floating point IS the original constant and "
         "cannot change the outcome of any check on any input — replaced by 1 + 6u, which is representable")])


def sec_gamma(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.gamma, fp.gamma_dot",
                  ["C-04 Lemma 1; C-07b Lemma 5(a), Lemma 7; D-02 Theorem (a); E-05 Lemma 3, Lemma 4"])

    idx = [1, 2, 3, 4, 5, 7, 8, 16, 64, 1024, 2 ** 20, 2 ** 30, 2 ** 40, 2 ** 45, 2 ** 51, 2 ** 52]
    idx += [rng.randrange(1, 2 ** 46) for _ in range(max(1, int(400 * scale)))]
    for n in idx:
        def one(n=n):
            try:
                g = fp.gamma(n)
            except ValueError:
                if Fraction(n) * U_EXACT < Fraction(1, 2):
                    sec.violate("fp.gamma raised although n*u < 1/2", f"n = {n}")
                else:
                    sec.ok()
                return
            ge = gamma_exact(n)
            got = F(g)
            floor_ = ge * (1 - U_EXACT) ** 3
            if got < floor_:
                sec.violate("fp.gamma below gamma_n*(1-u)^3",
                            f"n = {n}: {float(got):.17e} < {float(floor_):.17e}")
            else:
                sec.ok()
            if got < ge:
                sec.observe("fp.gamma below the exact gamma_n (covered by the up() of every call site)",
                            f"n = {n}, relative shortfall {float((ge - got) / ge):.3e}")
        sec.case(one, f"fp.gamma({n})")

    for n in [1, 2, 3, 7, 8, 100, 10 ** 4, 10 ** 6]:
        for cplx in (False, True):
            def one(n=n, cplx=cplx):
                gd = fp.gamma_dot(n, cplx)
                branch = 2 * F(fp.gamma(n + 4)) if cplx else F(fp.gamma(max(int(n), 1)))
                if F(gd) != branch:
                    sec.violate("fp.gamma_dot is not its documented branch value",
                                f"n = {n}, complex = {cplx}: {gd!r} vs {float(branch)!r}")
                else:
                    sec.ok()
                if F(fp.gamma_dot(n + 1, cplx)) < F(gd):
                    sec.violate("fp.gamma_dot not monotone in n", f"n = {n}, complex = {cplx}")
                else:
                    sec.ok()
            sec.case(one, f"fp.gamma_dot({n}, {cplx})")

    def trunc():
        if F(fp.gamma_dot(2.5, False)) < gamma_exact(2) * Fraction(5, 4) * (1 - U_EXACT) ** 3:
            sec.observe("fp.gamma_dot truncates a non-integral index (outside the hypotheses)",
                        "gamma_dot(2.5, False) gives gamma_2")
        sec.ok()
    sec.case(trunc, "fp.gamma_dot non-integral index")

    sec.finish()

    def ctl_bare() -> tuple[bool, str]:
        for n in [2 ** 40, 2 ** 45]:
            if F(b_gamma_bare(n)) < gamma_exact(n) * (1 - U_EXACT) ** 3:
                return True, f"fires at n = {n}: n*u without /(1 - n u) is below gamma_n"
        return False, "n*u stayed above gamma_n*(1-u)^3 on the probe set"

    def ctl_lowered() -> tuple[bool, str]:
        for n in [100, 2 ** 20]:
            if F(b_gamma_lowered(n)) < gamma_exact(n) * (1 - U_EXACT) ** 3:
                return True, f"fires at n = {n}: gamma_{{n-1}} is below gamma_n"
        return False, "the lowered index stayed above gamma_n*(1-u)^3"

    def ctl_real_branch() -> tuple[bool, str]:
        for n in [10, 100, 1000]:
            if F(b_gamma_dot_real(n, True)) < 2 * F(fp.gamma(n + 4)):
                return True, f"fires at n = {n}: the real branch is below 2 gamma_{{n+4}}"
        return False, "the real branch was never below the complex value"

    sec.controls([
        ("fp.gamma -> n*u (the /(1 - n u) removed)", ctl_bare),
        ("fp.gamma index lowered by one", ctl_lowered),
        ("fp.gamma_dot complex -> the real branch", ctl_real_branch),
    ])


def sec_directed(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.add_up, fp.sub_down, fp.mul_up, fp.div_up",
                  ["C-07b Lemma 5(a)/(b); E-05 _temple; C-04 Conclusion"])

    pairs = [(a, b) for a in SPECIALS for b in SPECIALS]
    pairs += [(rfloat(rng), rfloat(rng)) for _ in range(max(1, int(2000 * scale)))]
    for a, b in pairs:
        def one(a=a, b=b):
            check_upper(sec, fp.add_up(a, b), F(a) + F(b), f"fp.add_up({a!r}, {b!r})",
                        "fp.add_up below a + b")
            check_lower(sec, fp.sub_down(a, b), F(a) - F(b), f"fp.sub_down({a!r}, {b!r})",
                        "fp.sub_down above a - b")
            check_upper(sec, fp.mul_up(a, b), F(a) * F(b), f"fp.mul_up({a!r}, {b!r})",
                        "fp.mul_up below a * b")
            if b != 0.0:
                with np.errstate(all="ignore"):
                    r = fp.div_up(a, b)
                check_upper(sec, r, F(a) / F(b), f"fp.div_up({a!r}, {b!r})", "fp.div_up below a / b")
        sec.case(one, f"directed rounding at ({a!r}, {b!r})")

    def edge():
        if float(fp.sub_down(2.0 ** -1073, 2.0 ** -1074)) == 0.0:
            sec.observe("fp.sub_down(2**-1073, 2**-1074) = 0.0 although the exact difference is 2**-1074: "
                        "E-05's _temple then forms div_up(r^2, 0.0) = +inf, a vacuous but valid V3 bound")
        sec.ok()
    sec.case(edge, "E-05 subnormal denominator edge")

    probe = [(1.0, 2.0 ** -53), (1e300, 1e300), (2.0 ** -1074, 3.0), (math.pi, math.e), (1.0, 3.0),
             (2.0 ** -1022, 2.0 ** -1074)]

    def make(name, variant, cmp_):
        def run() -> tuple[bool, str]:
            for a, b in probe:
                if b == 0.0 and "div" in name:
                    continue
                v = variant(a, b)
                if not finite(v):
                    continue
                if cmp_(F(float(v)), a, b):
                    return True, f"fires at ({a!r}, {b!r}): {float(v)!r}"
            return False, "no probe where the variant broke the inequality"
        return name, run

    sec.finish()
    sec.controls([
        make("fp.add_up direction flipped", b_add_down, lambda v, a, b: v < F(a) + F(b)),
        make("fp.add_up guard removed (bare np.add)", b_add_bare, lambda v, a, b: v < F(a) + F(b)),
        make("fp.sub_down direction flipped", b_sub_up, lambda v, a, b: v > F(a) - F(b)),
        make("fp.mul_up direction flipped", b_mul_down, lambda v, a, b: v < F(a) * F(b)),
        make("fp.div_up direction flipped", b_div_down, lambda v, a, b: v < F(a) / F(b)),
    ])


def sec_moduli(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.modulus_up, fp.abs_up",
                  ["C-07b Lemma 5(a), Lemma 7; D-02 the second pass; E-05 Lemma 3"])

    for _ in range(max(1, int(500 * scale))):
        def one():
            if rng.random() < 0.5:
                z = rcomplex(rng)
                m = fp.modulus_up(np.array([z], dtype=np.complex128))[0]
                check_upper_sq(sec, m, abs2(z), f"fp.modulus_up({z!r})", "fp.modulus_up below |z| (complex)")
            else:
                x = rfloat(rng)
                m = fp.modulus_up(np.array([x], dtype=np.float64))[0]
                if F(float(m)) != abs(F(x)):
                    sec.violate("fp.modulus_up not exactly |x| for real floating input", f"x = {x!r}")
                else:
                    sec.ok()
        sec.case(one, "fp.modulus_up random")

    for e in [-1074, -1073, -1022, -1021, -501, -500, -499, 0, 499, 500, 501, 1000, 1023]:
        def edge(e=e):
            for z in [complex(math.ldexp(1.0, e), 0.0),
                      complex(math.ldexp(1.0, e), math.ldexp(1.0, e)),
                      complex(math.ldexp(1.5, e), math.ldexp(1.0, max(e - 60, -1074)))]:
                m = fp.modulus_up(np.array([z], dtype=np.complex128))[0]
                check_upper_sq(sec, m, abs2(z), f"fp.modulus_up({z!r}) at 2**{e}",
                               "fp.modulus_up below |z| at a window edge")
                if finite(m):
                    with mpmath.workdps(60):
                        ex = mpmath.sqrt(mpmath.mpf(z.real) ** 2 + mpmath.mpf(z.imag) ** 2)
                        if mpmath.mpf(float(m)) < ex * (1 - mpmath.mpf(10) ** -40):
                            sec.violate("mpmath witness: fp.modulus_up below |z| at a window edge",
                                        f"z = {z!r}, exponent {e}")
                        else:
                            sec.ok()
        sec.case(edge, f"fp.modulus_up window edge 2**{e}")

    def ints():
        for v in [0, 1, -1, 2 ** 52, 2 ** 53, 2 ** 53 + 1, -(2 ** 53) - 1, 2 ** 62]:
            m = fp.modulus_up(np.array([v], dtype=np.int64))[0]
            check_upper(sec, m, abs(Fraction(v)), f"fp.modulus_up(int {v})",
                        "fp.modulus_up below |v| for integer input")
        m = np.asarray(fp.modulus_up(np.array([True, False])))
        check_upper(sec, m[0], Fraction(1), "fp.modulus_up(True)", "fp.modulus_up below |v| (boolean)")
    sec.case(ints, "fp.modulus_up integer/boolean")

    def refusals():
        for bad, what in [(sp.eye(2, format="csr"), "a scipy sparse matrix"),
                          (np.array([object()], dtype=object), "an object array")]:
            try:
                fp.modulus_up(bad)
                sec.violate("fp.modulus_up accepted input it must refuse", f"{what}")
            except TypeError:
                sec.ok()
            except Exception as exc:                  # noqa: BLE001
                sec.observe("fp.modulus_up refused with a type other than TypeError",
                            f"{what}: {type(exc).__name__}")
    sec.case(refusals, "fp.modulus_up refusals")

    for _ in range(max(1, int(25 * scale))):
        for cplx in (False, True):
            for canonical in (True, False):
                def one(cplx=cplx, canonical=canonical):
                    A0 = rsparse(rng, rng.randrange(1, 6), rng.randrange(1, 6), cplx, canonical)
                    exact = dense_of(A0)
                    for name, maker in FORMATS.items():
                        try:
                            A = maker(A0)
                        except Exception as exc:      # noqa: BLE001
                            sec.observe("a sparse format is unavailable for some matrices", f"{name}: {exc}")
                            continue
                        try:
                            B = fp.abs_up(A)
                        except Exception as exc:      # noqa: BLE001
                            sec.violate("fp.abs_up raised on a stored matrix",
                                        f"format {name}: {type(exc).__name__}: {exc}")
                            continue
                        if entrywise_modulus_ok(sec, dense_of(B), exact, f"fp.abs_up[{name}]",
                                                "fp.abs_up below the entry modulus"):
                            sec.ok()
                sec.case(one, f"fp.abs_up sparse complex={cplx} canonical={canonical}")

    def repeated():
        A = sp.coo_matrix((np.array([3.0, -1.0]), (np.array([0, 0]), np.array([0, 0]))), shape=(1, 1))
        got = float(dense_of(fp.abs_up(A))[0, 0])
        if F(got) < Fraction(2):
            sec.violate("fp.abs_up below the represented modulus on repeated entries", f"{got!r} < 2")
        else:
            sec.ok()
    sec.case(repeated, "fp.abs_up repeated entries")

    probes = [complex(1.0, 1.0), complex(3.0, 4.0), complex(1e-200, 1e-200), complex(1e200, 1e200),
              complex(2.0 ** -1074, 2.0 ** -1074), complex(math.pi, math.e)]

    def ctl_npabs() -> tuple[bool, str] | None:
        for z in list(probes) + [rcomplex(rng) for _ in range(200000)]:
            m = float(b_modulus_npabs(np.array([z], dtype=np.complex128))[0])
            if math.isfinite(m) and F(m) ** 2 < abs2(z):
                return True, f"fires at z = {z!r}: np.abs gave {m!r}, below |z|"
        return None

    def ctl_abs_stored() -> tuple[bool, str] | None:
        """fp.abs_up must return >= the modulus of the REPRESENTED (summed) entry.  Dropping the summing can
        only change the outcome at a position whose stored moduli sum to LESS than the modulus of their sum,
        which the triangle inequality forbids for a plain sum of moduli: that variant cannot fire.  The
        variant that CAN fire is the one that canonicalises by keeping one stored value per position instead
        of summing: two stored 0.75 at one position represent 1.5, and keeping the first gives 0.75 < 1.5."""
        A = sp.coo_matrix((np.array([0.75, 0.75]), (np.array([0, 0]), np.array([0, 0]))), shape=(1, 1))
        represented = abs(F(float(dense_of(A)[0, 0])))             # |0.75 + 0.75| = 1.5
        got = F(float(dense_of(b_abs_up_first_only(A).tocsr())[0, 0]))
        if got < represented:
            return True, f"fires on a COO storing 0.75 and 0.75 at one position: keeping the first stored " \
                         f"value gives {float(got)!r} < the represented modulus {float(represented)!r}"
        B = sp.coo_matrix((np.array([complex(0.6, 0.8), complex(0.6, 0.8)]),
                           (np.array([0, 0]), np.array([0, 0]))), shape=(1, 1))
        rep_b = abs_below(complex(dense_of(B)[0, 0]))               # |1.2 + 1.6i| = 2
        got_b = F(float(dense_of(b_abs_up_first_only(B).tocsr())[0, 0]))
        if got_b < rep_b:
            return True, f"fires on a complex COO with a repeated 0.6+0.8i: {float(got_b)!r} < " \
                         f"the represented modulus {float(rep_b)!r}"
        return None

    npabs = ctl_npabs()
    abs_stored = ctl_abs_stored()
    live: list[tuple[str, Callable[[], tuple[bool, str]]]] = []
    cannot: list[tuple[str, str]] = []
    if npabs is not None:
        live.append(("fp.modulus_up -> np.abs on complex data", lambda: npabs))
    else:
        cannot.append(("fp.modulus_up -> np.abs on complex data (the (1+8u) guard removed)",
                       "this host's np.abs returned a value >= |z| on every probe and on 2*10^5 random "
                       "complex numbers, so the variant cannot change the outcome here; the (1+8u) guard is "
                       "what makes fp.modulus_up's bound host-independent, which this host does not exercise"))
    cannot.append(("fp.abs_up -> stored values, the summing removed (moduli left unsummed)",
                   "the check requires fp.abs_up >= the modulus of the summed entry; the sum of the stored "
                   "moduli at a position is >= the modulus of their sum by the triangle inequality, so "
                   "removing the summing can only RAISE the value and cannot change the outcome on any "
                   "input — the summing is for tightness in this direction, not for safety"))
    if abs_stored is not None:
        live.append(("fp.abs_up -> canonicalise by keeping one stored value per position instead of summing",
                     lambda: abs_stored))
    else:
        cannot.append(("fp.abs_up -> canonicalise by keeping one stored value per position",
                       "no probe position was found where one stored modulus falls below the modulus of the "
                       "summed entry"))
    sec.finish()
    sec.controls(live, cannot)


def sec_norms(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.norm2_upper, fp.fro_upper, fp.inf_norm_upper, fp.max_nnz_per_row",
                  ["C-04 Lemma 1; C-07b Lemma 7 and the w of Lemma 5(a)/7; D-02 Lemma N; E-05 Lemmas 4-5"])

    for _ in range(max(1, int(300 * scale))):
        for cplx in (False, True):
            def one(cplx=cplx):
                n = rng.randrange(1, 40)
                v = rvector(rng, n, cplx)
                try:
                    g = fp.norm2_upper(v)
                except Exception as exc:              # noqa: BLE001
                    sec.violate("fp.norm2_upper raised on a stored vector",
                                f"n = {n}: {type(exc).__name__}: {exc}")
                    return
                check_upper_sq(sec, g, sumsq(v), f"fp.norm2_upper(n={n})", "fp.norm2_upper below ||v||_2")
            sec.case(one, f"fp.norm2_upper complex={cplx}")

    def extremes():
        cases = {
            "all subnormal": np.array([2.0 ** -1074] * 10),
            "mixed subnormal/normal": np.array([2.0 ** -1074, 1.0, 2.0 ** -1070]),
            "near overflow": np.array([1e308, 1e308]),
            "single zero": np.array([0.0]),
            "tiny complex": np.array([complex(2.0 ** -1074, 2.0 ** -1074)] * 4, dtype=np.complex128),
            "1e-160 scale": np.array([1e-160] * 8),
            "1e-170 scale": np.array([1e-170] * 8),
        }
        for name, v in cases.items():
            try:
                g = fp.norm2_upper(v)
            except Exception as exc:                  # noqa: BLE001
                sec.violate("fp.norm2_upper raised on an extreme vector", f"'{name}': {exc}")
                continue
            check_upper_sq(sec, g, sumsq(v), f"fp.norm2_upper('{name}')", "fp.norm2_upper below ||v||_2")
    sec.case(extremes, "fp.norm2_upper extremes")

    for _ in range(max(1, int(40 * scale))):
        for canonical in (True, False):
            def one(canonical=canonical):
                A = rsparse(rng, rng.randrange(1, 7), rng.randrange(1, 7), rng.random() < 0.5, canonical)
                try:
                    g = fp.fro_upper(A)
                except Exception as exc:              # noqa: BLE001
                    sec.violate("fp.fro_upper raised on a stored matrix", f"{type(exc).__name__}: {exc}")
                    return
                check_upper_sq(sec, g, sumsq(dense_of(A)), "fp.fro_upper", "fp.fro_upper below ||A||_F")
            sec.case(one, f"fp.fro_upper canonical={canonical}")

    def fro_repeated():
        A = sp.coo_matrix((np.array([1.0, 1.0]), (np.array([0, 0]), np.array([0, 0]))), shape=(1, 1))
        check_upper_sq(sec, fp.fro_upper(A), Fraction(4), "fp.fro_upper(COO 1 and 1 at one position)",
                       "fp.fro_upper below ||A||_F on repeated entries")
    sec.case(fro_repeated, "fp.fro_upper repeated entries")

    for _ in range(max(1, int(40 * scale))):
        for cplx in (False, True):
            def one(cplx=cplx):
                n = rng.randrange(1, 7)
                A = rsparse(rng, n, n, cplx, canonical=True)
                try:
                    g = fp.inf_norm_upper(A)
                except Exception as exc:              # noqa: BLE001
                    sec.violate("fp.inf_norm_upper raised", f"{type(exc).__name__}: {exc}")
                    return
                check_upper(sec, g, inf_norm_below(A), "fp.inf_norm_upper(sparse)",
                            "fp.inf_norm_upper below ||A||_inf")
            sec.case(one, f"fp.inf_norm_upper complex={cplx}")

    for _ in range(max(1, int(60 * scale))):
        def one():
            m, n = rng.randrange(1, 8), rng.randrange(1, 8)
            A = rsparse(rng, m, n, rng.random() < 0.5, canonical=rng.random() < 0.5)
            w = fp.max_nnz_per_row(A)
            csr = A.tocsr()
            stored = int(np.diff(csr.indptr).max()) if csr.shape[0] else 0
            if w < stored:
                sec.violate("fp.max_nnz_per_row below the largest stored row count", f"{w} < {stored}")
            else:
                sec.ok()
        sec.case(one, "fp.max_nnz_per_row")

    vprobe = [np.array([1.0, 1.0]), np.array([1e-200] * 4), np.array([2.0 ** -1074] * 4)]
    mprobe = sp.coo_matrix((np.array([1.0, 1.0]), (np.array([0, 0]), np.array([0, 0]))), shape=(1, 1))
    hprobe = sp.csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    nprobe = sp.csr_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 0.0], [0.0, 5.0, 0.0]]))

    def ctl_norm2() -> tuple[bool, str]:
        for v in vprobe:
            if F(b_norm2_bare(v)) ** 2 < sumsq(v):
                return True, f"fires on {v[:2].tolist()!r}...: the bare norm squared is below sum of squares"
        return False, "the bare computed norm stayed above ||v||_2 on the probe set"

    def ctl_fro() -> tuple[bool, str]:
        if F(b_fro_stored(mprobe)) ** 2 < sumsq(dense_of(mprobe)):
            return True, "fires on a COO storing 1 and 1 at one position: stored-value norm sqrt(2) < 2"
        return False, "the stored-value norm stayed above ||A||_F"

    def ctl_inf() -> tuple[bool, str]:
        if F(b_inf_bare(hprobe)) <= inf_norm_below(hprobe) * (1 - U_EXACT):
            return True, "fires on [[1,1],[1,1]]: the bare row-sum maximum has no guard against the summation"
        w = np.array([[1.0, 2.0 ** -53, 2.0 ** -53]])
        bare = F(b_inf_bare(sp.csr_matrix(w)))
        exact = Fraction(1) + 2 * U_EXACT
        if bare < exact:
            return True, f"fires on [[1, 2**-53, 2**-53]]: bare sum {float(bare):.17e} < exact " \
                         f"{float(exact):.17e}"
        return False, "the bare row-sum maximum was never below the exact row sum on the probe set"

    def ctl_maxnnz() -> tuple[bool, str]:
        got = b_max_nnz_min(nprobe)
        stored = int(np.diff(nprobe.tocsr().indptr).max())
        if got < stored:
            return True, f"fires on a 3x3 CSR with row counts (3, 1, 1): the minimum {got} is below the " \
                         f"maximum {stored}, so the index w would be too small"
        return False, "the minimum equalled the maximum on the probe matrix"

    sec.finish()
    sec.controls([
        ("fp.norm2_upper -> the bare computed norm (guard removed)", ctl_norm2),
        ("fp.fro_upper -> the norm of the stored values (summing removed)", ctl_fro),
        ("fp.inf_norm_upper -> the bare row-sum maximum (guard removed)", ctl_inf),
        ("fp.max_nnz_per_row -> the minimum stored count per row", ctl_maxnnz),
    ])


def sec_exact_dot(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.exact_dot",
                  ["C-07b Lemma 7: (v_i, d_i); E-05 Lemma 3 (ii): N-hat, D-hat, e_N, e_D"])

    def one_pair(x, y, label: str) -> None:
        try:
            s, err = fp.exact_dot(x, y)
        except Exception as exc:                      # noqa: BLE001
            sec.violate("fp.exact_dot raised on a stored pair", f"{label}: {type(exc).__name__}: {exc}")
            return
        s_fin = (finite(s.real) and finite(s.imag)) if isinstance(s, complex) else finite(s)
        if not (s_fin and finite(err)):
            sec.observe("fp.exact_dot returned a non-finite pair (no bound rests on it, Lemma U2b)",
                        f"{label}")
            return
        re, im = dot_exact_rational(x, y)
        sre = F(s.real) if isinstance(s, complex) else F(float(s))
        sim = F(s.imag) if isinstance(s, complex) else Fraction(0)
        dre, dim = sre - re, sim - im
        e = F(float(err))
        if dre * dre + dim * dim > e * e:
            sec.violate("fp.exact_dot: |s - x^H y| > err",
                        f"{label}: |err|^2 = {float(dre * dre + dim * dim):.6e} > {float(e * e):.6e}")
        else:
            sec.ok()

    for _ in range(max(1, int(400 * scale))):
        for cplx in (False, True):
            def one(cplx=cplx):
                n = rng.randrange(1, 24)
                one_pair(rvector(rng, n, cplx), rvector(rng, n, cplx), f"random n={n} complex={cplx}")
            sec.case(one, f"fp.exact_dot random complex={cplx}")

    ADVERSARIAL = {
        "cancellation": (np.array([1.0, -1.0, 2.0 ** -60]), np.array([1.0, 1.0, 1.0])),
        "catastrophic": (np.array([1e16, 1.0, -1e16]), np.array([1.0, 1.0, 1.0])),
        "all tiny (products below 2**-967)": (np.array([2.0 ** -600] * 6), np.array([2.0 ** -600] * 6)),
        "mixed tiny/large": (np.array([2.0 ** -600, 1e150]), np.array([2.0 ** -600, 1e150])),
        "subnormal entries": (np.array([2.0 ** -1074] * 5), np.array([1.0] * 5)),
        "exactly 2**-483 entries": (np.array([2.0 ** -483] * 4), np.array([2.0 ** -483] * 4)),
        "near overflow": (np.array([1e200, 1e200]), np.array([1e100, 1e100])),
        "ties": (np.array([1.0 + 2.0 ** -53, 2.0 ** -54]), np.array([1.0, 1.0])),
        "zeros": (np.zeros(5), np.zeros(5)),
        "1e-160 scale": (np.array([1e-160] * 4), np.array([1e-160] * 4)),
    }

    def adversarial():
        for name, (x, y) in ADVERSARIAL.items():
            one_pair(x, y, name)
            one_pair(x.astype(np.complex128) * (1 + 1j), y.astype(np.complex128) * (1 - 1j),
                     f"{name} (complex)")
    sec.case(adversarial, "fp.exact_dot adversarial")

    sec.finish()

    def ctl_variant(variant, name: str):
        def run() -> tuple[bool, str]:
            cands = list(ADVERSARIAL.items())
            for _ in range(2000):
                n = rng.randrange(2, 12)
                cands.append((f"random n={n}", (rvector(rng, n, False), rvector(rng, n, False))))
            for label, (x, y) in cands:
                try:
                    s, err = variant(x, y)
                except Exception:                     # noqa: BLE001
                    continue
                if not (finite(s) and finite(err)):
                    continue
                re, _ = dot_exact_rational(x, y)
                d = F(float(s)) - re
                if d * d > F(float(err)) ** 2:
                    return True, f"fires on '{label}': |s - x^H y| exceeds the shrunken err"
            return False, "no case found where the shrunken err falls below the true error"
        return name, run

    half_name, half_run = ctl_variant(b_dot_half, "fp.exact_dot -> err halved")
    half_fires, half_witness = half_run()
    live = [ctl_variant(b_dot_quarter_no_tiny, "fp.exact_dot -> err reduced to u|s|/2 with TINY_BOUND dropped"),
            ctl_variant(b_dot_no_tiny, "fp.exact_dot -> the TINY_BOUND term dropped")]
    cannot: list[tuple[str, str]] = []
    if half_fires:
        live.insert(0, (half_name, lambda: (half_fires, half_witness)))
    else:
        cannot.append((half_name,
                       "err = 2u|s| + n_tiny*TINY_BOUND is at least twice the correctly rounded summation's "
                       "own bound u|s|, so halving it leaves a valid bound u|s| whenever n_tiny = 0; the "
                       "variant cannot change the outcome of this check on any input with no left-out "
                       "products, and where n_tiny > 0 the TINY_BOUND term is retained at half strength, "
                       "still above the left-out total on every probe searched"))
    sec.controls(live, cannot)


def sec_scan_and_sum(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "fp.underflow_scan, moments._sum_bounds",
                  ["E-05 Lemma 3: the UNDERFLOW_RISK path; C-07b Lemma 7: the fsum of b_j's terms"])

    thr = fp.UNDERFLOW_THRESHOLD

    def scan_basic():
        clean = np.array([1.0, thr, 2 * thr, 0.0, -1.0])
        if fp.underflow_scan([("psi", clean)]):
            sec.violate("fp.underflow_scan reported a finding although every nonzero component is >= 2**-900",
                        f"{clean.tolist()!r}")
        else:
            sec.ok()
        for bad in [np.array([1.0, thr / 2]), np.array([2.0 ** -1074]),
                    np.array([complex(1.0, 2.0 ** -1000)])]:
            out = fp.underflow_scan([("H", bad)])
            if not out:
                sec.violate("fp.underflow_scan found nothing although a component is below 2**-900",
                            f"{bad.tolist()!r}")
            else:
                sec.ok()
                if out[0].get("where") != "H" or F(out[0].get("threshold", 0.0)) != F(thr):
                    sec.violate("fp.underflow_scan finding lacks the name or the threshold", f"{out[0]!r}")
                else:
                    sec.ok()
    sec.case(scan_basic, "fp.underflow_scan basic")

    def scan_random():
        for _ in range(max(1, int(200 * scale))):
            n = rng.randrange(1, 12)
            v = rvector(rng, n, rng.random() < 0.5)
            out = fp.underflow_scan([("v", v)])
            tiny = has_tiny_component(v, thr)
            if tiny and not out:
                sec.violate("fp.underflow_scan missed a tiny nonzero component", f"{v.tolist()!r}")
            elif (not tiny) and out:
                sec.violate("fp.underflow_scan reported a finding although every nonzero component "
                            "is >= 2**-900", f"{v.tolist()!r}")
            else:
                sec.ok()
    sec.case(scan_random, "fp.underflow_scan random")

    def sum_bounds():
        cases = [[1.0, 2.0 ** -54], [1.0, 2.0 ** -54, 2.0 ** -54, 2.0 ** -54], [1e308, 1e308], [0.0], [],
                 [2.0 ** -1074] * 100, [1.0] * 1000]
        cases += [[abs(rfloat(rng)) for _ in range(rng.randrange(1, 20))]
                  for _ in range(max(1, int(200 * scale)))]
        for terms in cases:
            try:
                g = moments._sum_bounds(terms)
            except Exception as exc:                  # noqa: BLE001
                sec.violate("moments._sum_bounds raised on nonnegative terms", f"{exc}")
                continue
            exact = sum((F(t) for t in terms), Fraction(0))
            if not finite(g):
                if exact <= F(1.7976931348623157e308):
                    sec.violate("moments._sum_bounds non-finite although the exact sum is representable",
                                f"{g!r}")
                else:
                    sec.ok()
                continue
            got = F(float(g))
            if exact == 0:
                sec.ok() if got == 0 else sec.violate("moments._sum_bounds nonzero on a zero sum", f"{g!r}")
                continue
            if got < exact * (1 - U_EXACT) or got > exact * (1 + U_EXACT):
                sec.violate("moments._sum_bounds not within a relative u of the exact sum",
                            f"got {float(got):.17e}, exact {float(exact):.17e}")
            else:
                sec.ok()
            if got < exact:
                sec.observe("moments._sum_bounds BELOW the exact sum (correctly rounded, not an upper bound; "
                            "C-07b's b_j wraps it in up())", f"got {float(got):.17e}")
    sec.case(sum_bounds, "moments._sum_bounds")

    def ctl_scan() -> tuple[bool, str]:
        for part in [("H", np.array([2.0 ** -1074])), ("psi", np.array([complex(1.0, 2.0 ** -1000)]))]:
            if b_scan_blind([part]) == [] and fp.underflow_scan([part]):
                return True, f"fires on {part[0]}: the blind variant returns [] where the scan reports a finding"
        return False, "the blind variant agreed with the scan on every probe"

    def ctl_sum() -> tuple[bool, str]:
        terms = [1.0, 2.0 ** -40]
        got = F(b_sum_bounds_drop(terms))
        exact = F(1.0) + F(2.0 ** -40)
        if got < exact * (1 - U_EXACT):
            return True, f"fires on [1.0, 2**-40]: dropping the first term gives {float(got):.6e}, far " \
                         f"below the exact sum {float(exact):.17e}"
        return False, "dropping a term stayed within a relative u of the exact sum"

    sec.finish()
    sec.controls([
        ("fp.underflow_scan -> guard removed (always [])", ctl_scan),
        ("moments._sum_bounds -> the first term dropped", ctl_sum),
    ])


def sec_mapped_functions(rep: Report, rng: random.Random, scale: float) -> None:
    sec = Section(rep, "certify._builder_shift, construct._apply_string",
                  ["D-02 Lemma M2: the 3.1 width T*2**L + 2L + 2; D-02 Theorem (a): the passes"])

    def width_formula():
        for T, L in [(1, 1), (1, 2), (3, 2), (10, 2), (5, 3), (2, 10)]:
            want = T * (2 ** L) + 2 * L + 2
            W = T + L + 0 + 1
            if L == 2 and (want != 4 * T + 6 or W != T + 3):
                sec.violate("D-02 Lemma M2's Heisenberg figures fail", f"T = {T}: width {want}, W {W}")
            else:
                sec.ok()
            if want < W:
                sec.violate("the 3.1 width is below W", f"T = {T}, L = {L}: {want} < {W}")
            else:
                sec.ok()
        try:
            fp.gamma(2 ** 52 + 106)
            sec.observe("fp.gamma accepted the width 2**52 + 106 (n*u >= 1/2 expected to refuse)")
        except ValueError:
            sec.ok()
    sec.case(width_formula, "D-02 Lemma M2 width arithmetic")

    def builder_shift_live():
        if certify_mod is None or not hasattr(certify_mod, "_builder_shift"):
            sec.observe("certify._builder_shift not importable in this build")
            return
        made = 0
        for maker in (_try_spin_half_spec, _try_minimal_spec):
            spec = maker()
            if spec is None:
                continue
            try:
                s = certify_mod._builder_shift(spec)
            except Exception:                         # noqa: BLE001
                sec.observe("certify._builder_shift raised on a probe spec")
                continue
            made += 1
            if finite(s) and F(s) < 0:
                sec.violate("certify._builder_shift returned a negative shift", f"{s!r}")
            else:
                sec.ok()
        if made == 0:
            sec.observe("no probe spec could be built from the public API")
    sec.case(builder_shift_live, "certify._builder_shift on a probe spec")

    def apply_string_counts():
        if construct_mod is None or not hasattr(construct_mod, "_apply_string"):
            sec.observe("construct._apply_string not importable in this build")
            return
        spec = _try_spin_half_spec()
        local = getattr(spec, "local", None) if spec is not None else None
        if local is None or not hasattr(local, "shift_components"):
            sec.observe("no probe spec with local.shift_components; the monomial count is not checked")
            return
        for term in list(getattr(spec, "terms", []))[:4]:
            op = getattr(term, "op", "")
            sites = list(getattr(term, "sites", range(len(op))))
            try:
                comps = [local.shift_components(letter) for letter in op]
            except Exception:                         # noqa: BLE001
                sec.observe("local.shift_components raised for a letter string", f"'{op}'")
                continue
            expect = 1
            for c in comps:
                expect *= len(c)
            s0 = np.arange(min(8, 2 ** int(getattr(spec, "n_sites", 3))), dtype=np.int64)
            try:
                got = sum(1 for _ in construct_mod._apply_string(spec, op, sites, 1.0, s0))
            except Exception as exc:                  # noqa: BLE001
                sec.violate("construct._apply_string raised on a term", f"'{op}': {type(exc).__name__}")
                continue
            if got != expect:
                sec.violate("construct._apply_string monomial count disagrees with prod_l #components",
                            f"'{op}': {got} vs {expect}")
            else:
                sec.ok()
    sec.case(apply_string_counts, "construct._apply_string monomial count")

    def ctl_width() -> tuple[bool, str]:
        for T, L in [(3, 2), (1, 1), (10, 2)]:
            if b_width_no_2L(T, L) < T * (2 ** L) + 2 * L + 2:
                return True, f"fires at T = {T}, L = {L}: dropping 2L gives {b_width_no_2L(T, L)} < " \
                             f"{T * (2 ** L) + 2 * L + 2}"
        return False, "dropping the 2L term never lowered the width"

    sec.finish()
    sec.controls([("D-02 3.1 width -> the 2L term dropped", ctl_width)])


def _try_spin_half_spec():
    try:
        from certify_ed import models                                  # type: ignore
        for name in ("heisenberg_chain", "heisenberg", "xxz_chain", "ising_chain"):
            maker = getattr(models, name, None)
            if maker is None:
                continue
            for kwargs in ({"n_sites": 3}, {"L": 3}, {"n": 3}):
                try:
                    return maker(**kwargs)
                except Exception:                                      # noqa: BLE001
                    continue
    except Exception:                                                  # noqa: BLE001
        pass
    return None


def _try_minimal_spec():
    try:
        from certify_ed.models import ModelSpec                         # type: ignore
        return ModelSpec(n_sites=2, q=2, terms=[])
    except Exception:                                                   # noqa: BLE001
        return None


# -------------------------------------------------------------------------------------------------- the run

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial contract tests for the newly named mapped items and "
                                             "for hypothesis H-cdot; UNVERIFIED (D-12).")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the case counts")
    ap.add_argument("--out", type=str, default=None, help="also write every printed line to this file")
    args = ap.parse_args(argv)

    rep = Report(args.out)
    t0 = time.time()
    try:
        rep.line("adversarial_round17_mappings_a.py — contracts of the newly named mapped items and of H-cdot")
        rep.line("one leg of the independent re-derivation; UNVERIFIED (D-12); not a human check")
        rep.line(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}  "
                 f"Python {platform.python_version()}  NumPy {np.__version__}  SciPy {scipy.__version__}  "
                 f"mpmath {mpmath.__version__}")
        rep.line(f"seed {args.seed}  scale {args.scale}")

        rng = random.Random(args.seed)
        np.random.seed(args.seed % (2 ** 32))
        for fn in (sec_constants, sec_gamma, sec_hcdot, sec_directed, sec_moduli, sec_norms,
                   sec_exact_dot, sec_scan_and_sum, sec_mapped_functions):
            fn(rep, rng, args.scale)

        wall = time.time() - t0
        rep.line("")
        rep.line(f"violations: {rep.violations}; expectations not met: {rep.unmet}; wall time {wall:.1f} s")
    finally:
        rep.close()
    return 0 if (rep.violations == 0 and rep.unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
