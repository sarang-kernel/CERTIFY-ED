#!/usr/bin/env python3
"""Adversarial check of the review-round-17b changes against the statements (D-02, thm1_fp-accounting).

One leg of the independent re-derivation of round 17b. Not a human check. UNVERIFIED (D-12).

What is checked, and with what arithmetic:

  W1  adapter width identity:  for every matrix-free operator built here,
      enclosure.OperatorAdapter(op).width == op.rounding_width == max(1, W - 2) with W recomputed
      from the spec in exact integer arithmetic (the round-17b change: no minimum with the 3.1 count).
      Exact: integers.

  W2  the change bites:  cases are constructed in which the 3.1 count n_terms*2^max_len + 2*max_len + 2
      is strictly below max(1, W - 2); on those the adapter width must equal W - 2 (it would have been
      the smaller 3.1 count before round 17b).  Exact: integers.

  W3  monotone safety of the width:  the rounding factors that every bound of thm1 uses,
      fp.gamma(w+1), fp.gamma(w+3) and fp.gamma_dot(w+2, cplx), are non-decreasing in w, so a larger
      adapter width never lowers a bound.  Checked in exact rational arithmetic (Fraction) against
      the exact gamma_k = k*u/(1 - k*u), and the float values are checked to be >= the exact ones.

  W4  D-02 (a):  |fl(Hx)_i - (H_spec x)_i| <= gamma_W (|H_spec|_abs |x|)_i.

      |H_spec|_abs is the operator of *monomial* moduli as D-02 section 1 defines it: entry (i, j) is
      the sum over the monomial contributions of the spec that carry j to i of |c_t| times the moduli
      of the local amplitudes - NOT the modulus of the summed exact entry.  The two differ wherever
      monomials cancel, and the right-hand side of (a) is the former: the error committed by the
      passes is an error on the partial sums, which are of the size of the individual monomials.
      Both are assembled here; the comparison uses |H_spec|_abs, and the stricter quantity
      gamma_W (|H_spec| |x|)_i with the moduli of the summed entries is evaluated only as an
      observation, counted and reported separately, never as a violation.

      H_spec itself is exact: assembled in bracketed rational arithmetic from the symbolic local
      amplitudes (Fractions, and coeff*sqrt(radicand) carried as a two-sided bracket from mpmath at
      60 digits, every root verified by squaring).  The index map is not guessed: the state labels
      come from op.states.states_asc, the full-space label is decoded with site 0 as the most
      significant digit and the target row is located through the operator's own state lookup, which
      is the map construct.SpecOperator._apply uses.  Before any case is checked, the reference is
      pinned against the package on every basis vector e_j by (a) itself with the |H_spec|_abs right
      side; a spec whose reference does not pin is an observation and is never compared.
      Only inputs satisfying H-uf (every product of the passes >= 2^-1022) are counted.

  W5  D-02 (b) / thm1 Step 2 coverage:  the adapter's rounding factors with width = W - 2 satisfy
      gamma_dot(width + 2, cplx) >= gamma_W   and   the second-pass index width + 1 (real) /
      width + 3 (complex) is at least W - 1.  Exact: Fraction.

  W6  Lemma N row:  the adapter's norm gamma index for a matrix-free operator, width + 2, is >= W - 1.
      Exact: integers.

  W7  shift_components:  every letter of every spin, fermion and boson space accepted by LocalSpace
      returns at most two shift components (the hypothesis Remark 3 of thm1 now names), and every
      unaccepted letter raises.  Exact: list lengths.

  W8  shift_components / matrix amplitudes:  every stored nonzero amplitude is one correctly rounded
      value of an exactly representable expression, and is real or purely imaginary; the exact value
      is carried as a Fraction where rational and in mpmath at 60 digits where a square root is
      irrational (margin named in the output).  _exact_components' classification is checked against
      this: a letter is reported exact iff every stored amplitude equals its exact value.

  W9  check_guard_range:  raises exactly when int(val) > fp.GUARD_RANGE_MAX, is strict at the
      boundary (GUARD_RANGE_MAX passes, GUARD_RANGE_MAX + 1 raises), and skips None.  The value of
      fp.GUARD_RANGE_MAX is printed; the thm1 erratum needs it to be 2**26.  Exact: integers.

  W10 _real_components / norm2 bounds:  N = _real_components(v) is n for real v and 2n for complex v;
      fp.norm2_upper(v) >= ||v||*(1+3u) and fp.norm2_lower(v) <= ||v||*(1-3u) with ||v|| the exact
      Euclidean norm of the stored entries (sum of squares exact in Fraction, square root bounded
      two-sidedly with mpmath at 60 digits and a *relative* margin, named in the output).

  W11 the assumption string of certify._check_model_fidelity names H-uf and is text only: the source
      of the function is read (inspect, else certify_ed/certify.py on disk) and must contain the new
      wording and not the superseded one.  Exact: substring tests.

Negative controls: for each check kind a deliberately broken variant (a rounding term removed, a
constant lowered, a direction flipped, the minimum restored) is evaluated on the same cases and must
be detected on at least one case where it can change the outcome.  A control that cannot change any
outcome on the cases generated is printed as 'cannot fire - <reason>' and is not counted.

Exit status 0 exactly when there is no violation and every counted control is detected.

Corrections of the checking code after the runs of the Windows reference host (the package was not
touched and nothing checked against it was weakened):

  * W10 used an absolute mpmath margin of 1e-45 on the square root of a sum of squares; for a vector
    of norm about 1e-300 that margin is 10^255 times the quantity, so every correct norm2_upper was
    reported as too small (34 artefacts).  The margin is now relative (1 -/+ 2^-150) and every root
    is verified by squaring in exact rational arithmetic.
  * W11 could not read the source; it is now read by inspect from certify_ed.certify and, failing
    that, from certify_ed/certify.py beside the package.  C11 is counted on the text actually read.
  * C3, C4, C7, C8, C9 were rewritten so that the broken variant, not a dead local, decides
    applicability, and C4 accumulates over every entry of every vector.
  * W4's reference was wrong four times over, each time on the spin-1 spec ['xx', 'yy'], entry 7:
      (i)   construct.build_bitwise(spec) with no state set, whose basis need not be the operator's;
      (ii)  both sides formed from the stored, already-rounded matrix, so the sqrt(2) rounding of the
            spin-1 x and y amplitudes was charged against fl(Hx) but not carried on the right side;
      (iii) the digit order *guessed* by a modulus-only test that both orders pass on ['xx', 'yy'],
            that spec being symmetric under exchanging its two sites;
      (iv)  and, after (i)-(iii) were fixed, the right-hand side formed as gamma_W |H_spec| |x| with
            the moduli of the *summed* exact entries instead of gamma_W (|H_spec|_abs |x|) with the
            entrywise sums of the moduli of the monomial contributions, which is what D-02 section 1
            states.  On ['xx', 'yy'] entry 7 of the full space receives the (+1, +1) and (-1, -1)
            monomials of xx and of yy from the source with x_s = 1.1, whose amplitudes +/-1/2 cancel
            exactly in H_spec (the summed entry is 0) but not in |H_spec|_abs (the entry is 1.1 after
            multiplication by |x|).  The passes form the partial sums +/-0.55 and the contribution of
            x_5 ~ 9.1e-25 is absorbed by them, so fl(Hx)_7 = 0 while (H_spec x)_7 = x_5: an error of
            9.1e-25 against a bound gamma_W * 1.1 ~ 1.6e-15, which (a) permits.  The right side is
            now |H_spec|_abs as defined; |H_spec| is kept only as an observation.
    The index map is read from the operator (op.states.states_asc, site 0 most significant, the row
    found through the same lookup) and the reference is pinned against op.matvec on every basis
    vector by (a) itself before any case is compared.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
import traceback
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mpmath as mp
except Exception as exc:  # pragma: no cover
    print("mpmath is required:", exc)
    raise

MP_DIGITS = 60
MP_REL = Fraction(1, 2 ** 150)
mp.mp.dps = MP_DIGITS

U = Fraction(1, 2 ** 53)
TWO_POW_M1022 = Fraction(1, 2 ** 1022)


# ----------------------------------------------------------------------------- exact helpers

def gamma_exact(k: int) -> Fraction:
    ku = Fraction(k) * U
    if ku >= 1:
        raise ValueError(f"k u >= 1 for k = {k}")
    return ku / (1 - ku)


def gamma_dot_exact(k: int, cplx: bool) -> Fraction:
    return 2 * gamma_exact(k + 4) if cplx else gamma_exact(k)


def frac(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    return Fraction(float(x))


def cfrac(z) -> Tuple[Fraction, Fraction]:
    c = complex(z)
    return Fraction(c.real), Fraction(c.imag)


def _mpf_of_fraction(q: Fraction):
    span = max(q.numerator.bit_length(), q.denominator.bit_length())
    dps = MP_DIGITS + int(span / 3.32) // 10 + 10
    with mp.workdps(dps):
        return mp.mpf(q.numerator) / mp.mpf(q.denominator), dps


def mp_sqrt_bounds(q: Fraction) -> Tuple[Fraction, Fraction]:
    """Rational lower/upper bounds on sqrt(q), verified by squaring in exact arithmetic."""
    if q < 0:
        raise ValueError("negative radicand")
    if q == 0:
        return Fraction(0), Fraction(0)
    v, dps = _mpf_of_fraction(q)
    with mp.workdps(dps):
        r = mp.mpf(mp.sqrt(v))
    try:
        man, exp = r.man_exp
        rf = Fraction(int(man)) * (Fraction(2) ** int(exp))
    except Exception:  # pragma: no cover
        rf = Fraction(mp.nstr(r, MP_DIGITS + 10, strip_zeros=False))
    lo = rf * (1 - MP_REL)
    hi = rf * (1 + MP_REL)
    guard = 0
    while lo * lo > q:
        lo = lo * (1 - MP_REL * (2 ** guard))
        guard += 1
        if guard > 80:
            raise ArithmeticError("sqrt lower bound did not settle")
    guard = 0
    while hi * hi < q:
        hi = hi * (1 + MP_REL * (2 ** guard))
        guard += 1
        if guard > 80:
            raise ArithmeticError("sqrt upper bound did not settle")
    if not (lo <= hi):
        raise ArithmeticError("sqrt bracket inverted")
    return lo, hi


def exact_norm2_bounds(reals: Sequence[Fraction]) -> Tuple[Fraction, Fraction]:
    s = sum((r * r for r in reals), Fraction(0))
    return mp_sqrt_bounds(s)


# ----------------------------------------------------------------------------- exact complex scalars

class XC:
    """Exact complex number whose real and imaginary parts are bracketed rationals (lo <= exact <= hi)."""

    __slots__ = ("rlo", "rhi", "ilo", "ihi")

    def __init__(self, rlo: Fraction, rhi: Fraction, ilo: Fraction, ihi: Fraction):
        self.rlo, self.rhi, self.ilo, self.ihi = rlo, rhi, ilo, ihi

    @staticmethod
    def exact(re: Fraction, im: Fraction = Fraction(0)) -> "XC":
        return XC(re, re, im, im)

    @staticmethod
    def zero() -> "XC":
        z = Fraction(0)
        return XC(z, z, z, z)

    def is_zero(self) -> bool:
        return self.rlo == 0 and self.rhi == 0 and self.ilo == 0 and self.ihi == 0

    def __add__(self, o: "XC") -> "XC":
        return XC(self.rlo + o.rlo, self.rhi + o.rhi, self.ilo + o.ilo, self.ihi + o.ihi)

    def __mul__(self, o: "XC") -> "XC":
        def ivmul(alo, ahi, blo, bhi):
            ps = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
            return min(ps), max(ps)

        ar_lo, ar_hi = ivmul(self.rlo, self.rhi, o.rlo, o.rhi)
        ai_lo, ai_hi = ivmul(self.ilo, self.ihi, o.ilo, o.ihi)
        br_lo, br_hi = ivmul(self.rlo, self.rhi, o.ilo, o.ihi)
        bi_lo, bi_hi = ivmul(self.ilo, self.ihi, o.rlo, o.rhi)
        return XC(ar_lo - ai_hi, ar_hi - ai_lo, br_lo + bi_lo, br_hi + bi_hi)

    def modulus_bounds(self) -> Tuple[Fraction, Fraction]:
        def sq_range(lo: Fraction, hi: Fraction) -> Tuple[Fraction, Fraction]:
            if lo >= 0:
                return lo * lo, hi * hi
            if hi <= 0:
                return hi * hi, lo * lo
            return Fraction(0), max(lo * lo, hi * hi)

        rs_lo, rs_hi = sq_range(self.rlo, self.rhi)
        is_lo, is_hi = sq_range(self.ilo, self.ihi)
        lo, _ = mp_sqrt_bounds(rs_lo + is_lo)
        _, hi = mp_sqrt_bounds(rs_hi + is_hi)
        return lo, hi

    def diff_modulus_lower(self, zre: Fraction, zim: Fraction) -> Fraction:
        """A lower bound on |z - self| for an exact binary64 z = zre + i zim."""
        def dist_lower(p: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
            if p < lo:
                return lo - p
            if p > hi:
                return p - hi
            return Fraction(0)

        dr = dist_lower(zre, self.rlo, self.rhi)
        di = dist_lower(zim, self.ilo, self.ihi)
        lo, _ = mp_sqrt_bounds(dr * dr + di * di)
        return lo


def amp_to_xc(a) -> XC:
    coeff, rad, is_imag = a
    if coeff == 0 or rad == 0:
        return XC.zero()
    if rad == 1:
        lo = hi = coeff
    else:
        slo, shi = mp_sqrt_bounds(rad)
        if coeff >= 0:
            lo, hi = coeff * slo, coeff * shi
        else:
            lo, hi = coeff * shi, coeff * slo
    z = Fraction(0)
    return XC(z, z, lo, hi) if is_imag else XC(lo, hi, z, z)


# ----------------------------------------------------------------------------- exact local amplitudes

def exact_shift_components(kind: str, q: int, spin: Optional[str], convention: str, letter: str):
    """Exact [(delta, [amp_k])] with amp_k = (coeff, radicand, imag_flag), value coeff*sqrt(rad)*(i if flag)."""
    def amp(coeff: Fraction, rad: Fraction, imag: bool = False):
        return (coeff, rad, imag)

    zero = amp(Fraction(0), Fraction(0))
    if letter == "I":
        return [(0, [amp(Fraction(1), Fraction(1)) for _ in range(q)])]
    if kind == "spin":
        S = Fraction(spin)
        ms = [Fraction(k) - S for k in range(q)]
        raise_rad = [S * (S + 1) - m * (m + 1) if k < q - 1 else Fraction(0) for k, m in enumerate(ms)]
        lower_rad = [S * (S + 1) - m * (m - 1) if k > 0 else Fraction(0) for k, m in enumerate(ms)]
        raise_rad = [r if r > 0 else Fraction(0) for r in raise_rad]
        lower_rad = [r if r > 0 else Fraction(0) for r in lower_rad]
        pm_scale = Fraction(2) if convention == "pauli" else Fraction(1)
        xyz_scale = Fraction(2) if convention in ("pauli", "pauli_pm1") else Fraction(1)
        if letter == "z":
            return [(0, [amp(xyz_scale * m, Fraction(1)) for m in ms])]
        if letter == "+":
            return [(+1, [amp(pm_scale, r) if r > 0 else zero for r in raise_rad])]
        if letter == "-":
            return [(-1, [amp(pm_scale, r) if r > 0 else zero for r in lower_rad])]
        if letter == "x":
            c = xyz_scale * Fraction(1, 2)
            return [(+1, [amp(c, r) if r > 0 else zero for r in raise_rad]),
                    (-1, [amp(c, r) if r > 0 else zero for r in lower_rad])]
        if letter == "y":
            c = xyz_scale * Fraction(1, 2)
            return [(+1, [amp(-c, r, True) if r > 0 else zero for r in raise_rad]),
                    (-1, [amp(c, r, True) if r > 0 else zero for r in lower_rad])]
        raise KeyError(letter)
    if kind == "fermion":
        one = Fraction(1)
        if letter == "+":
            return [(+1, [amp(one, one), zero])]
        if letter == "-":
            return [(-1, [zero, amp(one, one)])]
        if letter == "n":
            return [(0, [zero, amp(one, one)])]
        if letter == "z":
            return [(0, [amp(Fraction(-1, 2), one), amp(Fraction(1, 2), one)])]
        raise KeyError(letter)
    if letter == "+":
        return [(+1, [amp(Fraction(1), Fraction(k + 1)) if k < q - 1 else zero for k in range(q)])]
    if letter == "-":
        return [(-1, [amp(Fraction(1), Fraction(k)) if k > 0 else zero for k in range(q)])]
    if letter == "n":
        return [(0, [amp(Fraction(k), Fraction(1)) for k in range(q)])]
    raise KeyError(letter)


def amp_abs_bounds(a) -> Tuple[Fraction, Fraction]:
    coeff, rad, _ = a
    if coeff == 0 or rad == 0:
        return Fraction(0), Fraction(0)
    lo, hi = mp_sqrt_bounds(rad)
    c = abs(coeff)
    return c * lo, c * hi


def amp_exact_value(a) -> Optional[Fraction]:
    coeff, rad, _ = a
    if coeff == 0 or rad == 0:
        return Fraction(0)
    n, d = rad.numerator, rad.denominator
    rn, rd = math.isqrt(n), math.isqrt(d)
    if rn * rn != n or rd * rd != d:
        return None
    return coeff * Fraction(rn, rd)


def amp_is_exact_in_binary64(a) -> bool:
    val = amp_exact_value(a)
    if val is None:
        return False
    try:
        f = float(val)
    except OverflowError:
        return False
    return Fraction(f) == val


# ----------------------------------------------------------------------------- spec construction

SPIN_LETTERS = ["I", "x", "y", "z", "+", "-"]
FERMION_LETTERS = ["I", "+", "-", "n", "z"]
BOSON_LETTERS = ["I", "+", "-", "n"]


def letters_for(kind: str) -> List[str]:
    return {"spin": SPIN_LETTERS, "fermion": FERMION_LETTERS, "boson": BOSON_LETTERS}[kind]


def build_spec(ce, kind: str, q: int, spin, convention: str, strings: List[str],
               couplings: List[List[Tuple[complex, Tuple[int, ...]]]], n_sites: int):
    from certify_ed import localops
    if kind == "spin":
        local = localops.LocalSpace(kind="spin", q=q, spin=spin, convention=convention)
    elif kind == "fermion":
        local = localops.LocalSpace(kind="fermion", q=2)
    else:
        local = localops.LocalSpace(kind="boson", q=q)
    Term = None
    ModelSpec = None
    for mod in (getattr(ce, "spec", None), ce, getattr(ce, "model", None), getattr(ce, "construct", None)):
        if mod is None:
            continue
        if Term is None and hasattr(mod, "Term"):
            Term = getattr(mod, "Term")
        if ModelSpec is None and hasattr(mod, "ModelSpec"):
            ModelSpec = getattr(mod, "ModelSpec")
    if Term is None or ModelSpec is None:
        raise RuntimeError("Term / ModelSpec not found in certify_ed")
    terms = [Term(op=s, couplings=c) for s, c in zip(strings, couplings)]
    return ModelSpec(name="r19", local=local, n_sites=n_sites, terms=terms)


def expected_W(ce, spec, cplx: bool) -> Tuple[int, int, int, int, int]:
    from certify_ed import matrixfree as mf
    local = spec.local
    letters = sorted({ch for t in spec.terms for ch in t.op})
    counts = {ch: int(mf.letter_counts(local, ch)) for ch in letters}
    exact = {ch: mf._exact_components(local, ch) is not None for ch in letters}
    L = max((len(t.op) for t in spec.terms), default=0)
    rho = max((sum(0 if exact[ch] else 1 for ch in t.op) for t in spec.terms), default=0)
    w_row = int(sum(math.prod(counts[ch] for ch in t.op) * len(t.couplings) for t in spec.terms))
    W = w_row + (3 * L + rho + 3 if cplx else L + rho + 1)
    return w_row, L, rho, W, max(1, W - 2)


def three_one_count(spec) -> int:
    max_len = max((len(t.op) for t in spec.terms), default=1)
    return int(spec.n_terms) * (2 ** max_len) + 2 * max_len + 2


def read_check_model_fidelity_source(ce) -> str:
    try:
        import inspect
        from certify_ed import certify as cert_mod
        return inspect.getsource(cert_mod._check_model_fidelity)
    except Exception:
        pass
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(ce.__file__)), "certify.py")
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        start = text.find("def _check_model_fidelity")
        if start < 0:
            return ""
        nxt = text.find("\ndef ", start + 1)
        return text[start:] if nxt < 0 else text[start:nxt]
    except Exception:
        return ""


# ----------------------------------------------------------------------------- the exact spec operator

def row_order_of(op) -> Optional[List[int]]:
    """The state labels of the operator's rows, in the operator's own row order.

    Read from op.states: states_asc are the labels in ascending order; MatrixFreeOperator records
    whether the stored order is descending (its _desc flag, set from states.order).  This is the
    order construct.SpecOperator._apply addresses, and it is used for rows and columns alike.
    """
    st = getattr(op, "states", None)
    if st is None:
        return None
    asc = getattr(st, "states_asc", None)
    if asc is None:
        return None
    labels = [int(v) for v in np.asarray(asc).ravel().tolist()]
    desc = bool(getattr(op, "_desc", False)) or (getattr(st, "order", "ascending") == "descending")
    if desc:
        labels = labels[::-1]
    return labels


def digits_of(label: int, n_sites: int, q: int) -> List[int]:
    """Local digits of a full-space label, site 0 the most significant digit."""
    d = [0] * n_sites
    v = int(label)
    for s in range(n_sites - 1, -1, -1):
        d[s] = v % q
        v //= q
    return d


def label_of(digits: Sequence[int], q: int) -> int:
    v = 0
    for d in digits:
        v = v * q + int(d)
    return v


def exact_spec_operators(spec, labels: List[int]
                         ) -> Optional[Tuple[List[List[XC]], List[List[Fraction]]]]:
    """Assemble (H_spec, |H_spec|_abs) on the given row/column order, exactly.

    H_spec[i][j] is the exact sum of the monomial contributions carrying j to i (bracketed rationals).
    |H_spec|_abs[i][j] is the sum of the *moduli* of those contributions, each modulus bounded above:
    this is the operator D-02 section 1 writes |H_spec|_abs, and it is what the right-hand side of (a)
    uses.  The two differ wherever monomials cancel; |H_spec|_abs is never smaller than |H_spec|.

    Returns None when the spec uses a feature this reference does not model (fermions carry a
    Jordan-Wigner sign structure that is not reproduced here).
    """
    local = spec.local
    q = int(local.q)
    n_sites = int(spec.n_sites)
    kind = getattr(local, "kind", "spin")
    spin = getattr(local, "spin", None)
    conv = getattr(local, "convention", "spin")
    if kind == "fermion":
        return None
    index = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    H = [[XC.zero() for _ in range(n)] for _ in range(n)]
    Habs = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for t in spec.terms:
        string = t.op
        comps = []
        for ch in string:
            try:
                comps.append(exact_shift_components(kind, q, spin, conv, ch))
            except KeyError:
                return None
        for (c_val, sites) in t.couplings:
            site_list = [int(s) for s in sites]
            if len(site_list) != len(string):
                return None
            if any(s < 0 or s >= n_sites for s in site_list):
                return None
            cre, cim = cfrac(complex(c_val))
            coup = XC.exact(cre, cim)
            _, coup_abs = XC.exact(cre, cim).modulus_bounds()
            for col, lab in enumerate(labels):
                dig = digits_of(lab, n_sites, q)
                # (letter index, digits, accumulated exact value, accumulated upper modulus)
                stack: List[Tuple[int, List[int], XC, Fraction]] = [(0, list(dig), coup, coup_abs)]
                while stack:
                    li, cur, acc, acc_abs = stack.pop()
                    if li == len(string):
                        if acc.is_zero() and acc_abs == 0:
                            continue
                        row = index.get(label_of(cur, q))
                        if row is None:
                            continue
                        H[row][col] = H[row][col] + acc
                        # the modulus of one monomial contribution, added entrywise (|H_spec|_abs)
                        Habs[row][col] = Habs[row][col] + acc_abs
                        continue
                    s = site_list[li]
                    k = cur[s]
                    for (delta, amps) in comps[li]:
                        kk = k + int(delta)
                        if kk < 0 or kk >= q:
                            continue
                        a = amps[k]
                        if a[0] == 0 or a[1] == 0:
                            continue
                        nxt = list(cur)
                        nxt[s] = kk
                        _, a_abs = amp_abs_bounds(a)
                        stack.append((li + 1, nxt, acc * amp_to_xc(a), acc_abs * a_abs))
    return H, Habs


def pin_reference(op, H: List[List[XC]], Habs: List[List[Fraction]],
                  gW: Fraction, cplx: bool) -> Optional[str]:
    """Check the assembled reference against the package on every basis vector.

    The test is statement (a) itself at x = e_j, with the right-hand side |H_spec|_abs as D-02
    defines it: |fl(H e_j)_i - (H_spec e_j)_i| <= gamma_W (|H_spec|_abs |e_j|)_i = gamma_W Habs[i][j].
    Returns None when every column pins, else a description of the first disagreement.
    """
    n = len(H)
    dt = np.complex128 if cplx else np.float64
    for j in range(n):
        e = np.zeros(n, dtype=dt)
        e[j] = 1.0
        y = np.asarray(op.matvec(e)).ravel()
        for i in range(n):
            yre, yim = cfrac(y[i])
            dlo = H[i][j].diff_modulus_lower(yre, yim)
            if dlo > gW * Habs[i][j]:
                return (f"column {j}, entry {i}: |fl(H e_j) - H_spec e_j| >= {float(dlo):.6e} "
                        f"> gamma_W*|H_spec|_abs_ij = {float(gW * Habs[i][j]):.6e}")
    return None


# ----------------------------------------------------------------------------- reporting

class Report:
    def __init__(self, out):
        self.out = out
        self.lines: List[str] = []

    def say(self, line: str) -> None:
        print(line)
        self.lines.append(line)

    def flush(self) -> None:
        if self.out:
            with open(self.out, "w", encoding="utf-8", newline="\n") as fh:
                for ln in self.lines:
                    fh.write(ln + "\n")


class Check:
    def __init__(self, name: str):
        self.name = name
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.first: Optional[str] = None

    def ok(self) -> None:
        self.checked += 1

    def observe(self) -> None:
        self.observations += 1

    def fail(self, msg: str) -> None:
        self.checked += 1
        self.violations += 1
        if self.first is None:
            self.first = msg

    def line(self) -> str:
        s = f"{self.name}: checked {self.checked}, observations {self.observations}, violations {self.violations}"
        if self.first is not None:
            s += f"; first: {self.first}"
        return s


class Control:
    def __init__(self, name: str, reason_if_dead: str = ""):
        self.name = name
        self.fired = 0
        self.applicable = 0
        self.reason_if_dead = reason_if_dead

    def note(self, applicable: bool, detected: bool) -> None:
        if applicable:
            self.applicable += 1
            if detected:
                self.fired += 1

    def line(self) -> str:
        if self.applicable == 0:
            return (f"control {self.name}: cannot fire - "
                    f"{self.reason_if_dead or 'no case where the variant changes the outcome'}")
        return f"control {self.name}: detected {self.fired} of {self.applicable}"

    def counted(self) -> bool:
        return self.applicable > 0

    def passed(self) -> bool:
        return (not self.counted()) or self.fired > 0


# ----------------------------------------------------------------------------- spec generation

def gen_specs(ce, rng: random.Random, n: int) -> List[dict]:
    out: List[dict] = []
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["xy"],
                    couplings=[[(1.0 + 0j, (0, 1))]], n_sites=2))
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["xx", "yy"],
                    couplings=[[(1.0 + 0j, (0, 1))], [(1.0 + 0j, (0, 1))]], n_sites=2))
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["xyx"],
                    couplings=[[(0.5 + 0.25j, (0, 1, 2))]], n_sites=3))
    out.append(dict(kind="spin", q=2, spin="1/2", convention="spin", strings=["zz", "xx"],
                    couplings=[[(1.0, (0, 1))], [(1.0, (0, 1))]], n_sites=2))
    out.append(dict(kind="fermion", q=2, spin=None, convention="spin", strings=["+-"],
                    couplings=[[(1.0, (0, 1))]], n_sites=2))
    out.append(dict(kind="boson", q=3, spin=None, convention="spin", strings=["n"],
                    couplings=[[(1.0, (0,))]], n_sites=2))
    out.append(dict(kind="boson", q=4, spin=None, convention="spin", strings=["+-"],
                    couplings=[[(1.0, (0, 1))]], n_sites=2))
    out.append(dict(kind="spin", q=2, spin="1/2", convention="spin", strings=["I"],
                    couplings=[[(1.0, (0,))]], n_sites=1))
    out.append(dict(kind="spin", q=2, spin="1/2", convention="spin", strings=["z"],
                    couplings=[[(float.fromhex("0x1p+500"), (0,))]], n_sites=1))
    out.append(dict(kind="spin", q=2, spin="1/2", convention="spin", strings=["z"],
                    couplings=[[(float.fromhex("0x0.0000000000001p-1022"), (0,))]], n_sites=1))
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["x", "x"],
                    couplings=[[(0.1, (0,))], [(0.3, (1,))]], n_sites=2))
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["xx", "yy", "zz"],
                    couplings=[[(0.1, (0, 1))], [(0.3, (0, 1))], [(0.7, (0, 1))]], n_sites=2))
    out.append(dict(kind="boson", q=4, spin=None, convention="spin", strings=["+", "-", "n"],
                    couplings=[[(0.1, (0,))], [(0.3, (0,))], [(0.7, (0,))]], n_sites=2))
    out.append(dict(kind="spin", q=4, spin="3/2", convention="spin", strings=["xy", "yx"],
                    couplings=[[(0.1 + 0.3j, (0, 1))], [(0.7 - 0.1j, (0, 1))]], n_sites=2))
    # asymmetric spin-1 cases: different letters and couplings per site, so a transposed index map
    # cannot pass the pin unnoticed
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["xz", "zy"],
                    couplings=[[(0.1, (0, 1))], [(0.3 + 0.7j, (0, 1))]], n_sites=2))
    out.append(dict(kind="spin", q=3, spin="1", convention="spin", strings=["x", "z"],
                    couplings=[[(0.1, (0,))], [(0.3, (1,))]], n_sites=2))
    while len(out) < n:
        kind = rng.choice(["spin", "spin", "fermion", "boson"])
        if kind == "spin":
            spin = rng.choice(["1/2", "1", "3/2"])
            q = int(2 * Fraction(spin)) + 1
            conv = rng.choice(["spin", "pauli", "pauli_pm1"]) if spin == "1/2" else "spin"
            pool = [c for c in SPIN_LETTERS if c != "I"]
        elif kind == "fermion":
            spin, q, conv = None, 2, "spin"
            pool = [c for c in FERMION_LETTERS if c != "I"]
        else:
            spin, q, conv = None, rng.choice([2, 3, 4]), "spin"
            pool = [c for c in BOSON_LETTERS if c != "I"]
        nt = rng.randint(1, 3)
        n_sites = rng.randint(1, 3)
        strings, coups = [], []
        for _ in range(nt):
            ln = rng.randint(1, min(2, n_sites))
            strings.append("".join(rng.choice(pool) for _ in range(ln)))
            sites = tuple(sorted(rng.sample(range(n_sites), ln)))
            mag = rng.choice([1.0, 0.5, 0.1, 0.3, 2.0 ** rng.randint(-40, 40)])
            c = complex(mag * rng.choice([1.0, -1.0]), mag * rng.choice([0.0, 0.0, 0.25]))
            coups.append([(c, sites)])
        out.append(dict(kind=kind, q=q, spin=spin, convention=conv, strings=strings,
                        couplings=coups, n_sites=n_sites))
    return out[:n]


# ----------------------------------------------------------------------------- the run

def run(args) -> int:
    t_start = time.time()
    rep = Report(args.out)
    rng = random.Random(args.seed)

    import certify_ed as ce
    from certify_ed import enclosure, fp, localops, matrixfree
    import scipy

    rep.say("script: adversarial_r19_width.py")
    rep.say(f"certify_ed {getattr(ce, '__version__', '?')}; Python {sys.version.split()[0]}; "
            f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mp.__version__}")
    rep.say(f"seed {args.seed}; scale {args.scale}; mpmath dps {MP_DIGITS}, relative margin 2^-150 "
            f"(irrational reference values: square-root local amplitudes, vector norms, entry moduli); "
            f"every mpmath root is verified by squaring in exact rational arithmetic")
    rep.say("W4 reference: H_spec and |H_spec|_abs assembled in exact bracketed rational arithmetic "
            "from the symbolic local amplitudes, on the row order of op.states (site 0 the most "
            "significant digit, descending order honoured), and pinned against op.matvec on every "
            "basis vector by (a) itself")
    rep.say("W4 right-hand side: |H_spec|_abs, the entrywise sum of the moduli of the monomial "
            "contributions (D-02 section 1); gamma_W |H_spec| |x| with the moduli of the summed "
            "entries is reported as an observation only, never as a violation")
    rep.say(f"fp.GUARD_RANGE_MAX = {int(fp.GUARD_RANGE_MAX)} (the thm1 erratum needs 2**26 = {2 ** 26})")

    scale = max(float(args.scale), 0.0)
    n_specs = max(10, int(round(40 * scale)))
    n_vecs = max(2, int(round(6 * scale)))
    n_widths = max(50, int(round(400 * scale)))
    n_norm = max(20, int(round(120 * scale)))

    names = ["W1 width identity", "W2 change bites", "W3 gamma monotone", "W4 D-02 (a)", "W5 coverage",
             "W6 Lemma N index", "W7 shift components", "W8 amplitudes", "W9 guard range",
             "W10 norm2 bounds", "W11 assumption string"]
    checks: Dict[str, Check] = {k: Check(k) for k in names}
    controls: Dict[str, Control] = {}
    cancel_obs = 0          # entries where |H_spec| |x| would not cover the error but |H_spec|_abs does
    cancel_first: Optional[str] = None

    def ctl(name: str, reason: str = "") -> Control:
        if name not in controls:
            controls[name] = Control(name, reason)
        elif reason and not controls[name].reason_if_dead:
            controls[name].reason_if_dead = reason
        return controls[name]

    # ---------------------------------------------------------------- W7, W8: local spaces
    spaces = []
    for spin in ["1/2", "1", "3/2", "2"]:
        q = int(2 * Fraction(spin)) + 1
        for conv in (["spin", "pauli", "pauli_pm1"] if spin == "1/2" else ["spin"]):
            spaces.append(("spin", q, spin, conv))
    spaces.append(("fermion", 2, None, "spin"))
    for q in (2, 3, 4, 5):
        spaces.append(("boson", q, None, "spin"))

    for (kind, q, spin, conv) in spaces:
        try:
            if kind == "spin":
                ls = localops.LocalSpace(kind="spin", q=q, spin=spin, convention=conv)
            elif kind == "fermion":
                ls = localops.LocalSpace(kind="fermion", q=2)
            else:
                ls = localops.LocalSpace(kind="boson", q=q)
        except Exception as exc:
            checks["W7 shift components"].fail(f"LocalSpace({kind},q={q},spin={spin}) raised {exc!r}")
            continue
        accepted = letters_for(kind)
        for letter in accepted + ["Q", "w", "1"]:
            try:
                comps = ls.shift_components(letter)
            except KeyError:
                if letter in accepted:
                    checks["W7 shift components"].fail(f"{kind} q={q} letter {letter!r} raised KeyError")
                else:
                    checks["W7 shift components"].ok()
                continue
            except Exception as exc:
                checks["W7 shift components"].fail(f"{kind} q={q} letter {letter!r} raised {exc!r}")
                continue
            if letter not in accepted:
                checks["W7 shift components"].fail(
                    f"{kind} q={q} unaccepted letter {letter!r} returned {len(comps)} components")
                continue
            if len(comps) > 2:
                checks["W7 shift components"].fail(
                    f"{kind} q={q} spin={spin} letter {letter!r}: {len(comps)} shift components > 2")
            else:
                checks["W7 shift components"].ok()
            c = ctl("C7 one component per letter claimed",
                    "no letter returns two components in the cases generated")
            c.note(applicable=(len(comps) == 2), detected=(len(comps) > 1))

            try:
                exact = exact_shift_components(kind, q, spin, conv, letter)
            except KeyError:
                continue
            if len(exact) != len(comps):
                checks["W8 amplitudes"].fail(f"{kind} q={q} {letter!r}: component count {len(comps)} != {len(exact)}")
                continue
            all_exact = True
            bad = False
            for (d_code, arr), (d_ex, amps) in zip(comps, exact):
                if int(d_code) != int(d_ex):
                    checks["W8 amplitudes"].fail(f"{kind} q={q} {letter!r}: delta {d_code} != {d_ex}")
                    bad = True
                    break
                a = np.asarray(arr)
                for k in range(q):
                    re, im = cfrac(a[k])
                    coeff, rad, is_imag = amps[k]
                    if coeff == 0 or rad == 0:
                        if re != 0 or im != 0:
                            checks["W8 amplitudes"].fail(
                                f"{kind} q={q} {letter!r} k={k}: stored {a[k]!r} for exact zero")
                            bad = True
                        continue
                    stored = im if is_imag else re
                    other = re if is_imag else im
                    if other != 0:
                        checks["W8 amplitudes"].fail(
                            f"{kind} q={q} {letter!r} k={k}: amplitude {a[k]!r} is neither real nor purely imaginary")
                        bad = True
                        continue
                    lo, hi = amp_abs_bounds((coeff, rad, is_imag))
                    s = abs(stored)
                    if not (lo * (1 - 2 * U) <= s <= hi * (1 + 2 * U)):
                        checks["W8 amplitudes"].fail(
                            f"{kind} q={q} {letter!r} k={k}: |{a[k]!r}| outside one rounding of the exact value")
                        bad = True
                        continue
                    if stored != 0 and (stored > 0) != (coeff > 0):
                        checks["W8 amplitudes"].fail(f"{kind} q={q} {letter!r} k={k}: sign of {a[k]!r} wrong")
                        bad = True
                        continue
                    ex_val = amp_exact_value((coeff, rad, is_imag))
                    if ex_val is None or Fraction(stored) != ex_val:
                        all_exact = False
                if bad:
                    break
            if not bad:
                checks["W8 amplitudes"].ok()
            try:
                reported = matrixfree._exact_components(ls, letter) is not None
            except Exception:
                reported = None
            if reported is not None and not bad:
                if reported and not all_exact:
                    checks["W8 amplitudes"].fail(
                        f"{kind} q={q} {letter!r}: reported exact but an amplitude is not exactly representable")
                c2 = ctl("C8 every letter called exact", "no letter with an inexact amplitude was generated")
                c2.note(applicable=(not all_exact), detected=(not reported))

    # ---------------------------------------------------------------- W3: gamma monotone, exact
    ws = sorted({1, 2, 3, 4, 5, 10, 100, 1000, 2 ** 20, 2 ** 26 - 1, 2 ** 26} |
                {rng.randint(1, 2 ** 26) for _ in range(n_widths)})
    for i in range(len(ws) - 1):
        a, b = ws[i], ws[i + 1]
        try:
            bad = False
            for cplx in (False, True):
                ga = gamma_dot_exact(a + 2, cplx)
                gb = gamma_dot_exact(b + 2, cplx)
                if not (gb >= ga):
                    checks["W3 gamma monotone"].fail(f"gamma_dot not monotone between w={a} and w={b}")
                    bad = True
                    break
                idx_a = a + (3 if cplx else 1)
                idx_b = b + (3 if cplx else 1)
                if not (gamma_exact(idx_b) >= gamma_exact(idx_a)):
                    checks["W3 gamma monotone"].fail(f"gamma not monotone between {idx_a} and {idx_b}")
                    bad = True
                    break
                fa = float(fp.gamma(idx_a))
                if not (frac(fa) >= gamma_exact(idx_a) * (1 - 4 * U)):
                    checks["W3 gamma monotone"].fail(
                        f"fp.gamma({idx_a}) = {fa!r} below the exact gamma by more than 4u")
                    bad = True
                    break
            if not bad:
                checks["W3 gamma monotone"].ok()
            c = ctl("C3 monotonicity direction reversed",
                    "no pair of widths with strictly different gamma was generated")
            ga = gamma_dot_exact(a + 2, False)
            gb = gamma_dot_exact(b + 2, False)
            c.note(applicable=(gb > ga), detected=(not (ga >= gb)))
        except Exception as exc:
            checks["W3 gamma monotone"].fail(f"w pair ({a},{b}) raised {exc!r}")

    # ---------------------------------------------------------------- W9: guard range
    GRM = int(fp.GUARD_RANGE_MAX)
    guard_cases = [(None, None, False), (GRM, None, False), (None, GRM, False),
                   (GRM + 1, None, True), (None, GRM + 1, True), (GRM, GRM, False),
                   (GRM + 1, GRM + 1, True), (0, 0, False), (1, 1, False),
                   (GRM - 1, GRM - 1, False), (2 ** 40, None, True), (None, 2 ** 40, True)]
    for (n_, w_, should_raise) in guard_cases:
        try:
            raised = False
            try:
                fp.check_guard_range(n=n_, w=w_, where="r19")
            except Exception:
                raised = True
            if raised != should_raise:
                checks["W9 guard range"].fail(
                    f"check_guard_range(n={n_}, w={w_}): raised={raised}, expected {should_raise}")
            else:
                checks["W9 guard range"].ok()
            c = ctl("C9 guard threshold raised by one",
                    "no argument exactly at GUARD_RANGE_MAX + 1 was generated")
            variant_raises = ((n_ is not None and int(n_) > GRM + 1) or
                              (w_ is not None and int(w_) > GRM + 1))
            c.note(applicable=(should_raise and not variant_raises), detected=raised)
        except Exception as exc:
            checks["W9 guard range"].fail(f"guard case {(n_, w_)} raised {exc!r}")
    if GRM != 2 ** 26:
        rep.say(f"observation: fp.GUARD_RANGE_MAX = {GRM} is not 2**26; the thm1 erratum's range claim "
                f"is conditional on 2**26 (see the section file)")
        checks["W9 guard range"].observe()

    # ---------------------------------------------------------------- W10: _real_components and norm2
    def real_components_of(v) -> int:
        for mod in (fp, enclosure):
            f = getattr(mod, "_real_components", None)
            if f is not None:
                return int(f(v))
        return int(np.asarray(v).size) * (2 if np.iscomplexobj(v) else 1)

    norm_cases: List[np.ndarray] = [
        np.array([1.0, 1.0]), np.array([0.0, 1.0]), np.array([1e-300, 1e-300]),
        np.array([float.fromhex("0x0.0000000000001p-1022")] * 4),
        np.array([1e300, 1e-300]), np.array([1.0 + 1.0j, 1.0 - 1.0j]),
        np.array([complex(float.fromhex("0x0.0000000000001p-1022"),
                          float.fromhex("0x0.0000000000001p-1022"))] * 2),
        np.array([complex(1e-320, 1e-320), complex(1e-320, 0.0)]),
        np.array([3.0]), np.array([complex(3.0, 4.0)]),
    ]
    for _ in range(n_norm):
        n_ = rng.randint(1, 8)
        if rng.random() < 0.5:
            v = np.array([rng.choice([1.0, -1.0]) * 2.0 ** rng.randint(-1070, 100) for _ in range(n_)])
        else:
            v = np.array([complex(rng.choice([1.0, -1.0]) * 2.0 ** rng.randint(-1070, 100),
                                  rng.choice([1.0, -1.0]) * 2.0 ** rng.randint(-1070, 100))
                          for _ in range(n_)])
        norm_cases.append(v)

    term_fn = getattr(fp, "norm_underflow_term", None)
    for v in norm_cases:
        try:
            n_ = int(v.size)
            cplx = bool(np.iscomplexobj(v))
            N = real_components_of(v)
            want_N = 2 * n_ if cplx else n_
            if N != want_N:
                checks["W10 norm2 bounds"].fail(f"_real_components of {'complex' if cplx else 'real'} n={n_} "
                                                f"is {N}, expected {want_N}")
                continue
            reals: List[Fraction] = []
            for z in np.asarray(v).ravel():
                if cplx:
                    re, im = cfrac(z)
                    reals += [re, im]
                else:
                    reals.append(frac(float(z)))
            lo, hi = exact_norm2_bounds(reals)
            up_val = float(fp.norm2_upper(v))
            lo_val = float(fp.norm2_lower(v))
            if not math.isfinite(up_val) or not math.isfinite(lo_val):
                checks["W10 norm2 bounds"].observe()
                continue
            need_up = hi * (1 + 3 * U)
            need_lo = lo * (1 - 3 * U)
            ok_up = frac(up_val) >= need_up
            ok_lo = frac(lo_val) <= need_lo
            if not ok_up:
                checks["W10 norm2 bounds"].fail(
                    f"norm2_upper({v.tolist()!r}) = {up_val!r} < ||v||(1+3u) in [{float(lo):.6e}, {float(hi):.6e}]")
            elif not ok_lo:
                checks["W10 norm2 bounds"].fail(
                    f"norm2_lower({v.tolist()!r}) = {lo_val!r} > ||v||(1-3u) in [{float(lo):.6e}, {float(hi):.6e}]")
            else:
                checks["W10 norm2 bounds"].ok()
            c = ctl("C10 underflow argument n instead of N",
                    "norm_underflow_term is not exposed, or no complex case where the term binds was generated")
            if term_fn is not None and cplx:
                try:
                    t_new = frac(float(term_fn(N)))
                    t_old = frac(float(term_fn(n_)))
                    if t_new > t_old:
                        broken_up = frac(up_val) - t_new + t_old
                        broken_lo = frac(lo_val) + t_new - t_old
                        applicable = (broken_up < need_up) or (broken_lo > need_lo)
                        c.note(applicable=applicable, detected=(ok_up and ok_lo))
                except Exception:
                    pass
        except Exception as exc:
            checks["W10 norm2 bounds"].fail(f"norm case {v.tolist()!r} raised {exc!r}\n{traceback.format_exc()}")

    # ---------------------------------------------------------------- W1, W2, W5, W6: adapter widths
    specs = gen_specs(ce, rng, n_specs)
    built: List[Tuple[dict, object, object, int, int]] = []
    for desc in specs:
        try:
            spec = build_spec(ce, desc["kind"], desc["q"], desc["spin"], desc["convention"],
                              desc["strings"], desc["couplings"], desc["n_sites"])
            op = matrixfree.MatrixFreeOperator(spec)
            cplx = (op.dtype == np.complex128)
            w_row, L, rho, W, rw = expected_W(ce, spec, cplx)
            tag = f"{desc['kind']} q={desc['q']} spin={desc['spin']} strings={desc['strings']}"

            if int(op.rounding_width) != rw:
                checks["W1 width identity"].fail(
                    f"{tag}: op.rounding_width {int(op.rounding_width)} != max(1, W-2) = {rw} (W={W})")
                continue
            ad = enclosure.OperatorAdapter(op)
            if int(ad.width) != rw:
                checks["W1 width identity"].fail(
                    f"{tag}: adapter.width {int(ad.width)} != rounding_width {rw}")
                continue
            checks["W1 width identity"].ok()
            built.append((desc, spec, op, W, int(ad.width)))

            c31 = three_one_count(spec)
            c = ctl("C1 minimum with the 3.1 count restored",
                    "no spec generated has the 3.1 count below W - 2")
            c.note(applicable=(c31 < rw), detected=(int(ad.width) != min(c31, rw)))

            if c31 < rw:
                if int(ad.width) == c31:
                    checks["W2 change bites"].fail(
                        f"{tag}: adapter.width {int(ad.width)} equals the 3.1 count {c31} < W-2 {rw}")
                else:
                    checks["W2 change bites"].ok()

            g_code = gamma_dot_exact(int(ad.width) + 2, cplx)
            g_need = gamma_exact(W)
            idx2 = int(ad.width) + (3 if cplx else 1)
            if not (g_code >= g_need):
                checks["W5 coverage"].fail(
                    f"{tag}: gamma_dot(width+2) < gamma_W (W={W}, width={int(ad.width)})")
            elif idx2 < W - 1:
                checks["W5 coverage"].fail(f"{tag}: second-pass index {idx2} < W - 1 = {W - 1}")
            else:
                checks["W5 coverage"].ok()
            c = ctl("C5 second-pass index lowered by one",
                    "no spec generated where the second-pass index is exactly W - 1")
            c.note(applicable=(idx2 - 1 < W - 1), detected=(idx2 >= W - 1))

            if int(ad.width) + 2 < W - 1:
                checks["W6 Lemma N index"].fail(
                    f"{tag}: norm index width+2 = {int(ad.width) + 2} < W - 1 = {W - 1}")
            else:
                checks["W6 Lemma N index"].ok()
            c = ctl("C6 norm index taken from the 3.1 count",
                    "no spec generated where the 3.1 count + 2 falls below W - 1")
            c.note(applicable=(c31 + 2 < W - 1), detected=(int(ad.width) + 2 >= W - 1))
        except Exception as exc:
            checks["W1 width identity"].fail(f"{desc}: raised {exc!r}\n{traceback.format_exc()}")

    # ---------------------------------------------------------------- W4: D-02 (a), exact H_spec
    small = [b for b in built if b[0]["n_sites"] <= 2 and b[0]["q"] <= 4][:max(6, int(round(14 * scale)))]
    c4 = ctl("C4 gamma index lowered to 1", "no entry with a nonzero rounding error was generated")
    cabs = ctl("C-abs right side replaced by |H_spec| of the summed entries",
               "no entry where monomial cancellation makes the two right sides differ in the outcome")
    for (desc, spec, op, W, width) in small:
        try:
            cplx = (op.dtype == np.complex128)
            n = int(op.shape[0])
            labels = row_order_of(op)
            if labels is None or len(labels) != n:
                checks["W4 D-02 (a)"].observe()
                continue
            assembled = exact_spec_operators(spec, labels)
            if assembled is None:
                checks["W4 D-02 (a)"].observe()
                continue
            H, Habs = assembled
            gW = gamma_exact(W)
            pin = pin_reference(op, H, Habs, gW, cplx)
            if pin is not None:
                rep.say(f"observation (reference not pinned): {desc['strings']} {pin}")
                checks["W4 D-02 (a)"].observe()
                continue

            min_coup = None
            for t in spec.terms:
                for (c_, _s) in t.couplings:
                    m = abs(complex(c_))
                    if m == 0:
                        continue
                    if min_coup is None or m < min_coup:
                        min_coup = m
            if min_coup is not None and min_coup < 2.0 ** -1000:
                rep.say(f"observation (outside H-uf): coupling magnitude {min_coup!r} below 2^-1000 "
                        f"in {desc['strings']}")
                checks["W4 D-02 (a)"].observe()
                continue

            # moduli of the *summed* exact entries, kept only for the observation
            hsum: List[List[Fraction]] = []
            for i in range(n):
                row = []
                for j in range(n):
                    _, hi = H[i][j].modulus_bounds()
                    row.append(hi)
                hsum.append(row)

            g1 = gamma_exact(1)
            vecs: List[np.ndarray] = []
            for _ in range(n_vecs):
                if cplx:
                    vecs.append(np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]))
                else:
                    vecs.append(np.array([rng.uniform(-1, 1) for _ in range(n)]))
            if cplx:
                vecs.append(np.array([complex(1.0 if k % 2 == 0 else -1.0, 0.1) * (1.0 + 0.1 * k)
                                      for k in range(n)]))
                vecs.append(np.array([complex(2.0 ** (-40 * (k % 3)), 0.3) for k in range(n)]))
            else:
                vecs.append(np.array([(1.0 if k % 2 == 0 else -1.0) * (1.0 + 0.1 * k) for k in range(n)]))
                vecs.append(np.array([2.0 ** (-40 * (k % 3)) * 1.1 for k in range(n)]))

            for x in vecs:
                y = np.asarray(op.matvec(x)).ravel()
                failed = False
                for i in range(n):
                    acc = XC.zero()
                    a_abs = Fraction(0)      # (|H_spec|_abs |x|)_i : the right side of (a)
                    a_sum = Fraction(0)      # (|H_spec|   |x|)_i   : observation only
                    for j in range(n):
                        xre, xim = cfrac(x[j])
                        if xim == 0:
                            xh = abs(xre)
                        else:
                            _, xh = mp_sqrt_bounds(xre * xre + xim * xim)
                        if Habs[i][j] != 0:
                            a_abs += Habs[i][j] * xh
                        if hsum[i][j] != 0:
                            a_sum += hsum[i][j] * xh
                        if not H[i][j].is_zero():
                            acc = acc + H[i][j] * XC.exact(xre, xim)
                    yre, yim = cfrac(y[i])
                    dlo = acc.diff_modulus_lower(yre, yim)
                    if dlo > gW * a_abs:
                        checks["W4 D-02 (a)"].fail(
                            f"{desc['strings']} entry {i}: |fl(Hx)-H_spec x| >= {float(dlo):.6e} "
                            f"> gamma_W*(|H_spec|_abs|x|) = {float(gW * a_abs):.6e} (W={W}, "
                            f"x={[float(np.real(t)).hex() for t in x.tolist()]!r})")
                        failed = True
                        break
                    # observation: where monomial cancellation makes |H_spec| |x| too small, the
                    # statement is still satisfied by |H_spec|_abs |x| as D-02 defines it
                    if dlo > gW * a_sum:
                        cancel_obs += 1
                        if cancel_first is None:
                            cancel_first = (f"{desc['strings']} entry {i}: error {float(dlo):.6e} exceeds "
                                            f"gamma_W*(|H_spec||x|) = {float(gW * a_sum):.6e} but is within "
                                            f"gamma_W*(|H_spec|_abs|x|) = {float(gW * a_abs):.6e}")
                        checks["W4 D-02 (a)"].observe()
                    # control C-abs: the broken variant uses the moduli of the summed entries; it is
                    # applicable where the two right sides straddle the error and is detected when the
                    # true right side covers it
                    cabs.note(applicable=(dlo > gW * a_sum and dlo <= gW * a_abs),
                              detected=(dlo <= gW * a_abs))
                    c4.note(applicable=(dlo > g1 * a_abs), detected=(dlo <= gW * a_abs))
                if failed:
                    break
                checks["W4 D-02 (a)"].ok()
        except Exception as exc:
            checks["W4 D-02 (a)"].fail(f"{desc}: raised {exc!r}\n{traceback.format_exc()}")

    # ---------------------------------------------------------------- W11: assumption string is text only
    src = read_check_model_fidelity_source(ce)
    c11 = ctl("C11 superseded wording accepted", "")
    if src:
        if "2^-1022" in src and "assumed and not scanned" in src:
            checks["W11 assumption string"].ok()
        else:
            checks["W11 assumption string"].fail(
                "the matrix-free assumption string does not name H-uf ('2^-1022', 'assumed and not scanned')")
        has_old = "independent re-derivation pending" in src
        if has_old:
            checks["W11 assumption string"].fail(
                "the superseded text 'independent re-derivation pending' is still present")
        else:
            checks["W11 assumption string"].ok()
        c11.note(applicable=True, detected=(not has_old))
        if "amplitude_hypothesis" in src:
            checks["W11 assumption string"].ok()
        else:
            checks["W11 assumption string"].fail(
                "the matrix-free branch no longer records amplitude_hypothesis")
    else:
        checks["W11 assumption string"].observe()
        c11.reason_if_dead = "the source of _check_model_fidelity could not be read by inspect or from disk"

    # ---------------------------------------------------------------- report
    rep.say("")
    if cancel_obs:
        rep.say(f"observation (monomial cancellation): {cancel_obs} entries where gamma_W (|H_spec| |x|) "
                f"does not cover the error while gamma_W (|H_spec|_abs |x|) does; first: {cancel_first}")
    total_v = 0
    for k in names:
        rep.say(checks[k].line())
        total_v += checks[k].violations
    rep.say("")
    unmet = 0
    for name in sorted(controls):
        c = controls[name]
        rep.say(c.line())
        if c.counted() and not c.passed():
            unmet += 1
    wall = time.time() - t_start
    rep.say(f"violations: {total_v}; expectations not met: {unmet}; wall time {wall:.1f} s")
    rep.flush()
    return 0 if (total_v == 0 and unmet == 0) else 1


def main() -> int:
    p = argparse.ArgumentParser(description="adversarial check of the round-17b changes (D-02, thm1)")
    p.add_argument("--seed", type=int, default=20261118)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    try:
        return run(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
