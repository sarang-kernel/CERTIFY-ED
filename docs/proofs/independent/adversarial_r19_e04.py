#!/usr/bin/env python3
"""Adversarial check of the review-round-17b changes of E-04 (certify_ed.sweep) against their statements.

One leg of the further independent re-derivation of E-04 (UNVERIFIED (D-12); not a human check).

What is checked, and how exactly:

  isqrt bound      -- (isqrt(a*b*4^t) + 1) / (b * 2^t) >= sqrt(a/b) is decided in pure integer arithmetic by
                      squaring: with p the numerator over the common denominator b*2^t, the claim is
                      p^2 >= a*b*4^t.  Fully exact, no floating point, no mpmath.

  affinity_defect  -- sweep.affinity_defect is called on real certify_ed.spec.ModelSpec objects (built with
                      ModelSpec.from_static) and its value compared against the exact rational
                      Sigma_t |e_t| * nb_t, where nb_t = sweep.term_norm_bound(...) is the code's own upper
                      bound on ||O_t||_2 (Lemma 4), which is what the proof of part (1) establishes.  |e_t| is
                      irrational when both parts of the residue are nonzero; it is then computed with mpmath at
                      60 significant digits with an explicit downward margin, the reference used in the
                      inequality being mpf(|e_t|) * (1 - 10^-50), strictly below the exact |e_t|.  Where e_t is
                      real or imaginary, |e_t| is an exact Fraction and the comparison is exact.  The cases
                      include residues of order 2^-600 (whose square underflows, where the pre-17b path
                      returned 0), both parts nonzero with a non-square radicand, and sums and products that
                      round.

  matrix_affinity_defect -- the returned value is compared against the exact spectral norm of the exact
                      difference H_b - H_a - dc*H1 of the stored binary64 matrices.  The spectral norm of a
                      rational matrix is irrational, so lambda_max of the exact rational Gram matrix is
                      computed with mpmath at 60 digits after an exact power-of-two rescaling of the whole
                      matrix (which scales the norm exactly and keeps every mpmath conversion inside the
                      exponent range), with the margin (1 - 10^-50) applied downward to the reference.  Only
                      Hermitian inputs count for violations; non-Hermitian inputs lie outside the stated
                      hypothesis and are reported as observations.  The two additive terms of the bound are
                      checked separately against the exact quantities the statement requires them to contain
                      (gamma_3 times the exact row sum of |H_b| + |H_a| + |dc||H1|, and 3 w u_min).

  Lemma 4 / term_norm_bound -- term_norm_bound(spec, op) >= ||O||_2 of the exact string operator, including
                      strings with repeated sites (the new case).  The string operator is assembled exactly in
                      rationals as the product of the single-site embeddings of the stored letter matrices, and
                      its spectral norm taken from the exact rational Gram matrix with the same 60-digit margin.

  Lemma 3' / tube_at -- the *decision* of the separation criterion is checked, not the slack value.  The code
                      decides max(m_lt[i], m_lt[i+1]) + slack < 0 in binary64 with slack = up(B*D) (plus the
                      defects when one is positive); the exact criterion is M + B*D + d_a + d_b < 0 in
                      rationals.  Each case compares the two decisions.  When B*D underflows, up(B*D) can lie
                      below the exact B*D by less than u_min = 2^-1075; that shortfall is recorded as an
                      observation and cannot change the decision, because a sum of two binary64 numbers rounds
                      to a negative float exactly when the exact sum is negative, and a negative binary64 M
                      satisfies M <= -2^-1074, twice the largest possible shortfall.  tube_at's right-side
                      widening is checked as a value, where no such cancellation occurs.

  umin_term, upper_float, mul_up, add_up -- their stated upper-bound postconditions, in exact rationals
                      (u_min = 2^-1075 is dyadic).

Negative controls: for each check kind a deliberately broken variant of the bound (the +1 of the integer square
root dropped, the pre-17b squared path restored, mul_up or add_up replaced by the plain operation, the umin term
dropped or its factor 3 lowered to 1, the rounding term removed, gamma_3 lowered, the defects dropped from the
slack, the row-sum-only pre-round-17 letter bound).  A control counts a case as firable only when the broken
variant can actually change the outcome on that case: the shipped value meets the reference, the variant's value
is strictly below it, and the reference lies in the range where the break flips the verdict.  A control with no
firable case is printed as 'cannot fire -- <reason>' and is not counted.

Exit status 0 exactly when there is no violation inside the stated hypotheses and every counted control is
detected on at least one case where the variant can change the outcome.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import sweep as sw
from certify_ed import fp
from certify_ed import localops
from certify_ed.spec import ModelSpec

MP_DIGITS = 60
MARGIN: Any = None  # set in main(), after the mpmath precision is fixed
UMIN = Fraction(1, 2 ** 1075)
TINIEST = Fraction(1, 2 ** 1074)


# --------------------------------------------------------------------------------------------------------- utils

class Out:
    """Print to stdout and, if asked, to a file (UTF-8, LF)."""

    def __init__(self, path: Optional[str]) -> None:
        self.fh = open(path, "w", encoding="utf-8", newline="\n") if path else None

    def __call__(self, line: str = "") -> None:
        print(line)
        if self.fh is not None:
            self.fh.write(line + "\n")

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


def exact(x) -> Fraction:
    """Exact rational value of a binary64 number."""
    return Fraction(float(x))


def frac_of_complex(z) -> Tuple[Fraction, Fraction]:
    z = complex(z)
    return Fraction(z.real), Fraction(z.imag)


def mpf_of_fraction(f: Fraction):
    """Exact-as-possible mpf of a rational, built from integers so that no intermediate overflows."""
    if f == 0:
        return mpmath.mpf(0)
    return mpmath.mpf(f.numerator) / mpmath.mpf(f.denominator)


def ldexp_safe(mantissa: float, exponent: int) -> float:
    """math.ldexp that never raises (a zero mantissa gives 0.0; an out-of-range exponent saturates)."""
    if mantissa == 0.0:
        return 0.0
    try:
        v = math.ldexp(mantissa, exponent)
    except (OverflowError, ValueError):
        return math.copysign(float(np.finfo(np.float64).max), mantissa) if exponent > 0 else \
            math.copysign(0.0, mantissa)
    if not math.isfinite(v):
        return math.copysign(float(np.finfo(np.float64).max), mantissa)
    return v


def rescale_exponent(entries: Sequence[Fraction]) -> int:
    """A power-of-two exponent s putting the largest magnitude near 1 (the rescaling is exact)."""
    best = None
    for f in entries:
        if f == 0:
            continue
        e = f.numerator.bit_length() - f.denominator.bit_length()
        if best is None or e > best:
            best = e
    return 0 if best is None else -best


# -------------------------------------------------------------------------------------- exact spectral norms

def spectral_norm_lower(M_rows: List[List[Tuple[Fraction, Fraction]]]):
    """A value strictly below the exact spectral norm of the complex rational matrix M, with margin."""
    n = len(M_rows)
    if n == 0 or len(M_rows[0]) == 0:
        return mpmath.mpf(0)
    m = len(M_rows[0])
    flat = [x for row in M_rows for pair in row for x in pair]
    if all(x == 0 for x in flat):
        return mpmath.mpf(0)
    s = rescale_exponent(flat)
    scale = Fraction(2) ** s                      # exact
    S = [[(a * scale, b * scale) for (a, b) in row] for row in M_rows]
    G: List[List[Tuple[Fraction, Fraction]]] = [[(Fraction(0), Fraction(0)) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            sr = Fraction(0)
            si = Fraction(0)
            for k in range(n):
                ar, ai = S[k][i]
                br, bi = S[k][j]
                sr += ar * br + ai * bi           # Re(conj(a) b)
                si += ar * bi - ai * br           # Im(conj(a) b)
            G[i][j] = (sr, si)
            G[j][i] = (sr, -si)
    real = all(G[i][j][1] == 0 for i in range(m) for j in range(m))
    lam = _lambda_max(G, m, real)
    if lam <= 0:
        return mpmath.mpf(0)
    return mpmath.sqrt(lam) * MARGIN / mpf_of_fraction(scale)


def _lambda_max(G: List[List[Tuple[Fraction, Fraction]]], m: int, real: bool):
    """Lower bound on lambda_max of the Hermitian positive semidefinite rational Gram matrix G."""
    if real:
        A = mpmath.matrix(m, m)
        for i in range(m):
            for j in range(m):
                A[i, j] = mpf_of_fraction(G[i][j][0])
        try:
            ev = mpmath.eigsy(A, eigvals_only=True)
            return _safe_lambda(A, m, max(ev[i] for i in range(m)))
        except Exception:
            return _power_iterate(A, m)
    A = mpmath.matrix(m, m)
    for i in range(m):
        for j in range(m):
            re, im = G[i][j]
            A[i, j] = mpmath.mpc(mpf_of_fraction(re), mpf_of_fraction(im))
    try:
        ev = mpmath.eighe(A, eigvals_only=True)
        return _safe_lambda(A, m, max(mpmath.re(ev[i]) for i in range(m)))
    except Exception:
        return _power_iterate(A, m)


def _safe_lambda(A, m: int, lam):
    """A value certainly <= lambda_max: the better of a Rayleigh quotient and the routine's value less a guard."""
    ray = _power_iterate(A, m)
    guard = lam * (mpmath.mpf(1) - mpmath.mpf(10) ** (-45))
    return max(ray, guard, mpmath.mpf(0))


def _power_iterate(A, m: int, iters: int = 300):
    """Rayleigh quotient of a power iterate: a lower bound on lambda_max of a Hermitian psd mpmath matrix."""
    v = mpmath.matrix([mpmath.mpf(1) / (i + 1) for i in range(m)])
    best = mpmath.mpf(0)
    for _ in range(iters):
        w = A * v
        nrm = mpmath.sqrt(sum(abs(w[i]) ** 2 for i in range(m)))
        if nrm == 0:
            break
        v = mpmath.matrix([w[i] / nrm for i in range(m)])
        Av = A * v
        num = sum(mpmath.conj(v[i]) * Av[i] for i in range(m))
        den = sum(abs(v[i]) ** 2 for i in range(m))
        if den == 0:
            break
        q = mpmath.re(num) / den
        if q > best:
            best = q
    return best


# ------------------------------------------------------------------------------------------- random binary64

def rand_float(rng: random.Random, kind: str) -> float:
    """A binary64 number from an adversarial family (always finite; never raises)."""
    sign = rng.choice([1.0, -1.0])
    if kind == "tiny":
        return ldexp_safe(rng.choice([1.0, 1.5, 1.9999999999999998]), rng.randint(-1074, -900)) * sign
    if kind == "sub":
        return struct.unpack("<d", struct.pack("<Q", rng.randint(1, (1 << 52) - 1)))[0] * sign
    if kind == "deep":                       # |x| around 2^-600: the square underflows, the value does not
        return ldexp_safe(rng.choice([1.0, 1.25, 1.5, 1.9999999999999998]), rng.randint(-700, -540)) * sign
    if kind == "huge":
        return ldexp_safe(rng.choice([1.0, 1.5]), rng.randint(900, 1020)) * sign
    if kind == "unit":
        return rng.choice([0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.1, -0.1, 3.0, 7.0, -0.3])
    if kind == "pow2":
        return ldexp_safe(1.0, rng.randint(-60, 60)) * sign
    if kind == "odd":                        # many significand bits: products and sums round
        bits = (rng.randint(0x3C0, 0x43F) << 52) | rng.getrandbits(52)
        return struct.unpack("<d", struct.pack("<Q", bits))[0] * sign
    bits = rng.getrandbits(64)
    x = struct.unpack("<d", struct.pack("<Q", bits))[0]
    return 1.0 if not math.isfinite(x) else x


def nonzero_float(rng: random.Random, kind: str, tries: int = 20) -> float:
    for _ in range(tries):
        v = rand_float(rng, kind)
        if v != 0.0 and math.isfinite(v):
            return v
    return 1.0


KINDS = ["tiny", "sub", "deep", "huge", "unit", "pow2", "odd", "any"]
MODERATE = ["unit", "pow2", "odd", "deep", "tiny", "sub"]


# ------------------------------------------------------------------------------- isqrt bound, fully exact

def isqrt_upper(a: int, b: int) -> Fraction:
    """The code's rational: (isqrt(a*b*4^t) + 1) / (b * 2^t)."""
    t = max(0, 64 - (a * b).bit_length() // 2)
    return Fraction(math.isqrt(a * b * 4 ** t) + 1, b * 2 ** t)


def isqrt_upper_broken(a: int, b: int) -> Fraction:
    """Negative control: the +1 removed."""
    t = max(0, 64 - (a * b).bit_length() // 2)
    return Fraction(math.isqrt(a * b * 4 ** t), b * 2 ** t)


def ge_sqrt(r: Fraction, a: int, b: int) -> bool:
    """Exactly decide r >= sqrt(a/b): r.numerator^2 * b >= a * r.denominator^2."""
    if r < 0:
        return False
    return r.numerator * r.numerator * b >= a * r.denominator * r.denominator


# ---------------------------------------------------------------------------------- real spec construction

def make_space(rng: random.Random):
    """A LocalSpace through the package's own factory methods.

    Pauli conventions are defined for S = 1/2 only, so a higher spin always takes the 'spin' convention.
    """
    which = rng.random()
    if which < 0.6:
        S = rng.choice(["1/2", "1", "3/2"])
        conv = rng.choice(["spin", "pauli", "pauli_pm1"]) if S == "1/2" else "spin"
        return localops.LocalSpace.spin_space(S, convention=conv)
    if which < 0.8:
        return localops.LocalSpace.fermion_space(jw_string=rng.choice(["higher", "lower"]))
    return localops.LocalSpace.boson_space(rng.choice([1, 2, 3]))


def letters_of(space) -> List[str]:
    """The letters the space declares, excluding the identity."""
    try:
        lets = [str(l) for l in space.letters]
    except Exception:
        lets = {"spin": ["x", "y", "z", "+", "-"],
                "fermion": ["+", "-", "n", "z"]}.get(space.kind, ["+", "-", "n"])
    lets = [l for l in lets if l != "I"]
    return lets or ["I"]


def make_spec(n_sites: int, local, strings: List[str], site_lists: List[List[int]],
              coeffs: List[complex]) -> ModelSpec:
    """A ModelSpec with one coupling per term, through ModelSpec.from_static."""
    static = []
    for op, sites, c in zip(strings, site_lists, coeffs):
        static.append([op, [[c] + list(sites)]])
    return ModelSpec.from_static(n_sites, local, static)


def random_string(rng: random.Random, local, n_sites: int, repeated: bool) -> Tuple[str, List[int]]:
    """An operator string and its sites; `repeated` puts every letter on the same site (the new Lemma-4 case)."""
    lets = letters_of(local)
    if repeated:
        s = rng.randrange(n_sites)
        k = rng.choice([2, 3])
        return "".join(rng.choice(lets) for _ in range(k)), [s] * k
    k = min(2, n_sites)
    sites = sorted(rng.sample(range(n_sites), k))
    return "".join(rng.choice(lets) for _ in range(k)), sites


# ----------------------------------------------------------------------------- affinity_defect, re-implemented

def affinity_reference(spec_a: ModelSpec, spec_b: ModelSpec, dc: float, h1: ModelSpec):
    """A value <= the exact Sigma_t |e_t| * nb_t, with the mpmath margin where |e_t| is irrational."""
    dcf = Fraction(float(dc))
    total = mpmath.mpf(0)
    for ta, tb, th in zip(spec_a.terms, spec_b.terms, h1.terms):
        nb = float(sw.term_norm_bound(spec_a, ta.op))
        if not math.isfinite(nb):
            return mpmath.mpf(0), False
        nbm = mpmath.mpf(nb)
        for (ca, _), (cb, _), (bt, _) in zip(ta.couplings, tb.couplings, th.couplings):
            car, cai = frac_of_complex(ca)
            cbr, cbi = frac_of_complex(cb)
            btr, bti = frac_of_complex(bt)
            er = cbr - car - dcf * btr
            ei = cbi - cai - dcf * bti
            if er == 0 and ei == 0:
                continue
            if er == 0 or ei == 0:
                total += mpf_of_fraction(abs(er) + abs(ei)) * nbm      # exact |e_t|
            else:
                q = er * er + ei * ei
                total += mpmath.sqrt(mpf_of_fraction(q)) * MARGIN * nbm
    return total, True


def affinity_defect_variant(spec_a: ModelSpec, spec_b: ModelSpec, dc: float, h1: ModelSpec, variant: str) -> float:
    """Re-implementation of sweep.affinity_defect, with a named deliberate break for the negative controls."""
    dcf = Fraction(float(dc))
    tot = 0.0
    for ta, tb, th in zip(spec_a.terms, spec_b.terms, h1.terms):
        nb = float(sw.term_norm_bound(spec_a, ta.op))
        for (ca, _), (cb, _), (bt, _) in zip(ta.couplings, tb.couplings, th.couplings):
            car, cai = frac_of_complex(ca)
            cbr, cbi = frac_of_complex(cb)
            btr, bti = frac_of_complex(bt)
            er = cbr - car - dcf * btr
            ei = cbi - cai - dcf * bti
            if er == 0 and ei == 0:
                continue
            if variant == "old_square":
                q = er * er + ei * ei
                try:
                    qf = float(q)
                except OverflowError:
                    qf = math.inf
                e_up = float(fp.up(math.sqrt(qf) * (1 + 4 * fp.U)))
            else:
                if er == 0 or ei == 0:
                    e_mod = abs(er + ei)
                else:
                    q = er * er + ei * ei
                    a, b = q.numerator, q.denominator
                    t = max(0, 64 - (a * b).bit_length() // 2)
                    if variant == "no_plus_one":
                        e_mod = Fraction(math.isqrt(a * b * 4 ** t), b * 2 ** t)
                    else:
                        e_mod = Fraction(math.isqrt(a * b * 4 ** t) + 1, b * 2 ** t)
                e_up = fp.upper_float(e_mod)[0]
            step = e_up * nb if variant == "no_mul_up" else float(fp.mul_up(e_up, nb))
            tot = tot + step if variant == "no_add_up" else float(fp.add_up(tot, step))
    return float(tot)


# ------------------------------------------------------------- matrix_affinity_defect, re-implemented

def exact_diff_rows(Ha: np.ndarray, Hb: np.ndarray, dc: float, H1: np.ndarray):
    """Exact rational rows of H_b - H_a - dc*H1 for dense complex binary64 arrays."""
    n, m = Ha.shape
    dcf = Fraction(float(dc))
    rows = []
    for i in range(n):
        row = []
        for j in range(m):
            ar, ai = frac_of_complex(Ha[i, j])
            br, bi = frac_of_complex(Hb[i, j])
            hr, hi = frac_of_complex(H1[i, j])
            row.append((br - ar - dcf * hr, bi - ai - dcf * hi))
        rows.append(row)
    return rows


def matrix_defect_variant(Ha, Hb, dc: float, H1, variant: str) -> float:
    """Re-implementation of sweep.matrix_affinity_defect with named breaks."""
    A = sp.csr_matrix(np.asarray(Ha))
    Bm = sp.csr_matrix(np.asarray(Hb))
    H = sp.csr_matrix(np.asarray(H1))
    U = fp.U
    g3 = 3 * U / (1 - 3 * U)
    if variant == "g3_lowered":
        g3 = 2 * U / (1 - 3 * U)
    diff = (Bm - A - dc * H).tocsr()
    rnd = (fp.abs_up(Bm) + fp.abs_up(A) + abs(dc) * fp.abs_up(H)).tocsr() * (g3 * (1 + 4 * U))
    if variant == "no_rnd":
        rnd = rnd * 0.0
    tot = (fp.abs_up(diff) + rnd).tocsr()
    pattern = (A.astype(bool) + Bm.astype(bool) + H.astype(bool)).tocsr()
    if pattern.nnz == 0:
        return 0.0
    base = float(fp.up(fp.inf_norm_upper(tot)))
    if variant == "no_umin":
        return base
    w = fp.max_nnz_per_row(pattern)
    if variant == "umin_one":
        return float(fp.add_up(base, fp.umin_term(1)))
    return float(fp.add_up(base, fp.umin_term(3 * w)))


def rand_herm(rng: random.Random, n: int, kinds: List[str], complexv: bool) -> np.ndarray:
    """A Hermitian complex binary64 matrix (the hypothesis of matrix_affinity_defect)."""
    M = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(i, n):
            if rng.random() < 0.65:
                re = rand_float(rng, rng.choice(kinds))
                im = rand_float(rng, rng.choice(kinds)) if (complexv and i != j) else 0.0
                if i == j:
                    im = 0.0
                M[i, j] = complex(re, im)
                M[j, i] = complex(re, -im)
    return M


# -------------------------------------------------------------------------------------------- Lemma 4 helper

def string_operator_rows(local, op: str, sites: Sequence[int], n_sites: int):
    """Exact rational rows of the string operator: the product of the single-site embeddings, in order.

    This is the operator of the amended Lemma 4, which for a string with repeated sites is the product of its
    site operators.  The Jordan-Wigner string of a fermionic space multiplies by a diagonal +-1 matrix, which
    is unitary and leaves the spectral norm unchanged (Lemma 4); it is therefore omitted here.
    """
    q = local.q
    dim = q ** n_sites
    prod = [[(Fraction(1), Fraction(0)) if i == j else (Fraction(0), Fraction(0)) for j in range(dim)]
            for i in range(dim)]
    for letter, site in zip(op, sites):
        M = np.asarray(local.matrix(letter), dtype=complex)
        Mf = [[frac_of_complex(M[a, b]) for b in range(q)] for a in range(q)]
        new = [[(Fraction(0), Fraction(0)) for _ in range(dim)] for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                ii, jj = i, j
                ok = True
                mr, mi = Fraction(1), Fraction(0)
                for s in range(n_sites - 1, -1, -1):
                    di, dj = ii % q, jj % q
                    ii //= q
                    jj //= q
                    if s == site:
                        er, ei = Mf[di][dj]
                    else:
                        er, ei = (Fraction(1), Fraction(0)) if di == dj else (Fraction(0), Fraction(0))
                    mr, mi = mr * er - mi * ei, mr * ei + mi * er
                    if mr == 0 and mi == 0:
                        ok = False
                        break
                new[i][j] = (mr, mi) if ok else (Fraction(0), Fraction(0))
        out = [[(Fraction(0), Fraction(0)) for _ in range(dim)] for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                sr, si = Fraction(0), Fraction(0)
                for k in range(dim):
                    ar, ai = prod[i][k]
                    br, bi = new[k][j]
                    if (ar or ai) and (br or bi):
                        sr += ar * br - ai * bi
                        si += ar * bi + ai * br
                out[i][j] = (sr, si)
        prod = out
    return prod


def rowsum_only_bound(local, op: str) -> float:
    """The pre-round-17 letter bound: the product of the row sums alone (the negative control for Lemma 4)."""
    prod = 1.0
    for letter in op:
        M = np.asarray(local.matrix(letter), dtype=complex)
        rs = float(fp.inf_norm_upper(fp.abs_up(sp.csr_matrix(M))))
        prod = float(fp.mul_up(prod, rs))
    return float(fp.up(prod * (1 + 4 * fp.U)))


# ------------------------------------------------------------------------------------------------------ report

class Report:
    def __init__(self, out: Out) -> None:
        self.out = out
        self.violations = 0
        self.unmet = 0

    def kind(self, name: str, checked: int, obs: int, viol: int, first: Optional[str],
             note: Optional[str] = None) -> None:
        self.violations += viol
        msg = f"{name}: checked {checked}, observations {obs}, violations {viol}"
        if first:
            msg += f" | first: {first}"
        self.out(msg)
        if note:
            self.out(f"    observation: {note}")

    def control(self, name: str, detected: int, firable: int, reason: str) -> None:
        if firable == 0:
            self.out(f"control {name}: cannot fire -- {reason}")
            return
        self.out(f"control {name}: detected {detected} of {firable}")
        if detected == 0:
            self.unmet += 1


class Ctrl:
    """A negative control with an mpmath reference.

    A case is firable only when the shipped value meets the reference, the variant's value is strictly below
    it, and the reference lies in (broken, shipped] -- the only range in which the break flips the verdict.
    """

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        self.firable = 0
        self.detected = 0

    def offer(self, shipped: float, broken: float, reference) -> None:
        if not math.isfinite(shipped) or not math.isfinite(broken):
            return
        if broken >= shipped:
            return
        sm, bm = mpmath.mpf(shipped), mpmath.mpf(broken)
        if sm < reference:
            return                      # the shipped bound itself fails: nothing to attribute to the break
        if reference <= bm:
            return                      # the break cannot change the verdict on this case
        self.firable += 1
        if bm < reference:
            self.detected += 1

    def report(self, rep: Report) -> None:
        rep.control(self.name, self.detected, self.firable, self.reason)


class ExactCtrl(Ctrl):
    """A control whose reference is an exact Fraction."""

    def offer(self, shipped: float, broken: float, reference: Fraction) -> None:  # type: ignore[override]
        if not math.isfinite(shipped) or not math.isfinite(broken):
            return
        if broken >= shipped:
            return
        if Fraction(shipped) < reference:
            return
        if reference <= Fraction(broken):
            return
        self.firable += 1
        if Fraction(broken) < reference:
            self.detected += 1


class DecisionCtrl:
    """A control on a decision rather than on a value: it fires when the two decisions differ."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        self.firable = 0
        self.detected = 0

    def offer(self, shipped_decision: bool, broken_decision: bool, exact_decision: bool) -> None:
        if shipped_decision != broken_decision:
            self.firable += 1
            if broken_decision and not exact_decision:
                self.detected += 1

    def report(self, rep: Report) -> None:
        rep.control(self.name, self.detected, self.firable, self.reason)


# ------------------------------------------------------------------------------------------------------ checks

def check_isqrt(rng: random.Random, n: int, rep: Report) -> None:
    """Exact integer check of (isqrt(a*b*4^t)+1)/(b*2^t) >= sqrt(a/b), and of the broken variant."""
    checked = viol = 0
    first = None
    ctrl_det = ctrl_fire = 0
    for _ in range(n):
        a = b = 1
        try:
            mode = rng.choice(["small", "big", "square", "near", "deep"])
            if mode == "small":
                a, b = rng.randint(1, 50), rng.randint(1, 50)
            elif mode == "big":
                a, b = rng.getrandbits(rng.randint(40, 400)) + 1, rng.getrandbits(rng.randint(40, 400)) + 1
            elif mode == "square":
                r = rng.getrandbits(rng.randint(10, 80)) + 1
                a, b = r * r, 1
            elif mode == "deep":
                a, b = rng.getrandbits(rng.randint(2, 20)) + 1, 2 ** rng.randint(1000, 2200)
            else:
                r = rng.getrandbits(rng.randint(10, 80)) + 1
                a, b = max(1, r * r + rng.choice([-1, 1])), 1
            g = math.gcd(a, b)
            a, b = a // g, b // g
            checked += 1
            if not ge_sqrt(isqrt_upper(a, b), a, b):
                viol += 1
                if first is None:
                    first = f"a={a}, b={b}: (isqrt(a b 4^t)+1)/(b 2^t) < sqrt(a/b)"
            t = max(0, 64 - (a * b).bit_length() // 2)
            N = a * b * 4 ** t
            s = math.isqrt(N)
            if s * s != N:
                ctrl_fire += 1
                if not ge_sqrt(isqrt_upper_broken(a, b), a, b):
                    ctrl_det += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (a={a!r}, b={b!r})"
    rep.kind("isqrt bound (exact integers)", checked, 0, viol, first)
    rep.control("isqrt_no_plus_one", ctrl_det, ctrl_fire, "every generated a*b*4^t was a perfect square")


def _affinity_case(rng: random.Random, flavour: str):
    """Build (spec_a, spec_b, h1, dc) of a chosen adversarial flavour, as real ModelSpec objects."""
    local = make_space(rng)
    n_sites = rng.choice([1, 2])
    n_terms = rng.choice([3, 4, 5]) if flavour == "rounding" else rng.choice([1, 2, 3])
    strings: List[str] = []
    site_lists: List[List[int]] = []
    for _ in range(n_terms):
        op, sites = random_string(rng, local, n_sites, rng.random() < 0.45)
        strings.append(op)
        site_lists.append(sites)

    ca_list: List[complex] = []
    cb_list: List[complex] = []
    bt_list: List[complex] = []
    dc = 1.0
    for _ in range(n_terms):
        if flavour == "deep":
            # c_a = 0, b_t = 0: the residue is c_b itself, of order 2^-600 in both parts, so |e_t|^2 is of
            # order 2^-1200 and underflows to 0 in binary64 (the pre-17b path returned 0 there)
            dc = rand_float(rng, "unit")
            ca_list.append(0j)
            cb_list.append(complex(nonzero_float(rng, "deep"), nonzero_float(rng, "deep")))
            bt_list.append(0j)
        elif flavour == "mixed":
            dc = 0.0
            ca_list.append(0j)
            cb_list.append(complex(nonzero_float(rng, "odd"), nonzero_float(rng, "odd")))
            bt_list.append(0j)
        elif flavour == "real":
            dc = rand_float(rng, "unit")
            ca_list.append(complex(rand_float(rng, "odd"), 0.0))
            cb_list.append(complex(rand_float(rng, "odd"), 0.0))
            bt_list.append(complex(rand_float(rng, "odd"), 0.0))
        elif flavour == "rounding":
            dc = nonzero_float(rng, "odd")
            ca_list.append(complex(rand_float(rng, "odd"), rand_float(rng, "odd")))
            cb_list.append(complex(rand_float(rng, "odd"), rand_float(rng, "odd")))
            bt_list.append(complex(rand_float(rng, "odd"), rand_float(rng, "odd")))
        else:
            dc = rand_float(rng, rng.choice(MODERATE))
            ca_list.append(complex(rand_float(rng, rng.choice(MODERATE)), rand_float(rng, rng.choice(MODERATE))))
            cb_list.append(complex(rand_float(rng, rng.choice(MODERATE)), rand_float(rng, rng.choice(MODERATE))))
            bt_list.append(complex(rand_float(rng, rng.choice(MODERATE)), rand_float(rng, rng.choice(MODERATE))))

    A = make_spec(n_sites, local, strings, site_lists, ca_list)
    Bs = make_spec(n_sites, local, strings, site_lists, cb_list)
    H1 = make_spec(n_sites, local, strings, site_lists, bt_list)
    return A, Bs, H1, dc


def check_affinity(rng: random.Random, n: int, rep: Report) -> None:
    checked = obs = viol = 0
    first = None
    controls = {
        "no_plus_one": Ctrl("affinity_no_plus_one",
                            "no case had both residue parts nonzero with a non-square radicand"),
        "old_square": Ctrl("affinity_old_square",
                           "the pre-17b squared path never fell below the shipped value"),
        "no_mul_up": Ctrl("affinity_no_mul_up",
                          "mul_up never exceeded the plain product on the cases generated"),
        "no_add_up": Ctrl("affinity_no_add_up",
                          "add_up never exceeded the plain sum on the cases generated"),
    }
    flavours = ["deep", "deep", "mixed", "mixed", "mixed", "rounding", "rounding", "real", "random"]
    for i in range(n):
        dc = 0.0
        try:
            flavour = flavours[i % len(flavours)]
            A, Bs, H1, dc = _affinity_case(rng, flavour)
            shipped = float(sw.affinity_defect(A, Bs, dc, H1))
            mirror = affinity_defect_variant(A, Bs, dc, H1, "none")
            ref, ok = affinity_reference(A, Bs, dc, H1)
            if not ok:
                obs += 1
                continue
            checked += 1
            if math.isfinite(shipped) and math.isfinite(mirror) and shipped != mirror:
                obs += 1                       # the mirror must track the shipped code; report, do not accuse
            if not math.isfinite(shipped):
                obs += 1
                continue
            if mpmath.mpf(shipped) < ref:
                viol += 1
                if first is None:
                    first = (f"flavour={flavour}, dc={dc!r}, got={shipped!r} < ref={mpmath.nstr(ref, 25)}; "
                             f"a={[t.couplings[0][0] for t in A.terms]}, "
                             f"b={[t.couplings[0][0] for t in Bs.terms]}, "
                             f"b_t={[t.couplings[0][0] for t in H1.terms]}")
            for name, ctrl in controls.items():
                ctrl.offer(shipped, affinity_defect_variant(A, Bs, dc, H1, name), ref)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (dc={dc!r})"
    rep.kind("affinity_defect >= Sigma |e_t| ||O_t|| (mpmath 60 digits, margin 1-1e-50)",
             checked, obs, viol, first)
    for ctrl in controls.values():
        ctrl.report(rep)


def check_matrix_defect(rng: random.Random, n: int, rep: Report) -> None:
    checked = obs = viol = 0
    first = None
    controls = {
        "no_umin": Ctrl("matrix_no_umin", "dropping the umin term never changed the verdict"),
        "no_rnd": Ctrl("matrix_no_rnd", "dropping the rounding term never changed the verdict"),
    }
    for i in range(n):
        dc = 0.0
        try:
            dim = rng.choice([1, 2, 2, 3, 3, 4])
            family = i % 4
            cplx = rng.random() < 0.5
            if family == 0:                                 # cancelling: Hb = Ha + a subnormal perturbation
                Ha = rand_herm(rng, dim, ["unit", "pow2", "odd"], cplx)
                Hb = Ha + rand_herm(rng, dim, ["sub", "tiny"], cplx)
                H1 = rand_herm(rng, dim, ["sub", "tiny"], cplx)
                dc = rand_float(rng, rng.choice(["unit", "pow2", "tiny", "deep"]))
            elif family == 1:                               # deep: everything near the underflow threshold
                Ha = rand_herm(rng, dim, ["sub", "tiny", "deep"], cplx)
                Hb = rand_herm(rng, dim, ["sub", "tiny", "deep"], cplx)
                H1 = rand_herm(rng, dim, ["sub", "tiny", "deep"], cplx)
                dc = rand_float(rng, rng.choice(["tiny", "deep", "unit", "pow2"]))
            elif family == 2:                               # mixed scales, many significand bits
                Ha = rand_herm(rng, dim, ["odd", "unit", "pow2"], cplx)
                Hb = rand_herm(rng, dim, ["odd", "unit", "pow2"], cplx)
                H1 = rand_herm(rng, dim, ["odd", "unit", "pow2"], cplx)
                dc = rand_float(rng, rng.choice(["odd", "unit", "pow2"]))
            else:                                           # exactly affine: the defect bounds 0
                Ha = rand_herm(rng, dim, ["unit", "pow2"], cplx)
                H1 = rand_herm(rng, dim, ["unit", "pow2"], cplx)
                dc = rand_float(rng, "pow2")
                Hb = Ha + dc * H1
            if not (np.all(np.isfinite(Ha)) and np.all(np.isfinite(Hb)) and np.all(np.isfinite(H1))
                    and math.isfinite(dc)):
                continue
            shipped = float(sw.matrix_affinity_defect(Ha, Hb, dc, H1))
            mirror = matrix_defect_variant(Ha, Hb, dc, H1, "none")
            ref = spectral_norm_lower(exact_diff_rows(Ha, Hb, dc, H1))
            checked += 1
            if math.isfinite(shipped) and math.isfinite(mirror) and shipped != mirror:
                obs += 1
            if not math.isfinite(shipped):
                obs += 1
                continue
            if mpmath.mpf(shipped) < ref:
                viol += 1
                if first is None:
                    first = (f"family={family}, dim={dim}, dc={dc!r}, got={shipped!r} < ||E||_2 >= "
                             f"{mpmath.nstr(ref, 25)}; Ha={Ha.tolist()}, Hb={Hb.tolist()}, H1={H1.tolist()}")
            for name, ctrl in controls.items():
                ctrl.offer(shipped, matrix_defect_variant(Ha, Hb, dc, H1, name), ref)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (dc={dc!r})"
    rep.kind("matrix_affinity_defect >= ||H_b - H_a - dc H1||_2 (mpmath 60 digits, margin 1-1e-50)",
             checked, obs, viol, first)
    for ctrl in controls.values():
        ctrl.report(rep)


def check_matrix_terms(rng: random.Random, n: int, rep: Report) -> None:
    """The two additive terms of matrix_affinity_defect, each against the exact quantity it must dominate."""
    checked = viol = 0
    first = None
    c_g3 = ExactCtrl("matrix_g3_lowered", "the lowered gamma_3 never fell below the exact rounding term")
    c_umin = ExactCtrl("matrix_umin_one", "umin_term(1) never fell below 3 w u_min")
    g3_exact = Fraction(3, 2 ** 53) / (1 - Fraction(3, 2 ** 53))
    for _ in range(n):
        try:
            dim = rng.choice([2, 3, 4])
            cplx = rng.random() < 0.5
            Ha = rand_herm(rng, dim, ["unit", "pow2", "odd"], cplx)
            Hb = rand_herm(rng, dim, ["unit", "pow2", "odd"], cplx)
            H1 = rand_herm(rng, dim, ["unit", "pow2", "odd"], cplx)
            dc = rand_float(rng, rng.choice(["unit", "pow2", "odd"]))
            if not (np.all(np.isfinite(Ha)) and np.all(np.isfinite(Hb)) and np.all(np.isfinite(H1))
                    and math.isfinite(dc)):
                continue
            A = sp.csr_matrix(Ha)
            Bm = sp.csr_matrix(Hb)
            H = sp.csr_matrix(H1)
            dcf = abs(Fraction(float(dc)))
            best = Fraction(0)
            for r in range(dim):
                s = Fraction(0)
                for c in range(dim):
                    for M, w8 in ((Hb, Fraction(1)), (Ha, Fraction(1)), (H1, dcf)):
                        re, im = frac_of_complex(M[r, c])
                        # |z| >= max(|Re|, |Im|): a lower bound on the modulus, safe for a reference the code
                        # must dominate (the code uses abs_up, an upper bound on |z|)
                        s += w8 * max(abs(re), abs(im))
                best = max(best, s)
            want_rnd = g3_exact * best
            U = fp.U
            g3 = 3 * U / (1 - 3 * U)
            rnd = (fp.abs_up(Bm) + fp.abs_up(A) + abs(dc) * fp.abs_up(H)).tocsr() * (g3 * (1 + 4 * U))
            got_rnd = float(fp.up(fp.inf_norm_upper(rnd.tocsr())))
            rnd_low = (fp.abs_up(Bm) + fp.abs_up(A) + abs(dc) * fp.abs_up(H)).tocsr() * \
                ((2 * U / (1 - 3 * U)) * (1 + 4 * U))
            bad_rnd = float(fp.up(fp.inf_norm_upper(rnd_low.tocsr())))
            checked += 1
            if math.isfinite(got_rnd) and Fraction(got_rnd) < want_rnd:
                viol += 1
                if first is None:
                    first = (f"rounding term {got_rnd!r} < exact gamma_3 row sum {float(want_rnd)!r} "
                             f"(dim={dim}, dc={dc!r})")
            c_g3.offer(got_rnd, bad_rnd, want_rnd)
            pattern = (A.astype(bool) + Bm.astype(bool) + H.astype(bool)).tocsr()
            if pattern.nnz:
                w = int(fp.max_nnz_per_row(pattern))
                want_u = 3 * w * UMIN
                got_u = float(fp.umin_term(3 * w))
                bad_u = float(fp.umin_term(1))
                checked += 1
                if math.isfinite(got_u) and Fraction(got_u) < want_u:
                    viol += 1
                    if first is None:
                        first = f"umin term {got_u!r} < 3 w u_min = {float(want_u)!r} (w={w})"
                c_umin.offer(got_u, bad_u, want_u)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r}"
    rep.kind("the two additive terms of matrix_affinity_defect >= their exact requirements (exact rationals)",
             checked, 0, viol, first)
    c_g3.report(rep)
    c_umin.report(rep)


def check_matrix_tight(rng: random.Random, n: int, rep: Report) -> None:
    """Zero-difference cases: the shipped value must still contain 3 w u_min (exact rationals)."""
    checked = viol = 0
    first = None
    ctrl = ExactCtrl("matrix_no_umin_on_zero_difference",
                     "the zero-difference cases never let the dropped umin term fall below 3 w u_min")
    for _ in range(n):
        try:
            dim = rng.choice([2, 3, 4])
            H1 = np.zeros((dim, dim), dtype=complex)
            Ha = np.zeros((dim, dim), dtype=complex)
            for i in range(dim):
                for j in range(i, dim):
                    v = rand_float(rng, "sub")
                    im = 0.0 if i == j else rand_float(rng, "sub")
                    Ha[i, j] = complex(v, im)
                    Ha[j, i] = complex(v, -im)
            Hb = Ha.copy()
            dc = 0.0
            shipped = float(sw.matrix_affinity_defect(Ha, Hb, dc, H1))
            w = int(fp.max_nnz_per_row(sp.csr_matrix(Ha).astype(bool)))
            want = 3 * w * UMIN
            checked += 1
            if math.isfinite(shipped) and Fraction(shipped) < want:
                viol += 1
                if first is None:
                    first = f"dim={dim}, w={w}: shipped={shipped!r} < 3 w u_min = {float(want)!r}"
            ctrl.offer(shipped, matrix_defect_variant(Ha, Hb, dc, H1, "no_umin"), want)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r}"
    rep.kind("matrix_affinity_defect >= 3 w u_min on an exactly zero difference (exact rationals)",
             checked, 0, viol, first)
    ctrl.report(rep)


def check_matrix_nonherm(rng: random.Random, n: int, rep: Report) -> None:
    """Non-Hermitian inputs: outside the stated hypothesis; reported as observations only."""
    checked = obs = 0
    first = None
    for _ in range(n):
        try:
            dim = rng.choice([2, 3])
            Ha = np.zeros((dim, dim), dtype=complex)
            H1 = np.zeros((dim, dim), dtype=complex)
            Hb = np.zeros((dim, dim), dtype=complex)
            for i in range(dim):
                for j in range(dim):
                    if rng.random() < 0.5:
                        Hb[i, j] = complex(rand_float(rng, "unit"), 0.0)
            got = float(sw.matrix_affinity_defect(Ha, Hb, 0.0, H1))
            ref = spectral_norm_lower(exact_diff_rows(Ha, Hb, 0.0, H1))
            checked += 1
            if math.isfinite(got) and mpmath.mpf(got) < ref:
                obs += 1
                if first is None:
                    first = (f"outside hypothesis (non-Hermitian): Hb={Hb.tolist()}, got={got!r} < "
                             f"{mpmath.nstr(ref, 20)}")
        except Exception:
            pass
    rep.kind("matrix_affinity_defect on non-Hermitian input (observations only, outside hypothesis)",
             checked, obs, 0, first)


def check_lemma4(rng: random.Random, n: int, rep: Report) -> None:
    checked = obs = viol = 0
    first = None
    ctrl = Ctrl("lemma4_rowsum_only",
                "the row-sum-only product never fell below the spectral norm on the package's letters")
    for _ in range(n):
        op = ""
        try:
            local = make_space(rng)
            n_sites = 1 if local.q >= 4 else rng.choice([1, 2])
            if local.q ** n_sites > 16:
                n_sites = 1
            op, sites = random_string(rng, local, n_sites, rng.random() < 0.55)
            spec = make_spec(n_sites, local, [op], [sites], [1.0 + 0.0j])
            got = float(sw.term_norm_bound(spec, spec.terms[0].op))
            ref = spectral_norm_lower(string_operator_rows(local, op, sites, n_sites))
            checked += 1
            if not math.isfinite(got):
                obs += 1
                continue
            if mpmath.mpf(got) < ref:
                viol += 1
                if first is None:
                    first = (f"op={op!r} on sites {sites}, space={local.kind}/q={local.q}: "
                             f"got={got!r} < ||O||_2 >= {mpmath.nstr(ref, 25)}")
            ctrl.offer(got, rowsum_only_bound(local, op), ref)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (op={op!r})"
    rep.kind("term_norm_bound >= ||O||_2, repeated sites included (mpmath 60 digits, margin 1-1e-50)",
             checked, obs, viol, first)
    ctrl.report(rep)


def check_lemma4_rowsum_witness(rng: random.Random, n: int, rep: Report) -> None:
    """The statement's witness o = [[1, 0], [1, 0]], for which the row-sum-only bound is below ||o||_2."""
    checked = viol = 0
    first = None
    ctrl = ExactCtrl("lemma4_rowsum_only_witness", "the witness letter did not separate the two bounds")
    for _ in range(n):
        try:
            M = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=complex)
            Mc = sp.csr_matrix(M)
            rows_only = float(fp.inf_norm_upper(fp.abs_up(Mc)))
            both = float(max(fp.inf_norm_upper(fp.abs_up(Mc)),
                             fp.inf_norm_upper(fp.abs_up(sp.csr_matrix(M.T)))))
            checked += 1
            if Fraction(both) ** 2 < 2:
                viol += 1
                if first is None:
                    first = f"max(row, column) bound {both!r} squared is below 2 = ||o||_2^2"
            if rows_only < both:
                ctrl.firable += 1
                if Fraction(rows_only) ** 2 < 2:
                    ctrl.detected += 1
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r}"
    rep.kind("Lemma 4 witness o = [[1,0],[1,0]]: max(row, column) >= ||o||_2 (exact rationals)",
             checked, 0, viol, first)
    ctrl.report(rep)


def check_slack_decision(rng: random.Random, n: int, rep: Report) -> None:
    """Lemma 3': the code's *decision* against the exact decision, in exact rationals.

    The code computes slack = up(B*D), adds the defects with add_up when one is positive, and decides
    max(m_i, m_{i+1}) + slack < 0 in binary64.  The exact criterion of Lemma 3' is
    M + B*D + d_a + d_b < 0 with M = max(m_i, m_{i+1}) the exact binary64 margin.  A difference between the
    two decisions in the direction 'the code separates where the exact criterion does not' would be a
    violation of Lemma 3' by the package; the other direction is conservative and is counted as an
    observation.

    The slack can lie below the exact B*D when B*D underflows: up(0.0) = 0.0 while B*D > 0, a shortfall of
    at most u_min = 2^-1075.  Those cases are counted and the largest shortfall reported as an observation.
    """
    checked = viol = obs = 0
    unsafe_obs = 0
    first = None
    worst_short = Fraction(0)
    worst_case = None
    ctrl = DecisionCtrl("slack_no_defects",
                        "dropping the defects from the slack never changed the decision")
    for _ in range(n):
        B = D = da = db = 0.0
        try:
            B = abs(rand_float(rng, rng.choice(["unit", "pow2", "tiny", "huge", "odd", "deep"])))
            D = abs(rand_float(rng, rng.choice(["unit", "pow2", "tiny", "odd", "deep"])))
            da = abs(rand_float(rng, rng.choice(["unit", "tiny", "sub", "pow2", "odd", "deep"])))
            db = abs(rand_float(rng, rng.choice(["unit", "tiny", "sub", "pow2", "odd", "deep"])))
            if not all(math.isfinite(x) for x in (B, D, da, db)):
                continue
            # the code's slack
            slack = float(fp.up(B * D))
            if da > 0 or db > 0:
                slack = float(fp.add_up(slack, fp.add_up(da, db)))
            if not math.isfinite(slack):
                continue
            # the shortfall of the slack against the exact B*D + d_a + d_b, if any
            want = exact(B) * exact(D) + exact(da) + exact(db)
            short = want - Fraction(slack)
            if short > 0:
                obs += 1
                if short > worst_short:
                    worst_short = short
                    worst_case = (B, D, da, db, slack)
            # a margin M on the same scale as the slack, so that the decision is near the boundary
            mag = max(abs(slack), 1e-300)
            choice = rng.random()
            if choice < 0.35:
                M = -slack                                  # exactly at the boundary
            elif choice < 0.6:
                M = float(np.nextafter(-slack, -math.inf))  # just below
            elif choice < 0.8:
                M = float(np.nextafter(-slack, math.inf))   # just above
            else:
                M = -mag * rng.uniform(0.5, 2.0)
            if not math.isfinite(M):
                continue
            checked += 1
            code_decides = bool(M + slack < 0)              # binary64, exactly as the code decides it
            exact_decides = bool(Fraction(M) + want < 0)
            if code_decides and not exact_decides:
                viol += 1
                if first is None:
                    first = (f"the code separates where the exact criterion does not: B={B!r}, D={D!r}, "
                             f"da={da!r}, db={db!r}, M={M!r}; slack={slack!r}, exact slack={float(want)!r}")
            elif exact_decides and not code_decides:
                unsafe_obs += 1                             # conservative: the code refuses to separate
            # control: the defects dropped from the slack
            bad_slack = float(fp.up(B * D))
            bad_decides = bool(M + bad_slack < 0)
            ctrl.offer(code_decides, bad_decides, exact_decides)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (B={B!r}, D={D!r}, da={da!r}, db={db!r})"
    note = None
    if worst_case is not None:
        B, D, da, db, slack = worst_case
        note = (f"the slack lay below the exact B*D + d_a + d_b on {obs} of {checked} cases, by at most "
                f"{mpmath.nstr(mpf_of_fraction(worst_short), 6)} (B={B!r}, D={D!r}, da={da!r}, db={db!r}, "
                f"slack={slack!r}); every such shortfall is below u_min = 2^-1075, and a negative binary64 "
                f"margin is at most -2^-1074, so the decision is unchanged (no violation). "
                f"{unsafe_obs} cases were decided conservatively (the code did not separate where the exact "
                f"criterion does)")
    rep.kind("Lemma 3' separation decision: the code's decision equals the exact decision (exact rationals)",
             checked, obs, viol, first, note)
    ctrl.report(rep)


def check_widen(rng: random.Random, n: int, rep: Report) -> None:
    """tube_at's right-side widening: add_up(up(B*dist), d) >= exact B*dist + d (exact rationals).

    Here no cancellation occurs: both terms are non-negative, so the value itself is the statement.
    """
    checked = viol = obs = 0
    first = None
    for _ in range(n):
        B = dist = d = 0.0
        try:
            B = abs(rand_float(rng, rng.choice(["unit", "pow2", "tiny", "huge", "odd"])))
            dist = abs(rand_float(rng, rng.choice(["unit", "pow2", "tiny", "odd", "deep"])))
            d = abs(rand_float(rng, rng.choice(["unit", "tiny", "sub", "pow2", "odd", "deep"])))
            if not all(math.isfinite(x) for x in (B, dist, d)):
                continue
            widen = float(fp.add_up(fp.up(B * dist), d))
            want = exact(B) * exact(dist) + exact(d)
            if not math.isfinite(widen):
                continue
            checked += 1
            if Fraction(widen) < want:
                shortfall = want - Fraction(widen)
                if shortfall < UMIN and Fraction(widen) == 0:
                    obs += 1          # B*dist underflowed to 0 and d = 0: the widening is 0, short by < u_min
                    continue
                viol += 1
                if first is None:
                    first = (f"B={B!r}, dist={dist!r}, d={d!r}: widen={widen!r} < exact {float(want)!r} "
                             f"(shortfall {mpmath.nstr(mpf_of_fraction(shortfall), 6)})")
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (B={B!r}, dist={dist!r}, d={d!r})"
    note = None
    if obs:
        note = (f"on {obs} cases B*dist underflowed to 0 with d = 0, so the widening is 0 and lies below the "
                f"exact product by less than u_min = 2^-1075; the tube ends are then the certificate's own "
                f"outward-rounded ends, which are binary64 numbers on the 2^-1074 grid, so the widening "
                f"cannot move an end past an exact eigenvalue (observation, not a violation)")
    rep.kind("tube_at right-side widening >= exact B*|c-c_k| + d_k (exact rationals)",
             checked, obs, viol, first, note)


def check_umin(rng: random.Random, n: int, rep: Report) -> None:
    """umin_term(3w) >= 3 w u_min, exactly (u_min = 2^-1075 is a dyadic rational)."""
    checked = viol = 0
    first = None
    ctrl = ExactCtrl("umin_factor_dropped", "umin_term(w) equalled umin_term(3w) on every case")
    choices = [0, 1, 2, 3, 7, 1 << 10, 1 << 20, 1 << 30, 1 << 40, 1 << 52, 1 << 53, 1 << 60]
    for _ in range(n):
        w = 0
        try:
            w = rng.choice(choices)
            got = float(fp.umin_term(3 * w))
            checked += 1
            want = 3 * w * UMIN
            if math.isfinite(got) and Fraction(got) < want:
                viol += 1
                if first is None:
                    first = f"w={w}: umin_term({3 * w}) = {got!r} < {want}"
            ctrl.offer(got, float(fp.umin_term(w)), want)
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (w={w})"
    rep.kind("umin_term(3w) >= 3 w u_min (exact rationals)", checked, 0, viol, first)
    ctrl.report(rep)


def check_upper_float(rng: random.Random, n: int, rep: Report) -> None:
    """upper_float(Fraction) >= the exact Fraction, exactly."""
    checked = viol = 0
    first = None
    for _ in range(n):
        f = Fraction(0)
        try:
            mode = rng.choice(["tiny", "huge", "mid", "exactpow", "deep"])
            if mode == "tiny":
                f = Fraction(rng.randint(1, 10 ** 6), 2 ** rng.randint(1000, 1400))
            elif mode == "huge":
                f = Fraction(2 ** rng.randint(1000, 1200), rng.randint(1, 7))
            elif mode == "exactpow":
                f = Fraction(1, 2 ** rng.randint(0, 1074))
            elif mode == "deep":
                f = Fraction(rng.getrandbits(60) + 1, 2 ** rng.randint(1100, 1800))
            else:
                f = Fraction(rng.getrandbits(80) + 1, rng.getrandbits(80) + 1)
            v, ok = fp.upper_float(f)
            checked += 1
            if ok and math.isfinite(v) and Fraction(v) < f:
                viol += 1
                if first is None:
                    first = f"upper_float({f}) = {v!r} < the exact value"
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (f={f})"
    rep.kind("upper_float(Fraction) >= exact (exact rationals)", checked, 0, viol, first)


def check_mul_add_up(rng: random.Random, n: int, rep: Report) -> None:
    """mul_up / add_up are upper bounds on the exact product / sum, exactly, including subnormals."""
    checked = viol = 0
    first = None
    for _ in range(n):
        a = b = 0.0
        try:
            a = rand_float(rng, rng.choice(KINDS))
            b = rand_float(rng, rng.choice(KINDS))
            if not (math.isfinite(a) and math.isfinite(b)):
                continue
            m = float(fp.mul_up(a, b))
            s = float(fp.add_up(a, b))
            checked += 2
            if math.isfinite(m) and Fraction(m) < exact(a) * exact(b):
                viol += 1
                if first is None:
                    first = f"mul_up({a!r}, {b!r}) = {m!r} < exact"
            if math.isfinite(s) and Fraction(s) < exact(a) + exact(b):
                viol += 1
                if first is None:
                    first = f"add_up({a!r}, {b!r}) = {s!r} < exact"
        except Exception as exc:
            viol += 1
            if first is None:
                first = f"exception {exc!r} (a={a!r}, b={b!r})"
    rep.kind("mul_up / add_up >= exact (exact rationals)", checked, 0, viol, first)


# ----------------------------------------------------------------------------------------------------- driver

def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    global MARGIN
    mpmath.mp.dps = MP_DIGITS
    MARGIN = mpmath.mpf(1) - mpmath.mpf(10) ** (-50)

    out = Out(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)

    out("adversarial_r19_e04.py -- one leg of the further independent re-derivation of E-04 "
        "(UNVERIFIED (D-12); not a human check)")
    out(f"certify_ed {getattr(certify_ed, '__version__', '?')}; Python {sys.version.split()[0]}; "
        f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mpmath.__version__}")
    out(f"seed {args.seed}; scale {args.scale}; mpmath dps {MP_DIGITS}; "
        "irrational references: sqrt(a/b) for |e_t| and the spectral norms (lambda_max of the exact rational "
        "Gram matrix after an exact power-of-two rescaling), each with the explicit downward margin 1 - 1e-50")
    out("")

    rep = Report(out)
    s = max(args.scale, 0.0)

    def N(base: int) -> int:
        return max(1, int(round(base * s)))

    check_isqrt(rng, N(4000), rep)
    check_upper_float(rng, N(3000), rep)
    check_mul_add_up(rng, N(4000), rep)
    check_umin(rng, N(400), rep)
    check_lemma4(rng, N(160), rep)
    check_lemma4_rowsum_witness(rng, N(20), rep)
    check_affinity(rng, N(450), rep)
    check_matrix_defect(rng, N(180), rep)
    check_matrix_terms(rng, N(80), rep)
    check_matrix_tight(rng, N(60), rep)
    check_matrix_nonherm(rng, N(40), rep)
    check_slack_decision(rng, N(4000), rep)
    check_widen(rng, N(3000), rep)

    out("")
    wall = time.time() - t0
    out(f"violations: {rep.violations}; expectations not met: {rep.unmet}; wall time {wall:.1f} s")
    out.close()
    return 0 if (rep.violations == 0 and rep.unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
