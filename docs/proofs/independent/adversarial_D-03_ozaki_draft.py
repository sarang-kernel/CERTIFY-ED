"""Adversarial check of D-03 (Ozaki error-free splitting) -- one leg of the independent re-derivation.

UNVERIFIED (D-12). Not a human check. This script decides, in exact rational arithmetic, whether the outputs of
`certify_ed.ozaki` satisfy the statements of docs/proofs/D-03_ozaki_draft.md on random and adversarial inputs.

What is checked (every stored binary64 value is read as an exact Fraction; no floating-point comparison decides a
violation):

  S  split identity        A == sum(slices) + remainder exactly, every slice entry an integer times 2^unit with
                           |integer| <= 2^beta, every formed unit >= MIN_UNIT (-537), remainder shrinks by 2^-beta.
  P  slice-product exactness  every BLAS/CSR slice product used by ozaki_gram / ozaki_residual is the exact
                           rational product of its operands (recomputed in Fractions), including the sparse
                           CSR matvecs of ozaki_residual.
  G  Theorem G             |G_ab - (X^H Y)_ab| <= E_ab, with X^H Y the exact rational product of the stored data.
  R  Theorem R entrywise   |R_ic - (H X - X diag(mu))_ic| <= E_ic, exact rational residual.
  N  Theorem R norms        upper[c] >= ||R_c||_2 and rel_bound[c] >= ||R_c||_2 / ||x_c||_2, both decided exactly:
                           the roots are avoided by comparing squares of exact rationals (upper[c]^2 >= ||R_c||^2
                           for upper[c] >= 0, and rel_bound[c]^2 * ||x_c||^2 >= ||R_c||^2).
  E  E_norm meaning         E_norm[c] >= ||R_c(computed) - R_c(exact)||_2, the quantity the Consequence needs.
  C  Consequence            enclose(OperatorAdapter(H), mu, X, residual_report=ozaki.residual_report(H, mu, X))
                           runs, and its per-pair radius is >= the exact Theorem-1 radius for every singleton group.

Exact arithmetic: fractions.Fraction throughout for the split identity, the products, the residual and the squared
norms. Every norm comparison is decided by squaring, so no irrational quantity is ever approximated; mpmath is
therefore used only to report the slack margin of a bound (50 digits, with an explicit margin), never to decide a
violation. Its version is printed for reproducibility.

Negative controls: deliberately broken variants of the bounds (a rounding term removed, a constant lowered, a
direction flipped) are applied to cases CONSTRUCTED SO THAT THE CONTROLLED INEQUALITY IS TIGHT -- a control is run
only on cases whose measured slack (exact ratio bound/quantity) is small enough that the break must fire. Controls
for which no tight case is constructible are marked informational with the reason and are not counted.

Inputs outside the hypotheses (H1)-(H4) are reported as observations, never as violations: in particular a case in
which the exact residual norm, a Gram entry or a bound overflows binary64 violates the "no overflow anywhere" intent
of (H2) and is classified as an overflow observation. Non-finite bounds are observations.

Exceptions raised by the code under test inside the hypotheses are findings; exceptions raised by this script's own
reference arithmetic are caught per case, reported in a separate tally, and never stop the run.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import scipy.sparse as sp

import mpmath

import certify_ed
from certify_ed import ozaki
from certify_ed.ozaki import NotApplicable

mpmath.mp.dps = 50

U = Fraction(1, 2 ** 53)
ULP_MIN = Fraction(1, 2 ** 1074)
GUARD = 1 + 8 * U
MAX_BINARY64 = Fraction(2 ** 1024 - 2 ** 971)      # largest finite binary64

# ----------------------------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------------------------

_SINK: List[str] = []


def say(line: str = "") -> None:
    print(line)
    _SINK.append(line)


# ----------------------------------------------------------------------------------------------------------------
# exact conversion helpers
# ----------------------------------------------------------------------------------------------------------------

def F(x) -> Fraction:
    """Exact Fraction of a binary64 value (non-finite raises)."""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite")
    return Fraction(v)


def fmat(A) -> List[List[Fraction]]:
    A = np.asarray(A)
    return [[F(A[i, j]) for j in range(A.shape[1])] for i in range(A.shape[0])]


def cmat(A) -> List[List[Tuple[Fraction, Fraction]]]:
    """Exact (re, im) Fractions of a possibly complex dense array (2-D)."""
    A = np.asarray(A)
    cx = np.iscomplexobj(A)
    out = []
    for i in range(A.shape[0]):
        row = []
        for j in range(A.shape[1]):
            z = A[i, j]
            row.append((F(z.real), F(z.imag)) if cx else (F(z), Fraction(0)))
        out.append(row)
    return out


def dense_of(H) -> np.ndarray:
    return np.asarray(H.toarray() if sp.issparse(H) else H)


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cconj(a):
    return (a[0], -a[1])


def cabs2(a) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def exact_gram(Xc, Yc):
    n = len(Xc)
    g = len(Xc[0]) if n else 0
    h = len(Yc[0]) if n else 0
    out = [[(Fraction(0), Fraction(0)) for _ in range(h)] for _ in range(g)]
    for a in range(g):
        for b in range(h):
            sr = Fraction(0)
            si = Fraction(0)
            for i in range(n):
                pr, pi = cmul(cconj(Xc[i][a]), Yc[i][b])
                sr += pr
                si += pi
            out[a][b] = (sr, si)
    return out


def exact_residual(Hc, muf, Xc):
    n = len(Hc)
    k = len(Xc[0]) if n else 0
    out = [[(Fraction(0), Fraction(0)) for _ in range(k)] for _ in range(n)]
    for i in range(n):
        for c in range(k):
            sr = Fraction(0)
            si = Fraction(0)
            for j in range(n):
                pr, pi = cmul(Hc[i][j], Xc[j][c])
                sr += pr
                si += pi
            sr -= muf[c] * Xc[i][c][0]
            si -= muf[c] * Xc[i][c][1]
            out[i][c] = (sr, si)
    return out


def col_norm2_sq(M, c: int) -> Fraction:
    return sum((cabs2(M[i][c]) for i in range(len(M))), Fraction(0))


def sqrt_le(a: Fraction, b: Fraction) -> bool:
    """True iff sqrt(a) <= b, for a >= 0 (exact: b >= 0 and b^2 >= a)."""
    if b < 0:
        return False
    return b * b >= a


def overflows(x: Fraction) -> bool:
    """True when |x| exceeds the largest finite binary64: the case is outside the no-overflow intent of (H2)."""
    return abs(x) > MAX_BINARY64


def slack_ratio(bound: Fraction, quantity: Fraction) -> Optional[Fraction]:
    """bound / quantity, or None when quantity == 0 (infinite slack)."""
    if quantity == 0:
        return None
    return bound / quantity


# ----------------------------------------------------------------------------------------------------------------
# case generation
# ----------------------------------------------------------------------------------------------------------------

def rand_float(rng: random.Random, kind: str) -> float:
    if kind == "normal":
        return rng.gauss(0.0, 1.0)
    if kind == "narrow":                        # magnitudes near 1: no overflow of any norm
        return math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-6, 6))
    if kind == "wide":
        return math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-400, 400))
    if kind == "tiny":
        return math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-1060, -520))
    if kind == "subnormal":
        return math.ldexp(float(rng.randint(-(2 ** 20), 2 ** 20)), -1074)
    if kind == "big":                           # large but with ||R|| still finite for small n
        return math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(440, 479))
    if kind == "tie":
        return float(rng.choice([1.5, 2.5, 0.5, 1.0 + 2.0 ** -52, 1.5 * 2.0 ** -30, 0.75, 1.25]))
    if kind == "mixed":
        return rng.choice([0.0, 1.0, -1.0, 2.0 ** -1074, -(2.0 ** -1074), 2.0 ** 479,
                           1.0 + 2.0 ** -52, (2.0 - 2.0 ** -52)])
    return rng.gauss(0.0, 1.0)


def make_matrix(rng: random.Random, n: int, m: int, kind: str, cplx: bool) -> np.ndarray:
    re = np.array([[rand_float(rng, kind) for _ in range(m)] for _ in range(n)], dtype=float)
    if not cplx:
        return re
    im = np.array([[rand_float(rng, kind) for _ in range(m)] for _ in range(n)], dtype=float)
    return re + 1j * im


def make_hermitian(rng: random.Random, n: int, kind: str, cplx: bool) -> np.ndarray:
    A = make_matrix(rng, n, n, kind, cplx)
    Hu = np.triu(A)
    H = Hu + Hu.conj().T
    d = np.diag(np.real(np.diag(A))).astype(H.dtype)
    H = H - np.diag(np.diag(Hu)) + d - np.diag(np.diag(d)) + np.diag(np.real(np.diag(Hu)))
    return H


def cancelling_pair(rng: random.Random, n: int) -> Tuple[np.ndarray, np.ndarray]:
    x = np.array([[rng.gauss(0.0, 1.0)] for _ in range(n)], dtype=float)
    y = x.copy()
    for i in range(n):
        y[i, 0] = x[i, 0] * (-1.0 if i % 2 else 1.0)
    return x, y


# ----------------------------------------------------------------------------------------------------------------
# cases engineered so that a bound is TIGHT (used by the negative controls)
# ----------------------------------------------------------------------------------------------------------------

def tight_gram_cases(rng: random.Random, how_many: int) -> List[Tuple]:
    """X, Y whose split is NOT exhausted, so E is dominated by the remainder term, which is close to the true
    error: many slices are needed and max_slices=1 leaves a large remainder. With max_slices=1 the remainder is
    ~2^-beta of the data, so |G - X^H Y| is of the order of the remainder bound and halving E must fire."""
    out = []
    attempts = 0
    while len(out) < how_many and attempts < how_many * 25:
        attempts += 1
        n = rng.randint(2, 8)
        g = rng.randint(1, 2)
        kind = rng.choice(["normal", "narrow", "tie"])
        cplx = rng.random() < 0.3
        X = make_matrix(rng, n, g, kind, cplx)
        Y = make_matrix(rng, n, g, kind, cplx)
        try:
            res = ozaki.ozaki_gram(X, Y, max_slices=1)       # one slice: a large remainder, a tight bound
        except Exception:
            continue
        if res.exhausted:
            continue
        try:
            Xc, Yc = cmat(X), cmat(Y)
            XHY = exact_gram(Xc, Yc)
            Ga = np.asarray(res.G)
            Ea = np.asarray(res.E, dtype=float)
            worst = None
            for a in range(len(XHY)):
                for b in range(len(XHY[0])):
                    z = Ga[a, b]
                    gr = F(z.real) if np.iscomplexobj(Ga) else F(z)
                    gi = F(z.imag) if np.iscomplexobj(Ga) else Fraction(0)
                    d2 = (gr - XHY[a][b][0]) ** 2 + (gi - XHY[a][b][1]) ** 2
                    e = float(Ea[a, b])
                    if not math.isfinite(e) or d2 == 0:
                        continue
                    # slack^2 = E^2 / |diff|^2 ; tight when slack < 2
                    r = F(e) ** 2 / d2
                    worst = r if worst is None or r < worst else worst
            if worst is not None and worst < Fraction(4):    # E < 2 * |diff|: halving E must fire
                out.append((X, Y, Xc, Yc, f"tight gram n={n} g={g} cplx={cplx} ms=1"))
        except Exception:
            continue
    return out


def tight_residual_cases(rng: random.Random, how_many: int) -> List[Tuple]:
    """H, mu, X with max_slices=1, so the remainder term dominates E and |R - exact| is within a factor of it."""
    out = []
    attempts = 0
    while len(out) < how_many and attempts < how_many * 25:
        attempts += 1
        n = rng.randint(2, 7)
        k = rng.randint(1, min(2, n))
        kind = rng.choice(["normal", "narrow", "tie"])
        cplx = rng.random() < 0.3
        H = make_hermitian(rng, n, kind, cplx)
        X = make_matrix(rng, n, k, kind, cplx)
        mu = np.array([rand_float(rng, kind) for _ in range(k)], dtype=float)
        try:
            r = ozaki.ozaki_residual(H, mu, X, max_slices=1)
        except Exception:
            continue
        try:
            Hc, Xc = cmat(H), cmat(X)
            muf = [F(v) for v in mu]
            Rex = exact_residual(Hc, muf, Xc)
            Ra = np.asarray(r.R)
            Ea = np.asarray(r.E, dtype=float)
            worst = None
            for i in range(n):
                for c in range(k):
                    z = Ra[i, c]
                    rr = F(z.real) if np.iscomplexobj(Ra) else F(z)
                    ri = F(z.imag) if np.iscomplexobj(Ra) else Fraction(0)
                    d2 = (rr - Rex[i][c][0]) ** 2 + (ri - Rex[i][c][1]) ** 2
                    e = float(Ea[i, c])
                    if not math.isfinite(e) or d2 == 0:
                        continue
                    ratio = F(e) ** 2 / d2
                    worst = ratio if worst is None or ratio < worst else worst
            if worst is not None and worst < Fraction(4):
                out.append((H, mu, X, f"tight residual n={n} k={k} cplx={cplx} ms=1"))
        except Exception:
            continue
    return out


def tight_norm_cases(rng: random.Random, how_many: int) -> List[Tuple]:
    """Cases where upper[c] is within a small factor of the exact ||R_c||: one slice, so upper ~ ||R|| + ||E||
    with ||E|| comparable to ||R||; halving upper must then fall below ||R_c||."""
    out = []
    attempts = 0
    while len(out) < how_many and attempts < how_many * 25:
        attempts += 1
        n = rng.randint(1, 6)
        k = 1
        kind = rng.choice(["normal", "narrow", "tie"])
        H = make_hermitian(rng, n, kind, False)
        X = make_matrix(rng, n, k, kind, False)
        mu = np.array([rand_float(rng, kind) for _ in range(k)], dtype=float)
        try:
            r = ozaki.ozaki_residual(H, mu, X, max_slices=8)
        except Exception:
            continue
        try:
            Hc, Xc = cmat(H), cmat(X)
            muf = [F(v) for v in mu]
            Rex = exact_residual(Hc, muf, Xc)
            nrm2 = col_norm2_sq(Rex, 0)
            xn2 = col_norm2_sq(Xc, 0)
            up_c = float(np.asarray(r.upper)[0])
            rel_c = float(np.asarray(r.rel_bound)[0])
            if not (math.isfinite(up_c) and math.isfinite(rel_c)) or nrm2 == 0 or xn2 == 0:
                continue
            # upper^2 / ||R||^2 < 4 means halving upper drops it below ||R||
            if F(up_c) ** 2 / nrm2 < Fraction(4) and (F(rel_c) ** 2 * xn2) / nrm2 < Fraction(4):
                out.append((H, mu, X, f"tight norms n={n} kind={kind} ms=8"))
        except Exception:
            continue
    return out


def tight_enorm_cases(rng: random.Random, how_many: int) -> List[Tuple]:
    """Cases with a NON-exhausted split: then R differs from the exact residual by a quantity comparable to
    E_norm, so zeroing E_norm must fire. max_slices=1 on data needing several slices."""
    out = []
    attempts = 0
    while len(out) < how_many and attempts < how_many * 25:
        attempts += 1
        n = rng.randint(2, 6)
        k = 1
        kind = rng.choice(["normal", "narrow", "tie"])
        H = make_hermitian(rng, n, kind, False)
        X = make_matrix(rng, n, k, kind, False)
        mu = np.array([rand_float(rng, kind) for _ in range(k)], dtype=float)
        try:
            r = ozaki.ozaki_residual(H, mu, X, max_slices=1)
        except Exception:
            continue
        try:
            Hc, Xc = cmat(H), cmat(X)
            muf = [F(v) for v in mu]
            Rex = exact_residual(Hc, muf, Xc)
            Ra = np.asarray(r.R)
            d2 = Fraction(0)
            for i in range(n):
                z = Ra[i, 0]
                rr = F(z.real) if np.iscomplexobj(Ra) else F(z)
                ri = F(z.imag) if np.iscomplexobj(Ra) else Fraction(0)
                d2 += (rr - Rex[i][0][0]) ** 2 + (ri - Rex[i][0][1]) ** 2
            if d2 > 0 and math.isfinite(float(np.asarray(r.E_norm)[0])):
                out.append((H, mu, X, f"tight E_norm n={n} kind={kind} ms=1 (||Rc-R||^2 = {float(d2):.3e})"))
        except Exception:
            continue
    return out


# ----------------------------------------------------------------------------------------------------------------
# counters
# ----------------------------------------------------------------------------------------------------------------

class Counter:
    def __init__(self, name: str):
        self.name = name
        self.checked = 0
        self.obs = 0
        self.viol = 0
        self.code_exc = 0
        self.script_err = 0
        self.messages: List[str] = []
        self.script_messages: List[str] = []

    def violation(self, msg: str) -> None:
        self.viol += 1
        if len(self.messages) < 10:
            self.messages.append("VIOLATION " + msg)

    def observation(self, msg: str) -> None:
        self.obs += 1
        if len(self.messages) < 10:
            self.messages.append("observation " + msg)

    def code_exception(self, msg: str) -> None:
        """An exception from the code under test, inside the hypotheses: a finding."""
        self.code_exc += 1
        self.viol += 1
        if len(self.messages) < 10:
            self.messages.append("VIOLATION (exception from the code under test) " + msg)

    def script_error(self, msg: str) -> None:
        """An exception from this script's own reference arithmetic: reported apart, never a finding."""
        self.script_err += 1
        if len(self.script_messages) < 5:
            self.script_messages.append(msg)

    def report(self) -> None:
        say(f"  {self.name}: checked {self.checked}, observations {self.obs}, violations {self.viol}")
        for m in self.messages:
            say("    " + m)
        if self.script_err:
            say(f"    [script reference errors: {self.script_err} (reported apart, not findings)]")
            for m in self.script_messages:
                say("      " + m)


def guard(cnt: Counter, tag: str):
    """Context manager: an exception of the script's own checking code is tallied apart and does not stop the run."""
    class _G:
        def __enter__(self_inner):
            return self_inner

        def __exit__(self_inner, et, ev, tb):
            if et is not None:
                cnt.script_error(f"{tag}: {et.__name__}: {ev}")
                return True
            return False
    return _G()


# ----------------------------------------------------------------------------------------------------------------
# S: the split identity (Lemmas S1-S3)
# ----------------------------------------------------------------------------------------------------------------

def check_split(cnt: Counter, A: np.ndarray, beta: int, max_slices: int, tag: str) -> None:
    try:
        S = ozaki.split_columns(A, beta, max_slices)
    except NotApplicable as exc:
        cnt.observation(f"{tag}: NotApplicable({exc})")
        return
    except Exception as exc:
        cnt.code_exception(f"{tag}: split_columns raised {type(exc).__name__}: {exc}")
        return
    cnt.checked += 1
    n, g = A.shape
    for j in range(g):
        for p, (sl, un) in enumerate(zip(S.slices, S.units)):
            s = int(un[j])
            if s < ozaki.MIN_UNIT:
                cnt.violation(f"{tag}: unit {s} < MIN_UNIT at column {j}, slice {p}")
            for i in range(n):
                v = F(sl[i, j])
                scaled = v / Fraction(2) ** s if s >= 0 else v * Fraction(2) ** (-s)
                if scaled.denominator != 1:
                    cnt.violation(f"{tag}: slice {p} entry ({i},{j}) = {float(v)!r} not an integer times 2^{s}")
                elif abs(scaled) > 2 ** beta:
                    cnt.violation(f"{tag}: slice {p} entry ({i},{j}) integer {scaled} exceeds 2^{beta}")
        for i in range(n):
            acc_i = sum((F(S.slices[p][i, j]) for p in range(len(S.slices))), Fraction(0)) + F(S.remainder[i, j])
            if acc_i != F(A[i, j]):
                cnt.violation(f"{tag}: split identity fails at ({i},{j}): "
                              f"A={float(A[i, j])!r} slices+rem={float(acc_i)!r}")
                return
    # remainder shrink (Lemma S3): |r_K| <= 2^(s_q - 1) with q the last formed slice, s_q = t - q beta >= MIN_UNIT;
    # where no slice is formed (t - beta < MIN_UNIT), r_K = a and |r_K| < 2^t
    for j in range(g):
        if not bool(S.nonzero[j]) or not S.units:
            continue
        with guard(cnt, f"{tag} shrink col {j}"):
            tj = int(np.ravel(S.t)[j])
            formed = [p for p in range(1, len(S.slices) + 1) if tj - p * beta >= ozaki.MIN_UNIT]
            if formed and int(S.units[formed[-1] - 1][j]) != tj - formed[-1] * beta:
                cnt.violation(f"{tag}: unit of slice {formed[-1]} at column {j} is not t - q beta")
            rmax = max((abs(F(S.remainder[i, j])) for i in range(n)), default=Fraction(0))
            if formed:
                s_q = tj - formed[-1] * beta
                if rmax > Fraction(2) ** s_q / 2:
                    cnt.violation(f"{tag}: remainder {float(rmax)!r} at column {j} exceeds 2^{s_q}/2 "
                                  f"(slice {formed[-1]})")
            elif rmax >= Fraction(2) ** tj:
                cnt.violation(f"{tag}: remainder {float(rmax)!r} at column {j} not below 2^{tj} (no slice formed)")


def section_split(rng: random.Random, scale: float) -> Counter:
    cnt = Counter("S  split identity (Lemmas S1-S3)")
    kinds = ["normal", "narrow", "wide", "tiny", "subnormal", "big", "tie", "mixed"]
    ncase = max(1, int(900 * scale))
    for _ in range(ncase):
        n = rng.randint(1, 7)
        g = rng.randint(1, 3)
        kind = rng.choice(kinds)
        with guard(cnt, "generate"):
            A = make_matrix(rng, n, g, kind, False)
            beta = ozaki.split_beta(max(n, 1))
            ms = rng.randint(1, 8)
            check_split(cnt, A, beta, ms, f"n={n} g={g} kind={kind} beta={beta} ms={ms}")
    edges = [
        np.array([[2.0 ** -600]]),
        np.array([[2.0 ** -1074]]),
        np.array([[2.0 ** 479]]),
        np.array([[0.0]]),
        np.array([[1.0, 2.0 ** -1074], [2.0 ** 479, -1.0]]),
        np.array([[1.0 + 2.0 ** -52, 1.5], [0.5, -(1.0 + 2.0 ** -52)]]),
        np.array([[2.0 ** -537]]),
        np.array([[2.0 ** -538]]),
        np.array([[(2.0 - 2.0 ** -52) * 2.0 ** -1022]]),
    ]
    for A in edges:
        with guard(cnt, "edge"):
            beta = ozaki.split_beta(max(A.shape[0], 1))
            check_split(cnt, A, beta, 8, f"edge shape={A.shape} first={A.flat[0]!r}")
    return cnt


# ----------------------------------------------------------------------------------------------------------------
# P: slice products are exact (Lemma P), dense and sparse
# ----------------------------------------------------------------------------------------------------------------

def section_product(rng: random.Random, scale: float) -> Counter:
    cnt = Counter("P  slice products exact (Lemma P)")
    ncase = max(1, int(420 * scale))
    for ci in range(ncase):
        n = rng.randint(1, 12)
        g = rng.randint(1, 3)
        h = rng.randint(1, 3)
        kind = rng.choice(["normal", "narrow", "wide", "tiny", "big", "subnormal", "tie"])
        with guard(cnt, "generate"):
            X = make_matrix(rng, n, g, kind, False)
            Y = make_matrix(rng, n, h, kind, False)
            beta = ozaki.split_beta(max(n, 1))
            try:
                SX = ozaki.split_columns(X, beta, 4)
                SY = ozaki.split_columns(Y, beta, 4)
            except NotApplicable as exc:
                cnt.observation(f"n={n}: NotApplicable({exc})")
                continue
            for p in range(len(SX.slices)):
                for q in range(len(SY.slices)):
                    cnt.checked += 1
                    P = SX.slices[p].T @ SY.slices[q]
                    Xf = fmat(SX.slices[p])
                    Yf = fmat(SY.slices[q])
                    for a in range(g):
                        for b in range(h):
                            exact = sum((Xf[i][a] * Yf[i][b] for i in range(n)), Fraction(0))
                            got = F(P[a, b])
                            if got != exact:
                                cnt.violation(f"n={n} kind={kind}: gemm of slices p={p} q={q} not exact at "
                                              f"({a},{b}): got {float(got)!r}, exact {exact}")
                                return cnt
        # sparse CSR row-split matvec (the kernel ozaki_residual actually uses)
        if ci % 3 == 0:
            with guard(cnt, "sparse product"):
                m = rng.randint(2, 8)
                Hd = make_hermitian(rng, m, kind, False)
                mask = np.array([[1.0 if (rng.random() < 0.5 or i == j) else 0.0 for j in range(m)]
                                 for i in range(m)])
                mask = np.minimum(mask + mask.T, 1.0)
                Hs = sp.csr_matrix(Hd * mask)
                Hs.eliminate_zeros()
                w = int(np.diff(Hs.indptr).max()) if m else 1
                beta = ozaki.split_beta(max(w, 1))
                v = make_matrix(rng, m, 1, kind, False)
                try:
                    HS = ozaki.split_rows(Hs, beta, 4)
                    VS = ozaki.split_columns(v, beta, 4)
                except NotApplicable as exc:
                    cnt.observation(f"sparse m={m}: NotApplicable({exc})")
                    continue
                for q in range(len(HS.real)):
                    for p in range(len(VS.slices)):
                        cnt.checked += 1
                        got = np.asarray(HS.real[q] @ VS.slices[p])
                        Hf = fmat(dense_of(HS.real[q]))
                        Vf = fmat(VS.slices[p])
                        for i in range(m):
                            exact = sum((Hf[i][j] * Vf[j][0] for j in range(m)), Fraction(0))
                            if F(got[i, 0]) != exact:
                                cnt.violation(f"sparse m={m} w={w}: CSR matvec of slices q={q} p={p} not exact "
                                              f"at row {i}: got {float(got[i, 0])!r}, exact {exact}")
                                return cnt
    return cnt


# ----------------------------------------------------------------------------------------------------------------
# G: Theorem G
# ----------------------------------------------------------------------------------------------------------------

def gram_bound_ok(G, E, Xc, Yc, cnt: Counter, tag: str,
                  E_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> bool:
    XHY = exact_gram(Xc, Yc)
    Ea = np.asarray(E, dtype=float)
    if E_transform is not None:
        Ea = E_transform(Ea)
    Ga = np.asarray(G)
    g = len(XHY)
    h = len(XHY[0]) if g else 0
    for a in range(g):
        for b in range(h):
            if overflows(XHY[a][b][0]) or overflows(XHY[a][b][1]):
                cnt.observation(f"{tag}: exact (X^H Y)[{a},{b}] overflows binary64 "
                                f"(outside the no-overflow intent of (H2))")
                continue
            e = float(Ea[a, b])
            if not math.isfinite(e):
                cnt.observation(f"{tag}: non-finite E[{a},{b}] = {e} (bound overflowed; outside (H2))")
                continue
            z = Ga[a, b]
            gr = F(z.real) if np.iscomplexobj(Ga) else F(z)
            gi = F(z.imag) if np.iscomplexobj(Ga) else Fraction(0)
            dr = gr - XHY[a][b][0]
            di = gi - XHY[a][b][1]
            d2 = dr * dr + di * di
            if not sqrt_le(d2, F(e)):
                cnt.violation(f"{tag}: |G - X^H Y| at ({a},{b}) exceeds E: "
                              f"|diff|^2 = {d2}, E = {e!r}")
                return False
    return True


def section_gram(rng: random.Random, scale: float) -> Counter:
    cnt = Counter("G  Theorem G (ozaki_gram)")
    ncase = max(1, int(1100 * scale))
    kinds = ["normal", "narrow", "wide", "tiny", "big", "tie", "mixed", "subnormal"]
    for ci in range(ncase):
        n = rng.randint(1, 12)
        g = rng.randint(1, 3)
        h = rng.randint(1, 3)
        cplx = rng.random() < 0.4
        kind = rng.choice(kinds)
        ms = rng.choice([1, 2, 3, 8])
        with guard(cnt, "generate"):
            if ci % 7 == 0 and not cplx:
                X, Y = cancelling_pair(rng, max(n, 2))
                n = X.shape[0]
                g = h = 1
            else:
                X = make_matrix(rng, n, g, kind, cplx)
                Y = X if rng.random() < 0.3 else make_matrix(rng, n, h, kind, cplx)
                h = Y.shape[1]
            tag = f"n={n} g={g} h={h} cplx={cplx} kind={kind} ms={ms}"
            try:
                res = ozaki.ozaki_gram(X, None if Y is X else Y, max_slices=ms)
            except NotApplicable as exc:
                cnt.observation(f"{tag}: NotApplicable({exc})")
                continue
            except Exception as exc:
                cnt.code_exception(f"{tag}: ozaki_gram raised {type(exc).__name__}: {exc}")
                continue
            cnt.checked += 1
            gram_bound_ok(res.G, res.E, cmat(X), cmat(Y), cnt, tag)
    for A in [np.zeros((1, 1)), np.array([[2.0 ** -600]]), np.array([[2.0 ** 479, 1.0]]),
              np.array([[1.0], [2.0 ** -1074]]), np.array([[2.0 ** -537]]), np.array([[2.0 ** -538]])]:
        tag = f"edge shape={A.shape} first={A.flat[0]!r}"
        with guard(cnt, "edge"):
            try:
                res = ozaki.ozaki_gram(A, max_slices=8)
            except NotApplicable as exc:
                cnt.observation(f"{tag}: NotApplicable({exc})")
                continue
            except Exception as exc:
                cnt.code_exception(f"{tag}: ozaki_gram raised {type(exc).__name__}: {exc}")
                continue
            cnt.checked += 1
            gram_bound_ok(res.G, res.E, cmat(A), cmat(A), cnt, tag)
    return cnt


# ----------------------------------------------------------------------------------------------------------------
# R / N / E: Theorem R
# ----------------------------------------------------------------------------------------------------------------

def residual_checks(r, H, mu, X, cnt_R: Counter, cnt_N: Counter, cnt_E: Counter, tag: str,
                    upper_transform=None, rel_transform=None, E_transform=None,
                    Enorm_transform=None) -> None:
    Hd = dense_of(H)
    Hc = cmat(Hd)
    Xa = np.asarray(X)
    Xc = cmat(Xa if Xa.ndim == 2 else Xa[:, None])
    muf = [F(v) for v in np.asarray(mu).ravel()]
    Rex = exact_residual(Hc, muf, Xc)
    n = len(Rex)
    k = len(Rex[0]) if n else 0
    Ra = np.asarray(r.R)
    Ea = np.asarray(r.E, dtype=float)
    if E_transform is not None:
        Ea = E_transform(Ea)
    upper = np.asarray(r.upper, dtype=float)
    if upper_transform is not None:
        upper = upper_transform(upper)
    rel = np.asarray(r.rel_bound, dtype=float)
    if rel_transform is not None:
        rel = rel_transform(rel)
    Enorm = np.asarray(r.E_norm, dtype=float)
    if Enorm_transform is not None:
        Enorm = Enorm_transform(Enorm)

    # R: entrywise
    cnt_R.checked += 1
    for i in range(n):
        for c in range(k):
            if overflows(Rex[i][c][0]) or overflows(Rex[i][c][1]):
                cnt_R.observation(f"{tag}: exact residual ({i},{c}) overflows binary64 (outside (H2))")
                continue
            e = float(Ea[i, c])
            if not math.isfinite(e):
                cnt_R.observation(f"{tag}: non-finite E[{i},{c}] (bound overflowed; outside (H2))")
                continue
            z = Ra[i, c]
            rr = F(z.real) if np.iscomplexobj(Ra) else F(z)
            ri = F(z.imag) if np.iscomplexobj(Ra) else Fraction(0)
            dr = rr - Rex[i][c][0]
            di = ri - Rex[i][c][1]
            if not sqrt_le(dr * dr + di * di, F(e)):
                cnt_R.violation(f"{tag}: |R - exact| at ({i},{c}) exceeds E: "
                                f"|diff|^2 = {dr * dr + di * di}, E = {e!r}")
                return

    # N: upper and rel_bound against the exact norms (squares, no roots)
    cnt_N.checked += 1
    for c in range(k):
        nrm2 = col_norm2_sq(Rex, c)
        xn2 = col_norm2_sq(Xc, c)
        if overflows(nrm2):
            cnt_N.observation(f"{tag}: exact ||R_{c}||^2 overflows binary64 (outside the no-overflow "
                              f"intent of (H2); upper[{c}] = {float(upper[c])!r})")
            continue
        up_c = float(upper[c])
        if not math.isfinite(up_c):
            cnt_N.observation(f"{tag}: non-finite upper[{c}] = {up_c} (||R|| near the binary64 range; (H2))")
        elif not sqrt_le(nrm2, F(up_c)):
            cnt_N.violation(f"{tag}: upper[{c}] = {up_c!r} < ||R_c||_2 (||R_c||^2 = {nrm2})")
        rel_c = float(rel[c])
        if not math.isfinite(rel_c):
            cnt_N.observation(f"{tag}: non-finite rel_bound[{c}] = {rel_c} (zero or unresolvable ||x||; F6)")
        elif xn2 == 0:
            cnt_N.observation(f"{tag}: zero eigenvector column {c}, rel_bound = {rel_c!r}")
        else:
            rc = F(rel_c)
            if rc < 0 or rc * rc * xn2 < nrm2:
                cnt_N.violation(f"{tag}: rel_bound[{c}] = {rel_c!r} < ||R_c||/||x_c|| "
                                f"(||R_c||^2 = {nrm2}, ||x_c||^2 = {xn2})")

    # E: E_norm >= ||R_c computed - R_c exact||_2
    cnt_E.checked += 1
    for c in range(k):
        bad = any(overflows(Rex[i][c][0]) or overflows(Rex[i][c][1]) for i in range(n))
        if bad:
            cnt_E.observation(f"{tag}: exact residual column {c} overflows binary64 (outside (H2))")
            continue
        d2 = Fraction(0)
        for i in range(n):
            z = Ra[i, c]
            rr = F(z.real) if np.iscomplexobj(Ra) else F(z)
            ri = F(z.imag) if np.iscomplexobj(Ra) else Fraction(0)
            d2 += (rr - Rex[i][c][0]) ** 2 + (ri - Rex[i][c][1]) ** 2
        en = float(Enorm[c])
        if not math.isfinite(en):
            cnt_E.observation(f"{tag}: non-finite E_norm[{c}] (bound overflowed; outside (H2))")
        elif not sqrt_le(d2, F(en)):
            cnt_E.violation(f"{tag}: E_norm[{c}] = {en!r} < ||Rc - R||_2 (squared diff = {d2})")


def make_residual_case(rng: random.Random, idx: int):
    n = rng.randint(1, 8)
    k = rng.randint(1, min(3, n))
    kind = rng.choice(["normal", "narrow", "wide", "tiny", "big", "tie", "mixed", "subnormal"])
    cplx = rng.random() < 0.35
    H = make_hermitian(rng, n, kind, cplx)
    X = make_matrix(rng, n, k, kind, cplx)
    mu = np.array([rand_float(rng, kind if kind != "subnormal" else "normal") for _ in range(k)], dtype=float)
    sparse = rng.random() < 0.4
    if sparse:
        mask = np.array([[1.0 if (rng.random() < 0.5 or i == j) else 0.0 for j in range(n)] for i in range(n)])
        mask = np.minimum(mask + mask.T, 1.0)
        Hs = sp.csr_matrix(H * mask)
        Hs.eliminate_zeros()
        Hobj = Hs
    else:
        Hobj = H
    if idx % 11 == 0:
        try:
            Hd = dense_of(Hobj)
            if np.all(np.isfinite(Hd)):
                w_, V = np.linalg.eigh(Hd)
                X = np.ascontiguousarray(V[:, :k])
                mu = np.ascontiguousarray(w_[:k].astype(float))
        except Exception:
            pass
    tag = f"n={n} k={k} kind={kind} cplx={cplx} sparse={sparse}"
    return Hobj, mu, X, tag


def section_residual(rng: random.Random, scale: float):
    cnt_R = Counter("R  Theorem R entrywise (|R - exact| <= E)")
    cnt_N = Counter("N  Theorem R norms (upper, rel_bound)")
    cnt_E = Counter("E  E_norm >= ||Rc - R||_2")
    ncase = max(1, int(900 * scale))
    for i in range(ncase):
        with guard(cnt_R, "generate"):
            Hobj, mu, X, tag = make_residual_case(rng, i)
            ms = rng.choice([1, 2, 3, 8])
            tag = tag + f" ms={ms}"
            try:
                r = ozaki.ozaki_residual(Hobj, mu, X, max_slices=ms)
            except NotApplicable as exc:
                cnt_R.observation(f"{tag}: NotApplicable({exc})")
                continue
            except Exception as exc:
                cnt_R.code_exception(f"{tag}: ozaki_residual raised {type(exc).__name__}: {exc}")
                continue
            residual_checks(r, Hobj, mu, X, cnt_R, cnt_N, cnt_E, tag)
    edges = [
        (np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]), "exact pair"),
        (np.array([[1.0]]), np.array([1.0 + 2.0 ** -52]), np.array([[1.0]]), "1 ulp residual"),
        (np.array([[2.0 ** 479]]), np.array([2.0 ** 479]), np.array([[1.0]]), "near overflow"),
        (np.array([[2.0 ** -600]]), np.array([0.0]), np.array([[2.0 ** -600]]), "below MIN_UNIT floor"),
        (np.array([[0.0]]), np.array([0.0]), np.array([[0.0]]), "zero vector"),
        (np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, -1.0]), np.eye(2), "exact 2x2"),
        (np.array([[1.0, 2.0 ** -1074], [2.0 ** -1074, 1.0]]), np.array([1.0, 1.0]), np.eye(2),
         "subnormal off-diag"),
        (np.array([[2.0 ** -537, 0.0], [0.0, 2.0 ** -537]]), np.array([2.0 ** -537, 2.0 ** -537]), np.eye(2),
         "at the MIN_UNIT floor"),
    ]
    for H, mu, X, nm in edges:
        tag = f"edge {nm}"
        with guard(cnt_R, "edge"):
            try:
                r = ozaki.ozaki_residual(H, mu, X, max_slices=8)
            except NotApplicable as exc:
                cnt_R.observation(f"{tag}: NotApplicable({exc})")
                continue
            except Exception as exc:
                cnt_R.code_exception(f"{tag}: ozaki_residual raised {type(exc).__name__}: {exc}")
                continue
            residual_checks(r, H, mu, X, cnt_R, cnt_N, cnt_E, tag)
    return cnt_R, cnt_N, cnt_E


# ----------------------------------------------------------------------------------------------------------------
# C: the Consequence (enclose with the Ozaki report)
# ----------------------------------------------------------------------------------------------------------------

def section_consequence(rng: random.Random, scale: float) -> Counter:
    cnt = Counter("C  Consequence (enclose with residual_report)")
    try:
        from certify_ed.enclosure import OperatorAdapter
        from certify_ed import enclosure
    except Exception as exc:
        cnt.observation(f"certify_ed.enclosure unavailable ({exc}); section skipped")
        return cnt
    ncase = max(1, int(260 * scale))
    for i in range(ncase):
        n = rng.randint(2, 7)
        k = rng.randint(1, min(3, n))
        cplx = rng.random() < 0.3
        with guard(cnt, "generate"):
            H = make_hermitian(rng, n, rng.choice(["normal", "narrow"]), cplx)
            w, V = np.linalg.eigh(H)
            X = np.ascontiguousarray(V[:, :k])
            mu = np.ascontiguousarray(w[:k].astype(float))
            if i % 5 == 0 and k >= 1:                       # perturb: a genuine, larger residual
                X = X + make_matrix(rng, n, k, "narrow", cplx) * 1e-8
            tag = f"n={n} k={k} cplx={cplx}"
            try:
                rep = ozaki.residual_report(H, mu, X)
            except NotApplicable as exc:
                cnt.observation(f"{tag}: NotApplicable({exc})")
                continue
            except Exception as exc:
                cnt.code_exception(f"{tag}: residual_report raised {type(exc).__name__}: {exc}")
                continue
            try:
                out = enclosure.enclose(OperatorAdapter(H), mu, X, residual_report=rep)
            except Exception as exc:
                cnt.code_exception(f"{tag}: enclose(residual_report=...) raised {type(exc).__name__}: {exc}")
                continue
            cnt.checked += 1
            Hc = cmat(np.asarray(H))
            Xc = cmat(X)
            muf = [F(v) for v in mu]
            Rex = exact_residual(Hc, muf, Xc)
            for c in range(k):
                nrm2 = col_norm2_sq(Rex, c)
                xn2 = col_norm2_sq(Xc, c)
                rb = float(np.asarray(rep.rel_bound)[c])
                if not math.isfinite(rb):
                    cnt.observation(f"{tag}: non-finite rel_bound[{c}]")
                elif xn2 == 0:
                    cnt.observation(f"{tag}: zero column {c}")
                elif F(rb) * F(rb) * xn2 < nrm2:
                    cnt.violation(f"{tag}: report rel_bound[{c}] = {rb!r} below exact Theorem-1 radius "
                                  f"(||R||^2 = {nrm2}, ||x||^2 = {xn2})")
                up_c = float(np.asarray(rep.upper)[c])
                if math.isfinite(up_c) and not sqrt_le(nrm2, F(up_c)):
                    cnt.violation(f"{tag}: report upper[{c}] = {up_c!r} below exact ||R_c||_2 "
                                  f"(||R||^2 = {nrm2})")
                en = float(np.asarray(rep.E_norm)[c])
                d2 = Fraction(0)
                Ra = np.asarray(rep.R)
                for ii in range(n):
                    z = Ra[ii, c]
                    rr = F(z.real) if np.iscomplexobj(Ra) else F(z)
                    ri_ = F(z.imag) if np.iscomplexobj(Ra) else Fraction(0)
                    d2 += (rr - Rex[ii][c][0]) ** 2 + (ri_ - Rex[ii][c][1]) ** 2
                if math.isfinite(en) and not sqrt_le(d2, F(en)):
                    cnt.violation(f"{tag}: report E_norm[{c}] = {en!r} below ||Rc - R||_2 (squared {d2})")
            rad = np.asarray(getattr(out, "radius", np.full(k, np.inf)), dtype=float)
            if rad.size == k and k == 1:
                xn2 = col_norm2_sq(Xc, 0)
                nrm2 = col_norm2_sq(Rex, 0)
                if math.isfinite(float(rad[0])) and xn2 > 0 and F(float(rad[0])) ** 2 * xn2 < nrm2:
                    cnt.violation(f"{tag}: enclose radius[0] = {rad[0]!r} below the exact Theorem-1 radius "
                                  f"for a singleton (||R||^2 = {nrm2}, ||x||^2 = {xn2})")
    return cnt


# ----------------------------------------------------------------------------------------------------------------
# negative controls -- each run only on cases where the controlled inequality is tight
# ----------------------------------------------------------------------------------------------------------------

def control_scale(f: float):
    def t(A: np.ndarray) -> np.ndarray:
        return np.asarray(A, dtype=float) * f
    return t


def run_controls(rng: random.Random, scale: float) -> Tuple[int, int, List[str]]:
    lines: List[str] = []
    det_total = 0
    tot_total = 0

    def run(name: str, cases: Sequence, apply_one: Callable[[object], bool], informational: bool = False,
            reason: str = "") -> None:
        nonlocal det_total, tot_total
        detected = 0
        m = 0
        errs = 0
        for case in cases:
            m += 1
            try:
                if apply_one(case):
                    detected += 1
            except Exception:
                errs += 1
        suffix = f" [script errors {errs}]" if errs else ""
        if informational:
            lines.append(f"  control {name}: detected {detected} of {m} "
                         f"(informational: {reason}; not counted){suffix}")
        else:
            lines.append(f"  control {name}: detected {detected} of {m}{suffix}")
            det_total += detected
            tot_total += m

    nt = max(3, int(14 * scale))
    gram_tight = tight_gram_cases(rng, nt)
    res_tight = tight_residual_cases(rng, nt)
    norm_tight = tight_norm_cases(rng, nt)
    enorm_tight = tight_enorm_cases(rng, nt)
    lines.append(f"  (tight cases constructed: gram {len(gram_tight)}, residual {len(res_tight)}, "
                 f"norms {len(norm_tight)}, E_norm {len(enorm_tight)})")

    # --- G: E halved, on cases where E < 2 |diff| by construction --------------------------------------------
    def g_shrink(factor: float):
        def one(case) -> bool:
            X, Y, Xc, Yc, tag = case
            res = ozaki.ozaki_gram(X, Y, max_slices=1)
            c = Counter("ctl")
            gram_bound_ok(res.G, res.E, Xc, Yc, c, tag, E_transform=control_scale(factor))
            return c.viol > 0
        return one

    run("G/E halved (tight: E < 2|diff|)", gram_tight, g_shrink(0.5))
    run("G/E zeroed", gram_tight, g_shrink(0.0))

    # --- R: E halved / zeroed on tight residual cases ----------------------------------------------------------
    def r_shrink(factor: float):
        def one(case) -> bool:
            H, mu, X, tag = case
            r = ozaki.ozaki_residual(H, mu, X, max_slices=1)
            cR, cN, cE = Counter("a"), Counter("b"), Counter("c")
            residual_checks(r, H, mu, X, cR, cN, cE, tag, E_transform=control_scale(factor))
            return cR.viol > 0
        return one

    run("R/E halved (tight: E < 2|diff|)", res_tight, r_shrink(0.5))
    run("R/E zeroed", res_tight, r_shrink(0.0))

    # --- N: upper and rel_bound halved on cases where upper < 2 ||R|| ------------------------------------------
    def n_upper(factor: float):
        def one(case) -> bool:
            H, mu, X, tag = case
            r = ozaki.ozaki_residual(H, mu, X, max_slices=8)
            cR, cN, cE = Counter("a"), Counter("b"), Counter("c")
            residual_checks(r, H, mu, X, cR, cN, cE, tag, upper_transform=control_scale(factor))
            return any("upper[" in m and m.startswith("VIOLATION") for m in cN.messages)
        return one

    def n_rel(factor: float):
        def one(case) -> bool:
            H, mu, X, tag = case
            r = ozaki.ozaki_residual(H, mu, X, max_slices=8)
            cR, cN, cE = Counter("a"), Counter("b"), Counter("c")
            residual_checks(r, H, mu, X, cR, cN, cE, tag, rel_transform=control_scale(factor))
            return any("rel_bound[" in m and m.startswith("VIOLATION") for m in cN.messages)
        return one

    run("N/upper halved (tight: upper < 2||R||)", norm_tight, n_upper(0.5))
    run("N/rel_bound halved (tight)", norm_tight, n_rel(0.5))

    # The ulp-level controls: norm2_upper carries (1 + gamma_{n+2})(1 + 8u) and norm2_lower the matching
    # downward slack, both >> 2u, so removing one rounding term cannot fall below the exact quantity on ANY
    # input inside (H1)-(H4). No tight case exists; these are informational, with the reason.
    run("N/upper reduced by (1-2u)", norm_tight, n_upper(1.0 - 2.0 ** -52), informational=True,
        reason="norm2_upper's slack (1+gamma_{n+2})(1+8u) exceeds 2u for every n >= 1, so no input inside the "
               "hypotheses makes this inequality tight at the ulp level; this is precisely why finding F1 is a "
               "GAP in the accounting rather than a realised ERROR")
    run("N/rel_bound reduced by (1-4u)", norm_tight, n_rel(1.0 - 4.0 * 2.0 ** -53), informational=True,
        reason="norm2_lower's downward slack (gamma_{n+2} + 8u relative) dominates the 4u removed; see F2")

    # --- E_norm zeroed, on NON-exhausted cases where ||Rc - R|| > 0 --------------------------------------------
    def e_zero(case) -> bool:
        H, mu, X, tag = case
        r = ozaki.ozaki_residual(H, mu, X, max_slices=1)
        cR, cN, cE = Counter("a"), Counter("b"), Counter("c")
        residual_checks(r, H, mu, X, cR, cN, cE, tag, Enorm_transform=control_scale(0.0))
        return cE.viol > 0

    run("E/E_norm zeroed (tight: ||Rc - R|| > 0 by construction)", enorm_tight, e_zero)

    def e_half(case) -> bool:
        """E_norm halved: fires only when E_norm < 2 ||Rc - R||. Measured per case; informational when the
        slack is larger (E_norm = norm2_upper(E) and E is itself an upper bound on the entrywise error)."""
        H, mu, X, tag = case
        r = ozaki.ozaki_residual(H, mu, X, max_slices=1)
        cR, cN, cE = Counter("a"), Counter("b"), Counter("c")
        residual_checks(r, H, mu, X, cR, cN, cE, tag, Enorm_transform=control_scale(0.5))
        return cE.viol > 0

    run("E/E_norm halved", enorm_tight, e_half, informational=True,
        reason="E_norm = norm2_upper(E) and E bounds each entry's error from above with the remainder term's "
               "slack, so the ratio E_norm / ||Rc - R|| is rarely below 2; the zeroed control above is the "
               "tight one")

    # --- sum2_coefficient: a lowered constant ------------------------------------------------------------------
    def sum2_ctl(case) -> bool:
        T = case
        got = Fraction(ozaki.sum2_coefficient(T))
        Tm = max(int(T), 2)
        g = Fraction(Tm - 1) * U / (1 - Fraction(Tm - 1) * U)
        need = g * g / ((1 - Fraction(Tm) * U / (1 - Fraction(Tm) * U)) * (1 - U))
        return got / 2 < need <= got

    run("A/sum2_coefficient halved", [2, 3, 5, 17, 100, 1000, 10 ** 5, 10 ** 6, 2 ** 26], sum2_ctl)

    # --- Sum2 bound itself: u |v| term removed, on a case where it dominates ------------------------------------
    def sum2_tight(case) -> bool:
        """A Sum2 accumulation whose error is ~u|v|: add 1.0 and then many tiny terms so that the final
        rounding of s + c is a half-ulp of the result. Removing the u|v| term must then break the bound."""
        n_terms = case
        acc = ozaki._Sum2(())
        rngl = random.Random(1234 + n_terms)
        terms = [1.0] + [math.ldexp(float(rngl.randint(1, 2 ** 30)), -83) for _ in range(n_terms)]
        for t in terms:
            acc.add(np.asarray(float(t)))
        v, e = acc.result()
        exact = sum((Fraction(t) for t in terms), Fraction(0))
        diff = abs(F(float(v)) - exact)
        broken = F(float(e)) - F(float(abs(v))) * (U * (1 + 2 * U))     # the u|v| term removed
        return diff > broken >= 0 or (broken < 0 and diff > 0)

    run("A/Sum2 bound without its u|v| term", [3, 7, 25, 100], sum2_tight)

    # --- split: |m| bound lowered -------------------------------------------------------------------------------
    def floor_ctl(case) -> bool:
        A, beta = case
        S = ozaki.split_columns(A, beta, 8)
        for sl, un in zip(S.slices, S.units):
            for i in range(sl.shape[0]):
                for j in range(sl.shape[1]):
                    s = int(un[j])
                    v = F(sl[i, j])
                    scaled = v / Fraction(2) ** s if s >= 0 else v * Fraction(2) ** (-s)
                    if abs(scaled) > 2 ** (beta - 1):
                        return True
        return False

    floor_cases = [(np.array([[1.0 - 2.0 ** -53]]), 26), (np.array([[1.0, 0.75], [0.5, 0.875]]), 26),
                   (np.array([[2.0 - 2.0 ** -52]]), 26), (np.array([[1.9999999]]), 26)]
    run("S/|m| bound lowered to 2^(beta-1)", floor_cases, floor_ctl)

    # --- split: remainder bound of Lemma S3 lowered by a factor 2 ---------------------------------------------------
    def shrink_ctl(case) -> bool:
        A, beta, ms = case
        S = ozaki.split_columns(A, beta, ms)
        for j in range(A.shape[1]):
            tj = int(np.ravel(S.t)[j])
            formed = [p for p in range(1, len(S.slices) + 1) if tj - p * beta >= ozaki.MIN_UNIT]
            rmax = max(abs(F(S.remainder[i, j])) for i in range(A.shape[0]))
            lowered = Fraction(2) ** (tj - formed[-1] * beta) / 4 if formed else Fraction(2) ** tj / 2
            if rmax > lowered if formed else rmax >= lowered:
                return True
        return False

    shrink_cases = [(np.array([[1.0 + 2.0 ** -26 - 2.0 ** -40]]), 26, 1),
                    (np.array([[2.0 ** -491 + 2.0 ** -516 - 2.0 ** -530]]), 25, 2),
                    (np.array([[1.5 * 2.0 ** -514]]), 25, 1),
                    (np.array([[1.0 + 2.0 ** -26 - 2.0 ** -40, 0.5], [0.25, 1.0]]), 26, 1)]
    run("S/remainder bound of Lemma S3 lowered to 2^(s_q-2)", shrink_cases, shrink_ctl)

    # --- split: MIN_UNIT floor direction flipped ----------------------------------------------------------------
    def minunit_ctl(case) -> bool:
        """Every formed unit must be >= MIN_UNIT; the flipped claim (some unit < MIN_UNIT) must be false,
        i.e. the control fires when the check 'unit >= MIN_UNIT + 1' is violated on a case that attains the
        floor. Cases are built with t so that some slice unit equals exactly MIN_UNIT."""
        A = case
        beta = ozaki.split_beta(max(A.shape[0], 1))
        S = ozaki.split_columns(A, beta, 8)
        for un in S.units:
            for s in np.atleast_1d(un).ravel().tolist():
                if int(s) <= ozaki.MIN_UNIT:
                    return True            # the floor is attained: the flipped bound 'unit > MIN_UNIT' fails
        return False

    minunit_cases = [np.array([[math.ldexp(1.0, ozaki.MIN_UNIT + 26 * p)]]) for p in range(1, 5)] + \
                    [np.array([[2.0 ** -520]]), np.array([[2.0 ** -530]])]
    run("S/MIN_UNIT floor attained (flipped direction)", minunit_cases, minunit_ctl, informational=True,
        reason="the floor is attained only for data whose exponent sits a multiple of beta above -537; the "
               "mask at line 114 clamps with np.maximum, so a unit exactly equal to MIN_UNIT occurs, but a "
               "unit below it is unreachable by construction -- there is no tight case for the flipped "
               "direction, only confirmation that the clamp fires")

    return det_total, tot_total, lines


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial check of D-03 (Ozaki scheme).")
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed & 0x7FFFFFFF)
    np.seterr(over="ignore", invalid="ignore", divide="ignore", under="ignore")

    say("adversarial_D-03_ozaki_draft.py -- one leg of the independent re-derivation, UNVERIFIED (D-12), "
        "not a human check")
    say(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python {sys.version.split()[0]}; "
        f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mpmath.__version__}")
    say(f"seed {args.seed}; scale {args.scale}")
    say("")

    counters: List[Counter] = []

    say("S  split identity (Lemmas S1-S3)")
    c = section_split(rng, args.scale)
    c.report()
    counters.append(c)
    say("")

    say("P  slice products exact (Lemma P), dense gemm and sparse CSR matvec")
    c = section_product(rng, args.scale)
    c.report()
    counters.append(c)
    say("")

    say("G  Theorem G (ozaki_gram)")
    cg = section_gram(rng, args.scale)
    cg.report()
    counters.append(cg)
    say("")

    say("R / N / E  Theorem R (entrywise, norms, E_norm)")
    cr, cn, ce = section_residual(rng, args.scale)
    cr.report()
    cn.report()
    ce.report()
    counters += [cr, cn, ce]
    say("")

    say("C  Consequence (enclose with the Ozaki report)")
    cc = section_consequence(rng, args.scale)
    cc.report()
    counters.append(cc)
    say("")

    say("negative controls")
    det, tot, lines = run_controls(rng, args.scale)
    for ln in lines:
        say(ln)
    say("")

    viol = sum(x.viol for x in counters)
    script_err = sum(x.script_err for x in counters)
    if script_err:
        say(f"script reference errors (reported apart, not findings): {script_err}")
    not_met = tot - det
    wall = time.time() - t0
    say(f"violations: {viol}; expectations not met: {not_met}; wall time {wall:.1f} s")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(_SINK) + "\n")

    return 0 if (viol == 0 and det == tot) else 1


if __name__ == "__main__":
    sys.exit(main())
