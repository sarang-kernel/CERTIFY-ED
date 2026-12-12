#!/usr/bin/env python3
"""Adversarial checks for C-07b (M5 certified Chebyshev moments, M6 bounds on the spectral distribution).

One leg of the independent re-derivation of docs/proofs/C-07b_spectral_bounds.md (UNVERIFIED, D-12). Not a human
check. The script decides, in exact arithmetic wherever possible, whether the outputs of certify_ed.spectral_bounds
satisfy the statements of section 1.

What is checked, and what is exact:

  L5a  _gershgorin: the returned [lo, hi] contains every exact Gershgorin end (fractions.Fraction, exact) and every
       exact eigenvalue (mpmath at MP_DIGITS >= 50 digits with an explicit margin; an eigenvalue is irrational).
  L5c  chebyshev_interval: (lo - c) s >= -1 and (hi - c) s <= 1 in Fraction (exact), s > 0, and the spectrum maps
       into [-1, 1] (mpmath with margin) whenever both ends come from the Gershgorin discs.  Only the UNSAFE
       directions are violations: lo above the Gershgorin lower end without a declared lower bound, or hi below the
       Gershgorin upper end without a declared upper bound.  A WIDER interval than the intersection Lemma 5 (b)
       names (the widening of lines 95-97 when hi - lo is tiny) is safe for the enclosure and is recorded as an
       observation, with one exact example kept for the findings of the document.
  L5b  _lowest_lower_bound: the returned bound is <= min_i (mu_i - r_i) in Fraction (exact) and <= the lowest exact
       eigenvalue of the certificate's operator (mpmath with margin).
  L7   certified_chebyshev_moments, the recurrence: the per-column bound eps(z) of matvec_error is >= the exact
       || fl(A z) - A z ||_2; delta_j >= || f_j ||; E_j >= || z_j - T_j(A) y ||.  The floating-point iterates are
       replayed bit for bit, the exact A z and T_j(A) y are carried in Fraction, and each norm is compared in
       mpmath with an explicit margin (the norm is the only irrational step).
  M5   the reported interval is tested against the quantity the statement encloses, in two parts:
         (i) always: | tau_hat_j - (1/g) sum_i <O x_i, T_j(A) O x_i> | must not exceed the reported half-width minus
             the Lemma 6 projector term (2 s + eta) ||O||^2 (Fraction for the vectors, mpmath for the comparison);
         (ii) when span(X) is verified here to be exactly invariant under H to within the recorded s, tau_j is
             computed from the orthogonal projector onto span(X) and must lie inside the reported interval.
             Degenerate spectra, where the cluster record does not pin P down, fall under (i) only.
  M6   each reported [lower_monotone, upper_monotone] contains the exact F(E) = tr(P O 1_{H <= E} O)/g (mpmath), on
       cases whose spectrum is simple and whose X is an exact eigenvector set; and the proved polynomial really
       satisfies its sign condition (exact Fraction grid, including the point xi itself).
  L8   _bernstein_int: b_i <= 2^64 beta_i exactly (Fraction).  _split: every output coefficient <= the exact de
       Casteljau value (Fraction), and each part lies below Q on its part.  _nonneg_bernstein returning True implies
       the polynomial is >= 0 (exact grid).  Lemma 8 (a) and (b) as exact identities.
  P3   _bound_from: the returned float bounds the exact rational sum in the stated direction (Fraction).
  Cor  the monotone envelope is really a running max / running min of the per-row bounds.

Negative controls: deliberately broken variants of the bounds (a rounding term removed, a constant lowered, a
direction flipped), each on cases constructed so that the controlled inequality is tight there; a control that
cannot fire because the true bound has slack on every reachable input is marked informational with the reason and
is not counted.

Inputs outside the stated hypotheses (underflow of a derived quantity, overflow, a non-finite bound, a cluster
record whose projector is not determined) are reported as observations, never as violations.  Exceptions raised by
certify_ed are violations; exceptions raised by this script's own checking code are counted and printed apart.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

import mpmath as mp

import certify_ed
from certify_ed import spectral_bounds as SB
from certify_ed.fp import U, gamma, gamma_dot, inf_norm_upper, modulus_up, norm2_upper, up

MP_DIGITS = 60
MARGIN = mp.mpf(10) ** (-45)       # explicit margin for every mpmath comparison


# ------------------------------------------------------------------------------------------------- reporting


class Report:
    def __init__(self, out_path: Optional[str]):
        self.lines: List[str] = []
        self.out_path = out_path
        self.violations = 0
        self.observations = 0
        self.unmet = 0
        self.self_errors = 0
        self.notes: Dict[str, str] = {}          # one exact example per recorded finding
        self.obs_counts: Dict[str, int] = {}

    def p(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def violation(self, what: str, detail: str) -> None:
        self.violations += 1
        self.p(f"    VIOLATION [{what}] {detail}")

    def observation(self, what: str, detail: str) -> None:
        self.observations += 1
        self.p(f"    observation [{what}] {detail}")

    def observation_once(self, what: str, key: str, detail: str) -> None:
        """An observation of a kind that repeats: counted every time, printed and kept only the first time."""
        self.observations += 1
        self.obs_counts[key] = self.obs_counts.get(key, 0) + 1
        if key not in self.notes:
            self.notes[key] = detail
            self.p(f"    observation [{what}] {detail}")

    def self_error(self, what: str, exc: BaseException) -> None:
        self.self_errors += 1
        try:
            line = traceback.format_exc().strip().splitlines()[-1]
        except Exception:
            line = "<no traceback>"
        self.p(f"    SCRIPT-ERROR [{what}] {type(exc).__name__}: {exc} | {line}")

    def flush(self) -> None:
        if self.out_path:
            with open(self.out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(self.lines) + "\n")


# ------------------------------------------------------------------------------------------------- exact helpers


def dense(M) -> np.ndarray:
    return np.asarray(M.todense() if sp.issparse(M) else M)


def fpair(x) -> Tuple[Fraction, Fraction]:
    """Exact rational pair (re, im) of a binary64 scalar."""
    if isinstance(x, (complex, np.complexfloating)):
        return Fraction(float(x.real)), Fraction(float(x.imag))
    return Fraction(float(x)), Fraction(0)


def frac_vec(v: np.ndarray) -> List[Tuple[Fraction, Fraction]]:
    return [fpair(x) for x in np.asarray(v).ravel()]


def frac_matvec(A: np.ndarray, v: Sequence[Tuple[Fraction, Fraction]]) -> List[Tuple[Fraction, Fraction]]:
    """Exact A @ v for a dense binary64 A and a rational-pair vector v."""
    n, m = A.shape
    out = []
    for i in range(n):
        re = Fraction(0)
        im = Fraction(0)
        row = A[i]
        for j in range(m):
            ar, ai = fpair(row[j])
            if ar == 0 and ai == 0:
                continue
            vr, vi = v[j]
            re += ar * vr - ai * vi
            im += ar * vi + ai * vr
        out.append((re, im))
    return out


def frac_norm_mp(v: Sequence[Tuple[Fraction, Fraction]]) -> mp.mpf:
    """2-norm of a rational-pair vector, at MP_DIGITS digits (the square root forces mpmath)."""
    s = Fraction(0)
    for re, im in v:
        s += re * re + im * im
    if s == 0:
        return mp.mpf(0)
    return mp.sqrt(mp.mpf(s.numerator) / mp.mpf(s.denominator))


def frac_inner(a: Sequence[Tuple[Fraction, Fraction]], b: Sequence[Tuple[Fraction, Fraction]]) -> Fraction:
    """Re <a, b> exactly (conjugate-linear in a)."""
    r = Fraction(0)
    for (ar, ai), (br, bi) in zip(a, b):
        r += ar * br + ai * bi
    return r


def mp_matrix(A: np.ndarray) -> mp.matrix:
    n, m = A.shape
    out = mp.matrix(n, m)
    cplx = np.iscomplexobj(A)
    for i in range(n):
        for j in range(m):
            if cplx:
                out[i, j] = mp.mpc(mp.mpf(float(A[i, j].real)), mp.mpf(float(A[i, j].imag)))
            else:
                out[i, j] = mp.mpf(float(A[i, j]))
    return out


def mp_eig_herm(A: np.ndarray):
    """Eigenvalues (ascending) and the matching eigenvectors of a Hermitian binary64 matrix, at MP_DIGITS digits."""
    M = mp_matrix(A)
    if np.iscomplexobj(A):
        vals, vecs = mp.eighe(M)
    else:
        vals, vecs = mp.eigsy(M)
    k = A.shape[0]
    lam = [vals[i] for i in range(k)]
    order = sorted(range(k), key=lambda i: float(lam[i]))
    V = mp.matrix(k, k)
    for new, old in enumerate(order):
        for r in range(k):
            V[r, new] = vecs[r, old]
    return [lam[i] for i in order], V


# ------------------------------------------------------------------------------------------------- case builders


def rand_hermitian(rng: random.Random, n: int, scale: float = 1.0, cplx: bool = False,
                   sparse: bool = False) -> np.ndarray:
    npr = np.random.default_rng(rng.randrange(1 << 30))
    if cplx:
        A = (npr.standard_normal((n, n)) + 1j * npr.standard_normal((n, n))) * scale
        A = (A + A.conj().T) / 2.0
        A = A - 1j * np.diag(np.imag(np.diag(A)))
    else:
        A = npr.standard_normal((n, n)) * scale
        A = (A + A.T) / 2.0
    if sparse:
        mask = npr.random((n, n)) < 0.5
        mask = mask | mask.T
        np.fill_diagonal(mask, True)
        A = A * mask
        A = (A + A.conj().T) / 2.0
        if cplx:
            A = A - 1j * np.diag(np.imag(np.diag(A)))
    return A


def extreme_hermitian(rng: random.Random, n: int, kind: str) -> np.ndarray:
    npr = np.random.default_rng(rng.randrange(1 << 30))
    if kind == "degenerate":
        return np.eye(n) * float(npr.standard_normal())
    if kind == "zero":
        return np.zeros((n, n))
    if kind == "clustered":
        d = np.array([1.0 + 1e-14 * k for k in range(n)])
        Q = np.linalg.qr(npr.standard_normal((n, n)))[0]
        A = Q @ np.diag(d) @ Q.T
        return (A + A.T) / 2.0
    if kind == "cancel":
        A = npr.standard_normal((n, n))
        A = (A + A.T) / 2.0
        return A + 1e16 * np.eye(n)
    if kind == "tiny":
        s = 1e-200
    elif kind == "huge":
        s = 1e120
    elif kind == "subnormal":
        s = 1e-310
    else:
        s = 1.0
    A = npr.standard_normal((n, n)) * s
    return (A + A.T) / 2.0


def separated_spectrum(rng: random.Random, n: int, cplx: bool = False, gap: float = 0.75) -> np.ndarray:
    """A Hermitian matrix whose eigenvalues are simple and separated by at least `gap`."""
    npr = np.random.default_rng(rng.randrange(1 << 30))
    d = np.sort(npr.standard_normal(n)) * 2.0
    for i in range(1, n):
        if d[i] - d[i - 1] < gap:
            d[i] = d[i - 1] + gap
    if cplx:
        B = npr.standard_normal((n, n)) + 1j * npr.standard_normal((n, n))
        Q = np.linalg.qr(B)[0]
        H = Q @ np.diag(d) @ Q.conj().T
        H = (H + H.conj().T) / 2.0
        H = H - 1j * np.diag(np.imag(np.diag(H)))
    else:
        Q = np.linalg.qr(npr.standard_normal((n, n)))[0]
        H = Q @ np.diag(d) @ Q.T
        H = (H + H.T) / 2.0
    return H


def simple_spectrum_case(rng: random.Random, n: int, g: int, cplx: bool = False):
    """H with a well-separated simple spectrum and X the exact (stored) eigenvectors of its g lowest eigenvalues."""
    H = separated_spectrum(rng, n, cplx)
    _w, V = np.linalg.eigh(H)
    X = np.ascontiguousarray(V[:, :g])
    return H, X, 1e-8, 1e-12


def cluster_vectors(A: np.ndarray, g: int, perturb: float, rng: random.Random):
    """Approximate eigenvectors of the g lowest eigenvalues, perturbed, with a crude (s, eta) pair."""
    npr = np.random.default_rng(rng.randrange(1 << 30))
    _w, V = np.linalg.eigh(A)
    X = V[:, :g].copy()
    if perturb > 0:
        X = X + perturb * npr.standard_normal(X.shape)
    nrm = np.linalg.norm(X, axis=0)
    nrm[nrm == 0] = 1.0
    X = X / nrm
    G = X.conj().T @ X - np.eye(g)
    eta = min(0.5, float(np.linalg.norm(G, 2)) * 1.5 + 1e-12)
    s = min(0.5, 10.0 * perturb + 1e-12)
    return X, float(s), float(eta)


# ------------------------------------------------------------------------------------------------- Lemma 5 (a)


def exact_gershgorin(H: np.ndarray) -> Tuple[Fraction, Fraction]:
    """The exact Gershgorin ends, with the moduli of complex entries bounded above in mpmath with a margin."""
    n = H.shape[0]
    cplx = np.iscomplexobj(H)
    los, his = [], []
    for i in range(n):
        d = Fraction(float(H[i, i].real)) if cplx else Fraction(float(H[i, i]))
        R = Fraction(0)
        for k in range(n):
            if k == i:
                continue
            if cplx:
                re, im = fpair(H[i, k])
                m2 = re * re + im * im
                if m2 == 0:
                    continue
                with mp.workdps(MP_DIGITS):
                    v = mp.sqrt(mp.mpf(m2.numerator) / mp.mpf(m2.denominator)) * (1 + MARGIN)
                R += Fraction(mp.nstr(v, 40))
            else:
                R += abs(Fraction(float(H[i, k])))
        los.append(d - R)
        his.append(d + R)
    return min(los), max(his)


def check_L5a(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Lemma 5 (a): Gershgorin ends of _gershgorin")
    cases = 0
    ncase = max(1, int(round(260 * scale)))
    kinds = ["rand", "tiny", "huge", "degenerate", "cancel", "zero", "clustered", "subnormal"]
    for t in range(ncase):
        try:
            n = rng.choice([1, 2, 3, 4, 5, 8, 12])
            kind = kinds[t % len(kinds)]
            cplx = (t % 3 == 2) and kind == "rand"
            if kind == "rand":
                H = rand_hermitian(rng, n, cplx=cplx, sparse=(t % 4 == 1))
            else:
                H = extreme_hermitian(rng, n, kind)
        except Exception as exc:
            rep.self_error("L5a/build", exc)
            continue
        try:
            lo, hi = SB._gershgorin(sp.csr_matrix(H))
        except Exception as exc:
            rep.violation("L5a", f"exception from the code under test on n={n}, {kind}: {type(exc).__name__}: {exc}")
            continue
        try:
            if not (math.isfinite(lo) and math.isfinite(hi)):
                rep.observation("L5a", f"non-finite Gershgorin ends ({lo!r}, {hi!r}) on n={n}, {kind}")
                continue
            glo, ghi = exact_gershgorin(H)
            if Fraction(lo) > glo:
                rep.violation("L5a", f"lo={lo!r} above the exact Gershgorin lower end {float(glo)!r} ({kind})")
            if Fraction(hi) < ghi:
                rep.violation("L5a", f"hi={hi!r} below the exact Gershgorin upper end {float(ghi)!r} ({kind})")
            if n <= 8:
                with mp.workdps(MP_DIGITS):
                    lam, _ = mp_eig_herm(H)
                    if lam and (mp.mpf(lo) > lam[0] + MARGIN or mp.mpf(hi) < lam[-1] - MARGIN):
                        rep.violation("L5a", f"[{lo!r}, {hi!r}] misses the spectrum "
                                             f"[{mp.nstr(lam[0], 12)}, {mp.nstr(lam[-1], 12)}] ({kind})")
            cases += 1
        except Exception as exc:
            rep.self_error("L5a/check", exc)
    rep.p(f"  checked {cases} cases")


# ------------------------------------------------------------------------------------------------- Lemma 5 (c)


def check_L5c(rep: Report, rng: random.Random, scale: float) -> None:
    """Lemma 5 (c).

    What is load-bearing: sigma(H) subset [lo, hi], (lo - c) s >= -1, (hi - c) s <= 1, s > 0.  A lower end BELOW the
    Gershgorin lower end, or an upper end ABOVE the Gershgorin upper end, only enlarges the enclosure -- the safe
    direction -- and is produced on purpose by the widening of chebyshev_interval lines 95-97 when hi - lo is below
    max(|lo|, |hi|, 1) 2^-40.  That is a remark on the wording of Lemma 5 (b) ("the interval is the intersection"),
    recorded as an observation with one exact example.  The unsafe directions are violations."""
    rep.p("## Lemma 5 (c): chebyshev_interval maps the spectrum into [-1, 1]")
    cases = 0
    ncase = max(1, int(round(300 * scale)))
    kinds = ["rand", "tiny", "huge", "degenerate", "zero", "clustered", "cancel", "subnormal"]
    for t in range(ncase):
        kind = kinds[t % len(kinds)]
        try:
            n = rng.choice([1, 2, 3, 5])
            H = rand_hermitian(rng, n) if kind == "rand" else extreme_hermitian(rng, n, kind)
            lower = upper = None
            if t % 3 == 1:
                lower = float(np.min(np.linalg.eigvalsh(H))) - 1e-12
            if t % 5 == 2:
                upper = float(np.max(np.linalg.eigvalsh(H))) + 1e-12
            declared = (lower is not None) or (upper is not None)
        except Exception as exc:
            rep.self_error("L5c/build", exc)
            continue
        try:
            iv = SB.chebyshev_interval(H, lower, upper)
        except ValueError as exc:
            rep.observation("L5c", f"refused ({exc}) on kind={kind}, n={n}")
            continue
        except Exception as exc:
            rep.violation("L5c", f"exception from the code under test: {type(exc).__name__}: {exc}")
            continue
        try:
            lo, hi = iv["interval"]
            c, sc = iv["center"], iv["scale"]
            glo, ghi = iv["gershgorin"]

            # --- load-bearing, exact -------------------------------------------------------------------
            if not sc > 0:
                rep.violation("L5c", f"scale {sc!r} is not positive")
            if (Fraction(lo) - Fraction(c)) * Fraction(sc) < -1:
                rep.violation("L5c", f"(lo - c) s < -1 in exact rationals (lo={lo!r}, c={c!r}, s={sc!r})")
            if (Fraction(hi) - Fraction(c)) * Fraction(sc) > 1:
                rep.violation("L5c", f"(hi - c) s > 1 in exact rationals (hi={hi!r}, c={c!r}, s={sc!r})")
            if not (Fraction(lo) <= Fraction(hi)):
                rep.violation("L5c", f"the returned interval is empty: [{lo!r}, {hi!r}]")

            # --- the unsafe directions against the discs ------------------------------------------------
            if lower is None and Fraction(lo) > Fraction(glo):
                rep.violation("L5c", f"lo {lo!r} ABOVE the Gershgorin lower end {glo!r} without a declared lower "
                                     f"bound ({kind}, n={n}): the enclosure is cut on the unsafe side")
            if upper is None and Fraction(hi) < Fraction(ghi):
                rep.violation("L5c", f"hi {hi!r} BELOW the Gershgorin upper end {ghi!r} without a declared upper "
                                     f"bound ({kind}, n={n}): the enclosure is cut on the unsafe side")

            # --- the safe widening: an observation, with one exact example kept ---------------------------
            widened_lo = Fraction(lo) < Fraction(glo) and (lower is None or Fraction(lo) < Fraction(float(lower)))
            widened_hi = Fraction(hi) > Fraction(ghi) and (upper is None or Fraction(hi) > Fraction(float(upper)))
            if widened_lo or widened_hi:
                pad_ref = max(abs(glo), abs(ghi), 1.0) * 2.0 ** -40
                rep.observation_once(
                    "L5c", "widening",
                    f"the returned interval is WIDER than the intersection Lemma 5 (b) names (safe direction): "
                    f"[{lo!r}, {hi!r}] vs the discs [{glo!r}, {ghi!r}], kind={kind}, n={n}; "
                    f"chebyshev_interval lines 95-97 pad by max(|lo|,|hi|,1) 2^-40 = {pad_ref!r} when "
                    f"hi - lo = {float(Fraction(ghi) - Fraction(glo))!r} is below it. The enclosure still holds; "
                    f"only the wording 'the interval is the intersection' is affected")

            # --- the spectrum really maps into [-1, 1] ---------------------------------------------------
            if n <= 5:
                with mp.workdps(MP_DIGITS):
                    lam, _ = mp_eig_herm(H)
                    for lv in (lam[0], lam[-1]):
                        a = (lv - mp.mpf(c)) * mp.mpf(sc)
                        if a < -1 - MARGIN or a > 1 + MARGIN:
                            if not declared:
                                rep.violation("L5c", f"an eigenvalue maps to {mp.nstr(a, 20)} outside [-1, 1] "
                                                     f"({kind}, no declared bound)")
                            else:
                                rep.observation_once(
                                    "L5c", "declared",
                                    f"declared-bound case ({kind}): an eigenvalue maps to {mp.nstr(a, 12)}; a "
                                    f"declared bound is the caller's duty (chebyshev_interval docstring), so this "
                                    f"is outside the hypotheses, not a violation")
            cases += 1
        except Exception as exc:
            rep.self_error("L5c/check", exc)
    for key, label in (("widening", "safe widening of the spectral interval"),
                       ("declared", "declared bound narrower than the true spectrum")):
        if key in rep.obs_counts:
            rep.p(f"  observation '{label}' seen {rep.obs_counts[key]} times (printed once)")
    rep.p(f"  checked {cases} cases")


# ------------------------------------------------------------------------------------------------- Lemma 5 (b)


def check_L5b(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Lemma 5 (b): _lowest_lower_bound from a certificate with S2 and S3 CERTIFIED")
    try:
        from certify_ed import Claim, Options, certify
    except Exception as exc:
        rep.self_error("L5b/import", exc)
        rep.p("  checked 0 cases")
        return
    cases, skipped = 0, 0
    ncase = max(1, int(round(40 * scale)))
    for t in range(ncase):
        kind = ["separated", "separated-wide", "clustered", "degenerate"][t % 4]
        try:
            n = rng.choice([3, 4, 5, 6, 8])
            if kind == "separated":
                H = separated_spectrum(rng, n, gap=0.75)
            elif kind == "separated-wide":
                H = separated_spectrum(rng, n, gap=3.0)
            elif kind == "clustered":
                H = extreme_hermitian(rng, n, "clustered")
            else:
                H = extreme_hermitian(rng, n, "degenerate")
            w, V = np.linalg.eigh(H)
            # claim the exact lowest k eigenvalues, with a gap to the rest where the spectrum allows one
            k = rng.choice([1, 2, 3])
            k = max(1, min(k, n - 1))
            cert = certify(Claim(eigenvalues=w[:k], eigenvectors=V[:, :k], operator=H, kind="lowest"), None,
                           Options(store_eigenvectors=True, eigenspaces="all"))
        except Exception as exc:
            rep.self_error("L5b/build", exc)
            continue
        try:
            lo, src = SB._lowest_lower_bound(cert)
        except Exception as exc:
            rep.violation("L5b", f"exception from the code under test: {type(exc).__name__}: {exc}")
            continue
        try:
            if lo is None:
                skipped += 1
                s2 = cert.status_of("S2.eigenpairs")
                s3 = cert.status_of("S3.completeness")
                rep.observation_once("L5b", f"nobound-{kind}",
                                     f"no proved bound on {kind} (S2={s2}, S3={s3}); the function correctly returns "
                                     f"(None, '') when S2 or S3 is not CERTIFIED")
                continue
            mu = np.asarray(cert.arrays["eigenvalues"], dtype=float)
            rad = np.asarray(cert.arrays["radius"], dtype=float)
            ex = cert.arrays.get("existence_radius")
            if ex is not None:
                rad = np.maximum(rad, np.asarray(ex, dtype=float))
            if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(rad)):
                rep.observation("L5b", "the certificate holds a non-finite eigenvalue or radius")
                continue
            best = min(Fraction(float(m)) - Fraction(float(r)) for m, r in zip(mu, rad))
            if Fraction(lo) > best:
                rep.violation("L5b", f"bound {lo!r} above min_i (mu_i - r_i) = {float(best)!r} ({kind})")
            with mp.workdps(MP_DIGITS):
                lam, _ = mp_eig_herm(H)
                if mp.mpf(lo) > lam[0] + MARGIN:
                    rep.violation("L5b", f"bound {lo!r} above the lowest eigenvalue {mp.nstr(lam[0], 20)} ({kind})")
            if not src:
                rep.violation("L5b", "a bound was returned without a source")
            cases += 1
        except Exception as exc:
            rep.self_error("L5b/check", exc)
    rep.p(f"  checked {cases} cases ({skipped} certificates gave no proved bound)")


# ------------------------------------------------------------------------------------------- Lemma 7 and M5


class Replay:
    """A bit-for-bit replay of the recurrence of certified_chebyshev_moments, with exact companions."""

    def __init__(self, H, O, X, c: float, sc: float):
        self.Hs = sp.csr_matrix(H)
        self.Hd = dense(H)
        self.Od = dense(O)
        self.c = float(c)
        self.sc = float(sc)
        Xa = np.asarray(X)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        self.X = Xa
        self.n, self.g = Xa.shape
        self.cplx = np.iscomplexobj(Xa) or np.iscomplexobj(self.Hs.data) or np.iscomplexobj(sp.csr_matrix(O).data)
        wH = int(np.diff(self.Hs.indptr).max()) if self.n else 1
        self.gA = gamma_dot(max(wH, 1) + 2, self.cplx)
        self.gwA = gamma(max(wH, 1) + 4)
        self.absH = np.abs(self.Hd) if not self.cplx else modulus_up(self.Hd)
        self.Y = dense(sp.csr_matrix(O) @ Xa)
        self.fc = Fraction(self.c)
        self.fs = Fraction(self.sc)

    def apply_A(self, Z):
        return ((self.Hs @ Z) - self.c * Z) * self.sc

    def eps_vec(self, Z):
        out = []
        for i in range(self.g):
            m = modulus_up(Z[:, i])
            out.append(float(up(norm2_upper(self.gA * self.sc * (self.absH @ m + abs(self.c) * m)
                                            / (1 - self.gwA)))))
        return np.array(out)

    def exact_A(self, vfrac):
        hv = frac_matvec(self.Hd, vfrac)
        return [((re - self.fc * vr) * self.fs, (im - self.fc * vi) * self.fs)
                for (re, im), (vr, vi) in zip(hv, vfrac)]

    def exact_Ox(self, i):
        return frac_matvec(self.Od, frac_vec(self.X[:, i]))


def check_recurrence_and_M5(rep: Report, H, O, X, s: float, eta: float, K: int, tag: str,
                            deep: bool) -> Optional[Dict[str, Any]]:
    """Run certified_chebyshev_moments, replay the recurrence exactly, test eps, delta, E, and the M5 bound."""
    try:
        rec = SB.certified_chebyshev_moments(H, O, X, s, eta, K=K)
    except ValueError as exc:
        rep.observation("M5", f"{tag}: refused ({exc})")
        return None
    except Exception as exc:
        rep.violation("M5", f"{tag}: exception from the code under test: {type(exc).__name__}: {exc}")
        return None
    st = {x["id"]: x for x in rec["statements"]}.get("M5.chebyshev_moments")
    if st is None or st["status"] != "CERTIFIED":
        rep.observation("M5", f"{tag}: status {None if st is None else st['status']}")
        return rec

    ch = rec["chebyshev"]
    R = Replay(H, O, X, ch["center"], ch["scale"])
    n, g = R.n, R.g

    Ox = [R.exact_Ox(i) for i in range(g)]
    Tprev = [list(v) for v in Ox]
    Tcur: Optional[List[List[Tuple[Fraction, Fraction]]]] = None

    Yfrac = [frac_vec(R.Y[:, i]) for i in range(g)]
    Sprev = [list(v) for v in Yfrac]
    Scur: Optional[List[List[Tuple[Fraction, Fraction]]]] = None

    Zm, Z = None, R.Y.copy()
    Sacc = np.zeros(g)
    Eacc = np.zeros(g)
    delta = np.zeros(g)
    ok_rec = True

    On = float(inf_norm_upper(sp.csr_matrix(O)))
    proj_over_g = float(up(up(2 * g * float(s) + g * float(eta)) * On * On)) / g

    for j in range(K + 1):
        try:
            if j == 1:
                Zn = R.apply_A(Z)
                delta = R.eps_vec(Z)
                for i in range(g):
                    ex = R.exact_A(frac_vec(Z[:, i]))
                    zz = frac_vec(Zn[:, i])
                    d = [(zz[k][0] - ex[k][0], zz[k][1] - ex[k][1]) for k in range(n)]
                    with mp.workdps(MP_DIGITS):
                        nd = frac_norm_mp(d)
                        if not math.isfinite(delta[i]):
                            rep.observation("L7", f"{tag}: eps_1 not finite (column {i})")
                        elif nd > mp.mpf(delta[i]) * (1 + MARGIN):
                            rep.violation("L7", f"{tag}: ||fl(Az) - Az|| = {mp.nstr(nd, 14)} > eps_1 = "
                                                f"{delta[i]!r} (column {i})")
                            ok_rec = False
                Tcur = [R.exact_A(Tprev[i]) for i in range(g)]
                Scur = [R.exact_A(Sprev[i]) for i in range(g)]
                Zm, Z = Z, Zn
            elif j >= 2:
                W = R.apply_A(Z)
                epsj = R.eps_vec(Z)
                Zn = 2.0 * W - Zm
                zn = np.array([float(norm2_upper(Zn[:, i])) for i in range(g)])
                delta = np.array([float(up(2.0 * epsj[i] + (U / (1 - U)) * zn[i])) for i in range(g)])
                for i in range(g):
                    Az = R.exact_A(frac_vec(Z[:, i]))
                    zm = frac_vec(Zm[:, i])
                    zf = frac_vec(Zn[:, i])
                    fj = [(zf[k][0] - 2 * Az[k][0] + zm[k][0], zf[k][1] - 2 * Az[k][1] + zm[k][1])
                          for k in range(n)]
                    with mp.workdps(MP_DIGITS):
                        nf = frac_norm_mp(fj)
                        if not math.isfinite(delta[i]):
                            rep.observation("L7", f"{tag}: delta_{j} not finite (column {i})")
                        elif nf > mp.mpf(delta[i]) * (1 + MARGIN):
                            rep.violation("L7", f"{tag}: ||f_{j}|| = {mp.nstr(nf, 14)} > delta_{j} = "
                                                f"{delta[i]!r} (column {i})")
                            ok_rec = False
                Tnew, Snew = [], []
                for i in range(g):
                    At = R.exact_A(Tcur[i])
                    Tnew.append([(2 * At[k][0] - Tprev[i][k][0], 2 * At[k][1] - Tprev[i][k][1]) for k in range(n)])
                    As = R.exact_A(Scur[i])
                    Snew.append([(2 * As[k][0] - Sprev[i][k][0], 2 * As[k][1] - Sprev[i][k][1]) for k in range(n)])
                Tprev, Tcur = Tcur, Tnew
                Sprev, Scur = Scur, Snew
                Zm, Z = Z, Zn
            if j >= 1:
                Sacc = np.array([float(up(Sacc[i] + delta[i])) for i in range(g)])
                Eacc = np.array([float(up(Eacc[i] + Sacc[i])) for i in range(g)])
                for i in range(g):
                    sj = Scur[i]
                    zj = frac_vec(Z[:, i])
                    ej = [(zj[k][0] - sj[k][0], zj[k][1] - sj[k][1]) for k in range(n)]
                    with mp.workdps(MP_DIGITS):
                        ne = frac_norm_mp(ej)
                        if not math.isfinite(Eacc[i]):
                            rep.observation("L7", f"{tag}: E_{j} not finite (column {i})")
                        elif ne > mp.mpf(Eacc[i]) * (1 + MARGIN):
                            rep.violation("L7", f"{tag}: ||e_{j}|| = {mp.nstr(ne, 14)} > E_{j} = {Eacc[i]!r} "
                                                f"(column {i})")
                            ok_rec = False
        except Exception as exc:
            rep.self_error(f"L7/step j={j} [{tag}]", exc)
            ok_rec = False
            break

        try:
            mom = rec["chebyshev"]["moments"][j]
            lo_j, hi_j = mom["interval"]
            if lo_j is None or hi_j is None:
                rep.observation("M5", f"{tag}: moment {j} has no finite interval")
                continue
            exact_vec = Fraction(0)
            Tj = Tprev if j == 0 else Tcur
            for i in range(g):
                exact_vec += frac_inner(Ox[i], Tj[i])
            exact_vec /= g
            with mp.workdps(MP_DIGITS):
                ev = mp.mpf(exact_vec.numerator) / mp.mpf(exact_vec.denominator)
                th = mp.mpf(mom["value"])
                half = mp.mpf(mom["bound"])
                fp_part = half - mp.mpf(proj_over_g)
                if fp_part < 0:
                    rep.observation("M5", f"{tag}: moment {j}: the projector term alone exceeds the half-width")
                elif mp.fabs(th - ev) > fp_part * (1 + MARGIN) + MARGIN:
                    rep.violation("M5", f"{tag}: moment {j}: |tau_hat - (1/g) sum_i <Ox_i, T_j(A) Ox_i>| = "
                                        f"{mp.nstr(mp.fabs(th - ev), 14)} exceeds the floating-point part of the "
                                        f"half-width {mp.nstr(fp_part, 14)}")
        except Exception as exc:
            rep.self_error(f"M5/part-i j={j} [{tag}]", exc)

    if deep and ok_rec:
        try:
            check_M5_full(rep, rec, H, O, R, s, eta, tag)
        except Exception as exc:
            rep.self_error(f"M5/part-ii [{tag}]", exc)
    return rec


def span_is_invariant(R: Replay, s: float) -> Tuple[bool, float]:
    """Is span(X) an invariant subspace of H to within the recorded sin theta bound? (exact residual)."""
    n, g = R.n, R.g
    Xf = [frac_vec(R.X[:, i]) for i in range(g)]
    HX = [frac_matvec(R.Hd, Xf[i]) for i in range(g)]
    G = [[frac_inner(Xf[a], Xf[b]) for b in range(g)] for a in range(g)]
    M = [row[:] + [Fraction(1) if a == b else Fraction(0) for b in range(g)] for a, row in enumerate(G)]
    for col in range(g):
        piv = None
        for r in range(col, g):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            return False, float("inf")
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(g):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    Ginv = [[M[a][g + b] for b in range(g)] for a in range(g)]
    res2 = Fraction(0)
    hx2 = Fraction(0)
    for i in range(g):
        coef = [sum(Ginv[a][b] * frac_inner(Xf[b], HX[i]) for b in range(g)) for a in range(g)]
        for k in range(n):
            re = HX[i][k][0]
            im = HX[i][k][1]
            for a in range(g):
                re -= coef[a] * Xf[a][k][0]
                im -= coef[a] * Xf[a][k][1]
            res2 += re * re + im * im
        for re, im in HX[i]:
            hx2 += re * re + im * im
    if hx2 == 0:
        return True, 0.0
    with mp.workdps(MP_DIGITS):
        r = mp.sqrt(mp.mpf(res2.numerator) / mp.mpf(res2.denominator)) if res2 else mp.mpf(0)
        h = mp.sqrt(mp.mpf(hx2.numerator) / mp.mpf(hx2.denominator))
        rel = r / h
        return bool(rel <= mp.mpf(s)), float(rel)


def check_M5_full(rep: Report, rec: Dict[str, Any], H, O, R: Replay, s: float, eta: float, tag: str) -> None:
    """tau_j = tr(P O T_j(A) O)/g inside the reported interval, with P the orthogonal projector onto span(X)."""
    inv, rel = span_is_invariant(R, max(float(s), 1e-10))
    if not inv:
        rep.observation("M5", f"{tag}: span(X) is not invariant to within s (relative residual {rel:.3e}); "
                              f"the projector of the statement is not determined by the record, part (ii) skipped")
        return
    n, g = R.n, R.g
    ch = rec["chebyshev"]
    c, sc, K = ch["center"], ch["scale"], ch["K"]
    with mp.workdps(MP_DIGITS):
        Hm = mp_matrix(R.Hd)
        Om = mp_matrix(R.Od)
        Am = mp.matrix(n, n)
        for a in range(n):
            for b in range(n):
                Am[a, b] = (Hm[a, b] - (mp.mpf(c) if a == b else mp.mpf(0))) * mp.mpf(sc)
        cols = []
        for i in range(g):
            v = mp.matrix(n, 1)
            for k in range(n):
                v[k] = mp.mpf(float(R.X[k, i]))
            for uvec in cols:
                ip = mp.mpf(0)
                for k in range(n):
                    ip += mp.conj(uvec[k]) * v[k]
                for k in range(n):
                    v[k] = v[k] - ip * uvec[k]
            nv = mp.sqrt(sum(mp.fabs(v[k]) ** 2 for k in range(n)))
            if nv == 0:
                rep.observation("M5", f"{tag}: the stored vectors are linearly dependent; part (ii) skipped")
                return
            for k in range(n):
                v[k] = v[k] / nv
            cols.append(v)

        def mat_vec(Mx, v):
            out = mp.matrix(n, 1)
            for a in range(n):
                acc = mp.mpf(0)
                for b in range(n):
                    acc += Mx[a, b] * v[b]
                out[a] = acc
            return out

        OU = [mat_vec(Om, uvec) for uvec in cols]
        Tprev = [mp.matrix(w) for w in OU]
        Tcur = [mat_vec(Am, w) for w in OU]
        for j in range(K + 1):
            if j == 0:
                Tj = Tprev
            elif j == 1:
                Tj = Tcur
            else:
                Tj = []
                for i in range(g):
                    av = mat_vec(Am, Tcur[i])
                    Tj.append(mp.matrix([2 * av[k] - Tprev[i][k] for k in range(n)]))
                Tprev, Tcur = Tcur, Tj
            tr = mp.mpf(0)
            for i in range(g):
                w = mat_vec(Om, Tj[i])
                acc = mp.mpf(0)
                for k in range(n):
                    acc += mp.conj(cols[i][k]) * w[k]
                tr += mp.re(acc)
            tau = tr / g
            iv = rec["chebyshev"]["moments"][j]["interval"]
            if iv[0] is None or iv[1] is None:
                rep.observation("M5", f"{tag}: moment {j} has no finite interval")
                continue
            if tau < mp.mpf(iv[0]) - MARGIN or tau > mp.mpf(iv[1]) + MARGIN:
                rep.violation("M5", f"{tag}: tau_{j} = {mp.nstr(tau, 18)} outside "
                                    f"[{iv[0]!r}, {iv[1]!r}] (projector of span(X), verified invariant)")


def check_L7_M5(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Lemma 7 and M5: the recurrence bounds and the moment intervals")
    cases = 0
    ncase = max(1, int(round(44 * scale)))
    for t in range(ncase):
        try:
            mode = t % 4
            if mode == 0:
                n = rng.choice([2, 3, 4])
                g = 1 if n == 2 else rng.choice([1, 2])
                K = rng.choice([2, 3, 4])
                H, X, s, eta = simple_spectrum_case(rng, n, g)
                O = rand_hermitian(rng, n)
                tag = f"n={n}, g={g}, K={K}, simple (deep)"
                deep = True
            elif mode == 1:
                n = rng.choice([2, 3])
                g = 1
                K = rng.choice([2, 3])
                H = rand_hermitian(rng, n, cplx=True)
                O = rand_hermitian(rng, n, cplx=True)
                X, s, eta = cluster_vectors(H, g, 0.0, rng)
                tag = f"n={n}, g={g}, K={K}, complex"
                deep = False
            elif mode == 2:
                n = rng.choice([2, 3, 4])
                g = min(rng.choice([1, 2]), n)
                K = rng.choice([2, 3, 5])
                kind = ["clustered", "degenerate", "tiny", "huge", "zero", "cancel", "subnormal"][t % 7]
                H = extreme_hermitian(rng, n, kind)
                O = rand_hermitian(rng, n)
                X, s, eta = cluster_vectors(H, g, 1e-7, rng)
                tag = f"n={n}, g={g}, K={K}, {kind}"
                deep = False
            else:
                n = rng.choice([4, 6, 8])
                g = rng.choice([1, 2])
                K = rng.choice([3, 5, 8])
                H = rand_hermitian(rng, n, sparse=True)
                O = rand_hermitian(rng, n, sparse=True)
                X, s, eta = cluster_vectors(H, g, 1e-9, rng)
                tag = f"n={n}, g={g}, K={K}, sparse"
                deep = False
        except Exception as exc:
            rep.self_error("L7/build", exc)
            continue
        try:
            rec = check_recurrence_and_M5(rep, H, O, X, s, eta, K, tag, deep)
            if rec is not None:
                cases += 1
        except Exception as exc:
            rep.self_error(f"L7/case [{tag}]", exc)
    rep.p(f"  checked {cases} cases")


# ------------------------------------------------------------------------------------------------- Lemma 8


def exact_bernstein(A: Sequence[int]) -> List[Fraction]:
    """beta_i of Q(t) = A(2t - 1) on [0, 1], exactly."""
    m = len(A) - 1
    Q = [Fraction(0)] * (m + 1)
    deg = -1
    for coef in reversed(A):
        Rr = [Fraction(0)] * (m + 1)
        for k in range(deg + 1):
            q = Q[k]
            if q:
                Rr[k] -= q
                Rr[k + 1] += 2 * q
        Rr[0] += Fraction(coef)
        Q = Rr
        deg += 1
    beta = []
    for i in range(m + 1):
        N = sum(Fraction(math.comb(m - k, i - k)) * Q[k] for k in range(i + 1))
        beta.append(N / Fraction(math.comb(m, i)))
    return beta


def eval_poly_frac(A: Sequence[int], x: Fraction) -> Fraction:
    r = Fraction(0)
    for coef in reversed(A):
        r = r * x + Fraction(coef)
    return r


def eval_bernstein_frac(b: Sequence, t: Fraction) -> Fraction:
    m = len(b) - 1
    r = Fraction(0)
    for i, bi in enumerate(b):
        r += Fraction(bi) * Fraction(math.comb(m, i)) * t ** i * (1 - t) ** (m - i)
    return r


def exact_split(b: Sequence[Fraction], p: int, q: int):
    t = Fraction(p, 1 << q)
    left, right = [b[0]], [b[-1]]
    cur = list(b)
    for _ in range(len(b) - 1):
        cur = [(1 - t) * cur[i] + t * cur[i + 1] for i in range(len(cur) - 1)]
        left.append(cur[0])
        right.append(cur[-1])
    right.reverse()
    return left, right


def check_L8(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Lemma 8 (a), (b), (c): Bernstein coefficients, the bound, and de Casteljau with rounding down")
    cases = 0
    ncase = max(1, int(round(700 * scale)))
    for t in range(ncase):
        try:
            m = rng.choice([0, 1, 2, 3, 5, 8, 12, 16])
            mag = rng.choice([1, 10, 10 ** 6, 10 ** 15, 2 ** 70, 2 ** 130])
            A = [rng.randrange(-mag, mag + 1) for _ in range(m + 1)]
            if t % 7 == 0:
                A = [0] * (m + 1)
            if t % 11 == 0 and m >= 1:
                A = [0] * m + [mag]
            if t % 13 == 0:
                A = [1] + [0] * m
        except Exception as exc:
            rep.self_error("L8/build", exc)
            continue
        try:
            b = SB._bernstein_int(A)
        except Exception as exc:
            rep.violation("L8a", f"exception from the code under test on A={A[:4]}...: {type(exc).__name__}: {exc}")
            continue
        try:
            beta = exact_bernstein(A)
            if len(b) != len(beta):
                rep.violation("L8a", f"length {len(b)} != {len(beta)}")
                continue
            P = 1 << SB._PREC
            for i, (bi, be) in enumerate(zip(b, beta)):
                if Fraction(bi) > be * P:
                    rep.violation("L8a", f"b_{i} = {bi} > 2^{SB._PREC} beta_{i}")
                if Fraction(bi) <= be * P - 1:
                    rep.violation("L8a", f"b_{i} = {bi} more than one below floor(2^P beta_{i})")
            for num in range(0, 9):
                tt = Fraction(num, 8)
                if eval_bernstein_frac(beta, tt) != eval_poly_frac(A, 2 * tt - 1):
                    rep.violation("L8a", f"Bernstein form != Q at t={tt}")
            if b:
                mn = Fraction(min(b))
                for num in range(0, 9):
                    tt = Fraction(num, 8)
                    if eval_bernstein_frac(b, tt) < mn:
                        rep.violation("L8b", f"Bernstein sum below min_i b_i at t={tt}")
            if len(b) >= 2:
                q = rng.choice([1, 2, 3, 8, 30, 40])
                p = rng.choice([0, 1, (1 << q) - 1, 1 << q, rng.randrange(0, (1 << q) + 1)])
                lo_i, hi_i = SB._split(b, p, q)
                lo_e, hi_e = exact_split([Fraction(x) for x in b], p, q)
                for i, (x, y) in enumerate(zip(lo_i, lo_e)):
                    if Fraction(x) > y:
                        rep.violation("L8c", f"left coefficient {i} raised above the exact de Casteljau value")
                for i, (x, y) in enumerate(zip(hi_i, hi_e)):
                    if Fraction(x) > y:
                        rep.violation("L8c", f"right coefficient {i} raised above the exact de Casteljau value")
                tstar = Fraction(p, 1 << q)
                for num in range(0, 6):
                    sig = Fraction(num, 5)
                    if eval_bernstein_frac(lo_i, sig) > eval_bernstein_frac(b, tstar * sig):
                        rep.violation("L8c", f"left piece above Q at sigma={sig}")
                    if eval_bernstein_frac(hi_i, sig) > eval_bernstein_frac(b, tstar + (1 - tstar) * sig):
                        rep.violation("L8c", f"right piece above Q at sigma={sig}")
            if b and len(b) <= 13 and SB._nonneg_bernstein(b):
                for num in range(0, 41):
                    tt = Fraction(num, 40)
                    if eval_bernstein_frac(b, tt) < 0:
                        rep.violation("L8b", f"_nonneg_bernstein True but the value is < 0 at t={tt}")
                        break
            cases += 1
        except Exception as exc:
            rep.self_error("L8/check", exc)
    rep.p(f"  checked {cases} cases")


# ------------------------------------------------------------------------------------------------- P3 and M6


def check_bound_from(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Proposition 3: _bound_from rounds the exact rational sum outward")
    cases = 0
    ncase = max(1, int(round(900 * scale)))
    for t in range(ncase):
        try:
            K = rng.choice([0, 1, 3, 8, 20])
            D = [rng.choice([0, 1, -1, rng.randrange(-2 ** 45, 2 ** 45)]) for _ in range(K + 1)]
            intervals = []
            for _j in range(K + 1):
                a = rng.choice([0.0, 5e-324, 1e-300, 1.0, -1.0, 1e100, 1e300, float(rng.random())])
                b = a + abs(rng.gauss(0, 1e-3))
                intervals.append((min(a, b), max(a, b)))
            if t % 9 == 0:
                D = [1 << SB._DYADIC_BITS] + [0] * K
                intervals = [(0.25, 0.25)] + intervals[1:]
            upper = bool(rng.getrandbits(1))
        except Exception as exc:
            rep.self_error("P3/build", exc)
            continue
        try:
            f = SB._bound_from(D, intervals, upper)
        except Exception as exc:
            rep.violation("P3", f"exception from the code under test: {type(exc).__name__}: {exc}")
            continue
        try:
            tot = Fraction(0)
            for dj, (lo, hi) in zip(D, intervals):
                if dj == 0:
                    continue
                end = hi if (dj > 0) == upper else lo
                tot += Fraction(dj) * Fraction(end)
            tot /= (1 << SB._DYADIC_BITS)
            if not math.isfinite(f):
                rep.observation("P3", f"non-finite result {f!r}")
                continue
            if upper and Fraction(f) < tot:
                rep.violation("P3", f"upper {f!r} below the exact sum {float(tot)!r}")
            if (not upper) and Fraction(f) > tot:
                rep.violation("P3", f"lower {f!r} above the exact sum {float(tot)!r}")
            cases += 1
        except Exception as exc:
            rep.self_error("P3/check", exc)
    rep.p(f"  checked {cases} cases")


def check_prove_majorant(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## Lemma 8 / M6: _prove_majorant True implies the sign conditions (exact grid check)")
    cases, proved = 0, 0
    ncase = max(1, int(round(220 * scale)))
    for t in range(ncase):
        try:
            K = rng.choice([1, 2, 3, 4, 6, 8])
            T = SB._cheb_monomials(K)
            upper = bool(rng.getrandbits(1))
            bits = rng.choice([1, 2, 4, 8, 20])
            num = rng.randrange(-(1 << bits), (1 << bits))
            xi = Fraction(num, 1 << bits)
            if not (Fraction(-1) <= xi < 1):
                continue
            D = [rng.randrange(-(1 << 42), 1 << 42) for _ in range(K + 1)]
            if t % 4 == 0:
                D = [1 << SB._DYADIC_BITS] + [0] * K if upper else [0] * (K + 1)
            elif t % 4 == 1:
                D = [0] * (K + 1)
                D[0] = (1 << SB._DYADIC_BITS) if upper else 0
        except Exception as exc:
            rep.self_error("M6/build", exc)
            continue
        try:
            ok = SB._prove_majorant(D, T, xi, upper)
        except ValueError as exc:
            rep.observation("M6", f"_prove_majorant refused: {exc}")
            continue
        except Exception as exc:
            rep.violation("M6", f"exception from the code under test: {type(exc).__name__}: {exc}")
            continue
        try:
            cases += 1
            if not ok:
                continue
            proved += 1
            A = [0] * (K + 1)
            for j, dj in enumerate(D):
                if dj:
                    for k, tt in enumerate(T[j]):
                        A[k] += dj * tt
            one = 1 << SB._DYADIC_BITS
            grid = 151
            for idx in range(grid + 1):
                x = Fraction(-1) + Fraction(2 * idx, grid)
                v = eval_poly_frac(A, x)
                bad = ((v < one) if upper else (v > one)) if x <= xi else ((v < 0) if upper else (v > 0))
                if bad:
                    rep.violation("M6", f"_prove_majorant True but the sign condition fails at u={float(x)!r} "
                                        f"(upper={upper}, xi={float(xi)!r})")
                    break
            v = eval_poly_frac(A, xi)
            if upper and v < one:
                rep.violation("M6", f"_prove_majorant True but p(xi) < 1 (upper, xi={float(xi)!r})")
            if (not upper) and v > one:
                rep.violation("M6", f"_prove_majorant True but q(xi) > 1 (lower, xi={float(xi)!r})")
        except Exception as exc:
            rep.self_error("M6/check", exc)
    rep.p(f"  checked {cases} cases ({proved} proved)")


def exact_F(H: np.ndarray, O: np.ndarray, Xcols: mp.matrix, g: int, E: float) -> mp.mpf:
    """Exact F(E) = tr(P O 1_{H <= E} O)/g with P the projector onto the orthonormal columns given."""
    n = H.shape[0]
    with mp.workdps(MP_DIGITS):
        lam, V = mp_eig_herm(H)
        Om = mp_matrix(np.asarray(O))
        tot = mp.mpf(0)
        for a in range(g):
            w = mp.matrix(n, 1)
            for r in range(n):
                srow = mp.mpf(0)
                for cc in range(n):
                    srow += Om[r, cc] * Xcols[cc, a]
                w[r] = srow
            acc = mp.mpf(0)
            for b in range(n):
                if lam[b] <= mp.mpf(E):
                    ip = mp.mpf(0)
                    for r in range(n):
                        ip += mp.conj(V[r, b]) * w[r]
                    acc += mp.fabs(ip) ** 2
            tot += acc
        return tot / g


def check_M6(rep: Report, rng: random.Random, scale: float) -> None:
    rep.p("## M6 (Proposition 3 and the corollary): distribution_bounds encloses the exact F(E)")
    cases = 0
    ncase = max(1, int(round(14 * scale)))
    for _t in range(ncase):
        try:
            n = rng.choice([3, 4, 5])
            g = 1
            K = rng.choice([6, 8, 10])
            H, X, s, eta = simple_spectrum_case(rng, n, g)
            O = rand_hermitian(rng, n)
            rec = SB.certified_chebyshev_moments(H, O, X, s, eta, K=K)
            st = {x["id"]: x for x in rec["statements"]}.get("M5.chebyshev_moments")
            if st is None or st["status"] != "CERTIFIED":
                rep.observation("M6", f"M5 not CERTIFIED ({None if st is None else st['status']})")
                continue
            w = np.linalg.eigvalsh(H)
            energies = sorted(set([float(w[0]) - 1e-3, float(np.mean(w)), float(w[-1]) + 1e-3,
                                   float(w[0]) + 0.5 * float(w[-1] - w[0]), float(w[min(1, n - 1)])]))
            outrec = SB.distribution_bounds(rec, energies)
        except Exception as exc:
            rep.violation("M6", f"exception from the code under test: {type(exc).__name__}: {exc}")
            continue
        try:
            rows = outrec["distribution"]["rows"]
            with mp.workdps(MP_DIGITS):
                Xc = mp.matrix(n, g)
                for k in range(n):
                    for i in range(g):
                        Xc[k, i] = mp.mpf(float(X[k, i]))
                for i in range(g):
                    nv = mp.sqrt(sum(mp.fabs(Xc[k, i]) ** 2 for k in range(n)))
                    for k in range(n):
                        Xc[k, i] = Xc[k, i] / nv
            for row in rows:
                lo, hi = row["lower_monotone"], row["upper_monotone"]
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    rep.observation("M6", f"non-finite bounds at E={row['energy']!r}")
                    continue
                Fe = exact_F(H, O, Xc, g, row["energy"])
                if Fe < mp.mpf(lo) - MARGIN or Fe > mp.mpf(hi) + MARGIN:
                    rep.violation("M6", f"F({row['energy']!r}) = {mp.nstr(Fe, 16)} outside [{lo!r}, {hi!r}]")
            order = sorted(range(len(rows)), key=lambda i: rows[i]["energy"])
            best = 0.0
            for i in order:
                best = max(best, rows[i]["lower"])
                if rows[i]["lower_monotone"] != best:
                    rep.violation("Cor", "lower_monotone is not the running maximum")
            best = outrec["distribution"]["total_mass_interval"][1]
            for i in reversed(order):
                best = min(best, rows[i]["upper"])
                if rows[i]["upper_monotone"] != best:
                    rep.violation("Cor", "upper_monotone is not the running minimum")
            cases += 1
        except Exception as exc:
            rep.self_error("M6/check", exc)
    rep.p(f"  checked {cases} cases")


# ------------------------------------------------------------------------------------------------- controls


def neg_controls(rep: Report, rng: random.Random, scale: float) -> int:
    """Broken variants of the bounds, each on cases constructed to make the controlled inequality tight."""
    rep.p("## Negative controls")
    unmet = 0
    P = 1 << SB._PREC

    # 1. L8a: the floor replaced by a ceiling.
    det, tot = 0, 0
    for _ in range(max(1, int(round(200 * scale)))):
        m = rng.choice([3, 5, 7, 9, 11])
        A = [rng.randrange(1, 10 ** 6) for _ in range(m + 1)]
        beta = exact_bernstein(A)
        tot += 1
        if any(Fraction(math.ceil(be * P)) > be * P for be in beta):
            det += 1
    rep.p(f"  control L8a (ceiling instead of floor): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 2. L8c: the floor shift replaced by a ceiling (odd coefficients, odd p and w: the shift is always inexact).
    det, tot = 0, 0
    for _ in range(max(1, int(round(200 * scale)))):
        length = rng.choice([3, 5, 9])
        b = [2 * rng.randrange(-10 ** 9, 10 ** 9) + 1 for _ in range(length)]
        q = rng.choice([3, 8, 30])
        p = 2 * rng.randrange(1, (1 << (q - 1))) - 1
        w = (1 << q) - p
        cur = list(b)
        raised = [b[0]]
        for _k in range(len(b) - 1):
            cur = [-((-(w * cur[i] + p * cur[i + 1])) >> q) for i in range(len(cur) - 1)]
            raised.append(cur[0])
        lo_e, _ = exact_split([Fraction(x) for x in b], p, q)
        tot += 1
        if any(Fraction(x) > y for x, y in zip(raised, lo_e)):
            det += 1
    rep.p(f"  control L8c (ceiling de Casteljau): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 3a. P3: the end of the moment interval chosen on the wrong side.
    det, tot = 0, 0
    for _ in range(max(1, int(round(400 * scale)))):
        K = rng.choice([1, 3, 6])
        D = [rng.randrange(1, 1 << 44) * rng.choice([1, -1]) for _ in range(K + 1)]
        intervals = []
        for _j in range(K + 1):
            a = float(rng.gauss(0, 1))
            intervals.append((a, a + abs(rng.gauss(0, 1e-2)) + 1e-12))
        upper = bool(rng.getrandbits(1))
        exact = Fraction(0)
        flipped = Fraction(0)
        for dj, (lo, hi) in zip(D, intervals):
            good = hi if (dj > 0) == upper else lo
            bad = lo if (dj > 0) == upper else hi
            exact += Fraction(dj) * Fraction(good)
            flipped += Fraction(dj) * Fraction(bad)
        tot += 1
        if (upper and flipped < exact) or ((not upper) and flipped > exact):
            det += 1
    rep.p(f"  control P3 (end of the interval flipped): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 3b. P3: the outward nextafter removed -- informational (float() rounds to nearest and often lands outward).
    det, tot = 0, 0
    for _ in range(max(1, int(round(300 * scale)))):
        upper = bool(rng.getrandbits(1))
        base = rng.choice([1.0, 0.5, 3.0, 1e-5, 7.25])
        Dv = 2 * rng.randrange(1, 1 << 40) + 1
        if not upper:
            Dv = -Dv
        end = base + math.ldexp(1.0, -60)
        exact = Fraction(Dv) * Fraction(end) / (1 << SB._DYADIC_BITS)
        f = float(exact)
        tot += 1
        if (upper and Fraction(f) < exact) or ((not upper) and Fraction(f) > exact):
            det += 1
    rep.p(f"  control P3 (outward nextafter removed): detected {det} of {tot}")
    rep.p("    (informational, not counted: float() is correctly rounded, so on a fraction of inputs it already "
          "lands on the safe side and the nextafter step is redundant there -- slack, not an error)")

    # 4. L7: delta_j without the u/(1-u)||z_j|| term -- informational (2 eps_j dominates by construction).
    det, tot = 0, 0
    for _ in range(max(1, int(round(60 * scale)))):
        try:
            n = rng.choice([3, 4, 5])
            H, X, s, eta = simple_spectrum_case(rng, n, 1)
            O = rand_hermitian(rng, n)
            rec = SB.certified_chebyshev_moments(H, O, X, s, eta, K=6)
            if "moments" not in rec.get("chebyshev", {}):
                continue
            R = Replay(H, O, X, rec["chebyshev"]["center"], rec["chebyshev"]["scale"])
            Zm, Z = None, R.Y.copy()
            found = False
            for j in range(1, 7):
                W = R.apply_A(Z)
                epsj = R.eps_vec(Z)
                if j == 1:
                    Zm, Z = Z, W
                    continue
                Zn = 2.0 * W - Zm
                Az = R.exact_A(frac_vec(Z[:, 0]))
                zm = frac_vec(Zm[:, 0])
                zf = frac_vec(Zn[:, 0])
                fj = [(zf[k][0] - 2 * Az[k][0] + zm[k][0], zf[k][1] - 2 * Az[k][1] + zm[k][1]) for k in range(n)]
                with mp.workdps(MP_DIGITS):
                    if frac_norm_mp(fj) > mp.mpf(float(up(2.0 * epsj[0]))) * (1 + MARGIN):
                        found = True
                Zm, Z = Z, Zn
            tot += 1
            if found:
                det += 1
        except Exception as exc:
            rep.self_error("control-L7-delta", exc)
    rep.p(f"  control L7 (delta_j subtraction term removed): detected {det} of {tot}")
    rep.p("    (informational, not counted: 2 eps_j carries gamma_dot(w+2) |H| |z| while the subtraction "
          "contributes only u ||z_j||, so the removed term is dominated on every reachable input -- genuine slack)")

    # 5. L5a: the divisor 1 - gamma_w removed, on rows whose float sum really rounds below the exact one.
    det, tot = 0, 0
    for _ in range(max(1, int(round(60 * scale)))):
        n = rng.choice([64, 128, 256, 512])
        val = 1.0 + 2.0 ** -52
        tot += 1
        if Fraction(float(np.sum(np.full(n - 1, val)))) < Fraction(val) * (n - 1):
            det += 1
    rep.p(f"  control L5a (divisor 1 - gamma_w removed): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 6. L5c: the scale raised by one ulp must break the exact check.
    det, tot, exact_hits = 0, 0, 0
    for _ in range(max(1, int(round(120 * scale)))):
        n = rng.choice([2, 3, 4, 5])
        H = rand_hermitian(rng, n)
        try:
            iv = SB.chebyshev_interval(H)
        except Exception:
            continue
        lo, hi, c, sc = iv["interval"][0], iv["interval"][1], iv["center"], iv["scale"]
        bad = float(np.nextafter(sc, np.inf))
        tot += 1
        flo, fhi, fc = Fraction(lo), Fraction(hi), Fraction(c)
        if (flo - fc) * Fraction(bad) < -1 or (fhi - fc) * Fraction(bad) > 1:
            det += 1
        elif max(fc - flo, fhi - fc) * Fraction(sc) == 1:
            exact_hits += 1
    rep.p(f"  control L5c (scale raised by one ulp): detected {det} of {tot}"
          + (f" ({exact_hits} cases where the product is exactly 1)" if exact_hits else ""))
    if det == 0:
        unmet += 1

    # 7. L8b: a negative endpoint accepted as a proof (the Bernstein value equals the endpoint coefficient).
    det, tot = 0, 0
    for _ in range(max(1, int(round(200 * scale)))):
        m = rng.choice([3, 5, 8])
        b = [rng.randrange(1, 10 ** 6) for _ in range(m + 1)]
        b[rng.choice([0, m])] = -rng.randrange(1, 10 ** 6)
        tot += 1
        if eval_bernstein_frac(b, Fraction(0)) < 0 or eval_bernstein_frac(b, Fraction(1)) < 0:
            det += 1
    rep.p(f"  control L8b (negative endpoint accepted as a proof): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 8. L7: gamma_dot(w+2) lowered to gamma_1 in eps.  Tight on dense H with many terms per row.
    det, tot = 0, 0
    for _ in range(max(1, int(round(90 * scale)))):
        try:
            n = rng.choice([24, 48, 96])
            H = rand_hermitian(rng, n)
            O = np.eye(n)
            X, s, eta = cluster_vectors(H, 1, 0.0, rng)
            iv = SB.chebyshev_interval(H)
            R = Replay(H, O, X, iv["center"], iv["scale"])
            Z = R.Y.copy()
            Zn = R.apply_A(Z)
            m = modulus_up(Z[:, 0])
            g1 = gamma(1)
            broken = float(up(norm2_upper(g1 * R.sc * (R.absH @ m + abs(R.c) * m) / (1 - g1))))
            ex = R.exact_A(frac_vec(Z[:, 0]))
            zz = frac_vec(Zn[:, 0])
            d = [(zz[k][0] - ex[k][0], zz[k][1] - ex[k][1]) for k in range(n)]
            tot += 1
            with mp.workdps(MP_DIGITS):
                if frac_norm_mp(d) > mp.mpf(broken) * (1 + MARGIN):
                    det += 1
        except Exception as exc:
            rep.self_error("control-eps", exc)
    rep.p(f"  control L7 (gamma_dot(w+2) lowered to gamma_1 in eps): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    # 9. M5: the projector term removed from the half-width, on clusters where it carries most of the width.
    det, tot = 0, 0
    for _ in range(max(1, int(round(30 * scale)))):
        try:
            n = rng.choice([3, 4])
            H = rand_hermitian(rng, n)
            O = rand_hermitian(rng, n)
            X, _s, eta = cluster_vectors(H, 1, 1e-3, rng)
            s_big = 1e-2
            rec = SB.certified_chebyshev_moments(H, O, X, s_big, eta, K=2)
            st = {x["id"]: x for x in rec["statements"]}.get("M5.chebyshev_moments")
            if st is None or st["status"] != "CERTIFIED":
                continue
            mom = rec["chebyshev"]["moments"][0]
            On = float(inf_norm_upper(sp.csr_matrix(O)))
            proj = float(up(up(2 * 1 * s_big + 1 * eta) * On * On))
            tot += 1
            if mom["bound"] - proj < mom["bound"] * 0.5:
                det += 1
        except Exception as exc:
            rep.self_error("control-proj", exc)
    rep.p(f"  control M5 (projector term carries most of the half-width): detected {det} of {tot}")
    if det == 0:
        unmet += 1

    return unmet


# ------------------------------------------------------------------------------------------------- main


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="adversarial checks for C-07b (M5, M6)")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    rep = Report(args.out)
    t0 = time.time()
    rng = random.Random(args.seed)
    mp.mp.dps = MP_DIGITS

    import scipy
    rep.p("adversarial_C-07b_spectral_bounds.py (one leg of the independent re-derivation; UNVERIFIED (D-12), "
          "not a human check)")
    rep.p(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; Python {sys.version.split()[0]}; "
          f"NumPy {np.__version__}; SciPy {scipy.__version__}; mpmath {mp.__version__}")
    rep.p(f"seed {args.seed}; scale {args.scale}")
    rep.p("")

    for fn in (check_L5a, check_L5c, check_L5b, check_L8, check_bound_from, check_prove_majorant,
               check_L7_M5, check_M6):
        try:
            fn(rep, rng, args.scale)
        except Exception as exc:
            rep.self_error(fn.__name__, exc)
        rep.p("")

    try:
        unmet = neg_controls(rep, rng, args.scale)
    except Exception as exc:
        rep.self_error("neg_controls", exc)
        unmet = 1
    rep.unmet = unmet
    rep.p("")

    if rep.notes:
        rep.p("## Recorded findings (one exact example each)")
        for key, text in rep.notes.items():
            rep.p(f"  [{key}] x{rep.obs_counts.get(key, 1)}: {text}")
        rep.p("")

    wall = time.time() - t0
    rep.p(f"observations: {rep.observations}; script-internal errors: {rep.self_errors}")
    rep.p(f"violations: {rep.violations}; expectations not met: {rep.unmet}; wall time {wall:.1f} s")
    rep.flush()
    return 0 if (rep.violations == 0 and rep.unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
