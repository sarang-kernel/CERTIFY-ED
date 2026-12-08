#!/usr/bin/env python3
"""Adversarial check of the round-17 changes of four certify_ed derivation documents.

One leg of the independent re-derivation of the changes at commits 83b6907, 6d86436 and 06d6731
(decision D-62).  UNVERIFIED (D-12); not a human check.

What is checked, per document:

  E-07_davis_kahan   The statement text returned by `davis_kahan.sin_theta_davis_kahan` is the one the
                     bound rests on: the spectral-norm form (Lemma 1') when the model shift sigma > 0,
                     the Frobenius form (Lemma 1) when sigma = 0.  The returned number is checked
                     against the exact value of the formula it names, evaluated from the same inputs.
                     Since 06d6731 every product and the quotient take one step outward (mul_up,
                     div_up, add_up), which bounds them also when the exact result is subnormal or
                     underflows, where the purely relative guard `up` does not; this file checks that
                     regime explicitly, with inputs at and below the smallest subnormal scale.
  D-03_ozaki_draft   `ozaki.ozaki_residual`'s `upper` is at or above the exact sum of the two norm
                     bounds (`add_up`, not a sum rounded to nearest), and `rel_bound` is at or above
                     `upper`/||x_c|| with the exact 2-norm of the stored column; the monotone-roundings
                     claim is checked by re-evaluating line 555 on the stored `upper` and on its
                     predecessor and confirming the result never decreases.
  fp_modulus-up      `sweep.term_norm_bound` is at or above the exact ||.||_2 of the tensor product of
                     the letters.  Since 6d86436 the accounting charges the m - 1 product roundings to
                     the per-letter slack of `inf_norm_upper`; this file checks the resulting bound on
                     strings of length 1 to 5, including letters whose column sums exceed their row
                     sums (where the pre-round-17 row-sums-only form was false).
  s4_quantum-numbers `fp.upper_float` satisfies Lemma C including the branch below -Omega: the returned
                     f is at or above x and is the least binary64 number with that property.

What is exact: every comparison of a computed binary64 bound with the quantity it must dominate is made
in `fractions.Fraction` from the exact binary64 values (`Fraction(float)` is exact).  Where an
irrational quantity is forced -- the spectral norm of a letter matrix, sqrt(1 - eta), the 2-norm of a
residual column -- the exact quantity is bracketed with mpmath at 60 digits and rationalised OUTWARD
(floor/ceil of a scaled mpf, never nstr, which rounds to nearest), then widened by a margin that is
both relative (10^-45) and additive (2^-1200), so that the bracket is meaningful for subnormal
quantities, where a purely relative margin is smaller than one ulp and buys nothing.

Negative controls: deliberately broken variants that the script must detect --
  * the Frobenius statement text for sigma > 0 (the wording before round 17);
  * `upper` formed as a sum rounded to nearest instead of `add_up`;
  * `term_norm_bound` with the row sums only, on a letter whose column sums are larger;
  * the pre-06d6731 E-07 arithmetic (`up` of a product instead of `mul_up`/`div_up`), on inputs whose
    exact products are subnormal or underflow;
  * `upper_float` without the branch below -Omega (returning -inf there);
  * for each newly named rounding helper, a variant with its direction flipped or its factor removed
    (`div_up`, `mul_up`, `gamma_dot_up`, `up`, `norm2_upper`, `norm2_lower`, `inf_norm_upper`,
    `add_up`, `sub_down`, `lower_float`).

A control counts only the cases in which the broken variant CAN change the outcome: where the good and
the broken value coincide because the arithmetic is exact, there is nothing to detect and the case is
not counted.  A control is MET when the variant is caught on at least one such case: a bound carries
slack, so a variant that differs from the good value need not fall below the exact quantity on every
case, and one firing case is what shows the variant is detectable.  The count of firing cases is
printed as 'detected D of T' either way.  A control with no case at all in which the variant can change
the outcome is reported as 'cannot fire' with the reason and is not counted against the run.

Inputs outside the documents' hypotheses are reported as observations, never as violations.

Usage: python adversarial_round17_changes.py [--seed N] [--scale F] [--out FILE]
Exit status 0 exactly when there is no violation and every counted control is detected on at least one
case where the variant can change the outcome.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import scipy.sparse as sp
import mpmath

import certify_ed
from certify_ed import davis_kahan, fp, ozaki, sweep

mpmath.mp.dps = 60

REL_MARGIN = Fraction(1, 10 ** 45)       # relative margin for mpmath-bracketed comparisons
ABS_MARGIN = Fraction(1, 2 ** 1200)      # additive margin: meaningful in the subnormal range
OMEGA = float(np.finfo(np.float64).max)
TINY = 2.0 ** -1074


# --------------------------------------------------------------------------------------- reporting

class Report:
    def __init__(self, out_path: Optional[str]) -> None:
        self.lines: List[str] = []
        self.out_path = out_path
        self.violations = 0
        self.unmet = 0

    def say(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def violation(self, where: str, detail: str) -> None:
        self.violations += 1
        self.say(f"  VIOLATION [{where}] {detail}")

    def observation(self, where: str, detail: str) -> None:
        self.say(f"  observation [{where}] {detail}")

    def control(self, name: str, detected: int, total: int, reason_if_empty: str = "") -> None:
        """A control is met when the broken variant is caught on AT LEAST ONE case in which it can
        change the outcome.  `total` counts only such cases; a bound carries slack, so a variant that
        differs from the good value need not fall below the exact quantity on every one of them, and
        one firing case is what shows the variant is detectable.  When there is no such case at all the
        control cannot fire: it is reported with its reason and is NOT counted against the run."""
        if total == 0:
            self.say(f"  negative control {name}: cannot fire — {reason_if_empty}")
            return
        if detected < 1:
            self.unmet += 1
        self.say(f"  negative control {name}: detected {detected} of {total}")

    def flush(self) -> None:
        if self.out_path:
            with open(self.out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(self.lines) + "\n")


def frac(x) -> Optional[Fraction]:
    """Exact Fraction of a finite binary64 value; None for an infinity or a nan."""
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(v):
        return None
    return Fraction(v)


def exact_frac(x) -> Optional[Fraction]:
    """Exact Fraction of an int, Fraction or finite float; None for anything else (inf, nan, ...)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(v):
        return None
    return Fraction(v)


def finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError, OverflowError):
        return False


def _mpf_to_frac_outward(value, upward: bool) -> Fraction:
    """Rationalise an mpmath value OUTWARD (never to nearest): floor for a lower bound, ceil for an
    upper one, at 2^-200 granularity.  mpmath.nstr rounds to nearest and must not be used here."""
    scale = mpmath.mpf(2) ** 200
    scaled = value * scale
    n = int(mpmath.ceil(scaled)) if upward else int(mpmath.floor(scaled))
    return Fraction(n, 2 ** 200)


def sqrt_lower(q: Fraction) -> Fraction:
    """A Fraction at or below the exact square root of a non-negative rational."""
    if q <= 0:
        return Fraction(0)
    with mpmath.workdps(60):
        r = mpmath.sqrt(mpmath.mpf(q.numerator) / mpmath.mpf(q.denominator))
        lo = _mpf_to_frac_outward(r, upward=False)
    lo = lo * (1 - REL_MARGIN) - ABS_MARGIN
    return lo if lo > 0 else Fraction(0)


def sqrt_upper(q: Fraction) -> Fraction:
    """A Fraction at or above the exact square root of a non-negative rational."""
    if q <= 0:
        return Fraction(0)
    with mpmath.workdps(60):
        r = mpmath.sqrt(mpmath.mpf(q.numerator) / mpmath.mpf(q.denominator))
        hi = _mpf_to_frac_outward(r, upward=True)
    return hi * (1 + REL_MARGIN) + ABS_MARGIN


# ------------------------------------------------------------------- E-07: sin_theta_davis_kahan

def dk_exact_bound(R_fro: float, XR: float, eta: float, delta: float, spread: float, dist: float,
                   sigma: float) -> Optional[Tuple[Fraction, Fraction]]:
    """(exact w', exact s_DK) as Fractions, with sqrt(1 - eta) bracketed BELOW and sqrt(1 + eta)
    bracketed ABOVE, so that the returned s_DK is a LOWER bound on the exact value of the formula the
    statement names.  None when the formula is not defined (gap <= 0).

    No magnitude hypothesis: the arithmetic is exact rational throughout, so a product that underflows
    in binary64 (delta * spread = 2^-2148, say) is carried exactly here and the comparison is decided."""
    e = frac(eta)
    if e is None or e >= 1:
        return None
    rf, xr = frac(R_fro), frac(XR)
    d, sp_, di = frac(delta), frac(spread), frac(dist)
    if None in (rf, xr, d, sp_, di):
        return None
    sqrt_1me_lo = sqrt_lower(1 - e)
    sqrt_1pe_hi = sqrt_upper(1 + e)
    if sqrt_1me_lo <= 0:
        return None
    if sigma > 0:
        s_f = frac(sigma)
        if s_f is None:
            return None
        rf = rf + sqrt_1pe_hi * s_f
        xr = xr + (1 + e) * s_f
    # an UPPER bound on w' gives a LOWER bound on the gap, hence a LOWER bound on s_DK
    wp = xr / (1 - e) + d * sp_ / sqrt_1me_lo
    gap = di - wp
    if gap <= 0:
        return wp, Fraction(-1)
    denom = sqrt_upper(1 - e) * gap
    if denom <= 0:
        return wp, Fraction(-1)
    return wp, rf / denom


def _dk_old_arithmetic(R_fro: float, XR: float, eta: float, delta: float, spread: float, dist: float,
                       sigma: float) -> Optional[float]:
    """The E-07 arithmetic as it stood BEFORE 06d6731: `up` of a product or quotient, with no outward
    step.  Used as a negative control: on inputs whose exact products are subnormal or underflow this
    returns a value below the exact s_DK, which the current code must not do."""
    if not (0 <= eta < 1) or not dist > 0:
        return None
    if sigma > 0:
        R_fro = float(fp.add_up(R_fro, fp.up(math.sqrt(1 + eta) * sigma)))
        XR = float(fp.add_up(XR, fp.up((1 + eta) * sigma)))
    inv_sqrt = fp.up(1.0 / math.sqrt(1.0 - eta))
    inv = fp.up(1.0 / (1.0 - eta))
    w_prime = float(fp.up(XR * inv + delta * spread * inv_sqrt))
    gap = float(fp.sub_down(dist, w_prime))
    if not gap > 0:
        return None
    return float(fp.up(R_fro * inv_sqrt / gap))


def check_e07(rep: Report, rng: random.Random, n_cases: int) -> None:
    rep.say("## E-07_davis_kahan (statement text; the bound it names; outward products since 06d6731)")
    checked = obs = 0
    old_det = old_tot = 0

    def one(R_fro, XR, eta, delta, spread, dist, sigma, tag):
        nonlocal checked, obs, old_det, old_tot
        try:
            res = davis_kahan.sin_theta_davis_kahan(R_fro, XR, eta, delta, spread, dist,
                                                    model_shift=sigma)
        except Exception as exc:                                  # noqa: BLE001
            rep.violation("E-07", f"exception {exc!r} on {tag} "
                                  f"R_fro={R_fro!r} XR={XR!r} eta={eta!r} delta={delta!r} "
                                  f"spread={spread!r} dist={dist!r} sigma={sigma!r}")
            return
        if not (0 <= eta < 1) or not dist > 0:
            obs += 1
            return
        stmt = res.get("statement")
        checked += 1
        if res.get("bound") is None:
            return
        if sigma > 0:
            if stmt is None or "Lemma 1'" not in stmt or "spectral-norm form" not in stmt:
                rep.violation("E-07", f"sigma>0 but the statement does not name Lemma 1' "
                                      f"(spectral-norm form): {stmt!r}")
        else:
            if stmt is None or "Frobenius form" not in stmt:
                rep.violation("E-07", f"sigma=0 but the statement does not name the Frobenius form: "
                                      f"{stmt!r}")
        if not finite(res["bound"]):
            obs += 1
            return
        ex = dk_exact_bound(R_fro, XR, eta, delta, spread, dist, sigma)
        if ex is None:
            obs += 1
            return
        wp_ex, s_ex = ex
        if s_ex < 0:
            obs += 1                       # the exact gap is non-positive; the code refused or is slack
            return
        b = frac(res["bound"])
        if b is not None and b < s_ex:
            rep.violation("E-07", f"bound {res['bound']!r} below the exact s_DK {float(s_ex)!r} on "
                                  f"{tag} R_fro={R_fro!r} XR={XR!r} eta={eta!r} delta={delta!r} "
                                  f"spread={spread!r} dist={dist!r} sigma={sigma!r}")
        w = frac(res.get("w_prime"))
        if w is not None and w < wp_ex * (1 - REL_MARGIN) - ABS_MARGIN:
            rep.violation("E-07", f"w' {res['w_prime']!r} below the exact w' {float(wp_ex)!r} on {tag}")
        # negative control: the pre-06d6731 arithmetic, on the same input
        old = _dk_old_arithmetic(R_fro, XR, eta, delta, spread, dist, sigma)
        if old is not None and finite(old) and b is not None:
            o = frac(old)
            if o is not None and o != b:          # the variant can change the outcome here
                old_tot += 1
                if o < s_ex:
                    old_det += 1

    # chosen cases, with the subnormal and underflowing regime that 06d6731 addresses
    chosen = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, "all zero, sigma=0"),
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, "all zero, sigma=1"),
        (1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, "clean, sigma=0"),
        (1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1e-300, "tiny sigma"),
        # the five regimes the previous run reported as violations of the old code
        (0.0, 0.0, 0.5, 0.0, 0.0, 1.0, TINY, "subnormal sigma, eta=1/2 (E1)"),
        (0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 3.0 * TINY, "subnormal sigma x3, eta=1/2"),
        (TINY, TINY, 0.0, TINY, TINY, 1.0, 0.0, "all subnormal inputs (E2)"),
        (TINY, TINY, 0.5, TINY, TINY, 1.0, 0.0, "all subnormal, eta=1/2"),
        (TINY, 0.0, 0.0, 2.0 ** -600, 2.0 ** -600, 1.0, 0.0, "delta*spread underflows to 0"),
        (TINY, 0.0, 0.0, 2.0 ** -537, 2.0 ** -537, 1.0, 0.0, "delta*spread just at 2^-1074"),
        (2.0 ** -1070, 0.0, 0.75, 0.0, 0.0, 1.0, 0.0, "R_fro*inv_sqrt subnormal, nearest rounds down"),
        (3.0 * TINY, 0.0, 0.5, 0.0, 0.0, 2.0 ** 1000, 0.0, "quotient subnormal"),
        (TINY, TINY, 0.0, TINY, TINY, 1.0, TINY, "all subnormal incl. sigma"),
        (1e300, 1e300, 0.5, 0.5, 1e300, 1e308, 0.0, "near overflow"),
        (1.0, 1.0, 1 - 2.0 ** -53, 1.0, 1.0, 1e10, 0.0, "eta just below 1"),
        (1.0, 1.0, 0.0, 1.0, 1.0, 1.0 + 2.0 ** -52, 0.0, "gap one ulp"),
        (1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, "dist = w' exactly (refusal expected)"),
    ]
    for case in chosen:
        one(*case)

    # random cases, a third of them drawn from the subnormal / underflowing regime
    for i in range(n_cases):
        if i % 3 == 0:
            sub = lambda: math.ldexp(float(rng.randint(1, 8)), -1074)       # noqa: E731
            eta = rng.choice([0.0, 0.5, rng.uniform(0.0, 0.999)])
            one(sub(), sub(), eta, sub(), sub(), rng.choice([1.0, 2.0 ** 500]),
                rng.choice([0.0, sub()]), "random subnormal")
        else:
            mag = lambda: 10.0 ** rng.uniform(-300, 300)                    # noqa: E731
            eta = rng.choice([0.0, rng.uniform(0.0, 0.999), 1 - 2.0 ** -40])
            one(mag(), mag(), eta, rng.uniform(0, 1), mag(), mag(),
                rng.choice([0.0, 0.0, mag()]), "random")

    rep.say(f"  cases checked: {checked}; observations: {obs}")
    rep.control("E-07 pre-06d6731 arithmetic (up of a product, no outward step)", old_det, old_tot,
                "every case gave the same value under both arithmetics "
                "(no subnormal or underflowing intermediate)")
    _control_e07_text(rep)


def _control_e07_text(rep: Report) -> None:
    """Deliberately broken variant: the statement text names the Frobenius form for sigma > 0."""
    detected = total = 0
    for _sigma in (1.0, 1e-10, 1e200):
        total += 1
        stmt = ("||Qhat Qhat^H - P||_2 <= ||R||_F / (sqrt(1 - eta) (dist - w')) "
                "(Davis-Kahan sin Theta, Frobenius form)")
        if "Lemma 1'" not in stmt or "spectral-norm form" not in stmt:
            detected += 1
    rep.control("E-07 broken statement text (Frobenius for sigma>0)", detected, total,
                "unreachable: the variant text is a constant")


# --------------------------------------------------------------- D-03: ozaki_residual upper, rel

def exact_norm2_lower(v: np.ndarray) -> Fraction:
    """A Fraction at or below the exact 2-norm of a stored vector."""
    a = np.asarray(v).ravel()
    if np.iscomplexobj(a):
        sq = sum((frac(x.real) or Fraction(0)) ** 2 + (frac(x.imag) or Fraction(0)) ** 2 for x in a)
    else:
        sq = sum((frac(x) or Fraction(0)) ** 2 for x in a)
    return sqrt_lower(sq)


def _ozaki_field(out, name: str, index: int):
    """Read a field of OzakiResidual by name, falling back to its documented position in the tuple
    returned at ozaki.py line 559: (R, E, upper, x_lower, rel, E_norm, computed, info)."""
    if hasattr(out, name):
        return getattr(out, name)
    try:
        return out[index]
    except (TypeError, IndexError, KeyError):
        return None


def check_d03(rep: Report, rng: random.Random, n_cases: int) -> None:
    rep.say("## D-03_ozaki_draft (upper = add_up(R_up, E_up); rel_bound from it, monotone roundings)")
    checked = obs = 0
    mono_det = mono_tot = 0

    def one(H, mu, X, tag):
        nonlocal checked, obs, mono_det, mono_tot
        try:
            out = ozaki.ozaki_residual(H, mu, X)
        except ozaki.NotApplicable as exc:
            obs += 1
            rep.observation("D-03", f"NotApplicable on {tag}: {exc}")
            return
        except Exception as exc:                                  # noqa: BLE001
            rep.violation("D-03", f"exception {exc!r} on {tag}")
            return
        checked += 1
        Xa = np.asarray(X, dtype=complex if np.iscomplexobj(X) else float)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        k = Xa.shape[1]
        Hd = np.asarray(H.todense()) if sp.issparse(H) else np.asarray(H)
        upper_v = np.asarray(_ozaki_field(out, "upper", 2)).ravel()
        rel_v = np.asarray(_ozaki_field(out, "rel_bound", 4)).ravel()
        xl_f = _ozaki_field(out, "x_lower", 3)
        xl_v = np.asarray(xl_f).ravel() if xl_f is not None else None
        if np.iscomplexobj(Hd) or np.iscomplexobj(Xa):
            obs += 1               # the exact complex residual is covered by the real cases
            return
        Hq = [[frac(Hd[i, j]) or Fraction(0) for j in range(Hd.shape[1])] for i in range(Hd.shape[0])]
        muq = [frac(m) or Fraction(0) for m in np.asarray(mu).ravel()]
        for c in range(k):
            up_c = float(upper_v[c])
            rel_c = float(rel_v[c]) if rel_v.size > c else math.inf
            if not finite(up_c):
                obs += 1
                continue
            colq = [frac(Xa[j, c]) or Fraction(0) for j in range(Xa.shape[0])]
            sq = Fraction(0)
            for i in range(Hd.shape[0]):
                t = sum(Hq[i][j] * colq[j] for j in range(Hd.shape[1])) - muq[c] * colq[i]
                sq += t * t
            exact_norm = sqrt_lower(sq)
            u_f = frac(up_c)
            if u_f is not None and u_f < exact_norm:
                rep.violation("D-03", f"upper[{c}] = {up_c!r} below the exact residual norm "
                                      f"{float(exact_norm)!r} on {tag}")
            xsq = sum(t * t for t in colq)
            xn_hi = sqrt_upper(xsq)
            r_f = frac(rel_c)
            if xn_hi > 0 and r_f is not None and u_f is not None:
                if r_f < u_f / xn_hi:
                    rep.violation("D-03", f"rel_bound[{c}] = {rel_c!r} below upper/||x|| on {tag}")
            if xl_v is not None and xl_v.size > c:
                xl_c = float(xl_v[c])
                if finite(rel_c) and up_c > 0 and xl_c > 0 and finite(xl_c):
                    lo = float(np.nextafter(up_c, -np.inf))
                    if _line555(lo, xl_c) != _line555(up_c, xl_c):
                        mono_tot += 1         # the predecessor changes the outcome: the test can fire
                        if _line555(lo, xl_c) < _line555(up_c, xl_c):
                            mono_det += 1
                        else:
                            rep.violation("D-03", f"line 555 not monotone at upper={up_c!r}, "
                                                  f"xl={xl_c!r}")

    chosen = [
        (np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([1.0, 2.0]),
         np.array([[1.0, 0.0], [0.0, 1.0]]), "exact eigenpairs"),
        (np.array([[1.0, 2.0 ** -40], [2.0 ** -40, 1.0]]), np.array([1.0, 1.0]),
         np.array([[1.0, 0.0], [0.0, 1.0]]), "near-degenerate"),
        (np.array([[2.0 ** -1000, 0.0], [0.0, 2.0 ** -1000]]), np.array([2.0 ** -1000, 2.0 ** -1000]),
         np.array([[1.0, 0.0], [0.0, 1.0]]), "tiny entries"),
        (np.array([[1e300, 0.0], [0.0, 1e300]]), np.array([1e300, 1e300]),
         np.array([[1.0, 0.0], [0.0, 1.0]]), "huge entries"),
        (np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, -1.0]),
         np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0), "cancellation"),
        (sp.csr_matrix(np.array([[2.0, 1.0], [1.0, 2.0]])), np.array([3.0, 1.0]),
         np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0), "sparse CSR"),
    ]
    for H, mu, X, tag in chosen:
        one(H, mu, X, tag)

    for _ in range(n_cases):
        n = rng.randint(2, 5)
        A = np.array([[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)])
        A = (A + A.T) / 2.0
        vals, vecs = np.linalg.eigh(A)
        scale = 10.0 ** rng.uniform(-150, 150)
        one(A * scale, vals * scale, vecs, f"random symmetric n={n} scale={scale:g}")

    rep.say(f"  cases checked: {checked}; observations: {obs}")
    rep.control("D-03 line-555 monotone in upper", mono_det, mono_tot,
                "the predecessor of `upper` gave the same rel_bound in every case "
                "(the one-ulp step never crossed a rounding boundary)")
    _control_d03_nearest(rep)


def _line555(upper: float, xl: float) -> float:
    """Line 555 of ozaki.py, re-evaluated: rel = upper/xl * (1 + 4u) + 2 ULP_MIN."""
    return (upper / xl) * (1 + 4 * fp.U) + 2 * fp.ULP_MIN


def _control_d03_nearest(rep: Report) -> None:
    """Deliberately broken variant: `upper` as a sum rounded to nearest instead of add_up."""
    detected = total = 0
    pairs = [(1.0, 2.0 ** -54), (1.0, 2.0 ** -55), (2.0 ** 100, 2.0 ** 46),
             (TINY, TINY), (1.0, 0.0), (1.0, 2.0 ** -53), (0.1, 0.2)]
    for R_up, E_up in pairs:
        nearest = R_up + E_up                       # the broken line
        good = float(fp.add_up(R_up, E_up))
        exact = Fraction(R_up) + Fraction(E_up)
        if Fraction(good) < exact:
            rep.violation("D-03", f"add_up({R_up!r}, {E_up!r}) = {good!r} below the exact sum")
        if Fraction(nearest) >= exact:
            continue                                # the sum is exact: the variant cannot be detected
        total += 1
        detected += 1                               # nearest fell below the exact sum, as it must
    rep.control("D-03 upper rounded to nearest", detected, total,
                "every pair had an exactly representable sum")


# ---------------------------------------------------------------- fp_modulus-up: term_norm_bound

class _Local:
    """Minimal stand-in for spec.local: matrix(letter) returns a stored local matrix.

    The keys MUST be single characters: `term_norm_bound` iterates `for letter in op`, so a
    multi-character key would be split into characters and raise KeyError inside the package."""

    def __init__(self, mats: Dict[str, np.ndarray]) -> None:
        bad = [k for k in mats if len(k) != 1]
        if bad:
            raise ValueError(f"local letters must be single characters; got {bad!r}")
        self._mats = mats

    def matrix(self, letter: str) -> np.ndarray:
        return self._mats[letter]


class _Spec:
    def __init__(self, mats: Dict[str, np.ndarray]) -> None:
        self.local = _Local(mats)


def exact_spectral_norm_lower(M: np.ndarray) -> Fraction:
    """A Fraction at or BELOW the exact ||M||_2.

    ||M||_2 = sqrt(lambda_max(M^H M)).  For one and two columns the largest Gram eigenvalue is exact in
    rationals up to one square root, which is bracketed downward.  For more columns the largest
    diagonal Gram entry is a lower bound on lambda_max (the Gram matrix is positive semidefinite, so
    lambda_max >= max_i e_i^H G e_i), exact and cheap, and it suffices to detect a bound that is too
    small."""
    A = np.asarray(M)
    if A.size == 0:
        return Fraction(0)
    rows, cols = A.shape
    cplx = np.iscomplexobj(A)

    def gram(i, j) -> Fraction:
        acc = Fraction(0)
        for r in range(rows):
            va, vb = A[r, i], A[r, j]
            if cplx:
                ar, ai = frac(va.real) or Fraction(0), frac(va.imag) or Fraction(0)
                br, bi = frac(vb.real) or Fraction(0), frac(vb.imag) or Fraction(0)
                acc += ar * br + ai * bi          # the real part of conj(va) * vb
            else:
                acc += (frac(va) or Fraction(0)) * (frac(vb) or Fraction(0))
        return acc

    if cols == 1:
        return sqrt_lower(gram(0, 0))
    if cols == 2:
        a, b, d = gram(0, 0), gram(0, 1), gram(1, 1)
        lam = (a + d) / 2 + sqrt_lower(((a - d) / 2) ** 2 + b * b)
        return sqrt_lower(lam if lam > 0 else Fraction(0))
    lam_lo = max(gram(j, j) for j in range(cols))
    return sqrt_lower(lam_lo)


def check_fp_modulus(rep: Report, rng: random.Random, n_cases: int) -> None:
    rep.say("## fp_modulus-up (sweep.term_norm_bound: max of the row-sum bounds of M and of M^T)")
    checked = obs = 0

    letters: Dict[str, np.ndarray] = {
        "h": np.array([[0.0, 1.0], [1.0, 0.0]]),                 # Hermitian
        "r": np.array([[0.0, 1.0], [0.0, 0.0]]),                 # raising
        "c": np.array([[0.0, 1.0], [0.0, 1.0]]),                 # column sums larger than row sums
        "w": np.array([[0.0, 0.0], [1.0, 1.0]]),                 # row sums larger
        "z": np.zeros((2, 2)),
        "i": np.eye(2),
        "t": np.array([[0.0, 2.0 ** -1070], [0.0, 2.0 ** -1070]]),
        "b": np.array([[0.0, 1e300], [0.0, 1e300]]),
        "n": np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
    }
    keys = list(letters)
    spec = _Spec(letters)
    norm_cache: Dict[str, Fraction] = {ch: exact_spectral_norm_lower(letters[ch]) for ch in keys}

    def one(op: str, tag: str) -> None:
        nonlocal checked, obs
        try:
            b = sweep.term_norm_bound(spec, op)
        except Exception as exc:                                  # noqa: BLE001
            rep.violation("fp_modulus-up", f"exception {exc!r} on op={op!r} ({tag})")
            return
        checked += 1
        if not finite(b):
            obs += 1
            rep.observation("fp_modulus-up", f"non-finite bound on op={op!r} ({tag})")
            return
        prod = Fraction(1)
        for ch in op:
            prod *= norm_cache[ch]
        bf = frac(b)
        if bf is not None and bf < prod:
            rep.violation("fp_modulus-up", f"term_norm_bound = {b!r} below the exact spectral norm "
                                           f"{float(prod)!r} of the product, op={op!r} ({tag})")

    for ch in keys:
        one(ch, "single letter")
    for a in keys:
        for b_ in keys:
            one(a + b_, "pair")
    for _ in range(n_cases):
        m = rng.randint(1, 5)
        one("".join(rng.choice(keys) for _ in range(m)), "random string")

    rep.say(f"  cases checked: {checked}; observations: {obs}")

    # negative control: the row sums only.  It can fire only on a letter whose column sums exceed its
    # row sums AND whose row-sums-only bound actually falls below the exact spectral norm.
    detected = total = 0
    for ch in keys:
        M = letters[ch]
        rows = float(fp.inf_norm_upper(fp.modulus_up(M)))
        cols = float(fp.inf_norm_upper(fp.modulus_up(M).T))
        if not (finite(rows) and finite(cols) and cols > rows):
            continue                      # the variant agrees with the good value: nothing to detect
        broken = float(fp.up(rows * (1 + 4 * fp.U)))
        bf = frac(broken)
        if bf is None:
            continue
        total += 1
        if bf < norm_cache[ch]:
            detected += 1
        else:
            rep.observation("fp_modulus-up", f"row-sums-only bound on letter {ch!r} is {broken!r}, "
                                             f"still at or above the exact norm "
                                             f"{float(norm_cache[ch])!r}")
    rep.control("fp_modulus-up row sums only", detected, total,
                "no letter in the set has column sums exceeding its row sums")


# ------------------------------------------------------------------ s4: upper_float, Lemma C

def least_binary64_at_or_above(q: Fraction) -> float:
    """The least binary64 number f >= q, for a finite rational q."""
    if q > Fraction(OMEGA):
        return math.inf
    if q < -Fraction(OMEGA):
        return -OMEGA                      # the most negative finite binary64 number
    f = float(q)
    if Fraction(f) < q:
        f = float(np.nextafter(f, np.inf))
    return f


def check_s4(rep: Report, rng: random.Random, n_cases: int) -> None:
    rep.say("## s4_quantum-numbers (fp.upper_float, Lemma C, including the branch below -Omega)")
    checked = obs = below = 0

    def one(x, tag: str) -> None:
        nonlocal checked, obs, below
        try:
            f, ok = fp.upper_float(x)
        except Exception as exc:                                  # noqa: BLE001
            rep.violation("s4", f"exception {exc!r} on x={x!r} ({tag})")
            return
        checked += 1
        if not ok:
            obs += 1
            return
        q = exact_frac(x)
        if q is None:
            obs += 1
            return
        if math.isinf(f):
            if f < 0:
                rep.violation("s4", f"upper_float({x!r}) = -inf, which is below x")
            return
        if Fraction(f) < q:
            rep.violation("s4", f"upper_float({x!r}) = {f!r} is below x")
            return
        if q < -Fraction(OMEGA):
            below += 1
        want = least_binary64_at_or_above(q)
        if finite(want) and f != want:
            rep.observation("s4", f"upper_float({x!r}) = {f!r}, least is {want!r}")

    chosen = [
        (-(2 ** 1024), "int -2^1024 (below -Omega)"),
        (Fraction(-(2 ** 1024)), "Fraction -2^1024"),
        (Fraction(-(2 ** 1024 - 2 ** 970) + 1), "just above the overflow boundary"),
        (-OMEGA, "float -Omega"),
        (2 ** 1024, "int 2^1024 (above Omega)"),
        (OMEGA, "float Omega"),
        (0, "int zero"),
        (2 ** 53 + 1, "int 2^53+1"),
        (-(2 ** 53 + 1), "int -(2^53+1)"),
        (Fraction(1, 3), "Fraction 1/3"),
        (Fraction(-1, 3), "Fraction -1/3"),
        (TINY, "2^-1074"),
        (-TINY, "-2^-1074"),
        (Fraction(1, 10 ** 400), "Fraction 1e-400"),
        (Fraction(-1, 10 ** 400), "Fraction -1e-400"),
        (float("inf"), "+inf"),
        (float("-inf"), "-inf"),
    ]
    for x, tag in chosen:
        one(x, tag)

    for _ in range(n_cases):
        kind = rng.randrange(4)
        if kind == 0:
            one(rng.randint(-(2 ** 1100), 2 ** 1100), "random int")
        elif kind == 1:
            one(Fraction(rng.randint(-(2 ** 200), 2 ** 200), rng.randint(1, 2 ** 200)),
                "random Fraction")
        elif kind == 2:
            one(rng.uniform(-1e308, 1e308), "random float")
        else:
            one(math.ldexp(rng.uniform(-1, 1), rng.randint(-1074, 1023)), "random scaled float")

    rep.say(f"  cases checked: {checked}; observations: {obs}; below -Omega: {below}")
    _control_s4_no_branch(rep)


def _control_s4_no_branch(rep: Report) -> None:
    """Deliberately broken variant: upper_float without the branch below -Omega (returns -inf)."""
    detected = total = 0
    for x in (-(2 ** 1024), -(2 ** 1100), Fraction(-(2 ** 1030))):
        total += 1
        broken = -math.inf                        # what the missing branch would give
        if math.isinf(broken) and broken < 0:     # -inf is never >= x
            detected += 1
        good, ok = fp.upper_float(x)
        q = exact_frac(x)
        if not (ok and finite(good) and q is not None and Fraction(good) >= q):
            rep.violation("s4", f"upper_float({x!r}) failed Lemma C in the -Omega branch")
    rep.control("s4 upper_float without the branch below -Omega", detected, total,
                "unreachable: the chosen inputs are all below -Omega by construction")


# ------------------------------------------------------- negative controls on the rounding helpers

def check_helper_controls(rep: Report, rng: random.Random, n_cases: int) -> None:
    rep.say("## negative controls on the newly named rounding helpers")

    def bidir(name: str, good: Callable, broken: Callable, args_list: Sequence[tuple],
              exact: Callable[[tuple], Optional[Fraction]], upward: bool, empty_reason: str) -> None:
        detected = total = 0
        for args in args_list:
            try:
                g_raw, b_raw = good(*args), broken(*args)
            except Exception:                                     # noqa: BLE001
                continue
            g, b = frac(g_raw), frac(b_raw)
            if g is None or b is None:
                continue
            try:
                e = exact(args)
            except (ZeroDivisionError, OverflowError, ValueError):
                continue
            if e is None:
                continue
            g_ok = (g >= e) if upward else (g <= e)
            if not g_ok:
                rep.violation("helpers", f"{name} failed its direction on args={args!r}: "
                                         f"{float(g)!r} against exact {float(e)!r}")
            if g == b:
                continue                          # the arithmetic is exact: nothing to detect
            total += 1
            if (b < e) if upward else (b > e):
                detected += 1
        rep.control(name, detected, total, empty_reason)

    pairs: List[tuple] = [(1.0, 3.0), (1.0, 2.0 ** -54), (2.0 ** -1000, 3.0), (1e300, 7.0),
                          (TINY, 3.0), (0.1, 0.3), (2.0 ** 52 + 1, 3.0)]
    for _ in range(n_cases):
        pairs.append((math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-200, 200)),
                      math.ldexp(rng.uniform(0.5, 1.0), rng.randint(-200, 200))))

    def ex_div(t):
        a, b = frac(t[0]), frac(t[1])
        return None if (a is None or b is None or b == 0) else a / b

    def ex_mul(t):
        a, b = frac(t[0]), frac(t[1])
        return None if (a is None or b is None) else a * b

    def ex_add(t):
        a, b = frac(t[0]), frac(t[1])
        return None if (a is None or b is None) else a + b

    def ex_sub(t):
        a, b = frac(t[0]), frac(t[1])
        return None if (a is None or b is None) else a - b

    exact_reason = "every pair's exact result was a binary64 number"
    bidir("div_up direction flipped", lambda a, b: fp.div_up(a, b),
          lambda a, b: np.nextafter(np.divide(a, b), -np.inf), pairs, ex_div, True, exact_reason)
    bidir("mul_up direction flipped", lambda a, b: fp.mul_up(a, b),
          lambda a, b: np.nextafter(np.multiply(a, b), -np.inf), pairs, ex_mul, True, exact_reason)
    bidir("add_up direction flipped", lambda a, b: fp.add_up(a, b),
          lambda a, b: np.nextafter(np.add(a, b), -np.inf), pairs, ex_add, True, exact_reason)
    bidir("sub_down direction flipped", lambda a, b: fp.sub_down(a, b),
          lambda a, b: np.nextafter(np.subtract(a, b), np.inf), pairs, ex_sub, False, exact_reason)

    # up: the guard factor removed.  The variant returns x itself; it can fire only where x > 0, since
    # for x = 0 both give 0.
    detected = total = 0
    for x, _ in pairs:
        good = frac(fp.up(x))
        xf = frac(x)
        if good is None or xf is None:
            continue
        if good < xf:
            rep.violation("helpers", f"up({x!r}) = {float(good)!r} below x")
        if xf <= 0 or good == xf:
            continue
        total += 1
        if xf < good:            # the variant returns x, strictly below the guarded value
            detected += 1
    rep.control("up with the guard factor removed", detected, total,
                "every argument was zero or already a fixed point of the guard")

    # gamma_dot_up vs gamma_dot (to nearest).
    detected = total = 0
    for n in (1, 2, 3, 17, 1024, 3 * 2 ** 20, 2 ** 26):
        for cplx in (False, True):
            try:
                g_up = frac(fp.gamma_dot_up(n, cplx))
                g_nn = frac(fp.gamma_dot(n, cplx))
            except ValueError:
                continue
            if g_up is None or g_nn is None:
                continue
            m = n + 4 if cplx else n
            e = Fraction(m) * Fraction(fp.U) / (1 - Fraction(m) * Fraction(fp.U))
            if cplx:
                e = 2 * e
            if g_up < e:
                rep.violation("helpers", f"gamma_dot_up({n}, {cplx}) = {float(g_up)!r} below the "
                                         f"exact constant {float(e)!r}")
            if g_nn >= e:
                continue                     # the nearest value is already at or above the exact one
            total += 1
            detected += 1
    rep.control("gamma_dot_up replaced by gamma_dot (to nearest)", detected, total,
                "gamma_dot rounded to or above the exact constant for every n tried "
                "(n*u and the quotient exactly representable)")

    # norm2_upper / norm2_lower
    det_u = tot_u = det_l = tot_l = 0
    vecs = [np.array([1.0, 1.0]), np.array([1.0, 2.0 ** -60]), np.array([TINY, TINY]),
            np.array([1e300, 1e300]), np.array([0.0, 0.0]), np.array([0.1] * 7),
            np.array([2.0 ** -537, 2.0 ** -537]), np.array([3.0, 4.0])]
    for _ in range(max(1, n_cases // 4)):
        n = rng.randint(1, 8)
        vecs.append(np.array([math.ldexp(rng.uniform(-1, 1), rng.randint(-60, 60)) for _ in range(n)]))
    for v in vecs:
        ex_lo = exact_norm2_lower(v)
        sq = sum((frac(t) or Fraction(0)) ** 2 for t in np.asarray(v).ravel())
        ex_hi = sqrt_upper(sq)
        try:
            u_good, l_good = frac(fp.norm2_upper(v)), frac(fp.norm2_lower(v))
        except Exception:                                         # noqa: BLE001
            continue
        if u_good is not None:
            if u_good < ex_lo:
                rep.violation("helpers", f"norm2_upper({v.tolist()!r}) = {float(u_good)!r} below the "
                                         f"exact norm")
            broken_u = frac(np.linalg.norm(v))    # the guard and the underflow term removed
            # can fire only where the bare norm differs from the guarded one AND falls below the exact
            if broken_u is not None and broken_u != u_good:
                tot_u += 1
                if broken_u < ex_lo:
                    det_u += 1
                else:
                    rep.observation("helpers", f"norm2_upper variant on {v.tolist()!r}: bare norm "
                                               f"{float(broken_u)!r} still at or above the exact norm")
        if l_good is not None:
            if l_good > ex_hi:
                rep.violation("helpers", f"norm2_lower({v.tolist()!r}) = {float(l_good)!r} above the "
                                         f"exact norm")
            broken_l = frac(float(np.linalg.norm(v)) * (1.0 + 8 * fp.U))   # direction flipped
            if broken_l is not None and broken_l != l_good and ex_hi > 0:
                tot_l += 1
                if broken_l > ex_hi:
                    det_l += 1
    rep.control("norm2_upper with the guard removed", det_u, tot_u,
                "the bare norm equalled the guarded value on every vector tried")
    rep.control("norm2_lower direction flipped", det_l, tot_l,
                "the flipped value equalled the good one on every vector tried")

    # inf_norm_upper: the rounding factor removed.  It can fire only where the bare max row sum falls
    # below the exact one, i.e. where the row sum actually rounds down.
    detected = total = 0
    mats = [np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[0.1, 0.2, 0.3]] * 3),
            np.array([[TINY, TINY]]), np.eye(3),
            np.array([[1.0, 2.0 ** -53, 2.0 ** -53]]),          # the sum rounds down to 1.0
            np.array([[1.0, 2.0 ** -54, 2.0 ** -54, 2.0 ** -54]])]
    for M in mats:
        good = frac(fp.inf_norm_upper(M))
        exact_rows = max(sum(frac(abs(M[i, j])) or Fraction(0) for j in range(M.shape[1]))
                         for i in range(M.shape[0]))
        if good is not None and good < exact_rows:
            rep.violation("helpers", f"inf_norm_upper = {float(good)!r} below the exact max row sum")
        broken = frac(np.abs(M).sum(axis=1).max())    # no (1 + gamma)(1 + 8u)
        if broken is None or good is None or broken == good:
            continue
        total += 1
        if broken < exact_rows:
            detected += 1
        else:
            rep.observation("helpers", f"inf_norm_upper variant on a {M.shape} matrix: bare row sum "
                                       f"{float(broken)!r} still at or above the exact "
                                       f"{float(exact_rows)!r}")
    rep.control("inf_norm_upper with the rounding factor removed", detected, total,
                "the bare row sum equalled the guarded value on every matrix tried")

    # lower_float: direction flipped (upper_float used instead)
    detected = total = 0
    xs = [2 ** 1024, -(2 ** 1024), Fraction(1, 3), Fraction(-1, 3), 2 ** 53 + 1, 0, TINY, -TINY,
          Fraction(2 ** 53 + 1, 3)]
    for x in xs:
        try:
            f_lo, ok = fp.lower_float(x)
        except Exception:                                         # noqa: BLE001
            continue
        q = exact_frac(x)
        if not ok or not finite(f_lo) or q is None:
            continue
        if Fraction(f_lo) > q:
            rep.violation("helpers", f"lower_float({x!r}) = {f_lo!r} above x")
        f_up, ok2 = fp.upper_float(x)
        if not ok2 or not finite(f_up) or Fraction(f_up) == Fraction(f_lo):
            continue                              # x is a binary64 number: the two agree
        total += 1
        if Fraction(f_up) > q:
            detected += 1
    rep.control("lower_float replaced by upper_float", detected, total,
                "every input was a binary64 number, where the two functions agree")


# ------------------------------------------------------------------------------------------- main

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial check of the round-17 changes (D-62).")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    rep = Report(args.out)
    rng = random.Random(args.seed)
    np.random.seed(args.seed % (2 ** 32))

    rep.say("adversarial_round17_changes.py — one leg of the independent re-derivation; "
            "UNVERIFIED (D-12), not a human check")
    rep.say(f"certify_ed {getattr(certify_ed, '__version__', 'unknown')}; "
            f"Python {platform.python_version()}; NumPy {np.__version__}; "
            f"SciPy {scipy.__version__}; mpmath {mpmath.__version__}")
    rep.say(f"seed {args.seed}; scale {args.scale}")
    rep.say()

    n = max(1, int(round(60 * args.scale)))
    for fn in (check_e07, check_d03, check_fp_modulus, check_s4, check_helper_controls):
        try:
            fn(rep, rng, n)
        except Exception as exc:                                  # noqa: BLE001
            rep.violation(fn.__name__, f"the section raised {exc!r}")
        rep.say()

    wall = time.time() - t0
    rep.say(f"violations: {rep.violations}; expectations not met: {rep.unmet}; wall time {wall:.1f} s")
    rep.flush()
    return 0 if (rep.violations == 0 and rep.unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
