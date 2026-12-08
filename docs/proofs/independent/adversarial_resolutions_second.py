"""Adversarial checks for the second resolutions of 2026-12-08 (one leg of the independent re-derivation).

UNVERIFIED (D-12). Not a human check.

Section A -- the corollary of docs/proofs/fp_modulus-up.md, both sentences.
  A1 (row sum): moduli from fp.modulus_up, then the w products and w-1 additions evaluated in binary64 in a random
      order, compared in exact rationals (fractions.Fraction; every binary64 number is a rational) against
      (1 - gamma_w) * sum m_ij m_j - w * 2^-1075, which implies the statement's right-hand side since
      m_ij m_j >= |a_ij| |x_j|.  Probes: zero factors, subnormal products (so that the additive term is reached),
      near-overflow moduli, complex entries.
  A2 (tree): random and adversarial trees of sums and products over non-negative binary64 leaves, with the stated
      hypotheses enforced (finite leaves, no product underflow, no infinite intermediate, d u < 1/2).  Two depth
      notions are measured: d_path, the maximum number of operations on a root-to-leaf path (the statement's d until
      2026-12-08), and d_rec, the recursive count of the corrected statement (max(d1, d2) + 1 at a sum, d1 + d2 + 1 at a
      product).  The exact value E is a Fraction.  Checked: computed >= (1 - gamma_{d_rec}) E, a failure is a
      violation.  The withdrawn constant gamma_{d_path} is the negative control NC-A5 (changed on review request,
      round 17, C F33-7: before, a failure of the withdrawn constant was counted as a violation).
  A3 (finding F-G1): a directed search for leaves near 1 whose square rounds down by close to a full half-ulp
      (kept by rejection in exact rationals), then the balanced tree (a*b)*(c*e) of d_path = 2 but three
      multiplications (d_rec = 3).  Checks (1 - gamma_3) E and prints the exact instances in hexadecimal on which the
      withdrawn bound (1 - gamma_2) E fails (counted by NC-A5).

Section B -- Theorem R of docs/proofs/D-03_ozaki_draft.md, the stored `upper` and `rel_bound`.
  B1: ozaki.ozaki_residual on random and adversarial (H, mu, X) inside (H1)-(H4); the exact residual column
      H x_c - mu_c x_c and its exact squared 2-norm are formed in Fraction arithmetic, and the comparison
      upper[c] >= ||.||_2 is decided by the exact rational test upper[c]^2 >= ||.||_2^2 (upper >= 0), which needs no
      square root and no mpmath.  rel_bound[c] >= upper[c] / ||x_c||_2 likewise, as rel^2 ||x_c||_2^2 >= upper^2.
  B2: ozaki.residual_report passes the same `upper` and `rel_bound` through; compared for identity.
  B3 (the resolved step itself): ozaki.norm2_upper is wrapped for the whole ozaki_residual call, so that the 2k
      values returned for the k residual columns (first) and the k error columns (second) are captured in order,
      and the stored upper[c] is compared against the exact rational sum R_up[c] + E_up[c].  Random pairs are
      almost always exactly summable, so cases are also constructed on purpose by scaling X and the data so that
      the two bounds differ by about 2^51 in magnitude, where fl(R_up + E_up) loses bits; the counted control
      NC-B3 replaces add_up by the plain binary64 sum and must fail on exactly those cases.

Exact: every comparison of a computed binary64 bound against the quantity it must bound is done in
fractions.Fraction, with squares used where a square root would otherwise be needed.  mpmath is used only for
diagnostics, never to decide a violation.

Negative controls: a control is counted only when the script also constructs cases on which the controlled
inequality is tight (A1's all-subnormal rows, A3's directed trees, B3's inexact sums); the remaining controls are
printed as informational with the reason and are not counted.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from fractions import Fraction
from typing import Any, Callable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

try:
    import mpmath  # noqa: E402
except Exception:  # pragma: no cover
    mpmath = None

import certify_ed  # noqa: E402
from certify_ed import fp, ozaki  # noqa: E402

U = Fraction(1, 2 ** 53)
ETA = Fraction(1, 2 ** 1075)
TWO1022 = Fraction(1, 2 ** 1022)

_OUT: List[str] = []


def emit(line: str) -> None:
    print(line)
    _OUT.append(line)


def gamma_exact(n: int) -> Fraction:
    nu = n * U
    if nu >= Fraction(1, 2):
        raise ValueError("gamma undefined")
    return nu / (1 - nu)


class Tally:
    def __init__(self, name: str) -> None:
        self.name = name
        self.checked = 0
        self.obs = 0
        self.viol = 0
        self.self_err = 0
        self.under_test_err = 0

    def line(self) -> str:
        extra = ""
        if self.self_err or self.under_test_err:
            extra = f"; checker exceptions {self.self_err}; code-under-test exceptions {self.under_test_err}"
        return f"{self.name}: checked {self.checked}; observations {self.obs}; violations {self.viol}{extra}"


# --------------------------------------------------------------------------------------------------
# Section A: the corollary of fp_modulus-up.md
# --------------------------------------------------------------------------------------------------

def rand_float(rng: random.Random, lo_exp: int = -40, hi_exp: int = 40) -> float:
    m = rng.getrandbits(52) | (1 << 52)
    return math.ldexp(m * 2.0 ** -52, rng.randint(lo_exp, hi_exp))


def rand_entry(rng: random.Random, kind: str) -> Any:
    s = rng.choice([1.0, -1.0])
    if kind == "real":
        return s * rand_float(rng)
    if kind == "tiny":
        return s * math.ldexp(1.0 + rng.random(), rng.randint(-545, -520))
    if kind == "huge":
        return s * math.ldexp(1.0 + rng.random(), rng.randint(900, 1020))
    return complex(rand_float(rng) * s, rand_float(rng) * rng.choice([1.0, -1.0]))


def check_row_sum(rng: random.Random, tally: Tally, broken: Optional[str] = None) -> Optional[Tuple[str, bool]]:
    w = rng.randint(1, 24)
    kind = rng.choice(["real", "real", "complex", "complex", "tiny", "tiny", "huge"])
    a = [rand_entry(rng, kind) for _ in range(w)]
    x = [rand_entry(rng, kind) for _ in range(w)]
    if rng.random() < 0.15:
        a[rng.randrange(w)] = 0.0
    if rng.random() < 0.15:
        x[rng.randrange(w)] = 0.0
    try:
        mij = [float(fp.modulus_up(np.array(v))) for v in a]
        mj = [float(fp.modulus_up(np.array(v))) for v in x]
    except Exception as exc:
        tally.under_test_err += 1
        emit(f"  [A1] exception in code under test: {exc!r} on w={w} kind={kind}")
        return None
    if not all(math.isfinite(v) for v in mij + mj):
        tally.obs += 1
        return None
    order = list(range(w))
    rng.shuffle(order)
    prods = [mij[t] * mj[t] for t in range(w)]
    acc = prods[order[0]]
    for t in order[1:]:
        acc = acc + prods[t]
    if not math.isfinite(acc):
        tally.obs += 1
        return None
    S = sum((Fraction(mij[t]) * Fraction(mj[t]) for t in range(w)), Fraction(0))
    if w * U >= Fraction(1, 2):
        tally.obs += 1
        return None
    gw = gamma_exact(w)
    extra = Fraction(0) if broken == "no_eta" else w * ETA
    coef = 1 - gw if broken != "gamma_half" else 1 - gw / 2
    ok = Fraction(acc) >= coef * S - extra
    if broken is None:
        tally.checked += 1
        if not ok:
            tally.viol += 1
            emit(f"  [A1] VIOLATION w={w} kind={kind} computed={acc.hex()}")
            emit(f"       m_a={[v.hex() for v in mij]!r}")
            emit(f"       m_x={[v.hex() for v in mj]!r}")
        return None
    return (f"w={w} kind={kind}", not ok)


def tiny_row_case(rng: random.Random, tally: Tally, broken: Optional[str] = None) -> Optional[Tuple[str, bool]]:
    """A row whose every product underflows: the additive term w 2^-1075 is then the only slack of the statement."""
    w = rng.randint(2, 8)
    a = [math.ldexp(1.0 + rng.random(), rng.randint(-544, -538)) for _ in range(w)]
    x = [math.ldexp(1.0 + rng.random(), rng.randint(-544, -538)) for _ in range(w)]
    mij = [float(fp.modulus_up(np.array(v))) for v in a]
    mj = [float(fp.modulus_up(np.array(v))) for v in x]
    prods = [mij[t] * mj[t] for t in range(w)]
    acc = prods[0]
    for t in range(1, w):
        acc = acc + prods[t]
    S = sum((Fraction(mij[t]) * Fraction(mj[t]) for t in range(w)), Fraction(0))
    gw = gamma_exact(w)
    extra = Fraction(0) if broken == "no_eta" else w * ETA
    ok = Fraction(acc) >= (1 - gw) * S - extra
    if broken is None:
        tally.checked += 1
        if not ok:
            tally.viol += 1
            emit(f"  [A1] VIOLATION (all products subnormal) w={w} computed={acc.hex()}")
            emit(f"       m_a={[v.hex() for v in mij]!r}  m_x={[v.hex() for v in mj]!r}")
        return None
    return (f"w={w} subnormal", not ok)


def make_tree(rng: random.Random, depth_budget: int, leaves: List[float]) -> Any:
    if depth_budget <= 0 or rng.random() < 0.3:
        return ("L", leaves[rng.randrange(len(leaves))])
    op = "*" if rng.random() < 0.5 else "+"
    return (op, make_tree(rng, depth_budget - 1, leaves), make_tree(rng, depth_budget - 1, leaves))


def tree_depth_path(t: Any) -> int:
    return 0 if t[0] == "L" else 1 + max(tree_depth_path(t[1]), tree_depth_path(t[2]))


def tree_ops_total(t: Any) -> int:
    return 0 if t[0] == "L" else 1 + tree_ops_total(t[1]) + tree_ops_total(t[2])


def tree_count_rec(t: Any) -> int:
    """The rounding count of the corrected corollary: 0 at a leaf, max + 1 at a sum, d1 + d2 + 1 at a product."""
    if t[0] == "L":
        return 0
    a, b = tree_count_rec(t[1]), tree_count_rec(t[2])
    return max(a, b) + 1 if t[0] == "+" else a + b + 1


def tree_exact(t: Any) -> Fraction:
    if t[0] == "L":
        return Fraction(t[1])
    le, ri = tree_exact(t[1]), tree_exact(t[2])
    return le + ri if t[0] == "+" else le * ri


def tree_fp(t: Any) -> Tuple[float, bool, bool]:
    """(computed value, saw an infinite intermediate, saw an underflowing product)."""
    if t[0] == "L":
        return t[1], not math.isfinite(t[1]), False
    lv, li, lu = tree_fp(t[1])
    rv, ri_, ru = tree_fp(t[2])
    inf_seen, und = li or ri_, lu or ru
    if t[0] == "+":
        v = lv + rv
    else:
        v = lv * rv
        if math.isfinite(lv) and math.isfinite(rv):
            ex = Fraction(lv) * Fraction(rv)
            if ex != 0 and abs(ex) < TWO1022:
                und = True
    if not math.isfinite(v):
        inf_seen = True
    return v, inf_seen, und


def tree_hex(t: Any) -> str:
    if t[0] == "L":
        return t[1].hex()
    return f"({tree_hex(t[1])} {t[0]} {tree_hex(t[2])})"


def check_tree(rng: random.Random, tally: Tally, broken: Optional[str] = None,
               forced: Optional[Any] = None) -> Optional[Tuple[str, bool]]:
    if forced is not None:
        t = forced
    else:
        style = rng.random()
        if style < 0.3:
            leaves = [1.0 + rng.randrange(1, 1 << 26) * 2.0 ** -52 for _ in range(6)]
        elif style < 0.55:
            leaves = [rand_float(rng, -8, 8) for _ in range(6)]
        elif style < 0.7:
            leaves = [0.0] + [rand_float(rng, 400, 500) for _ in range(5)]
        elif style < 0.85:
            leaves = [math.ldexp(1.0, -520) * (1 + rng.random()) for _ in range(6)]
        else:
            leaves = [1.0 + 2.0 ** -26 + 2.0 ** -52] * 6
        t = make_tree(rng, rng.randint(1, 4), leaves)
    d_path, d_tot = tree_depth_path(t), tree_ops_total(t)
    if d_path == 0:
        tally.obs += 1
        return None
    computed, inf_seen, und = tree_fp(t)
    if inf_seen or und or not math.isfinite(computed):
        tally.obs += 1
        return None
    if d_tot * U >= Fraction(1, 2):
        tally.obs += 1
        return None
    E = tree_exact(t)
    d_rec = tree_count_rec(t)
    g_rec = gamma_exact(d_rec)
    if broken == "gamma_half":
        g_rec = g_rec / 2
    elif broken == "path":
        if d_path == d_rec:
            return None                      # the two counts agree: no case for the control
        g_rec = gamma_exact(d_path)
    ok_rec = Fraction(computed) >= (1 - g_rec) * E
    if broken is None:
        tally.checked += 1
        if not ok_rec:
            tally.viol += 1
            emit(f"  [A2] VIOLATION of the corrected constant: d_rec={d_rec} d_path={d_path} computed={computed.hex()}")
            emit(f"       tree={tree_hex(t)}")
        return None
    return (f"d_path={d_path} d_rec={d_rec} d_tot={d_tot}", not ok_rec)


def square_rel_error(a: float) -> Fraction:
    ex = Fraction(a) * Fraction(a)
    return (Fraction(a * a) - ex) / ex


def bad_square_leaves(rng: random.Random, tol: Fraction, tries: int) -> List[float]:
    out: List[float] = []
    thr = -(1 - tol) * U
    for _ in range(tries):
        a = 1.0 + rng.randrange(1, 1 << 52) * 2.0 ** -52
        if square_rel_error(a) <= thr:
            out.append(a)
    return out


def fg1_search(rng: random.Random, tally: Tally, tries: int) -> Tuple[int, List[float]]:
    """Finding F-G1: balanced trees (a*a)*(a*a) with d_path = 2 but three multiplications, from leaves whose
    squares round down maximally.  Returns (violations of the stated bound, the tight leaves found)."""
    leaves = bad_square_leaves(rng, Fraction(1, 64), tries)
    tight: List[float] = []
    viol = 0
    g3 = gamma_exact(3)
    for a in leaves:
        p = a * a
        if square_rel_error(p) > -(1 - Fraction(1, 8)) * U:
            continue
        tight.append(a)
        t = ("*", ("*", ("L", a), ("L", a)), ("*", ("L", a), ("L", a)))
        computed, inf_seen, und = tree_fp(t)
        if inf_seen or und:
            tally.obs += 1
            continue
        E = tree_exact(t)
        tally.checked += 1
        if Fraction(computed) < (1 - g3) * E:
            viol += 1
            tally.viol += 1
            emit("  [A3] VIOLATION of the corrected tree bound with d_rec = 3 (three multiplications):")
            emit(f"       a = b = c = e = {a.hex()}   fl(a*a) = {p.hex()}   fl((a*a)*(a*a)) = {computed.hex()}")
        elif len(tight) <= 3 and Fraction(computed) < (1 - gamma_exact(2)) * E:
            emit(f"  [A3] the withdrawn bound (1 - gamma_2) E fails: a = {a.hex()}, fl((a*a)*(a*a)) = {computed.hex()}")
    return viol, tight


def fg1_control(a: float, kind: str = "half") -> bool:
    """Controls for A3 on a tight tree (a*a)*(a*a): the corrected constant lowered to gamma_3/2 ("half"), or the path
    count of the withdrawn sentence, gamma_2 ("path"); each must fail."""
    t = ("*", ("*", ("L", a), ("L", a)), ("*", ("L", a), ("L", a)))
    computed, _, _ = tree_fp(t)
    g = gamma_exact(3) / 2 if kind == "half" else gamma_exact(2)
    return Fraction(computed) < (1 - g) * tree_exact(t)


# --------------------------------------------------------------------------------------------------
# Section B: Theorem R of D-03
# --------------------------------------------------------------------------------------------------

_CAPTURE: List[float] = []
_REAL_NORM2_UPPER = ozaki.norm2_upper


def _wrapped_norm2_upper(v: np.ndarray) -> float:
    r = _REAL_NORM2_UPPER(v)
    _CAPTURE.append(float(r))
    return r


def rand_herm(rng: random.Random, n: int, cplx: bool, mag: int) -> np.ndarray:
    def e() -> Any:
        r = math.ldexp(rng.random() + 0.5, rng.randint(-mag, mag)) * rng.choice([1.0, -1.0])
        if not cplx:
            return r
        return complex(r, math.ldexp(rng.random() + 0.5, rng.randint(-mag, mag)) * rng.choice([1.0, -1.0]))
    A = np.zeros((n, n), dtype=complex if cplx else float)
    for i in range(n):
        for j in range(i, n):
            v = e()
            if i == j and cplx:
                v = complex(v.real, 0.0)
            A[i, j] = v
            A[j, i] = np.conj(v) if cplx else v
    return A


def rand_case(rng: random.Random, nmax: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n = rng.randint(1, nmax)
    k = rng.randint(1, 2)
    cplx = rng.random() < 0.35
    mag = rng.choice([2, 20, 200, 400])
    H = rand_herm(rng, n, cplx, mag)
    X = np.zeros((n, k), dtype=complex if cplx else float)
    for i in range(n):
        for c in range(k):
            v = math.ldexp(rng.random() + 0.5, rng.randint(-mag, mag)) * rng.choice([1.0, -1.0])
            X[i, c] = complex(v, math.ldexp(rng.random() + 0.5, rng.randint(-mag, mag))) if cplx else v
    mu = np.array([math.ldexp(rng.random() + 0.5, rng.randint(-mag, mag)) for _ in range(k)])
    if rng.random() < 0.2:
        X[rng.randrange(n), rng.randrange(k)] = 0.0
    return H, mu, X, cplx


def skewed_case(rng: random.Random) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A case whose two column norm bounds differ by about 2^51 in magnitude, so that fl(R_up + E_up) loses bits:
    a nearly exact pair (mu, x) makes ||R|| tiny beside the entrywise error bound E, or the reverse."""
    n = rng.randint(2, 4)
    H = rand_herm(rng, n, False, rng.choice([1, 3, 6]))
    ev, V = np.linalg.eigh(H)
    j = rng.randrange(n)
    x = V[:, j].copy()
    x = np.array([float(np.float64(t)) for t in x])
    if rng.random() < 0.5:
        x = x * math.ldexp(1.0, rng.randint(-40, 40))
    mu = np.array([float(np.float64(ev[j]))])
    X = x.reshape(n, 1)
    return H, mu, X


def exact_residual_sq(H: np.ndarray, mu: float, x: np.ndarray) -> Fraction:
    n = H.shape[0]
    tot = Fraction(0)
    for i in range(n):
        re = im = Fraction(0)
        for j in range(n):
            hr, hi = Fraction(H[i, j].real), Fraction(H[i, j].imag)
            xr, xi = Fraction(x[j].real), Fraction(x[j].imag)
            re += hr * xr - hi * xi
            im += hr * xi + hi * xr
        re -= Fraction(mu) * Fraction(x[i].real)
        im -= Fraction(mu) * Fraction(x[i].imag)
        tot += re * re + im * im
    return tot


def exact_norm_sq(x: np.ndarray) -> Fraction:
    return sum((Fraction(v.real) ** 2 + Fraction(v.imag) ** 2 for v in np.asarray(x).ravel().astype(complex)),
               Fraction(0))


def check_ozaki(rng: random.Random, tally: Tally, broken: Optional[str] = None) -> Optional[Tuple[str, bool]]:
    H, mu, X, cplx = rand_case(rng)
    n, k = X.shape
    try:
        r = ozaki.ozaki_residual(H, mu, X)
    except ozaki.NotApplicable:
        tally.obs += 1
        return None
    except Exception as exc:
        tally.under_test_err += 1
        emit(f"  [B1] exception in code under test: {type(exc).__name__}: {exc} (n={n}, k={k}, cplx={cplx})")
        return None
    violated = False
    for c in range(k):
        up_c = float(r.upper[c])
        if not math.isfinite(up_c):
            tally.obs += 1
            continue
        if broken == "minus_2u":
            up_c = up_c * (1.0 - 2 * 2.0 ** -53)
        need = exact_residual_sq(H.astype(complex), float(mu[c]), X[:, c].astype(complex))
        if broken is None:
            tally.checked += 1
        if not (up_c >= 0 and Fraction(up_c) ** 2 >= need):
            violated = True
            if broken is None:
                tally.viol += 1
                emit(f"  [B1] VIOLATION upper[{c}]={up_c.hex()} < ||R_c||; n={n} k={k} cplx={cplx}")
                emit(f"       H={H.tolist()!r}")
                emit(f"       mu={mu.tolist()!r} X={X.tolist()!r}")
        xn2 = exact_norm_sq(X[:, c])
        rel_c = float(r.rel_bound[c])
        if broken == "rel_no_eta":
            rel_c = rel_c - 2 * 2.0 ** -1074
        if math.isfinite(rel_c) and xn2 > 0:
            if broken is None:
                tally.checked += 1
            if not (Fraction(rel_c) ** 2 * xn2 >= Fraction(float(r.upper[c])) ** 2):
                violated = True
                if broken is None:
                    tally.viol += 1
                    emit(f"  [B1] VIOLATION rel_bound[{c}]={rel_c!r}; n={n} k={k}")
        else:
            tally.obs += 1
    if broken is None:
        return None
    return (f"n={n} k={k}", violated)


def captured_residual(H: np.ndarray, mu: np.ndarray, X: np.ndarray) -> Tuple[Any, List[float]]:
    """ozaki_residual with ozaki.norm2_upper wrapped for the whole call (the name ozaki.py actually calls)."""
    _CAPTURE.clear()
    ozaki.norm2_upper = _wrapped_norm2_upper
    try:
        r = ozaki.ozaki_residual(H, mu, X)
    finally:
        ozaki.norm2_upper = _REAL_NORM2_UPPER
    return r, list(_CAPTURE)


def upper_vs_sum(rng: random.Random, tally: Tally, collect: List[Tuple[Any, ...]],
                 broken: Optional[str] = None, forced: Optional[Tuple[Any, ...]] = None,
                 skewed: bool = False) -> Optional[Tuple[str, bool]]:
    """B3: the resolved step.  upper[c] against the exact rational sum of the two captured norm bounds."""
    if forced is not None:
        H, mu, X = forced
    elif skewed:
        H, mu, X = skewed_case(rng)
    else:
        H, mu, X, _ = rand_case(rng, nmax=4)
    k = X.shape[1] if X.ndim > 1 else 1
    try:
        r, caps = captured_residual(H, mu, X)
    except ozaki.NotApplicable:
        tally.obs += 1
        return None
    except Exception as exc:
        tally.under_test_err += 1
        emit(f"  [B3] exception in code under test: {type(exc).__name__}: {exc}")
        return None
    if len(caps) != 2 * k:                  # k calls for the residual columns, then k for the error columns
        tally.obs += 1
        if broken is None and tally.obs <= 2:
            emit(f"  [B3] observation: captured {len(caps)} norm2_upper values for k={k}; shape not as expected")
        return None
    R_ups, E_ups = caps[:k], caps[k:]
    any_tight = False
    violated = False
    for c in range(k):
        a, b = R_ups[c], E_ups[c]
        if not (math.isfinite(a) and math.isfinite(b)):
            tally.obs += 1
            continue
        exact = Fraction(a) + Fraction(b)
        inexact = Fraction(a + b) != exact
        stored = float(r.upper[c]) if broken != "plain_sum" else (a + b)
        if inexact:
            any_tight = True
            if forced is None and broken is None and len(collect) < 64:
                collect.append((np.array(H), np.array(mu), np.array(X)))
        if broken is None:
            tally.checked += 1
        if not (Fraction(stored) >= exact):
            violated = True
            if broken is None:
                tally.viol += 1
                emit(f"  [B3] VIOLATION upper[{c}]={stored.hex()} < R_up + E_up exactly; "
                     f"R_up={a.hex()} E_up={b.hex()}")
    if broken is None:
        return None
    return ("inexact sum" if any_tight else "exact sum", violated and any_tight)


def check_report(rng: random.Random, tally: Tally) -> None:
    H, mu, X, _ = rand_case(rng, nmax=4)
    try:
        r = ozaki.ozaki_residual(H, mu, X)
        rep = ozaki.residual_report(H, mu, X)
    except ozaki.NotApplicable:
        tally.obs += 1
        return
    except Exception as exc:
        tally.under_test_err += 1
        emit(f"  [B2] exception in code under test: {type(exc).__name__}: {exc}")
        return
    tally.checked += 1
    if not (np.array_equal(np.asarray(rep.upper), np.asarray(r.upper))
            and np.array_equal(np.asarray(rep.rel_bound), np.asarray(r.rel_bound))):
        tally.viol += 1
        emit(f"  [B2] VIOLATION report bounds differ: {rep.upper!r} vs {r.upper!r}")


# --------------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------------

def run_control(name: str, runner: Callable[[], Optional[Tuple[str, bool]]], n: int,
                informational: str = "") -> Tuple[int, int, bool]:
    det = 0
    for _ in range(n):
        try:
            res = runner()
        except Exception:
            res = None
        if res is not None and res[1]:
            det += 1
    suffix = f" (informational: {informational})" if informational else ""
    emit(f"  control {name}: detected {det} of {n}{suffix}")
    return det, n, bool(informational)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(args.seed)
    sc = max(args.scale, 0.0)

    emit(f"{os.path.basename(__file__)}  certify_ed {getattr(certify_ed, '__version__', 'unknown')}")
    emit(f"Python {sys.version.split()[0]}  NumPy {np.__version__}  SciPy {scipy.__version__}  "
         f"mpmath {getattr(mpmath, '__version__', 'absent')}")
    emit(f"seed {args.seed}  scale {args.scale}")

    unmet = 0
    emit("Section A: corollary of fp_modulus-up.md")
    tA1 = Tally("  A1 row sum")
    for _ in range(int(6000 * sc)):
        try:
            check_row_sum(rng, tA1)
        except Exception as exc:
            tA1.self_err += 1
            emit(f"  [A1] checker exception: {exc!r}")
    for _ in range(int(1500 * sc)):
        try:
            tiny_row_case(rng, tA1)
        except Exception as exc:
            tA1.self_err += 1
            emit(f"  [A1] checker exception: {exc!r}")
    emit(tA1.line())

    tA2 = Tally("  A2 tree")
    for _ in range(int(12000 * sc)):
        try:
            check_tree(rng, tA2)
        except Exception as exc:
            tA2.self_err += 1
            emit(f"  [A2] checker exception: {exc!r}")
    emit(tA2.line())

    tA3 = Tally("  A3 directed tree search (F-G1)")
    fg1_viol, tight_leaves = fg1_search(rng, tA3, int(400000 * sc))
    emit(tA3.line() + f"; tight balanced trees constructed {len(tight_leaves)}")

    d, m, info = run_control("NC-A1 (w*2^-1075 removed, all products subnormal)",
                             lambda: tiny_row_case(rng, tA1, "no_eta"), max(1, int(200 * sc)))
    if not info and d < m:
        unmet += 1
    run_control("NC-A2 (gamma_w halved)", lambda: check_row_sum(rng, tA1, "gamma_half"), max(1, int(200 * sc)),
                informational="the row sum uses far less than gamma_w of its budget on random data; no tight case "
                              "is constructed for it")
    if tight_leaves:
        d4, m4, info4 = run_control(
            "NC-A4 (corrected tree constant lowered to gamma_3/2, tight balanced trees)",
            lambda: ("tight", fg1_control(tight_leaves[rng.randrange(len(tight_leaves))])),
            max(1, int(200 * sc)))
        if not info4 and d4 < m4:
            unmet += 1
        d5, m5, info5 = run_control(
            "NC-A5 (the withdrawn path count, gamma_2, on tight balanced trees)",
            lambda: ("tight", fg1_control(tight_leaves[rng.randrange(len(tight_leaves))], "path")),
            max(1, int(200 * sc)))
        if not info5 and d5 < m5:
            unmet += 1
        run_control("NC-A5r (the withdrawn path count on the random trees of A2)",
                    lambda: check_tree(rng, tA2, "path"), max(1, int(2000 * sc)),
                    informational="random trees whose two counts differ rarely lose more than gamma_{d_path}")
    else:
        emit("  control NC-A4: detected 0 of 0 (informational: no tight balanced tree was constructed)")

    emit("Section B: Theorem R of D-03_ozaki_draft.md")
    tB1 = Tally("  B1 upper and rel_bound")
    for _ in range(int(900 * sc)):
        try:
            check_ozaki(rng, tB1)
        except Exception as exc:
            tB1.self_err += 1
            emit(f"  [B1] checker exception: {exc!r}")
    emit(tB1.line())

    tB2 = Tally("  B2 residual_report")
    for _ in range(int(120 * sc)):
        try:
            check_report(rng, tB2)
        except Exception as exc:
            tB2.self_err += 1
            emit(f"  [B2] checker exception: {exc!r}")
    emit(tB2.line())

    tB3 = Tally("  B3 upper vs the exact sum of the two norm bounds")
    tight_cases: List[Tuple[Any, ...]] = []
    for i in range(int(1200 * sc)):
        try:
            upper_vs_sum(rng, tB3, tight_cases, skewed=(i % 2 == 0))
        except Exception as exc:
            tB3.self_err += 1
            emit(f"  [B3] checker exception: {exc!r}")
    emit(tB3.line() + f"; inexact-sum cases collected {len(tight_cases)}")

    if tight_cases:
        dB, mB, infoB = run_control(
            "NC-B3 (add_up replaced by the plain sum, on inexact sums)",
            lambda: upper_vs_sum(rng, tB3, tight_cases, "plain_sum",
                                 forced=tight_cases[rng.randrange(len(tight_cases))]),
            max(1, int(120 * sc)))
        if not infoB and dB < mB:
            unmet += 1
    else:
        emit("  control NC-B3: detected 0 of 0 (informational: no inexact sum of the two norm bounds was produced)")
        unmet += 1
    run_control("NC-B2 (upper reduced by 2u)", lambda: check_ozaki(rng, tB1, "minus_2u"), max(1, int(60 * sc)),
                informational="norm2_upper carries (1+gamma_{n+2})(1+8u) of slack over the exact norm; no tight "
                              "case against ||R_c|| exists inside (H1)-(H4)")
    run_control("NC-B4 (rel_bound's 2*ULP_MIN removed)", lambda: check_ozaki(rng, tB1, "rel_no_eta"),
                max(1, int(60 * sc)),
                informational="the (1+4u) factor alone covers the division's rounding outside the subnormal range, "
                              "which these inputs do not reach")

    V = tA1.viol + tA2.viol + tA3.viol + tB1.viol + tB2.viol + tB3.viol
    emit(f"violations: {V}; expectations not met: {unmet}; wall time {time.time() - t0:.1f} s")
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(_OUT) + "\n")
    return 0 if (V == 0 and unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
