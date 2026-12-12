"""Adversarial check of the review-round-17 changes of docs/proofs/E-04_parameter_intervals.md, extended with
the accounting of Lemma 4 added at 6d86436 / 06d6731.

One leg of the independent re-derivation of E-04 (UNVERIFIED (D-12); not a human check). The checks here are
decided in exact rational arithmetic (fractions.Fraction) wherever the quantities are rational; mpmath at 60
digits is used only for the spectral norms ‖M‖₂, which are irrational, and there every comparison carries an
explicit margin so that the decision does not depend on the last digits.

What is checked, per changed part:

(a) Lemma 3′ at a grid point without certified ranks — `_end_unranked` (sweep.py:382–388) and its use at
    sweep.py:449: on a hand-built scan record, every sample interval that `certified_crossing_interval` labels
    '<' or '>' is verified to have both of its tube ends supplied by one grid point (no family switch inside),
    or certified ranks at both grid points around the switch; and for every such interval the exact Lemma 3′
    criterion max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0 is re-evaluated in exact rationals.

(b) The crossing statement — `_unranked_points` (391–398), `crossings_withheld` and `defect_points`
    (sweep.py:473–499): for every 'not separated' run flanked by '<' and '>', the set of grid points of all
    segments meeting the union of the three runs whose ranks are uncertified is recomputed exactly, and a
    crossing is required exactly when that set is empty, a withheld entry exactly when it is not; every grid
    point of the run with a positive defect must appear in `defect_points` with `defect_sum` ≥ d^a + d^b.

(c) Lemma 4 and Bound (ii) — `term_norm_bound` (sweep.py:76–85) and `h1_norm_bound` (88–102): the returned
    float is compared against the exact rational Π_i max(‖o_i‖₁, ‖o_i‖_∞) and against the mpmath value of
    ‖O‖₂ for the assembled Kronecker product, with a margin.

(d) NEW, the accounting of Lemma 4 at 6d86436. Two independent checks:

    (d1) the inequality chain, in exact rationals, for d from 1 to 2^26:
             (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)^3 (1 + 8u) ≥ 1 + 6u   and   1 + 6u ≥ (1 − u)^{-3},
         with γ_n = n u/(1 − n u) and u = 2^-53 as exact Fractions. The left side is checked on a decisive set
         of d (every d ≤ 64, every power of two up to 2^26, every 2^k ± 1, and the endpoints), the expression
         being monotone in d through γ_{d−1} and γ_{d+1}; the script also locates, by exact bisection, the
         largest d for which the chain still holds, and reports it as an observation against the stated 2^26.

    (d2) `term_norm_bound` on strings of up to 12 letters (the regime the old factor (1 + 4u) did not cover)
         against the exact rational Π_i max(‖o_i‖₁, ‖o_i‖_∞) and against Π_i ‖o_i‖₂ at 60 digits, including
         letters whose stored float value is not the exact letter (entries 1 + 2^-52, 1/3, sqrt-like values),
         so that the per-entry u of the hypothesis |o| ≤ |M|/(1 − u) is exercised.

Which segment the code uses at a sample point. `_segment` picks the first k with cps[k] <= c <= cps[k+1], so at
an interior grid point c_q it returns the segment q−1 that *ends* there, and `tube_at` treats that point as the
'right' side, adding the segment's affinity defect (sweep.py:339–340). The exact mirror below is evaluated on an
explicitly given segment so that the Lemma 3′ criterion is formed for the interval's own segment.

Record shape. `tube_at` (sweep.py:337) reads each point's own coupling as `pt[rec["parameter"]]`, so every point
dict built here carries its coupling under that key. Enclosures are drawn from one affine centre per level and
widened consistently with B and the defects; a record whose tubes are mutually inconsistent is outside the
hypotheses of Proposition 1 (`tube_at` refuses it, sweep.py:348–350) and such a refusal is an observation.

Negative controls (deliberately broken variants that the script must detect): the rank condition removed from
`tube_at`/`_unranked_points`; the defect slack removed; the column sums removed from `term_norm_bound`; the
unranked rule applied at the grid point only; and, new with (d), the per-letter margin replaced by the bare
(1 + 4u) of the old docstring (a term_norm_bound whose letters are bounded without `inf_norm_upper`'s slack).
Applicability is decided by replaying the code's own float test per sample interval, not by a proxy; a control
with no applicable case prints 'cannot fire' with its reason and is not counted.

Exit status 0 exactly when there is no violation inside the hypotheses and every counted control is detected on
at least one case where the variant can change the outcome. Writes only the file given by --out; no network.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
import traceback
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import mpmath

import certify_ed
from certify_ed import fp, sweep

MP_DPS = 60
mpmath.mp.dps = MP_DPS

PARAM = "g"                      # the coupling name of every hand-built record
U_EXACT = Fraction(1, 2 ** 53)   # the unit roundoff, exact
D_MAX_CLAIM = 2 ** 26            # the dimension bound the accounting paragraph states

# --------------------------------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------------------------------


class Out:
    def __init__(self, path: Optional[str]) -> None:
        self.fh = open(path, "w", encoding="utf-8", newline="\n") if path else None

    def __call__(self, line: str = "") -> None:
        print(line)
        if self.fh is not None:
            self.fh.write(line + "\n")

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


class Tally:
    def __init__(self) -> None:
        self.checked = 0
        self.observations = 0
        self.violations = 0
        self.messages: List[str] = []

    def ok(self) -> None:
        self.checked += 1

    def observe(self, msg: str) -> None:
        self.checked += 1
        self.observations += 1
        self.messages.append("observation: " + msg)

    def violate(self, msg: str) -> None:
        self.checked += 1
        self.violations += 1
        self.messages.append("VIOLATION: " + msg)


# --------------------------------------------------------------------------------------------------------------
# exact helpers
# --------------------------------------------------------------------------------------------------------------


def F(x: Any) -> Fraction:
    """The exact rational value of a binary64 number (or of an int/Fraction)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    f = float(x)
    if not math.isfinite(f):
        raise ValueError(f"not finite: {f!r}")
    return Fraction(f)


def gamma_exact(n: int) -> Fraction:
    """γ_n = n u/(1 − n u) as an exact Fraction; γ_0 = 0."""
    if n <= 0:
        return Fraction(0)
    nu = Fraction(n) * U_EXACT
    if nu >= Fraction(1, 2):
        raise ValueError(f"gamma_{n} undefined: n*u = {float(nu)}")
    return nu / (1 - nu)


def mp_spectral_norm(M: Sequence[Sequence[Fraction]]) -> mpmath.mpf:
    """‖M‖₂ for an exact rational matrix, via the largest eigenvalue of MᵀM at MP_DPS digits."""
    A = mpmath.matrix([[mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator) for x in row] for row in M])
    G = A.T * A
    ev = mpmath.eigsy(G, eigvals_only=True)
    top = max(ev)
    if top < 0:
        top = mpmath.mpf(0)
    return mpmath.sqrt(top)


def one_norm(M: Sequence[Sequence[Fraction]]) -> Fraction:
    """‖M‖₁ = max column sum of |entries|, exact."""
    if not M or not M[0]:
        return Fraction(0)
    return max(sum(abs(M[r][c]) for r in range(len(M))) for c in range(len(M[0])))


def inf_norm(M: Sequence[Sequence[Fraction]]) -> Fraction:
    """‖M‖_∞ = max row sum of |entries|, exact."""
    if not M:
        return Fraction(0)
    return max((sum(abs(x) for x in row) for row in M), default=Fraction(0))


def kron(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Exact Kronecker product of two rational matrices."""
    out: List[List[Fraction]] = []
    for ra in A:
        for rb in B:
            row: List[Fraction] = []
            for a in ra:
                for b in rb:
                    row.append(a * b)
            out.append(row)
    return out


# --------------------------------------------------------------------------------------------------------------
# (d1) the inequality chain of the accounting paragraph, in exact rationals
# --------------------------------------------------------------------------------------------------------------


def chain_ratio(d: int) -> Fraction:
    """(1 − γ_{d−1})(1 + γ_{d+1})(1 − u)^3 (1 + 8u), exactly: the paragraph's lower bound on the ratio of
    `inf_norm_upper`'s result to the exact largest row sum of its argument, for an argument with d columns."""
    a = gamma_exact(d - 1)
    b = gamma_exact(d + 1)
    return (1 - a) * (1 + b) * (1 - U_EXACT) ** 3 * (1 + 8 * U_EXACT)


def _decisive_dims(d_max: int) -> List[int]:
    """A decisive set of dimensions: every d ≤ 64, every power of two and its neighbours up to d_max, and the
    endpoints. The chain is monotone decreasing in d through γ_{d−1} and γ_{d+1} (both increase with d, and the
    product (1 − γ_{d−1})(1 + γ_{d+1}) = 1 + (γ_{d+1} − γ_{d−1}) − γ_{d−1}γ_{d+1} decreases once the product
    term dominates), so checking the dense head, the dyadic ladder and the endpoint decides the range."""
    dims = set(range(1, min(64, d_max) + 1))
    k = 1
    while 2 ** k <= d_max:
        for delta in (-1, 0, 1):
            v = 2 ** k + delta
            if 1 <= v <= d_max:
                dims.add(v)
        k += 1
    dims.add(d_max)
    dims.add(max(1, d_max - 1))
    return sorted(dims)


def check_accounting_chain(out: Out) -> Tally:
    """(d1): the exact chain (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)^3 (1 + 8u) ≥ 1 + 6u for 1 ≤ d ≤ 2^26, and
    1 + 6u ≥ (1 − u)^{-3}; plus the exact location of the true threshold, reported as an observation."""
    t = Tally()
    target = 1 + 6 * U_EXACT
    # the second inequality of the paragraph, exactly
    t.ok()
    if target < 1 / (1 - U_EXACT) ** 3:
        t.violate(f"1 + 6u < (1 − u)^-3 exactly: {float(target)!r} vs {float(1 / (1 - U_EXACT) ** 3)!r}")
    # the chain, on a decisive set of dimensions
    worst_d, worst_ratio = None, None
    for d in _decisive_dims(D_MAX_CLAIM):
        try:
            t.ok()
            r = chain_ratio(d)
            if worst_ratio is None or r < worst_ratio:
                worst_d, worst_ratio = d, r
            if r < target:
                t.violate(f"chain below 1 + 6u at d = {d}: ratio − 1 = {float(r - 1) / float(U_EXACT)!r} u "
                          f"< 6 u")
        except Exception as exc:
            t.violate(f"exception in chain case d={d}: {exc!r}\n{traceback.format_exc()}")
    if worst_ratio is not None:
        out(f"  worst dimension on the checked set: d = {worst_d}, ratio − 1 = "
            f"{float((worst_ratio - 1) / U_EXACT):.4f} u (claim: >= 6 u)")
    # the true threshold, by exact bisection on the monotone tail
    lo, hi = D_MAX_CLAIM, 1
    try:
        hi = 1
        while chain_ratio(2 * hi) >= target and 2 * hi < 2 ** 40:
            hi *= 2
        lo, hi = hi, 2 * hi
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if chain_ratio(mid) >= target:
                lo = mid
            else:
                hi = mid
        t.observe(f"largest d with the chain >= 1 + 6u is d = {lo} "
                  f"(the paragraph states d <= {D_MAX_CLAIM}; {'inside' if D_MAX_CLAIM <= lo else 'OUTSIDE'})")
        if D_MAX_CLAIM > lo:
            t.violate(f"the stated range d <= {D_MAX_CLAIM} exceeds the true threshold d <= {lo}")
    except Exception as exc:
        t.violate(f"exception locating the threshold: {exc!r}\n{traceback.format_exc()}")
    return t


# --------------------------------------------------------------------------------------------------------------
# hand-built scan records, in the shape the code reads
# --------------------------------------------------------------------------------------------------------------


class Scan:
    """A hand-built scan record in the shape `tube_at` and `certified_crossing_interval` read."""

    def __init__(self, name: str, couplings: List[float], lowers: List[Optional[List[float]]],
                 uppers: List[Optional[List[float]]], ranks: List[bool], defects: List[float],
                 B: float) -> None:
        self.name = name
        cps = [float(c) for c in couplings]
        points: List[Dict[str, Any]] = []
        for c, lo, up_, rk in zip(cps, lowers, uppers, ranks):
            points.append({
                PARAM: float(c),                     # the point's own coupling (sweep.py:337)
                "lower": None if lo is None else [float(x) for x in lo],
                "upper": None if up_ is None else [float(x) for x in up_],
                "rank_certified": bool(rk),
            })
        self.rec: Dict[str, Any] = {
            "parameter": PARAM,
            "couplings": cps,
            "points": points,
            "affinity_defects": [float(d) for d in defects],
            "B": float(B),
            "record_sha256": f"hand:{name}",
        }


def _segment_index(rec: Dict[str, Any], c: float) -> int:
    """The segment index the code's `_segment` assigns to c: the first k with cps[k] <= c <= cps[k+1].

    At an interior grid point c_q this is q−1, the segment that *ends* at c_q; `tube_at` then treats c_q as the
    'right' side and adds that segment's affinity defect (sweep.py:332–340).
    """
    cps = rec["couplings"]
    for q in range(len(cps) - 1):
        if cps[q] <= c <= cps[q + 1]:
            return q
    return len(cps) - 2


def _interval_segment(rec: Dict[str, Any], ci: float, cj: float) -> int:
    """The segment of rec that contains the sample interval [ci, cj] (its interior)."""
    cps = rec["couplings"]
    mid = 0.5 * (ci + cj)
    for q in range(len(cps) - 1):
        if cps[q] <= mid <= cps[q + 1]:
            return q
    return min(max(_segment_index(rec, ci), 0), len(cps) - 2)


def _tube_exact(rec: Dict[str, Any], level: int, c: float,
                seg: Optional[int] = None) -> Tuple[Fraction, Fraction, bool, List[str]]:
    """The exact (rational) tube that Proposition 1 licenses at c on segment `seg`, with the rank flag and the
    sides used. Mirrors tube_at (sweep.py:320–352) with the exact widening and the exact certificate ends."""
    k = _segment_index(rec, c) if seg is None else seg
    B = F(rec["B"])
    d = F(rec["affinity_defects"][k])
    sides = [(side, rec["points"][idx])
             for side, idx in (("left", k), ("right", k + 1))
             if rec["points"][idx]["lower"] is not None and level < len(rec["points"][idx]["lower"])]
    if len(sides) == 2 and not (sides[0][1]["rank_certified"] and sides[1][1]["rank_certified"]):
        sides = sides[:1]
    lo, hi = None, None
    ranked = True
    used: List[str] = []
    for side, pt in sides:
        cp = F(pt[rec["parameter"]])                 # the same key the code reads
        widen = B * abs(F(c) - cp)
        if side == "right":
            widen = widen + d
        lo_s = F(pt["lower"][level]) - widen
        hi_s = F(pt["upper"][level]) + widen
        lo = lo_s if lo is None else max(lo, lo_s)
        hi = hi_s if hi is None else min(hi, hi_s)
        ranked = ranked and bool(pt["rank_certified"])
        used.append(side)
    if lo is None or hi is None:
        raise ValueError("no side")
    return lo, hi, ranked, used


# --------------------------------------------------------------------------------------------------------------
# scan builders
# --------------------------------------------------------------------------------------------------------------


def _consistent_enclosures(couplings: Sequence[float], n_levels: int, B: float, defects: Sequence[float],
                           rng: random.Random) -> Tuple[List[List[float]], List[List[float]]]:
    """Enclosures that no `tube_at` intersection can empty: one affine centre per level, with the centres'
    change over a segment bounded by B·Δ and the widths at least the segment's defect."""
    slopes = [rng.uniform(-1.0, 1.0) for _ in range(n_levels)]
    gaps = [rng.uniform(0.5, 2.0) for _ in range(n_levels)]
    c0 = float(couplings[0])
    span = max(1e-300, abs(float(couplings[-1]) - c0))
    cap = float(B) * span
    lowers: List[List[float]] = []
    uppers: List[List[float]] = []
    dmax = max([float(d) for d in defects], default=0.0)
    for c in couplings:
        lo: List[float] = []
        up_: List[float] = []
        base = -5.0
        for lv in range(n_levels):
            base += gaps[lv]
            amp = min(abs(slopes[lv]), 1.0) * cap
            centre = base + (amp * (float(c) - c0) / span if span > 0 else 0.0)
            w = max(dmax, abs(centre) * 1e-12, 1e-12) * rng.choice([1.0, 2.0, 10.0])
            lo.append(centre - w)
            up_.append(centre + w)
        lowers.append(lo)
        uppers.append(up_)
    return lowers, uppers


def build_scan_family(rng: random.Random, n_grid: int, rank_mode: str, defect_mode: str,
                      n_levels: int = 2, name: str = "s") -> Scan:
    """A scan with hand-chosen rank flags and defects, and enclosures consistent with B and the defects."""
    base = rng.choice([1.0, 0.5, 2.0, 1e-3, 1e3])
    couplings = [round(base * i, 12) for i in range(n_grid)]
    couplings = sorted(set(couplings))
    while len(couplings) < n_grid:
        couplings.append(couplings[-1] + base)
    if rank_mode == "all":
        ranks = [True] * len(couplings)
    elif rank_mode == "none":
        ranks = [False] * len(couplings)
    elif rank_mode == "inner":
        ranks = [i in (0, len(couplings) - 1) for i in range(len(couplings))]
    else:
        ranks = [rng.random() < 0.5 for _ in couplings]
        if all(ranks):
            ranks[rng.randrange(len(ranks))] = False
        if not any(ranks):
            ranks[rng.randrange(len(ranks))] = True
    n_seg = len(couplings) - 1
    if defect_mode == "zero":
        defects = [0.0] * n_seg
    elif defect_mode == "pos":
        defects = [rng.choice([1e-14, 1e-8, 1e-3, 0.25]) for _ in range(n_seg)]
    else:
        defects = [rng.choice([0.0, 0.0, 1e-9, 1e-2]) for _ in range(n_seg)]
    B = rng.choice([0.0, 1e-9, 0.1, 1.0, 7.5])
    lowers, uppers = _consistent_enclosures(couplings, n_levels, B, defects, rng)
    return Scan(name, couplings, lowers, uppers, ranks, defects, B)


def build_scan_extreme(kind: str, name: str = "x") -> Scan:
    """Edge-case scans: subnormal widths, near-overflow ends, ties, degenerate grids, zero B."""
    tiny = 5e-324
    if kind == "subnormal":
        return Scan(name, [0.0, 1.0, 2.0],
                    [[-1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]],
                    [[-1.0 + tiny, tiny], [-1.0 + tiny, tiny], [-1.0 + tiny, tiny]],
                    [True, True, True], [tiny, 0.0], tiny)
    if kind == "huge":
        big = 1e300
        return Scan(name, [0.0, 1.0, 2.0],
                    [[-big, -0.5 * big], [-big, -0.5 * big], [-big, -0.5 * big]],
                    [[-0.9 * big, -0.4 * big], [-0.9 * big, -0.4 * big], [-0.9 * big, -0.4 * big]],
                    [True, True, True], [0.0, 0.0], 1e3)
    if kind == "tie":
        return Scan(name, [0.0, 1.0, 2.0],
                    [[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]],
                    [[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]],
                    [True, True, True], [0.0, 0.0], 0.0)
    if kind == "zeroB":
        return Scan(name, [0.0, 0.5, 1.0],
                    [[-2.0, -1.0], [-2.0, -1.0], [-2.0, -1.0]],
                    [[-1.9, -0.9], [-1.9, -0.9], [-1.9, -0.9]],
                    [True, True, True], [0.0, 0.0], 0.0)
    if kind == "two_point":
        return Scan(name, [0.0, 1.0],
                    [[-1.0, 0.0]] * 2, [[-0.9, 0.1]] * 2, [True, True], [0.0], 0.5)
    if kind == "missing_level":
        return Scan(name, [0.0, 1.0, 2.0],
                    [[-1.0, 0.0], None, [-1.0, 0.0]],
                    [[-0.9, 0.1], None, [-0.9, 0.1]],
                    [True, False, True], [0.0, 0.0], 0.5)
    raise ValueError(kind)


def build_crossing_pair(rng: random.Random, rank_mode: str, defect_mode: str,
                        want_cross: bool = True) -> Tuple[Scan, Scan]:
    """Two scans certified apart on the left, apart the other way on the right, not separated in between."""
    cps = [0.0, 1.0, 2.0, 3.0]
    n_seg = len(cps) - 1
    if defect_mode == "zero":
        da = db = [0.0] * n_seg
    elif defect_mode == "pos":
        da = [1e-6] * n_seg
        db = [0.0] * n_seg
    else:
        da = [0.0, 1e-4, 0.0]
        db = [0.0, 0.0, 1e-5]
    B = 1.0
    w = max(max(da), max(db), 1e-9) * 10.0
    lo_a, up_a, lo_b, up_b = [], [], [], []
    for c in cps:
        va = -1.0 + 0.9 * c if want_cross else -1.0
        vb = 2.0 - 0.9 * c if want_cross else 2.0
        lo_a.append([va - w])
        up_a.append([va + w])
        lo_b.append([vb - w])
        up_b.append([vb + w])
    if rank_mode == "all":
        ra = rb = [True] * len(cps)
    elif rank_mode == "none":
        ra = rb = [False] * len(cps)
    elif rank_mode == "a_inner":
        ra = [True, False, True, True]
        rb = [True] * len(cps)
    elif rank_mode == "b_mid":
        ra = [True] * len(cps)
        rb = [True, True, False, True]
    else:
        ra = [rng.random() < 0.6 for _ in cps]
        rb = [rng.random() < 0.6 for _ in cps]
    return (Scan("A", cps, lo_a, up_a, ra, da, B), Scan("B", cps, lo_b, up_b, rb, db, B))


def _margin_target_tubes(centre_a: float, centre_b: float, half: float) -> Tuple[List[float], List[float]]:
    """Enclosures [centre - half, centre + half] for one level of each of two scans."""
    return ([centre_a - half, centre_a + half], [centre_b - half, centre_b + half])


def build_defect_knife_edge_pair(spp: int, defect: float = 1e-3,
                                 name: str = "dk") -> Tuple[Scan, Scan]:
    """A pair on which the defect term alone decides the label of the interval ending at an interior grid point:
    the margin there is set to -(B·D + defect/2), so '<' holds without the defect and fails with it."""
    cps = [0.0, 1.0, 2.0]
    B = 1.0
    D = 1.0 / float(spp)
    half = 1e-9
    gap_at_grid = B * D + 0.5 * defect + 2.0 * half
    gap_far = B * D + 4.0 * defect + 2.0 * half
    lo_a, up_a, lo_b, up_b = [], [], [], []
    for c in cps:
        gap = gap_at_grid if c == 1.0 else gap_far
        ca = -gap / 2.0
        cb = gap / 2.0
        (la, _ua), (_lb, ub) = _margin_target_tubes(ca, cb, half), _margin_target_tubes(ca, cb, half)
        lo_a.append([la[0]])
        up_a.append([la[1]])
        lo_b.append([ub[0]])
        up_b.append([ub[1]])
    ranks = [True, True, True]
    return (Scan(f"A-{name}", cps, lo_a, up_a, ranks, [float(defect), 0.0], B),
            Scan(f"B-{name}", cps, lo_b, up_b, ranks, [0.0, 0.0], B))


def build_unranked_knife_edge_pair(spp: int, name: str = "uk") -> Tuple[Scan, Scan]:
    """A pair on which the true unranked rule and the grid-point-only variant disagree: the interior grid point
    c = 2 is rank-certified while its left neighbour c = 1 is not, and the bracket at c = 2 is clear."""
    cps = [0.0, 1.0, 2.0, 3.0]
    B = 1.0
    D = 1.0 / float(spp)
    half = 1e-9
    clear = B * D + 1.0
    tight = B * D + 1e-7
    lo_a, up_a, lo_b, up_b = [], [], [], []
    for c in cps:
        gap = clear if c >= 2.0 else tight
        ca, cb = -gap / 2.0, gap / 2.0
        lo_a.append([ca - half])
        up_a.append([ca + half])
        lo_b.append([cb - half])
        up_b.append([cb + half])
    ra = [True, False, True, True]
    rb = [True, True, True, True]
    return (Scan(f"A-{name}", cps, lo_a, up_a, ra, [0.0, 0.0, 0.0], B),
            Scan(f"B-{name}", cps, lo_b, up_b, rb, [0.0, 0.0, 0.0], B))


# --------------------------------------------------------------------------------------------------------------
# custom local spaces for Lemma 4 / term_norm_bound
# --------------------------------------------------------------------------------------------------------------


class _Local:
    """A minimal local space: .matrix(letter) returns a float ndarray."""

    def __init__(self, letters: Dict[str, List[List[float]]]) -> None:
        self._letters = {k: np.array(v, dtype=np.float64) for k, v in letters.items()}

    def matrix(self, letter: str) -> np.ndarray:
        return self._letters[letter]


class _Term:
    def __init__(self, op: str, couplings: Sequence[Tuple[complex, Any]]) -> None:
        self.op = op
        self.couplings = list(couplings)


class _Spec:
    def __init__(self, local: _Local, terms: Sequence[_Term]) -> None:
        self.local = local
        self.terms = list(terms)


def letter_catalogue() -> Dict[str, List[List[Fraction]]]:
    """Exact rational letters: Hermitian, non-Hermitian, unequal 1- and ∞-norms, and letters whose stored float
    differs from the exact value (the per-entry u of the accounting's hypothesis)."""
    f = Fraction
    cat: Dict[str, List[List[Fraction]]] = {
        "I": [[f(1), f(0)], [f(0), f(1)]],
        "x": [[f(0), f(1)], [f(1), f(0)]],
        "z": [[f(1), f(0)], [f(0), f(-1)]],
        "p": [[f(0), f(1)], [f(0), f(0)]],                 # raising: ‖·‖₁ = ‖·‖_∞ = 1
        "w": [[f(1), f(0)], [f(1), f(0)]],                 # ‖·‖_∞ = 1 < √2 = ‖·‖₂ ≤ 2 = max(‖·‖₁, ‖·‖_∞)
        "W": [[f(1), f(1)], [f(0), f(0)]],                 # its transpose
        "b": [[f(3), f(0)], [f(4), f(0)]],                 # ‖·‖_∞ = 4, ‖·‖₁ = 7, ‖·‖₂ = 5
        "n": [[f(0), f(0)], [f(0), f(1)]],
        "s": [[f(0), f(0), f(0)], [f(1), f(0), f(0)], [f(0), f(2), f(0)]],   # 3×3 shift, ‖·‖₂ = 2
        "h": [[f(2), f(1)], [f(1), f(2)]],                 # Hermitian, ‖·‖₂ = 3
    }
    # letters whose float value is not the exact value: the stored matrix is what the code sees
    eps = Fraction(1, 2 ** 52)
    cat["e"] = [[1 + eps, f(0)], [f(0), 1 + eps]]          # 1 + 2^-52, exactly representable
    cat["t"] = [[F(float(Fraction(1, 3))), f(0)], [f(0), F(float(Fraction(1, 3)))]]
    cat["q"] = [[F(float(math.sqrt(2.0))), f(0)], [f(0), F(float(math.sqrt(0.5)))]]
    return cat


def _as_float_matrix(M: Sequence[Sequence[Fraction]]) -> List[List[float]]:
    return [[float(x) for x in row] for row in M]


# --------------------------------------------------------------------------------------------------------------
# (c) and (d2) Lemma 4 / Bound (ii)
# --------------------------------------------------------------------------------------------------------------


def _check_one_string(op: str, cat: Dict[str, List[List[Fraction]]], local: _Local, t: Tally,
                      broken: Optional[str], with_spectral: bool) -> None:
    """One `term_norm_bound` case: the returned float against the exact Π max(‖o‖₁, ‖o‖_∞), and (optionally)
    against Π ‖o‖₂ at MP_DPS digits with a margin."""
    mats = [cat[ch] for ch in op]
    spec = _Spec(local, [_Term(op, [(1.0, None)])])
    if broken == "no_column_sums":
        got = _term_norm_bound_no_columns(spec, op)
    elif broken == "flat_4u":
        got = _term_norm_bound_flat_4u(spec, op)
    else:
        got = sweep.term_norm_bound(spec, op)
    exact_prod = Fraction(1)
    for M in mats:
        exact_prod *= max(one_norm(M), inf_norm(M))
    t.ok()
    if not math.isfinite(got):
        t.observe(f"term_norm_bound not finite for op={op!r} (m={len(op)}): {got!r}")
        return
    if F(got) < exact_prod:
        t.violate(f"term_norm_bound({op!r}, m={len(op)}) = {got!r} < exact Π max(‖o‖₁, ‖o‖_∞) = "
                  f"{float(exact_prod)!r}")
        return
    if with_spectral:
        prod2 = mpmath.mpf(1)
        for M in mats:
            prod2 *= mp_spectral_norm(M)
        margin = mpmath.mpf(10) ** (-(MP_DPS - 12))
        if mpmath.mpf(got) < prod2 * (1 - margin):
            t.violate(f"term_norm_bound({op!r}, m={len(op)}) = {got!r} < Π ‖o_i‖₂ = {mpmath.nstr(prod2, 20)}")


def check_lemma4(rng: random.Random, n_cases: int, broken: Optional[str] = None) -> Tally:
    """term_norm_bound ≥ Π_i max(‖o_i‖₁, ‖o_i‖_∞) ≥ Π_i ‖o_i‖₂ ≥ ‖O‖₂, with the assembled Kronecker product
    checked for short strings (where the product is small enough to diagonalise)."""
    t = Tally()
    cat = letter_catalogue()
    keys = sorted(cat)
    local = _Local({ch: _as_float_matrix(cat[ch]) for ch in cat})
    for _ in range(n_cases):
        op = ""
        try:
            op = "".join(rng.choice(keys) for _ in range(rng.randint(1, 4)))
            mats = [cat[ch] for ch in op]
            spec = _Spec(local, [_Term(op, [(1.0, None)])])
            if broken == "no_column_sums":
                got = _term_norm_bound_no_columns(spec, op)
            elif broken == "flat_4u":
                got = _term_norm_bound_flat_4u(spec, op)
            else:
                got = sweep.term_norm_bound(spec, op)
            exact_prod = Fraction(1)
            for M in mats:
                exact_prod *= max(one_norm(M), inf_norm(M))
            t.ok()
            if not math.isfinite(got):
                t.observe(f"term_norm_bound not finite for op={op!r}: {got!r}")
                continue
            if F(got) < exact_prod:
                t.violate(f"term_norm_bound({op!r}) = {got!r} < exact Π max(‖o‖₁, ‖o‖_∞) = "
                          f"{float(exact_prod)!r} (exact {exact_prod})")
                continue
            K = mats[0]
            for M in mats[1:]:
                K = kron(K, M)
            s2 = mp_spectral_norm(K)
            margin = mpmath.mpf(10) ** (-(MP_DPS - 12))
            if mpmath.mpf(got) < s2 * (1 - margin):
                t.violate(f"term_norm_bound({op!r}) = {got!r} < ‖O‖₂ = {mpmath.nstr(s2, 20)}")
        except Exception as exc:
            t.violate(f"exception in lemma4 case op={op!r}: {exc!r}\n{traceback.format_exc()}")
    return t


def check_long_strings(rng: random.Random, n_cases: int, broken: Optional[str] = None) -> Tally:
    """(d2): `term_norm_bound` on strings of 1 to 12 letters — the regime the old (1 + 4u) did not cover —
    against the exact rational Π max(‖o‖₁, ‖o‖_∞) and against Π ‖o_i‖₂ at MP_DPS digits.

    The assembled Kronecker product of 12 two-dimensional letters has 4096 rows, which is not diagonalised
    here; Π_i ‖o_i‖₂ = ‖O‖₂ exactly (the spectral norm is multiplicative over the Kronecker product), so the
    per-letter product at 60 digits decides the same inequality.
    """
    t = Tally()
    cat = letter_catalogue()
    keys = sorted(cat)
    local = _Local({ch: _as_float_matrix(cat[ch]) for ch in cat})
    # every length from 1 to 12, with a worst-case string of the letter whose stored value exceeds 1
    for m in range(1, 13):
        for op in ("e" * m, "w" * m, "b" * m, "q" * m):
            try:
                _check_one_string(op, cat, local, t, broken, with_spectral=True)
            except Exception as exc:
                t.violate(f"exception in long-string case op={op!r}: {exc!r}\n{traceback.format_exc()}")
    for _ in range(n_cases):
        op = ""
        try:
            op = "".join(rng.choice(keys) for _ in range(rng.randint(5, 12)))
            _check_one_string(op, cat, local, t, broken, with_spectral=True)
        except Exception as exc:
            t.violate(f"exception in long-string case op={op!r}: {exc!r}\n{traceback.format_exc()}")
    return t


def _term_norm_bound_no_columns(spec: Any, op: str) -> float:
    """NEGATIVE CONTROL: term_norm_bound with the column sums removed (the pre-round-17 Π ‖o‖_∞)."""
    bnd = 1.0
    for letter in op:
        M = fp.modulus_up(spec.local.matrix(letter))
        bnd *= fp.inf_norm_upper(M)
    return float(fp.up(bnd * (1 + 4 * fp.U)))


def _term_norm_bound_flat_4u(spec: Any, op: str) -> float:
    """NEGATIVE CONTROL for the new accounting: the per-letter slack of `inf_norm_upper` removed, the whole
    coverage left to the single factor (1 + 4u) of the old docstring.

    Each letter's norm is taken as the *exact* largest row/column sum of the stored matrix (no rounding up, no
    guard), so the only allowance in the result is the final (1 + 4u) and `up`. The accounting at 6d86436 says
    this is not enough once the per-entry u of the letters and the m − 1 products must also be covered.
    """
    bnd = 1.0
    for letter in op:
        M = np.abs(np.asarray(spec.local.matrix(letter), dtype=np.float64))
        row = float(M.sum(axis=1).max()) if M.size else 0.0
        col = float(M.sum(axis=0).max()) if M.size else 0.0
        bnd *= max(row, col) * (1.0 - 2.0 ** -53) ** 3     # the deficit the per-letter margin would have paid
    return float(fp.up(bnd * (1 + 4 * fp.U)))


def check_bound_ii(rng: random.Random, n_cases: int) -> Tally:
    """h1_norm_bound's triangle branch ≥ Σ_t |b_t| Π max(‖o‖₁, ‖o‖_∞), exactly."""
    t = Tally()
    cat = letter_catalogue()
    keys = sorted(cat)
    local = _Local({ch: _as_float_matrix(cat[ch]) for ch in cat})
    for _ in range(n_cases):
        try:
            n_terms = rng.randint(1, 4)
            terms = []
            exact_total = Fraction(0)
            for _ in range(n_terms):
                op = "".join(rng.choice(keys) for _ in range(rng.randint(1, 8)))
                coef = rng.choice([1.0, -1.0, 0.5, 3.25, 1e-8, 1e8, 0.0])
                terms.append(_Term(op, [(coef, None)]))
                prod = Fraction(1)
                for ch in op:
                    prod *= max(one_norm(cat[ch]), inf_norm(cat[ch]))
                exact_total += abs(F(coef)) * prod
            spec = _Spec(local, terms)
            B, which = sweep.h1_norm_bound(spec)
            t.ok()
            if not math.isfinite(B):
                t.observe(f"h1_norm_bound not finite ({which}): {B!r}")
                continue
            if F(B) < exact_total:
                t.violate(f"h1_norm_bound triangle = {B!r} < exact Σ|b_t|Π max(‖o‖₁,‖o‖_∞) = {float(exact_total)!r}")
            if which != "triangle inequality over the terms":
                t.observe(f"unexpected source without a built matrix: {which!r}")
        except Exception as exc:
            t.violate(f"exception in bound (ii) case: {exc!r}\n{traceback.format_exc()}")
    return t


# --------------------------------------------------------------------------------------------------------------
# (a) Lemma 3′ at a grid point without certified ranks
# --------------------------------------------------------------------------------------------------------------


def _exact_criterion_ok(rec_a: Dict[str, Any], la: int, rec_b: Dict[str, Any], lb: int,
                        ci: float, cj: float, B: Fraction, relation: str,
                        use_defects: bool = True) -> bool:
    """The exact Lemma 3′ criterion for the sample interval [ci, cj], with both ends on the interval's own
    segment and the end defects of the scans with a grid point at cj (sweep.py:454–456)."""
    ka = _interval_segment(rec_a, ci, cj)
    kb = _interval_segment(rec_b, ci, cj)
    lo_ai, hi_ai, _, _ = _tube_exact(rec_a, la, ci, seg=ka)
    lo_aj, hi_aj, _, _ = _tube_exact(rec_a, la, cj, seg=ka)
    lo_bi, hi_bi, _, _ = _tube_exact(rec_b, lb, ci, seg=kb)
    lo_bj, hi_bj, _, _ = _tube_exact(rec_b, lb, cj, seg=kb)
    if relation == "<":
        mi, mj = hi_ai - lo_bi, hi_aj - lo_bj
    else:
        mi, mj = hi_bi - lo_ai, hi_bj - lo_aj
    D = F(cj) - F(ci)
    slack = B * D
    if use_defects:
        slack += F(sweep._end_defect(rec_a, cj)) + F(sweep._end_defect(rec_b, cj))
    return max(mi, mj) + slack < 0


def _ends_from_one_point(rec: Dict[str, Any], level: int, ci: float, cj: float, seg: int) -> bool:
    """True when `tube_at`, on the interval's own segment, uses a single grid point at both ends."""
    try:
        _, _, _, used_i = _tube_exact(rec, level, ci, seg=seg)
        _, _, _, used_j = _tube_exact(rec, level, cj, seg=seg)
    except ValueError:
        return False
    if len(used_i) != 1 or len(used_j) != 1:
        return False
    return used_i[0] == used_j[0]


def _segment_ranked(rec: Dict[str, Any], seg: int) -> bool:
    """True when both grid points of segment `seg` are rank-certified."""
    return bool(rec["points"][seg]["rank_certified"] and rec["points"][seg + 1]["rank_certified"])


def check_lemma3p(scans: List[Tuple[Scan, int, Scan, int]], spp: int,
                  broken: Optional[str] = None) -> Tally:
    """Every '<'/'>' run must satisfy the exact criterion on each of its sample intervals, with the no-switch /
    certified-rank condition of (a) holding there."""
    t = Tally()
    for sa, la, sb, lb in scans:
        try:
            res = _run_crossing(sa.rec, la, sb.rec, lb, spp, broken)
            if res is None:
                t.observe(f"scans {sa.name}/{sb.name} do not overlap")
                continue
            if isinstance(res, str):
                t.observe(f"scans {sa.name}/{sb.name}: record outside the hypotheses, refused by tube_at ({res})")
                continue
            B = max(F(sa.rec["B"]), F(sb.rec["B"]))
            cs = _sample_points(sa.rec, sb.rec, spp)
            labels = _labels_of(res, cs)
            for i, lab in enumerate(labels):
                if lab == "not separated":
                    t.ok()
                    continue
                ci, cj = cs[i], cs[i + 1]
                t.ok()
                sw_a = sweep._end_unranked(sa.rec, cj)
                sw_b = sweep._end_unranked(sb.rec, cj)
                if sw_a or sw_b:
                    t.violate(f"{sa.name}/{sb.name}: interval [{ci!r}, {cj!r}] labelled {lab!r} although a "
                              f"switch without certified ranks ends it (a: {sw_a}, b: {sw_b})")
                    continue
                if not _exact_criterion_ok(sa.rec, la, sb.rec, lb, ci, cj, B, lab):
                    t.violate(f"{sa.name}/{sb.name}: interval [{ci!r}, {cj!r}] labelled {lab!r} but the exact "
                              f"criterion max(m, m) + B·D + d^a + d^b < 0 fails")
                    continue
                for sc, lv in ((sa, la), (sb, lb)):
                    seg = _interval_segment(sc.rec, ci, cj)
                    if not (_ends_from_one_point(sc.rec, lv, ci, cj, seg) or _segment_ranked(sc.rec, seg)):
                        t.violate(f"{sc.name}: interval [{ci!r}, {cj!r}] labelled {lab!r} with neither one grid "
                                  f"point at both ends nor certified ranks at both grid points of segment {seg}")
        except Exception as exc:
            t.violate(f"exception in lemma3' case {sa.name}/{sb.name}: {exc!r}\n{traceback.format_exc()}")
    return t


# --------------------------------------------------------------------------------------------------------------
# (b) crossing statement
# --------------------------------------------------------------------------------------------------------------


def _unranked_points_exact(rec: Dict[str, Any], x0: float, x1: float) -> List[float]:
    """Independent re-implementation of _unranked_points, from the statement's wording."""
    cps, pts = rec["couplings"], rec["points"]
    out = set()
    for k in range(len(cps) - 1):
        if cps[k] <= x1 and cps[k + 1] >= x0:
            for q in (k, k + 1):
                if not pts[q]["rank_certified"]:
                    out.add(float(cps[q]))
    return sorted(out)


def check_crossings(pairs: List[Tuple[Scan, int, Scan, int]], spp: int,
                    broken: Optional[str] = None) -> Tally:
    """A crossing interval exactly when every grid point used by the run and its two flanks is rank-certified;
    otherwise a withheld entry; defect_points complete with defect_sum ≥ d^a + d^b exactly."""
    t = Tally()
    for sa, la, sb, lb in pairs:
        try:
            res = _run_crossing(sa.rec, la, sb.rec, lb, spp, broken)
            if res is None:
                t.observe(f"pair {sa.name}/{sb.name} does not overlap")
                continue
            if isinstance(res, str):
                t.observe(f"pair {sa.name}/{sb.name}: record outside the hypotheses, refused by tube_at ({res})")
                continue
            runs = res["runs"]
            crossings = res["crossing_intervals"]
            withheld = res["crossings_withheld"]
            cross_iv = {(c["interval"][0], c["interval"][1]) for c in crossings}
            with_iv = {(w["interval"][0], w["interval"][1]) for w in withheld}
            for j, r in enumerate(runs):
                if r["relation"] != "not separated" or not (0 < j < len(runs) - 1):
                    continue
                left, right = runs[j - 1]["relation"], runs[j + 1]["relation"]
                if {left, right} != {"<", ">"}:
                    continue
                t.ok()
                x0, x1 = runs[j - 1]["interval"][0], runs[j + 1]["interval"][1]
                ua = _unranked_points_exact(sa.rec, x0, x1)
                ub = _unranked_points_exact(sb.rec, x0, x1)
                key = (r["interval"][0], r["interval"][1])
                if ua or ub:
                    if key in cross_iv:
                        t.violate(f"{sa.name}/{sb.name}: crossing interval given for {key} although ranks are "
                                  f"uncertified at {ua} (A) / {ub} (B)")
                    if key not in with_iv:
                        t.violate(f"{sa.name}/{sb.name}: run {key} neither a crossing nor withheld although "
                                  f"ranks are uncertified at {ua} (A) / {ub} (B)")
                else:
                    if key not in cross_iv:
                        t.violate(f"{sa.name}/{sb.name}: no crossing interval for {key} although every grid "
                                  f"point of the run and its flanks is rank-certified")
                    if key in with_iv:
                        t.violate(f"{sa.name}/{sb.name}: run {key} withheld although every grid point is "
                                  f"rank-certified")
            grid = sorted({float(x) for x in sa.rec["couplings"] + sb.rec["couplings"]})
            for c in crossings:
                a_, b_ = c["interval"]
                got = {d["coupling"]: d for d in c.get("defect_points", [])}
                want = []
                for g in grid:
                    if a_ <= g <= b_:
                        da = F(sweep._end_defect(sa.rec, g))
                        db = F(sweep._end_defect(sb.rec, g))
                        if da > 0 or db > 0:
                            want.append((g, da + db))
                for g, s in want:
                    t.ok()
                    if g not in got:
                        t.violate(f"{sa.name}/{sb.name}: grid point {g!r} with positive defect missing from "
                                  f"defect_points of the crossing [{a_!r}, {b_!r}]")
                    elif F(got[g]["defect_sum"]) < s:
                        t.violate(f"{sa.name}/{sb.name}: defect_sum {got[g]['defect_sum']!r} at {g!r} below the "
                                  f"exact d^a + d^b = {float(s)!r}")
                for g in got:
                    if not any(g == w for w, _ in want):
                        t.observe(f"{sa.name}/{sb.name}: defect_points lists {g!r} with no positive defect")
            st = res.get("statement", "")
            for _w in withheld:
                t.ok()
                if "no crossing interval" not in st:
                    t.violate(f"{sa.name}/{sb.name}: a run is withheld but the statement does not say so: {st!r}")
                    break
        except Exception as exc:
            t.violate(f"exception in crossing case {sa.name}/{sb.name}: {exc!r}\n{traceback.format_exc()}")
    return t


# --------------------------------------------------------------------------------------------------------------
# running the code, with the negative controls patched in
# --------------------------------------------------------------------------------------------------------------


def _sample_points(rec_a: Dict[str, Any], rec_b: Dict[str, Any], spp: int) -> List[float]:
    """The sample grid certified_crossing_interval builds (sweep.py:422–430)."""
    lo_c = max(rec_a["couplings"][0], rec_b["couplings"][0])
    hi_c = min(rec_a["couplings"][-1], rec_b["couplings"][-1])
    grid = sorted({float(x) for x in rec_a["couplings"] + rec_b["couplings"] if lo_c <= x <= hi_c} | {lo_c, hi_c})
    cs: List[float] = []
    for a, b in zip(grid, grid[1:]):
        cs += [float(x) for x in np.linspace(a, b, spp + 1)[:-1]]
    cs.append(float(grid[-1]))
    return cs


def _labels_of(res: Dict[str, Any], cs: List[float]) -> List[str]:
    """The per-sample-interval labels, reconstructed from the runs."""
    labels = ["not separated"] * (len(cs) - 1)
    for r in res["runs"]:
        a, b = r["interval"]
        for i in range(len(cs) - 1):
            if cs[i] >= a and cs[i + 1] <= b:
                labels[i] = r["relation"]
    return labels


class _Patch:
    """Context manager that swaps module attributes of certify_ed.sweep (the negative controls)."""

    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.old: Dict[str, Any] = {}

    def __enter__(self) -> "_Patch":
        for k, v in self.kw.items():
            self.old[k] = getattr(sweep, k)
            setattr(sweep, k, v)
        return self

    def __exit__(self, *exc: Any) -> None:
        for k, v in self.old.items():
            setattr(sweep, k, v)


def _broken_end_unranked_grid_only(rec: Dict[str, Any], c_end: float) -> bool:
    """NEGATIVE CONTROL: the unranked rule applied at the grid point only (not at both neighbours)."""
    cps, pts = rec["couplings"], rec["points"]
    return any(cps[k] == c_end and not pts[k]["rank_certified"] for k in range(1, len(cps) - 1))


def _broken_end_defect_zero(rec: Dict[str, Any], c_end: float) -> float:
    """NEGATIVE CONTROL: the defect slack removed (every end defect reported as 0)."""
    return 0.0


def _broken_tube_at_no_rank(rec: Dict[str, Any], level: int, c: float) -> Dict[str, Any]:
    """NEGATIVE CONTROL: tube_at with the rank condition removed (the two tubes always intersected)."""
    k = sweep._segment(rec, c)
    B = rec["B"]
    d = rec["affinity_defects"][k]
    lo, hi = -math.inf, math.inf
    ranked = True
    used: List[str] = []
    sides = [(side, pt) for side, pt in (("left", rec["points"][k]), ("right", rec["points"][k + 1]))
             if pt["lower"] is not None and level < len(pt["lower"])]
    for side, pt in sides:                                      # the rank test of sweep.py:334–335 removed
        dist = abs(c - pt[rec["parameter"]])
        widen = fp.up(B * dist)
        if side == "right":
            widen = float(fp.add_up(widen, d))
        lo_s = float(fp.sub_down(pt["lower"][level], widen))
        hi_s = float(fp.add_up(pt["upper"][level], widen))
        lo, hi = max(lo, lo_s), min(hi, hi_s)
        ranked = ranked and pt["rank_certified"]
        used.append(side)
    if not used:
        raise ValueError(f"no certified interval for level {level} on segment {k}")
    if lo > hi:
        raise ValueError("empty intersection")
    return {"interval": [lo, hi], "level": int(level), rec["parameter"]: float(c), "segment": k, "from": used,
            "rank_certified": bool(ranked)}


def _broken_unranked_points_empty(rec: Dict[str, Any], x0: float, x1: float) -> List[float]:
    """NEGATIVE CONTROL: the rank condition removed from the crossing rule (no point ever reported)."""
    return []


def _run_crossing(rec_a: Dict[str, Any], la: int, rec_b: Dict[str, Any], lb: int, spp: int,
                  broken: Optional[str]) -> Optional[Any]:
    """Run certified_crossing_interval, optionally with a negative control patched in."""
    patches: Dict[str, Any] = {}
    if broken == "no_rank_condition":
        patches = {"tube_at": _broken_tube_at_no_rank, "_unranked_points": _broken_unranked_points_empty}
    elif broken == "no_defect_slack":
        patches = {"_end_defect": _broken_end_defect_zero}
    elif broken == "grid_point_only":
        patches = {"_end_unranked": _broken_end_unranked_grid_only}
    try:
        if patches:
            with _Patch(**patches):
                return sweep.certified_crossing_interval(rec_a, la, rec_b, lb, samples_per_segment=spp)
        return sweep.certified_crossing_interval(rec_a, la, rec_b, lb, samples_per_segment=spp)
    except ValueError as exc:
        msg = str(exc)
        if "do not overlap" in msg:
            return None
        if "empty intersection" in msg or "no certified interval" in msg:
            return msg
        raise


# --------------------------------------------------------------------------------------------------------------
# applicability of the negative controls (decided by replaying the code's own float test per interval)
# --------------------------------------------------------------------------------------------------------------


def _code_margins(rec_a: Dict[str, Any], la: int, rec_b: Dict[str, Any], lb: int,
                  cs: Sequence[float]) -> Optional[Tuple[List[float], List[float]]]:
    """The code's m_< and m_> at the sample points (sweep.py:433–439), or None when a tube is refused."""
    m_lt: List[float] = []
    m_gt: List[float] = []
    for c in cs:
        try:
            ta = sweep.tube_at(rec_a, la, c)
            tb = sweep.tube_at(rec_b, lb, c)
        except ValueError:
            return None
        m_lt.append(float(np.nextafter(ta["interval"][1] - tb["interval"][0], np.inf)))
        m_gt.append(float(np.nextafter(tb["interval"][1] - ta["interval"][0], np.inf)))
    return m_lt, m_gt


def _rank_control_applicable(sa: Scan, sb: Scan, la: int, lb: int, spp: int) -> bool:
    """The rank control changes an outcome only when some grid point of either scan is uncertified."""
    return (not all(p["rank_certified"] for p in sa.rec["points"])
            or not all(p["rank_certified"] for p in sb.rec["points"]))


def _defect_control_applicable(sa: Scan, sb: Scan, la: int, lb: int, spp: int) -> bool:
    """The defect control changes an outcome only on a sample interval where the defect term alone withholds
    the relation: max(m, m) + up(B·D) < 0 <= max(m, m) + up(B·D) + add_up(d^a, d^b)."""
    cs = _sample_points(sa.rec, sb.rec, spp)
    mar = _code_margins(sa.rec, la, sb.rec, lb, cs)
    if mar is None:
        return False
    m_lt, m_gt = mar
    B = max(float(sa.rec["B"]), float(sb.rec["B"]))
    for i in range(len(cs) - 1):
        cj = cs[i + 1]
        if sweep._end_unranked(sa.rec, cj) or sweep._end_unranked(sb.rec, cj):
            continue
        da = sweep._end_defect(sa.rec, cj)
        db = sweep._end_defect(sb.rec, cj)
        if not (da > 0 or db > 0):
            continue
        D = float(np.nextafter(cs[i + 1] - cs[i], np.inf))
        bare = float(fp.up(B * D))
        full = float(fp.add_up(bare, fp.add_up(da, db)))
        for m in (m_lt, m_gt):
            peak = max(m[i], m[i + 1])
            if peak + bare < 0 <= peak + full:
                return True
    return False


def _unranked_control_applicable(sa: Scan, sb: Scan, la: int, lb: int, spp: int) -> bool:
    """The grid-point-only variant changes an outcome only where the two rules disagree — an interior grid
    point rank-certified with its left neighbour not — and the separation test would then pass."""
    cs = _sample_points(sa.rec, sb.rec, spp)
    mar = _code_margins(sa.rec, la, sb.rec, lb, cs)
    if mar is None:
        return False
    m_lt, m_gt = mar
    B = max(float(sa.rec["B"]), float(sb.rec["B"]))
    for i in range(len(cs) - 1):
        cj = cs[i + 1]
        true_rule = sweep._end_unranked(sa.rec, cj) or sweep._end_unranked(sb.rec, cj)
        broken_rule = (_broken_end_unranked_grid_only(sa.rec, cj)
                       or _broken_end_unranked_grid_only(sb.rec, cj))
        if not (true_rule and not broken_rule):
            continue
        D = float(np.nextafter(cs[i + 1] - cs[i], np.inf))
        slack = float(fp.up(B * D))
        da = sweep._end_defect(sa.rec, cj)
        db = sweep._end_defect(sb.rec, cj)
        if da > 0 or db > 0:
            slack = float(fp.add_up(slack, fp.add_up(da, db)))
        for m in (m_lt, m_gt):
            if max(m[i], m[i + 1]) + slack < 0:
                return True
    return False


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------


def _build_cases(rng: random.Random, scale: float, spp: int) -> Dict[str, Any]:
    n_rand = max(1, int(round(8 * scale)))
    rank_modes = ["all", "none", "some", "inner"]
    defect_modes = ["zero", "pos", "mixed"]
    single: List[Tuple[Scan, int, Scan, int]] = []
    for i in range(n_rand):
        rm = rank_modes[i % len(rank_modes)]
        dm = defect_modes[i % len(defect_modes)]
        s = build_scan_family(rng, rng.randint(2, 5), rm, dm, n_levels=2, name=f"r{i}-{rm}-{dm}")
        single.append((s, 0, s, 1))
    for kind in ("subnormal", "huge", "tie", "zeroB", "two_point", "missing_level"):
        s = build_scan_extreme(kind, name=kind)
        single.append((s, 0, s, 1))
    pairs: List[Tuple[Scan, int, Scan, int]] = []
    for rm in ("all", "none", "a_inner", "b_mid", "random"):
        for dm in ("zero", "pos", "mixed"):
            sa, sb = build_crossing_pair(rng, rm, dm, want_cross=True)
            sa.name, sb.name = f"A-{rm}-{dm}", f"B-{rm}-{dm}"
            pairs.append((sa, 0, sb, 0))
    for i in range(max(1, int(round(3 * scale)))):
        sa, sb = build_crossing_pair(rng, "random", "mixed", want_cross=True)
        sa.name, sb.name = f"Ar{i}", f"Br{i}"
        pairs.append((sa, 0, sb, 0))
    knife: List[Tuple[Scan, int, Scan, int]] = []
    for j, dfct in enumerate((1e-3, 1e-5, 0.05)):
        sa, sb = build_defect_knife_edge_pair(spp, defect=dfct, name=f"defect{j}")
        knife.append((sa, 0, sb, 0))
    for j in range(2):
        sa, sb = build_unranked_knife_edge_pair(spp, name=f"unrank{j}")
        knife.append((sa, 0, sb, 0))
    return {"single": single, "pairs": pairs, "knife": knife}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Adversarial check of the round-17 and 6d86436 changes of E-04.")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Out(args.out)
    rng = random.Random(args.seed)
    spp = max(2, int(round(12 * args.scale)))

    out("script: docs/proofs/independent/adversarial_round17_e04.py")
    out(f"certify_ed.__version__: {getattr(certify_ed, '__version__', 'unknown')}")
    out(f"python: {platform.python_version()}  numpy: {np.__version__}  scipy: {scipy.__version__}  "
        f"mpmath: {mpmath.__version__}")
    out(f"seed: {args.seed}  scale: {args.scale}  samples_per_segment: {spp}  mpmath dps: {MP_DPS}")
    out("UNVERIFIED (D-12); one leg of the independent re-derivation, not a human check.")
    out()

    cases = _build_cases(rng, args.scale, spp)
    tallies: Dict[str, Tally] = {}

    out("== (d1) the accounting chain of Lemma 4 (6d86436), exact rationals ==")
    t_ch = check_accounting_chain(out)
    tallies["Accounting chain (d1)"] = t_ch
    out(f"  checked {t_ch.checked}, observations {t_ch.observations}, violations {t_ch.violations}")
    out()

    out("== (c) Lemma 4 and Bound (ii): term_norm_bound, h1_norm_bound ==")
    t_l4 = check_lemma4(random.Random(args.seed + 1), max(1, int(round(60 * args.scale))))
    tallies["Lemma 4 (term_norm_bound)"] = t_l4
    out(f"  checked {t_l4.checked}, observations {t_l4.observations}, violations {t_l4.violations}")
    t_b2 = check_bound_ii(random.Random(args.seed + 2), max(1, int(round(40 * args.scale))))
    tallies["Bound (ii) (h1_norm_bound)"] = t_b2
    out(f"  checked {t_b2.checked}, observations {t_b2.observations}, violations {t_b2.violations}")
    out()

    out("== (d2) term_norm_bound on strings of up to 12 letters ==")
    t_ls = check_long_strings(random.Random(args.seed + 3), max(1, int(round(40 * args.scale))))
    tallies["Long strings (d2)"] = t_ls
    out(f"  checked {t_ls.checked}, observations {t_ls.observations}, violations {t_ls.violations}")
    out()

    out("== (a) Lemma 3' at a grid point without certified ranks ==")
    t_l3 = check_lemma3p(cases["single"] + cases["pairs"] + cases["knife"], spp)
    tallies["Lemma 3' (a)"] = t_l3
    out(f"  checked {t_l3.checked}, observations {t_l3.observations}, violations {t_l3.violations}")
    out()

    out("== (b) crossing statement: crossings_withheld, defect_points ==")
    t_cr = check_crossings(cases["pairs"] + cases["knife"], spp)
    tallies["Crossings (b)"] = t_cr
    out(f"  checked {t_cr.checked}, observations {t_cr.observations}, violations {t_cr.violations}")
    out()

    for name, t in tallies.items():
        for msg in t.messages[:20]:
            out(f"  [{name}] {msg}")

    out()
    out("== negative controls ==")
    all_cases = cases["pairs"] + cases["knife"]

    def _nc_rank() -> Tuple[int, int, int, str]:
        det = tot = skipped = 0
        for sa, la, sb, lb in all_cases:
            if not _rank_control_applicable(sa, sb, la, lb, spp):
                skipped += 1
                continue
            tot += 1
            t1 = check_crossings([(sa, la, sb, lb)], spp, broken="no_rank_condition")
            t2 = check_lemma3p([(sa, la, sb, lb)], spp, broken="no_rank_condition")
            if t1.violations or t2.violations:
                det += 1
        return det, tot, skipped, "every grid point of both scans is rank-certified in every case"

    def _nc_defect() -> Tuple[int, int, int, str]:
        det = tot = skipped = 0
        for sa, la, sb, lb in all_cases:
            if not _defect_control_applicable(sa, sb, la, lb, spp):
                skipped += 1
                continue
            tot += 1
            t1 = check_lemma3p([(sa, la, sb, lb)], spp, broken="no_defect_slack")
            if t1.violations:
                det += 1
        return (det, tot, skipped,
                "no sample interval has its margin inside the window the defect term closes")

    def _nc_columns() -> Tuple[int, int, int, str]:
        t1 = check_lemma4(random.Random(args.seed + 7), max(20, int(round(60 * args.scale))),
                          broken="no_column_sums")
        t2 = check_long_strings(random.Random(args.seed + 8), max(10, int(round(20 * args.scale))),
                                broken="no_column_sums")
        hit = 1 if (t1.violations or t2.violations) else 0
        return hit, 1, 0, "no letter in the catalogue has ‖o‖₁ > ‖o‖_∞"

    def _nc_flat_4u() -> Tuple[int, int, int, str]:
        t1 = check_long_strings(random.Random(args.seed + 9), max(10, int(round(20 * args.scale))),
                                broken="flat_4u")
        return (1 if t1.violations else 0), 1, 0, \
            "the bare (1 + 4u) suffices on every checked string (no long string, no inexact letter)"

    def _nc_grid_only() -> Tuple[int, int, int, str]:
        det = tot = skipped = 0
        for sa, la, sb, lb in all_cases:
            if not _unranked_control_applicable(sa, sb, la, lb, spp):
                skipped += 1
                continue
            tot += 1
            t1 = check_lemma3p([(sa, la, sb, lb)], spp, broken="grid_point_only")
            if t1.violations:
                det += 1
        return (det, tot, skipped,
                "no interior grid point is rank-certified with its left neighbour uncertified")

    controls: List[Tuple[str, Callable[[], Tuple[int, int, int, str]]]] = [
        ("rank condition removed", _nc_rank),
        ("defect slack removed", _nc_defect),
        ("column sums removed from term_norm_bound", _nc_columns),
        ("per-letter margin removed (bare 1 + 4u)", _nc_flat_4u),
        ("unranked rule at the grid point only", _nc_grid_only)]

    expectations_unmet = 0
    for label, fn in controls:
        try:
            det, tot, skipped, why = fn()
        except Exception as exc:
            out(f"  {label}: exception {exc!r}")
            det, tot, skipped, why = 0, 1, 0, "exception"
        if tot == 0:
            out(f"  {label}: cannot fire ({why}; {skipped} not applicable)")
            continue                                   # not counted as an unmet expectation
        extra = f" ({skipped} not applicable)" if skipped else ""
        out(f"  {label}: detected {det} of {tot}{extra}")
        if det < 1:
            expectations_unmet += 1

    violations = sum(t.violations for t in tallies.values())
    out()
    out(f"violations: {violations}; expectations not met: {expectations_unmet}; "
        f"wall time {time.time() - t0:.1f} s")
    out.close()
    return 0 if (violations == 0 and expectations_unmet == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
