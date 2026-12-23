"""Computational verification of docs/proofs/exact_layer.md (Lemmas 10 to 12, the exact radii and Proposition 13).

A  scaled basis against operator matrices built at 60 digits;
B  exact radii against fractions.Fraction;
C  exact counts against sign changes of the characteristic polynomial (exact);
D  sector counts against the exact count of the whole space;
E  the decision against known spectra, with counts anywhere in the allowed range;
N  negative controls, each of which must be detected.
Usage: python docs/proofs/verify_exact_layer.py [--cases 300] [--seed 20261222]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from fractions import Fraction as F

import flint
import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _common import TOL  # noqa: E402

import certify_ed as ce  # noqa: E402
from certify_ed import checker  # noqa: E402
from certify_ed.basis import reflection, spin_flip, translation  # noqa: E402
from certify_ed.exact_sectors import exact_count_below  # noqa: E402
from certify_ed.localops import LocalSpace  # noqa: E402
from certify_ed.spec import ModelSpec, Term  # noqa: E402

COUNT, VIOL = {}, []


def tally(key, ok, info=""):
    COUNT[key] = COUNT.get(key, 0) + 1
    if not ok:
        VIOL.append((key, info))


# ---------------------------------------------------------------- exact reference count

def count_below(M, g):
    """#{eigenvalues of the symmetric rational matrix M (Fractions) below g}, by Descartes' rule for the characteristic
    polynomial of g - M, whose roots are all real: positive roots = sign changes of the coefficients."""
    n = len(M)
    den = math.lcm(*[x.denominator for r in M for x in r], g.denominator)
    A = flint.fmpz_mat([[int((g if i == j else 0) * den) - int(M[i][j] * den) for j in range(n)] for i in range(n)])
    signs = [1 if int(c) > 0 else -1 for c in A.charpoly().coeffs() if int(c) != 0]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


# ---------------------------------------------------------------- A: scaled basis

def letters_mp(space, S=None, nmax=None):
    """Operator letters at 60 digits from their definitions (basis k = m + S, k = n)."""
    if space == "spin":
        q = int(2 * S) + 1
        P = mp.matrix(q, q)
        Z = mp.matrix(q, q)
        for k in range(q):
            m = mp.mpf(k) - mp.mpf(S.numerator) / S.denominator
            s = mp.mpf(S.numerator) / S.denominator
            Z[k, k] = m
            if k + 1 < q:
                P[k + 1, k] = mp.sqrt(s * (s + 1) - m * (m + 1))
        M = P.T
        return {"z": Z, "+": P, "-": M, "x": (P + M) / 2, "y": (P - M) / mp.mpc(0, 2)}
    if space == "boson":
        q = nmax + 1
        B = mp.matrix(q, q)
        Nn = mp.matrix(q, q)
        for k in range(q):
            Nn[k, k] = k
            if k + 1 < q:
                B[k + 1, k] = mp.sqrt(k + 1)
        return {"+": B, "-": B.T, "n": Nn}
    raise KeyError(space)


def kron(A, B):
    C = mp.matrix(A.rows * B.rows, A.cols * B.cols)
    for i in range(A.rows):
        for j in range(A.cols):
            if A[i, j] != 0:
                for k in range(B.rows):
                    for m in range(B.cols):
                        C[i * B.rows + k, j * B.cols + m] = A[i, j] * B[k, m]
    return C


def part_a(rng, cases):
    for c in range(cases):
        if c % 3 == 2:
            nmax = int(rng.integers(1, 4))
            space, L, q = LocalSpace.boson_space(nmax), letters_mp("boson", nmax=nmax), nmax + 1
            words = ["n", "nn", "+-", "+", "-"]
        else:
            S = F(int(rng.integers(1, 6)), 2)
            space, L, q = LocalSpace.spin_space(S), letters_mp("spin", S=S), int(2 * S) + 1
            words = ["z", "zz", "+-", "xy", "yy", "x", "xz"]
        N = 2 if q > 3 else 3
        terms, H = [], mp.matrix(q ** N, q ** N)
        for w in rng.choice(words, size=3, replace=False):
            sites = tuple(int(x) for x in rng.choice(N, size=len(w), replace=False))
            coef = complex(float(rng.standard_normal()), float(rng.standard_normal()))
            terms.append(Term(str(w), [(coef, sites)]))
            fac = [mp.eye(q) for _ in range(N)]
            for letter, s in zip(w, sites):
                fac[s] = fac[s] * L[letter]
            M = fac[0]
            for f in fac[1:]:
                M = kron(M, f)
            H += mp.mpc(coef.real, coef.imag) * M
        ex = checker.exact_matrix(ModelSpec(N, space, terms))
        K = mp.matrix(q ** N, q ** N)
        top = q ** N - 1                                              # the state set runs from the highest index down
        for r, col, a, b in zip(ex.rows, ex.cols, ex.re, ex.im):
            K[top - int(r), top - int(col)] = mp.mpc(mp.mpf(int(a)) / ex.den, mp.mpf(int(b)) / ex.den)
        worst = max(abs(H[i, j] * mp.sqrt(int(ex.weights[top - j])) / mp.sqrt(int(ex.weights[top - i])) - K[i, j])
                    for i in range(q ** N) for j in range(q ** N))
        tally("A.scaled", worst < TOL, (c, float(worst)))
        herm = max(abs(H[i, j] - mp.conj(H[j, i])) for i in range(q ** N) for j in range(q ** N)) < TOL
        tally("A.hermitian", herm == checker.is_hermitian_exact(ex), c)
        tally("A.weights", all(int(w) >= 1 for w in ex.weights), c)
    # fermions: the canonical anticommutation relations of the exact matrices
    f = LocalSpace.fermion_space()
    N = 3
    def mat(op, sites):
        ex = checker.exact_matrix(ModelSpec(N, f, [Term(op, [(1.0, sites)])]))
        M = np.zeros((2 ** N, 2 ** N), dtype=object)
        M[:] = 0
        for r, c, a in zip(ex.rows, ex.cols, ex.re):
            M[r, c] = F(int(a), ex.den)
        return M
    cd = [mat("+", (i,)) for i in range(N)]
    an = [mat("-", (i,)) for i in range(N)]
    one = np.array([[F(int(i == j)) for j in range(2 ** N)] for i in range(2 ** N)], dtype=object)
    for i in range(N):
        for j in range(N):
            ac = an[i].dot(cd[j]) + cd[j].dot(an[i])
            tally("A.fermion", np.all(ac == (one if i == j else 0 * one)), (i, j))
            tally("A.fermion", np.all(an[i].dot(an[j]) + an[j].dot(an[i]) == 0), (i, j))


# ---------------------------------------------------------------- models for B, C, D

def rational_h(ex):
    """The exact spectrum lives in K = D^-1 H D; for counting, W K - g W has the inertia of H - g."""
    n = ex.weights.size
    M = [[F(0)] * n for _ in range(n)]
    for r, c, a in zip(ex.rows.tolist(), ex.cols.tolist(), ex.re.tolist()):
        M[r][c] += F(int(a) * int(ex.weights[r]), ex.den)
    return M


def model_count_below(ex, g):
    M = rational_h(ex)
    for i in range(len(M)):
        M[i][i] -= g * int(ex.weights[i])
    return count_below(M, F(0))


def small_model(rng, c):
    kind = c % 3
    N = 4
    if kind == 0:
        s = LocalSpace.spin_space(F(1, 2))
    elif kind == 1:
        s, N = LocalSpace.spin_space(F(1)), 3
    else:
        s, N = LocalSpace.boson_space(2), 3
    J, D = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
    bonds = [(i, (i + 1) % N) for i in range(N)]
    if kind < 2:
        terms = [Term("+-", [(J, b) for b in bonds]), Term("-+", [(J, b) for b in bonds]), Term("zz", [(D, b) for b in bonds])]
    else:
        terms = [Term("+-", [(J, b) for b in bonds]), Term("-+", [(J, b) for b in bonds]), Term("nn", [(D, b) for b in bonds])]
    return ModelSpec(N, s, terms)


def part_b(rng, cases):
    for c in range(cases):
        ex = checker.exact_matrix(small_model(rng, c))
        n = ex.weights.size
        H = checker.exact_dense(ex)
        w, V = np.linalg.eigh(H.real)
        j = int(rng.integers(0, n))
        x = V[:, j] + 10.0 ** rng.uniform(-16, -1) * rng.standard_normal(n)
        lam = float(w[j] + 10.0 ** rng.uniform(-16, -2) * rng.standard_normal())
        yr, yi, _ = checker._float_vector_to_int(checker.scaled_test_vector(ex, x))
        r = checker.radius_exact(ex, yr, yi, lam)
        y = [F(int(v)) for v in yr]
        Ky = [F(0)] * n
        for a, b, v in zip(ex.rows.tolist(), ex.cols.tolist(), ex.re.tolist()):
            Ky[a] += F(int(v), ex.den) * y[b]
        num = sum(int(ex.weights[i]) * (Ky[i] - F(lam) * y[i]) ** 2 for i in range(n))
        q = num / sum(int(ex.weights[i]) * y[i] ** 2 for i in range(n))
        tally("B.radius", r * r >= q and (r == 0 or max(r - F(1, 2 ** 78), F(0)) ** 2 <= q), c)
        lo, hi = F(lam) - r, F(lam) + r + F(1, 2 ** 200)
        tally("B.eigenvalue", model_count_below(ex, hi) - model_count_below(ex, lo) >= 1, c)
    ex = checker.exact_matrix(small_model(rng, 0))
    z = np.zeros(ex.weights.size, dtype=object)
    tally("B.zero", checker.radius_exact(ex, z, z, 0.0) is None)


def part_c(rng, cases):
    amb = 0
    for c in range(cases):
        n = int(rng.integers(1, 9))
        big = 10 ** int(rng.integers(1, 30))
        G = np.array([[int(rng.integers(-9, 10)) for _ in range(n)] for _ in range(n)], dtype=object)
        if c % 3 == 0:                                               # low rank plus shift: clustered levels
            k = int(rng.integers(1, n + 1))
            M = G[:, :k].dot(G[:, :k].T) * big
            for i in range(n):
                M[i, i] -= int(rng.integers(0, 3))
        elif c % 3 == 1:
            M = (G + G.T) * big + (G + G.T)
        else:                                                        # entries beyond binary64
            M = (G + G.T) * 2 ** int(rng.integers(900, 1300)) + (G + G.T)
        neg, pos, beta = checker.inertia_exact(M)
        if neg is None:
            amb += 1
            continue
        Mf = [[F(int(x)) for x in row] for row in M]
        lo = count_below(Mf, -beta)
        hi = count_below(Mf, beta + F(1, 2 ** 200))
        tally("C.count", lo <= neg <= hi, (c, lo, neg, hi))
        if beta == 0:
            tally("C.exact", neg == lo, c)
    return amb


def part_d(rng, cases):
    for c in range(cases):
        spec = small_model(rng, 3 * c + (0 if c % 2 else 1))
        ex = checker.exact_matrix(spec)
        st = ce.full_state_set(spec) if hasattr(ce, "full_state_set") else None
        if st is None:
            from certify_ed.construct import full_state_set
            st = full_state_set(spec)
        gens = [reflection(spec), spin_flip(spec)] if spec.n_sites == 3 else [translation(spec), spin_flip(spec)]
        w = np.linalg.eigvalsh(checker.exact_dense(ex).real)
        pts = [F(float(x)) for x in rng.uniform(w[0] - 0.1, w[-1] + 0.1, 3)] + [F(float(w[0]))]
        out, info = exact_count_below(spec, st, gens, {}, pts)
        tally("D.dimension", sum(s["dim"] for s in info["sectors"]) == ex.weights.size, c)
        for g, o in zip(pts, out):
            if o["count"] is None:
                continue
            a = model_count_below(ex, g - o["delta"])
            b = model_count_below(ex, g + o["delta"])
            # upper inequality with '<': a level exactly at g + delta is not counted by either side
            tally("D.count", a <= o["count"] <= b, (c, a, o["count"], b))


# ---------------------------------------------------------------- E: the decision

def matching(levels, ivs):
    """Is there a one-to-one assignment of levels to intervals that contain them?"""
    k = len(ivs)
    match = [-1] * k

    def go(i, seen):
        for j in range(k):
            if ivs[j][0] <= levels[i] <= ivs[j][1] and not seen[j]:
                seen[j] = True
                if match[j] < 0 or go(match[j], seen):
                    match[j] = i
                    return True
        return False
    return all(go(i, [False] * k) for i in range(k))


def decision_case(rng):
    n = int(rng.integers(2, 9))
    step = [F(1, 10 ** int(e)) for e in rng.choice([0, 1, 3, 6, 9, 12, 13, 15], size=n)]
    x, ev = F(float(rng.uniform(-3, 3))), []
    for s in step:
        x += s * int(rng.integers(0, 4))
        ev.append(x)
    k = int(rng.integers(1, n))
    if rng.random() < 0.5:
        idx = list(range(k))
    else:
        idx = sorted(int(i) for i in rng.choice(n, size=k, replace=bool(rng.random() < 0.4)))
    lam, rad = [], []
    for i in idx:
        off = F(1, 10 ** int(rng.integers(0, 18))) * int(rng.integers(-2, 3))
        v = float(ev[i] + off)
        lam.append(v)
        extra = F(1, 10 ** int(rng.integers(0, 18))) * int(rng.integers(0, 3))
        rad.append(abs(F(v) - ev[i]) + (extra if rng.random() < 0.5 else 0))
    ivs = [(F(a) - r, F(a) + r) for a, r in zip(lam, rad)]
    dscale = F(1, 10 ** int(rng.integers(1, 22)))

    def count_at(g):
        d = dscale * int(rng.integers(0, 3))
        lo, hi = sum(e < g - d for e in ev), sum(e < g + d for e in ev)
        return int(rng.integers(lo, hi + 1)), d
    hint = float(ev[k]) if rng.random() < 0.8 else None
    return ev, k, lam, rad, ivs, hint, count_at


def judge(ev, k, ivs, res):
    """None if the conclusion is right, else a description."""
    status, enc, nxt, _ = res
    if status == "CERTIFIED":
        for e in enc:
            i, j = e["eigenvalue_indices"]
            if not all(F(e["lower"]) <= ev[t - 1] <= F(e["upper"]) for t in range(i, j + 1)):
                return "enclosure"
        if ev[k] < F(nxt):
            return "next"
    if status == "FAILED" and matching(ev[:k], ivs):
        return "failed"
    return None


def part_e(rng, cases):
    stat = {}
    for c in range(cases):
        ev, k, lam, rad, ivs, hint, count_at = decision_case(rng)
        comps = checker._components(lam, rad)
        res = checker.certify_by_counts(comps, hint, count_at)
        bad = judge(ev, k, ivs, res)
        stat[res[0]] = stat.get(res[0], 0) + 1
        tally("E." + res[0].lower(), bad is None, (c, bad))
    return stat


# ---------------------------------------------------------------- negative controls

def controls(rng):
    out = {}

    def wrong(patch, cases=6000):
        saved = {k: getattr(checker, k) for k in patch}
        r2 = np.random.default_rng(7)
        hit = 0
        try:
            for k, v in patch.items():
                setattr(checker, k, v)
            for _ in range(cases):
                ev, k, lam, rad, ivs, hint, count_at = decision_case(r2)
                hit += judge(ev, k, ivs, checker.certify_by_counts(checker._components(lam, rad), hint, count_at)) is not None
        finally:
            for k, v in saved.items():
                setattr(checker, k, v)
        return hit

    def old_components(lam, radii):
        comps = []
        for i in np.argsort(lam):
            lo, hi = F(float(lam[i])) - radii[i], F(float(lam[i])) + radii[i]
            if comps and lo <= comps[-1][1]:
                comps[-1][1] = max(comps[-1][1], hi)
                comps[-1][2] += 1
            else:
                comps.append([lo, hi, 1])
        return comps

    def old_decide(comps, counts):
        ok = True
        for c in counts:
            g, d = c["point_exact"], c["delta_exact"]
            c["separated"] = bool(all(hi < g - d or lo > g + d for lo, hi, _ in comps))
            ok &= c["count"] == c["claimed_below"] and c["separated"]
        if not ok:
            return checker._status(counts, False, comps), None, None
        enc, below = [], 0
        for lo, hi, m in comps:
            enc.append({"eigenvalue_indices": [below + 1, below + m], "lower": checker._float_out(lo, False),
                        "upper": checker._float_out(hi, True)})
            below += m
        top = max(counts, key=lambda c: c["point_exact"])
        return "CERTIFIED", enc, checker._float_out(top["point_exact"] - top["delta_exact"], False)

    def no_bracket_plan(comps, hint):
        pts, below = [], 0
        for j, (_lo, hi, m) in enumerate(comps):
            below += m
            pts.append(((hi + comps[j + 1][0]) / 2 if j + 1 < len(comps) else hi + F(1, 10 ** 6), below))
        return pts
    out["merge in the order of the claimed values"] = wrong({"_components": old_components})
    out["(P3) dropped: no points next to multiplets"] = wrong({"_plan_points": no_bracket_plan, "_decide": old_decide})
    # the point rounding of the earlier version, on its counterexample
    ev = sorted([F(-5e-12), F(-4e-12), F(1.5e-15), F(5e-13), F(3e-6)])
    comps = [[F(1.5e-15)] * 2 + [2], [F(5e-13)] * 2 + [2]]
    plan, dec = checker._plan_points, checker._decide
    keep = checker._simplify_point
    try:
        checker._simplify_point = lambda g, lo, hi: g.limit_denominator(1 << 40)

        def decide(comps, counts):                                    # the earlier decision: brackets as planned
            if all(c["count"] == c["claimed_below"] and all(hi < c["point_exact"] or lo > c["point_exact"]
                                                              for lo, hi, _ in comps) for c in counts):
                return "CERTIFIED", [], 0.0
            return "INCONCLUSIVE", None, None
        checker._decide = decide
        st = checker.certify_by_counts(comps, 3e-6, lambda g: (sum(e < g for e in ev), F(0)))[0]
    finally:
        checker._plan_points, checker._decide, checker._simplify_point = plan, dec, keep
    out["points rounded to a denominator of 2^40"] = int(st == "CERTIFIED")
    # Lemma 11 without delta: a poor factorization near an eigenvalue
    hit = 0
    for _ in range(400):
        n = 6
        G = np.array([[int(rng.integers(-10 ** 10, 10 ** 10)) for _ in range(n - 1)] for _ in range(n)], dtype=object)
        M = G.dot(G.T)                                   # rank n - 1: the shift decides the sign of one eigenvalue
        shift = int(rng.choice([-1, 1]))
        for i in range(n):
            M[i, i] += shift
        neg, _, beta = checker.inertia_exact(M)
        if neg is not None:
            hit += neg != count_below([[F(int(x)) for x in r] for r in M], F(0))
    out["a count read without delta"] = hit
    # weights 1 for a spin 1: W K is no longer Hermitian
    ex = checker.exact_matrix(small_model(rng, 1))
    one = np.array([1] * ex.weights.size, dtype=object)
    out["weights replaced by 1"] = int(not checker.is_hermitian_exact(ex._replace(weights=one)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print("references: mpmath 60 digits (A), fractions.Fraction (B, E), FLINT characteristic polynomials (B, C, D)")
    part_a(rng, max(9, a.cases // 10))
    part_b(rng, a.cases // 2)
    print("C without a count (singular pivot):", part_c(rng, 4 * a.cases))
    part_d(rng, max(6, a.cases // 20))
    print("E results:", part_e(rng, 100 * a.cases))
    for k in sorted(COUNT):
        print(f"  {k:16s} {COUNT[k]:6d} checks, {sum(1 for v in VIOL if v[0] == k)} violations")
    bad = 0
    for k, h in controls(rng).items():
        print(f"  negative control: {k}: detected in {h} cases")
        bad += h == 0
    print(f"TOTAL: {sum(COUNT.values())} checks, {len(VIOL)} violations, controls missed: {bad}")
    for v in VIOL[:10]:
        print("  VIOLATION", v)
    sys.exit(1 if VIOL or bad else 0)


if __name__ == "__main__":
    main()
