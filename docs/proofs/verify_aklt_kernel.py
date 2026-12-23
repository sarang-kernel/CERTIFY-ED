"""Computational verification of docs/proofs/aklt_kernel.md (Lemmas K, K' and N) in exact arithmetic.

Usage: python docs/proofs/verify_aklt_kernel.py [--cases 40] [--seed 20261222]
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
from fractions import Fraction as F

import flint
import numpy as np

sys.path.insert(0, os.getcwd())
from certify_ed.apps.aklt import graph as G  # noqa: E402
from certify_ed.apps.aklt import kernel as K  # noqa: E402

COUNT, VIOL = {}, []


def tally(key, ok, info=""):
    COUNT[key] = COUNT.get(key, 0) + 1
    if not ok:
        VIOL.append((key, info))


def times(H, U):
    """H U in exact integers: every partial sum is below 2^62."""
    big = max([abs(int(x)) for x in np.asarray(U).ravel()] + [1])
    assert (int(abs(H.data).max()) if H.nnz else 0) * int(H.getnnz(axis=1).max()) * big < 2 ** 62
    return H @ np.array([[int(x) for x in r] for r in U], dtype=np.int64)


def analyse(g, U, H, digits):
    """(H U = 0, rank U over Q, nullity of H mod p)."""
    Ui = np.array([[int(x) for x in r] for r in U], dtype=object)
    zero = bool(np.all(times(H, Ui) == 0))
    rank = flint.fmpz_mat(Ui.tolist()).rank()
    downs = sum(digits)
    null = 0
    for k in np.unique(downs):
        sel = np.nonzero(downs == k)[0]
        null += K.nullity_mod_p(H[sel][:, sel])
    return zero, int(rank), int(null)


def reduced(g):
    region = list(range(len(g.z)))
    U, slots = G.region_map(g, region)
    _, reps, _ = G.slot_reduction(slots)
    return U[:, reps], slots, reps


def polynomial_states(g):
    """The coefficients of Psi * prod a^(f - beta) b^beta by polynomial multiplication, in the basis scaled by D^-1 and
    with the factor prod c_v of Lemma K'; one column per pattern beta."""
    n = len(g.z)
    poly = {(0,) * n: 1}                                    # exponent of b_v; the exponent of a_v is fixed by the degree
    for u, v in g.edges:                                    # a_u b_v - b_u a_v
        new = {}
        for e, c in poly.items():
            for w, s in ((v, 1), (u, -1)):
                t = list(e)
                t[w] += 1
                new[tuple(t)] = new.get(tuple(t), 0) + s * c
        poly = {e: c for e, c in new.items() if c}
    dims = [z + 1 for z in g.z]
    cols = {}
    lc = [math.lcm(*[math.comb(z, k) for k in range(z + 1)]) for z in g.z]
    for beta in itertools.product(*[range(f + 1) for f in g.free]):
        col = [0] * int(np.prod(dims))
        for e, c in poly.items():
            k = [x + y for x, y in zip(e, beta)]
            idx = 0
            for x, d in zip(k, dims):
                idx = idx * d + x
            val = F(c)
            for x, z, L in zip(k, g.z, lc):
                val *= F(L, math.comb(z, x))
            assert val.denominator == 1
            col[idx] = int(val)
        cols[beta] = col
    return cols


def random_graph(rng):
    while True:
        n = int(rng.integers(2, 7))
        edges = {tuple(sorted((i, int(rng.integers(0, i))))) for i in range(1, n)}
        for _ in range(int(rng.integers(0, 3))):
            a, b = sorted(int(x) for x in rng.choice(n, 2, replace=False))
            edges.add((a, b))
        deg = [sum(v in e for e in edges) for v in range(n)]
        z = [d + int(rng.integers(0, 2)) for d in deg]
        if max(z) <= 4 and np.prod([x + 1 for x in z]) <= 1500 and sum(z) - sum(deg) <= 7:
            return z, sorted(edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    graphs = [([1, 1], [(0, 1)]), ([2] * 5, [(i, i + 1) for i in range(4)]), ([2] * 5, [(i, (i + 1) % 5) for i in range(5)]),
              ([3, 1, 1, 1], [(0, 1), (0, 2), (0, 3)]), ([4, 2, 2, 1, 1], [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2)]),
              ([3, 3], [(0, 1)])]
    graphs += [random_graph(rng) for _ in range(a.cases)]
    for z, edges in graphs:
        g = G.Graph(z, edges)
        U, slots, reps = reduced(g)
        H, den, digits = K.hamiltonian_region(g, range(len(z)))
        want = math.prod(f + 1 for f in g.free)
        zero, rank, null = analyse(g, U, H, digits)
        tally("K.annihilated", zero, (z, edges))
        tally("K.independent", rank == want == U.shape[1], (z, edges, rank, want))
        tally("K.kernel", null == want, (z, edges, null, want))
        cols = polynomial_states(g)
        ok = len(cols) == U.shape[1]
        for j, r in enumerate(reps):
            bits = [(r >> (len(slots) - 1 - i)) & 1 for i in range(len(slots))]
            beta = tuple(sum(b for b, s in zip(bits, slots) if s[2] == v) for v in range(len(z)))
            ok = ok and cols[beta] == [int(x) for x in U[:, j]]
        tally("K'.columns", ok, (z, edges))
    for z1 in range(1, 5):
        for z2 in range(1, 5):
            P, den = K.scaled_pmax(z1, z2)
            Pf = np.array([[F(int(x), den) for x in r] for r in P], dtype=object)
            n = Pf.shape[0]
            Z1, P1, M1 = K._scaled_ops(z1)
            Z2, P2, M2 = K._scaled_ops(z2)
            e1 = np.array([[F(int(i == j)) for j in range(z1 + 1)] for i in range(z1 + 1)], dtype=object)
            e2 = np.array([[F(int(i == j)) for j in range(z2 + 1)] for i in range(z2 + 1)], dtype=object)
            tot = [np.kron(x, e2) + np.kron(e1, y) for x, y in ((Z1, Z2), (P1, P2), (M1, M2))]
            w = [math.comb(z1, i) * math.comb(z2, j) for i in range(z1 + 1) for j in range(z2 + 1)]
            tally("P.projector", np.all(Pf.dot(Pf) == Pf) and sum(Pf[i, i] for i in range(n)) == z1 + z2 + 1, (z1, z2))
            tally("P.invariant", all(np.all(Pf.dot(t) == t.dot(Pf)) for t in tot), (z1, z2))
            tally("P.symmetric", all(w[i] * Pf[i, j] == w[j] * Pf[j, i] for i in range(n) for j in range(n)), (z1, z2))
    for _ in range(300):                                    # Lemma N with small primes, where the ranks can differ
        n = int(rng.integers(1, 7))
        A = [[int(x) for x in r] for r in rng.integers(-3, 4, (n, n))]
        q = flint.fmpz_mat(A).rank()
        tally("N.rank", all(flint.nmod_mat(n, n, [x % p for r in A for x in r], p).rank() <= q for p in (2, 3, 5)), A)

    ctl = {}
    z, edges = [2, 2, 2, 2], [(0, 1), (1, 2), (2, 3)]
    g = G.Graph(z, edges)
    U, slots, reps = reduced(g)
    H, den, digits = K.hamiltonian_region(g, range(4))
    amp = G.site_amp
    try:
        G.site_amp = lambda zz: np.array([1] * (zz + 1), dtype=object)
        ctl["amplitudes without the binomials"] = not analyse(g, reduced(g)[0], H, digits)[0]
    finally:
        G.site_amp = amp
    # a triplet on the first edge: the polynomial a_u b_v + b_u a_v
    g2 = G.Graph(z, edges)
    keep = polynomial_states(g2)
    poly = np.zeros((81, 4), dtype=object)
    for j, beta in enumerate(sorted(keep)):
        for idx, val in enumerate(keep[beta]):
            poly[idx, j] = val
    tri = {}
    for s0, s1, s2 in itertools.product((0, 1), repeat=3):
        k = [s0, (1 - s0) + s1, (1 - s1) + s2, 1 - s2]
        idx = 27 * k[0] + 9 * k[1] + 3 * k[2] + k[3]
        val = (-1) ** (s1 + s2)
        for x in k:
            val *= 2 // math.comb(2, x)
        tri[idx] = tri.get(idx, 0) + val
    vec = np.array([[tri.get(i, 0)] for i in range(81)], dtype=object)
    ctl["a triplet in place of one singlet"] = bool(np.any(times(H, vec) != 0))
    H1, _, dg = K.hamiltonian_region(G.Graph(z, edges[:2]), range(4))
    ctl["a missing edge"] = analyse(g, U, H1, dg)[2] != U.shape[1]
    try:                                                 # the constructor refuses it; the control needs one
        G.Graph([3, 3], [(0, 1), (0, 1)])
        ctl["the constructor refuses a double edge"] = False
    except ValueError:
        ctl["the constructor refuses a double edge"] = True
    gd = G.Graph([3, 3], [(0, 1)])
    gd.edges.append((0, 1))
    gd.free = [1, 1]
    Ud = reduced(gd)[0]
    Hd, _, dd = K.hamiltonian_region(gd, range(2))
    r = analyse(gd, Ud, Hd, dd)
    ctl["a double edge (kernel %d, VBS space %d)" % (r[2], r[1])] = r[2] > r[1]
    print("reference arithmetic: exact integers and rationals (python-flint, fractions.Fraction)")
    for k in sorted(COUNT):
        print(f"  {k:14s} {COUNT[k]:5d} checks, {sum(1 for v in VIOL if v[0] == k)} violations")
    for k, v in ctl.items():
        print(f"  negative control: {k}: detected: {str(bool(v)).lower()}")
    bad = sum(not v for v in ctl.values())
    print(f"TOTAL: {sum(COUNT.values())} checks, {len(VIOL)} violations, controls missed: {bad}")
    for v in VIOL[:10]:
        print("  VIOLATION", v)
    sys.exit(1 if VIOL or bad else 0)


if __name__ == "__main__":
    main()
