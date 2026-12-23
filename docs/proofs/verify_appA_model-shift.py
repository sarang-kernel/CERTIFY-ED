"""Computational verification of docs/proofs/appA_model-shift.md (model shift Delta, builder shift, Weyl transfer).

N1  exact rationals: ||E||_2^2 <= ||E||_1 ||E||_inf and inf_norm_upper >= exact infinity norm
B1  planted specs (spin 1, bosons; strings of length 1-4 with x, y letters): |H_ref - H_spec| entrywise <=
    gamma_{m+2L-1} |H|_abs / (1 - gamma_{m+2L-1}) (computed |H|_abs), ||H_ref - H_spec||_2 <= _builder_shift, the same for
    hermitian_part(H_ref) (Lemma A2)
W1  sorted eigenvalues of H_ref and H_spec within _builder_shift (Theorem A5)
D1  planted producer matrix within product_tolerance: check_model_fidelity's model_shift_bound >= ||H_h - H_spec||_2;
    negative control beyond the tolerance -> FAILED
U   the correction of 2026-12-08 (any range): U1 ||H_ref - H_spec||_2 and ||hermitian_part(H_ref) - H_spec||_2 <=
    _builder_shift for specs scaled by 2^-k down to the subnormal range, on full spaces and S^z sectors, and with mixed
    scales (Lemma A3'); U2 the value of 3.3.1 kept bit for bit where the first evaluation applies (normal range);
    U3 Lemma A1' entrywise (with p_ij <= m); U4 Hypothesis H (specs that are not Hermitian make S1 FAILED, exactly and
    through the terms of the spec, Lemma H1; Hermitian specs do not); U5 the leak (a leaving contribution that underflows);
    U6 Theorem A4 at a scale where r c is subnormal. Controls NU, each to be detected: the 3.3.1 expression in the
    underflow range, the new value without E, the leak of 3.3.1, the Hermiticity test removed.
Ground truth: H_spec from checker.exact_matrix (exact rationals times sqrt of integer weights, mpmath 60 digits). The
tolerance of the comparisons is relative to the largest entry (TOL times it; before 2026-12-08 it was TOL (1 + scale),
which made the comparisons at the scale 1e-100 vacuous).
Usage: python docs/proofs/verify_appA_model-shift.py [--cases 20000] [--seed 5] [--underflow-only]
"""
from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _common import Counter, TOL, bottleneck_sorted, eigh, norm2, to_mp  # noqa: E402

import certify_ed as ce  # noqa: E402
from certify_ed.basis import magnetization_state_set  # noqa: E402
from certify_ed.certify import Options, _builder_shift, _builder_underflow_terms, check_model_fidelity  # noqa: E402
from certify_ed import declared  # noqa: E402
from certify_ed.declared import contributions_leave, spec_hermitian  # noqa: E402
from certify_ed.checker import exact_matrix, is_hermitian_exact  # noqa: E402
from certify_ed.construct import SpecOperator, StateSet, build_bitwise, hermitian_part, product_tolerance  # noqa: E402
from certify_ed.fp import U, gamma, inf_norm_upper, up  # noqa: E402
from certify_ed.localops import LocalSpace  # noqa: E402
from certify_ed.spec import ModelSpec  # noqa: E402

u = Fraction(U)


def gam(k):
    return k * u / (1 - k * u)


def exact_H(spec):
    """H_spec as an mp matrix: D^-1 (W K) D^-1 with W K exact rational, D = diag(sqrt(w))."""
    ex = exact_matrix(spec)
    n = len(ex.weights)
    S = {}
    for r, c, a, b in zip(ex.rows, ex.cols, ex.re, ex.im):
        key = (int(r), int(c))
        S[key] = S.get(key, 0) + mp.mpc(mp.mpf(int(ex.weights[r]) * int(a)), mp.mpf(int(ex.weights[r]) * int(b))) / int(ex.den)
    d = [1 / mp.sqrt(int(w)) for w in ex.weights]
    Hm = mp.matrix(n, n)
    for (i, j), v in S.items():
        Hm[i, j] = d[i] * v * d[j]
    return Hm


def random_spec(rng, kind=None, scale=1.0, lmax=None):
    kind = kind or rng.choice(["spin1", "spin32", "boson", "spinhalf"])
    if kind == "spin1":
        local = LocalSpace.spin_space("1", "spin")
    elif kind == "spin32":
        local = LocalSpace.spin_space("3/2", "spin")
    elif kind == "boson":
        local = LocalSpace.boson_space(int(rng.integers(2, 5)))
    else:
        local = LocalSpace.spin_space("1/2", "spin")
    N = int(rng.integers(2, 4))
    static = []
    nterms = int(rng.integers(1, 4))
    letters = ["+", "-", "n"] if kind == "boson" else ["+", "-", "z", "x", "y"]
    for _ in range(nterms):
        L = int(rng.integers(1, (lmax or 4) + 1))
        if L > N:
            L = N
        sites = list(rng.choice(N, size=L, replace=False))
        c = float(rng.standard_normal()) * scale
        if rng.random() < 0.5:
            # Hermitian pair of strings with +/- letters and their conjugates
            op = "".join(rng.choice(["+", "-"], size=L))
            conj = op.translate(str.maketrans("+-", "-+"))
            static.append([op, [[c] + sites]])
            static.append([conj, [[c] + sites]])
        else:
            # Hermitian letters on distinct sites (x, y, z, n commute across sites)
            op = "".join(rng.choice([t for t in letters if t not in "+-"], size=L))
            static.append([op, [[c] + sites]])
    return ModelSpec.from_static(N, local, static, name="random")


def check_builder(spec, counters, adversarial, tag):
    Hm = exact_H(spec)
    Href = build_bitwise(spec)
    Hd = Href.toarray()
    n = Hd.shape[0]
    op = SpecOperator(spec)
    absH = op.abs_matvec(np.eye(n))                     # computed |H|_abs, column by column
    max_len = max(len(t.op) for t in spec.terms)
    m = spec.n_terms * 2 ** max_len
    g = gam(m + 2 * max_len - 1)
    E = to_mp(Hd) - Hm
    scale = max(float(abs(Hd).max()), max([abs(Hm[i, j]) for i in range(n) for j in range(n)] + [mp.mpf(0)]))
    tol = TOL * scale
    ok = True
    for i in range(n):
        for j in range(n):
            bound = mp.mpf(float(absH[i, j])) * mp.mpf(g.numerator) / mp.mpf(g.denominator) / (1 - mp.mpf(g.numerator) / mp.mpf(g.denominator))
            ok &= abs(E[i, j]) <= bound + tol
    counters["B"].add(adversarial, ok, f"B1 entrywise {tag}")
    bs = _builder_shift(spec)
    nE = norm2(E)
    counters["B"].add(adversarial, nE <= mp.mpf(bs) + tol, f"B1 norm {tag}: ||E||={nE} shift={bs}")
    Hh = hermitian_part(Href).toarray()
    nE2 = norm2(to_mp(Hh) - Hm)
    counters["B"].add(adversarial, nE2 <= mp.mpf(bs) + tol, f"A2 {tag}: ||E_sym||={nE2} shift={bs}")
    if n <= 40:
        lam_ref = eigh(to_mp(Hh))[0]
        lam_spec = eigh(Hm)[0]
        counters["W"].add(adversarial, bottleneck_sorted(lam_ref, lam_spec) <= mp.mpf(bs) + tol, f"W1 {tag}")
    return Href, Hm


def check_model_shift(spec, Href, Hm, rng, counters, adversarial, tag):
    n = Href.shape[0]
    tol_p = product_tolerance(spec, float(abs(Href).max()))
    P = rng.standard_normal((n, n)) * (1j if np.iscomplexobj(Href.toarray()) else 1.0) * 0.3 * tol_p
    P = (P + P.conj().T) / 2
    Hp = sp.csr_matrix(Href.toarray() + P)
    claim = ce.Claim(np.zeros(1), np.ones((n, 1)), operator=Hp, kind="subset")
    stmt, _, _ = check_model_fidelity(claim, spec, Options())
    if stmt["status"] != "CERTIFIED":
        counters["D"].skipped += 1
        return
    Hh = (Hp + Hp.conj().T) / 2
    d = norm2(to_mp(Hh.toarray()) - Hm)
    bound = mp.mpf(stmt["evidence"]["model_shift_bound"])
    counters["D"].add(adversarial, d <= bound, f"D1 {tag}: ||Hh - Hspec||={d} Delta={bound}")
    # negative control: a perturbation far beyond the tolerance is not certified by S1
    Hp2 = sp.csr_matrix(Href.toarray() + 1e3 * tol_p * np.eye(n))
    stmt2, _, _ = check_model_fidelity(ce.Claim(np.zeros(1), np.ones((n, 1)), operator=Hp2, kind="subset"), spec, Options())
    counters["N"].add(True, stmt2["status"] == "FAILED", f"negative control {tag}: {stmt2['status']}")


# ---------------------------------------------------------------------------------------------------- U (2026-12-08)
def exact_H_on(spec, states):
    """H_spec on a state set as an mp matrix (checker.exact_matrix(spec, states))."""
    ex = exact_matrix(spec, states)
    n = len(ex.weights)
    Hm = mp.matrix(n, n)
    d = [1 / mp.sqrt(int(w)) for w in ex.weights]
    for r, c, a, b in zip(ex.rows, ex.cols, ex.re, ex.im):
        w = int(ex.weights[int(r)])
        Hm[int(r), int(c)] += d[int(r)] * mp.mpc(w * int(a), w * int(b)) / int(ex.den) * d[int(c)]
    return Hm


def shift_331(spec, states=None):
    """The expression of _builder_shift in 3.3.1 (replica)."""
    op = SpecOperator(spec, states)
    n = op.shape[0]
    if n == 0 or spec.n_terms == 0:
        return 0.0
    ml = max(len(t.op) for t in spec.terms)
    w = spec.n_terms * 2 ** ml + 2 * ml + 2
    row = float(np.max(op.abs_matvec(np.ones(n))))
    col = float(np.max(op.abs_rmatvec(np.ones(n))))
    return up(gamma(w) * float(np.sqrt(row * col)) / (1 - gamma(w)) * (1 + 4 * U))


def shift_without_E(spec, states=None):
    """Control: the second evaluation of Lemma A3' with the additive term E removed."""
    op = SpecOperator(spec, states)
    n = op.shape[0]
    ml = max(len(t.op) for t in spec.terms)
    m = spec.n_terms * 2 ** ml
    w = m + 2 * ml + 2
    row = float(np.max(op.abs_matvec(np.ones(n))))
    col = float(np.max(op.abs_rmatvec(np.ones(n))))
    X, _ = _builder_underflow_terms(spec, m, ml)
    g = gamma(w)
    return g / (1 - g) * float(np.sqrt(row + X)) * float(np.sqrt(col + X)) * (1 + 8 * U)


def scaled(spec, s):
    """The spec with every coupling multiplied by the power of two s (exact)."""
    static = [[t.op, [[c * s] + list(sites) for c, sites in t.couplings]] for t in spec.terms]
    return ModelSpec.from_static(spec.n_sites, spec.local, static, name="scaled")


def check_any_range(spec, states, counters, adversarial, tag, controls):
    """U1 (Lemma A3', both matrices), U2 (the value of 3.3.1 where it is kept), U3 (Lemma A1' with p_ij <= m)."""
    Hm = exact_H_on(spec, states) if states is not None else exact_H(spec)
    Href = build_bitwise(spec, states) if states is not None else build_bitwise(spec)
    n = Href.shape[0]
    scale = max([abs(Hm[i, j]) for i in range(n) for j in range(n)] + [mp.mpf(0)])
    tol = TOL * scale
    bs = _builder_shift(spec, states)
    e1 = norm2(to_mp(Href.toarray()) - Hm)
    e2 = norm2(to_mp(hermitian_part(Href).toarray()) - Hm)
    counters["U1"].add(adversarial, e1 <= mp.mpf(bs) + tol and e2 <= mp.mpf(bs) + tol,
                       f"U1 {tag}: ||E||={mp.nstr(e1, 5)} ||E_sym||={mp.nstr(e2, 5)} shift={bs!r}")
    # U2: where r c is normal and the additive terms are negligible, the value of 3.3.1 bit for bit
    op = SpecOperator(spec, states)
    row = float(np.max(op.abs_matvec(np.ones(n))))
    col = float(np.max(op.abs_rmatvec(np.ones(n))))
    if row * col >= 2.0 ** -1022 and min(row, col) >= 2.0 ** -900:
        old = shift_331(spec, states)
        counters["U2"].add(adversarial, bs == old, f"U2 {tag}: {bs!r} vs {old!r}")
    # U3: |E_ij| <= gamma_{m+2L-1}/(1 - gamma_{m+2L-1}) (absH_ij + m e_hat) + (1 + gamma_{m-1}) m e_hat
    ml = max(len(t.op) for t in spec.terms)
    m = spec.n_terms * 2 ** ml
    X, _ = _builder_underflow_terms(spec, m, ml)                 # X >= m e_hat
    absH = op.abs_matvec(np.eye(n))
    g = gam(m + 2 * ml - 1)
    gm = mp.mpf(g.numerator) / g.denominator
    g1 = gam(max(m - 1, 0))
    E = to_mp(Href.toarray()) - Hm
    ok = all(abs(E[i, j]) <= gm / (1 - gm) * (mp.mpf(float(absH[i, j])) + mp.mpf(X))
             + (1 + mp.mpf(g1.numerator) / g1.denominator) * mp.mpf(X) + tol for i in range(n) for j in range(n))
    counters["U3"].add(adversarial, ok, f"U3 {tag}")
    # controls: the value of 3.3.1 and the value without E, each below the true error somewhere
    controls["3.3.1 expression in the underflow range"] += int(mp.mpf(shift_331(spec, states)) < max(e1, e2) - tol)
    controls["second evaluation without E"] += int(mp.mpf(shift_without_E(spec, states)) < max(e1, e2) - tol)


def underflow_part(rng, cases, counters):
    controls = {"3.3.1 expression in the underflow range": 0, "second evaluation without E": 0,
                "leak of 3.3.1 (sum of squares of the nonzero computed amplitudes)": 0,
                "Hermiticity test removed (a spec that is not Hermitian certified)": 0}
    ks = [0, 200, 480, 500, 511, 520, 530, 537, 540, 560, 600, 800, 1000, 1020, 1040, 1060, 1070]
    for i in range(cases):
        base = random_spec(rng)
        while base.dim > 27:                                     # the 60-digit norms stay fast
            base = random_spec(rng)
        k = ks[i % len(ks)] if i < 2 * len(ks) else int(rng.integers(0, 1075))
        spec = scaled(base, 2.0 ** -k)
        if spec.n_terms == 0 or all(c == 0 for t in spec.terms for c, _ in t.couplings):
            counters["U1"].skipped += 1
            continue
        check_any_range(spec, None, counters, False, f"case {i} {base.local.kind} 2^-{k}", controls)
    # adversarial: every monomial underflows; mixed scales; S^z sectors; a single subnormal coupling
    half = LocalSpace.spin_space("1/2", "spin")
    one = LocalSpace.spin_space("1", "spin")
    adv = [ModelSpec.from_static(2, half, [["x", [[2.0 ** -1074, 0]]]], name="all underflow, x"),
           ModelSpec.from_static(2, half, [["xx", [[2.0 ** -1074, 0, 1]]], ["yy", [[3 * 2.0 ** -1074, 0, 1]]]],
                                 name="all underflow, xx yy"),
           ModelSpec.from_static(2, one, [["zz", [[1.0, 0, 1]]], ["x", [[2.0 ** -1074, 0]]]],
                                 name="mixed 1 and 2^-1074"),
           ModelSpec.from_static(2, one, [["zz", [[2.0 ** -1000, 0, 1]]], ["x", [[2.0 ** -1074, 0]]]],
                                 name="2^-1000 and 2^-1074"),
           ModelSpec.from_static(2, one, [["+-", [[0.3 * 2.0 ** -530, 0, 1]]], ["-+", [[0.3 * 2.0 ** -530, 0, 1]]],
                                          ["x", [[0.11 * 2.0 ** -530, 0]]]], name="r c subnormal")]
    for spec in adv:
        check_any_range(spec, None, counters, True, spec.name, controls)
    for k in (0, 520, 540, 1000, 1060):
        chain = scaled(ModelSpec.from_static(4, half, [["zz", [[1.0, i, i + 1] for i in range(3)]],
                                                      ["+-", [[0.5, i, i + 1] for i in range(3)]],
                                                      ["-+", [[0.5, i, i + 1] for i in range(3)]]], name="xxz"),
                       2.0 ** -k)
        check_any_range(chain, magnetization_state_set(chain, 0), counters, True, f"S^z sector 2^-{k}", controls)
    # U4: Hypothesis H
    ok_specs = [s for s in (random_spec(rng) for _ in range(12)) if s.dim <= 27][:6]
    bad = [ModelSpec.from_static(3, LocalSpace.boson_space(3),
                                 [["+-", [[-0.8, 0, 1], [-0.8, 1, 2]]], ["nn", [[0.7, i, i] for i in range(3)]]],
                                 name="one order"),
           ModelSpec.from_static(2, one, [["+-", [[0.3, 0, 1]]], ["-+", [[float(np.nextafter(0.3, 1)), 0, 1]]]],
                                 name="one ulp"),
           ModelSpec.from_static(2, half, [["+-", [[0.3 + 0.2j, 0, 1]]], ["-+", [[0.3 + 0.2j, 0, 1]]]],
                                 name="complex coupling not conjugated")]
    for spec in ok_specs + bad:
        H = hermitian_part(build_bitwise(spec)).toarray()
        w_, V_ = np.linalg.eigh(H)
        claim = ce.Claim(w_[:1], V_[:, :1], kind="lowest")
        is_bad = spec in bad
        # at any dimension limit the test of the terms (Lemma H1) decides, on the stored and on the matrix-free paths
        for opts in (Options(), Options(exact_max_dim=1), Options(matrix_free=True), Options(reference_max_dim=1)):
            fail = "spec_not_hermitian" in check_model_fidelity(claim, spec, opts)[0]["evidence"]
            counters["U4"].add(is_bad, fail == is_bad, f"U4 {spec.name} {opts.exact_max_dim} {opts.matrix_free}")
        if is_bad:
            cmod = sys.modules["certify_ed.certify"]          # the module (the package exports the function certify)
            keep = cmod._spec_not_hermitian
            cmod._spec_not_hermitian = lambda *a, **k: None
            try:
                st = check_model_fidelity(claim, spec, Options())[0]["status"]
            finally:
                cmod._spec_not_hermitian = keep
            controls["Hermiticity test removed (a spec that is not Hermitian certified)"] += int(st == "CERTIFIED")
    # Lemmas H1 and H2 against the exact matrix: random terms, some with their adjoint, and random state sets
    adj = {"+": "-", "-": "+"}
    spaces = [half, one, LocalSpace.spin_space("3/2"), LocalSpace.fermion_space(), LocalSpace.fermion_space("lower"),
              LocalSpace.boson_space(2)]
    seen = [0, 0]
    for i in range(min(10 * cases, 1500)):
        L = spaces[i % len(spaces)]
        N = int(rng.integers(1, 4))
        static = []
        for _ in range(int(rng.integers(1, 4))):
            m = int(rng.integers(1, 4))
            op = "".join(rng.choice(list(L.letters), m))
            sites = [int(x) for x in rng.integers(0, N, m)]
            c = complex(rng.choice([1.0, 0.5, -2.0, 0.3, 1j, 0.3 + 0.1j]))
            static.append([op, [[c] + sites]])
            if rng.random() < 0.8:
                static.append(["".join(adj.get(ch, ch) for ch in op[::-1]), [[c.conjugate()] + sites[::-1]]])
        spec = ModelSpec.from_static(N, L, static)
        herm = is_hermitian_exact(exact_matrix(spec))
        seen[herm] += 1
        st = StateSet(np.sort(rng.choice(spec.dim, int(rng.integers(1, spec.dim + 1)), replace=False)), "descending", "set")
        ex = exact_matrix(spec)                                    # descending order: column j is the state dim - 1 - j
        inside = np.isin(spec.dim - 1 - np.arange(spec.dim), st.states_asc)
        crosses = bool(np.any(inside[ex.cols] & ~inside[ex.rows]))
        counters["U4"].add(False, spec_hermitian(spec) == herm, f"H1 case {i}")
        monomials, matrix = declared._site_factors(spec)
        R = declared._formal_difference(spec, monomials, matrix)
        counters["U4"].add(False, herm or bool(R), f"H1 (i) case {i}")
        counters["U4"].add(False, (not R or declared._formal_sum_is_zero(R, spec.q)) == herm, f"H1 (iii) case {i}")
        counters["U5"].add(False, contributions_leave(spec, st) or not crosses, f"H2 case {i}")
    counters["U4"].add(False, min(seen) > 0, "H1: both verdicts occur")
    # U5: the leak
    for K in (1.0, 1e-170, 2.0 ** -1074):
        spec = ModelSpec.from_static(4, half, [["zz", [[1.0, i, i + 1] for i in range(3)]],
                                              ["+-", [[0.5, i, i + 1] for i in range(3)]],
                                              ["-+", [[0.5, i, i + 1] for i in range(3)]], ["x", [[K, 0]]]],
                                     name="leak")
        st = magnetization_state_set(spec, 0)
        _, leak = build_bitwise(spec, st, return_leak=True)
        H = hermitian_part(build_bitwise(spec, st)).toarray()
        w_, V_ = np.linalg.eigh(H)
        s1 = check_model_fidelity(ce.Claim(w_[:1], V_[:, :1], kind="lowest", states=st), spec, Options())[0]
        counters["U5"].add(True, leak > 0 and s1["status"] == "FAILED", f"U5 K={K}: leak {leak} {s1['status']}")
        # control: the leak of 3.3.1, the square root of the sum of squares of the nonzero computed amplitudes
        from certify_ed.construct import _apply_string
        s0 = st.states_in_order()
        tot = 0.0
        for term in spec.terms:
            for c, sites in term.couplings:
                for s_fin, amp, ok in _apply_string(spec, term.op, sites, c, s0):
                    msk = ok & (amp != 0)
                    if np.any(msk):
                        _, found = st.index_of(s_fin[msk])
                        tot += float(np.sum(np.abs(amp[msk][~found]) ** 2))
        controls["leak of 3.3.1 (sum of squares of the nonzero computed amplitudes)"] += int(np.sqrt(tot) == 0.0)
    # U6: Theorem A4 where r c is subnormal (2^-530): a producer matrix within the tolerance
    for _ in range(4):
        spec = scaled(random_spec(rng, kind="spin1", lmax=2), 2.0 ** -530)
        Href = build_bitwise(spec)
        Hm = exact_H(spec)
        check_model_shift_scaled(spec, Href, Hm, rng, counters)
    return controls


def check_model_shift_scaled(spec, Href, Hm, rng, counters):
    n = Href.shape[0]
    tol_p = product_tolerance(spec, float(abs(Href).max()))
    P = rng.standard_normal((n, n)) * 0.3 * tol_p
    P = (P + P.T) / 2
    Hp = sp.csr_matrix(Href.toarray() + P)
    stmt, _, _ = check_model_fidelity(ce.Claim(np.zeros(1), np.ones((n, 1)), operator=Hp, kind="subset"), spec,
                                      Options())
    if stmt["status"] != "CERTIFIED":
        counters["U6"].skipped += 1
        return
    Hh = (Hp + Hp.conj().T) / 2
    d = norm2(to_mp(Hh.toarray()) - Hm)
    counters["U6"].add(True, d <= mp.mpf(stmt["evidence"]["model_shift_bound"]),
                       f"U6: ||Hh - Hspec||={mp.nstr(d, 5)} Delta={stmt['evidence']['model_shift_bound']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--underflow-only", action="store_true", help="run part U (the correction of 2026-12-08) only")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    counters = {k: Counter() for k in ("N1", "B", "W", "D", "N", "U1", "U2", "U3", "U4", "U5", "U6")}
    if args.underflow_only:
        controls = underflow_part(rng, max(34, args.cases), counters)
        return finish(counters, controls, ("U1", "U2", "U3", "U4", "U5", "U6"))
    # N1: norm inequality in exact rationals (real) and mp (complex); inf_norm_upper against the exact norm
    for i in range(args.cases // 4):
        n = int(rng.integers(1, 6))
        if rng.random() < 0.7:
            M = np.round(rng.standard_normal((n, n)) * rng.choice([1.0, 1e-8, 1e8]), 6)
            Mf = [[Fraction(float(x)) for x in row] for row in M]
            inf_n = max(sum(abs(x) for x in row) for row in Mf)
            one_n = max(sum(abs(Mf[r][c]) for r in range(n)) for c in range(n))
            with mp.workdps(60):
                two = norm2(to_mp(M))
            ok = two ** 2 <= mp.mpf(inf_n.numerator) / inf_n.denominator * mp.mpf(one_n.numerator) / one_n.denominator * (1 + mp.mpf("1e-20"))
            ok &= Fraction(inf_norm_upper(M)) >= inf_n and Fraction(inf_norm_upper(sp.csr_matrix(M))) >= inf_n
        else:
            M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            Mm = to_mp(M)
            inf_n = max(sum(abs(Mm[r, c]) for c in range(n)) for r in range(n))
            one_n = max(sum(abs(Mm[r, c]) for r in range(n)) for c in range(n))
            with mp.workdps(60):
                ok = norm2(Mm) ** 2 <= inf_n * one_n * (1 + mp.mpf("1e-20"))
            ok &= mp.mpf(inf_norm_upper(M)) >= inf_n
        counters["N1"].add(False, ok, f"N1 case {i}")
    # B1/W1/D1 on planted specs
    n_spec = max(60, args.cases // 200)
    for i in range(n_spec):
        spec = random_spec(rng)
        Href, Hm = check_builder(spec, counters, False, f"spec {i} {spec.local.kind}")
        check_model_shift(spec, Href, Hm, rng, counters, False, f"spec {i}")
    # adversarial specs
    for _i in range(20):
        for kind, scale, lmax in (("spin1", 1e100, 2), ("spin1", 1e-100, 2), ("boson", 1.0, 3), ("spin32", 1.0, 4),
                                  ("spin1", 1.0, 1), ("spinhalf", 1.0, 4)):
            spec = random_spec(rng, kind=kind, scale=scale, lmax=lmax)
            Href, Hm = check_builder(spec, counters, True, f"adv {kind} scale {scale} L {lmax}")
            if scale == 1.0:
                check_model_shift(spec, Href, Hm, rng, counters, True, f"adv {kind} L {lmax}")
    # a huge exact integer coupling next to a non-dyadic one
    local = LocalSpace.spin_space("1", "spin")
    spec = ModelSpec.from_static(2, local, [["zz", [[float(2 ** 40), 0, 1]]], ["+-", [[0.1, 0, 1]]], ["-+", [[0.1, 0, 1]]]])
    Href, Hm = check_builder(spec, counters, True, "huge integer coupling")
    controls = underflow_part(rng, max(34, args.cases // 4), counters)
    finish(counters, controls, ("N1", "B", "W", "D", "N", "U1", "U2", "U3", "U4", "U5", "U6"))


NAMES = {"N1": "norm inequality / inf_norm_upper", "B": "builder error (Lemmas A1-A3)",
         "W": "Weyl transfer builder (Theorem A5)", "D": "model shift Delta (Theorem A4)", "N": "negative controls",
         "U1": "U1 builder shift in any range (Lemma A3')", "U2": "U2 value of 3.3.1 kept (first evaluation)",
         "U3": "U3 entrywise builder error in any range (Lemma A1')", "U4": "U4 Hypothesis H (Lemma H1, tests of S1)",
         "U5": "U5 leak (Lemma H2, a contribution that underflows)", "U6": "U6 Theorem A4 with r c subnormal"}


def finish(counters, controls, keys):
    ok = True
    for key in keys:
        ok &= counters[key].report(NAMES[key])
    for name, k in controls.items():
        print(f"negative control U: {name}: {'detected' if k > 0 else 'NOT DETECTED'} in {k} cases")
        ok &= k > 0
    print("RESULT:", "0 violations" if ok else "VIOLATIONS FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
