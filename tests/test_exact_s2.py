"""Exact (floating-point-free) re-check of S2: the declared model as an exact rational matrix and
residual radii computed in integer arithmetic (certify_ed.checker.exact_matrix / exact_eigenpair_radii)."""
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg as la

import certify_ed as ce
from certify_ed import checker
from certify_ed.checker import exact_matrix, exact_eigenpair_radii
from certify_ed.spec import ModelSpec
from conftest import needs_flint, eigh_dense


def _dense(ex, n):
    from certify_ed.checker import exact_dense
    return exact_dense(ex)


@pytest.mark.parametrize("make", [lambda: ce.heisenberg_chain(8, J2=0.3, Delta=0.7),
                                  lambda: ce.spinless_fermion_chain(7, t=1.0, V=0.37, mu=0.11),
                                  lambda: ce.heisenberg_chain(6, convention="pauli")])
def test_exact_matrix_matches_float_builder(make):
    spec = make()
    H = ce.build_bitwise(spec).toarray()
    E = _dense(exact_matrix(spec), H.shape[0])
    assert np.abs(E - H).max() <= 4e-16 * max(1.0, np.abs(H).max())


def test_exact_radius_zero_for_exact_eigenvector():
    spec = ce.heisenberg_chain(6)            # ferromagnetic state |up...up>: eigenvalue N/4 exactly
    n = spec.dim
    x = np.zeros((n, 1)); x[0, 0] = 1.0
    r = exact_eigenpair_radii(spec, [6 / 4], x)
    assert r["hermitian"] and r["radii"] == [0.0]


def test_exact_radius_bounds_eigenvalue_distance():
    spec = ce.heisenberg_chain(8, J2=0.3)
    st = ce.u1_state_set(spec, 4)
    H = ce.build_bitwise(spec, st).toarray()
    w, V = la.eigh(H)
    shift = 1e-3
    r = exact_eigenpair_radii(spec, w[:3] + shift, V[:, :3], st)
    for k in range(3):
        # Krylov-Bogolyubov: some eigenvalue within the radius; the true distance is ~shift
        assert r["radii"][k] >= np.min(np.abs(w - (w[k] + shift))) * (1 - 1e-9)
        assert r["radii"][k] <= shift * (1 + 1e-6)


def test_exact_radii_below_floating_point_radii():
    spec = ce.heisenberg_chain(10, J2=0.3)
    st = ce.u1_state_set(spec, 5)
    Hs = ce.build_bitwise(spec, st)
    w, V = eigh_dense(Hs.toarray())
    r = exact_eigenpair_radii(spec, w[:4], V[:, :4], st)
    c = ce.certify(ce.Claim(w[:4], V[:, :4], operator=Hs, kind="lowest", states=st), spec)
    s2 = [s for s in c.statements if s["id"] == "S2.eigenpairs"][0]
    assert s2["status"] == "CERTIFIED"
    assert max(r["radii"]) <= s2["evidence"]["max_radius"] + s2["evidence"]["model_shift"]


def test_complex_hermitian_model():
    base = ce.heisenberg_chain(5)
    static = [[t.op, [[c] + list(s) for c, s in t.couplings]] for t in base.terms]
    D = 0.3
    static += [["xy", [[D, i, (i + 1) % 5] for i in range(5)]], ["yx", [[-D, i, (i + 1) % 5] for i in range(5)]]]
    spec = ModelSpec.from_static(5, base.local, static, name="dm_chain")
    H = ce.build_bitwise(spec).toarray()
    assert np.iscomplexobj(H) and np.abs(H.imag).max() > 0
    E = _dense(exact_matrix(spec), H.shape[0])
    assert np.abs(E - H).max() <= 1e-15
    w, V = la.eigh(H)
    r = exact_eigenpair_radii(spec, w[:2], V[:, :2])
    assert r["hermitian"] and max(r["radii"]) < 1e-13


def test_non_hermitian_spec_detected():
    base = ce.heisenberg_chain(4)
    spec = ModelSpec.from_static(4, base.local, [["+-", [[1.0, 0, 1]]]], name="one_way")
    r = exact_eigenpair_radii(spec, [0.0], np.eye(spec.dim)[:, :1])
    assert r["hermitian"] is False


@pytest.mark.parametrize("make", [lambda: ce.spin1_heisenberg_chain(5),
                                  lambda: ce.bose_hubbard_chain(4, n_max=3),
                                  lambda: ModelSpec.from_static(4, __import__("certify_ed").LocalSpace.spin_space("3/2"),
                                      [["+-", [[0.5, i, (i + 1) % 4] for i in range(4)]],
                                       ["-+", [[0.5, i, (i + 1) % 4] for i in range(4)]],
                                       ["zz", [[1.0, i, (i + 1) % 4] for i in range(4)]],
                                       ["x", [[0.3, i] for i in range(4)]]])])
@needs_flint
def test_higher_spin_and_bosons_exact(make):
    """Spin >= 1 and bosons have irrational matrix elements; in the scaled basis D^-1 H D they are
    rational, and the exact layer certifies their spectra."""
    spec = make()
    H = ce.build_bitwise(spec).toarray()
    ex = exact_matrix(spec)
    assert np.abs(_dense(ex, H.shape[0]) - H).max() <= 1e-13 * max(1.0, np.abs(H).max())
    from certify_ed.checker import is_hermitian_exact
    assert is_hermitian_exact(ex)
    w, V = la.eigh(H)
    k = 1
    while w[k] - w[k - 1] < 1e-8:
        k += 1
    from certify_ed.checker import exact_recheck_lowest
    r = exact_recheck_lowest(spec, w[:k], V[:, :k], next_hint=w[k])
    assert r["status"] == "CERTIFIED", r
    assert max(r["radii"]) < 1e-12


def _gap_k(w, kmin):
    k = kmin
    while w[k] - w[k - 1] < 1e-8:
        k += 1
    return k


@pytest.mark.parametrize("make,sector", [(lambda: ce.heisenberg_chain(10, J2=0.3), 5),
                                         (lambda: ce.spinless_fermion_chain(9, t=1.0, V=0.37), None)])
@needs_flint
def test_exact_recheck_lowest_certifies_complete_claim(make, sector):
    spec = make()
    st = ce.u1_state_set(spec, sector) if sector is not None else None
    H = ce.build_bitwise(spec, st).toarray()
    w, V = la.eigh(H)
    k = _gap_k(w, 6)
    from certify_ed.checker import exact_recheck_lowest
    r = exact_recheck_lowest(spec, w[:k], V[:, :k], st, next_hint=w[k])
    assert r["status"] == "CERTIFIED", r
    assert r["no_floating_point_assumption"]
    assert sum(m for _, _, m in r["components"]) == k


@needs_flint
def test_exact_recheck_lowest_detects_missing_level():
    spec = ce.heisenberg_chain(10, J2=0.3)
    st = ce.u1_state_set(spec, 5)
    w, V = la.eigh(ce.build_bitwise(spec, st).toarray())
    sel = [0, 1, 3, 4]                                # w[2] left out
    from certify_ed.checker import exact_recheck_lowest
    r = exact_recheck_lowest(spec, w[sel], V[:, sel], st, next_hint=w[5])
    assert r["status"] == "FAILED", r


@needs_flint
def test_exact_recheck_lowest_detects_truncated_multiplet():
    spec = ce.heisenberg_chain(10, J2=0.3)
    st = ce.u1_state_set(spec, 5)
    w, V = la.eigh(ce.build_bitwise(spec, st).toarray())
    k = next(i for i in range(1, len(w)) if w[i] - w[i - 1] < 1e-8)   # cut inside a degenerate level
    from certify_ed.checker import exact_recheck_lowest
    r = exact_recheck_lowest(spec, w[:k], V[:, :k], st, next_hint=w[k])
    assert r["status"] != "CERTIFIED", r


@needs_flint
def test_certify_with_s6_exact_recheck():
    spec = ce.spin1_heisenberg_chain(6)
    st = ce.u1_state_set(spec, 6)
    H = ce.build_bitwise(spec, st)
    w, V = la.eigh(H.toarray())
    k = 1
    while w[k] - w[k - 1] < 1e-8:
        k += 1
    c = ce.certify(ce.Claim(w[:k], V[:, :k], operator=H, kind="lowest", states=st), spec,
                   ce.Options(exact_recheck=True))
    s6 = [s for s in c.statements if s["id"] == "S6.exact_recheck"][0]
    assert s6["status"] == "CERTIFIED", s6
    assert not any("standard floating-point model" in x for x in c.body["not_verified"])
    # a claim that skips a level fails S6 as well
    sel = [0, 2] if w[1] - w[0] > 1e-8 else [0, 3]
    c2 = ce.certify(ce.Claim(w[sel], V[:, sel], operator=H, kind="lowest", states=st), spec,
                    ce.Options(exact_recheck=True))
    s6b = [s for s in c2.statements if s["id"] == "S6.exact_recheck"][0]
    assert s6b["status"] in ("FAILED", "INCONCLUSIVE")


@needs_flint
def test_exact_recheck_duplicated_vector_does_not_hide_a_missing_ground_state():
    """Two copies of the first-excited vector claimed as 'the two lowest': both residual intervals hold
    the same eigenvalue, and a count above them alone (two eigenvalues below) would agree with the claim.
    The bracketing count below the two-value component finds the ground state. (Found 2026-10-21 while
    writing the proof of the exact re-check; the earlier code certified this claim.)"""
    spec = ce.heisenberg_chain(8, J2=0.3, Delta=0.7)
    st = ce.u1_state_set(spec, 4)
    w, V = la.eigh(ce.build_bitwise(spec, st).toarray())
    j = next(i for i in range(1, len(w) - 1) if w[i] - w[i - 1] > 1e-6 and w[i + 1] - w[i] > 1e-6)
    from certify_ed.checker import exact_recheck_lowest
    lam = np.array([w[j], w[j]])
    X = np.column_stack([V[:, j], V[:, j]])
    r = exact_recheck_lowest(spec, lam, X, st, next_hint=w[j + 1])
    assert r["status"] == "FAILED", r
    if j == 1:   # the configuration in which the earlier rule (one count above) was fooled
        above = [c for c in r["counts"] if c["point"] > w[j]]
        assert above and above[0]["count"] == 2


@needs_flint
def test_exact_recheck_multiplet_gets_a_level_enclosure():
    spec = ce.heisenberg_chain(10, J2=0.3)
    st = ce.u1_state_set(spec, 5)
    w, V = la.eigh(ce.build_bitwise(spec, st).toarray())
    k = _gap_k(w, 4)                    # ends after the doublet at index 3-4
    assert k == 5 and w[4] - w[3] < 1e-8
    from certify_ed.checker import exact_recheck_lowest
    r = exact_recheck_lowest(spec, w[:k], V[:, :k], st, next_hint=w[k])
    assert r["status"] == "CERTIFIED", r
    kinds = {e["kind"] for e in r["enclosures"]}
    for e in r["enclosures"]:
        i0, i1 = e["eigenvalue_indices"]
        assert all(e["lower"] <= w[i - 1] <= e["upper"] for i in range(i0, i1 + 1))
    assert "level enclosure from counts" in kinds and "residual interval" in kinds
    assert r["next_lower_bound"] <= w[k]


# ---- count points between components that are closer than 1e-12 (correction of 22 December 2026)

def _one_particle_levels(levels):
    """A diagonal model with exactly the given binary64 levels: free fermions with on-site energies, one particle."""
    from certify_ed.basis import u1_state_set
    from certify_ed.localops import LocalSpace
    from certify_ed.spec import ModelSpec, Term
    spec = ModelSpec(len(levels), LocalSpace.fermion_space(),
                     [Term("n", [(float(x), (i,)) for i, x in enumerate(levels)])])
    states = u1_state_set(spec, 1)
    diag = np.real(np.diag(checker.exact_dense(checker.exact_matrix(spec, states))))
    return spec, states, diag


def test_count_points_stay_on_their_side_of_close_components():
    """Before the correction the two points between the components at 1.5e-15 and 5e-13 were rounded to 0, below both,
    and the claim that (1.5e-15, 1.5e-15, 5e-13, 5e-13) are the four lowest levels was CERTIFIED with the enclosure
    [-4e-22, 1.1e-11] for the two lowest, which are -5e-12 and -4e-12."""
    pytest.importorskip("flint")
    spec, states, d = _one_particle_levels([-5e-12, -4e-12, 1.5e-15, 5e-13, 3e-6])
    i, j = int(np.argmin(abs(d - 1.5e-15))), int(np.argmin(abs(d - 5e-13)))
    X = np.zeros((5, 4))
    X[i, :2] = 1.0
    X[j, 2:] = 1.0
    rec = checker.exact_recheck_lowest(spec, [d[i], d[i], d[j], d[j]], X, states=states, next_hint=3e-6)
    assert rec["status"] == "FAILED" and rec["enclosures"] is None
    order = np.argsort(d)[:4]                                                  # the true four lowest
    good = checker.exact_recheck_lowest(spec, d[order], np.eye(5)[:, order], states=states, next_hint=3e-6)
    assert good["status"] == "CERTIFIED"
    for e, lam in zip(good["enclosures"], np.sort(d)[:4]):
        assert e["lower"] <= lam <= e["upper"]


def test_decision_counts_the_claimed_values_below_a_point_itself():
    """Negative control of the decision: a point recorded with the claimed count of the other side is not accepted."""
    comps = [[Fraction(0), Fraction(1, 10), 2], [Fraction(1, 2), Fraction(3, 5), 1]]
    def c(g, count, below):
        return {"point_exact": Fraction(g), "delta_exact": Fraction(0), "count": count, "claimed_below": below}
    right = [c(Fraction(-1, 10), 0, 0), c(Fraction(1, 4), 2, 2), c(1, 3, 3)]
    assert checker._decide(comps, right)[0] == "CERTIFIED"
    wrong = [c(Fraction(-1, 5), 0, 0), c(Fraction(-1, 10), 2, 2), c(Fraction(1, 4), 2, 2), c(1, 3, 3)]
    assert checker._decide(comps, wrong)[0] != "CERTIFIED"
    assert checker._decide(comps, right[1:])[0] != "CERTIFIED"                 # no point below the multiplet
    assert checker._decide(comps, right[:2])[0] != "CERTIFIED"                 # no point above the last component


def test_components_are_merged_in_the_order_of_their_lower_ends():
    """0 +- 0.1, 1 +- 0.1 and 2 +- 5 are one component from -3 to 7. In the order of the claimed values the third
    interval was merged into the second alone, and the spectrum 0, 0.3, 1, 9, with which the claim is consistent
    (0.3 lies in 2 +- 5), was reported as FAILED."""
    radii = [Fraction(1, 10), Fraction(1, 10), Fraction(5)]
    comps = checker._components([0.0, 1.0, 2.0], radii)
    assert comps == [[Fraction(-3), Fraction(7), 3]]
    levels = [0.0, 0.3, 1.0, 9.0]
    status = checker.certify_by_counts(comps, 8.5, lambda g: (sum(x < g for x in levels), Fraction(1, 10 ** 9)))[0]
    assert status == "CERTIFIED"


def test_decision_needs_a_point_in_the_gap_next_to_a_multiplet():
    """One claimed value, then two in one component, and no point between them: three eigenvalues between the outer
    points may all but one lie in the first component's neighbourhood, so the first value has no certified index."""
    comps = [[Fraction(0), Fraction(1, 10), 1], [Fraction(1, 2), Fraction(3, 5), 2]]
    def c(g, count):
        return {"point_exact": Fraction(g), "delta_exact": Fraction(0), "count": count, "claimed_below": count}
    outer = [c(-1, 0), c(1, 3)]
    assert checker._decide(comps, outer)[0] != "CERTIFIED"
    assert checker._decide(comps, outer + [c(Fraction(1, 4), 1)])[0] == "CERTIFIED"
