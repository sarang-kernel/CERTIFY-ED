"""Tests for the gaps that a mutation sample of 400 found on 23 December 2026 (E6, seed 777; docs/results/E6_verdicts.md).
Each test names the site whose mutant survived."""
import math
import types
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

import certify_ed as ce
from certify_ed import checker, enclosure, fp, inertia
from certify_ed.localops import LocalSpace
from certify_ed.spec import ModelSpec, bose_hubbard_chain, heisenberg_chain, spinless_fermion_chain


@pytest.mark.parametrize("string", ["lower", "higher"])
def test_exact_matrix_has_the_fermion_signs_of_the_build(string):
    """checker.py, side of the sign string: s >> (N - site)."""
    N = 4
    t = [[0.5 + 0.25 * i, i, j] for i, j in ((0, 1), (0, 2), (1, 3), (0, 3))]
    spec = ModelSpec.from_static(N, LocalSpace.fermion_space(string),
                                 [["+-", t], ["-+", [[-c, i, j] for c, i, j in t]], ["nn", [[1.0, 0, 3]]]])
    assert np.array_equal(checker.exact_dense(checker.exact_matrix(spec)), ce.build_bitwise(spec).toarray())


@pytest.mark.parametrize("N", [4, 5])
def test_translation_of_fermions_commutes_with_a_ring(N):
    """basis.py, translation: the sign (-1)^((n_f - 1) n_last)."""
    from certify_ed.basis import translation
    spec = spinless_fermion_chain(N, t=1.0, V=0.5, boundary="periodic")
    H = ce.build_bitwise(spec).toarray()
    G = translation(spec)
    s = spec.dim - 1 - np.arange(spec.dim)                    # state of row i (descending order)
    s2, ph = G.apply(s)
    T = np.zeros_like(H, dtype=complex)
    T[spec.dim - 1 - s2, np.arange(spec.dim)] = ph
    assert np.allclose(T @ T.conj().T, np.eye(spec.dim)) and np.allclose(T @ H, H @ T)
    assert any(p < 0 for p in np.real(ph))


def test_bose_hubbard_energy_of_two_bosons_on_a_site():
    """spec.py, bose_hubbard_chain: U/2 n (n - 1), with a U for which U/2 and 1/(2U) differ."""
    H = ce.build_bitwise(bose_hubbard_chain(1, 3, t=0.0, U=3.0)).toarray()
    assert sorted(np.diag(H)) == [0.0, 0.0, 3.0, 9.0]


@pytest.mark.parametrize("sps,spin", [(2, "1/2"), (3, "1"), (5, "2")])
def test_spin_of_a_quspin_basis(sps, spin):
    """spec.py, local_space_from_quspin_basis: S = (sps - 1)/2 for whole spins."""
    from certify_ed.spec import local_space_from_quspin_basis
    basis = type("spin_basis_1d", (), {})()
    basis.sps, basis._pauli = sps, 0
    got = local_space_from_quspin_basis(basis)
    assert got.q == sps and Fraction(got.spin) == Fraction(spin)


def test_rayleigh_interval_takes_every_corner(monkeypatch):
    """enclosure.py, rayleigh_interval: the interval contains (num + a)/(den + b) for all |a| <= num_err, |b| <= den_err."""
    A = np.diag([1.0, 2.0])
    x = np.array([1.0, 0.5])
    for num in (1.0, -1.0, 0.05, -0.05):
        vals = iter([(num, 0.1), (1.0, 0.25)])
        monkeypatch.setattr(enclosure, "exact_dot", lambda a, b: next(vals))
        lo, hi, _th, _r = enclosure.rayleigh_interval(enclosure.OperatorAdapter(A), x)
        for a in (-0.1, 0.1):
            for b in (-0.25, 0.25):
                assert lo <= (num + a) / (1.0 + b) <= hi


def test_radius_uses_the_complex_term_for_complex_vectors(monkeypatch):
    """enclosure.py, residuals: adapter.complex or cplx_x in the additive term."""
    seen = []
    keep = enclosure.residual_additive_term
    monkeypatch.setattr(enclosure, "residual_additive_term", lambda n, w, c: seen.append(bool(c)) or keep(n, w, c))
    A = np.diag([1.0, 2.0])
    for X, c in ((np.eye(2)[:, :1], False), (1j * np.eye(2)[:, :1], True)):
        seen.clear()
        enclosure.residuals(enclosure.OperatorAdapter(A), np.array([1.0]), X)
        assert seen and all(s is c for s in seen)


def test_factor_grid_refuses_entries_beyond_64_bits():
    """checker.py, residual_inf_norm_exact: |lu| < 2^(62 - pL)."""
    pytest.importorskip("flint")
    with pytest.raises(ValueError, match="too large"):
        checker.residual_inf_norm_exact(np.eye(2), np.array([[1.0, 0.0], [2.0 ** 11, 1.0]]), np.eye(2))


def test_exact_residual_norm_does_not_depend_on_the_row_blocks():
    """checker.py, inertia_exact: the row sums of each block of the exact residual."""
    pytest.importorskip("flint")
    rng = np.random.default_rng(0)
    for n in (2, 5, 9):
        M = rng.integers(-10 ** 9, 10 ** 9, (n, n))
        M = np.array((M + M.T).tolist(), dtype=object)
        ref = checker.inertia_exact(M, rows_per_block=n)
        assert ref[2] > 0
        for b in (1, 2, 3):
            assert checker.inertia_exact(M, rows_per_block=b) == ref


def test_level_enclosures_from_counts_include_the_backward_error():
    """checker.py, _decide: the ends of a level enclosure are point -+ delta."""
    F = Fraction
    comps = [(F(0), F(0), 2)]
    counts = [{"point_exact": F(-1), "delta_exact": F(1, 4), "count": 0, "claimed_below": 0},
              {"point_exact": F(1), "delta_exact": F(1, 4), "count": 2, "claimed_below": 2}]
    st, enc, _ = checker._decide(comps, counts)
    assert st == "CERTIFIED" and enc[0]["lower"] <= -1.25 and enc[0]["upper"] >= 1.25


def test_dense_backward_error_has_the_term_of_the_shifted_diagonal(monkeypatch):
    """inertia.py, inertia_dense: 2 u max |S_ii| for the rounding of A - sigma I."""
    monkeypatch.setattr(inertia, "fro_upper", lambda M: 0.0)
    r = inertia.inertia_dense(np.diag([4.0, -1.0]), 1.0)
    assert 2 * 3 * fp.U <= r.beta <= 2 * 3 * fp.U * (1 + 1e-12)


def test_underflow_terms_of_the_build_use_an_upper_bound_of_the_amplitude(monkeypatch):
    """certify.py, _builder_underflow_terms: the factor 1 + 2u."""
    import sys
    cm = sys.modules["certify_ed.certify"]
    seen = []
    keep = fp.mul_up
    monkeypatch.setattr(fp, "mul_up", lambda a, b: seen.append(b) or keep(a, b))
    cm._builder_underflow_terms(heisenberg_chain(4), 3, 2)
    assert seen[0] == 1.0 + 2.0 * fp.U


def test_the_cascade_adds_a_slack_for_every_correction(monkeypatch):
    """fp.py, exact summation: slack grows by at least u |c| for each term of the cascade beyond the second."""
    seen = {}
    monkeypatch.setattr(fp, "_inside_rounding_interval", lambda h, e, slack: seen.update(slack=slack) or True)
    n = 40000
    t = np.tile([1.0, 2.0 ** -53, 2.0 ** -106, 2.0 ** -159], n // 4)
    name = next(k for k, v in vars(fp).items() if isinstance(v, types.FunctionType) and "EXACT_SUM_MIN_TERMS" in
                v.__code__.co_names and "_two_sum_seq" in v.__code__.co_names)
    monkeypatch.setattr(fp, "EXACT_SUM_MIN_TERMS", 1)
    try:
        getattr(fp, name)(t)
    except TypeError:
        getattr(fp, name)(t, 3)
    assert "slack" not in seen or seen["slack"] < 2.0 ** -20     # a slack divided by u would be about 2^52


def test_a_norm_below_one_is_accepted_for_a_small_operator():
    """eigenspace.py, _entry_bound_below: the largest component of an entry, not at least 1."""
    from certify_ed.eigenspace import certify_eigenspace, certify_quantum_numbers
    x = np.eye(2)[:, :1]
    ec = certify_eigenspace(x, [0], np.array([0.0]), 1e-12, 1e-15, 1.0)
    rec = certify_quantum_numbers(ec, x, 0.125 * np.eye(2), "S", 0.125, commutation_certified=True)
    assert rec["status"] == "CERTIFIED"
