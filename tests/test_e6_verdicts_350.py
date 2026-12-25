"""Pinning tests for survivors of the E6 run of 3.5.0 whose verdict is 'test gap' or 'soundness-relevant'
(docs/results/E6_verdicts.md, section on run_full_20261224).

Each test kills the mutant named in its comment (module, source line, mutation); experiments/e6_pin_check.py applies the
mutants to a copy of certify_ed and runs this file against each.
"""
import importlib
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

import certify_ed as ce
from certify_ed.basis import CyclicSymmetry
from certify_ed.certify import Claim, Options
from certify_ed.construct import full_state_set
from certify_ed.enclosure import OperatorAdapter, residuals
from certify_ed.fp import U, gamma, gamma_dot, up
from certify_ed.localops import LocalSpace
from certify_ed.spec import ModelSpec
from conftest import needs_flint

CERTIFY = importlib.import_module("certify_ed.certify")
ENC = importlib.import_module("certify_ed.enclosure")
EXACT = importlib.import_module("certify_ed.exact_sectors")
FP = importlib.import_module("certify_ed.fp")
INERTIA = importlib.import_module("certify_ed.inertia")
SECTORS = importlib.import_module("certify_ed.sectors")
U_MIN = Fraction(1, 2 ** 1075)


def _s(cert, sid):
    return next(s for s in cert.statements if s["id"] == sid)


def _g(n):
    """gamma_n exactly."""
    nu = Fraction(n) / 2 ** 53
    return nu / (1 - nu)


# ------------------------------------------------------------------------------------------- su2.py

def test_su2_structural_converts_real_and_imaginary_parts_with_the_same_factor():
    """su2_structural, 'im + Fraction(c.imag) * fg', Mult->Div. In the convention pauli_pm1 the letters x, y, z carry the
    factor 2 and +, - the factor 1; the imaginary parts of the xx and yy couplings cancel those of the +- couplings."""
    loc = LocalSpace.spin_space("1/2", "pauli_pm1")
    spec = ModelSpec.from_static(2, loc, [["zz", [[1.0, 0, 1]]], ["xx", [[-0.5j, 0, 1]]], ["yy", [[-0.5j, 0, 1]]],
                                          ["+-", [[2 + 1j, 0, 1]]], ["-+", [[2 + 1j, 0, 1]]]])
    from certify_ed.su2 import su2_structural
    ok, why = su2_structural(spec)
    assert ok, why


def test_allowed_casimir_values_end_with_the_fully_polarised_multiplet():
    """allowed_casimir_values, 'while s <= smax', LtE->Lt."""
    from certify_ed.su2 import allowed_casimir_values
    assert allowed_casimir_values(ce.heisenberg_chain(4)).tolist() == [0.0, 2.0, 6.0]


# ------------------------------------------------------------------------------------------- certify.py

def test_builder_underflow_terms_against_their_exact_expressions():
    """_builder_underflow_terms, 'geo, p = 0.0, 1.0' (0.0->1.0) and 'div_up(nu, 1.0 - nu)' (1.0->2.0): X and E are at least
    the expressions of Lemma A1' and exceed them by less than 1e-12 relative and three units of the subnormal grid."""
    spec = ModelSpec.from_static(2, LocalSpace.spin_space("1/2", "pauli"), [["zz", [[1.0, 0, 1]]]])      # F = 1
    m, L = 2 ** 40, 2
    X, E = CERTIFY._builder_underflow_terms(spec, m, L)
    geo = 1 + (1 + Fraction(1, 2 ** 53))
    lo = Fraction(m) * geo * U_MIN * Fraction(14142135623730950, 10 ** 16)
    hi = Fraction(m) * geo * U_MIN * Fraction(14142135623730951, 10 ** 16)
    assert lo <= Fraction(X) <= hi * (1 + Fraction(1, 10 ** 12)) + 6 * U_MIN
    e_lo = (1 + _g(m + 1)) * lo + 2 * m * U_MIN * Fraction(14142135623730950, 10 ** 16)
    assert e_lo <= Fraction(E) <= e_lo * (1 + Fraction(1, 10 ** 12)) + 12 * U_MIN


def test_builder_shift_covers_underflow_terms_equal_to_the_allowance(monkeypatch):
    """_builder_shift, 'X <= mul_down(U, min(row, col))', LtE->Lt: at equality the terms lie within the allowance, and the
    shift is the one without them."""
    spec = ce.heisenberg_chain(4)
    base = CERTIFY._builder_shift(spec)
    seen = {}
    real = CERTIFY._builder_underflow_terms
    monkeypatch.setattr(CERTIFY, "_builder_underflow_terms", lambda *a: (0.0, 0.0))
    assert CERTIFY._builder_shift(spec) == base
    op = ce.construct.SpecOperator(spec, full_state_set(spec))
    one = np.ones(op.shape[0])
    m = min(float(np.max(op.abs_matvec(one))), float(np.max(op.abs_rmatvec(one))))
    seen["X"] = float(FP.mul_down(U, m))
    monkeypatch.setattr(CERTIFY, "_builder_underflow_terms", lambda *a: (seen["X"], 0.0))
    assert CERTIFY._builder_shift(spec) == base
    assert real is not CERTIFY._builder_underflow_terms


def _diag_claim(n, idx, kind="lowest", window=None):
    A = np.diag(np.arange(n, dtype=float))
    return ce.Claim(np.array(idx, float), np.eye(n)[:, idx], operator=A, kind=kind, window=window)


class _FakeCounts:
    """inertia_count with prescribed backward errors for chosen calls; the counts are exact for a diagonal matrix."""

    def __init__(self, betas):
        self.betas, self.shifts = list(betas), []

    def __call__(self, A, sigma, **kw):
        self.shifts.append(float(sigma))
        d = np.diag(np.asarray(A.todense() if sp.issparse(A) else A)).real
        b = self.betas[len(self.shifts) - 1] if len(self.shifts) <= len(self.betas) else 0.0
        b = b(float(sigma)) if callable(b) else b
        return INERTIA.InertiaResult(float(sigma), int(np.sum(d < sigma)), float(b), "fake", 0.0, True, "")


def _lowest(fake, eps, monkeypatch):
    """_certify_lowest for the claim {0, 1, 3} on diag(0, ..., 9): 2 is missing below the top claimed value 3."""
    A = np.diag(np.arange(10, dtype=float))
    idx = [0, 1, 3]
    enc = ENC.enclose(OperatorAdapter(A), np.array(idx, float), np.eye(10)[:, idx])
    monkeypatch.setattr(CERTIFY, "inertia_count", fake)
    lo = float(FP.sub_down(3.0, FP.add_up(enc.radius[2], eps)))
    return CERTIFY._certify_lowest(A, np.array(idx, float), enc, Options(), eps), lo


def test_probe_below_the_claim_moves_when_the_backward_error_equals_the_distance(monkeypatch):
    """_below_top, 'r_low.beta + eps_shift < lo_top - s_low', Lt->LtE: a backward error equal to the distance does not
    separate the shift from the enclosure; the probe has to move down, and then finds the missing eigenvalue."""
    first = _FakeCounts([0.0])
    (st, _, _), lo = _lowest(first, 0.0, monkeypatch)
    assert st == "FAILED"
    fake = _FakeCounts([0.0, lambda s: lo - s])
    (st, ev, _), _ = _lowest(fake, 0.0, monkeypatch)
    assert st == "FAILED" and ev["missing_below_top_claim_at_least"] == 1 and len(fake.shifts) == 3


def test_probe_below_the_claim_moves_by_the_sum_of_backward_error_and_model_shift(monkeypatch):
    """_below_top, 'lo_top - 4 * (r_low.beta + eps_shift)', Add->Sub."""
    eps = 1e-3
    fake = _FakeCounts([0.0, 0.1])
    (st, ev, _), lo = _lowest(fake, eps, monkeypatch)
    assert st == "FAILED"
    assert fake.shifts[2] == lo - 4 * (0.1 + eps)


def test_estimate_of_the_next_eigenvalue_of_a_large_sparse_matrix():
    """_estimate_next, 'k=min(k + 6, n - 2)', Add->Sub: ARPACK is asked for more than k values."""
    est = CERTIFY._estimate_next(sp.diags(np.concatenate([np.arange(-90.0, 0.0, 10.0), np.linspace(0, 1, 1591)])).tocsr(), 3)
    assert est is not None and abs(est + 60.0) < 1e-6


def test_window_claim_with_a_missing_interior_eigenvalue_is_refuted():
    """_refute_window, '32.0 * U * scale' (Mult->Div): counts strictly inside the window decide."""
    cert = ce.certify(_diag_claim(10, [3, 4, 6], "window", (2.5, 6.5)))
    s3 = _s(cert, "S3.completeness")
    assert s3["status"] == "FAILED" and s3["evidence"]["missing_at_least"] == 1
    assert s3["evidence"]["count_inside_at_least"] == 4


def test_refuted_window_records_no_eigenvalue_inside_when_there_is_none():
    """_refute_window, 'max(n_in, 0)' (0->1): the recorded lower bound on the count inside the window is true."""
    A = np.diag([0.0, 5.0, 10.0])
    st, ev, _ = CERTIFY._refute_window(A, 1.0, 2.0, 1e-12, 0, Options(), 0.0, {"counts": []})
    assert st == "INCONCLUSIVE" and ev["count_inside_at_least"] == 0


@needs_flint
def test_exact_summary_counts_the_values_outside_multiplets():
    """_exact_statement, 'mu.size - sum(...)', Sub->Add: of the four lowest values of the four-site ring three form a triplet."""
    spec = ce.heisenberg_chain(4)
    H = ce.build_bitwise(spec).toarray().real
    w, V = np.linalg.eigh(H)
    cert = ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, Options(exact_recheck=True))
    summ = next(s["summary"] for s in cert.statements if "exact arithmetic" in s["summary"] and s["status"] == "CERTIFIED")
    assert "4 lowest eigenvalues" in summ
    assert "arithmetic: 1 within their residual radii" in summ


def test_a_target_below_the_residual_allowances_is_not_reported_as_failed():
    """_certify, '(r_.computed - r_.E_norm) / r_.computed', Sub->Add: with the target at the computed residual the rounding
    allowance decides, so the statement is INCONCLUSIVE and not FAILED."""
    rng = np.random.default_rng(5)
    A = rng.standard_normal((40, 40))
    A = A + A.T
    w, V = np.linalg.eigh(A)
    r = residuals(OperatorAdapter(A), w[:1], V[:, :1])
    target = float(r.rel_estimate[0])
    assert 0 < r.E_norm[0] and r.computed[0] > 0
    cert = ce.certify(ce.Claim(w[:1], V[:, :1], operator=A, kind="subset", accuracy_target=target))
    s2 = _s(cert, "S2.eigenpairs")
    assert s2["status"] == "INCONCLUSIVE", s2["summary"]


def test_the_missing_completeness_statement_is_named_for_subset_claims_only():
    """_certify, 'if claim.kind == "subset"', Eq->NotEq."""
    text = "completeness: no claim that other eigenvalues are absent"
    sub = ce.certify(_diag_claim(6, [1, 2], "subset"))
    low = ce.certify(_diag_claim(6, [0, 1], "lowest"))
    assert text in sub.body["not_verified"] and text not in low.body["not_verified"]


def test_vectorless_window_claim_with_underflow_risk_names_the_reason():
    """_certify, 'claim.kind == "window" and underflow', Eq->NotEq: the window claim is refused for the
    underflow risk, and a claim of the lowest eigenvalues without vectors is not checked."""
    A = np.diag([1.0, 2.0, 3.0])
    A[0, 1] = A[1, 0] = 1e-300
    win = _s(ce.certify(ce.Claim(np.array([1.0]), operator=A, kind="window", window=(0.5, 1.5))), "S3.completeness")
    low = _s(ce.certify(ce.Claim(np.array([1.0]), operator=A, kind="lowest")), "S3.completeness")
    assert win["status"] == "INCONCLUSIVE" and win["summary"].startswith("UNDERFLOW_RISK")
    assert low["status"] == "NOT_CHECKED" and low["summary"].startswith("eigenvalue-only claim")


def test_correlation_reason_is_the_one_of_the_open_pair(monkeypatch):
    """_correlations, 'p.get("status") == "INCONCLUSIVE"', Eq->NotEq."""
    import certify_ed.correlations as corr
    pairs = [{"i": 0, "j": 0, "status": "CERTIFIED"}, {"i": 0, "j": 1, "status": "INCONCLUSIVE", "reason": "open pair"}]
    monkeypatch.setattr(corr, "certify_correlations", lambda *a, **k: {"pairs": pairs})
    spec = ce.heisenberg_chain(2)
    out = CERTIFY._correlations(None, None, spec, _diag_claim(4, [0]), {"zz": {"letter": "z", "sites": [0, 1]}}, None)
    assert out["zz"]["reason"].endswith("open pair")


# ------------------------------------------------------------------------------------------- fp.py

def test_modulus_of_small_integers_is_exact():
    """modulus_up, 'm >= 2.0 ** 53', Pow->Mult: integers below 2^53 are binary64 numbers."""
    assert FP.modulus_up(np.array([-200, 107])).tolist() == [200.0, 107.0]


def test_gram_additive_term_against_its_exact_expression():
    """gram_additive_term, 'max(int(g), 1)' (1->2) and 'ldexp(t, -1075)' (1075->1076)."""
    n = 2 ** 30
    exact = n * (1 + _g(n)) * U_MIN
    got = Fraction(FP.gram_additive_term(1, n, False))
    assert exact <= got <= exact * (1 + Fraction(1, 10 ** 12)) + 4 * U_MIN


def test_tiny_bound_covers_the_largest_product_left_out():
    """TINY_BOUND = 2^-966 (966->967): a product computed below 2^-967 can exceed it by u_min."""
    assert Fraction(FP.TINY_BOUND) >= Fraction(1, 2 ** 967) + U_MIN


def test_exact_sum_slack_bounds_the_error_of_its_compensation(monkeypatch):
    """exact_sum, 'slack += abs(c) * 2 * U', Mult->Div: h + e + r with |r| <= slack is the exact sum in every case."""
    seen = []
    real = FP._inside_rounding_interval

    def spy(h, e, slack):
        seen.append((h, e, slack))
        return real(h, e, slack)
    monkeypatch.setattr(FP, "_inside_rounding_interval", spy)
    monkeypatch.setattr(FP, "EXACT_SUM_MIN_TERMS", 3)
    rng = np.random.default_rng(1)
    tight = 0
    for _ in range(4000):
        t = rng.standard_normal(24) * 2.0 ** rng.integers(-60, 60, 24)
        n0 = len(seen)
        FP.exact_sum(t)
        for h, e, slack in seen[n0:]:
            err = abs(sum(map(Fraction, t.tolist())) - Fraction(h) - Fraction(e))
            assert err <= Fraction(slack)
            tight += 4 * err > Fraction(slack)
    assert tight > 0            # the allowance is used: a quarter of it would not do


# ------------------------------------------------------------------------------------------- enclosure.py

def test_spec_operator_adapter_is_complex_for_complex_specs_only():
    """OperatorAdapter, 'op.dtype == np.complex128', Eq->NotEq: the flag selects the constants of complex arithmetic."""
    from certify_ed.construct import SpecOperator
    real = ce.heisenberg_chain(3)
    cplx = ModelSpec.from_static(2, LocalSpace.spin_space("1/2", "pauli"), [["y", [[1.0, 0]]]])
    assert OperatorAdapter(SpecOperator(real, full_state_set(real))).complex is False
    assert OperatorAdapter(SpecOperator(cplx, full_state_set(cplx))).complex is True


def test_norm_of_a_term_by_term_operator_uses_the_roundings_of_its_rows():
    """OperatorAdapter, 'gamma(self.width + 2)' (2->3)."""
    class Op:
        spec = ce.heisenberg_chain(2)
        shape, dtype, rounding_width = (4, 4), np.dtype(float), 2 ** 24

        def abs_matvec(self, x):
            return np.asarray(x) * 1.0
    a = OperatorAdapter(Op())
    assert a._norm == up(1.0) * (1 + gamma(2 ** 24 + 2))


def test_residual_bound_contains_the_additive_term(monkeypatch):
    """residuals, '(R_up + E_up) + residual_additive_term(...)', Add->Sub."""
    monkeypatch.setattr(ENC, "residual_additive_term", lambda *a: 0.5)
    r = residuals(OperatorAdapter(np.diag([1.0, 2.0])), np.array([1.0]), np.eye(2)[:, :1])
    assert r.upper[0] >= 0.5


def test_kato_temple_adds_the_width_of_the_quotient_to_the_residual(monkeypatch):
    """kato_temple, 'r_hat + max(th_hi - th, th - th_lo)', Add->Sub."""
    monkeypatch.setattr(ENC, "rayleigh_interval", lambda *a: (0.875, 1.25, 1.0, 0.5))
    lo, hi, th, r = ENC.kato_temple(OperatorAdapter(np.diag([1.0, 9.0])), np.array([1.0, 0.0]), -10.0, 10.0)
    assert r >= 0.75


# ------------------------------------------------------------------------------------------- inertia.py

def test_sparse_factor_without_unit_diagonal_gives_no_count(monkeypatch):
    """inertia_sparse, 'not all(diag(L) == 1) or triu(L, 1).nnz', Or->And: Sylvester's law is used for a unit triangular L."""
    class Factor:
        perm_r = perm_c = np.arange(2)
        L = sp.csc_matrix(np.array([[2.0, 0.0], [1.0, 1.0]]))
        U = sp.csc_matrix(np.array([[1.0, 0.5], [0.0, 3.0]]))
    monkeypatch.setattr(INERTIA.spla, "splu", lambda *a, **k: Factor())
    assert not INERTIA.inertia_sparse(sp.csc_matrix(np.diag([2.0, 3.0])), 0.0).conclusive


def test_text_of_a_count_has_the_lower_end_first():
    """count_bounds, 'res.sigma - res.beta', Sub->Add: nu bounds the count below sigma - beta from above."""
    r = INERTIA.InertiaResult(1.0, 2, 0.25, "x", 0.0, True, "")
    assert INERTIA.count_bounds(r) == {"at_least_below": "#(lambda < 0.75) <= 2", "at_most_below": "2 <= #(lambda <= 1.25)"}


# ------------------------------------------------------------------------------------------- eigenspace.py

def test_label_bound_of_the_zero_operator_is_zero_and_finite():
    """quantum_number_bound, 'S_norm >= 0.0', GtE->Gt."""
    from certify_ed.eigenspace import quantum_number_bound
    assert math.isfinite(quantum_number_bound(1e-10, 1e-12, 0.0, 2, 8, 1, False))


def test_label_decision_with_one_allowed_value():
    """_label_decision, 'len(av) > 1', Gt->GtE."""
    from certify_ed.eigenspace import _label_decision
    out = _label_decision(np.array([0.75]), 1e-9, None, [0.75])
    assert out["ok"] and out["values"] == [0.75]


# ------------------------------------------------------------------------------------------- sectors.py

def test_orthogonality_audit_allows_for_the_rounding_of_the_products():
    """audit_orthogonality, 'gamma_dot(m, True) * up(...)', Mult->Div."""
    V = sp.identity(64, format="csc")
    a, b = V[:, :32], V[:, 32:]
    got = SECTORS.audit_orthogonality([a, b])
    assert gamma_dot(1, True) * 32 <= got <= gamma_dot(1, True) * 32 * (1 + 1e-9)


def test_label_audit_of_a_large_isometry():
    """audit_label, '(GV - lam * Vd).data' (Sub->Add), the branch for more than 4e7 entries: the spin-flip eigenvalue of the
    symmetric combinations is +1."""
    n = 14
    spec = ce.heisenberg_chain(n)
    s = np.arange(2 ** (n - 1))
    rows = np.concatenate([s, 2 ** n - 1 - s])
    V = sp.csc_matrix((np.full(rows.size, math.sqrt(0.5)), (rows, np.concatenate([s, s]))), shape=(2 ** n, s.size))
    out = SECTORS.audit_label(spec, V, "spin_flip")
    assert out["certified"] and out["eigenvalue"][0] == 1.0


def test_label_audit_of_a_symmetry_of_order_one():
    """audit_label, '0.0 if iso < 1 else inf' (0.0->1.0): the translation of a single site has one eigenvalue."""
    spec = ModelSpec.from_static(1, LocalSpace.spin_space("1/2", "pauli"), [["z", [[1.0, 0]]]])
    out = SECTORS.audit_label(spec, sp.identity(2, format="csc"), "translation")
    assert out["order"] == 1 and out["leakage_bound"] == 0.0 and out["certified"]


# ------------------------------------------------------------------------------------------- exact_sectors.py

def test_order_of_a_cyclic_site_permutation():
    """site_permutation, 'seen, order = set(), 1' (1->2)."""
    assert EXACT.site_permutation(ce.heisenberg_chain(3), [1, 2, 0]).order == 3


def test_finite_group_accepts_the_phase_minus_one():
    """FiniteGroup, 'np.isin(np.round(ph.real), (-1, 1))', drop USub."""
    spec = ce.heisenberg_chain(2)
    g = CyclicSymmetry("parity", 2, lambda s: (s, np.where(s % 2 == 0, 1.0, -1.0).astype(complex)))
    EXACT.FiniteGroup([g], full_state_set(spec))


def test_exact_sector_count_without_a_count_or_with_an_odd_one(monkeypatch):
    """_count_sector_below, 'nu is None or nu % factor', Or->And."""
    Are = np.array([[1, 0], [0, 1]], dtype=object)
    Aim = np.array([[0, 1], [-1, 0]], dtype=object)
    for nu in (None, 3):
        monkeypatch.setattr(EXACT, "inertia_exact", lambda M, nu=nu: (nu, 0, Fraction(0)))
        assert EXACT._count_sector_below(Are, Aim, [1, 1], Fraction(1, 2), 1) == (None, None)


# ------------------------------------------------------------------------------------------- others

def test_product_tolerance_follows_its_formula():
    """product_tolerance, 'gamma(2 * (max_len + 2) + n_terms)' (2->3)."""
    spec = ce.heisenberg_chain(4)
    L, n = 2, spec.n_terms
    assert ce.construct.product_tolerance(spec, 3.0) == gamma(2 * (L + 2) + n) * 3.0 * n


def test_sector_blocks_with_zero_tolerance():
    """_sector_blocks, 'if atol > 0', Gt->GtE: with atol = 0 the sectors are the exact values."""
    from certify_ed.spectrum import _sector_blocks
    out = _sector_blocks(np.diag([1.0, 2.0, 3.0]), [0.5, -0.5, 0.5], 0)
    assert sorted(len(v) for v in out.values()) == [1, 2]


@needs_flint
def test_exact_residual_accepts_factor_entries_up_to_the_grid_limit():
    """residual_inf_norm_exact, '2.0 ** (62 - pL)', Pow->Mult: entries below 2^10 fit the grid."""
    from certify_ed.checker import residual_inf_norm_exact
    L, D = np.array([[1.0, 0.0], [100.0, 1.0]]), np.diag([2.0, -3.0])
    bound, _ = residual_inf_norm_exact(L @ D @ L.T, L, D)
    assert bound == 0.0


@pytest.mark.parametrize("limit", [None, 0])
def test_a_product_of_letters_on_one_site_is_compared_with_its_sum_by_value(limit, monkeypatch):
    """_formal_difference, 'n = a[0] * a[0] + a[1] * a[1]', Add->Sub: with Pauli matrices sigma^x sigma^y = i sigma^z on
    one site, so adding -i sigma^z gives zero, and adding +i sigma^z gives 2 i sigma^z, which is not Hermitian. The
    limit 0 selects the elimination that is used for terms of many letters."""
    from certify_ed import declared
    from certify_ed.localops import LocalSpace
    if limit is not None:
        monkeypatch.setattr(declared, "EXPANSION_MAX", limit)
    for c, hermitian in ((-1.0j, True), (1.0j, False)):
        spec = ce.ModelSpec.from_static(1, LocalSpace.spin_space("1/2", "pauli"), [["xy", [[1.0, 0, 0]]], ["z", [[c, 0]]]])
        assert declared.spec_hermitian(spec) is hermitian


@pytest.mark.parametrize("cplx", [False, True])
def test_residual_entry_count_of_a_wide_row_against_its_exact_expression(cplx):
    """residual_entry_count, '2.0 * g * w', Mult->Div: the term of the w products of E_i, visible in a wide row."""
    from certify_ed.fp import residual_entry_count
    w, u = 1000, Fraction(1, 2**53)
    g = Fraction(gamma_dot(w + 2, cplx))
    gam = lambda m: m * u / (1 - m * u)
    want = ((4 * w + 2 if cplx else w + 1) * (1 + gam(w + 1)) + 2 * g * w * (1 + gam(w)) * (1 + 4 * u)
            + 3 * g * (1 + 4 * u) ** 2 + 2 * (1 + 4 * u))
    assert abs(Fraction(residual_entry_count(w, cplx)) / want - 1) <= 8 * u


# ------------------------------------------------------------------------------- the last survivors of the run

def test_exact_dot_error_where_the_sum_of_the_parts_overflows():
    """exact_dot, '2 * U * abs(re) + 2 * U * abs(im)' (2->3): both parts near the largest binary64 number."""
    from certify_ed.fp import exact_dot
    s, err = exact_dot(np.array([1.0e154 + 0j]), np.array([1.5e154 + 1.5e154j]))
    assert math.isinf(abs(s.real) + abs(s.imag)) and err == 2 * U * abs(s.real) + 2 * U * abs(s.imag)


@pytest.mark.parametrize("n", [1, 7, 10**6])
def test_norm_underflow_term_against_its_exact_expression(n):
    """norm_underflow_term, '1.0 + 2.0 * gamma' (1->2): the square of the term over n 2^-1075."""
    from certify_ed.fp import norm_underflow_term
    ratio = Fraction(norm_underflow_term(n)) ** 2 / (n * Fraction(1, 2**1075))
    assert 1 <= ratio <= (1 + 2 * Fraction(gamma(n + 2)) + 32 * Fraction(U)) ** 2


def test_label_defect_contains_the_error_of_the_root():
    """audit_label, 'root_dev * vf', Mult->Div: the defect is a bound for the exact root, for a V of Frobenius norm 8."""
    from scipy.linalg import qr
    from certify_ed.basis import translation
    from certify_ed.fp import fro_upper, modulus_up
    symmetry_matrix = SECTORS.symmetry_matrix
    spec = ce.heisenberg_chain(6)
    T = symmetry_matrix(full_state_set(spec), translation(spec)).toarray()
    w = np.exp(2j * np.pi / 6)
    P = sum(w ** (-j) * np.linalg.matrix_power(T, j) for j in range(6)) / 6
    q, r, _ = qr(P, pivoting=True)
    V = sp.csc_matrix(q[:, np.abs(np.diag(r)) > 1e-8])
    out = SECTORS.audit_label(spec, V, "translation")
    k, n = out["j_physics"], out["order"]
    roots = np.exp(2j * np.pi * np.arange(n) / n)
    Vd = sp.csr_matrix(V)
    vf = fro_upper(modulus_up(Vd.data))
    d = fro_upper((symmetry_matrix(full_state_set(spec), translation(spec)) @ Vd - roots[k] * Vd).toarray())
    dev, _ = SECTORS._root_bounds(roots, k, n)
    need = Fraction(d) + Fraction(gamma_dot(4, True)) * 2 * Fraction(vf) + Fraction(dev) * Fraction(vf)
    assert out["certified"] and vf > 2 and Fraction(out["defect_upper"]) >= need * (1 - 4 * Fraction(U))


def test_label_audit_refuses_an_isometry_defect_of_one(monkeypatch):
    """audit_label, '0.0 if iso < 1 else inf', Lt->LtE: a defect of 1 leaves V without a lower singular value."""
    import certify_ed.fp as fp
    spec = ModelSpec.from_static(1, LocalSpace.spin_space("1/2", "pauli"), [["z", [[1.0, 0]]]])
    monkeypatch.setattr(fp, "up", lambda x: 1.0)
    out = SECTORS.audit_label(spec, sp.identity(2, format="csc"), "translation")
    assert out["isometry_defect_upper"] == 1.0 and not out["certified"]


def test_plan_points_brackets_a_multiplet_at_the_top_tightly():
    """_plan_points, 'if m >= 2' for the last component (2->3): a point next to the pair besides the one half way."""
    from certify_ed.checker import _plan_points
    comps = [(Fraction(0), Fraction(1, 10**9), 2)]
    above = [g for g, k in _plan_points(comps, 1.0) if k == 2]
    assert len(above) == 2 and min(above) < Fraction(1, 100) < max(above)


def test_next_eigenvalue_bound_of_the_exact_check_is_below_the_point():
    """_decide, 'point_exact - delta_exact', Sub->Add: with counts that hold up to delta the bound is point - delta."""
    from certify_ed.checker import _decide
    counts = [{"point": 1.0, "point_exact": Fraction(1), "delta_exact": Fraction(1, 4), "delta": 0.25, "count": 1,
               "claimed_below": 1}]
    status, _, low = _decide([(Fraction(0), Fraction(1, 100), 1)], counts)
    assert status == "CERTIFIED" and 0.75 * (1 - 4 * U) <= low <= 0.75


@needs_flint
def test_exact_matrix_of_a_term_with_one_fermion_operator():
    """exact_matrix, '_popcount(side) % 2 == 1', Eq->NotEq: two reversed signs cancel, one does not."""
    from certify_ed.checker import exact_matrix
    spec = ModelSpec.from_static(3, LocalSpace.fermion_space(), [["+", [[1.0, 2]]], ["-", [[1.0, 2]]]])
    M = exact_matrix(spec)
    E = sp.csr_matrix(([float(Fraction(int(x)) * 1 / M.den) for x in M.re], (M.rows, M.cols)), shape=(8, 8))
    assert np.array_equal(E.toarray(), ce.build_bitwise(spec).toarray())


def test_u1_state_set_takes_combinations_for_qubits_only(monkeypatch):
    """u1_state_set, 'q == 2 and 2 ** N > 2 ** 24' (And->Or, 2->3): the list of combinations is for large q = 2 only."""
    import certify_ed.basis as basis
    from types import SimpleNamespace

    class Combinations(Exception):
        pass

    class Digits(Exception):
        pass

    def raiser(exc):
        def f(*a, **k):
            raise exc
        return f
    monkeypatch.setattr(basis, "itertools", SimpleNamespace(combinations=raiser(Combinations)))
    monkeypatch.setattr(basis, "digit_sum", raiser(Digits))
    for q, n, exc in ((2, 26, Combinations), (2, 6, Digits), (3, 25, Digits)):
        with pytest.raises(exc):
            basis.u1_state_set(SimpleNamespace(q=q, n_sites=n), 1)


@needs_flint
def test_s8_summary_counts_the_exactly_degenerate_clusters():
    """certify, 'n_eq = sum(... == "CERTIFIED" and x.get("equal"))', Eq->NotEq."""
    spec = ce.heisenberg_chain(4)
    w, V = np.linalg.eigh(ce.build_bitwise(spec).toarray())            # levels -2, -1, -1, -1, 0, ...
    cert = ce.certify(Claim(w[:4], V[:, :4], kind="lowest"), spec, Options(eigenspaces="all", exact_recheck=True))
    s8 = cert.statement("S8.degeneracy")
    n = sum(c["exact_bracket"]["status"] == "CERTIFIED" and bool(c["exact_bracket"]["equal"]) for c in s8["evidence"]["clusters"]
            if "exact_bracket" in c)
    assert n >= 1 and f"{n} cluster(s) exactly degenerate, 0 not degenerate" in s8["summary"]


def test_a_term_with_coupling_zero_does_not_leave_the_state_set():
    """build_bitwise, 'return_leak and c != 0' (0->1)."""
    spec = ModelSpec.from_static(2, LocalSpace.spin_space("1/2", "pauli"), [["zz", [[1.0, 0, 1]]], ["x", [[0.0, 0]]]])
    st = ce.basis.u1_state_set(spec, 1)
    _, leak = ce.build_bitwise(spec, st, return_leak=True)
    assert leak == 0.0


def test_a_kato_temple_interval_wider_than_the_residual_interval_is_left_out(monkeypatch):
    """certify, 'upper - lower < 2 * radius', Mult->Div."""
    A = np.diag([0.0, 1.0, 5.0])
    claim = Claim(np.array([0.0]), np.eye(3)[:, :1], operator=A, kind="lowest")
    kt = ce.certify(claim, None, Options()).body["kato_temple"]
    monkeypatch.setattr(CERTIFY, "kato_temple", lambda *a, **k: (-0.5, 0.5, 0.0, 0.0))
    assert ce.certify(claim, None, Options()).body["kato_temple"] in (None, []) and kt is not None


def test_square_lattice_couplings_scale_with_the_exchange():
    """heisenberg_square, '0.5 * Jr' of the '+-' terms, Mult->Div."""
    spec = ce.heisenberg_square(4, 4, J=3.0, J2=0.5)
    got = {(t.op, complex(c)) for t in spec.terms for c, _ in t.couplings}
    assert got == {("+-", 1.5), ("-+", 1.5), ("zz", 3.0), ("+-", 0.25), ("-+", 0.25), ("zz", 0.5)}
