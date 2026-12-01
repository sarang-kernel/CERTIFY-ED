"""The S4 quantum-number bound and the Lemma 5 term of the variational record, evaluated upward (3.3.1.dev0;
docs/proofs/s4_quantum-numbers.md, UNVERIFIED until Sarang's check, D-12).

Checked in exact rational arithmetic (fractions.Fraction): the one-step helpers of fp (Lemma N), the upper constant
gamma_dot_up (Lemma G), the quotient eta/(1 - eta) = 2 kappa + kappa^2 formed upward (Lemma Q; kappa = 1/sqrt(1 - eta)
- 1 rounded to nearest is 0 below eta = 2^-54), quantum_number_bound (Lemma E: at least the exact expression) and the
Lemma 5 term theta_source_vs_contracted of variational.certify_variational (Lemma V).
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.sparse as sp

from certify_ed.construct import build_bitwise
from certify_ed.eigenspace import EigenspaceCertificate, certify_quantum_numbers, quantum_number_bound
from certify_ed.fp import (add_down, add_up, div_up, gamma_dot, gamma_dot_up, inf_norm_upper, mul_down, mul_up,
                           norm2_lower, norm2_upper, sub_down)
from certify_ed.spec import heisenberg_chain
from certify_ed.variational import certify_variational, state_from_mps

OMEGA = float(np.finfo(float).max)
TINY = 2.0 ** -1074
UF = F(1, 2 ** 53)


def _finite_floats(rng, k):
    """k finite binary64 numbers of both signs, uniform over the bit patterns (subnormals and huge values included)."""
    bits = rng.integers(0, 0x7FF0000000000000, size=k, dtype=np.uint64)
    return bits.view(np.float64) * rng.choice([-1.0, 1.0], k)


def _eta_cases(rng):
    special = [0.0, TINY, 2.0 ** -1022, 2.0 ** -600, 2.0 ** -60, 2.0 ** -55, 2.0 ** -54, 2.0 ** -53, 2.0 ** -52,
               1e-17, 1e-16, 1e-8, 0.1, 0.25, 0.5, 0.75, 1.0 - 2.0 ** -30, 1.0 - 2.0 ** -52, 1.0 - 2.0 ** -53]
    special += [float(np.nextafter(x, np.inf)) for x in special if x < 1.0 - 2.0 ** -53]
    uni = rng.uniform(0.0, 1.0, 300).tolist()
    logu = np.ldexp(rng.uniform(0.5, 1.0, 300), rng.integers(-1074, 0, 300)).tolist()
    return [x for x in special + uni + logu if 0.0 <= x < 1.0]


# ------------------------------------------------------------------------------- Lemma N: one step per operation

@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_one_step_helpers_bound_the_exact_results():
    rng = np.random.default_rng(20261201)
    a, b = _finite_floats(rng, 3000), _finite_floats(rng, 3000)
    for x, y in zip(a.tolist(), b.tolist()):
        p, s = F(x) * F(y), F(x) + F(y)
        hi, lo = float(mul_up(x, y)), float(mul_down(x, y))
        assert (hi == math.inf or F(hi) >= p) and (lo == -math.inf or F(lo) <= p)
        if y != 0:
            d = float(div_up(x, y))
            assert d == math.inf or F(d) >= F(x) / F(y)
        su, sd = float(add_up(x, y)), float(add_down(x, y))
        assert (su == math.inf or F(su) >= s) and (sd == -math.inf or F(sd) <= s)
    # an underflowing and an overflowing product are still bounded
    assert float(mul_up(2.0 ** -600, 2.0 ** -600)) == TINY and float(mul_down(2.0 ** -600, 2.0 ** -600)) == -TINY
    assert float(mul_up(2.0 ** 600, 2.0 ** 600)) == math.inf and float(mul_down(2.0 ** 600, 2.0 ** 600)) == OMEGA


def test_gamma_dot_up_bounds_the_exact_constant():
    rng = np.random.default_rng(3)
    for n in [1, 2, 3, 7, 100, 4096, 10 ** 6, 2 ** 30, 2 ** 40] + rng.integers(1, 2 ** 45, 200).tolist():
        for cplx in (False, True):
            m = n + 4 if cplx else n
            exact = F(m) * UF / (1 - F(m) * UF) * (2 if cplx else 1)
            g = gamma_dot_up(n, cplx)
            assert F(g) >= exact and g > gamma_dot(n, cplx) and F(g) <= exact * (1 + 8 * UF)
    with pytest.raises(ValueError):
        gamma_dot_up(2 ** 52, False)


# ------------------------------------------------------------------------------- Lemma Q: 2 kappa + kappa^2 upward

def test_the_kappa_term_is_bounded_without_cancellation():
    """q = div_up(eta, sub_down(1, eta)) >= eta/(1 - eta) = (1 + kappa)^2 - 1 = 2 kappa + kappa^2, within 8u."""
    rng = np.random.default_rng(11)
    for eta in _eta_cases(rng):
        exact = F(eta) / (1 - F(eta))
        q = float(div_up(eta, sub_down(1.0, eta)))
        assert math.isfinite(q) and F(q) >= exact, eta
        assert F(q) <= exact * (1 + 8 * UF) + 2 * F(TINY), eta


def test_kappa_rounded_to_nearest_loses_the_term_below_2_to_minus_54():
    """The 3.3.0 evaluation: kappa = 1/sqrt(1 - eta) - 1 rounds to 0, while the bound now keeps eta (1 + eta)/(1 - eta)."""
    for eta in (2.0 ** -60, 2.0 ** -55, 1e-17):
        assert 1.0 / math.sqrt(1.0 - eta) - 1.0 == 0.0
        b0 = quantum_number_bound(0.0, 0.0, 1.0, 1, 1, 1, False)
        b = quantum_number_bound(0.0, eta, 1.0, 1, 1, 1, False)
        assert F(b) - F(b0) >= F(eta) * (1 + F(eta)) / (1 - F(eta)) - 8 * UF * F(b0)


@pytest.mark.parametrize("eta", [1.0, 1.5, -1e-300, math.inf, math.nan])
def test_the_bound_outside_the_range_of_eta_is_inf(eta):
    assert quantum_number_bound(0.1, eta, 1.0, 1, 1, 1, False) == math.inf


# ------------------------------------------------------------------------------- Lemma E: the bound upward

def _exact_expression(s, eta, S_norm, g, n, width, cplx):
    m = width + n + 4 + (4 if cplx else 0)
    gam = F(m) * UF / (1 - F(m) * UF) * (2 if cplx else 1)
    s, e, S = F(s), F(eta), F(S_norm)
    return 2 * s * s * S + e * (1 + e) / (1 - e) * S + gam * S * (1 + e) * g + 10 * g * g * UF * S * (1 + e)


def test_quantum_number_bound_is_at_least_the_exact_expression():
    rng = np.random.default_rng(5)
    cases = [(0.0, 1e-17, 1.0, 1, 1, 1, False), (0.0, 2.0 ** -60, 1.0, 1, 1, 1, False),
             (0.0, 0.0, 1.0, 1, 1, 1, True), (1e-9, 1e-15, 2.0, 2, 4, 2, False), (0.5, 0.5, 1e10, 8, 64, 8, True),
             (0.999, 1.0 - 2.0 ** -53, 1.0, 1, 1, 1, False)]
    for _ in range(400):
        g = int(rng.integers(1, 9))
        n = int(rng.integers(g, 300))
        cases.append((float(rng.uniform(0, 1) * 10.0 ** -rng.integers(0, 12)),
                      float(rng.uniform(0, 0.9) * 10.0 ** -rng.integers(0, 18)),
                      float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-40, 40)))),
                      g, n, int(rng.integers(1, n + 1)), bool(rng.integers(0, 2))))
    for s, eta, S_norm, g, n, width, cplx in cases:
        b = quantum_number_bound(s, eta, S_norm, g, n, width, cplx)
        E = _exact_expression(s, eta, S_norm, g, n, width, cplx)
        assert math.isfinite(b) and F(b) >= E
        assert F(b) <= E * (1 + 32 * UF)                       # and not far above it (tightness, not soundness)


def test_quantum_number_bound_not_finite_gives_inf():
    assert quantum_number_bound(0.0, 0.0, math.inf, 1, 1, 1, False) == math.inf
    assert quantum_number_bound(0.0, 0.0, math.nan, 1, 1, 1, False) == math.inf


def test_certify_quantum_numbers_uses_the_upward_bound():
    X = np.eye(5)[:, :2]
    S = sp.diags([0.5, -0.5, 1.5, -1.5, 0.0]).tocsr()
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 2.0 ** -60, 1e-9, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Sz", lattice=0.5, commutation_certified=True)
    assert rec["bound"] == quantum_number_bound(1e-9, 2.0 ** -60, inf_norm_upper(S), 2, 5, 1, False)
    assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [-0.5, 0.5]


# ------------------------------------------------------------------------------- Lemma V: Lemma 5 of E-05

def test_the_lemma5_term_is_at_least_the_exact_expression():
    """theta_source_vs_contracted >= (2 r ||x|| e + (||H|| + max|theta|) e^2) / (||x||_lo - e)^2 in exact arithmetic,
    with the quantities of the record (an MPS of bond dimension 3, its contraction error and a raised one, 1e-3)."""
    H = build_bitwise(heisenberg_chain(8))
    rng = np.random.default_rng(6)
    tens = [rng.standard_normal((1, 2, 3))] + [rng.standard_normal((3, 2, 3)) for _ in range(6)]
    tens += [rng.standard_normal((3, 2, 1))]
    st = state_from_mps(tens)
    for e in (st.contraction_error, 1e-3):
        st.contraction_error = e
        rec = certify_variational(H, st)
        dth = rec["state"]["theta_source_vs_contracted"]
        th = rec["theta"]
        xn, xl = float(norm2_upper(st.vector)), float(norm2_lower(st.vector))
        Hn = rec["operator"]["norm_upper_bound"]
        M = max(abs(th["lower"]), abs(th["upper"]))
        exact = (2 * F(th["residual_radius_stored"]) * F(xn) * F(e) + (F(Hn) + F(M)) * F(e) ** 2) / (F(xl) - F(e)) ** 2
        assert math.isfinite(dth) and F(dth) >= exact
        assert F(dth) <= exact * (1 + 32 * UF)


def _mps_state(seed):
    rng = np.random.default_rng(seed)
    tens = [rng.standard_normal((1, 2, 3))] + [rng.standard_normal((3, 2, 3)) for _ in range(6)]
    tens += [rng.standard_normal((3, 2, 1))]
    return state_from_mps(tens)


def test_a_float32_contraction_error_is_converted_before_lemma5():
    """An np.float32 error is converted to binary64 first (exact): without it, NumPy 2 formed sub_down(xl, e) in binary32,
    which rounds xl to binary32 and does not bound xl - e (finding of the independent re-derivation, Lemma V)."""
    H = build_bitwise(heisenberg_chain(8))
    st = _mps_state(7)
    xl = float(norm2_lower(st.vector))
    e32 = np.float32(xl) * np.float32(1 - 2.0 ** -20)           # a binary32 error a few binary32 steps below xl
    e32 = np.nextafter(e32, np.float32(0))
    st.contraction_error = e32
    rec = certify_variational(H, st)
    e = float(e32)
    assert rec["state"]["contraction_error"] == e and xl > e
    dth = rec["state"]["theta_source_vs_contracted"]
    th = rec["theta"]
    xn = float(norm2_upper(st.vector))
    M = max(abs(th["lower"]), abs(th["upper"]))
    exact = ((2 * F(th["residual_radius_stored"]) * F(xn) * F(e) + (F(rec["operator"]["norm_upper_bound"]) + F(M))
              * F(e) ** 2) / (F(xl) - F(e)) ** 2)
    assert dth == math.inf or F(dth) >= exact


@pytest.mark.parametrize("bad", [math.nan, -1e-12, "1e-12"])
def test_an_invalid_contraction_error_gives_no_bound_on_the_source(bad):
    """A nan, negative or non-numeric contraction error is recorded as inf with a note, and the Lemma 5 term is inf
    (before: a nan error left no term and the record held nan)."""
    H = build_bitwise(heisenberg_chain(8))
    st = _mps_state(8)
    st.contraction_error = bad
    rec = certify_variational(H, st)
    assert rec["state"]["contraction_error"] == math.inf
    assert rec["state"]["theta_source_vs_contracted"] == math.inf
    assert "not a non-negative number" in rec["state"]["note"]


def test_a_wider_contraction_error_is_stepped_up():
    from certify_ed.variational import _contraction_error_upper
    e = F(1, 3)
    f, ok = _contraction_error_upper(e)
    assert ok and F(f) >= e and float(e) <= f
    assert _contraction_error_upper(np.float32(0.1)) == (float(np.float32(0.1)), True)
    assert _contraction_error_upper(10 ** 400) == (math.inf, True)
    assert _contraction_error_upper(0.0) == (0.0, True)


def test_the_lemma5_denominator_is_bounded_below():
    """sub_down and mul_down: (xl - e)^2 is bounded below, so that the quotient is bounded above."""
    for xl, e in ((1.0, 1e-3), (1.0, 1.0 - 2.0 ** -52), (2.0 ** -500, 2.0 ** -501)):
        d = float(sub_down(xl, e))
        den = float(mul_down(d, d)) if d > 0 else 0.0
        assert den >= 0 and F(den) <= (F(xl) - F(e)) ** 2
