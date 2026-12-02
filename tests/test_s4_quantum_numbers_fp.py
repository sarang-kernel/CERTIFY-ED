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
    logu = np.ldexp(rng.uniform(0.5, 1.0, 300), rng.integers(-1074, 0, 300).astype(np.intc)).tolist()   # C int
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
    """The 3.3.0 evaluation: kappa = 1/sqrt(1 - eta) - 1 rounds to 0, while the bound now keeps
    eta (1 + eta)/(1 - eta)."""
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


def _hi(v):
    return float(np.nextafter(v, np.inf))


def _lo(v):
    return float(np.nextafter(v, -np.inf))


def _replica_bound(s, eta, S2, Sr, g, n, w, cplx):
    """Lemma E in the order of the document, written with np.nextafter (not with the library helpers)."""
    q = _hi(eta / _lo(1.0 - eta))
    one = _hi(1.0 + eta)
    t_s = _hi(2.0 * _hi(s * s) * S2)
    t_k = _hi(_hi(q * one) * S2)
    m = w + n + 4 + (4 if cplx else 0)
    gam = _hi(m * 2.0 ** -53 / _lo(1.0 - m * 2.0 ** -53)) * (2.0 if cplx else 1.0)
    r1 = _hi(_hi(_hi(gam * Sr) * one) * float(g))
    r2 = _hi(_hi(10.0 * g * g * 2.0 ** -53 * Sr) * one)
    return float(_hi(_hi(t_s + t_k) + _hi(r1 + r2))) * (1.0 + 8 * 2.0 ** -53) + 0.0


def test_the_bound_is_pinned_step_by_step():
    """quantum_number_bound equals the written-out evaluation bit for bit on 400 seeded arguments in four regimes (the
    s term, the kappa term or the constants dominating, and mixed), so that a step changed to rounding to nearest, the
    constant of gamma_dot in place of gamma_dot_up, or a norm exchanged is seen (round 13, F24-5)."""
    rng = np.random.default_rng(13)
    for i in range(400):
        regime = i % 4
        g = int(rng.integers(1, 9))
        n = int(rng.integers(g, 10 ** 6 if regime == 2 else 300))
        w = int(rng.integers(1, min(n, 64) + 1))
        cplx = bool(rng.integers(0, 2))
        s = float(rng.uniform(0.05, 0.5)) if regime == 0 else 0.0 if regime == 2 else float(rng.uniform(0, 1e-6))
        eta = (float(rng.uniform(1e-3, 0.5)) if regime == 1 else 0.0 if regime == 2
               else float(10.0 ** -rng.uniform(9, 17)))
        S2 = float(np.ldexp(rng.uniform(0.5, 1.0), int(rng.integers(-20, 20))))
        Sr = S2 if i % 3 else float(S2 * rng.uniform(1.0, 4.0))
        assert quantum_number_bound(s, eta, S2, g, n, w, cplx, S_round=Sr) == \
            _replica_bound(s, eta, S2, Sr, g, n, w, cplx), (i, s, eta, S2, Sr, g, n, w, cplx)


def _replica_lemma5(r, xn, xl, e, Hn, M):
    d = _lo(xl - e)
    den = _lo(d * d) if d > 0 else 0.0
    if not den > 0:
        return math.inf
    num = _hi(_hi(_hi(2.0 * r * xn) * e) + _hi(_hi(_hi(Hn + M) * e) * e))
    return float(_hi(num / den)) * (1.0 + 8 * 2.0 ** -53) + 0.0


def test_the_lemma5_term_is_pinned_step_by_step():
    """theta_source_vs_contracted equals the written-out evaluation of Lemma V bit for bit, for contraction errors
    where the first term, the second term or the denominator dominates (round 13, F24-5)."""
    H = build_bitwise(heisenberg_chain(8))
    for seed in range(6):
        st = _mps_state(100 + seed)
        xl = float(norm2_lower(st.vector))
        for e in (1e-15, 1e-9, 1e-4, 0.3 * xl, 0.999 * xl):
            st.contraction_error = e
            rec = certify_variational(H, st)
            th = rec["theta"]
            M = max(abs(th["lower"]), abs(th["upper"]))
            want = _replica_lemma5(th["residual_radius_stored"], float(norm2_upper(st.vector)), xl, e,
                                   rec["operator"]["norm_upper_bound"], M)
            assert rec["state"]["theta_source_vs_contracted"] == want, (seed, e)


@pytest.mark.parametrize("S_norm", [-1.0, 0.0, 1e-3, math.nan, "2"])
def test_a_given_norm_below_the_entries_or_invalid_is_refused(S_norm):
    """A given S_norm below the largest entry (a lower bound on ||S||_2), negative, nan or not a number gives no
    statement (round 13, F24-2/F24-4); the record names the norm used and that it was given."""
    X = np.eye(4)[:, :2]
    S = sp.diags([0.5, -0.5, 1.5, -1.5]).tocsr()
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Sz", lattice=0.5, S_norm=S_norm, commutation_certified=True)
    assert rec["status"].startswith("NOT-CERTIFIED") and rec["bound"] == math.inf and rec["S_norm_given"]


def test_a_given_norm_is_recorded_and_the_rounding_term_keeps_the_inf_norm():
    X = np.eye(4)[:, :2]
    S = sp.diags([0.5, -0.5, 1.5, -1.5]).tocsr()
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 1e-9, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Sz", lattice=0.5, S_norm=1.5, commutation_certified=True)
    assert rec["S_norm_bound"] == 1.5 and rec["S_norm_given"] and rec["S_hermitian"]
    assert rec["bound"] == quantum_number_bound(1e-9, 0.0, 1.5, 2, 4, 1, False, S_round=inf_norm_upper(S))
    assert rec["status"] == "CERTIFIED"


def test_a_non_hermitian_operator_is_refused():
    X = np.eye(3)[:, :2]
    S = sp.csr_matrix(np.array([[0.5, 1e-3, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 1.0]]))
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Q", lattice=0.5, commutation_certified=True)
    assert rec["status"] == "NOT-CERTIFIED (S not Hermitian)" and not rec["S_hermitian"] and rec["bound"] == math.inf


def test_a_complex_operator_with_real_vectors_uses_the_complex_constant():
    """The flag of the rounding term is complex when S is complex, also for real vectors (round 13, B F24-4)."""
    X = np.eye(2)
    S = sp.csr_matrix(np.array([[0.5, 0.25j], [-0.25j, -0.5]]))
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Q")
    assert rec["bound"] == quantum_number_bound(0.0, 0.0, inf_norm_upper(S), 2, 2, 2, True)


def test_a_dense_operator_is_checked_for_hermiticity():
    """The dense branch of the exact test: a dense non-Hermitian S is refused with a reason, a dense complex Hermitian S
    is accepted (round 13b, B F25-1)."""
    X = np.eye(3)[:, :2]
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    bad = np.array([[0.5, 1e-3, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 1.0]])
    rec = certify_quantum_numbers(ec, X, bad, "Q", lattice=0.5, commutation_certified=True)
    assert rec["status"] == "NOT-CERTIFIED (S not Hermitian)" and "hermitian_part" in rec["reason"]
    good = np.array([[0.5, 0.0, 0.25j], [0.0, -0.5, 0.0], [-0.25j, 0.0, 1.0]])
    rec = certify_quantum_numbers(ec, X, good, "Q")
    assert rec["S_hermitian"] and math.isfinite(rec["bound"])


def test_a_given_norm_below_an_imaginary_entry_is_refused():
    """2 sigma_y: the largest component of an entry is imaginary (2), so S_norm = 1 is refused and 2 accepted."""
    X = np.eye(2)
    S = sp.csr_matrix(np.array([[0.0, -2j], [2j, 0.0]]))
    ec = EigenspaceCertificate([0, 1], [0.0, 0.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    rec = certify_quantum_numbers(ec, X, S, "Y", lattice=1.0, S_norm=1.0, commutation_certified=True)
    assert rec["status"] == "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)" and rec["bound"] == math.inf
    rec = certify_quantum_numbers(ec, X, S, "Y", S_norm=2.0)
    assert rec["status"] == "NOT-CERTIFIED (commutation unverified)" and math.isfinite(rec["bound"])
    assert rec["S_inf_norm_bound"] == inf_norm_upper(S)


def test_the_arguments_of_the_bound_are_converted_upward():
    """A Fraction norm and an np.float32 s: the bound is at least the exact expression at the given values; a negative
    s, S_norm or S_round, also one that rounds to -0.0, gives inf (round 13b, B F25-1, C F25-2, C F25-5)."""
    s, Sr = np.float32(0.1), F(10, 3)
    b = quantum_number_bound(s, 1e-12, 1.0, 2, 10, 3, False, S_round=Sr)
    m = 3 + 10 + 4
    gam = F(m) * UF / (1 - F(m) * UF)
    e = F(1e-12)
    exact = 2 * F(float(s)) ** 2 + e * (1 + e) / (1 - e) + gam * Sr * (1 + e) * 2 + 10 * 4 * UF * Sr * (1 + e)
    assert F(b) >= exact
    for args in ((0.0, 0.0, 1.0, 1, 1, 1, False), (0.0, 0.0, 1.0, 64, 1000, 64, True)):   # 7/5 rounds down in float()
        up_ = quantum_number_bound(*args, S_round=float(np.nextafter(1.4, np.inf)))
        assert quantum_number_bound(*args, S_round=F(7, 5)) == up_ != quantum_number_bound(*args, S_round=1.4)
    tiny_neg = F(-1, 10 ** 400)
    for args in ((-1e-300, 0.0, 1.0, None), (0.0, 0.0, -1.0, None), (0.0, 0.0, 1.0, -1.0), (tiny_neg, 0.0, 1.0, None),
                 (0.0, tiny_neg, 1.0, None), (0.0, 0.0, tiny_neg, None), (0.0, 0.0, 1.0, tiny_neg)):
        assert quantum_number_bound(args[0], args[1], args[2], 1, 1, 1, False, S_round=args[3]) == math.inf


def test_upper_float_refuses_what_it_cannot_bound():
    import decimal

    from certify_ed.fp import upper_float
    assert upper_float(math.nan) == (math.inf, False)
    assert upper_float(np.timedelta64(5, "s")) == (math.inf, False)
    assert upper_float(decimal.Decimal("NaN")) == (math.inf, False)
    assert upper_float(F(-1, 10 ** 400), nonnegative=True) == (math.inf, False)
    assert upper_float(decimal.Decimal("-1E-400"), nonnegative=True) == (math.inf, False)
    assert upper_float(F(-1, 10 ** 400)) == (-0.0, True)                # without the sign test: an upper bound
    with np.errstate(all="raise"):                    # the steps from Omega to +inf and from 0 to 2^-1074 are intended
        assert upper_float(int(OMEGA) + 1) == (math.inf, True) and upper_float(F(OMEGA) + 1) == (math.inf, True)
        assert upper_float(F(1, 10 ** 400)) == (TINY, True) and upper_float(decimal.Decimal("1E-324")) == (TINY, True)
    for d in ("0E+400", "0E-400", "-0E+400", "-0", "0E+999999999999999999"):   # zeros stay out of the shortcut
        assert upper_float(decimal.Decimal(d)) == upper_float(decimal.Decimal(d), nonnegative=True) == (0.0, True)
    assert upper_float(decimal.Decimal("Infinity")) == (math.inf, True)
    assert upper_float(decimal.Decimal("-Infinity")) == (-math.inf, True)
    assert upper_float(decimal.Decimal("-Infinity"), nonnegative=True) == (math.inf, False)
    for d in ("1.8E+308", "1E+308", "1.7976931348623157E+308", "1E-324", "1E-325", "-1E-325", "5E-324", "9E-324",
              "-5E-324", "1E-323"):                                                  # near the edges, both sides
        f, ok = upper_float(decimal.Decimal(d))
        assert ok and (F(f) >= F(d) if math.isfinite(f) else F(d) > F(OMEGA))   # f >= x
        assert float(np.nextafter(f, -np.inf)) < F(d)                            # and f is the least such number
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        f, ok = upper_float(decimal.Decimal("0.1"))
    assert ok and F(f) >= F(1, 10) and float(np.nextafter(f, -np.inf)) < 0.1 <= f


def test_a_decimal_with_a_large_exponent_is_decided_without_a_fraction(monkeypatch):
    """A Fraction of Decimal('1E+999999999999999999') would need 10^(10^18); the adjusted exponent decides such values
    at once (round 13c, A F26-2, B F26-4, C F26-1)."""
    import decimal

    import certify_ed.fp as fp

    def no_fraction(*args):
        raise AssertionError("a Fraction was formed")
    monkeypatch.setattr(fp, "Fraction", no_fraction)
    for d, want, want_nonneg in (("1E+999999999999999999", (math.inf, True), (math.inf, True)),
                                 ("-1E+999999999999999999", (-OMEGA, True), (math.inf, False)),
                                 ("9.9E+309", (math.inf, True), (math.inf, True)),
                                 ("1E-999999999999999999", (TINY, True), (TINY, True)),
                                 ("-1E-999999999999999999", (-0.0, True), (math.inf, False)),
                                 ("-9.9E-326", (-0.0, True), (math.inf, False))):
        assert fp.upper_float(decimal.Decimal(d)) == want
        assert fp.upper_float(decimal.Decimal(d), nonnegative=True) == want_nonneg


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
    """An np.float32 error is converted to binary64 first (exact): without it, NumPy 2 formed sub_down(xl, e) in
    binary32, which rounds xl to binary32 and does not bound xl - e (finding of the independent re-derivation,
    Lemma V)."""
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


@pytest.mark.parametrize("bad", [math.nan, -1e-12, "1e-12", F(-1, 10 ** 400), __import__("decimal").Decimal("-1E-400")])
def test_an_invalid_contraction_error_gives_no_bound_on_the_source(bad):
    """A nan, negative or non-numeric contraction error is recorded as inf with a note, and the Lemma 5 term is inf
    (before: a nan error left no term and the record held nan)."""
    H = build_bitwise(heisenberg_chain(8))
    st = _mps_state(8)
    st.contraction_error = bad
    rec = certify_variational(H, st)
    assert rec["state"]["contraction_error"] == math.inf
    assert rec["state"]["theta_source_vs_contracted"] == math.inf
    assert "not a non-negative real number" in rec["state"]["note"]


@pytest.mark.parametrize("e", [F(1, 3), 2 ** 53 + 1, np.int64(2 ** 53 + 1), np.int64(2 ** 62 + 1),
                               np.uint64(2 ** 64 - 1025), np.uint64(2 ** 53 + 1), np.longdouble(1) / 3,
                               __import__("decimal").Decimal("0.1"), np.array(0.1), np.float32(0.1), np.float16(0.1),
                               0.0, 7])
def test_a_contraction_error_is_converted_upward(e):
    """fp.upper_float through _contraction_error_upper: f >= e exactly, f = e when e is a binary64 number, and NumPy
    integers above 2^53 are stepped up (compared as Python integers, not in binary64)."""
    from certify_ed.variational import _contraction_error_upper
    f, ok = _contraction_error_upper(e)
    x = e[()] if isinstance(e, np.ndarray) else e
    exact = F(int(x)) if isinstance(x, (int, np.integer)) else F(str(x)) if not isinstance(x, (float, np.floating)) \
        else F(float(x)) if np.dtype(type(x)).itemsize <= 8 else None
    assert ok and f >= 0
    if exact is not None:
        assert F(f) >= exact
    else:
        assert f >= x                                             # long double: compared in its own type
    if isinstance(x, (float, np.float16, np.float32, np.float64)):
        assert f == float(x)


@pytest.mark.parametrize("e", [True, np.bool_(False), "1e-12", 1j, None, math.nan, -1e-300, 10 ** 400, -(10 ** 400)])
def test_contraction_errors_outside_the_supported_values(e):
    from certify_ed.variational import _contraction_error_upper
    f, ok = _contraction_error_upper(e)
    if type(e) is int and e > 0:
        assert (f, ok) == (math.inf, True)                        # a vacuous but valid bound
    else:
        assert (f, ok) == (math.inf, False)


def test_the_lemma5_denominator_is_bounded_below():
    """sub_down and mul_down: (xl - e)^2 is bounded below, so that the quotient is bounded above."""
    for xl, e in ((1.0, 1e-3), (1.0, 1.0 - 2.0 ** -52), (2.0 ** -500, 2.0 ** -501)):
        d = float(sub_down(xl, e))
        den = float(mul_down(d, d)) if d > 0 else 0.0
        assert den >= 0 and F(den) <= (F(xl) - F(e)) ** 2
