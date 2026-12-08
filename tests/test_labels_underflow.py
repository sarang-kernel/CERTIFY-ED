"""Exact label decisions, the commutator bound in any range and the formation of X^H S X (3.4.0.dev0;
docs/proofs/labels_underflow.md, Lemmas X, A, I, K and F; UNVERIFIED until Sarang's check, D-12)."""
import decimal
import math
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.sparse as sp

from certify_ed import davis_kahan as dk
from certify_ed import fp
from certify_ed.davis_kahan import approximate_symmetry_label, commutator_bound
from certify_ed.eigenspace import EigenspaceCertificate, _exact_real, _label_decision, certify_quantum_numbers

TINY = 2.0 ** -1074


def _ec(g=1, sep=1.0):
    return EigenspaceCertificate(list(range(g)), [0.0] * g, sep, 0.0, 0.0, 0.0, 0.0)


def _old(est, B, lattice=None, values=None):
    """The 3.3.1 binary64 decision."""
    est = np.asarray(est, dtype=float)
    if values is not None:
        av = np.asarray(values, dtype=float)
        snapped = av[np.argmin(np.abs(est[:, None] - av[None, :]), axis=1)]
        half = np.min(np.diff(np.sort(av))) / 2 if av.size > 1 else np.inf
        return bool(B < half and np.all(np.abs(snapped - est) <= B)), snapped.tolist()
    snapped = np.round(est / lattice) * lattice
    return bool(B < lattice / 2 and np.all(np.abs(snapped - est) <= B)), snapped.tolist()


# ------------------------------------------------------------------------------------------------------ Lemma X

@pytest.mark.parametrize("L", [F(1, 3), F(1, 10), decimal.Decimal("0.1"), 0.1, 0.5, 1.0, F(7, 4)])
def test_the_decision_is_exact_next_to_its_boundaries(L):
    """For a label k L and a computed value e beside it, the least binary64 B >= |kL - e| is accepted (when below L/2),
    the binary64 number below it refused; B = L/2 is refused."""
    Lf = F(L)
    for k in (-7, 0, 3, 11):
        lab = k * Lf
        for d in (F(1, 7) * Lf, Lf / 3, F(2, 5) * Lf):
            e = float(lab + d)
            dist = abs(F(e) - lab)
            B = float(dist)
            Bin = B if F(B) >= dist else float(np.nextafter(B, np.inf))
            Bout = float(np.nextafter(Bin, -np.inf))
            dec = _label_decision([e], Bin, lattice=L)
            assert dec["ok"] == (F(Bin) < Lf / 2) and dec["exact"] == [lab]
            assert not _label_decision([e], Bout, lattice=L)["ok"]
        if F(float(Lf / 2)) == Lf / 2:
            assert not _label_decision([float(lab)], float(Lf / 2), lattice=L)["ok"]       # B = L/2: refused


def test_a_lattice_point_that_is_not_binary64_is_recorded_exactly():
    rec = certify_quantum_numbers(_ec(), np.eye(1), sp.diags([1 / 3]), "Q", lattice=F(1, 3), commutation_certified=True)
    assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [1 / 3]
    assert rec["certified_values_exact"] == ["1/3"]
    rec = certify_quantum_numbers(_ec(), np.eye(1), sp.diags([0.5]), "Q", lattice=0.5, commutation_certified=True)
    assert rec["certified_values"] == [0.5] and "certified_values_exact" not in rec


def test_the_3_3_1_decision_on_the_float_lattice_0_1_reported_a_value_that_is_not_a_lattice_point():
    """est = fl(3 * 0.1) lies 2.8e-17 above 3 L (L the binary64 number 0.1): with B = 1e-17 the 3.3.1 code certified
    0.30000000000000004 (|snapped - est| = 0 in binary64); the exact decision refuses."""
    e, B = 3 * 0.1, 1e-17
    assert _old([e], B, lattice=0.1) == (True, [e])
    dec = _label_decision([e], B, lattice=0.1)
    assert not dec["ok"] and abs(F(e) - 3 * F(0.1)) > F(B)


def test_the_3_3_1_decision_on_allowed_values_accepted_a_rounded_distance():
    """Allowed values {v, 5} with v < 0 < e: the binary64 difference e - v rounds below the exact one, so with B that
    rounded difference the 3.3.1 code accepted the label v; the exact decision refuses it (|v - e| > B)."""
    e, v = 1.0409735239361948e-17, -2.63623591732438e-21
    B = e - v
    assert F(B) < F(e) - F(v)
    assert _old([e], B, values=[v, 5.0]) == (True, [v])
    assert not _label_decision([e], B, allowed_values=[v, 5.0])["ok"]
    assert _label_decision([e], float(np.nextafter(B, np.inf)), allowed_values=[v, 5.0])["ok"]


def test_the_decisions_on_one_half_one_and_casimir_values_equal_those_of_3_3_1():
    rng = np.random.default_rng(3)
    cas = [s * (s + 1) for s in np.arange(0, 6, 0.5)]
    for _ in range(3000):
        g = int(rng.integers(1, 4))
        if rng.random() < 0.5:
            L = (0.5, 1.0)[int(rng.integers(2))]
            e = (rng.integers(-40, 40, g) * L + rng.uniform(-0.6, 0.6, g) * L).tolist()
            B = float(rng.uniform(0, 0.6) * L)
            new, old = _label_decision(e, B, lattice=L), _old(e, B, lattice=L)
        else:
            V = cas[: int(rng.integers(2, len(cas)))]
            e = [float(V[int(rng.integers(len(V)))] + rng.uniform(-1, 1)) for _ in range(g)]
            B = float(rng.uniform(0, 1))
            new, old = _label_decision(e, B, allowed_values=V), _old(e, B, values=V)
        assert new["ok"] == old[0] and (not old[0] or new["values"] == old[1])


@pytest.mark.parametrize("kw,reason", [({"lattice": -0.5}, "lattice"), ({"lattice": math.nan}, "lattice"),
                                       ({"lattice": math.inf}, "lattice"), ({"lattice": "0.5"}, "lattice"),
                                       ({"allowed_values": []}, "allowed"),
                                       ({"allowed_values": [0.0, math.nan]}, "allowed"),
                                       ({"lattice": decimal.Decimal("1E+5000")}, "lattice")])
def test_invalid_declared_values_give_no_decision_with_a_reason(kw, reason):
    dec = _label_decision([0.0], 0.1, **kw)
    assert not dec["ok"] and reason in dec["reason"]


def test_a_label_beyond_the_binary64_range_gives_no_decision():
    dec = _label_decision([1.7976931348623157e308], 2.0 ** 1020, lattice=F(2 ** 1024, 1))
    assert not dec["ok"] and dec["values"] is None and "beyond" in dec["reason"]


def test_exact_real_reads_each_type_exactly():
    assert _exact_real(np.float32(0.1)) == F(float(np.float32(0.1)))
    assert _exact_real(np.int64(-2 ** 62)) == -2 ** 62
    assert _exact_real(decimal.Decimal("0.1")) == F(1, 10) and _exact_real(np.array(0.25)) == F(1, 4)
    assert _exact_real(True) is None and _exact_real(1j) is None and _exact_real(math.inf) is None


def test_the_c12_labels_use_the_exact_decision():
    S = np.diag([1 / 3, -1 / 3])
    rec = approximate_symmetry_label(_ec(g=2), np.eye(2), S, "Q", 0.0, [0.0, 0.0], lattice=F(1, 3))
    assert rec["status"] == "CERTIFIED" and rec["certified_values_exact"] == ["-1/3", "1/3"]
    rec = approximate_symmetry_label(_ec(g=2), np.eye(2), S, "Q", 0.0, [0.0, 0.0], lattice=-1.0)
    assert rec["status"] == "INCONCLUSIVE" and "lattice" in rec["statement"]


# ------------------------------------------------------------------------------------------------------ Lemmas A, I

def test_umin_term_bounds_the_count_in_every_range():
    for c in (0, 0.25, 0.5, 1, 3, 2 ** 52 + 1, 2.0 ** 60, 2.0 ** 1000, 7.3e300):
        assert F(fp.umin_term(c)) >= F(c) * F(1, 2 ** 1075)
    assert F(fp.umin_term(0.5)) > 0                              # ldexp alone gives 0 there
    assert fp.umin_term(-1) == math.inf and fp.umin_term(math.nan) == math.inf and fp.umin_term(math.inf) == math.inf


def test_inf_norm_upper_bounds_subnormal_complex_rows():
    """The row (1 + i, 1 - i) 2^-1074 has the 1-norm 2 sqrt(2) 2^-1074, which decides ||W||_inf (the other row sums to
    2^-1074); numpy's moduli round each modulus down to 2^-1074, inf_norm_upper does not fall below the exact norm."""
    W = np.array([[TINY * (1 + 1j), TINY * (1 - 1j)], [TINY, 0.0]])
    assert np.max(np.abs(W).sum(axis=1)) == 2 * TINY
    assert F(fp.inf_norm_upper(W)) ** 2 >= 8 * F(TINY) ** 2


# ------------------------------------------------------------------------------------------------------ Lemma K

def _exact_comm_inf(H, S):
    Hf = [[F(v) for v in r] for r in H.toarray()]
    Sf = [[F(v) for v in r] for r in S.toarray()]
    n = len(Hf)
    return max(sum(abs(sum(Hf[i][k] * Sf[k][j] - Sf[i][k] * Hf[k][j] for k in range(n))) for j in range(n))
               for i in range(n))


@pytest.mark.parametrize("e", [1074, 1076, 1078])
def test_the_commutator_bound_covers_products_that_underflow(e):
    """H = [[0, a], [a, 0]], S = diag(b, -b) with ab = 2^-e: the products round to 0 or lose their relative accuracy,
    the commutator has entries 2ab."""
    a, b = 2.0 ** -538, 2.0 ** -(e - 538)
    H, S = sp.csr_matrix(np.array([[0.0, a], [a, 0.0]])), sp.csr_matrix(np.diag([b, -b]))
    cb = commutator_bound(H, S)
    assert F(cb["bound"]) >= _exact_comm_inf(H, S) and cb["hermitian"] and cb["underflow_term"] >= 6 * 2.0 ** -1075


def test_the_commutator_bound_when_every_product_underflows(monkeypatch):
    """Every product 2^-1076 rounds to 0: the computed C and E vanish and the additive term alone carries the bound;
    with it set to 0 the bound falls below the exact norm."""
    rng = np.random.default_rng(1)
    A = np.sign(rng.standard_normal((8, 8)))
    B = np.sign(rng.standard_normal((8, 8)))
    H = sp.csr_matrix(np.triu(A) + np.triu(A, 1).T) * 2.0 ** -538
    S = sp.csr_matrix(np.triu(B) + np.triu(B, 1).T) * 2.0 ** -538
    exact = _exact_comm_inf(H, S)
    assert exact > F(TINY) and F(commutator_bound(H, S)["bound"]) >= exact
    monkeypatch.setattr(dk, "umin_term", lambda c: 0.0)
    assert F(commutator_bound(H, S)["bound"]) < exact


def test_the_commutator_bound_is_inf_for_a_matrix_that_is_not_hermitian_or_a_product_that_overflows():
    H = sp.csr_matrix(np.array([[0.0, 1.0], [1.0 + 2 ** -52, 0.0]]))
    S = sp.csr_matrix(np.diag([1.0, -1.0]))
    rec = commutator_bound(H, S)
    assert rec["bound"] == math.inf and rec["hermitian"] is False
    big = sp.csr_matrix(np.array([[0.0, 2.0 ** 1000], [2.0 ** 1000, 0.0]]))
    with np.errstate(over="ignore"):
        assert commutator_bound(big, sp.csr_matrix(np.diag([2.0 ** 100, -(2.0 ** 100)])))["bound"] == math.inf


# ------------------------------------------------------------------------------------------------------ Lemma F

@pytest.mark.parametrize("cplx", [False, True])
def test_the_formation_of_m_is_covered_for_vectors_whose_products_underflow(cplx):
    """S diagonal with entries near 2^-899, a unit vector with entries 2^-200: the products underflow. The record has
    no underflow finding, and the computed estimate lies within the bound of the exact x^H S x."""
    n = 12
    rng = np.random.default_rng(5)
    d = rng.integers(1, 4, n) * 2.0 ** -899
    S = np.diag(d.astype(complex) if cplx else d)
    x = np.full(n, 2.0 ** -200, dtype=complex if cplx else float)
    x[0] = 1.0
    if cplx:
        x[1:] *= 1j
    x = x / np.linalg.norm(x)
    rec = certify_quantum_numbers(_ec(), x[:, None], S, "S", commutation_certified=True)
    assert rec["status"] == "CERTIFIED-INTERVALS" and "underflow" not in rec
    exact = sum((F(float(np.real(v))) ** 2 + F(float(np.imag(v))) ** 2) * F(float(dd)) for v, dd in zip(x, d))
    assert abs(F(rec["estimates"][0]) - exact) <= F(rec["bound"])


def test_a_formation_that_overflows_is_inconclusive():
    S = np.array([[2.0 ** 1023]])
    with np.errstate(over="ignore", invalid="ignore"):
        rec = certify_quantum_numbers(_ec(), np.eye(1), S, "S", commutation_certified=True)
        rec2 = approximate_symmetry_label(_ec(), np.eye(1), S, "S", 0.0, [0.0, 0.0])
    for r in (rec, rec2):
        assert r["status"] == "INCONCLUSIVE" and "not finite" in r["reason"] and r["estimates"] is None


def test_a_negative_bound_gives_no_decision():
    """B < 0 is refused before anything else, also for an empty list of computed values (where every condition on the
    labels holds vacuously) and for repeated values (h = 0)."""
    for est, kw in (([], {"lattice": 1.0}), ([1.0], {"lattice": 1.0}), ([], {"allowed_values": [1.0, 1.0]})):
        d = _label_decision(est, -1e-300, **kw)
        assert not d["ok"] and d["reason"] == "the bound is negative"


def test_the_commutator_bound_equals_its_step_by_step_replica():
    """Pins each step of commutator_bound (Lemma K) bit for bit against a replica written with numpy.nextafter, so that a
    step changed from upward to nearest is seen: the products of the absolute values by k_H and k_S, the step up of
    their sum and of the sum with |C|, the row sums and the additive term."""
    from certify_ed.fp import abs_up, add_up, div_up, gamma_dot_up, inf_norm_upper, mul_up, sub_down, umin_term
    rng = np.random.default_rng(5)
    for cplx in (False, True):
        n = 7
        A = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
        A[rng.random((n, n)) < 0.5] = 0
        H = sp.csr_matrix(A + A.conj().T)
        Bm = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
        Bm[rng.random((n, n)) < 0.5] = 0
        S = sp.csr_matrix(Bm + Bm.conj().T)
        wH, wS = int(np.diff(H.indptr).max()), int(np.diff(S.indptr).max())
        C = (H @ S - S @ H).tocsr()
        kH = float(div_up(gamma_dot_up(wH + 1, cplx), sub_down(1.0, gamma_dot_up(wH, False))))
        kS = float(div_up(gamma_dot_up(wS + 1, cplx), sub_down(1.0, gamma_dot_up(wS, False))))
        E1, E2 = (abs_up(H) @ abs_up(S)).tocsr(), (abs_up(S) @ abs_up(H)).tocsr()
        E1.data, E2.data = mul_up(E1.data, kH), mul_up(E2.data, kS)
        E = (E1 + E2).tocsr()
        E.data = np.nextafter(E.data, np.inf)
        W = (abs_up(C) + E).tocsr()
        W.data = np.nextafter(W.data, np.inf)
        want = float(add_up(float(inf_norm_upper(W)), umin_term(2 * wH * wS * (8 if cplx else 3))))
        got = commutator_bound(H, S)
        assert got["bound"] == want and got["rounding_entrywise_inf_norm"] == float(inf_norm_upper(E))
