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


@pytest.mark.parametrize("cH,cS,dH,dS", [(False, False, 0.5, 0.5), (True, True, 0.5, 0.5), (False, True, 0.5, 0.5),
                                         (True, False, 0.5, 0.5), (False, False, 0.8, 0.1), (True, False, 0.1, 0.8)])
def test_the_commutator_bound_equals_its_step_by_step_replica(cH, cS, dH, dS):
    """Pins each step of commutator_bound (Lemma K) bit for bit against a replica written with numpy.nextafter, so that
    a step changed from upward to nearest is seen: the products of the absolute values by k_H and k_S, the step up of
    their sum and of the sum with |C|, the row sums and the additive term. The cases have complex data in H, in S or
    in both (kappa = 6 when either is complex) and row widths w_S > w_H or w_H > w_S (k_H and k_S differ); the additive
    term is compared by value, umin_term(2 w_H w_S (kappa + 2)), since add_up steps once whatever its size."""
    from certify_ed.fp import abs_up, add_up, div_up, gamma_dot_up, inf_norm_upper, mul_up, sub_down, umin_term
    rng = np.random.default_rng(5)
    n = 7
    A = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cH else 0)
    A[rng.random((n, n)) < 1 - dH] = 0
    H = sp.csr_matrix(A + A.conj().T)
    Bm = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cS else 0)
    Bm[rng.random((n, n)) < 1 - dS] = 0
    S = sp.csr_matrix(Bm + Bm.conj().T)
    cplx = cH or cS
    wH, wS = int(np.diff(H.indptr).max()), int(np.diff(S.indptr).max())
    if dH != dS:
        assert (wH < wS) == (dH < dS)
    for _ in (0,):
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
        assert got["underflow_term"] == umin_term(2 * wH * wS * (8 if cplx else 3))


def test_the_commutator_bound_when_every_complex_product_underflows():
    """As the real case with complex entries of modulus near 2^-538: every product rounds to 0 or to a subnormal number,
    and the additive term with kappa = 6 carries the bound."""
    rng = np.random.default_rng(2)
    n = 6
    A = np.sign(rng.standard_normal((n, n))) + 1j * np.sign(rng.standard_normal((n, n)))
    B = np.sign(rng.standard_normal((n, n))) + 1j * np.sign(rng.standard_normal((n, n)))
    H = sp.csr_matrix((np.triu(A, 1) + np.triu(A, 1).conj().T + np.diag(np.diag(A).real)) * 2.0 ** -538)
    S = sp.csr_matrix((np.triu(B, 1) + np.triu(B, 1).conj().T + np.diag(np.diag(B).real)) * 2.0 ** -538)
    # the entries are integers times 2^-538, so the commutator is an integer matrix times 2^-1076; the moduli of its
    # entries are bracketed by integer square roots
    Hi = [[(int(round(v.real * 2.0 ** 538)), int(round(v.imag * 2.0 ** 538))) for v in r] for r in H.toarray()]
    Si = [[(int(round(v.real * 2.0 ** 538)), int(round(v.imag * 2.0 ** 538))) for v in r] for r in S.toarray()]

    def mul(a, b):
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
    lo_rows, hi_rows = [], []
    for i in range(n):
        lo = hi = 0
        for j in range(n):
            re = sum(mul(Hi[i][k], Si[k][j])[0] - mul(Si[i][k], Hi[k][j])[0] for k in range(n))
            im = sum(mul(Hi[i][k], Si[k][j])[1] - mul(Si[i][k], Hi[k][j])[1] for k in range(n))
            r = math.isqrt(re * re + im * im)
            lo, hi = lo + r, hi + r + (r * r != re * re + im * im)
        lo_rows.append(lo)
        hi_rows.append(hi)
    exact_hi = F(max(hi_rows), 2 ** 1076)                     # at least ||HS - SH||_inf
    exact_lo = F(max(lo_rows), 2 ** 1076)                     # at most ||HS - SH||_inf
    cb = commutator_bound(H, S)
    assert exact_lo > F(TINY) and F(cb["bound"]) >= exact_hi
    assert cb["underflow_term"] == fp.umin_term(2 * 6 * 6 * 8)


def test_a_symmetry_that_is_not_exactly_hermitian_gives_an_infinite_commutator_bound():
    H = sp.csr_matrix(np.diag([1.0, -1.0]))
    S = sp.csr_matrix(np.array([[0.0, 1.0], [1.0 + 2 ** -52, 0.0]]))
    cb = commutator_bound(H, S)
    assert cb["bound"] == math.inf and cb["hermitian"] is False
    rec = approximate_symmetry_label(_ec(g=1), np.eye(2)[:, :1], sp.diags([1.0, -1.0]), "S", cb["bound"], [0.0, 0.0],
                                     lattice=1.0, c_record=cb)
    assert rec["status"] == "INCONCLUSIVE"
    assert rec["reason"] == "the commutator bound is +inf (H or S is not exactly Hermitian)"


def test_dimensions_above_the_guard_range_are_inconclusive(monkeypatch):
    """Lemmas F and K hold for n up to fp.GUARD_RANGE_MAX = 2^26; the limit is read at call time, so it is lowered here
    instead of building a matrix of 2^26 + 1 rows."""
    monkeypatch.setattr(fp, "GUARD_RANGE_MAX", 2)
    S = np.diag([1.0, -1.0, 0.0])
    cb = commutator_bound(sp.diags([1.0, 2.0, 3.0]), S)
    assert cb["bound"] == math.inf and cb["guard_range"][0]["value"] == 3
    x = np.eye(3)[:, :1]
    for rec in (certify_quantum_numbers(_ec(), x, S, "S", lattice=1.0, commutation_certified=True),
                approximate_symmetry_label(_ec(), x, S, "S2", 0.0, [0.0, 0.0], lattice=1.0)):
        assert rec["status"] == "INCONCLUSIVE" and rec["reason_code"] == "FP_GUARD_RANGE" and "2^26" in rec["reason"]
    rec = approximate_symmetry_label(_ec(), x, S, "S3", cb["bound"], [0.0, 0.0], lattice=1.0, c_record=cb)
    assert rec["status"] == "INCONCLUSIVE" and rec["reason_code"] == "FP_GUARD_RANGE"
    monkeypatch.setattr(fp, "GUARD_RANGE_MAX", 3)
    assert certify_quantum_numbers(_ec(), x, S, "S4", lattice=1.0, commutation_certified=True)["status"] == "CERTIFIED"


def test_unsorted_allowed_values_give_the_decision_of_the_sorted_ones():
    for values in ([2, 0, 0.75], [0.75, 2, 0]):
        d = _label_decision([1.98, 0.02, 0.74], 0.05, allowed_values=values)
        assert d["ok"] and d["values"] == [2.0, 0.0, 0.75]


def test_decimals_are_read_up_to_the_adjusted_exponent_2000():
    for e in (2000, -2000):
        assert _exact_real(decimal.Decimal(f"9.5E{e:+d}")) == F(decimal.Decimal(f"9.5E{e:+d}"))
    for e in (2001, -2001):
        assert _exact_real(decimal.Decimal(f"1E{e:+d}")) is None


def test_a_failed_decision_names_the_condition_that_failed():
    """The bound not below half the spacing, a computed value farther than the bound from its label, or both; both
    label functions record the text (S4 as the reason, C-12 as the statement)."""
    half = _label_decision([0.0], 0.6, lattice=1.0)
    far = _label_decision([0.3], 0.1, lattice=1.0)
    both = _label_decision([5.0], 0.6, allowed_values=[0, 1])
    assert "not below half the spacing of the declared lattice" in half["reason"] and "farther" not in half["reason"]
    assert far["reason"] == "computed value 0 lies farther than the bound 1.000e-01 from its label"
    assert "not below half" in both["reason"] and "farther" in both["reason"]
    assert "declared values" in _label_decision([0.5], 1.0, allowed_values=[0, 1])["reason"]
    S = np.diag([1.0, 0.0]) * 2.0 ** -900
    x = np.array([[1.0], [0.0]])
    rec = certify_quantum_numbers(_ec(), x, S, "S", lattice=1.0, commutation_certified=True)
    assert rec["status"] == "INCONCLUSIVE" and "farther than the bound" in rec["reason"]
    rec = approximate_symmetry_label(_ec(), x, S, "S2", 0.0, [0.0, 0.0], lattice=1.0)
    assert rec["status"] == "INCONCLUSIVE" and "farther than the bound" in rec["statement"]


def test_a_reference_matrix_that_is_not_exactly_hermitian_keeps_its_labels_through_certify():
    """Bose-Hubbard chain of 3 sites, cutoff 4, with the hopping written in both orders (+- on (i, j) and on (j, i)):
    the built matrix differs from its adjoint in the last bit of 40 entries. certify certifies its Hermitian part, and
    labels_hook bounds the commutator of that matrix (construct.hermitian_part), so the labels of the total number
    survive (round 15, finding C F31-1; with the built matrix itself the bound was +inf)."""
    import scipy.linalg as la

    import certify_ed as ce
    from certify_ed.construct import hermitian_part
    from certify_ed.correlations import site_operator
    t, U = 0.8455688622360784, 1.5297667543220537
    bonds = [(0, 1), (1, 2)]
    static = [["+-", [[-t, i, j] for i, j in bonds] + [[-t, j, i] for i, j in bonds]],
              ["nn", [[0.5 * U, i, i] for i in range(3)]], ["n", [[-0.5 * U, i] for i in range(3)]]]
    spec = ce.ModelSpec.from_static(3, ce.LocalSpace.boson_space(4), static, name="bose_hubbard_both_orders")
    H = ce.build_bitwise(spec)
    assert (H - H.conj().T).count_nonzero() > 0
    N = sum(site_operator(spec, "n", (i,)) for i in range(3)).tocsr()
    Hh = hermitian_part(H)
    w, V = la.eigh(Hh.toarray())
    cert = ce.certify(ce.Claim(w[:2], V[:, :2], kind="lowest"), spec,
                      ce.Options(eigenspaces="all", approximate_symmetries={"N": (N, 1.0)}))
    s4 = [s for s in cert.statements if s["id"] == "S4.eigenspaces"][0]
    sigma = cert.statements[0]["evidence"]["model_shift_bound"]
    labels = []
    for cl in s4["evidence"]["clusters"]:
        q = cl["quantum_numbers"]["N"]
        assert q["status"] == "CERTIFIED" and q["hypothesis"]["record"]["hermitian"] is True
        # round 15b: the clusters are those of the declared model, within sigma of Hh (Corollary C12')
        ms = q["hypothesis"]["record"]["model_shift"]
        assert ms["sigma"] == sigma > 0 and ms["S_norm_bound"] == float(fp.inf_norm_upper(N))
        assert ms["term"] == float(fp.mul_up(2 * sigma, ms["S_norm_bound"]))
        assert q["hypothesis"]["commutator_bound"] == float(fp.add_up(commutator_bound(Hh, N)["bound"], ms["term"]))
        labels.append(q["certified_values"])
    assert labels == [[3.0], [4.0]]


# ------------------------------------------------------------------- the matrix the labels refer to (round 15b)

def _bose_pair(extra=()):
    """Bose-Hubbard pair (2 sites, cutoff 2, the parameters of the chain above) with the terms `extra` added."""
    import certify_ed as ce
    from certify_ed.correlations import site_operator
    t, U = 0.8455688622360784, 1.5297667543220537
    static = [["+-", [[-t, 0, 1], [-t, 1, 0]]], ["nn", [[0.5 * U, i, i] for i in range(2)]],
              ["n", [[-0.5 * U, i] for i in range(2)]], *extra]
    spec = ce.ModelSpec.from_static(2, ce.LocalSpace.boson_space(2), static, name="bose_pair")
    N = sum(site_operator(spec, "n", (i,)) for i in range(2)).tocsr()
    return spec, N


def _labels_through_certify(spec, N, operator=None):
    import scipy.linalg as la

    import certify_ed as ce
    from certify_ed.construct import hermitian_part
    A = hermitian_part(ce.build_bitwise(spec)) if operator is None else operator
    w, V = la.eigh(A.toarray())
    cert = ce.certify(ce.Claim(w[:2], V[:, :2], kind="lowest", operator=operator, accuracy_target=1e-2), spec,
                      ce.Options(eigenspaces="all", symmetries={"N_exact": (N.diagonal(), 1.0)},
                                 approximate_symmetries={"N": (N, 1.0)}))
    s4 = [s for s in cert.statements if s["id"] == "S4.eigenspaces"][0]
    assert s4["status"] == "CERTIFIED"
    return cert, [cl["quantum_numbers"] for cl in s4["evidence"]["clusters"]]


def test_the_labels_refer_to_the_declared_model_when_s1_adds_a_model_shift():
    """The pair with c (b0 b0 + h.c.) - c' (b0 b0 + h.c.) added, c = 0x1.6a09e667f3bcdp+33 and c' the next float:
    fl(c fl(sqrt 2)) = fl(c' fl(sqrt 2)), so the contributions cancel in the build, which commutes with N exactly,
    while the declared model keeps (c' - c) sqrt(2) (b0 b0 + h.c.) and ||[H, N]||_2 = 2 sqrt(2) (c' - c), about
    5.4e-6. S1 certifies the build with a model shift sigma, and S3 and S4 concern the declared model: the C-12 bound
    carries the term 2 sigma ||N||_2 and covers that commutator (the bound of the built matrix alone, 6.8e-15, does
    not), and the exact labels of N are not certified, [H, N] = 0 holding for the built matrix only
    (labels_underflow.md, Corollaries S4' and C12'). Before, both kinds of labels were CERTIFIED."""
    import certify_ed as ce
    from certify_ed.construct import contributions_cross, hermitian_part
    from certify_ed.eigenspace import commutes_diagonal
    c = float.fromhex("0x1.6a09e667f3bcdp+33")
    c2 = float(np.nextafter(c, np.inf))
    assert c * math.sqrt(2.0) == c2 * math.sqrt(2.0)
    spec, N = _bose_pair([["--", [[c, 0, 0], [-c2, 0, 0]]], ["++", [[c, 0, 0], [-c2, 0, 0]]]])
    H = ce.build_bitwise(spec)
    assert commutes_diagonal(H, N.diagonal()) and contributions_cross(spec, None, N.diagonal())
    lower = 2 * F(14142, 10000) * (F(c2) - F(c))              # below ||[H, N]||_2 of the declared model
    assert F(commutator_bound(hermitian_part(H), N)["bound"]) < lower
    cert, qs = _labels_through_certify(spec, N)
    sigma = cert.statements[0]["evidence"]["model_shift_bound"]
    assert cert.statements[0]["status"] == "CERTIFIED" and sigma > 0
    for q in qs:
        a, e = q["N"], q["N_exact"]
        assert a["status"] == "CERTIFIED" and F(a["hypothesis"]["commutator_bound"]) >= lower
        assert a["hypothesis"]["record"]["model_shift"]["sigma"] == sigma
        assert e["status"] == "NOT-CERTIFIED (commutation unverified)" and e["commutation_certified"] is False
        assert "declared model" in e["commutation_note"]
    assert [q["N"]["certified_values"] for q in qs] == [[2.0], [1.0]]


def test_the_labels_refer_to_the_producer_matrix_when_s1_does_not_certify_it():
    """A producer matrix that adds 1e-9 (b0 + h.c.) to the pair, so S1 FAILS and S2 to S4 concern that matrix, which
    does not commute with N: the commutation for the exact labels is checked on it, and the C-12 bound is that of
    its commutator. Before, both used the reference built from the spec, which commutes with N, and the exact labels
    and the C-12 labels (with c = 6.8e-15 against a commutator of 1.7e-9) were CERTIFIED."""
    import certify_ed as ce
    from certify_ed.correlations import site_operator
    spec, N = _bose_pair()
    B = site_operator(spec, "-", (0,)).tocsr()
    P = (ce.build_bitwise(spec) + 1e-9 * (B + B.T)).tocsr()
    cert, qs = _labels_through_certify(spec, N, operator=P)
    assert cert.statements[0]["status"] == "FAILED"
    exact = np.linalg.norm((P @ N - N @ P).toarray(), 2)        # 2-norm of the computed commutator, about 1.7e-9
    for q in qs:
        assert q["N_exact"]["status"] == "NOT-CERTIFIED (commutation unverified)"
        assert q["N_exact"]["commutation_checked_on"] == "operator used for the bounds"
        assert q["N"]["hypothesis"]["commutator_bound"] == commutator_bound(P, N)["bound"] > exact
        assert "model_shift" not in q["N"]["hypothesis"]["record"]


def test_labels_hook_adds_the_model_shift_term_only_when_sigma_is_positive():
    """sigma = 0 leaves the record as it was (no model_shift field); sigma > 0 adds 2 sigma max(||S||_1, ||S||_inf)
    one step up; a sigma that is not a non-negative real number is taken as +inf (INCONCLUSIVE, the cause named)."""
    H = sp.csr_matrix(np.array([[0.0, 0.25], [0.25, 1.0]]))
    S = np.array([0.0, 1.0])
    X = np.eye(2)
    J = [F(0), F(0)]
    r0, r1 = _ec(), _ec()
    dk.labels_hook(r0, X, {"S": (S, 1.0)}, H, J)
    dk.labels_hook(r1, X, {"S": (S, 1.0)}, H, J, model_shift=0.0)
    assert repr(r0.quantum_numbers) == repr(r1.quantum_numbers)
    assert "model_shift" not in r0.quantum_numbers["S"]["hypothesis"]["record"]
    c = r0.quantum_numbers["S"]["hypothesis"]["commutator_bound"]
    r2 = _ec()
    dk.labels_hook(r2, X, {"S": (S, 1.0)}, H, J, model_shift=0.1)
    q = r2.quantum_numbers["S"]
    ms = q["hypothesis"]["record"]["model_shift"]
    assert ms["sigma"] == 0.1 and ms["S_norm_bound"] == float(fp.inf_norm_upper(sp.diags(S)))
    assert ms["term"] == float(fp.mul_up(0.2, ms["S_norm_bound"])) and F(ms["term"]) >= 2 * F(0.1)
    assert q["hypothesis"]["commutator_bound"] == float(fp.add_up(c, ms["term"])) > c
    for bad in (-1.0, math.nan, "0.1"):
        r3 = _ec()
        dk.labels_hook(r3, X, {"S": (S, 1.0)}, H, J, model_shift=bad)
        q = r3.quantum_numbers["S"]
        assert q["status"] == "INCONCLUSIVE" and "model-shift term 2 sigma ||S||_2 is +inf" in q["reason"]
    # a finite bound and a finite term whose sum overflows: the reason says so
    r4 = _ec()
    dk.labels_hook(r4, X, {"S": (S, 1.0)}, sp.csr_matrix(np.array([[0.0, 1e308], [1e308, 0.0]])), J,
                   model_shift=4e307)
    q = r4.quantum_numbers["S"]
    assert math.isfinite(q["hypothesis"]["record"]["bound"]) and math.isfinite(q["hypothesis"]["record"]
                                                                              ["model_shift"]["term"])
    assert q["status"] == "INCONCLUSIVE" and "the sum of the bound and the model-shift term overflows" in q["reason"]


def _xx_yy_zz_labels(form, options):
    """The 6-site Heisenberg chain of spec.heisenberg_chain ('+-', '-+', 'zz') or the same operator written with 'xx',
    'yy' and 'zz' (the form of QuSpin users), complete claim, exact labels of S^z through certify: the S^z statuses of
    the S4 clusters."""
    import scipy.linalg as sla
    import certify_ed as ce
    from certify_ed.spec import heisenberg_chain
    pm = heisenberg_chain(6)
    zz = [t for t in pm.terms if t.op == "zz"][0]
    bonds = [[c] + list(sites) for c, sites in zz.couplings]
    spec = pm if form == "pm" else ce.ModelSpec.from_static(6, pm.local, [["xx", bonds], ["yy", bonds], ["zz", bonds]],
                                                            name="xx yy zz")
    sz = ce.build_bitwise(ce.ModelSpec.from_static(6, pm.local, [["z", [[1.0, i] for i in range(6)]]])).diagonal().real
    H = ce.build_bitwise(spec)
    assert form == "pm" or abs(H - ce.build_bitwise(pm)).max() == 0          # the same operator, bit for bit
    w, V = sla.eigh(H.toarray())
    cert = ce.certify(ce.Claim(w, V, kind="all"), spec, ce.Options(symmetries={"Sz": (sz, 1.0)}, **options))
    assert cert.statements[0]["status"] == "CERTIFIED"
    s4 = [s for s in cert.statements if s["id"] == "S4.eigenspaces"][0]
    return [cl["quantum_numbers"]["Sz"] for cl in s4["evidence"]["clusters"]]


def test_exact_labels_of_a_model_that_conserves_sz_through_cancelling_terms():
    """S^x S^x + S^y S^y joins states of different S^z term by term, but the sum conserves S^z. Up to
    Options.exact_max_dim states certify decides [H, S^z] = 0 on the exact matrix of the spec, so the 'xx', 'yy' form
    keeps its 13 CERTIFIED S^z records, as the '+-', '-+' form and main do (round 15b refused them, reviewer B,
    F31b-1); above the limit the test is on single contributions and the records are NOT-CERTIFIED with the note
    (labels_underflow.md, Corollary S4')."""
    for form in ("pm", "xy"):
        qs = _xx_yy_zz_labels(form, {"eigenspaces": "all"})
        assert len(qs) == 13 and all(q["status"] == "CERTIFIED" for q in qs)
        assert not any("commutation_note" in q for q in qs)
    qs = _xx_yy_zz_labels("xy", {"eigenspaces": "all", "exact_max_dim": 32})
    assert len(qs) == 13 and all(q["status"] == "NOT-CERTIFIED (commutation unverified)" for q in qs)
    assert all("exact_max_dim" in q["commutation_note"] for q in qs)
    qs = _xx_yy_zz_labels("pm", {"eigenspaces": "all", "exact_max_dim": 32})
    assert len(qs) == 13 and all(q["status"] == "CERTIFIED" for q in qs)
