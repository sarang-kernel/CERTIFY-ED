"""The model shift of S1 in any range (docs/proofs/appA_model-shift.md, correction of 2026-12-08: Lemmas A1' to A3',
Hypothesis H and the leak). The normal range keeps the value of 3.3.1 bit for bit; below it the
shift covers the build error, which the 3.3.1 expression did not (0 where the product of the row and column sums
underflows); a spec that is not Hermitian, or whose leaving contribution underflows, makes S1 FAILED."""
import math
import os
import tempfile
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import certify_ed as ce
from certify_ed.basis import magnetization_state_set
from certify_ed.certify import Options, _builder_shift, _builder_underflow_terms, check_model_fidelity
from certify_ed.checker import exact_matrix
from certify_ed.construct import SpecOperator, build_bitwise, hermitian_part
from certify_ed.fp import U, gamma, up

mp = pytest.importorskip("mpmath")
LS = ce.LocalSpace
T, UB = 0.8455688622360784, 1.5297667543220537


def _shift_331(spec, states=None):
    """The expression of _builder_shift in 3.3.1, as a replica."""
    op = SpecOperator(spec, states)
    n = op.shape[0]
    if n == 0 or spec.n_terms == 0:
        return 0.0
    ml = max(len(t.op) for t in spec.terms)
    w = spec.n_terms * 2 ** ml + 2 * ml + 2
    row = float(np.max(op.abs_matvec(np.ones(n))))
    col = float(np.max(op.abs_rmatvec(np.ones(n))))
    return up(gamma(w) * math.sqrt(row * col) / (1 - gamma(w)) * (1 + 4 * U))


def _spin1(scale):
    return ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"),
                                    [["zz", [[0.7 * scale, 0, 1]]], ["+-", [[0.3 * scale, 0, 1]]],
                                     ["-+", [[0.3 * scale, 0, 1]]], ["x", [[0.11 * scale, 0]]]], name="spin1_pair")


def _bose_both_orders():
    bonds = [(0, 1), (1, 2)]
    static = [["+-", [[-T, i, j] for i, j in bonds] + [[-T, j, i] for i, j in bonds]],
              ["nn", [[0.5 * UB, i, i] for i in range(3)]], ["n", [[-0.5 * UB, i] for i in range(3)]]]
    return ce.ModelSpec.from_static(3, LS.boson_space(4), static, name="bose_hubbard_both_orders")


def _error(spec, symmetrised=False):
    """(||M - H_spec||_2, max |M - H_spec|_ij) for M = H_ref or hermitian_part(H_ref), with H_spec exact (the rational
    matrix of checker.exact_matrix and the square roots of its weights, 60 digits)."""
    ex = exact_matrix(spec)
    n = len(ex.weights)
    M = build_bitwise(spec)
    M = (hermitian_part(M) if symmetrised else M).toarray()
    with mp.workdps(60):
        E = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                E[i, j] = mp.mpc(complex(M[i, j]))
        d = [1 / mp.sqrt(int(w)) for w in ex.weights]
        for r, c, a, b in zip(ex.rows, ex.cols, ex.re, ex.im):
            w = int(ex.weights[int(r)])
            E[int(r), int(c)] -= d[int(r)] * mp.mpc(w * int(a), w * int(b)) / int(ex.den) * d[int(c)]
        sv = mp.svd_c(E, compute_uv=False)
        return max(abs(x) for x in sv), max(abs(E[i, j]) for i in range(n) for j in range(n))


@pytest.mark.parametrize("make", [lambda: ce.heisenberg_chain(8, J2=0.3), _bose_both_orders, lambda: _spin1(1.0),
                                  lambda: _spin1(1e-100), lambda: _spin1(1e100), lambda: _spin1(1e-150),
                                  lambda: ce.ModelSpec.from_static(2, LS.spin_space("1/2", "spin"),
                                                                   [["xy", [[0.3, 0, 1]]], ["yx", [[0.3, 0, 1]]]],
                                                                   name="xy")])
def test_the_normal_range_keeps_the_value_of_3_3_1_bit_for_bit(make):
    spec = make()
    assert _builder_shift(spec) == _shift_331(spec)


def test_a_sector_state_set_keeps_the_value_of_3_3_1_bit_for_bit():
    spec = ce.heisenberg_chain(8, J2=0.3)
    st = magnetization_state_set(spec, 0)
    assert _builder_shift(spec, st) == _shift_331(spec, st)


@pytest.mark.parametrize("scale", [1e-160, 1e-200, 1e-300, 1e-315])
def test_the_shift_covers_the_build_error_where_the_product_underflows(scale):
    """Below row sums of about 2^-511 the product r c is subnormal or 0: the 3.3.1 expression lost its relative
    accuracy (1e-160) or was 0 (1e-200, 1e-300, 1e-315) while the build error is not 0; the shift covers the error of
    H_ref and of its Hermitian part (Lemma A3'). At 1e-315 the couplings are subnormal and the additive term E is
    needed: without it the second evaluation gives 5e-324 against an error of 1e-323 (reviewer C, F31c-C-1)."""
    spec = _spin1(scale)
    shift = _builder_shift(spec)
    for symmetrised in (False, True):
        norm, largest = _error(spec, symmetrised)
        assert largest > 0 and norm <= shift
    if scale <= 1e-200:
        assert _shift_331(spec) == 0.0 < _error(spec)[1]                  # the control: 3.3.1 gave 0


def test_a_spec_whose_monomials_all_underflow():
    """S^x with the coupling 2^-1074: every monomial, 2^-1075, is built as 0, so H_ref = 0, while
    ||H_spec||_2 = 2^-1075. The shift (the additive term E alone) covers it, the 3.3.1 expression was 0; through
    certify the subnormal shift is found by the scan of INT-01 and S2 is INCONCLUSIVE (UNDERFLOW_RISK)."""
    spec = ce.ModelSpec.from_static(2, LS.spin_space("1/2", "spin"), [["x", [[2.0 ** -1074, 0]]]], name="tiny")
    assert build_bitwise(spec).count_nonzero() == 0
    norm, _ = _error(spec)
    assert norm == mp.mpf(2) ** -1075
    assert _shift_331(spec) == 0.0 < norm <= _builder_shift(spec)
    w, V = la.eigh(np.zeros((4, 4)))
    cert = ce.certify(ce.Claim(w[:1], V[:, :1], kind="lowest"), spec, Options())
    s2 = cert.statement("S2.eigenpairs")
    assert cert.statements[0]["status"] == "CERTIFIED" and cert.statements[0]["evidence"]["model_shift_bound"] > 0
    assert s2["status"] == "INCONCLUSIVE" and s2["evidence"]["reason_code"] == "UNDERFLOW_RISK"
    assert [f["where"] for f in s2["evidence"]["underflow"]["findings"]] == ["model_shift"]


def test_the_additive_terms_are_bounds_in_exact_arithmetic():
    """X >= m sqrt(2) u_min sum_{k < L} (F (1 + u))^k and E >= (1 + gamma_{m+1}) X + 2 m sqrt(2) u_min, in Fractions,
    for a boson spec (F = sqrt(3), cutoff 4) with strings of length 3."""
    spec = ce.ModelSpec.from_static(3, LS.boson_space(4), [["+-n", [[0.3, 0, 1, 2]]], ["-+n", [[0.3, 0, 1, 2]]]],
                                    name="b3")
    ml = 3
    m = spec.n_terms * 2 ** ml
    X, E = _builder_underflow_terms(spec, m, ml)
    u, umin = Fraction(U), Fraction(2) ** -1075
    sqrt2, F = Fraction(141421357, 10 ** 8), Fraction(17320509, 10 ** 7)          # above sqrt(2) and sqrt(3)
    geo = sum((F * (1 + u)) ** k for k in range(ml))
    assert Fraction(X) >= m * sqrt2 * umin * geo
    g1 = (m + 1) * u / (1 - (m + 1) * u)
    assert Fraction(E) >= (1 + g1) * Fraction(X) + 2 * m * sqrt2 * umin


def _claim_for(spec, **kw):
    H = hermitian_part(build_bitwise(spec)).toarray()
    w, V = la.eigh(H)
    return ce.Claim(w[:2], V[:, :2], kind="lowest", **kw)


def test_a_spec_that_is_not_hermitian_fails_s1():
    """Hypothesis H: a hopping written in one order only, found from the terms at any dimension; up to exact_max_dim the
    record also names a pair of basis states."""
    spec = ce.ModelSpec.from_static(3, LS.boson_space(3), [["+-", [[-0.8, 0, 1], [-0.8, 1, 2]]],
                                                          ["nn", [[0.7, i, i] for i in range(3)]]], name="one_order")
    for opts in (Options(), Options(exact_max_dim=1)):
        stmt, _, _ = check_model_fidelity(_claim_for(spec), spec, opts)
        assert stmt["status"] == "FAILED" and "not Hermitian" in stmt["summary"]
        # the record names a pair of basis states whose entries are not conjugate, and what to write (reviewer C,
        # F31c-C-4): here the hopping -0.8 b_i^+ b_j has no conjugate term, so the transposed entry is 0
        nh = stmt["evidence"]["spec_not_hermitian"]
        assert nh["decided"] and nh["term"]["adjoint_coefficient"] == [0.0, 0.0] and nh["term"]["coefficient"][0] < 0.0
        if opts.exact_max_dim == 1:
            assert "conjugate term" in stmt["evidence"]["next_action"] and "first_pair" not in nh
            continue
        pair = nh["first_pair"]
        assert pair["entry"][1] == pair["transposed_entry"][1] == 0.0
        assert pair["entry"][0] < 0.0 == pair["transposed_entry"][0] and pair["row_state"] != pair["column_state"]
        assert "conjugate term" in stmt["evidence"]["next_action"]
        # the states are named in the spec encoding (site 0 the leading base-4 digit; reviewer C, F31c-C-5): 59 is
        # (3, 2, 3) and 62 is (3, 3, 2), b_1^+ b_2 takes 59 to 62 with entry -0.8 * sqrt(3) * sqrt(3) = -2.4, and no
        # term takes 62 to 59; the pair is the first in the row order of the state set, which is descending in the
        # encoded value (63, 62, ...; row 63 has no failing entry), so a change of that order changes the pin
        assert (pair["row_state"], pair["column_state"]) == (62, 59)
        assert math.isclose(pair["entry"][0], -2.4, rel_tol=1e-15)
    # with a producer matrix equal to the build, S1 fails as well
    P = build_bitwise(spec)
    stmt, _, _ = check_model_fidelity(_claim_for(spec, operator=P), spec, Options())
    assert stmt["status"] == "FAILED" and "spec_not_hermitian" in stmt["evidence"]


def test_a_spec_that_departs_from_hermiticity_by_one_ulp():
    """The coupling of the conjugate string one float above: the test from the terms finds it at any dimension."""
    c = 0.3
    spec = ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"),
                                    [["+-", [[c, 0, 1]]], ["-+", [[float(np.nextafter(c, 1.0)), 0, 1]]]], name="ulp")
    stmt, _, _ = check_model_fidelity(_claim_for(spec), spec, Options())
    assert stmt["status"] == "FAILED" and stmt["evidence"]["spec_not_hermitian"]["test"].startswith("exact")
    pair = stmt["evidence"]["spec_not_hermitian"]["first_pair"]          # 2c and 2c' (S^+ S^- has amplitude 2)
    assert sorted([pair["entry"][0], pair["transposed_entry"][0]]) == [2 * c, 2 * float(np.nextafter(c, 1.0))]
    stmt, _, _ = check_model_fidelity(_claim_for(spec), spec, Options(exact_max_dim=1))
    assert stmt["status"] == "FAILED"


def test_hermitian_specs_pass_both_tests():
    """A declared model that is Hermitian passes, also when its build is not exactly Hermitian (the hopping of the
    Bose-Hubbard chain written in both orders)."""
    for spec in (_bose_both_orders(), ce.heisenberg_chain(6, J2=0.3), _spin1(1.0)):
        for opts in (Options(), Options(exact_max_dim=1)):
            stmt, _, _ = check_model_fidelity(_claim_for(spec), spec, opts)
            assert stmt["status"] == "CERTIFIED" and "spec_not_hermitian" not in stmt["evidence"]


def test_a_sector_claim_of_a_spec_that_is_not_hermitian_fails_s1():
    spec = ce.ModelSpec.from_static(4, LS.spin_space("1/2", "spin"),
                                    [["zz", [[1.0, i, i + 1] for i in range(3)]],
                                     ["+-", [[0.5, i, i + 1] for i in range(3)]]],
                                    name="half_hopping")
    st = magnetization_state_set(spec, 0)
    idx = st.states_in_order()
    full = np.arange(spec.dim)
    V = sp.csr_matrix((np.ones(len(idx)), (np.searchsorted(full, idx), np.arange(len(idx)))),
                      shape=(spec.dim, len(idx)))
    Hs = hermitian_part(build_bitwise(spec, st)).toarray()
    w, X = la.eigh(Hs)
    claim = ce.Claim(w[:1], X[:, :1], kind="lowest", operator=sp.csr_matrix(Hs), sector_isometry=V)
    stmt, _, _ = check_model_fidelity(claim, spec, Options())
    assert stmt["status"] == "FAILED" and "spec_not_hermitian" in stmt["evidence"]


@pytest.mark.parametrize("K", [1e-170, 2.0 ** -1074])
def test_a_leaving_contribution_that_underflows_is_a_leak(K):
    """S^x on one site leaves the sector S^z = 0. With the coupling 1e-170 the square of the amplitude underflows, with
    2^-1074 the amplitude itself: before, the leak was 0 and S1 did not fail."""
    spec = ce.ModelSpec.from_static(4, LS.spin_space("1/2", "spin"),
                                    [["zz", [[1.0, i, i + 1] for i in range(3)]],
                                     ["+-", [[0.5, i, i + 1] for i in range(3)]],
                                     ["-+", [[0.5, i, i + 1] for i in range(3)]], ["x", [[K, 0]]]], name="leak")
    st = magnetization_state_set(spec, 0)
    _, leak = build_bitwise(spec, st, return_leak=True)
    assert leak > 0
    H = hermitian_part(build_bitwise(spec, st)).toarray()
    w, V = la.eigh(H)
    stmt, _, _ = check_model_fidelity(ce.Claim(w[:1], V[:, :1], kind="lowest", states=st), spec, Options())
    assert stmt["status"] == "FAILED" and "does not conserve" in stmt["summary"]


def test_couplings_that_are_all_zero_give_the_shift_zero_and_a_nan_is_returned_as_inf():
    """With every coupling 0, H_ref = H_spec = 0 and the shift is 0 (not the additive term, which the scan of INT-01
    would flag); a row sum that is nan (a nan coupling) gives +inf, which is a bound, where 3.3.1 gave nan."""
    spec = ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"), [["zz", [[0.0, 0, 1]]], ["x", [[0.0, 0]]]],
                                    name="zero")
    assert _builder_shift(spec) == 0.0
    try:
        bad = ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"), [["zz", [[float("nan"), 0, 1]]]], name="nan")
    except (ValueError, TypeError):
        pytest.skip("the spec refuses a nan coupling")
    assert math.isnan(_shift_331(bad)) and _builder_shift(bad) == math.inf


def test_certify_refuses_a_spec_with_a_non_finite_coupling():
    """A nan or an infinite coupling has no declared model: certify raises at S1, where the spec is hashed
    (spec.sha256, canonical JSON without nan), before any model shift is used (docs/proofs/appA_model-shift.md,
    Lemma A3' of the correction of 2026-12-08)."""
    w, V = np.linalg.eigh(np.eye(9))
    for bad in (math.nan, math.inf, -math.inf):
        spec = ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"), [["zz", [[bad, 0, 1]]]], name="non-finite")
        with pytest.raises(ValueError):
            ce.certify(ce.Claim(w[:1], V[:, :1], kind="lowest"), spec, Options())
        with pytest.raises(ValueError):
            check_model_fidelity(ce.Claim(w[:1], V[:, :1], kind="lowest"), spec, Options())


def _heisenberg(J, N=4):
    half = LS.spin_space("1/2", "spin")
    return ce.ModelSpec.from_static(N, half, [["zz", [[J, i, i + 1] for i in range(N - 1)]],
                                              ["+-", [[J / 2, i, i + 1] for i in range(N - 1)]],
                                              ["-+", [[J / 2, i, i + 1] for i in range(N - 1)]]], name="heisenberg")


def _code(stmt):
    return stmt["evidence"].get("reason_code")            # _stmt and check_model_fidelity store it in the evidence


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_model_shift_that_is_not_finite_leaves_nothing_certified_and_exports_infinite_radii():
    """Couplings 1e155: the build is finite, but the product of its row and column sums overflows and the shift is
    +inf (branch (c)). S1 is INCONCLUSIVE and says so, no statement that rests on it is CERTIFIED (S6, the exact
    re-check, uses no shift), the exported radii are +inf and the crossings refuse them; before, S1 was CERTIFIED and,
    against a target +inf, S2 too, with finite exported radii from which level_interval formed an interval for the
    declared model (appA_model-shift.md, section 3). The claim is the singlet ground state, so that no multiplet is
    split."""
    from certify_ed import crossings
    spec = _heisenberg(1e155)
    assert _builder_shift(spec) == math.inf
    H = hermitian_part(build_bitwise(spec)).toarray()
    w, V = la.eigh(H)
    for kw in ({}, {"operator": H, "accuracy_target": math.inf}):
        cert = ce.certify(ce.Claim(w[:1], V[:, :1], kind="lowest", **kw), spec, Options())
        s1 = cert.statement("S1.model_fidelity")
        assert s1["status"] == "INCONCLUSIVE" and _code(s1) == "NONFINITE_BOUND"
        assert "model shift" in s1["summary"] and s1["evidence"]["model_shift_bound"] == math.inf
        assert not [s["id"] for s in cert.body["statements"]
                    if s["status"] == "CERTIFIED" and s["id"] != "S6.exact_recheck"]
        for sid in ("S2.eigenpairs", "S3.completeness", "S4.eigenspaces", "S8.degeneracy"):
            st = cert.statement(sid)
            assert st["status"] == "INCONCLUSIVE" and _code(st) == "NONFINITE_BOUND" and "model shift" in st["summary"]
        assert cert.statement("S2.eigenpairs")["evidence"]["model_shift"] == math.inf
        assert np.all(np.asarray(cert.arrays["radius"]) == math.inf)
        with pytest.raises(ValueError):
            crossings.level_interval(cert, 0)
        with pytest.raises(ValueError):
            crossings.certified_crossing(cert, cert, 0)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_s7_names_a_model_shift_that_is_not_finite():
    """A whole-spectrum claim with temperatures and couplings 1e155: S7 is INCONCLUSIVE for the shift (NONFINITE_BOUND),
    not NOT_CHECKED (reviewer C, F31c-C-1)."""
    spec = _heisenberg(1e155)
    w, X = la.eigh(hermitian_part(build_bitwise(spec)).toarray())
    cert = ce.certify(ce.Claim(w, X, kind="all"), spec, Options(temperatures=[1e155]))
    s7 = cert.statement("S7.thermodynamics")
    assert s7["status"] == "INCONCLUSIVE" and _code(s7) == "NONFINITE_BOUND" and "model shift" in s7["summary"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_sweep_has_no_tube_where_the_model_shift_is_not_finite():
    """Through the sweep: every grid certificate has S1 INCONCLUSIVE and no certified interval, even against an
    accuracy target +inf, so no tube and no crossing is formed from radii without the shift."""
    from certify_ed import sweep
    rec = sweep.certified_sweep(lambda c: _heisenberg(c * 1e155), [1.0, 2.0], k=1, accuracy_target=math.inf)
    assert [p["S1"] for p in rec["points"]] == ["INCONCLUSIVE", "INCONCLUSIVE"]
    assert all(p["S2"] != "CERTIFIED" and p["radius"] is None for p in rec["points"])
    with pytest.raises(ValueError):
        sweep.certified_crossing_interval(rec, 0, rec, 1)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("path", ["window", "all", "subset", "no_stored_reference", "sector"])
def test_no_path_certifies_a_statement_on_a_model_shift_that_is_not_finite(path):
    """The other kinds, the S1 without a stored reference (above reference_max_dim) and a sector claim, with couplings
    1e155 (shift +inf): S1 and S2 are INCONCLUSIVE (NONFINITE_BOUND) and the exported radii are +inf, also after a save
    and a load. Outside a sector S3 (with a completeness claim), S4 and S8 are INCONCLUSIVE for the shift and nothing is
    CERTIFIED but S6, which uses no shift; on the sector path S3, S4, S7 and S8 take the shift 0 and concern the
    producer's sector block (appA_model-shift.md, section 3). Options(matrix_free=True) has no model shift (D-02: the
    rounding of the amplitudes is in the S2 radius). No claim splits a multiplet."""
    from certify_ed import crossings
    spec = _heisenberg(1e155)
    opts = Options(reference_max_dim=8) if path == "no_stored_reference" else Options()
    if path == "sector":
        st = magnetization_state_set(spec, 0)
        idx = st.states_in_order()
        V = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(spec.dim, len(idx)))
        Hs = hermitian_part(build_bitwise(spec, st)).toarray()
        w, X = la.eigh(Hs)
        claim = ce.Claim(w[:1], X[:, :1], kind="lowest", operator=sp.csr_matrix(Hs), sector_isometry=V)
    else:
        w, X = la.eigh(hermitian_part(build_bitwise(spec)).toarray())
        kind = "lowest" if path == "no_stored_reference" else path
        sel = slice(1, 4) if kind == "subset" else slice(0, w.size if kind == "all" else 1)   # 1:4 is the triplet
        window = (2 * w[0], (w[0] + w[1]) / 2) if kind == "window" else None
        claim = ce.Claim(w[sel], X[:, sel], kind=kind, window=window)
    cert = ce.certify(claim, spec, opts)
    s1, s2 = cert.statement("S1.model_fidelity"), cert.statement("S2.eigenpairs")
    assert s1["status"] == s2["status"] == "INCONCLUSIVE" and _code(s1) == _code(s2) == "NONFINITE_BOUND"
    assert "model shift" in s2["summary"]
    certified = {s["id"] for s in cert.body["statements"] if s["status"] == "CERTIFIED"} - {"S6.exact_recheck"}
    if path == "sector":
        assert certified <= {"S3.completeness", "S4.eigenspaces", "S7.thermodynamics", "S8.degeneracy"}
    else:
        assert not certified
        for sid in (("S4.eigenspaces", "S8.degeneracy") if path == "subset" else
                    ("S3.completeness", "S4.eigenspaces", "S8.degeneracy")):
            st_ = cert.statement(sid)
            assert st_["status"] == "INCONCLUSIVE" and _code(st_) == "NONFINITE_BOUND"
            assert "model shift" in st_["summary"]
    assert np.all(np.asarray(cert.arrays["radius"]) == math.inf)
    with tempfile.TemporaryDirectory() as d:
        loaded = ce.Certificate.load(cert.save(os.path.join(d, "cert")))
    assert np.all(np.asarray(loaded.arrays["radius"]) == math.inf)
    for c in (cert, loaded):
        with pytest.raises(ValueError):
            crossings.level_interval(c, 0)


def _one_order_spin1(coupling):
    return ce.ModelSpec.from_static(2, LS.spin_space("1", "spin"), [["+-", [[coupling, 0, 1]]], ["zz", [[0.7, 0, 1]]]],
                                    name="one_order_big")


@pytest.mark.parametrize("coupling, reported", [(8e307, 1.6e308), (-6e307, -1.2e308)])
def test_the_first_pair_of_a_spec_near_the_top_of_the_float_range_is_reported(coupling, reported):
    """A one-order hopping of a spin-1 pair (amplitude 2) with a coupling near the top of the binary64 range: the entry
    of the declared model is reported with its value and sign although w_r K_rc leaves the range, and certify does not
    stop (reviewers A and B, F31d-1, F31e-1 and F31e-2)."""
    claim = ce.Claim(np.array([0.0, 1.0]), np.eye(9)[:, :2], kind="lowest")
    stmt, _, _ = check_model_fidelity(claim, _one_order_spin1(coupling), Options())
    assert stmt["status"] == "FAILED" and "not Hermitian" in stmt["summary"]
    pair = stmt["evidence"]["spec_not_hermitian"]["first_pair"]
    assert pair["row_state"] != pair["column_state"]
    values = [pair["entry"][0], pair["transposed_entry"][0]]
    assert reported in values and 0.0 in values, pair


@pytest.mark.parametrize("term, coupling, reported", [("+", 1e300, 1.4142135623730952e300),
                                                      ("+", 1e308, 1.4142135623730951e308),
                                                      ("+", -1.2e308, -1.697056274847714e308),
                                                      ("-", 1e308, 1.4142135623730951e308)])
def test_the_reported_entry_carries_the_weight_factor(term, coupling, reported):
    """A one-site spin-1 term written without its conjugate joins states of weights 1 and 2: the entry of the declared
    model is K_rc sqrt(w_r / w_c), rounded once, also where K_rc alone exceeds the binary64 range (reviewer B, F31f-1
    and F31f-2)."""
    spec = ce.ModelSpec.from_static(1, LS.spin_space("1", "spin"), [[term, [[coupling, 0]]]], name="one_site")
    claim = ce.Claim(np.array([0.0, 1.0]), np.eye(3)[:, :2], kind="lowest")
    stmt, _, _ = check_model_fidelity(claim, spec, Options())
    assert stmt["status"] == "FAILED" and "not Hermitian" in stmt["summary"]
    pair = stmt["evidence"]["spec_not_hermitian"]["first_pair"]
    values = [pair["entry"][0], pair["transposed_entry"][0]]
    assert reported in values and 0.0 in values, pair


def test_an_entry_beyond_the_float_range_is_reported_as_infinite():
    """An entry of the declared model beyond the binary64 range (coupling 1e308, entry 2e308) is reported as +inf by
    checker.first_non_hermitian_pair (S1 of this spec is INCONCLUSIVE before the report is reached)."""
    from certify_ed.checker import first_non_hermitian_pair
    for coupling, sign in ((1e308, 1.0), (-1e308, -1.0)):
        r, c, h_rc, h_cr = first_non_hermitian_pair(exact_matrix(_one_order_spin1(coupling)))
        parts = sorted([h_rc.real, h_cr.real], key=abs)
        assert parts == [0.0, sign * math.inf] and h_rc.imag == h_cr.imag == 0.0
