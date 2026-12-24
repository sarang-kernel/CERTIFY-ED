"""The bounds that 3.5.0 replaced by sharper ones, end to end, and the statements that changed with them: the assembly of
sectors, the sector lift, the accuracy decision of S2, S1 for a matrix-free producer, the entrywise test of the matrix
products in the floating-point probe, and the rigorous counts that experiment E0 uses for many-body blocks."""
import os
import sys

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import certify_ed as ce
from certify_ed import fp
from certify_ed.compose import SectorResult, certify_low_energy

EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")


def _momentum_sectors(spec, E_cut):
    from certify_ed.basis import cyclic_isometry, translation
    H = ce.build_bitwise(spec)
    out = []
    full = ce.full_state_set(spec)
    for k in range(spec.n_sites):
        V = cyclic_isometry(full, translation(spec), k)
        if V.shape[1] == 0:
            continue
        Hs = (V.conj().T @ H @ V).toarray()
        w, Y = la.eigh((Hs + Hs.conj().T) / 2)
        sel = w < E_cut
        out.append(SectorResult(f"k={k}", V, sp.csr_matrix(Hs), w[sel], Y[:, sel]))
    return out


def test_the_assembly_radius_has_no_term_of_the_size_of_the_norm_times_the_gram_defect():
    """Theorem 8: radius = r + ||H W - W B|| / sqrt(1 - eta) + the builder shift. The term (||H|| + ||B||) delta of
    3.4.1 alone was larger than the whole radius is now."""
    spec = ce.heisenberg_chain(8, J2=0.3)
    w = la.eigvalsh(ce.build_bitwise(spec).toarray())
    gaps = np.flatnonzero(np.diff(w) > 1e-3)
    E_cut = float((w[gaps[3]] + w[gaps[3] + 1]) / 2)
    r = certify_low_energy(spec, _momentum_sectors(spec, E_cut), E_cut)
    assert r["status"] == "CERTIFIED", r["summary"]
    K = r["K"]
    assert np.max(np.abs(np.array(r["lowest"]) - w[:K])) <= r["radius"] and r["next_lower_bound"] <= w[K]
    old_term = 2 * np.linalg.norm(w, np.inf) * (1 - np.sqrt(1 - r["eta"]))
    assert r["radius"] < old_term
    assert r["eps_decomposition"] >= r["invariance_total"]


def test_s2_fails_only_when_the_residual_itself_is_above_the_target():
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    x = V[:, 0] + 1e-5 * V[:, 9]
    x /= np.linalg.norm(x)
    theta = float(x @ (H @ x))
    s = ce.certify(ce.Claim([theta], x[:, None], operator=H, kind="subset", accuracy_target=1e-7), spec).statement("S2.eigenpairs")
    assert s["status"] == "FAILED" and s["evidence"]["failure"] == "residual above the accuracy target"
    # an exact eigenvector and a target between its residual (rounding) and the radius that bounds it
    s0 = ce.certify(ce.Claim(w[:1], V[:, :1], operator=H, kind="subset"), spec).statement("S2.eigenpairs")
    res = np.linalg.norm(H @ V[:, 0] - w[0] * V[:, 0])
    target = float(np.sqrt(max(res, 1e-17) * s0["evidence"]["max_radius"]))
    assert res < target < s0["evidence"]["max_radius"]
    s = ce.certify(ce.Claim(w[:1], V[:, :1], operator=H, kind="subset", accuracy_target=target), spec).statement("S2.eigenpairs")
    assert s["status"] == "INCONCLUSIVE" and s["evidence"]["diagnosis"] == "radius above the accuracy target, residual norms below it"


@pytest.mark.parametrize("matrix_free", [False, True])
def test_a_matrix_free_producer_is_compared_and_the_bounds_use_the_declared_operator(matrix_free):
    spec = ce.heisenberg_chain(8)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    good = spla.aslinearoperator(H)
    opts = ce.Options(matrix_free=matrix_free, only=("S1", "S2"))
    c = ce.certify(ce.Claim(w[:1], V[:, :1], operator=good, kind="subset"), spec, opts)
    s1 = c.statement("S1.model_fidelity")
    assert s1["status"] == "CERTIFIED" and "does not bound its distance" in s1["summary"]
    assert s1["evidence"]["producer_comparison"]["result"] == "agree"
    if matrix_free:
        assert any("2^-1022" in a for a in s1["assumptions"]) and any("binary64" in a for a in s1["assumptions"])
    assert c.statement("S2.eigenpairs")["evidence"]["radius_refers_to"] == "declared model (spec)"
    # a difference below the tolerance of the comparison goes unseen, and the radius does not depend on it
    E = sp.csr_matrix(([1e-14, 1e-14], ([3, 5], [5, 3])), shape=H.shape)
    c2 = ce.certify(ce.Claim(w[:1], V[:, :1], operator=spla.aslinearoperator((H + E).tocsr()), kind="subset"), spec, opts)
    assert c2.statement("S1.model_fidelity")["status"] == "CERTIFIED"
    assert c2.arrays["radius"][0] == c.arrays["radius"][0]
    bad = spla.aslinearoperator((H + sp.identity(H.shape[0]) * 1e-3).tocsr())
    assert ce.certify(ce.Claim(w[:1], V[:, :1], operator=bad, kind="subset"), spec, opts).statement("S1.model_fidelity")["status"] == "FAILED"


@pytest.mark.parametrize("matrix_free", [False, True])
def test_a_product_that_is_not_finite_never_agrees(matrix_free):
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())

    def one_nan(x):
        y = H @ x
        y[0] = np.nan
        return y
    op = spla.LinearOperator(H.shape, matvec=one_nan, dtype=float)
    c = ce.certify(ce.Claim(w[:1], V[:, :1], operator=op, kind="subset"), spec, ce.Options(matrix_free=matrix_free, only=("S1",)))
    assert c.statement("S1.model_fidelity")["status"] == "FAILED"


@pytest.mark.parametrize("factor, status", [(2.0, "FAILED"), (1.0, "CERTIFIED")])
def test_the_comparison_on_random_vectors_does_not_underflow(factor, status):
    """With J = 1e-165 the squares in the norms of the products underflow; twice the operator must still differ."""
    spec = ce.heisenberg_chain(6, J=1e-165)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(ce.build_bitwise(ce.heisenberg_chain(6)).toarray())
    op = spla.LinearOperator(H.shape, matvec=lambda x: factor * (H @ x), dtype=float)
    c = ce.certify(ce.Claim(w[:1] * 1e-165, V[:, :1], operator=op, kind="subset"), spec, ce.Options(only=("S1",)))
    assert c.statement("S1.model_fidelity")["status"] == status


def test_a_producer_shift_within_s1_does_not_fail_a_correct_pair():
    """The residual is measured with the producer's matrix; the part that the model shift explains does not count."""
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    from certify_ed.construct import product_tolerance
    t = 0.9 * product_tolerance(spec, float(abs(H).max()))
    c = ce.certify(ce.Claim(w[:1], V[:, :1], operator=(H + t * sp.identity(64)).tocsr(), kind="subset", accuracy_target=0.7 * t), spec)
    assert c.statement("S1.model_fidelity")["status"] == "CERTIFIED"
    assert c.statement("S2.eigenpairs")["status"] == "INCONCLUSIVE"


def _strassen(A, B):
    n = len(A)
    if n <= 16:
        return A @ B
    m = n // 2
    a, b, c, d = A[:m, :m], A[:m, m:], A[m:, :m], A[m:, m:]
    e, f, g, h = B[:m, :m], B[:m, m:], B[m:, :m], B[m:, m:]
    p1, p2, p3, p4 = _strassen(a, f - h), _strassen(a + b, h), _strassen(c + d, e), _strassen(d, g - e)
    p5, p6, p7 = _strassen(a + d, e + h), _strassen(b - d, g + h), _strassen(a - c, e + f)
    return np.block([[p5 + p4 - p2 + p6, p1 + p2], [p3 + p4, p1 + p5 - p3 - p7]])


def test_the_probe_checks_the_products_entry_by_entry():
    checks = fp.probe_float_environment()["checks"]
    assert checks["gemm_componentwise"] and checks["sparse_product_componentwise"]
    rng = np.random.default_rng(3)
    n = 256
    A = rng.standard_normal((n, n)) * (2.0 ** -(np.arange(n) * 40 // n))[:, None]
    B = rng.standard_normal((n, n))
    rows, cols = rng.integers(192, n, 16), rng.integers(0, n, 16)
    assert fp._entries_obey_gamma(A, B, A @ B, rows, cols)
    assert not fp._entries_obey_gamma(A, B, _strassen(A, B), rows, cols)
    assert not fp._entries_obey_gamma(A, B, (A.astype("f4") @ B.astype("f4")).astype(float), rows, cols)
    C = A @ B
    C[rows[0], cols[0]] = np.nan
    assert not fp._entries_obey_gamma(A, B, C, rows, cols)


def test_the_block_counts_of_e0_agree_with_the_entrywise_ones():
    pytest.importorskip("flint")
    sys.path.insert(0, EXPERIMENTS)
    try:
        from ball_counts import count_below, count_below_block
    finally:
        sys.path.remove(EXPERIMENTS)
    rng = np.random.default_rng(1)
    for _ in range(6):
        n = int(rng.integers(5, 60))
        A = rng.standard_normal((n, n))
        A = (A + A.T) / 2
        s = float(rng.uniform(-5, 5))
        assert count_below_block(A, s, block=int(rng.integers(3, 30))) == count_below(A, s) == int(np.sum(la.eigvalsh(A) < s))
    H = ce.build_bitwise(ce.heisenberg_chain(8), ce.u1_state_set(ce.heisenberg_chain(8), 4))
    w = la.eigvalsh(H.toarray())
    assert count_below_block(H, float((w[0] + w[1]) / 2)) == 1


@pytest.mark.parametrize("only", [None, ("S2",)])
def test_s2_names_the_hypotheses_of_the_matrix_free_operator(only):
    """Also when S1, which carries them too, is not selected."""
    spec = ce.heisenberg_chain(6)
    w, V = la.eigh(ce.build_bitwise(spec).toarray())
    c = ce.certify(ce.Claim(w[:1], V[:, :1], kind="subset"), spec, ce.Options(matrix_free=True, only=only))
    s2 = c.statement("S2.eigenpairs")
    assert s2["status"] == "CERTIFIED" and "amplitude_hypothesis" in s2["evidence"]
    assert any("D-02" in a for a in s2["assumptions"])
