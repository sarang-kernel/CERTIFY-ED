"""Squares of norm bounds under an upward rounding are products, not library powers (3.3.1.dev0).

On the path with the BLAS Gram matrix, enclosure._cluster_bound adds gamma_dot(n) ||X||_F^2 to eta, with ||X||_F^2
bounded by the square of fro_upper(X), whose slack (1 + 5u)^2 covers the rounding of one product and the two roundings
of gamma_dot; compose.certify_low_energy, sectors.audit_sector and sectors.audit_label have the same form. By the
rounding table of docs/proofs/thm2_polar-factor.md a library power was covered while within about three ulps of the
square (one with the guard 1 + 3u of the independent verdict; a reading that awaits Sarang's check, D-12); on the
Windows workstation `x ** 2` was one ulp off the correctly rounded square in 2 of 2000 random cases of the test below,
while the product, an IEEE operation, is always correctly rounded. No bound on the library function is established.
The bound of the S4 quantum numbers (eigenspace) and the Lemma 5 term of variational have no power either since they
are evaluated upward (docs/proofs/s4_quantum-numbers.md; tests/test_s4_quantum_numbers_fp.py).
"""
import ast
import inspect
import math
import textwrap
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.linalg as la

from certify_ed import compose, eigenspace, enclosure, sectors, variational
from certify_ed.enclosure import OperatorAdapter, _cluster_bound, residuals
from certify_ed.fp import ULP_MIN, fro_upper, gamma_dot, gram_additive_term, up
from conftest import eigh_dense


@pytest.mark.parametrize("fn", [enclosure._cluster_bound, compose.certify_low_energy, sectors.audit_sector,
                                sectors.audit_label, eigenspace.certify_quantum_numbers,
                                eigenspace.quantum_number_bound,
                                variational.certify_variational])
def test_no_library_power_of_a_computed_value(fn):
    """A power whose base is a computed value (not a constant such as 2 ** 20) is absent."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    powers = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
              and not isinstance(n.left, ast.Constant)]
    assert not powers, [ast.unparse(n) for n in powers]


def _is_nearest(v, exact):
    d = abs(F(v) - exact)
    return all(abs(F(w) - exact) >= d for w in (math.nextafter(v, -math.inf), math.nextafter(v, math.inf)))


def test_the_product_is_the_correctly_rounded_square():
    rng = np.random.default_rng(20261128)
    for _ in range(2000):
        n, g = rng.integers(1, 40), rng.integers(1, 6)
        X = rng.standard_normal((n, g)) * 10.0 ** rng.integers(-150, 150)
        xf = float(fro_upper(X))
        assert _is_nearest(xf * xf, F(xf) ** 2)


def _exact_gram_defect_fro(X):
    """||X^H X - I||_F in exact rationals, squared (real and imaginary parts as Fractions)."""
    n, g = X.shape
    re = [[F(float(v)) for v in X[:, j].real] for j in range(g)]
    im = [[F(float(v)) for v in X[:, j].imag] for j in range(g)]
    total = F(0)
    for a in range(g):
        for b in range(g):
            r = sum(re[a][i] * re[b][i] + im[a][i] * im[b][i] for i in range(n)) - (1 if a == b else 0)
            s = sum(re[a][i] * im[b][i] - im[a][i] * re[b][i] for i in range(n))
            total += r * r + s * s
    return total


@pytest.mark.parametrize("cplx", [False, True])
def test_the_blas_gram_branch_of_the_cluster_bound(monkeypatch, cplx):
    """With EXACT_GRAM_BUDGET = 0 the changed line runs: eta equals the formula with the product and bounds the exact
    Gram defect."""
    rng = np.random.default_rng(7)
    n, g = 9, 3
    A = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if cplx else 0)
    A = (A + A.conj().T) / 2
    w, V = la.eigh(A)
    X = V[:, :g] @ (np.eye(g) + 0.1 * rng.normal(size=(g, g)))
    X = X / np.linalg.norm(X, axis=0)
    mu = w[:g] + 1e-6 * rng.normal(size=g)
    ad = OperatorAdapter(A)
    res = residuals(ad, mu, X)
    monkeypatch.setattr(enclosure, "EXACT_GRAM_BUDGET", 0)
    out = _cluster_bound(X, res, list(range(g)))
    assert out is not None
    eta = out[1]
    xf = fro_upper(X)
    G = X.conj().T @ X
    expected = up(fro_upper(G - np.eye(g)) + gamma_dot(n, cplx) * (xf * xf)) + gram_additive_term(g, n, cplx)
    expected += 2 * ULP_MIN                                    # the order of the library: (up(...) + term) + 2 u_min
    assert eta == pytest.approx(expected, rel=1e-14, abs=0)    # one BLAS call and two need not round alike
    assert F(eta) ** 2 >= _exact_gram_defect_fro(X)            # eta >= ||X^H X - I||_F >= ||X^H X - I||_2


def test_the_isometry_defect_of_audit_sector_pins_the_product():
    """The value of the changed line of sectors.audit_sector (a value test sees a product changed into a sum or a
    doubling, which the syntax test does not)."""
    import scipy.sparse as sp

    rng = np.random.default_rng(11)
    n, d = 10, 3
    A = rng.normal(size=(n, n))
    H = sp.csr_matrix((A + A.T) / 2)
    V = np.linalg.qr(rng.normal(size=(n, d)))[0]
    Vs = sp.csr_matrix(V)
    Hs = sp.csr_matrix(V.T @ H.toarray() @ V)
    audit = sectors.audit_sector(H, Vs, Hs)
    G = (Vs.T @ Vs - sp.identity(d, format="csr")).tocsr()
    wv = int(np.diff(sp.csc_matrix(Vs).indptr).max())
    vf = fro_upper(Vs)
    assert audit.isometry_defect == up(fro_upper(G) + gamma_dot(wv, False) * (vf * vf))
    assert F(audit.isometry_defect) ** 2 >= _exact_gram_defect_fro(V)


def test_the_eta_of_certify_low_energy_pins_the_product():
    """The value of the changed line of compose.certify_low_energy, where an E6 mutant (Pow -> Mult) survived the 3.3.0
    evidence run: the six-site Heisenberg chain split into its U(1) sectors."""
    import scipy.sparse as sp

    import certify_ed as ce
    from certify_ed.compose import SectorResult, certify_low_energy
    from certify_ed.construct import full_state_set

    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w = la.eigvalsh(H.toarray())
    full = full_state_set(spec)
    secs = []
    for nup in range(spec.n_sites + 1):
        idx, _ = full.index_of(ce.u1_state_set(spec, nup).states_in_order())
        Vs = sp.csr_matrix((np.ones(idx.size), (idx, np.arange(idx.size))), shape=(H.shape[0], idx.size))
        Hs = (Vs.T @ H @ Vs).toarray()
        ws, Vw = eigh_dense(Hs)                                # SciPy 1.8 to 1.10 refuse the 1x1 sectors
        secs.append(SectorResult(f"nup={nup}", Vs, sp.csr_matrix(Hs), ws, Vw))
    out = certify_low_energy(spec, secs, float((w[4] + w[5]) / 2), H_full=H)
    W = sp.hstack([sp.csr_matrix(s.V) for s in secs]).tocsc()
    G = (W.T @ W - sp.identity(W.shape[1], format="csc")).tocsr()
    wf = fro_upper(W)
    assert out["eta"] == up(fro_upper(G) + gamma_dot(int(np.diff(W.indptr).max()), False) * (wf * wf))
    assert F(out["eta"]) ** 2 >= _exact_gram_defect_fro(W.toarray())    # here W^T W = I: the defect is 0


def test_the_isometry_defect_of_audit_label_pins_the_product():
    """The value of the changed line of sectors.audit_label (the complex constant of the label path, the moduli of
    the stored entries), and the bound against the exact isometry defect of the stored basis."""
    import scipy.sparse as sp

    import certify_ed as ce
    from certify_ed.fp import modulus_up

    spec = ce.heisenberg_chain(6)
    rng = np.random.default_rng(13)
    V = np.linalg.qr(rng.normal(size=(2 ** 6, 3)))[0]
    rec = sectors.audit_label(spec, sp.csr_matrix(V))
    Vd = sp.csr_matrix(V)
    gram = (Vd.T @ Vd - sp.identity(3)).tocsr()
    assert gram.nnz
    vf = fro_upper(modulus_up(Vd.data))
    expected = up(fro_upper(gram.data) + gamma_dot(int(np.diff(Vd.tocsc().indptr).max()) + 1, True) * (vf * vf))
    assert rec["isometry_defect_upper"] == float(expected)
    assert F(rec["isometry_defect_upper"]) ** 2 >= _exact_gram_defect_fro(V)
