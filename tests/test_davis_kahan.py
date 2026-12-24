"""C-12, C-13: the sin(Theta) bound of S4 on planted matrices, approximate-symmetry labels, fidelities
(certify_ed.davis_kahan; docs/proofs/E-07_davis_kahan.md)."""
import math

import numpy as np
import pytest
import scipy.linalg as la

import certify_ed as ce
from certify_ed import davis_kahan as dk
from certify_ed.correlations import site_operator
from certify_ed.eigenspace import EigenspaceCertificate, certify_eigenspace


@pytest.fixture(scope="module")
def ring8():
    spec = ce.heisenberg_chain(8)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    return spec, H, w, V


def _s4(cert):
    s4 = [s for s in cert.statements if s["id"] == "S4.eigenspaces"][0]
    assert s4["status"] == "CERTIFIED", s4["summary"]
    return s4


# ------------------------------------------------------------------------------------------------ E-07
def test_the_sin_theta_bound_is_the_cluster_radius_over_the_distance(ring8):
    """Theorem 6: s = rho / dist, with rho the cluster radius of the record and dist measured from the claimed values
    (so at least the separation, which is measured from the enclosure of the cluster's eigenvalues)."""
    spec, H, w, V = ring8
    cert = ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, ce.Options(eigenspaces="all"))
    for cl in _s4(cert)["evidence"]["clusters"]:
        assert cl["distance_lower_bound"] >= cl["separation_lower_bound"] > 0
        assert cl["rho"] == cl["eigenvalue_bound"]
        q = cl["rho"] / cl["distance_lower_bound"]
        assert q <= cl["sin_theta_bound"] <= q * (1 + 1e-12)
        assert cl["projector_error_bound"] >= cl["sin_theta_bound"] + cl["eta"] * (1 - 1e-12)


def _planted(rng, n, g, gap, eps, eta_scale, cplx):
    """A with a planted cluster (eigenvalues near 0, the rest beyond +-gap); X = (Q_c + eps W) M."""
    Qf, _ = np.linalg.qr(rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0))
    lam = np.concatenate([rng.uniform(-0.1, 0.1, g), rng.choice([-1, 1], n - g) * (gap + rng.uniform(0, 1, n - g))])
    A = (Qf * lam) @ Qf.conj().T
    A = (A + A.conj().T) / 2
    Q = Qf[:, :g]
    W = Qf[:, g:] @ (rng.standard_normal((n - g, g)) + (1j * rng.standard_normal((n - g, g)) if cplx else 0))
    W /= np.linalg.norm(W, 2)
    M = np.eye(g) + eta_scale * rng.standard_normal((g, g))
    X = (Q + eps * W) @ M
    P = Q @ Q.conj().T
    return A, X, P, lam


def _theorem6(A, X, dist):
    """The bound of eigenspace.certify_eigenspace for X with its Rayleigh quotients (None: no bound below 1), and mu."""
    mu = np.real(np.einsum("ij,ij->j", X.conj(), A @ X) / np.einsum("ij,ij->j", X.conj(), X))
    R = A @ X - X * mu
    g = X.shape[1]
    eta = np.linalg.norm(X.conj().T @ X - np.eye(g), 2) * (1 + 1e-12)
    rho = np.linalg.norm(R, 2) / math.sqrt(1 - eta) * (1 + 1e-12)
    d = dist(mu) if callable(dist) else dist
    ec = certify_eigenspace(X, list(range(g)), mu, rho, eta, d, distance=d)
    return None if ec is None else ec.sin_theta


def _sin_theta(X, P):
    Qh, _ = la.polar(X)
    return np.linalg.norm(Qh @ Qh.conj().T - P, 2)


def test_theorem6_bounds_the_exact_sin_theta_on_planted_matrices():
    rng = np.random.default_rng(0)
    n_ok = 0
    for trial in range(40):
        n, g = int(rng.integers(6, 16)), int(rng.integers(1, 4))
        cplx = bool(rng.integers(0, 2))
        gap = rng.uniform(0.5, 3.0)
        A, X, P, lam = _planted(rng, n, g, gap, 10.0 ** rng.uniform(-6, -1.5), 10.0 ** rng.uniform(-6, -1.5), cplx)
        others = lam[g:]
        s = _theorem6(A, X, lambda mu: float(np.min(np.abs(others - np.clip(others, mu.min(), mu.max())))) * (1 - 1e-12))
        assert s is not None and _sin_theta(X, P) <= s, (trial, _sin_theta(X, P), s)
        n_ok += 1
    assert n_ok == 40


def test_negative_control_planted_gap_violation_breaks_the_bound():
    """If the distance overstates the true one (an eigenvalue sits inside the claimed gap), the quotient can undercut
    the exact sin(theta): the hypothesis must come from S3, as in S4."""
    rng = np.random.default_rng(1)
    broken = 0
    for _ in range(20):
        A, X, P, lam = _planted(rng, 10, 1, 1.0, 0.3, 0.0, False)     # a large rotation towards the other eigenvectors
        s = _theorem6(A, X, 50.0)                                      # false hypothesis: no eigenvalue within 50
        broken += int(s is not None and s < _sin_theta(X, P))
    assert broken > 0
    x = np.eye(2)[:, :1]                                               # eta >= 1, or no distance: no certificate
    assert certify_eigenspace(x, [0], np.array([0.0]), 1e-3, 1.0, 1.0) is None
    assert certify_eigenspace(x, [0], np.array([0.0]), 1e-3, 0.1, 0.0) is None


# ------------------------------------------------------------------------------------------------ C-12
def test_approximate_symmetry_labels_exact_and_perturbed(ring8):
    spec, H, w, V = ring8
    Sz = sum(site_operator(spec, "z", (i,)) for i in range(8)).tocsr()
    Sx0 = site_operator(spec, "x", (0,))
    S_pert = (Sz + 1e-3 * Sx0).tocsr()
    opts = ce.Options(eigenspaces="all", approximate_symmetries={"Sz": (Sz.diagonal(), 1.0), "Sz_pert": (S_pert, 1.0),
                                                                 "Sz_vals": (Sz, None, [-4, -3, -2, -1, 0, 1, 2, 3, 4])})
    cert = ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, opts)
    comm_true = np.linalg.norm((H @ S_pert - S_pert @ H).toarray(), 2)
    for cl in _s4(cert)["evidence"]["clusters"]:
        g = len(cl["members"])
        expect = [0.0] if g == 1 else [-1.0, 0.0, 1.0]
        for name in ("Sz", "Sz_pert", "Sz_vals"):
            q = cl["quantum_numbers"][name]
            assert q["approximate_symmetry"] and q["status"] == "CERTIFIED", (name, q)
            assert q["certified_values"] == expect
            assert q["hypothesis"]["statement"] == "||[H, S]||_2 <= c"
        assert cl["quantum_numbers"]["Sz"]["hypothesis"]["commutator_bound"] < 1e-12          # exact symmetry: rounding only
        c = cl["quantum_numbers"]["Sz_pert"]["hypothesis"]["commutator_bound"]
        assert comm_true <= c <= comm_true * 1.5 + 1e-10
        assert cl["quantum_numbers"]["Sz_pert"]["bound"] > cl["quantum_numbers"]["Sz"]["bound"]


def test_approximate_symmetry_bound_contains_an_eigenvalue_of_S_and_fails_safely_when_loose(ring8):
    spec, H, w, V = ring8
    Sz = sum(site_operator(spec, "z", (i,)) for i in range(8)).tocsr()
    Sx0 = site_operator(spec, "x", (0,))
    for amp, expect_status in ((0.05, "CERTIFIED"), (0.6, "INCONCLUSIVE")):
        S = (Sz + amp * Sx0).tocsr()
        cert = ce.certify(ce.Claim(w[:1], V[:, :1], operator=H, kind="lowest"), spec,
                          ce.Options(eigenspaces="all", approximate_symmetries={"S": (S, 1.0)}))
        q = _s4(cert)["evidence"]["clusters"][0]["quantum_numbers"]["S"]
        assert q["status"] == expect_status, q
        eig_S = la.eigvalsh(S.toarray())
        for m in q["estimates"]:
            assert np.min(np.abs(eig_S - m)) <= q["bound"]          # an eigenvalue of S within D of each label
        if expect_status == "INCONCLUSIVE":
            assert "certified_values" not in q and q["bound"] >= 0.5
    # without a stored reference matrix the label is not checked
    ec = EigenspaceCertificate([0], [0.0], 1.0, 0.0, 0.0, 1e-12, 1e-12)
    dk.labels_hook(ec, V[:, :1], {"S": (Sz, 1.0)}, None)
    assert ec.quantum_numbers["S"]["status"] == "NOT-CHECKED" and ec.quantum_numbers["S"]["reason_code"] == "NEEDS_MATRIX"


def test_the_labels_use_the_separation_from_the_cluster_eigenvalue_enclosure(ring8, monkeypatch):
    """The label record takes S4's separation, which is measured from J = [a - eps, b + eps] of Lemma S
    (thm6_projector.md); eps and J are recorded rounded outward. The cluster bound eps is made smaller than the S2 radii
    here, so that the hull of the members' S2 intervals is wider than J (the bounds of this run are not valid; only the
    recorded interval and separation are checked)."""
    import sys
    from fractions import Fraction as F

    from certify_ed.fp import lower_float, upper_float
    cm = sys.modules["certify_ed.certify"]
    spec, H, w, V = ring8
    Sz = sum(site_operator(spec, "z", (i,)) for i in range(8)).tocsr()
    encs = []
    cluster_bound, enclose = cm._cluster_bound, cm.enclose

    def smaller(*a, **k):
        r = cluster_bound(*a, **k)
        return r if r is None else (r[0] * 1e-9,) + tuple(r[1:])

    def keep(*a, **k):
        encs.append(enclose(*a, **k))
        return encs[-1]
    monkeypatch.setattr(cm, "_cluster_bound", smaller)
    monkeypatch.setattr(cm, "enclose", keep)
    Vp = V[:, :4] + 1e-5 * np.random.default_rng(1).standard_normal((V.shape[0], 4))
    cert = ce.certify(ce.Claim(w[:4], Vp, kind="lowest"), spec,
                      ce.Options(eigenspaces="all", approximate_symmetries={"Sz": (Sz, 1.0)}))
    clusters = _s4(cert)["evidence"]["clusters"]
    assert len(clusters) == 2
    for cl in clusters:
        a, b, e = min(cl["claimed"]), max(cl["claimed"]), cl["eigenvalue_bound"]
        J = (F(a) - F(e), F(b) + F(e))
        assert cl["eigenvalue_enclosure"] == [lower_float(J[0])[0], upper_float(J[1])[0]]
        assert cl["quantum_numbers"]["Sz"]["separation"] == cl["separation_lower_bound"]
        # at most the distance from J to the S2 interval of every other claimed pair (taken without the model shift,
        # which only narrows it, so this is a necessary condition)
        enc = encs[-1]
        for i in set(range(enc.mu.size)) - set(cl["members"]):
            lo, hi = F(enc.mu[i]) - F(enc.radius[i]), F(enc.mu[i]) + F(enc.radius[i])
            assert F(cl["separation_lower_bound"]) <= max(lo - J[1], J[0] - hi), (cl["members"], i)


def test_a_cluster_bound_that_is_not_finite_gives_no_finite_enclosure(ring8, monkeypatch):
    """eps = inf or nan from the cluster bound: no Fraction is formed, the cluster record is INCONCLUSIVE and records
    eigenvalue_bound inf and eigenvalue_enclosure [-inf, inf]."""
    import sys
    cm = sys.modules["certify_ed.certify"]
    spec, H, w, V = ring8
    cluster_bound = cm._cluster_bound
    for bad in (math.inf, math.nan):
        monkeypatch.setattr(cm, "_cluster_bound", lambda *a, _b=bad, **k: (_b,) + tuple(cluster_bound(*a, **k)[1:]))
        cert = ce.certify(ce.Claim(w[:4], V[:, :4], kind="lowest"), spec, ce.Options(eigenspaces="all"))
        clusters = cert.statement("S4.eigenspaces")["evidence"]["clusters"]
        assert len(clusters) == 2
        for cl in clusters:
            assert cl["status"] == "INCONCLUSIVE" and cl["eigenvalue_bound"] == math.inf, (bad, cl)
            assert cl["eigenvalue_enclosure"] == [-math.inf, math.inf]


def test_the_underflow_switch_reaches_every_label_function(ring8, monkeypatch):
    """Options.underflow_check reaches certify_quantum_numbers (diagonal symmetries and the total spin) and
    approximate_symmetry_label through labels_hook; with the default a label operator of size 1e-300 is INCONCLUSIVE
    with UNDERFLOW_RISK, with underflow_check=False it is not refused for that reason."""
    import sys
    cm = sys.modules["certify_ed.certify"]
    spec, H, w, V = ring8
    Sz = sum(site_operator(spec, "z", (i,)) for i in range(8)).tocsr()
    calls = []
    qn, asl = cm.certify_quantum_numbers, dk.approximate_symmetry_label

    def spy_qn(*a, underflow_check=True, **k):
        calls.append((a[3], underflow_check))
        return qn(*a, underflow_check=underflow_check, **k)

    def spy_asl(*a, underflow_check=True, **k):
        calls.append((a[3], underflow_check))
        return asl(*a, underflow_check=underflow_check, **k)
    monkeypatch.setattr(cm, "certify_quantum_numbers", spy_qn)
    monkeypatch.setattr(dk, "approximate_symmetry_label", spy_asl)
    for flag in (True, False):
        calls.clear()
        opts = ce.Options(eigenspaces="all", underflow_check=flag,
                          symmetries={"Sz": (1e-300 * Sz.diagonal(), 1.0), "S": ("su2", None)},
                          approximate_symmetries={"Sz_t": ((1e-300 * Sz).tocsr(), None)})
        cert = ce.certify(ce.Claim(w[:4], V[:, :4], kind="lowest"), spec, opts)
        assert sorted(calls) == sorted([(n, flag) for n in ("Sz", "S", "Sz_t")] * 2), calls
        for cl in _s4(cert)["evidence"]["clusters"]:
            for name in ("Sz", "Sz_t"):
                assert (cl["quantum_numbers"][name].get("reason_code") == "UNDERFLOW_RISK") is flag, (flag, name)


# ------------------------------------------------------------------------------------------------ C-13
def test_fidelity_between_ground_states_at_two_couplings(ring8):
    spec, H, w, V = ring8
    spec2 = ce.heisenberg_chain(8, J2=0.1)
    H2 = ce.build_bitwise(spec2)
    w2, V2 = la.eigh(H2.toarray())
    o = ce.Options(eigenspaces="all", store_eigenvectors=True)
    ca = ce.certify(ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, o)
    cb = ce.certify(ce.Claim(w2[:4], V2[:, :4], operator=H2, kind="lowest"), spec2, o)
    f = dk.fidelity_from_certificates(ca, cb, [0], [0])
    exact = abs(V[:, 0] @ V2[:, 0]) ** 2
    assert f["interval"][0] <= exact <= f["interval"][1] and f["bound"] < 1e-11 and f["cluster_size"] == 1
    assert "fidelity" in f["statement"] and f["a"]["hash"] != f["b"]["hash"]
    # the triplet subspaces (g = 3): tr(P_1 P_2) exact from the eigenvectors, basis independent
    f3 = dk.fidelity_from_certificates(ca, cb, [1, 2, 3], [1, 2, 3])
    P1, P2 = V[:, 1:4] @ V[:, 1:4].T, V2[:, 1:4] @ V2[:, 1:4].T
    exact3 = float(np.trace(P1 @ P2))
    assert f3["interval"][0] <= exact3 <= f3["interval"][1] and f3["cluster_size"] == 3 and f3["per_state_interval"][1] <= 1.0
    with pytest.raises(ValueError, match="same dimension"):
        dk.certified_fidelity(V[:, :1], 0.0, 0.0, V2[:, :3], 0.0, 0.0)
    cc = ce.certify(ce.Claim(w[:1], V[:, :1], operator=H, kind="lowest"), spec, ce.Options(eigenspaces="all"))
    with pytest.raises(ValueError, match="stored eigenvectors"):
        dk.fidelity_from_certificates(cc, cb, [0], [0])


def test_fidelity_interval_contains_the_exact_value_for_planted_rotations():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n, g = int(rng.integers(5, 12)), int(rng.integers(1, 3))
        Q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
        Q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        P1, P2 = Q1[:, :g] @ Q1[:, :g].T, Q2[:, :g] @ Q2[:, :g].T
        exact = float(np.trace(P1 @ P2))
        # claimed vectors rotated by known angles into the complements, scaled (eta > 0)
        a1, a2 = rng.uniform(0, 0.3), rng.uniform(0, 0.3)
        X1 = (math.cos(a1) * Q1[:, :g] + math.sin(a1) * Q1[:, g:2 * g]) * rng.uniform(0.9, 1.1)
        X2 = (math.cos(a2) * Q2[:, :g] + math.sin(a2) * Q2[:, g:2 * g]) * rng.uniform(0.9, 1.1)
        eta1 = np.linalg.norm(X1.T @ X1 - np.eye(g), 2) * (1 + 1e-12)
        eta2 = np.linalg.norm(X2.T @ X2 - np.eye(g), 2) * (1 + 1e-12)
        rec = dk.certified_fidelity(X1, math.sin(a1) * (1 + 1e-12), eta1, X2, math.sin(a2) * (1 + 1e-12), eta2)
        assert rec["interval"][0] <= exact <= rec["interval"][1]
