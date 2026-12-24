"""Inputs outside the hypotheses of a statement, and texts of statements (23 December 2026). Each case gave a CERTIFIED
or FAILED statement that was not true, or a printed interval that was narrower than the proved one, before the change it
names."""
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

import certify_ed as ce
from certify_ed.certify import Claim, Options, certify
from certify_ed.construct import StateSet, build_bitwise
from certify_ed.declared import contributions_leave, non_hermitian_part, spec_hermitian
from certify_ed.eigenspace import certify_eigenspace, certify_observable
from certify_ed.localops import LocalSpace
from certify_ed.spec import ModelSpec, heisenberg_chain

HALF = LocalSpace.spin_space("1/2")


def _st(cert, key):
    return cert.statement(key)["status"]


def _ends(text):
    i, j = text.index("["), text.index("]")
    lo, hi = text[i + 1:j].split(",")
    return Fraction(lo.strip()), Fraction(hi.strip())


# ------------------------------------------------------------------ the declared model
def test_exact_hermiticity_and_closure_tests_agree_with_the_matrix():
    from certify_ed.checker import exact_matrix, is_hermitian_exact
    rng = np.random.default_rng(3)
    spaces = [HALF, LocalSpace.spin_space("1/2", "pauli"), LocalSpace.spin_space(1), LocalSpace.spin_space("3/2"),
              LocalSpace.fermion_space(), LocalSpace.fermion_space("lower"), LocalSpace.boson_space(2)]
    adj = {"+": "-", "-": "+"}
    seen = set()
    for k in range(240):
        L = spaces[k % len(spaces)]
        N = int(rng.integers(1, 4))
        static = []
        for _ in range(int(rng.integers(1, 4))):
            m = int(rng.integers(1, 4))
            op = "".join(rng.choice(list(L.letters), m))
            s = [int(x) for x in rng.integers(0, N, m)]
            c = complex(rng.choice([1.0, 0.5, -2.0, 0.3, 1j, 0.3 + 0.1j]))
            static.append([op, [[c] + s]])
            if rng.random() < 0.8:
                static.append(["".join(adj.get(ch, ch) for ch in op[::-1]), [[c.conjugate()] + s[::-1]]])
        spec = ModelSpec.from_static(N, L, static)
        herm = is_hermitian_exact(exact_matrix(spec))
        seen.add(herm)
        assert spec_hermitian(spec) == herm
        st = StateSet(np.sort(rng.choice(spec.dim, int(rng.integers(1, spec.dim + 1)), replace=False)), "descending", "set")
        assert contributions_leave(spec, st, chunk=3) == (build_bitwise(spec, st, return_leak=True)[1] > 0)
    assert seen == {True, False}
    part = non_hermitian_part(ModelSpec.from_static(2, HALF, [["+-", [[1.0, 0, 1]]]]))
    assert part["adjoint_coefficient"] == [0.0, 0.0] and part["operator"] == [[0, [1, 0]], [1, [0, 1]]]


@pytest.mark.parametrize("opts", [Options(), Options(reference_max_dim=1), Options(matrix_free=True)])
def test_a_model_that_is_not_hermitian_is_refused_on_every_path(opts):
    spec = ModelSpec.from_static(1, HALF, [["+", [[1e10, 0]]], ["-", [[1e-12, 0]]]])
    H = build_bitwise(spec).toarray()
    x = np.eye(2)[:, [int(np.argmin(np.linalg.norm(H, axis=0)))]]
    cert = certify(Claim([0.0], x, kind="subset"), spec, opts)
    assert _st(cert, "S1.model_fidelity") == "FAILED"


@pytest.mark.parametrize("opts", [Options(), Options(reference_max_dim=1), Options(matrix_free=True)])
def test_a_state_set_that_a_term_leaves_is_refused_on_every_path(opts):
    spec = ModelSpec.from_static(2, HALF, [["x", [[1.0, 0]]], ["z", [[0.1, 1]]]])
    st = StateSet(np.array([0, 1, 2]), "ascending", "three states")
    w, V = np.linalg.eigh(build_bitwise(spec, st).toarray())
    cert = certify(Claim(w, V, states=st, kind="subset"), spec, opts)
    assert _st(cert, "S1.model_fidelity") == "FAILED"


def test_assembly_is_about_the_declared_model():
    from certify_ed.compose import SectorResult, certify_low_energy
    spec = heisenberg_chain(4)
    H = sp.csr_matrix(build_bitwise(spec))

    def one(M):
        w, V = np.linalg.eigh(M.toarray())
        return [SectorResult("all", sp.identity(16, format="csr"), M, w[:1], V[:, :1])], float((w[0] + w[1]) / 2)
    secs, cut = one(H)
    good = certify_low_energy(spec, secs, cut)
    same = certify_low_energy(spec, secs, cut, H_full=H)
    assert good["status"] == same["status"] == "CERTIFIED" and same["radius"] == good["radius"]
    # a caller's matrix that differs from the declared model: its distance enters the radius
    M = (H + sp.identity(16) * 0.25).tocsr()
    secs, cut = one(M)
    r = certify_low_energy(spec, secs, cut, H_full=M)
    assert r["status"] != "CERTIFIED" or r["radius"] >= 0.25
    # a declared model that is not Hermitian
    bad = ModelSpec.from_static(4, spec.local, [[t.op, [[c, *s] for c, s in t.couplings]] for t in spec.terms]
                                + [["+-", [[1.0, 0, 1]]]])
    assert certify_low_energy(bad, one(H)[0], cut)["status"] == "FAILED"


def test_a_scan_and_a_trial_state_need_a_hermitian_model():
    from certify_ed.sweep import certified_sweep
    from certify_ed.variational import certify_variational

    def family(c):
        return ModelSpec.from_static(1, HALF, [["z", [[1.0, 0]]], ["+", [[c, 0]]], ["-", [[c, 0]]]])
    h1 = ModelSpec.from_static(1, HALF, [["z", [[0.0, 0]]], ["+", [[1.0, 0]]], ["-", [[0.0, 0]]]])
    with pytest.raises(ValueError, match="not Hermitian"):
        certified_sweep(family, [0.0, 0.1], h1_spec=h1)
    with pytest.raises(ValueError, match="not Hermitian"):
        certify_variational(None, np.array([1.0, 0.0]), spec=h1)
    leaving = ModelSpec.from_static(2, HALF, [["x", [[1.0, 0]]]])
    with pytest.raises(ValueError, match="leaves the state set"):
        certify_variational(None, np.array([1.0, 0.0, 0.0]), spec=leaving, states=StateSet(np.array([0, 1, 2]), "ascending", "3"))


# ------------------------------------------------------------------ claims of the wrong shape
def test_the_exact_recheck_needs_one_vector_per_value_and_one_row_per_state():
    pytest.importorskip("flint")
    from certify_ed.basis import translation
    from certify_ed.checker import exact_recheck_lowest
    from certify_ed.construct import full_state_set
    from certify_ed.exact_sectors import exact_recheck_sector_lowest
    spec = heisenberg_chain(4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    with pytest.raises(ValueError, match="one row per"):
        exact_recheck_sector_lowest(spec, full_state_set(spec), [translation(spec)], {}, [w[0], 777.0], V[:, :1])
    fer = ModelSpec.from_static(2, LocalSpace.fermion_space(), [["nn", [[5.0, 0, 1]]]])
    with pytest.raises(ValueError, match="one row per"):
        exact_recheck_lowest(fer, [5.0], np.array([[1.0]]))
    with pytest.raises(ValueError):
        exact_recheck_lowest(spec, [], np.zeros((16, 0)))


def test_entanglement_needs_vectors_on_the_state_set():
    from certify_ed.entanglement import certify_entanglement
    ec = certify_eigenspace(np.eye(4)[:, :1], [0], np.array([0.0]), 1e-15, 1e-15, 1.0)
    r = certify_entanglement(ec, np.eye(4)[:, :1], np.arange(8), 3, 2, [0])
    assert r["status"] == "NOT_CHECKED" and "rows" in r["reason"]


def test_entropy_of_a_product_state_with_a_tiny_second_amplitude():
    from certify_ed.entanglement import certify_entanglement
    for v in (1e-40, 5e-324):
        x = np.array([1.0, 0.0, 0.0, v])[:, None]
        ec = certify_eigenspace(x, [0], np.array([0.0]), 1e-16, 1e-15, 1.0)
        r = certify_entanglement(ec, x, np.arange(4), 2, 2, [0])
        assert r["status"] == "CERTIFIED" and r["certified_interval"][0] == 0.0


def test_an_observable_needs_a_hermitian_operator_and_a_norm_bound():
    n = 64
    ec = certify_eigenspace(np.eye(n)[:, :1], [0], np.array([0.0]), 1e-3, 1e-15, 1.0)
    O = np.zeros((n, n))
    O[1:, 0] = 1.0
    with pytest.raises(ValueError, match="not Hermitian"):
        certify_observable(ec, np.eye(n)[:, :1], O, "O")
    for bad in (1e-9, -1.0, float("nan")):
        with pytest.raises(ValueError, match="not a bound"):
            certify_observable(ec, np.eye(n)[:, :1], 5.0 * np.eye(n), "O", O_norm=bad)


# ------------------------------------------------------------------ counts
class _Count:
    def __init__(self, sigma, negative, beta):
        self.sigma, self.negative, self.beta = sigma, negative, beta
        self.conclusive, self.resource_failure, self.nonfinite_bound, self.note = True, False, False, ""

    def to_dict(self):
        return {"sigma": self.sigma, "negative": self.negative, "beta": self.beta}


def _loose_counts(spectrum, tries):
    """Exact counts with a valid backward error that is as large as the distance to 0 for the first `tries` shifts."""
    seen = []

    def count(A, sigma, **_):
        seen.append(sigma)
        return _Count(sigma, int(np.sum(np.asarray(spectrum) < sigma)), 1.0000001 * abs(sigma) if len(seen) <= tries else 0.0)
    return count


def test_a_bracket_uses_the_shift_that_was_counted(monkeypatch):
    from certify_ed import degeneracy
    from certify_ed.enclosure import OperatorAdapter, enclose
    d = np.array([-1.0, 0.0, 1e-6, 3.0])
    A = sp.diags(d).tocsr()
    enc = enclose(OperatorAdapter(A), np.array([0.0]), np.eye(4)[:, 1:2])
    monkeypatch.setattr(degeneracy, "inertia_count", _loose_counts(d, 8))
    for r in degeneracy.degeneracy_counts(A, enc, [[0]]):
        assert r["shifts"] == [c["sigma"] for c in r["counts"]]
        if r["status"] == "CERTIFIED":
            lo, hi = r["bracket_inner"]
            assert np.sum((d > lo) & (d < hi)) == 1


def test_a_true_lowest_claim_is_not_refuted_by_a_shift_that_was_not_counted(monkeypatch):
    import sys
    from certify_ed.enclosure import OperatorAdapter, enclose
    cm = sys.modules["certify_ed.certify"]
    d = np.array([-1e-6, 0.0, 0.0, 1.0])
    A = sp.diags(d).tocsr()
    enc = enclose(OperatorAdapter(A), d[:2], np.eye(4)[:, :2])
    monkeypatch.setattr(cm, "inertia_count", _loose_counts(d, 50))
    st, ev, _ = cm._certify_lowest(A, d[:2], enc, Options())
    assert st != "FAILED", ev


def test_a_window_inside_the_backward_errors_certifies_nothing():
    import sys
    from certify_ed.enclosure import OperatorAdapter, enclose
    cm = sys.modules["certify_ed.certify"]
    A = np.diag([0.0, 1.0, 3.0])
    enc = enclose(OperatorAdapter(A), np.array([3.0]), np.eye(3)[:, 2:])
    st, ev, win = cm._certify_window(A, enc, 1e-20, 2e-20, Options())
    assert st == "INCONCLUSIVE" and win is None


def test_a_cut_multiplet_is_not_a_contradiction():
    pytest.importorskip("flint")
    spec = heisenberg_chain(4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())             # levels -2, -1, -1, -1, ...
    cert = certify(Claim(w[:3], V[:, :3], kind="lowest"), spec, Options(eigenspaces="all", exact_recheck=True))
    s8 = cert.statement("S8.degeneracy")
    assert s8["status"] == "INCONCLUSIVE"
    xb = [c["exact_bracket"] for c in s8["evidence"]["clusters"] if "exact_bracket" in c]
    assert {x["status"] for x in xb} == {"CERTIFIED", "INCONCLUSIVE"}


# ------------------------------------------------------------------ ranges
def test_norm_bound_of_a_tiny_matrix_and_of_a_scaled_eigenvector_matrix():
    from certify_ed.nonhermitian import certify_nonhermitian, matrix_norm2_upper
    for e in (1e-160, 1e-163, 1e-200, 1e-300, 5e-324, 1e160, 1e300):
        assert matrix_norm2_upper(e * np.eye(2)) >= e
    A, mu = np.array([[1.0, 2.0], [0.0, 3.0]]), np.array([1.0 + 1e-10, 3.0])
    for s in (1.0, 1e150, 1e161, 2.0 ** 541, 1e165):
        rec = certify_nonhermitian(A, mu, s * np.array([[1.0, 1.0], [0.0, 1.0]]))
        if {x["id"]: x["status"] for x in rec["statements"]}["N3.inclusion"] == "CERTIFIED":
            assert rec["radius"]["rho"] >= 0.99999e-10


def test_pencil_radius_when_the_product_under_the_root_leaves_the_range():
    from certify_ed.generalized import certify_generalized, pencil_residual_radii
    for b, t in ((1e100, 1e60), (1e80, 1e78), (1e150, 1e10)):
        r = certify_generalized(np.diag([b, 3 * b]), b * np.eye(2), [1 + 1e-8], np.array([[t], [0.0]]))
        e = r["enclosures"][0]
        assert e["lower"] is None or e["lower"] <= 1.0 <= e["upper"]
    b, x, mu = 5.629446397914029e-34, 3.94896562422495e-129, 2.0 ** 60
    B = np.array([[b]])
    r = pencil_residual_radii(B, B, np.array([mu]), np.array([[x]]), b / 2)["radius"][0]
    s2 = (Fraction(b) * Fraction(x) * (Fraction(mu) - 1)) ** 2
    assert Fraction(r) ** 2 >= s2 / (Fraction(b) / 2 * Fraction(b) * Fraction(x) ** 2)


def test_sparse_backward_error_covers_products_that_underflow():
    from certify_ed.ldl_residual import sparse_ldl_residual_bound
    rng = np.random.default_rng(0)
    F = Fraction
    cases = [(np.array([[1, 0, 0], [2.0 ** -600, 1, 0], [2.0 ** -600, 0, 1]]), np.zeros(3) + 2.0 ** -1000)]
    for _ in range(60):
        m = int(rng.integers(2, 6))
        sc = 2.0 ** rng.integers(-1074, -300, size=(m, m)) * (rng.random((m, m)) < 0.7)
        cases.append((np.tril(rng.standard_normal((m, m)) * sc, -1) + np.eye(m),
                      rng.standard_normal(m) * 2.0 ** rng.integers(-1074, -900)))
    for L, D in cases:
        m = len(D)
        S = (L * D) @ L.T
        S = (S + S.T) / 2
        beta = sparse_ldl_residual_bound(sp.csr_matrix(L), D, sp.csr_matrix(S), np.arange(m)).beta
        E = max(sum(abs(sum(F(float(L[i, k])) * F(float(D[k])) * F(float(L[j, k])) for k in range(m)) - F(float(S[i, j])))
                    for j in range(m)) for i in range(m))
        assert F(beta) >= E


# ------------------------------------------------------------------ two-letter correlators
def _site(spec, letter, i):
    return build_bitwise(ModelSpec.from_static(spec.n_sites, spec.local, [[letter, [[1.0, i]]]])).toarray()


@pytest.mark.parametrize("letter", ["+-", "zx", "+z", "++", "z"])
@pytest.mark.parametrize("lifted", [False, True])
def test_structure_factor_of_two_different_letters(letter, lifted):
    N = 3
    spec = ModelSpec.from_static(N, HALF, [["z", [[0.7, 0], [1.9, 1], [0.3, 2]]], ["x", [[0.4, 0], [0.2, 1], [0.9, 2]]],
                                           ["zz", [[0.5, 0, 1], [0.25, 1, 2]]]])
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    claim = (Claim(w[:2], V[:, :2], operator=build_bitwise(spec), sector_isometry=sp.identity(8, format="csr"), kind="lowest")
             if lifted else Claim(w[:2], V[:, :2], kind="lowest"))
    q = 2.0
    cert = certify(claim, spec, Options(eigenspaces="all", correlations={"C": {"letter": letter, "sites": [0, 1, 2], "q": [[q]]}}))
    cl = [c for c in cert.statement("S4.eigenspaces")["evidence"]["clusters"] if c.get("correlations")]
    assert cl
    for c in cl:
        rec = c["correlations"]["C"]
        assert rec["status"] == "CERTIFIED"
        P = V[:, c["members"]] @ V[:, c["members"]].conj().T
        C = {(i, j): np.trace(P @ _site(spec, letter[0], i) @ _site(spec, letter[-1], j)) for i in range(N) for j in range(N)}
        exact = sum(np.exp(1j * q * (i - j)) / N * C[i, j] for i in range(N) for j in range(N))
        s = rec["structure_factor"][0]
        assert abs(complex(s["value"], s["imag_part"]) - exact) <= s["bound"] + 1e-14
        assert rec["conjugate_symmetry"].startswith({"+-": "C_ji = conj", "z": "C_ji = C_ij"}.get(letter, "none"))


def test_structure_factor_needs_every_pair_and_encloses_the_phases():
    from certify_ed.correlations import _phase_coefficient, structure_factor
    corr = {"sites": [0, 1], "cluster_size": 1, "conjugate_symmetry": "C_ji = C_ij",
            "pairs": [{"i": 0, "j": 0, "value": 1.0, "bound": 0.0}]}
    with pytest.raises(ValueError, match="every pair"):
        structure_factor(corr, [[0.0], [1.0]], [[1.0]])
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(1)
    with mp.workdps(120):
        for _ in range(300):
            q = [float(x) for x in rng.uniform(-1, 1, 2) * 10.0 ** rng.integers(-12, 4)]
            d = [Fraction(float(x)) for x in rng.integers(-20, 20, 2) / 4]
            N = int(rng.integers(1, 40))
            a, e = _phase_coefficient(q, d, N, {})
            th = sum(mp.mpf(x) * mp.mpf(y.numerator) / y.denominator for x, y in zip(q, d))
            assert abs(mp.mpc(a) - mp.expj(th) / N) <= e <= 1e-15 / N * 2


def test_label_audit_uses_the_exact_roots_of_unity():
    from certify_ed.sectors import _root_bounds
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        for n in (2, 3, 6, 7, 24, 100):
            roots = np.exp(2j * np.pi * np.arange(n) / n)
            for k in range(n):
                e, sep = _root_bounds(roots, k, n)
                assert abs(mp.mpc(complex(roots[k])) - mp.expjpi(mp.mpf(2) * k / n)) <= e < 1e-14
                exact = 2 * mp.sinpi(mp.mpf(1) / n)
                assert exact * (1 - mp.mpf(2) ** -50) <= sep <= exact


# ------------------------------------------------------------------ printed intervals
def test_printed_ends_are_rounded_outward():
    from certify_ed.outward import text_down, text_interval, text_toward, text_up
    rng = np.random.default_rng(7)
    for _ in range(4000):
        x = float(rng.choice([-1, 1]) * rng.random() * 10.0 ** rng.uniform(-320, 308))
        for d in (1, 2, 3, 10, 15, 17):
            for st in "ge":
                lo, hi = Fraction(text_down(x, d, st)), Fraction(text_up(x, d, st))
                assert lo <= Fraction(x) <= hi
                assert hi - lo <= abs(Fraction(x)) * Fraction(12, 10 ** d) + Fraction(1, 10 ** 320)
    assert text_interval(0.5, 0.75) == "[0.5, 0.75]" and text_up(float("inf")) == "inf"
    assert text_toward(1.0, 1.0 + 2 ** -52) == "1" and Fraction(text_toward(0.1, 1.0)) >= Fraction(0.1)
    x = math.nextafter(2 / 3, 1)
    assert Fraction(2 / 3) < Fraction(text_toward(x, 2 / 3)) <= Fraction(x)


@pytest.mark.parametrize("v", [1.0000000000000024, 1000.0000000000025, -3.0000000000000027, 1.0000000000000073])
def test_the_observable_text_contains_the_value(v):
    from certify_ed.correlations import certify_observable_lifted
    ec = certify_eigenspace(np.eye(2)[:, :1], [0], np.array([0.0]), 1e-30, 0.0, 1.0)
    lo, hi = _ends(certify_observable(ec, np.eye(2)[:, :1], np.diag([v, 0.0]), "O")["statement"])
    assert lo <= Fraction(v) <= hi
    rec = certify_observable_lifted(ec, np.eye(2)[:, :1], np.eye(3)[:, :2], np.diag([v, 0.0, 0.0]), "O", 0.0)
    for part in rec["statement"].split(";"):
        lo, hi = _ends(part)
        assert lo <= Fraction(v) <= hi


def test_the_fidelity_and_label_texts_hold():
    from certify_ed.davis_kahan import approximate_symmetry_label, certified_fidelity
    r = certified_fidelity(np.eye(2)[:, :1], 0.0, 0.0, np.array([[math.sqrt(0.5)], [math.sqrt(0.5)]]), 0.0, 0.0)
    lo, hi = _ends(r["statement"])
    assert lo <= Fraction(r["interval"][0]) and hi >= Fraction(r["interval"][1])
    ec = certify_eigenspace(np.eye(2)[:, :1], [0], np.array([0.0]), 1e-30, 0.0, 1.0)
    c = 1.2344999e-3
    rec = approximate_symmetry_label(ec, np.eye(2)[:, :1], np.array([[0.0, c], [c, 0.0]]), "S", c, (0.0, 0.0))
    assert rec["status"].startswith("CERTIFIED")               # A = diag(0, 1): ||[A, S]|| = c
    assert Fraction(rec["statement"].split("within ")[1].rstrip(".")) >= Fraction(rec["bound"])


def test_a_failed_arithmetic_probe_withdraws_the_numbers(monkeypatch):
    import sys
    bad = {"standard_model_hypotheses_hold": False, "checks": {"gradual_underflow": False}, "failed": ["gradual_underflow"]}
    for m in ("certify", "compose", "variational", "sweep"):
        __import__("certify_ed." + m)
        monkeypatch.setattr(sys.modules["certify_ed." + m], "probe_float_environment", lambda: bad)
    spec = heisenberg_chain(4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    cert = certify(Claim(w[:1], V[:, :1], kind="lowest"), spec)
    assert cert.body["enclosures"] == [] and set(cert.arrays) == {"eigenvalues"}
    assert all("withdrawn" in s["evidence"] for s in cert.statements if s["status"] == "INCONCLUSIVE")
    from certify_ed.compose import certify_low_energy
    from certify_ed.variational import certify_variational
    assert certify_low_energy(spec, [], 0.0)["status"] == "INCONCLUSIVE"
    with pytest.raises(RuntimeError):
        certify_variational(None, V[:, 0], spec=spec)


# ---------------------------------------------------------------- second reading (bb87e0a)
def _one_way_spin(up=1e10, down=1e-12):
    from certify_ed.localops import LocalSpace
    from certify_ed.spec import ModelSpec
    return ModelSpec.from_static(1, LocalSpace.spin_space("1/2"), [["+", [[up, 0]]], ["-", [[down, 0]]]])


@pytest.mark.parametrize("kw", [{"matrix_free": True}, {"reference_max_dim": 1}, {"skip": ("S1",)},
                                {"skip": ("S1",), "matrix_free": True}])
def test_no_bound_for_a_spec_operator_that_is_not_hermitian(kw):
    """appA, Hypothesis H: the operator is applied from the terms of the spec; its eigenvalues are +-0.1, not 0."""
    from certify_ed import Claim, Options, certify
    cert = certify(Claim(eigenvalues=np.array([0.0]), eigenvectors=np.array([[1.0], [0.0]]), kind="subset"),
                   _one_way_spin(), Options(**kw))
    for s in cert.body["statements"]:
        assert s["status"] != "CERTIFIED", s


def test_a_hermitian_spec_is_still_certified_without_s1():
    from certify_ed import Claim, Options, certify, heisenberg_chain
    import certify_ed as ce
    spec = heisenberg_chain(4)
    w, V = np.linalg.eigh(ce.build_bitwise(spec).toarray())
    for kw in ({"skip": ("S1",)}, {"matrix_free": True}):
        cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="subset"), spec, Options(**kw))
        assert cert.status_of("S2.eigenpairs") == "CERTIFIED"


def test_a_sweep_needs_s1_at_its_grid_points():
    """E-04, Proposition 1: without S1 the radii refer to the stored operator and not to H(c)."""
    from certify_ed import Options
    from certify_ed.localops import LocalSpace
    from certify_ed.spec import ModelSpec
    from certify_ed.sweep import certified_sweep, tube_at

    def model(c):
        return ModelSpec.from_static(1, LocalSpace.spin_space("1/2"), [["z", [[0.1, 0]] * 1000 + [[c, 0]]]])

    rec = certified_sweep(model, [0.0, 0.5, 1.0], k=1, options=Options(skip=("S1",)))
    assert all(p["lower"] is None and not p["rank_certified"] for p in rec["points"])
    with pytest.raises(ValueError):
        tube_at(rec, 0, 0.25)
    lo, hi = tube_at(certified_sweep(model, [0.0, 0.5, 1.0], k=1), 0, 0.25)["interval"]
    exact = -(1000 * Fraction(0.1) + Fraction(1, 4)) / 2
    assert Fraction(lo) <= exact <= Fraction(hi)


def test_a_lifted_observable_that_is_not_finite_is_refused():
    from certify_ed.correlations import certify_observable_lifted
    from certify_ed.eigenspace import certify_eigenspace
    x = np.eye(2)[:, :1]
    ec = certify_eigenspace(x, [0], np.array([0.0]), 1e-12, 1e-15, 1.0)
    with pytest.raises(ValueError, match="not finite"):
        certify_observable_lifted(ec, x, np.eye(3)[:, :2], np.diag([1.0, np.nan, 0.0]), "O", 0.0)


def test_matrix_free_operator_on_a_subset_labelled_full():
    """D-02: a proper subset {0, 1, 2} of two sites that the term leaves is not the full space."""
    from certify_ed.construct import StateSet
    from certify_ed.construct import SpecOperator
    from certify_ed.localops import LocalSpace
    from certify_ed.matrixfree import MatrixFreeOperator
    from certify_ed.spec import ModelSpec
    spec = ModelSpec.from_static(2, LocalSpace.spin_space("1/2"), [["x", [[1.0, 0]]]])
    for order in ("ascending", "descending"):
        st = StateSet(np.arange(3), order=order)
        assert np.array_equal(MatrixFreeOperator(spec, st).matvec(np.eye(3)), SpecOperator(spec, st).matvec(np.eye(3)))


def test_exact_bracket_needs_a_hermitian_matrix():
    from certify_ed.checker import exact_matrix
    from certify_ed.exact_degeneracy import exact_bracket
    ex = exact_matrix(ModelSpec.from_static(1, HALF, [["+", [[1.0, 0]]]]))
    assert exact_bracket(ex, -0.5, 0.5, 2)["status"] == "NOT_CHECKED"


def test_a_group_map_must_be_a_permutation():
    from types import SimpleNamespace
    from certify_ed.construct import full_state_set
    from certify_ed.exact_sectors import FiniteGroup
    st = full_state_set(heisenberg_chain(2))
    g = SimpleNamespace(name="constant", apply=lambda s: (np.zeros_like(s), np.ones(s.size, dtype=complex)))
    with pytest.raises(ValueError, match="permutation"):
        FiniteGroup([g], st)


def test_pencil_radius_near_the_subnormal_range():
    """E-03, Lemma 4 and the quotient: beta_c = 3 * 2^-1074; the product of the two roots is subnormal."""
    from certify_ed.generalized import pencil_residual_radii
    b = 3 * 2.0 ** -1074
    x = np.array([[2.0 ** -483 * (1 + 2.0 ** -47)], [2.0 ** -500]])
    out = pencil_residual_radii(np.eye(2), np.eye(2), np.array([0.5]), x, b)
    r, s2 = float(out["radius"][0]), sum((Fraction(float(v)) / 2) ** 2 for v in x[:, 0])
    assert not math.isfinite(r) or Fraction(r) ** 2 * Fraction(b) * 4 * s2 >= s2


# ---------------------------------------------------------------- third reading (968ffa9)
def test_pencil_radius_with_a_subnormal_value_and_a_large_b():
    from certify_ed.generalized import pencil_residual_radii
    r, g = 1 - 2.0 ** -30, 2.0 ** 600
    B = g * np.array([[1.0, r], [r, 1.0]])
    x, mu = np.array([1.0003456977585392, -1.000345698606816]), 1.0e-313
    A = np.diag(mu * (B @ x) / x)
    S = float(pencil_residual_radii(A, B, np.array([mu]), x[:, None], g * (1 - r) / 2)["residual_upper"][0])
    f = lambda v: Fraction(float(v))
    s = [sum((f(A[i, j]) - f(mu) * f(B[i, j])) * f(x[j]) for j in range(2)) for i in range(2)]
    assert f(S) ** 2 >= s[0] ** 2 + s[1] ** 2


def test_generalized_scans_small_entries():
    from certify_ed.generalized import certify_generalized
    A = np.diag([1.0, 2.0 ** -950])
    rec = certify_generalized(A, np.eye(2), np.array([2.0 ** -950]), np.eye(2)[:, 1:])
    assert {s["status"] for s in rec["statements"]} == {"INCONCLUSIVE"}


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "lil", "dok", "dia", "bsr"])
def test_the_underflow_scan_reads_every_sparse_format(fmt):
    from certify_ed.fp import tiny_nonzero
    assert tiny_nonzero(sp.identity(4, format=fmt) * 2.0 ** -1000 if fmt == "csr" else
                        (sp.identity(4, format="csr") * 2.0 ** -1000).asformat(fmt))["count"] >= 1


def test_label_audit_reports_the_exact_isometry_defect():
    from certify_ed.sectors import audit_label
    v = np.array([0.0, 0.6, 0.8, 0.0])
    exact = abs(sum(Fraction(float(t)) ** 2 for t in v) - 1)
    assert exact > 0
    lab = audit_label(heisenberg_chain(2), sp.csr_matrix(v[:, None]), "translation")
    assert Fraction(lab["isometry_defect_upper"]) >= exact


def test_structure_factor_positions_belong_to_site_numbers():
    from certify_ed.correlations import structure_factor
    pairs = [{"i": i, "j": j, "value": 0.1 * (i + 2 * j), "bound": 0.0} for i in range(3) for j in range(3)]
    rec = lambda sites: {"sites": sites, "cluster_size": 1, "pairs": pairs, "conjugate_symmetry": "none"}
    pos = [[0.0], [1.0], [2.0]]
    a, b = (structure_factor(rec(s), pos, [[1.0]])[0] for s in ([0, 1, 2], [2, 0, 1]))
    assert abs(a["value"] - b["value"]) <= a["bound"] + b["bound"]
    for kw, p, q in (({"n_sites": 4}, pos, [[1.0]]), ({}, [[0.0], [math.inf], [2.0]], [[1.0]]), ({}, pos, [[1.0, 2.0]]),
                     ({}, pos[:2], [[1.0]])):
        with pytest.raises(ValueError):
            structure_factor(rec([0, 1, 2]), p, q, **kw)


def test_moments_refuse_a_certificate_without_a_matrix_hash():
    from certify_ed.moments import moments_from_certificate
    spec = ModelSpec.from_static(3, HALF, [["z", [[1.0, 0], [0.7, 1], [0.4, 2]]]])
    H = build_bitwise(spec)
    w, V = np.linalg.eigh(H.toarray())
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(matrix_free=True, store_eigenvectors=True, eigenspaces="all"))
    with pytest.raises(ValueError):
        moments_from_certificate(cert, H + sp.identity(8), sp.identity(8, format="csr"), K=1)


def test_mps_contraction_error_covers_products_that_underflow():
    from certify_ed.variational import state_from_mps
    t = 2.0 ** -600
    a = np.zeros((1, 2, 2)); a[0, 0, 0] = 1; a[0, 1, 1] = t
    b = np.diag([1.0, t])[:, None, :]
    c = np.diag([1.0, 1 / t])[:, None, :]
    d = np.array([[[1.0]], [[1 / t]]])
    st = state_from_mps([a, b, c, d])                          # exact: (1, 1)
    assert st.contraction_error >= np.linalg.norm(st.vector - np.array([1.0, 1.0]))


def test_total_spin_bound_contains_the_error_of_the_built_casimir_operator():
    from certify_ed.eigenspace import quantum_number_bound
    b0 = quantum_number_bound(1e-9, 1e-12, 2.0, 1, 9, 3, False)
    assert quantum_number_bound(1e-9, 1e-12, 2.0, 1, 9, 3, False, S_error=1e-10) >= b0 + 1e-10
    assert quantum_number_bound(1e-9, 1e-12, 2.0, 1, 9, 3, False, S_error=float("nan")) == math.inf


# ---------------------------------------------------------------- fourth reading (8ba080c)
def test_default_positions_do_not_depend_on_the_order_of_the_sites():
    spec = heisenberg_chain(4, periodic=False) if "periodic" in heisenberg_chain.__code__.co_varnames else heisenberg_chain(4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    got = []
    for sites in ([0, 1, 2, 3], [1, 0, 2, 3], [2, 0, 3, 1]):
        cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                       Options(eigenspaces="all", correlations={"C": {"letter": "z", "sites": sites, "q": [[1.3]]}}))
        rec = cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]
        got.append((rec["structure_factor"][0]["value"], rec["structure_factor"][0]["bound"]))
        assert rec["positions"] == [[0.0], [1.0], [2.0], [3.0]]
    assert all(abs(v - got[0][0]) <= b + got[0][1] for v, b in got)


@pytest.mark.parametrize("skip", [(), ("S1",)])
def test_total_spin_needs_the_declared_model(skip):
    """The producer's operator I - x x^T does not commute with S^2; x mixes S = 0 and S = 2 with <S^2> = 2."""
    from certify_ed.su2 import casimir_spec
    spec = heisenberg_chain(4)
    s, U = np.linalg.eigh(build_bitwise(casimir_spec(spec)).toarray())
    x = math.sqrt(2 / 3) * U[:, 0] + math.sqrt(1 / 3) * U[:, -1]
    A = np.eye(16) - np.outer(x, x)
    cert = certify(Claim(eigenvalues=np.array([0.0]), eigenvectors=x[:, None], kind="lowest", operator=(A + A.T) / 2), spec,
                   Options(eigenspaces="all", symmetries={"S2": ("su2", None)}, skip=skip))
    for c in cert.statement("S4.eigenspaces")["evidence"].get("clusters", []):
        assert c["quantum_numbers"]["S2"]["status"] != "CERTIFIED"


@pytest.mark.parametrize("fmt", ["lil", "dok"])
def test_object_formats_are_converted_before_the_bounds(fmt):
    from certify_ed.eigenspace import certify_quantum_numbers
    x = np.eye(3)[:, :1]
    ec = certify_eigenspace(x, [0], np.array([0.0]), 1e-12, 1e-15, 1.0)
    S = sp.identity(3, format="csr").asformat(fmt)
    assert certify_quantum_numbers(ec, x, S, "S", 1.0, commutation_certified=True)["status"] == "CERTIFIED"
    assert abs(certify_observable(ec, x, S, "O")["value"] - 1.0) < 1e-9


# ---------------------------------------------------------------- fifth reading (9941aa8)
def _bonds(bonds, n, terms=None):
    st = terms or [["zz", [[1.0, *b] for b in bonds]], ["+-", [[0.5, *b] for b in bonds]], ["-+", [[0.5, *b] for b in bonds]]]
    return ModelSpec.from_static(n, LocalSpace.spin_space("1/2", "spin"), st)


def test_total_spin_needs_a_state_set_closed_under_the_casimir_operator():
    """A chain on sites 0-3, idle sites 4-7 fixed to 1100: S1 is CERTIFIED and the ground state mixes S = 0, 1 and 2."""
    spec = _bonds([(0, 1), (1, 2), (2, 3)], 8)
    full = np.arange(256)
    bits = (full[:, None] >> np.arange(7, -1, -1)) & 1             # site 0 is the leading bit
    keep = full[(bits[:, :4].sum(axis=1) == 2) & (bits[:, 4] == 1) & (bits[:, 5] == 1) & (bits[:, 6] == 0) & (bits[:, 7] == 0)]
    H = build_bitwise(spec, StateSet(keep, "ascending")).toarray()
    w, V = np.linalg.eigh(H)
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest", operator=sp.csr_matrix(H), states=StateSet(keep, "ascending")), spec,
                   Options(eigenspaces="all", symmetries={"S2": ("su2", None)}))
    assert cert.statement("S1.model_fidelity")["status"] == "CERTIFIED"
    rec = cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["quantum_numbers"]["S2"]
    assert rec["status"] == "NOT-CHECKED" and "not closed" in rec["reason"]


def test_su2_invariance_is_decided_on_exact_sums():
    from certify_ed.su2 import su2_structural
    b = [(0, 1), (1, 2), (2, 3)]
    one = [[1.0, *x] for x in b]
    split = [[2.0 ** 25, 0, 1], [1 + 2.0 ** -30, 0, 1], [-2.0 ** 25, 0, 1], *one[1:]]
    assert su2_structural(_bonds(b, 4, [["xx", one], ["yy", one], ["zz", one]]))[0]
    assert not su2_structural(_bonds(b, 4, [["xx", split], ["yy", one], ["zz", one]]))[0]


@pytest.mark.parametrize("skip", [(), ("S1",)])
def test_the_exact_bracket_is_not_used_against_another_matrix(skip):
    pytest.importorskip("flint")
    spec = _bonds([(0, 1), (1, 2), (2, 3)], 4)
    field = 0.05 * np.diag([bin(i).count("1") - 2.0 for i in range(16)])
    A = build_bitwise(spec).toarray() + field
    w, V = np.linalg.eigh(A)
    cert = certify(Claim(eigenvalues=w[:4], eigenvectors=V[:, :4], kind="lowest", operator=A), spec,
                   Options(eigenspaces="all", exact_recheck=True, degeneracy=True, skip=skip))
    s8 = next(s for s in cert.body["statements"] if s["id"].startswith("S8"))
    assert s8["status"] == "CERTIFIED"
    assert s8["evidence"]["exact_bracket"]["status"] == "NOT_CHECKED"


def test_a_correlation_does_not_replace_an_observable_of_the_caller():
    spec = _bonds([(0, 1), (1, 2), (2, 3)], 4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    O = sp.diags(np.arange(16.0)).tocsr()
    names = {"C_01": O, "C[0,1]": O}
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(eigenspaces="all", observables=names, correlations={"C": {"letter": "z", "sites": [0, 1]}}))
    obs = cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["observables"]
    for k in names:
        assert abs(obs[k]["value"] - 7.5) < 1e-9
    assert "C[0,1]'" in obs


def test_an_unknown_key_of_a_correlation_request_is_refused():
    spec = _bonds([(0, 1)], 2)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(eigenspaces="all", correlations={"C": {"op": "x"}}))
    assert cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("fmt", ["lil", "dok"])
def test_every_entry_point_reads_object_formats_as_their_csr_form(fmt):
    from certify_ed.davis_kahan import approximate_symmetry_label
    rng = np.random.default_rng(3)
    B = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    S = sp.csr_matrix(B + B.conj().T)
    w, V = np.linalg.eigh(S.toarray())
    ec = certify_eigenspace(V[:, :1].astype(complex), [0], w[:1], 1e-13, 1e-14, 0.5)
    a = approximate_symmetry_label(ec, V[:, :1], S, "S", 1e-9, [w[0] - 1e-9, w[0] + 1e-9])
    b = approximate_symmetry_label(ec, V[:, :1], S.asformat(fmt), "S", 1e-9, [w[0] - 1e-9, w[0] + 1e-9])
    assert a["bound"] == b["bound"]
    spec = heisenberg_chain(4)
    H = build_bitwise(spec)
    e, U = np.linalg.eigh(H.toarray())
    cert = certify(Claim(eigenvalues=e[:1], eigenvectors=U[:, :1], kind="lowest", operator=H.asformat(fmt)), spec)
    assert cert.statement("S3.completeness")["status"] == "CERTIFIED"


@pytest.mark.parametrize("sites", [[0, -1], [-1], [0, 4], [], [0, 1.7], None])
def test_site_numbers_outside_the_model_are_refused(sites):
    spec = _bonds([(0, 1), (1, 2), (2, 3)], 4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(eigenspaces="all", correlations={"C": {"letter": "z", "sites": sites, "q": [[1.0]]}}))
    assert cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]["status"] == "INCONCLUSIVE"


def test_a_wave_vector_that_is_not_finite_gives_a_record():
    spec = _bonds([(0, 1)], 2)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    for q in ([[float("inf")]], [[float("nan")]]):
        cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                       Options(eigenspaces="all", correlations={"C": {"q": q}}))
        assert cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]["status"] == "INCONCLUSIVE"


def test_a_list_of_positions_that_misses_a_site_is_refused():
    spec = _bonds([(0, 1), (1, 2), (2, 3)], 4)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    for pos in ([], [[0.0]], np.zeros((0, 1))):
        cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                       Options(eigenspaces="all", correlations={"C": {"sites": [0, 1, 2], "q": [[1.0]], "positions": pos}}))
        assert cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("space,letters", [("1/2", "xyz+-"), ("1", "xyz+-"), ("fermion", "+-nz")])
def test_the_ways_to_decide_hermiticity_agree_with_the_exact_matrix(space, letters, monkeypatch):
    """Lemma H1: the formal difference, the expansion and the elimination, against the exact dense matrix."""
    from certify_ed import declared
    from certify_ed.checker import exact_matrix, is_hermitian_exact
    rng = np.random.default_rng(5)
    local = LocalSpace.fermion_space() if space == "fermion" else LocalSpace.spin_space(space, "spin")
    count = {True: 0, False: 0}
    for _ in range(120):
        n, terms = 3, []
        for _ in range(int(rng.integers(1, 4))):
            op = "".join(rng.choice(list(letters), int(rng.integers(1, 4))))
            sites = [int(x) for x in rng.integers(0, n, len(op))]
            c = complex(int(rng.integers(-2, 3)), int(rng.integers(-1, 2)))
            terms.append([op, [[c, *sites]]])
            if rng.random() < 0.75:                                  # the adjoint: reversed letters, conjugated coefficient
                swap = {"+": "-", "-": "+"}
                terms.append(["".join(swap.get(ch, ch) for ch in reversed(op)), [[c.conjugate(), *reversed(sites)]]])
        spec = ModelSpec.from_static(n, local, terms)
        want = is_hermitian_exact(exact_matrix(spec, None))
        assert declared.spec_hermitian(spec) == want
        monomials, matrix = declared._site_factors(spec)
        R = declared._formal_difference(spec, monomials, matrix)
        assert (not R or declared._formal_sum_is_zero(R, spec.q)) == want
        count[want] += 1
    assert min(count.values()) >= 10


def test_a_sum_that_cancels_only_as_an_operator_is_hermitian():
    """1j (S+S- + S-S+ - 1) is zero for spin 1/2, so the formal difference is not empty while the model is Hermitian; a
    string of 24 more letters makes the expansion too long, and the elimination decides."""
    from certify_ed import declared
    pad, x = list(range(1, 25)), "x" * 24
    half = LocalSpace.spin_space("1/2", "spin")
    zero = [["+-" + x, [[1j, 0, 0, *pad]]], ["-+" + x, [[1j, 0, 0, *pad]]], [x, [[-1j, *pad]]]]
    good = ModelSpec.from_static(25, half, [*zero, ["x" * 25, [[1.0, *range(25)]]]])
    monomials, matrix = declared._site_factors(good)
    assert len(declared._formal_difference(good, monomials, matrix)) == 3 and declared.spec_hermitian(good)
    assert not declared.spec_hermitian(ModelSpec.from_static(25, half, [*zero[:2], ["x" * 25, [[1.0, *range(25)]]]]))
    assert not declared.spec_hermitian(ModelSpec.from_static(25, half, [["x" * 25, [[1j, *range(25)]]]]))


@pytest.mark.parametrize("letter", ["q", "xyz", ""])
def test_a_letter_that_cannot_be_read_gives_a_record(letter):
    spec = _bonds([(0, 1)], 2)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(eigenspaces="all", correlations={"C": {"letter": letter}}))
    assert cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["correlations"]["C"]["status"] == "INCONCLUSIVE"


def test_the_parts_of_an_observable_do_not_replace_a_record_of_the_caller():
    spec = _bonds([(0, 1)], 2)
    w, V = np.linalg.eigh(build_bitwise(spec).toarray())
    A, T = sp.identity(4, format="csr"), sp.csr_matrix(np.triu(np.ones((4, 4))))
    cert = certify(Claim(eigenvalues=w[:1], eigenvectors=V[:, :1], kind="lowest"), spec,
                   Options(eigenspaces="all", observables={"T.hermitian_part": A, "T": T}))
    obs = cert.statement("S4.eigenspaces")["evidence"]["clusters"][0]["observables"]
    assert set(obs) == {"T.hermitian_part", "T"} and abs(obs["T.hermitian_part"]["value"] - 1) < 1e-12
