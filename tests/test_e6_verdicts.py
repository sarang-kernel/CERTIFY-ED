"""Pinning tests for the E6 survivors whose verdict is 'test gap' or 'soundness-relevant' (docs/results/E6_verdicts.md).

Each test kills the mutant of experiments/e6_mutation.py at the site named in its section header (module and line at
the head of fix/e6-verdicts, the runs whose sample held the mutant, the mutation). experiments/e6_pin_check.py applies
every such mutant to a copy of certify_ed and runs this file against it; the record of that check is
docs/results/e6_pin_check.json. The inputs are the ones the verdict file gives.
"""
import importlib
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import certify_ed as ce
from certify_ed.basis import CyclicSymmetry, cyclic_isometry, magnetization_state_set, translation
from certify_ed.certify import Claim, Options
from certify_ed.checker import _plan_points, certify_by_counts, exact_matrix, exact_recheck_lowest, is_hermitian_exact
from certify_ed.compose import SectorResult, certify_low_energy
from certify_ed.construct import StateSet, build_bitwise, full_state_set, hermitian_part
from certify_ed.eigenspace import EigenspaceCertificate, certify_quantum_numbers, commutes_signed_permutation
from certify_ed.exact_sectors import _unit, exact_recheck_sector_lowest
from certify_ed.fp import U, fro_upper, gamma_dot, inf_norm_upper, modulus_up, up
from certify_ed.inertia import inertia_sparse
from certify_ed.localops import LocalSpace
from certify_ed.sectors import audit_sector, restrict_to_u1, trace_moments_check
from certify_ed.spec import ModelSpec, local_space_from_quspin_basis
from conftest import needs_flint

CERTIFY = importlib.import_module("certify_ed.certify")      # the module (certify_ed.certify is also a function name)
FP = importlib.import_module("certify_ed.fp")
CONSTRUCT = importlib.import_module("certify_ed.construct")


def _statement(cert, sid):
    return next(s for s in cert.statements if s["id"] == sid)


def _pauli(n_sites, static):
    return ModelSpec.from_static(n_sites, LocalSpace.spin_space("1/2", "pauli"), static)


# ---------------------------------------------------------------- construct.py:222 hermitian_part (3.2.1, 3.2.3, 3.3.0)
# constant 0 -> 1 in 'asym.nnz == 0': a matrix whose only non-Hermitian entry is a diagonal one came back unchanged

def test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry():
    H = sp.csr_matrix(np.array([[1.0, 0.5], [0.5, 2.0 + 0.25j]]))
    assert np.array_equal(hermitian_part(H).toarray(), np.array([[1.0, 0.5], [0.5, 2.0]]))


def test_low_energy_audit_bounds_the_defect_of_the_hermitian_part():
    """H_full = sigma^x + diag(-i, 0); its Hermitian part sigma^x maps the sector vectors (1, +-i)/sqrt(2) to vectors of
    norm 1 that are orthogonal to them, so each sector's invariance defect is 1. Computed with H_full itself (the
    mutant) the first defect is 1/sqrt(2): a bound below the defect it bounds."""
    spec = _pauli(1, [["x", [[1.0, 0]]]])
    v1 = sp.csr_matrix(np.array([[1.0], [1.0j]]) / np.sqrt(2))
    v2 = sp.csr_matrix(np.array([[1.0], [-1.0j]]) / np.sqrt(2))
    zero = sp.csr_matrix(np.zeros((1, 1)))
    secs = [SectorResult("a", v1, zero, np.array([]), None), SectorResult("b", v2, zero, np.array([]), None)]
    res = certify_low_energy(spec, secs, -5.0, H_full=sp.csr_matrix(np.array([[-1.0j, 1.0], [1.0, 0.0]])))
    assert [p["invariance_defect"] >= 1.0 for p in res["sectors"]] == [True, True]


# ---------------------------------------------------------------- construct.py:140 _popcount (3.2.1, 3.2.3, 3.3.0)
# constant 1 -> 2 in the fallback for NumPy < 2.0 (no np.bitwise_count): every parity came out even

def test_popcount_fallback_counts_the_set_bits(monkeypatch):
    x = np.array([0, 1, 2, 3, 6, 7, 2 ** 40 + 5, 2 ** 62 - 1], dtype=np.int64)
    want = np.array([bin(int(v)).count("1") for v in x])
    monkeypatch.delattr(np, "bitwise_count", raising=False)
    assert np.array_equal(CONSTRUCT._popcount(x), want)


def test_fermion_signs_do_not_depend_on_the_popcount_path(monkeypatch):
    """c+_0 c_2 + h.c. on three sites: the Jordan-Wigner sign depends on the occupation of site 1."""
    if not hasattr(np, "bitwise_count"):
        pytest.skip("NumPy < 2.0: the fallback is the only path")
    spec = ModelSpec.from_static(3, LocalSpace.fermion_space(), [["+-", [[1.0, 0, 2]]], ["-+", [[1.0, 0, 2]]]])
    ref = build_bitwise(spec).toarray()
    monkeypatch.delattr(np, "bitwise_count")
    assert np.array_equal(build_bitwise(spec).toarray(), ref)


# ---------------------------------------------------------------- certify.py:700 (3.2.1 And->Or, 3.2.3 Eq->NotEq)
# the branch for 'count matches but the claimed pairs are not certified distinct'

def test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct():
    """Two copies of e_0 claimed at 0 (not distinct); the eigenvalues 1e-9 and 2e-9 lie within the minimal margin above
    the claim, so the last count exceeds k: the record says at least one unclaimed eigenvalue lies there."""
    A = sp.diags([0.0, 1e-9, 2e-9, 1.0, 2.0]).tocsr()
    X = np.zeros((5, 2))
    X[0, :] = 1.0
    c = ce.certify(Claim([0.0, 0.0], X, operator=A, kind="lowest"), None, Options(only=("S2", "S3")))
    s3 = _statement(c, "S3.completeness")
    assert s3["status"] == "INCONCLUSIVE"
    assert s3["evidence"]["unclaimed_near_top"] == 1
    assert s3["evidence"]["reason"].startswith("at least one unclaimed eigenvalue")


# ---------------------------------------------------------------- checker.py:122 residual_inf_norm_exact (3.1.0)
# constant 0 -> 1: every row sum started at one unit of the scaled grid

@needs_flint
def test_exact_residual_of_an_exact_factorization_is_zero():
    from certify_ed.checker import residual_inf_norm_exact
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    lu, d, _ = la.ldl(A, lower=True)
    assert np.array_equal(lu @ d @ lu.T, A)                     # dyadic factors, exact
    bound, _ = residual_inf_norm_exact(A, lu, d)
    assert bound == 0.0


# ---------------------------------------------------------------- checker.py:219 exact_matrix (3.1.0)
# constant 0 -> 1: the empty exact matrix got one row index and no column index

def test_exact_matrix_of_a_spec_without_terms_is_empty():
    ex = exact_matrix(_pauli(2, []))
    assert (ex.rows.size, ex.cols.size, ex.re.size, ex.im.size) == (0, 0, 0, 0)


@needs_flint
def test_exact_recheck_of_a_spec_without_terms_ends_with_a_status():
    r = exact_recheck_lowest(_pauli(2, []), np.array([0.0]), np.eye(4)[:, :1])
    assert r["status"] in ("CERTIFIED", "INCONCLUSIVE", "FAILED", "NOT_CHECKED")


# ---------------------------------------------------------------- checker.py:236 exact_matrix (3.2.1)
# constant 0 -> 1 in 'IM != 0': entries with real part 0 and imaginary part exactly 1 (scaled) were dropped

def test_exact_matrix_keeps_a_unit_imaginary_entry():
    """S^y = [[0, -i/2], [i/2, 0]]: scaled by the denominator 2 the (1, 0) entry is 0 + 1i."""
    spec = ModelSpec.from_static(1, LocalSpace.spin_space("1/2", "spin"), [["y", [[1.0, 0]]]])
    ex = exact_matrix(spec)
    entries = {(int(r), int(c)): (int(a), int(b)) for r, c, a, b in zip(ex.rows, ex.cols, ex.re, ex.im)}
    assert len(entries) == 2 and is_hermitian_exact(ex)


def test_exact_recheck_refuses_a_non_hermitian_declared_model():
    """1j n on one fermion site: the declared model diag(0, i) is not Hermitian and is refused before any exact
    arithmetic. Without its only entry (the mutant) it is the zero matrix, whose eigenvalue 0 is double, and the
    claim 'the two lowest eigenvalues are 0 and 0' is CERTIFIED."""
    spec = ModelSpec.from_static(1, LocalSpace.fermion_space(), [["n", [[1.0j, 0]]]])
    r = exact_recheck_lowest(spec, np.array([0.0, 0.0]), np.eye(2), next_hint=1.0)
    assert r["status"] == "NOT_CHECKED"


# ---------------------------------------------------------------- checker.py:421 _weighted_shift_matrix (3.2.3)
# constant 0 -> 1 in 'M[:] = 0': every entry of the shifted matrix started at one

@needs_flint
def test_exact_recheck_fails_a_claim_that_omits_the_lowest_eigenvalue():
    """H = -2 sigma^x_0 - sigma^x_1 has eigenvalues -3, -1, 1, 3; the ground state |++> is (1, 1, 1, 1)/2. The claim
    'lowest eigenvalue -1' (vector |+->) omits -3. With an all-ones matrix added to the shifted matrix at the count
    point 0 (the mutant) the count there is that of H + J and equals the claim: a wrong CERTIFIED."""
    spec = _pauli(2, [["x", [[-2.0, 0], [-1.0, 1]]]])
    r = exact_recheck_lowest(spec, np.array([-1.0]), np.array([[1.0], [-1.0], [1.0], [-1.0]]), next_hint=1.0)
    assert r["status"] == "FAILED"


# ---------------------------------------------------------------- checker.py:541 certify_by_counts (3.3.0)
# And->Or: the witness count below the top component was also taken for a top multiplet

def test_no_witness_count_below_a_top_multiplet():
    """Counts of a spectrum -5, -3 - 4e-11, -3, -3 + 3e-11, 1 (each count exact, delta 1e-14) for the claim of one
    eigenvalue at -5 and two at -3. The three lowest eigenvalues match the claim at the precision of the multiplet's
    brackets (without -3 + 3e-11 the same claim is CERTIFIED); the eigenvalue above them makes the result
    INCONCLUSIVE. A witness point just below the multiplet (the mutant) counts its member -3 - 4e-11 as a missing
    level: a wrong FAILED."""
    ev = [Fraction(e) for e in (-5.0, -3.0 - 4e-11, -3.0, -3.0 + 3e-11, 1.0)]

    def count_at(g):
        return sum(1 for e in ev if e < g), Fraction(1e-14)
    comps = [[Fraction(-5), Fraction(-5), 1], [Fraction(-3), Fraction(-3), 2]]
    status, _, _, counts = certify_by_counts(comps, None, count_at)
    assert status == "INCONCLUSIVE"
    assert not any(c.get("witness_below_top") for c in counts)


# ---------------------------------------------------------------- checker.py:456, 461, 476 _plan_points (3.2.1, 3.2.3)

def _limited(g):
    return g.limit_denominator(1 << 40) if g.denominator > (1 << 40) else g


@pytest.mark.parametrize("top", [Fraction(0), Fraction(1, 2), Fraction(3)])
def test_plan_points_default_hint_above_the_top(top):
    """next_hint None: the hint is top + max(1e-6, 1e-6 |top|) (line 456, Mult->Div in 3.2.3: 1e-6 / |top|)."""
    pts = _plan_points([[top, top, 1]], None)
    hint = Fraction(float(top) + max(1e-6, 1e-6 * abs(float(top))))
    assert pts == [(_limited((top + hint) / 2), 1)]


def test_plan_points_bracket_a_multiplet_next_to_a_single_value():
    """A doublet [0, 1/1000] followed by a single value at 1/10: below the doublet lo - 64 (hi - lo); above it
    hi + min(64 (hi - lo), gap / 4) (line 461: gap / 5 in 3.2.1); no midpoint between a multiplet and a single value
    (line 476: m < 3 in 3.2.3 adds one); above the top (hi + hint) / 2."""
    lo, hi, nxt = Fraction(0), Fraction(1, 1000), Fraction(1, 10)
    pts = _plan_points([[lo, hi, 2], [nxt, nxt, 1]], 0.2)
    gap = nxt - hi
    want = [(lo - 64 * (hi - lo), 0), (hi + min(64 * (hi - lo), gap / 4), 2),
            (_limited((nxt + Fraction(0.2)) / 2), 3)]
    assert pts == want


# ---------------------------------------------------------------- exact_sectors.py:142, 290, 349 (3.1.0, 3.2.3, 3.3.0)

def _chiral_ring(t1, hz, t2=0.0):
    """Four-site spin-1/2 ring with complex hopping t1 (S+_i S-_j t1 + h.c.), real next-nearest hopping t2 and a field
    hz: translation-invariant, but the sectors k and -k have different spectra."""
    N = 4
    bonds = [(i, (i + 1) % N) for i in range(N)]
    static = [["+-", [[t1, i, j] for i, j in bonds]], ["-+", [[np.conj(t1), i, j] for i, j in bonds]],
              ["z", [[hz, i] for i in range(N)]]]
    if t2:
        nnn = [(i, (i + 2) % N) for i in range(N)]
        static += [["+-", [[t2, i, j] for i, j in nnn]], ["-+", [[t2, i, j] for i, j in nnn]]]
    spec = ModelSpec.from_static(N, LocalSpace.spin_space("1/2", "spin"), static)
    st = full_state_set(spec)
    H = build_bitwise(spec, st)
    T = translation(spec)
    blocks = {}
    for j in range(N):
        V = cyclic_isometry(st, T, j)
        w, Y = la.eigh((V.conj().T @ H @ V).toarray())
        blocks[j] = (V, w, Y)
    return spec, st, H, T, blocks


def test_unit_character_values():
    assert [_unit(4, j) for j in range(4)] == [(1, 0), (0, 1), (-1, 0), (0, -1)]
    assert _unit(8, 6) == (0, -1) and _unit(8, 1) is None


@needs_flint
def test_sector_recheck_fails_a_claim_that_omits_the_sector_ground_state():
    """k = pi/2 sector spectrum (-0.875, -0.125, 0); k = -pi/2 sector (-1.125, 0, 0.125). The claim 'lowest in k = pi/2
    is -0.125' omits -0.875. Orbit columns conjugated (exact_sectors.py:142, Add->Sub, 3.1.0) build the k = -pi/2 block,
    whose count below -1/16 is 1: a wrong CERTIFIED."""
    spec, st, H, T, blocks = _chiral_ring(0.25j, 0.125, 0.25)
    V1, w1, Y1 = blocks[1]
    r = exact_recheck_sector_lowest(spec, st, [T], {0: 1}, w1[1:2], V1 @ Y1[:, 1:2], next_hint=w1[2])
    assert r["status"] == "FAILED"


@needs_flint
def test_full_space_recheck_counts_both_complex_momenta():
    """All four momenta summed: the lowest eigenvalues of k = 0 and pi below -0.7 claimed as the lowest of H, omitting
    -1.375 (k = -pi/2). With the character of k = -pi/2 replaced by that of pi/2 (exact_sectors.py:290, drop USub,
    3.2.3) the k = pi/2 block is counted twice and k = -pi/2 never: a wrong CERTIFIED."""
    spec, st, H, T, blocks = _chiral_ring(0.5j, 0.375)
    lam, X = [], []
    for j in (0, 2):
        V, w, Y = blocks[j]
        for i in np.flatnonzero(w < -0.7):
            lam.append(w[i])
            X.append(np.asarray(V @ Y[:, i]).ravel())
    order = np.argsort(lam)
    r = exact_recheck_sector_lowest(spec, st, [T], {}, np.array(lam)[order], np.array(X).T[:, order], next_hint=-0.625)
    assert r["status"] == "FAILED"


@needs_flint
def test_sector_recheck_of_complex_claimed_vectors():
    """True lowest pair of the k = pi/2 sector with its complex eigenvector: radius zero up to rounding, CERTIFIED. A
    wrong sign in the imaginary part of the exact projection (exact_sectors.py:349, Add->Sub, 3.3.0) leaves a vector
    outside the sector with residual radius about 1.4."""
    spec, st, H, T, blocks = _chiral_ring(0.5j, 0.0)
    V1, w1, Y1 = blocks[1]
    r = exact_recheck_sector_lowest(spec, st, [T], {0: 1}, w1[:1], V1 @ Y1[:, :1], next_hint=w1[1])
    assert r["status"] == "CERTIFIED" and r["radii"][0] < 1e-12


@needs_flint
def test_sector_recheck_of_an_imaginary_vector_of_the_conjugate_sector():
    """x = i Re(v), v the lowest eigenvector of the k = -pi/2 sector (eigenvalue -1.125), declared in k = pi/2, whose
    lowest eigenvalue is -0.875. The projection of x on k = pi/2 is not an eigenvector for -1.125: INCONCLUSIVE.
    With the sign of the imaginary part of the projection changed (exact_sectors.py:349, Add->Sub, 3.3.0) the
    projected vector is the k = -pi/2 eigenvector, of radius 0, and the claim 'lowest in k = pi/2 is -1.125' is
    CERTIFIED: a wrong CERTIFIED."""
    spec, st, H, T, blocks = _chiral_ring(0.25j, 0.125, 0.25)
    V3, w3, Y3 = blocks[3]
    x = 1j * np.real(np.asarray(V3 @ Y3[:, :1]))
    r = exact_recheck_sector_lowest(spec, st, [T], {0: 1}, w3[:1], x, next_hint=-0.5)
    assert r["status"] == "INCONCLUSIVE"


# ---------------------------------------------------------------- basis.py:155 cyclic_isometry (3.1.0)
# Mult->Div: phases accumulated as ph / p instead of ph * p, the same for the phases +-1 of the built-in generators

def test_cyclic_isometry_with_a_complex_phase_generator():
    """g swaps the two states of one site with phases i (0 -> 1) and -i (1 -> 0), so g^2 = 1. The column of character
    j is an eigenvector of g with eigenvalue exp(2 pi i j / 2)."""
    st = StateSet(np.arange(2, dtype=np.int64), "ascending", "two states")

    def apply(s):
        return 1 - s, np.where(s == 0, 1j, -1j)
    g = CyclicSymmetry("twisted swap", 2, apply)
    G = np.array([[0.0, -1j], [1j, 0.0]])                     # <1-s| g |s> = phase(s)
    for j in (0, 1):
        V = cyclic_isometry(st, g, j).toarray()
        assert V.shape == (2, 1)
        assert np.allclose(G @ V, np.exp(2j * np.pi * j / 2) * V, atol=1e-14)


# ---------------------------------------------------------------- sectors.py:191, 196 restrict_to_u1 (3.1.0, 3.2.1)

def _u1_isometry(spec, total):
    st = ce.u1_state_set(spec, total)
    idx, found = full_state_set(spec).index_of(st.states_in_order())
    assert np.all(found)
    return sp.csr_matrix((np.ones(idx.size), (idx, np.arange(idx.size))), shape=(spec.dim, idx.size))


@pytest.mark.parametrize("total, size", [(0, 1), (2, 6)])
def test_restrict_to_u1_takes_a_one_sector_support(total, size):
    """A support inside one digit-sum sector is restricted to that sector, also a support of one row (line 191, 0 -> 1
    in 3.1.0) and in general (line 196, drop Not in 3.2.1)."""
    spec = ce.heisenberg_chain(4)
    red = restrict_to_u1(spec, _u1_isometry(spec, total))
    assert red is not None and red[2].size == size
    assert restrict_to_u1(spec, sp.csr_matrix((spec.dim, 1))) is None


# ---------------------------------------------------------------- sectors.py:70 audit_sector (3.1.0)
# constant 1 -> 2 in the row width used for an operator with no rows

def test_audit_sector_of_an_empty_operator_uses_width_one():
    H, V, Hs = sp.csr_matrix((0, 0)), sp.csr_matrix((0, 0)), sp.csr_matrix((0, 0))
    a = audit_sector(H, V, Hs)
    f0 = fro_upper(sp.csr_matrix((0, 0)))
    rnd = gamma_dot(1 + 1 + 2, False) * (f0 + f0)
    assert a.invariance_defect == float(up(f0 + rnd))


# ---------------------------------------------------------------- sectors.py:137 trace_moments_check (3.2.1)
# Mult->Div: the trace tolerance rtol * scale became rtol / scale

def test_trace_check_tolerance_scales_with_the_frobenius_norm():
    """||H||_F^2 = 13: a trace difference of 1e-11 lies within rtol * 13 = 1.3e-9 but not within rtol / 13."""
    H = sp.diags([2.0, 3.0]).tocsr()
    r = trace_moments_check(H, [sp.csr_matrix([[2.0]]), sp.csr_matrix([[3.0 + 1e-11]])])
    assert r["consistent"] is True


# ---------------------------------------------------------------- compose.py:193 certify_low_energy (3.1.0)
# constant 0.0 -> 1.0: the builder shift started at one

def test_low_energy_builder_shift_is_the_largest_sector_shift():
    spec = ce.heisenberg_chain(4)
    H = build_bitwise(spec)
    secs = []
    for total in range(5):
        V = _u1_isometry(spec, total)
        Hs = (V.T @ H @ V).tocsr()
        w, Y = np.linalg.eigh(Hs.toarray())                   # scipy 1.8 to 1.10 refuse a 1 x 1 block
        sel = np.flatnonzero(w < -1.5)
        secs.append(SectorResult(f"nup={total}", V, Hs, w[sel], Y[:, sel]))
    res = certify_low_energy(spec, secs, -1.5)                 # spectrum -2, -1 (x3), ...: the cut is in the gap
    assert res["status"] == "CERTIFIED"
    assert 0.0 <= res["builder_shift"] < 1e-12


# ---------------------------------------------------------------- certify.py:616 _certify_lowest margin (3.1.0, 3.2.1)
# constant 16 -> 17 in the minimal margin above the claim

def test_minimal_margin_is_sixteen_radii():
    """One claimed pair with residual radius r = 1e-3 (x = e_0 + 1e-3 e_1 / 0.0175, mu = 0) and the next eigenvalue at
    0.0175, between hi + 16 r and hi + 17 r: no gap fraction lies above the margin, so the count is taken at
    hi + 16 r, below the next eigenvalue (CERTIFIED); at hi + 17 r it would be above it."""
    d = 0.0175
    A = sp.diags([0.0, d, 1.0]).tocsr()
    x = np.array([[1.0], [1e-3 / d], [0.0]])
    c = ce.certify(Claim([0.0], x, operator=A, kind="lowest"), None,
                   Options(only=("S2", "S3"), kato_temple=False, gap_fractions=(0.5,)))
    s3 = _statement(c, "S3.completeness")
    r = float(_statement(c, "S2.eigenpairs")["evidence"]["max_radius"])
    assert 16 * r < d - r < 17 * r                         # the planted position (hi = r above mu = 0)
    assert s3["status"] == "CERTIFIED"
    assert s3["evidence"]["top_shift"] == pytest.approx(r + 16 * r, rel=1e-6)


# ---------------------------------------------------------------- certify.py:1598 S4 branch (3.1.0)
# Or->And: 'eigenspaces = none' no longer narrowed S4 when eigenvectors were given

def test_eigenspaces_none_narrows_s4():
    spec = ce.heisenberg_chain(6)
    w, V = la.eigh(build_bitwise(spec).toarray())
    c = ce.certify(Claim(w[:4], V[:, :4], operator=build_bitwise(spec), kind="lowest"), spec,
                   Options(eigenspaces="none"))
    s4 = _statement(c, "S4.eigenspaces")
    assert (s4["status"], s4["evidence"]["reason_code"]) == ("NOT_CHECKED", "NARROWED_BY_USER")


# ---------------------------------------------------------------- certify.py:1759 S6 budget gate (3.1.0)
# Mult->Div: the memory estimate n^2 x 48 bytes became 48 bytes

def test_s6_is_gated_by_its_memory_estimate():
    """n = 64: the estimate 64^2 x 48 bytes = 0.1875 MiB exceeds a budget of 0.1 MiB."""
    spec = ce.heisenberg_chain(6)
    w, V = la.eigh(build_bitwise(spec).toarray())
    c = ce.certify(Claim(w[:1], V[:, :1], kind="lowest"), spec, Options(only=("S6",), budget_mb=0.1))
    s6 = _statement(c, "S6.exact_recheck")
    assert (s6["status"], s6["evidence"]["reason_code"]) == ("NOT_CHECKED", "BUDGET_MEMORY")


# ---------------------------------------------------------------- certify.py:1396 S3 budget gate (3.1.0 site rewritten)
# 3.1.0 formed the dense estimate when "inertia_method == 'dense' or n <= 4096" (Eq->NotEq survived); the head forms
# the estimate of the method the planner chooses: dense 2 n^2 entries, or the sparse fill model

@pytest.mark.parametrize("method, gated", [("auto", False), ("dense", True)])
def test_s3_gate_uses_the_estimate_of_the_chosen_method(method, gated):
    """A diagonal operator of dimension 5000 under a budget of 300 MB: the dense estimate (2 n^2 x 8 bytes = 381 MiB)
    gates S3 when the dense method is asked for; the sparse path the planner chooses (fill model: 251 MiB) fits."""
    n = 5000
    A = sp.diags(np.arange(n, dtype=float)).tocsr()
    c = ce.certify(Claim([0.0], np.eye(n)[:, :1], operator=A, kind="lowest"), None,
                   Options(only=("S2", "S3"), inertia_method=method, budget_mb=300.0))
    s3 = _statement(c, "S3.completeness")
    assert (s3["status"] == "NOT_CHECKED" and s3["evidence"].get("reason_code") == "BUDGET_MEMORY") is gated
    if not gated:
        assert s3["status"] == "CERTIFIED"


# ---------------------------------------------------------------- certify.py:1310 S2 record (3.2.1)
# IsNot->Is: the record carried None for sector claims and the shift for full-space claims

def test_s2_records_the_sector_lift_shift_of_a_sector_claim():
    spec = ce.heisenberg_chain(6)
    st = magnetization_state_set(spec, 0)
    V0 = cyclic_isometry(st, translation(spec), 0)
    full_idx, _ = full_state_set(spec).index_of(st.states_in_order())
    P = sp.csr_matrix((np.ones(st.size), (full_idx, np.arange(st.size))), shape=(spec.dim, st.size))
    Hk = (V0.conj().T @ build_bitwise(spec, st) @ V0).tocsr()
    w, Y = la.eigh(Hk.toarray())
    c = ce.certify(Claim(w[:1], Y[:, :1], operator=Hk, kind="lowest", sector_isometry=(P @ V0).tocsr()), spec)
    shift = _statement(c, "S2.eigenpairs")["evidence"]["sector_lift_shift"]
    assert isinstance(shift, float) and shift > 0.0
    H = build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    c = ce.certify(Claim(w[:1], V[:, :1], operator=H, kind="lowest"), spec)
    assert _statement(c, "S2.eigenpairs")["evidence"]["sector_lift_shift"] is None


# ---------------------------------------------------------------- certify.py:1337 accuracy target (3.2.3)
# constant 1.0 -> 2.0 in 'adapter.norm_upper() or 1.0'

def test_default_accuracy_target_of_the_zero_operator():
    """||H|| = 0: the default target is 1e-8 max(1, ||H||) = 1e-8, and a radius of 1.5e-8 misses it."""
    A = sp.csr_matrix((3, 3))
    c = ce.certify(Claim([1.5e-8], np.eye(3)[:, :1], operator=A, kind="subset"), None, Options(only=("S2",)))
    s2 = _statement(c, "S2.eigenpairs")
    assert s2["evidence"]["accuracy_target"]["value"] == 1e-8
    assert s2["status"] == "FAILED"


# ---------------------------------------------------------------- certify.py:551 model shift of S1 (3.2.1)
# constant 0 -> 1 in 'herm > 0': a producer matrix with an asymmetry below 1 was compared without symmetrisation

def test_model_shift_compares_the_hermitian_part_of_the_producer_matrix():
    spec = ce.heisenberg_chain(4)
    Href = build_bitwise(spec).tocsr()
    Hp = Href.tolil()
    i, j = 3, 5
    assert Href[i, j] != 0 and Href[j, i] == Href[i, j]
    Hp[i, j] = np.nextafter(Href[i, j], np.inf)              # one ulp of asymmetry
    Hp = Hp.tocsr()
    w, V = la.eigh(Hp.toarray())
    c = ce.certify(Claim(w[:1], V[:, :1], operator=Hp, kind="lowest"), spec, Options(only=("S1",)))
    s1 = _statement(c, "S1.model_fidelity")
    assert s1["status"] == "CERTIFIED"
    Dm = (((Hp + Hp.conj().T) / 2).tocsr() - Href).tocsr()
    shift = CERTIFY._builder_shift(spec, full_state_set(spec))
    expected = up(max(inf_norm_upper(Dm), inf_norm_upper(Dm.conj().T.tocsr())) + shift)
    assert s1["evidence"]["model_shift_bound"] == expected


# ---------------------------------------------------------------- certify.py:577 S1 probe vectors (3.2.1)
# Mult->Div: the imaginary parts of the Gaussian probes became reciprocals of Gaussians

def test_probe_vectors_are_gaussian_in_both_parts():
    spec = ModelSpec.from_static(4, LocalSpace.spin_space("1/2", "spin"), [["y", [[1.0, i] for i in range(4)]]])
    assert not spec.is_real()
    seen = []

    class Op:
        def matvec(self, z):
            seen.append(np.asarray(z))
            return np.zeros_like(z)
    CERTIFY._probe_comparison(Op(), lambda z: np.zeros_like(z), 16, spec, Options(), {}, 0.0)
    assert len(seen) == Options().probe_vectors
    assert max(float(np.max(np.abs(z.imag))) for z in seen) < 8.0


# ---------------------------------------------------------------- certify.py:782 _certify_window (3.3.0)
# And->Or: an inconclusive count at one window edge was used as a count

def test_window_with_an_edge_on_an_eigenvalue_is_inconclusive():
    """Edge a = 1 is an eigenvalue of diag(0, 1, 2, 3): the factorization of A - I has a zero pivot and gives no
    count. The other edge is conclusive; the statement is INCONCLUSIVE (the mutant subtracted None from an int)."""
    A = sp.diags([0.0, 1.0, 2.0, 3.0]).tocsr()
    c = ce.certify(Claim([2.0], np.eye(4)[:, 2:3], operator=A, kind="window", window=(1.0, 2.5)), None,
                   Options(only=("S2", "S3"), inertia_method="dense"))
    assert _statement(c, "S3.completeness")["status"] == "INCONCLUSIVE"


# ---------------------------------------------------------------- certify.py:851 _edge_count_exact (3.3.0)
# And->Or: the collar of the edge count was taken as eigenvalue-free when only one side was covered

def test_edge_count_needs_both_sides_of_the_collar(monkeypatch):
    """Counts of an operator with one eigenvalue at -5e-4, inside the collar [-1e-3, 1e-3] of the edge e = 0. Each count
    is the smallest one Lemma 4 allows (nu = #{lambda < sigma - beta}); the count above the edge has backward error
    1e-2. In the first round sigma_2 - beta_2 = -2e-3 lies below the collar, so the two equal counts do not show
    the collar free of eigenvalues; nu_e = 0 is not the number of eigenvalues below e (which is 1)."""
    lam = -5e-4
    IR = importlib.import_module("certify_ed.inertia").InertiaResult

    def fake(A, sigma, method=None, budget_mb=None):
        beta = 1e-2 if sigma > 0 else 1e-3
        return IR(float(sigma), int(sigma - beta > lam), beta, "fake", 0.0, True)
    monkeypatch.setattr(CERTIFY, "inertia_count", fake)
    status, rec = CERTIFY._edge_count_exact(None, 0.0, Options(), 0.0, [], 1.0)
    assert status == "INCONCLUSIVE"
    assert rec.get("exact") is False


# ---------------------------------------------------------------- certify.py:1634 model shift of the S4 bound (3.2.3)
# Add->Sub in the second term of the Lipschitz factor: (1 - eta) / (1 - eta) = 1 instead of (1 + eta) / (1 - eta)

def test_s4_bound_moves_by_the_proven_lipschitz_factor(monkeypatch):
    """A triplet claimed with the non-orthonormal basis t1, 0.4 t1 + sqrt(0.84) t2, t3 (the cluster bound's eta is
    0.566 > 0.347, where sqrt(r) + r with r = (1 + eta)/(1 - eta) exceeds 3.5): the S4 eigenvalue bound is
    eps + lip * shift with lip = sqrt(r) + r and shift the model shift of S1."""
    spec = ce.heisenberg_chain(6)
    H = build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    assert abs(w[3] - w[1]) < 1e-12 and w[4] - w[3] > 0.1      # ground state, then a triplet
    X = V[:, :4].copy()
    X[:, 2] = 0.4 * V[:, 1] + math.sqrt(0.84) * V[:, 2]
    seen = []
    real = CERTIFY._cluster_bound

    def spy(*a, **k):
        out = real(*a, **k)
        seen.append(out)
        return out
    monkeypatch.setattr(CERTIFY, "_cluster_bound", spy)
    c = ce.certify(Claim(w[:4], X, operator=H, kind="lowest"), spec, Options(only=("S1", "S2", "S3", "S4")))
    s4 = _statement(c, "S4.eigenspaces")
    shift = float(_statement(c, "S2.eigenpairs")["evidence"]["model_shift"])
    recs = [r for r in s4["evidence"]["clusters"] if len(r["members"]) == 3]
    assert len(recs) == 1 and len(seen) == 1 and shift > 0.0
    eps, eta = seen[0][0], seen[0][1]
    assert eta > 0.347
    r = (1 + eta) / (1 - eta)
    lip = max(3.5, math.sqrt(r) + r)
    assert recs[0]["eigenvalue_bound"] == float(up(eps + lip * shift))


# ---------------------------------------------------------------- certify.py:1654 S4 cluster interval (3.2.3)
# Or->And: a cluster whose interval meets another claimed pair was refused only when it also met the window edge

def test_s4_refuses_a_cluster_whose_interval_meets_another_claimed_pair():
    """Two spin-1/2 sites with fields 1024 + 13 2^-42 and 1024: the two middle levels, 13 2^-42 apart, are claimed as
    separate pairs, and their S4 cluster intervals (eps includes 3.5 times the builder shift of S1) overlap. The
    original refuses both clusters; with 'and' (the mutant) both are certified through the Davis-Kahan bound."""
    fields = [[1024 + 13 * 2.0 ** -42, 0], [1024.0, 1]]
    spec = ModelSpec.from_static(2, LocalSpace.spin_space("1/2", "spin"), [["z", fields]])
    H = build_bitwise(spec)
    d = H.diagonal().real
    order = np.argsort(d)[:3]
    c = ce.certify(Claim(d[order], np.eye(4)[:, order], operator=H, kind="lowest"), spec, Options(eigenspaces="all"))
    s4 = _statement(c, "S4.eigenspaces")
    assert s4["status"] == "INCONCLUSIVE"
    for cl in s4["evidence"]["clusters"][1:]:
        assert cl["status"] == "INCONCLUSIVE" and "overlaps other claimed pairs" in cl["reason"]

# ---------------------------------------------------------- eigenspace.py:68 commutes_signed_permutation (3.2.3, 3.3.0)
# Sub->Add: the check compared A with -P^T A P

def test_commutes_signed_permutation_on_commuting_and_anticommuting_pairs():
    swap, plus = np.array([1, 0]), np.array([1.0, 1.0])
    assert commutes_signed_permutation(sp.diags([1.0, 1.0]).tocsr(), swap, plus) is True
    assert commutes_signed_permutation(sp.diags([1.0, -1.0]).tocsr(), swap, plus) is False   # anticommutes


# -------------------------------------- eigenspace.py:261, 262 (_label_decision) quantum-number lattice (3.2.3)

def _cert(g, eta=0.0, s=0.0, projector_error=0.0):
    return EigenspaceCertificate(list(range(g)), [0.0] * g, 1.0, 0.0, eta, s, projector_error)


def test_quantum_number_snapped_to_a_half_integer_lattice():
    """Div->Mult in the lattice label (3.2.3 line 168; now _label_decision): x * L instead of x / L; S = diag(1.5, 0),
    lattice 1/2."""
    rec = certify_quantum_numbers(_cert(1), np.eye(2)[:, :1], sp.diags([1.5, 0.0]).tocsr(), "S", lattice=0.5,
                                  commutation_certified=True)
    assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [1.5]


def test_quantum_number_certified_below_half_the_lattice_spacing():
    """Constant 2 -> 3 in half the lattice spacing (3.2.3 line 169; now _label_decision): bound in [1/3, 1/2) of the
    lattice (s planted, 2 s^2 ||S|| = 0.3528)."""
    rec = certify_quantum_numbers(_cert(1, s=0.42), np.eye(3)[:, :1], sp.diags([1.0, 0.0, 0.0]).tocsr(), "S",
                                  lattice=1.0, commutation_certified=True)
    assert 1 / 3 <= rec["bound"] < 1 / 2
    assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [1.0]


# ---------------------------------------------------------------- fp.py:562 tiny_nonzero (3.2.3; benign, pinned)
# constant 2 -> 3 in the components per row of complex data: the row chunks and the reported indices moved

def test_tiny_nonzero_indices_of_a_chunked_complex_scan(monkeypatch):
    monkeypatch.setattr(FP, "_SCAN_CHUNK_BYTES", 1024)
    a = np.ones((200, 4), dtype=complex)
    a[150, 2] = 1e-300 + 1.0j
    out = FP.tiny_nonzero(a)
    assert out["count"] == 1 and out["first_indices"] == [(150 * 4 + 2) * 2]


# ---------------------------------------------------------------- fp.py:694 _two_sum_seq (3.3.0; benign, pinned)
# Sub->Add in Knuth's TwoSum: the recovered errors were wrong and exact_sum fell back to math.fsum

def test_two_sum_sequence_recovers_every_rounding_error():
    rng = np.random.default_rng(11)
    T = rng.standard_normal(5000) * 10.0 ** rng.integers(-8, 8, 5000)
    s, err = FP._two_sum_seq(T)
    assert Fraction(s) + sum(Fraction(float(e)) for e in err) == sum(Fraction(float(t)) for t in T)


def test_exact_sum_of_negligible_terms_and_two_large_ones():
    """4998 terms 1e-200, then 0.25 and 1.0: the sum is 1.25. With the wrong TwoSum errors (the mutant) the remainder
    is negligible except one term twice the second-to-last, the interval test passes, and exact_sum returned 1.75."""
    T = np.array([1e-200] * 4998 + [0.25, 1.0])
    assert FP.exact_sum(T) == math.fsum(T) == 1.25


# ---------------------------------------------------------------- certify.py:267 _kt_block (3.2.3; benign, pinned)

def test_kato_temple_block_fits_the_memory_budget():
    assert CERTIFY._kt_block(1000, False, 1.0) == 2 ** 20 // (1000 * 8 * 3)
    assert CERTIFY._kt_block(1000, True, 1.0) == 2 ** 20 // (1000 * 16 * 3)


# ---------------------------------------------------------------- rule-classified survivors of the 3.3.0 run

def test_quspin_spin_three_halves_basis_is_spin_three_halves():
    """spec.py:201 (constant 2 -> 3 in the parity test of 2S): sps = 4 is S = 3/2."""
    class spin_basis_1d:                                      # noqa: N801 (QuSpin's class name decides the branch)
        sps = 4
    local = local_space_from_quspin_basis(spin_basis_1d())
    assert (local.spin, local.q) == ("3/2", 4)


@pytest.mark.parametrize("w, cplx", [(1, False), (3, False), (7, True)])
def test_residual_entry_count_formula(w, cplx):
    """fp.py:426 (Add->Sub of the second term, tighter; constant 1 -> 2 in the last term, looser)."""
    from certify_ed.fp import gamma, residual_entry_count
    g = gamma_dot(w + 2, cplx)
    products = (4 * w + 2) if cplx else (w + 1)
    want = (products * (1.0 + gamma(w + 1)) + 2.0 * g * w * (1.0 + gamma(w)) * (1 + 4 * U)
            + 3.0 * g * (1 + 4 * U) ** 2 + 2 * (1 + 4 * U))
    assert residual_entry_count(w, cplx) == want
    assert want > products


def test_observable_statement_text_names_the_certified_interval():
    """eigenspace.py:145 (Sub->Add): the lower end of the interval in the record's statement text."""
    from certify_ed.eigenspace import certify_observable
    rec = certify_observable(_cert(1, projector_error=0.25), np.eye(3)[:, :1], sp.diags([2.0, 0.0, 1.0]).tocsr(), "O")
    lo, hi = rec["value"] - rec["bound"], rec["value"] + rec["bound"]          # 2 -+ 1 up to rounding
    a, b = (float(x) for x in rec["statement"].split("[")[1].rstrip("]").split(","))
    assert rec["statement"].startswith("tr(P O) in [") and lo - 1e-14 <= a <= lo and hi <= b <= hi + 1e-14


def test_apriori_backward_error_of_the_sparse_inertia():
    """inertia.py:217 (constant 2 -> 3, looser): the a-priori beta of the sparse path for diag(1, 2, 4, 8) - 3 I,
    replicated from SuperLU's factors; its last term is 2 u max|S_ii|."""
    import scipy.sparse.linalg as spla
    A = sp.diags([1.0, 2.0, 4.0, 8.0]).tocsc()
    r = inertia_sparse(A, 3.0, residual="apriori")
    S = (A - 3.0 * sp.identity(4, format="csc")).tocsc()
    f = spla.splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True, "Equil": False})
    L, Uf = f.L.tocsr(), f.U.tocsr()
    D = np.real(Uf.diagonal())
    w = int(np.diff(L.indptr).max())
    Lf, Uff = fro_upper(L), fro_upper(Uf)
    asym = (Uf - sp.diags(D) @ L.conj().T).tocsr()
    asym_f = fro_upper(asym) if asym.nnz else 0.0
    beta = up(gamma_dot(w + 1, False) * Lf * Uff + Lf * asym_f
              + Lf * gamma_dot(2, False) * (Uff + float(np.max(np.abs(D))) * Lf)
              + U * float(np.max(modulus_up(S.diagonal()))) * 2)
    assert (r.negative, r.beta) == (2, beta)


def test_final_probe_widens_when_the_backward_error_reaches_half_the_margin(monkeypatch):
    """certify.py:666 (GtE->Gt): one claimed pair (0, e_0) of diag(0, 1, 2), whose radius is negligible, so the final
    probe is at sigma = 1e-8. A count there with beta = (sigma - hi)/2 = 5e-9 exactly moves the probe to
    hi + 4 beta = 2e-8; with '>' (the mutant) the probe stays at 1e-8 and another next lower bound is certified."""
    IR = importlib.import_module("certify_ed.inertia").InertiaResult
    seen = []

    def fake(A, sigma, method=None, budget_mb=None):
        seen.append(float(sigma))
        return IR(float(sigma), 1, float(sigma) / 2 if len(seen) == 1 else 0.0, "fake", 0.0, True)
    monkeypatch.setattr(CERTIFY, "inertia_count", fake)
    A = sp.diags([0.0, 1.0, 2.0]).tocsr()
    c = ce.certify(Claim([0.0], np.eye(3)[:, :1], operator=A, kind="lowest"), None,
                   Options(only=("S2", "S3"), kato_temple=False, gap_fractions=()))
    assert seen[:2] == [1e-8, 2e-8]
    assert _statement(c, "S3.completeness")["status"] == "CERTIFIED"


# ---------------------------------------------------------------- the 12 survivors of the E6 re-run of 3.4.1
# docs/results/e6_recheck_pin_20261216.json: mutants that only the pin-table check had killed. Verdicts in
# docs/results/E6_verdicts.md ('The 12 survivors of the re-run'); the tests below kill the five that are not equivalent.

# fp.py:579 tiny_nonzero (3.4.1; soundness-relevant): Add->Sub in the row chunk src[r:r + step]. The first chunk then
# reads rows 0 .. n - step - 1 and every later chunk is empty, so an entry below the threshold in the last `step` rows
# is not reported and the no-underflow hypothesis is taken as checked.

def test_tiny_nonzero_finds_an_entry_in_the_last_row_chunk(monkeypatch):
    monkeypatch.setattr(FP, "_SCAN_CHUNK_BYTES", 1024)          # 32 rows of 4 float64 per chunk
    a = np.ones((200, 4))
    a[199, 3] = 1e-310
    out = FP.tiny_nonzero(a)
    assert out is not None and out["count"] == 1 and out["first_indices"] == [199 * 4 + 3]


# fp.py:437 residual_additive_term (3.4.1; soundness-relevant): Add->Sub, ldexp(t, -1075) - ULP_MIN. The additive term
# of the residual bound falls below sqrt(n) c_w u_min (Lemma U4 of docs/proofs/int05_underflow.md), by up to 2 ULP_MIN.

def test_residual_additive_term_covers_the_lemma_u4_bound():
    for k in (1, 2, 3, 4, 1000):
        for w in (1, 3, 8, 64):
            for cplx in (False, True):
                c = Fraction(FP.residual_entry_count(w, cplx))
                assert Fraction(FP.residual_additive_term(k * k, w, cplx)) >= k * c * Fraction(1, 2 ** 1075)


# fp.py:436 residual_additive_term (3.4.1; test gap): Mult->Div drops the guard factors (1 + 8u)^2 that cover the
# roundings of sqrt(n) c_w. In the subnormal range ULP_MIN absorbs the loss; where ldexp is exact (t >= 2^53) the
# documented margin is visible: the term exceeds sqrt(n) c_w u_min by more than 12u relative.

def test_residual_additive_term_keeps_its_guard_factors():
    for k in (2 ** 26 - 1, 3 ** 16, 2 ** 25 + 7):
        for w in (2 ** 30, 3 * 2 ** 29):
            c = Fraction(FP.residual_entry_count(w, False))
            assert Fraction(FP.residual_additive_term(k * k, w, False)) >= (
                k * c * (1 + 12 * Fraction(2) ** -53) * Fraction(1, 2 ** 1075))


# spectrum.py:70 _sector_blocks (3.4.1; test gap): constant 0 -> 1 in 'if atol > 0'. For 0 < atol <= 1 the values of
# S are compared unrounded, so values within atol of each other form different sectors, and a matrix coupling them
# is refused as not conserving S (a wrong refusal, not a wrong bound).

def test_sector_blocks_group_values_within_atol():
    from certify_ed.spectrum import _sector_blocks
    H = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 3.0]]))
    blocks = _sector_blocks(H, [0.5 + 1e-12, 0.5, -0.5], 1e-6)
    assert sorted(len(v) for v in blocks.values()) == [1, 2]


# checker.py:398 inertia_exact (3.4.1; test gap): drop USub in -float((-int(x)) >> s_down). For entries above 2^900 the
# floating-point proposal gets the wrong sign on negative entries; the exact residual beta still bounds the error, so
# the counts stay valid, but beta is of the size of the matrix and the result is useless.

@needs_flint
def test_inertia_exact_of_huge_negative_entries_is_tight():
    from certify_ed.checker import inertia_exact
    a, b = 2 ** 950, 2 ** 949
    M = np.array([[a, -b], [-b, a]], dtype=object)
    neg, pos, beta = inertia_exact(M)
    assert (neg, pos) == (0, 2) and beta < Fraction(a, 2 ** 40)
