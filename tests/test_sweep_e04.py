"""E-04 completion (2026-12-08): the bound B for a build that is not exactly Hermitian, the Hermitian parts of a
sector family, tubes of points without certified ranks, and crossings across grid points with an affinity defect
(docs/proofs/E-04_parameter_intervals.md, Bound (i), Lemma 3', the crossing remark)."""
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import certify_ed as ce
from certify_ed import basis, sweep
from certify_ed.basis import cyclic_isometry, translation
from certify_ed.construct import hermitian_part

FAST = ce.Options(eigenspaces="none", degeneracy=False)


def test_h1_norm_bound_covers_a_build_that_is_not_hermitian():
    # a stored H1 whose column sums exceed its row sums: ||A||_inf = 1 < ||A||_2 = sqrt(15); the row route alone
    # would understate B (Bound (i) needs max(||A||_1, ||A||_inf) unless A is Hermitian)
    n = 16
    A = sp.lil_matrix((n, n))
    A[1:, 0] = 1.0
    A = A.tocsr()
    h1 = ce.heisenberg_chain(4, J=100.0)                       # a large triangle bound: the matrix route is chosen
    B, which = sweep.h1_norm_bound(h1, A, 0.0)
    assert "built H1" in which
    assert B >= np.linalg.norm(A.toarray(), 2)


def _herm_solver(H, k):
    w, Y = la.eigh(hermitian_part(H).toarray())
    return w[:k], Y[:, :k]


def test_sector_family_uses_the_hermitian_parts(monkeypatch):
    sf = lambda J2: ce.heisenberg_chain(6, J2=J2)  # noqa: E731
    kw = dict(k=1, options=FAST, states_fn=lambda spec: ce.magnetization_state_set(spec, 0),
              sector_fn=lambda spec, st: cyclic_isometry(st, translation(spec), 0), solver=_herm_solver,
              parameter_name="J2")
    ref = sweep.certified_sweep(sf, [0.25, 0.5], **kw)
    orig = basis.sector_matrix

    def skewed(H, V):
        # add an anti-Hermitian part that doubles the upper triangle and cancels the lower one: the Hermitian part
        # (what certify certifies) is unchanged, the row sums are not
        Hs = orig(H, V)
        E = sp.triu(Hs, k=1).tocsr()
        return (Hs + E - E.conj().T).tocsr()

    monkeypatch.setattr(basis, "sector_matrix", skewed)
    rec = sweep.certified_sweep(sf, [0.25, 0.5], **kw)
    assert all(p["S2"] == "CERTIFIED" for p in rec["points"])
    assert rec["B"] == pytest.approx(ref["B"], rel=1e-13)
    assert rec["affinity_defects"] == pytest.approx(ref["affinity_defects"], rel=1e-13, abs=1e-300)
    assert "Hermitian parts" in rec["family"]


def _rec(couplings, levels, B, defects, ranked=True):
    """A scan record with given enclosures [lo, hi] per point (one level) for the tube functions; `ranked` is one flag
    for every point or one flag per point."""
    flags = list(ranked) if isinstance(ranked, (list, tuple)) else [ranked] * len(couplings)
    pts = []
    for i, (c, (lo, hi)) in enumerate(zip(couplings, levels)):
        pts.append({"index": i, "c": float(c), "lower": [float(lo)], "upper": [float(hi)],
                    "rank_certified": bool(flags[i]), "next_eigenvalue_lower_bound": None})
    return {"parameter": "c", "couplings": [float(c) for c in couplings], "B": float(B),
            "affinity_defects": [float(d) for d in defects], "points": pts, "record_sha256": None}


def test_tube_at_does_not_intersect_points_without_certified_ranks():
    # without S3 the two enclosures may hold eigenvalues of different index (here 0 and 1 apart): no intersection
    rec = _rec([0.0, 1.0], [(0.0, 0.01), (1.0, 1.01)], B=1e-3, defects=[0.0], ranked=False)
    t = sweep.tube_at(rec, 0, 0.5)
    assert t["from"] == ["left"] and not t["rank_certified"]
    assert t["interval"][0] <= 0.0 and t["interval"][1] >= 0.01
    rec_r = _rec([0.0, 1.0], [(0.0, 0.01), (0.0, 0.01)], B=1e-3, defects=[0.0], ranked=True)
    assert sweep.tube_at(rec_r, 0, 0.5)["from"] == ["left", "right"]


def test_crossing_across_a_grid_point_with_a_defect_is_qualified():
    # scan A: the segment-0 family stays at 0, H(1) is at 0.3 (defect 0.35 >= the jump); scan B: constant 0.15.
    # The order changes at c = 1 without a crossing of continuous branches; the record must say so.
    rec_a = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (0.3, 0.3), (0.3, 0.3)], B=1e-9, defects=[0.35, 0.0])
    rec_b = _rec([0.0, 2.0], [(0.15, 0.15), (0.15, 0.15)], B=1e-9, defects=[0.0])
    x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=20)
    assert len(x["crossing_intervals"]) == 1
    cr = x["crossing_intervals"][0]
    assert cr["interval"][0] <= 1.0 <= cr["interval"][1]
    assert [d["coupling"] for d in cr["defect_points"]] == [1.0]
    assert cr["defect_points"][0]["defect_sum"] >= 0.35
    assert "within" in x["statement"]
    # without a defect at the grid points the crossing carries no qualification
    rec_c = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (0.1, 0.1), (0.3, 0.3)], B=0.3, defects=[0.0, 0.0])
    y = sweep.certified_crossing_interval(rec_c, 0, rec_b, 0, samples_per_segment=20)
    assert all(not c["defect_points"] for c in y["crossing_intervals"])


def test_unranked_scan_is_not_separated_on_an_interval_ending_at_a_grid_point():
    # point 1 of scan A has no certified rank: its enclosure (-1) may be another eigenvalue than the branch of the
    # segment [0, 1], which the left tube allows to rise to 0.1 while scan B may fall to 0.05 at c = 1
    rec_a = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (-1.0, -1.0), (-1.0, -1.0)], B=0.1, defects=[0.0, 0.0], ranked=False)
    rec_b = _rec([0.0, 2.0], [(0.15, 0.15), (0.15, 0.15)], B=0.1, defects=[0.0])
    x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=1)
    assert x["runs"][0]["relation"] == "not separated" and x["runs"][0]["interval"] == [0.0, 1.0]
    assert not x["ranks_certified"]


def test_no_crossing_interval_without_certified_ranks():
    # review round 17 (C F33-1): scan A models diag(0, 0.3) at every c without ranks, its enclosures holding 0 at c = 0
    # and 0.3 at c = 1, 2; scan B holds 0.15. No eigenvalue of A crosses 0.15: no crossing interval may be given, and
    # the relations concern the eigenvalue in A's tube, not lambda_0(A)
    rec_a = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (0.3, 0.3), (0.3, 0.3)], B=1e-9, defects=[0.0, 0.0], ranked=False)
    rec_b = _rec([0.0, 2.0], [(0.15, 0.15), (0.15, 0.15)], B=1e-9, defects=[0.0])
    x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=20)
    assert x["crossing_intervals"] == [] and len(x["crossings_withheld"]) == 1
    assert "ranks not certified" in x["crossings_withheld"][0]["reason"]
    assert "lambda_0(A)" not in x["statement"] and "crossing interval(s)" not in x["statement"]
    assert "no crossing interval" in x["statement"] and "rank not certified" in x["statement"]
    assert all(not r["rank_certified"]["a"] and r["rank_certified"]["b"] for r in x["runs"]
               if r["relation"] != "not separated")
    assert "crossings_withheld" in x["basis"]


def test_exactly_affine_crossing_at_a_grid_point_has_no_defect_points():
    # review round 17 (C F33-2): ranked, exactly affine scans crossing at the grid point c = 1: one crossing interval,
    # no defect point and no qualification in the statement
    rec_a = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (0.15, 0.15), (0.3, 0.3)], B=0.15, defects=[0.0, 0.0])
    rec_b = _rec([0.0, 2.0], [(0.15, 0.15), (0.15, 0.15)], B=1e-9, defects=[0.0])
    x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=20)
    assert len(x["crossing_intervals"]) == 1
    cr = x["crossing_intervals"][0]
    assert cr["interval"][0] <= 1.0 <= cr["interval"][1] and cr["defect_points"] == []
    assert "within" not in x["statement"] and x["crossings_withheld"] == []


def test_defect_of_scan_b_enters_the_defect_point():
    # the defect sum at a grid point adds the defects of both scans (here only scan B has one)
    rec_a = _rec([0.0, 2.0], [(0.15, 0.15), (0.15, 0.15)], B=1e-9, defects=[0.0])
    rec_b = _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (0.3, 0.3), (0.3, 0.3)], B=1e-9, defects=[0.35, 0.0])
    x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=20)
    assert len(x["crossing_intervals"]) == 1
    (d,) = x["crossing_intervals"][0]["defect_points"]
    assert d["coupling"] == 1.0 and d["defect_sum"] >= 0.35


@pytest.mark.parametrize("swap", [False, True])
def test_partly_ranked_scans_are_not_separated_next_to_an_unranked_point(swap):
    # review round 17 (C F33-3, inputs x1 and x2): one scan has ranks at some grid points only. x1: A = diag(c - 0.4,
    # 100) with c = 0 unranked (enclosure 100) and c = 1, 2 ranked; B = diag(-c). x2: A = diag(0.6 - c, 100) with c = 0
    # ranked and c = 1, 2 unranked (enclosure 100); B = diag(c - 1). In both the relation on [0, 1] is not certified.
    # With swap the partly ranked scan is the second one.
    cases = [(_rec([0.0, 1.0, 2.0], [(100.0, 100.0), (0.6, 0.6), (1.6, 1.6)], B=1.0, defects=[0.0, 0.0],
                   ranked=[False, True, True]),
              _rec([0.0, 1.0, 2.0], [(0.0, 0.0), (-1.0, -1.0), (-2.0, -2.0)], B=1.0, defects=[0.0, 0.0])),
             (_rec([0.0, 1.0, 2.0], [(0.6, 0.6), (100.0, 100.0), (100.0, 100.0)], B=1.0, defects=[0.0, 0.0],
                   ranked=[True, False, False]),
              _rec([0.0, 1.0, 2.0], [(-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)], B=1.0, defects=[0.0, 0.0]))]
    for rec_a, rec_b in cases:
        if swap:
            rec_a, rec_b = rec_b, rec_a
        x = sweep.certified_crossing_interval(rec_a, 0, rec_b, 0, samples_per_segment=1)
        assert x["runs"][0]["relation"] == "not separated" and x["runs"][0]["interval"] == [0.0, 1.0]


def test_tube_at_with_one_ranked_point_uses_one_tube():
    # review round 17 (C F33-3, variant x5): one ranked and one unranked grid point are not intersected
    rec = _rec([0.0, 1.0], [(0.0, 0.01), (1.0, 1.01)], B=1e-3, defects=[0.0], ranked=[True, False])
    t = sweep.tube_at(rec, 0, 0.5)
    assert t["from"] == ["left"] and t["rank_certified"]
    rec = _rec([0.0, 1.0], [(0.0, 0.01), (1.0, 1.01)], B=1e-3, defects=[0.0], ranked=[False, True])
    t = sweep.tube_at(rec, 0, 0.5)
    assert t["from"] == ["left"] and not t["rank_certified"]


def test_term_norm_bound_needs_no_hypothesis_on_the_letters(monkeypatch):
    # review round 17 (A F33-4): a letter with two nonzeros in one column has ||M||_2 = sqrt(2) > ||M||_inf = 1; the
    # bound takes max(||M||_1, ||M||_inf)
    spec = ce.heisenberg_chain(4)
    M = np.array([[1.0, 0.0], [1.0, 0.0]])
    monkeypatch.setattr(type(spec.local), "matrix", lambda self, letter: M)
    assert sweep.term_norm_bound(spec, "Z") >= np.linalg.norm(M, 2)


# review round 17b (reviewers A F17b-A-5 and C F38-C-7): the affinity defect of a coefficient residue |e_t| below about
# 2^-537 was 2^-1074, since e_t^2 was converted to binary64 before the square root; |e_t| is now bounded
# without a square

def _one_term(c, op="x"):
    base = ce.tfim_chain(3, J=1.0, h=1.0)
    return ce.ModelSpec(1, base.local, [ce.spec.Term(op, [(c, (0,))])])


def _exact_term_norm(op="x"):
    M = np.asarray(ce.tfim_chain(3, J=1.0, h=1.0).local.matrix(op), dtype=complex)
    return float(np.linalg.norm(M, 2))                 # 1 or 1/2 for the letters used here: exact in binary64


@pytest.mark.parametrize("ca,bt,dc", [(1e-150, 2e-150, 1.0), (3e-150, 7e-150, 0.3), (1e-155, 2e-155, 1.0),
                                      (0.0, 2.0 ** -600, 1.0), (0.1, 0.2, 1.0), (1e-140, 2e-140, 1.0)])
def test_affinity_defect_bounds_tiny_residues(ca, bt, dc):
    from fractions import Fraction
    cb = ca + dc * bt
    h1 = _one_term(0.0) if ca == 0.0 else _one_term(bt)            # the reading of C: declared H1 = 0
    e = Fraction(cb) - Fraction(ca) - Fraction(dc) * (Fraction(0) if ca == 0.0 else Fraction(bt))
    d = sweep.affinity_defect(_one_term(ca), _one_term(cb), dc, h1)
    assert Fraction(d) >= abs(e) * Fraction(_exact_term_norm())
    assert e == 0 or d > 0


def test_affinity_defect_bounds_a_tiny_complex_residue():
    from fractions import Fraction
    z = complex(3e-200, 4e-200)
    d = sweep.affinity_defect(_one_term(0j), _one_term(z), 1.0, _one_term(0j))
    assert Fraction(d) ** 2 >= (Fraction(z.real) ** 2 + Fraction(z.imag) ** 2) * Fraction(_exact_term_norm()) ** 2


def test_scaled_family_records_its_affinity_defects():
    # the end-to-end instance of reviewer C: 2^-590 (0.3 + 0.7 c, 0.1 c) on the grid 0.3, 0.8, 1.3 (x and zz terms), and
    # of reviewer A: a TFIM chain of three sites scaled by 1e-150 with a non-affine field
    from fractions import Fraction
    base = ce.tfim_chain(3, J=1.0, h=1.0)
    s = 2.0 ** -590

    def fam(c):
        return ce.ModelSpec(3, base.local, [ce.spec.Term("zz", [(s * (0.3 + 0.7 * c), (i, i + 1)) for i in range(2)]),
                                            ce.spec.Term("x", [(s * 0.1 * c, (i,)) for i in range(3)])])
    grid = [0.3, 0.8, 1.3]
    for k in range(len(grid) - 1):
        dc = grid[k + 1] - grid[k]
        h1 = ce.ModelSpec(3, base.local, [ce.spec.Term("zz", [(s * 0.7, (i, i + 1)) for i in range(2)]),
                                          ce.spec.Term("x", [(s * 0.1, (i,)) for i in range(3)])])
        d = sweep.affinity_defect(fam(grid[k]), fam(grid[k + 1]), dc, h1)
        worst = Fraction(0)
        for ta, tb, th in zip(fam(grid[k]).terms, fam(grid[k + 1]).terms, h1.terms):
            for (ca, _), (cb, _), (bt, _) in zip(ta.couplings, tb.couplings, th.couplings):
                e = (Fraction(complex(cb).real) - Fraction(complex(ca).real)
                     - Fraction(dc) * Fraction(complex(bt).real))
                worst = max(worst, abs(e))
        assert Fraction(d) >= worst * Fraction(_exact_term_norm("x")) / 2     # one term at least, any letter norm
        assert worst == 0 or d > 2.0 ** -1000


def test_matrix_affinity_defect_covers_subnormal_blocks():
    zero = sp.csr_matrix(np.zeros((2, 2)))
    tiny = sp.csr_matrix(np.array([[0.0, 1e-320], [1e-320, 0.0]]))
    assert sweep.matrix_affinity_defect(zero, tiny, 1.0, zero) >= 1e-320
    # dc H1 underflows: H1 entries 2^-1074, dc = 0.25; the exact defect is 2^-1076, the computed difference 0
    from fractions import Fraction
    h1 = sp.csr_matrix(np.array([[0.0, 2.0 ** -1074], [2.0 ** -1074, 0.0]]))
    assert Fraction(sweep.matrix_affinity_defect(zero, zero, 0.25, h1)) >= Fraction(1, 2 ** 1076)
    assert sweep.matrix_affinity_defect(zero, zero, 1.0, zero) == 0.0


def test_the_affinity_defect_uses_the_exact_spacing():
    """Reviewer A, round 17c (F17c-A-1): on the grid [-0.1, 1.0] the spacing 1.1000000000000000055... is not a binary64
    number; with fl(c_1 - c_0) the defect of H(c) = (c - 1.0) S^z_0 + 1e-3 S^z_1 came out as 0 and the tubes missed the
    eigenvalues of F_0 by 4e-17. The exact spacing gives the defect of the interpolant the tubes describe."""
    from fractions import Fraction
    from certify_ed.localops import LocalSpace
    from certify_ed.spec import ModelSpec

    def fam(c):
        return ModelSpec.from_static(2, LocalSpace.spin_space("1/2"), [["z", [[c - 1.0, 0], [1e-3, 1]]]])
    c0, c1 = -0.1, 1.0
    h1 = ModelSpec.from_static(2, LocalSpace.spin_space("1/2"), [["z", [[1.0, 0], [0.0, 1]]]])
    dc = Fraction(c1) - Fraction(c0)
    assert Fraction(c1 - c0) != dc
    d = sweep.affinity_defect(fam(c0), fam(c1), dc, h1)
    e = abs(Fraction(fam(c1).terms[0].couplings[0][0].real) - Fraction(fam(c0).terms[0].couplings[0][0].real) - dc)
    assert e > 0 and Fraction(d) >= e / 2          # ||S^z||_2 = 1/2
    res = sweep.certified_sweep(fam, [c0, c1], k=2)
    assert res["affinity_defects"][0] > 0 and res["exactly_affine"] is False


def test_the_block_defect_covers_the_rounding_of_the_spacing():
    """F17c-A-1 for the block family: dc = fl(dc) + err exactly, and |err| times the row-sum bound of |H1| is added."""
    from fractions import Fraction
    import numpy as np
    H1 = sp.csr_matrix(np.diag([1.0, -1.0]))
    dc = Fraction(1.0) - Fraction(-0.1)
    Ha = sp.csr_matrix(np.diag([-0.1, 0.1]))
    Hb = sp.csr_matrix(np.diag([1.0, -1.0]))
    exact = max(abs(Fraction(1.0) - Fraction(-0.1) - dc), abs(Fraction(-1.0) - Fraction(0.1) + dc))
    assert Fraction(sweep.matrix_affinity_defect(Ha, Hb, dc, H1)) >= exact
    assert sweep.matrix_affinity_defect(Ha, Hb, dc, H1) > sweep.matrix_affinity_defect(Ha, Hb, float(dc), H1) - 1e-300


def test_the_block_defect_refuses_a_block_that_is_not_hermitian():
    """Reviewer B, round 17c (F17c-2): the row-sum bound needs Hermitian blocks; the function checks it."""
    import numpy as np
    import pytest
    A = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    Z = sp.csr_matrix((2, 2))
    with pytest.raises(ValueError, match="Hermitian"):
        sweep.matrix_affinity_defect(Z, A, 1.0, Z)
