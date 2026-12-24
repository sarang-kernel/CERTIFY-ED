"""E0: validate the verifier against independent references.

(a) eigenvalue enclosures (S2): every interval, and every group with its multiplicity, against the rigorous number of
    eigenvalues it holds (ball_counts.py: LDL^H in ball arithmetic and Sylvester's law, for every matrix); and the
    float64 residual bound vs the residual computed in ball arithmetic
(b) inertia counts with backward-error bound (S3) against the same rigorous counts, dense and sparse factorizations
(b') the same for the sparse factorization of many-body blocks of dimension 924 to 3432, with their fill
(c) the two reference builders (S1) against each other and against QuSpin on random
    operator-string Hamiltonians for every supported local space
"""

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

warnings.filterwarnings("ignore")
from ball_counts import count_below, count_below_block
from harness import Run

from certify_ed.testing import LOCALS, random_spec  # noqa: E402

from certify_ed.construct import build_bitwise, build_kron, matrix_difference  # noqa: E402
from certify_ed.enclosure import OperatorAdapter, enclose  # noqa: E402
from certify_ed.inertia import inertia  # noqa: E402
from certify_ed.rigorous import arb_residual_radii  # noqa: E402
from certify_ed.spec import ModelSpec  # noqa: E402


def random_spec_letters(local, N, rng, letters, n_terms=6, max_len=3):
    """As conftest.random_spec, restricted to the given letters (QuSpin's spin-S>1/2 bases accept
    only '+', '-', 'z')."""
    adj = {"+": "-", "-": "+"}
    static = []
    for _ in range(n_terms):
        L = int(rng.integers(1, max_len + 1))
        op = "".join(rng.choice(letters, L))
        sites = [int(s) for s in rng.choice(N, L, replace=L > N)]
        c = float(rng.normal())
        if rng.random() < 0.3:
            c = complex(c, float(rng.normal()))
        static.append([op, [[c] + sites]])
        static.append(["".join(adj.get(l, l) for l in op[::-1]), [[np.conj(c)] + sites[::-1]]])
    return ModelSpec.from_static(N, local, static)


def rand_herm(n, ev, rng, cplx):
    Z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q, _ = np.linalg.qr(Z)
    A = (Q * ev) @ Q.conj().T
    return (A + A.conj().T) / 2


def spectrum(kind, n, rng):
    if kind == "generic":
        return rng.standard_normal(n)
    if kind == "degenerate":
        return np.round(rng.standard_normal(n), 1)
    if kind == "near-degenerate":
        return np.r_[0.5 + 1e-11 * rng.standard_normal(3), rng.standard_normal(n - 3)]
    return np.linspace(-1, 1, n)


KINDS = ["generic", "degenerate", "near-degenerate", "equispaced"]
NOISE = [0.0, 1e-10, 1e-7, 1e-4]


def workers():
    return int(os.environ.get("E0_WORKERS") or min(8, os.cpu_count() or 1))


def held(A, lo, hi):
    """The rigorous number of eigenvalues in [lo, hi], or None. An end that is an eigenvalue belongs to the interval, and
    its count is undecided; then the end is moved outward by one unit in the last place."""
    a = count_below(A, lo)
    a = count_below(A, np.nextafter(lo, -np.inf)) if a is None else a
    b = count_below(A, hi)
    b = count_below(A, np.nextafter(hi, np.inf)) if b is None else b
    return None if a is None or b is None else b - a


def check_a(case):
    """One matrix of part (a): the intervals, the groups and the residual bounds."""
    label, A, w, V = case
    n = A.shape[0]
    E = enclose(OperatorAdapter(A), w, V)
    hold = [held(A, *E.interval(i)) for i in range(n)]
    groups = []
    for g in E.groups:
        if g.distinct:
            lo = min(np.nextafter(E.mu[i] - E.radius[i], -np.inf) for i in g.members)
            hi = max(np.nextafter(E.mu[i] + E.radius[i], np.inf) for i in g.members)
            groups.append((g.size, held(A, lo, hi)))
    rr = arb_residual_radii(A, w, V)
    rr_lo = arb_residual_radii(A, w, V, lower=True)
    pos = rr > 0
    return {"source": label.split("-")[0], "pairs": n,
            "undecided": sum(h is None for h in hold) + sum(h is None for _, h in groups),
            "bad_interval": sum(h is not None and h < 1 for h in hold),
            "groups": len(groups), "bad_group": sum(h is not None and h < size for size, h in groups),
            # a violation: the floating-point bound lies below the rigorous lower end of the true residual
            "bad_residual": int(np.sum(E.residual.rel_bound < rr_lo)),
            "ratios": (E.residual.rel_bound[pos] / rr[pos]).tolist()}


def part_a(run, rng):
    t0 = time.time()
    mats = []
    for i in range(240):
        kind = KINDS[i % 4]
        n = int(rng.integers(4, 40))
        A = rand_herm(n, spectrum(kind, n, rng), rng, cplx=bool(i % 2))
        mats.append((f"random-{kind}", A))
    # many-body matrices from random operator-string models (small, all local spaces)
    for j in range(70):
        name, mk, N = LOCALS[j % len(LOCALS)]
        spec = random_spec(mk(), min(N, 5), rng)
        A = build_bitwise(spec).toarray()
        if A.shape[0] > 128:
            continue
        mats.append((f"spec-{name}", A))
    cases = []
    for k, (label, A) in enumerate(mats):
        w, V = la.eigh(A)
        noise = NOISE[k % 4]
        if noise:
            V = V + noise * rng.standard_normal(V.shape)
        cases.append((label, A, w, V))
    with ProcessPoolExecutor(workers()) as ex:
        res = list(ex.map(check_a, cases, chunksize=4))
    ratios = np.array([x for r in res for x in r["ratios"]])
    dims = [c[1].shape[0] for c in cases]
    by_kind = {}
    for r in res:
        by_kind[r["source"]] = by_kind.get(r["source"], 0) + 1
    tot = {k: int(sum(r[k] for r in res)) for k in ("pairs", "undecided", "bad_interval", "groups", "bad_group", "bad_residual")}
    out = {"matrices": len(res), "eigenpairs": tot["pairs"], "groups": tot["groups"], "by_source": by_kind,
           "dim_min": min(dims), "dim_max": max(dims),
           "reference": "eigenvalue counts by LDL^H in ball arithmetic (experiments/ball_counts.py)",
           "undecided_counts": tot["undecided"], "violations_interval": tot["bad_interval"],
           "violations_group_count": tot["bad_group"], "violations_residual_bound": tot["bad_residual"],
           "bound_over_arb_residual": {"min": float(ratios.min()), "median": float(np.median(ratios)),
                                       "p99": float(np.quantile(ratios, 0.99)), "max": float(ratios.max())},
           "seconds": time.time() - t0}
    run.record("a_enclosures", out)
    run.log(f"(a) {len(res)} matrices, {tot['pairs']} pairs, {tot['groups']} groups: violations {tot['bad_interval']}/"
            f"{tot['bad_group']}/{tot['bad_residual']}, undecided {tot['undecided']}; "
            f"bound/Arb median {np.median(ratios):.2f} max {ratios.max():.2f}")


def check_b(case):
    """One matrix of part (b): [(conclusive, beta, violation or None if undecided)] for each shift and method."""
    A, shifts = case
    out = []
    for s in shifts:
        exact = count_below(A, s)
        for meth, M in (("dense", A), ("sparse", sp.csr_matrix(A))):
            r = inertia(M, s, method=meth)
            if not r.conclusive:
                out.append((False, None, False))
            elif exact is not None and r.negative == exact:       # N(s - beta) <= N(s) <= N(s + beta)
                out.append((True, r.beta, False))
            else:
                lo, hi = count_below(A, s - r.beta), count_below(A, s + r.beta)
                out.append((True, r.beta, None if lo is None or hi is None else not lo <= r.negative <= hi))
    return out


def part_b(run, rng):
    t0 = time.time()
    cases = []
    for i in range(300):
        kind = KINDS[[0, 1, 3][i % 3]]
        n = int(rng.integers(5, 120))
        A = rand_herm(n, spectrum(kind, n, rng), rng, cplx=bool(i % 2))
        w = np.linalg.eigvalsh(A)
        shifts = list(rng.uniform(w.min() - 0.2, w.max() + 0.2, 3))
        shifts.append(float(w[n // 2]) + 1e-13)        # adversarial: shift on top of an eigenvalue
        cases.append((A, shifts))
    with ProcessPoolExecutor(workers()) as ex:
        flat = [x for r in ex.map(check_b, cases, chunksize=4) for x in r]
    betas = [b for c, b, _ in flat if c]
    viol, und = sum(v is True for *_, v in flat), sum(v is None for *_, v in flat)
    run.record("b_inertia", {"matrices": 300, "dim_min": min(len(c[0]) for c in cases),
                             "dim_max": max(len(c[0]) for c in cases), "checks": len(flat), "conclusive": len(betas), "violations": viol,
                             "undecided": und, "reference": "eigenvalue counts by LDL^H in ball arithmetic",
                             "beta_median": float(np.median(betas)), "beta_max": float(np.max(betas)),
                             "seconds": time.time() - t0})
    run.log(f"(b) {len(flat)} inertia checks, {len(betas)} conclusive, {viol} violations, {und} undecided")


def blocks():
    """Many-body blocks of the size range in which S3 is used: (name, sparse matrix)."""
    import certify_ed as ce

    def u1(spec, total):
        return build_bitwise(spec, ce.u1_state_set(spec, total))
    return [("Heisenberg chain N=12", u1(ce.heisenberg_chain(12), 6)),
            ("J1-J2 chain N=12, J2=0.5", u1(ce.heisenberg_chain(12, J2=0.5), 6)),
            ("spin-1 chain N=8", u1(ce.spin1_heisenberg_chain(8, D=0.3), 8)),
            ("fermion chain N=13", u1(ce.spinless_fermion_chain(13, V=1.5, boundary="periodic"), 6)),
            ("Bose-Hubbard chain N=7", u1(ce.bose_hubbard_chain(7, 3, U=2.0, boundary="periodic"), 7)),
            ("square 4x3, J2=0.3", u1(ce.heisenberg_square(4, 3, J2=0.3), 6)),
            ("Heisenberg chain N=14", u1(ce.heisenberg_chain(14), 7)),
            ("J1-J2 chain N=14, J2=0.4", u1(ce.heisenberg_chain(14, J2=0.4), 7))]


def check_block(case):
    """One block and shift: the count of S3 (sparse factorization, measured backward error) and the rigorous one."""
    name, H, s = case
    r = inertia(H, s, method="sparse")
    exact = count_below_block(H, s)
    bad = None
    if r.conclusive and exact is not None:
        bad = False
        if r.negative != exact:                                     # N(s - beta) <= N(s) <= N(s + beta)
            lo, hi = count_below_block(H, s - r.beta), count_below_block(H, s + r.beta)
            bad = None if lo is None or hi is None else not lo <= r.negative <= hi
    return {"block": name, "dim": int(H.shape[0]), "nnz": int(H.nnz), "shift": float(s), "count": r.negative,
            "reference": exact, "beta": r.beta, "fill_nnz": r.fill_nnz, "conclusive": bool(r.conclusive), "violation": bad}


def part_b_blocks(run, rng, max_dim=10 ** 9):
    t0 = time.time()
    cases = []
    for name, H in blocks():
        if H.shape[0] > max_dim:
            continue
        w = la.eigvalsh(H.toarray())
        gaps = np.flatnonzero(np.diff(w) > 1e-6)              # a completeness count is taken in a gap of the low levels
        shifts = [(w[i] + w[i + 1]) / 2 for i in gaps[[0, 4, 19]]]
        if H.shape[0] < 2000:                                   # inside the spectrum, and next to an eigenvalue
            shifts += [*rng.uniform(w[0], w[-1], 2), w[len(w) // 3] + 1e-9]
        cases += [(name, H, float(s)) for s in shifts]
    with ProcessPoolExecutor(workers()) as ex:
        rows = list(ex.map(check_block, cases))
    viol, und = sum(r["violation"] is True for r in rows), sum(r["violation"] is None for r in rows)
    betas = [r["beta"] for r in rows if r["conclusive"]]
    dims = [r["dim"] for r in rows]
    run.record("b_blocks", {"rows": rows, "blocks": len({r["block"] for r in rows}), "checks": len(rows),
                            "conclusive": len(betas), "violations": viol, "undecided": und, "dim_min": min(dims),
                            "dim_max": max(dims), "beta_max": float(np.max(betas)),
                            "reference": "block LDL^T in ball arithmetic (Haynsworth)", "seconds": time.time() - t0})
    run.log(f"(b') {len(rows)} counts on many-body blocks of dimension {min(dims)} to {max(dims)}: {len(betas)} conclusive, "
            f"{viol} violations, {und} undecided, largest beta {max(betas):.1e}")


def part_c(run, rng):
    from quspin.basis import boson_basis_1d, spin_basis_1d, spinless_fermion_basis_1d
    from quspin.operators import hamiltonian
    rows = []
    t0 = time.time()
    for name, mk, N in LOCALS:
        local = mk()
        n_ok_kron, n_ok_qs, worst_kron, worst_qs, n = 0, 0, 0.0, 0.0, 0
        for _rep in range(40):
            if local.kind == "spin" and local.spin != "1/2":
                spec = random_spec_letters(local, N, rng, ["+", "-", "z"])
            else:
                spec = random_spec(local, N, rng)
            Hb = build_bitwise(spec)
            Hk = build_kron(spec)
            dk = matrix_difference(Hk, Hb)
            if local.kind == "spin":
                pa = {"pauli": 1, "spin": 0, "pauli_pm1": -1}[local.convention]
                basis = spin_basis_1d(N, pauli=pa, S=local.spin)
            elif local.kind == "fermion":
                basis = spinless_fermion_basis_1d(N)
            else:
                basis = boson_basis_1d(N, sps=local.q)
            dtype = np.float64 if spec.is_real() else np.complex128
            Hq = hamiltonian(spec.to_quspin_static(), [], basis=basis, dtype=dtype, check_herm=False,
                             check_symm=False, check_pcon=False).tocsr()
            dq = matrix_difference(Hq, Hb)
            scale = max(1.0, dq.get("max_abs_entry", 1.0))
            worst_kron = max(worst_kron, dk["max_abs_diff"] / scale)
            worst_qs = max(worst_qs, dq["max_abs_diff"] / scale)
            n_ok_kron += dk["max_abs_diff"] <= 1e-13 * scale
            n_ok_qs += dq["max_abs_diff"] <= 1e-13 * scale
            n += 1
        rows.append({"local_space": name, "N": N, "dim": local.q ** N, "models": n,
                     "kron_agree": n_ok_kron, "quspin_agree": n_ok_qs,
                     "max_rel_diff_kron": worst_kron, "max_rel_diff_quspin": worst_qs})
        run.log(f"(c) {name:18s} N={N}: kron {n_ok_kron}/{n} (max {worst_kron:.1e}), "
                f"QuSpin {n_ok_qs}/{n} (max {worst_qs:.1e})")
    run.record("c_builders", {"rows": rows, "seconds": time.time() - t0})


def part_d(run, seed):
    """The Jordan-Wigner episode, reproduced: with the string on sites of SMALLER index (CERTIFY-ED's
    convention before commit 13d2149), random fermion models are compared with QuSpin (string on sites
    of larger index). Number-conserving strings agree in both conventions; number-changing ones need not."""
    from quspin.basis import spinless_fermion_basis_1d
    from quspin.operators import hamiltonian
    from certify_ed.localops import LocalSpace
    rng = np.random.default_rng(seed)
    N = 7
    local = LocalSpace.fermion_space("lower")
    basis = spinless_fermion_basis_1d(N)
    n_dis, n_dis_changing, n_conserving, n_conserving_agree = 0, 0, 0, 0
    for rep in range(80):
        spec = random_spec(local, N, rng)
        if rep >= 40:
            # second half: keep only the number-conserving strings (adjoint pairs stay together)
            terms = [t for t in spec.terms if t.op.count("+") == t.op.count("-")]
            if not terms:
                terms = ModelSpec.from_static(N, local, [["+-", [[0.5, 0, 1]]], ["-+", [[0.5, 0, 1]]]]).terms
            spec = ModelSpec(N, local, terms)
        changing = any(t.op.count("+") != t.op.count("-") for t in spec.terms)
        Hb = build_bitwise(spec)
        dtype = np.float64 if spec.is_real() else np.complex128
        Hq = hamiltonian(spec.to_quspin_static(), [], basis=basis, dtype=dtype, check_herm=False,
                         check_symm=False, check_pcon=False).tocsr()
        dq = matrix_difference(Hq, Hb)
        agree = dq["max_abs_diff"] <= 1e-13 * max(1.0, dq.get("max_abs_entry", 1.0))
        n_dis += not agree
        n_dis_changing += (not agree) and changing
        if not changing:
            n_conserving += 1
            n_conserving_agree += agree
    rec = {"models": 80, "disagree_with_quspin": n_dis, "disagreeing_with_number_changing_string": n_dis_changing,
           "number_conserving_models": n_conserving, "number_conserving_agree": n_conserving_agree}
    run.record("d_jw_convention_episode", rec)
    run.log(f"(d) JW string on lower sites vs QuSpin: {n_dis}/80 models disagree "
            f"({n_dis_changing} contain a number-changing string); number-conserving models agree "
            f"{n_conserving_agree}/{n_conserving}")


def main():
    with Run("e0_verifier_validation") as run:
        rng = np.random.default_rng(run.seed)
        part_c(run, rng)
        part_b(run, rng)
        part_a(run, rng)
        part_d(run, run.seed + 3)
        part_b_blocks(run, np.random.default_rng(run.seed + 4), 1000 if "quick" in sys.argv else 10 ** 9)


if __name__ == "__main__":
    main()
