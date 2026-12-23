"""E12: four practices of checking an eigenvalue result, compared on five models with random faults.

E1 shows one instance of each failure on one spin chain. Here every fault is injected at random places and sizes into
five models (spin-1/2 XXZ, frustrated spin-1/2 J1-J2, spin 1, spinless fermions, soft-core bosons), and besides the
residual and a comparison of eigenvalues a third, stronger baseline is applied: the checks a careful user can make with a
second code.

  P1  residual      max_i ||H_p x_i - l_i x_i|| / ||x_i|| <= tol * scale with the producer's own operator H_p
  P2  eigenvalues   the same solver type (ARPACK, start vector of ones, as many scripts use for reproducibility) in an
                    independent code (QuSpin) on the intended model; the eigenvalues agree to tol * scale
  P2+ checklist     QuSpin's matrix of the intended model, full diagonalization with LAPACK, and four tests at tol * scale:
                    the eigenvalues agree; the residual of the producer's vectors with QuSpin's matrix; orthonormality;
                    the block dimension
  P3  CERTIFY-ED    certify() with the accuracy target tol * scale; the result passes if no statement is FAILED,
                    INCONCLUSIVE or above the target

tol = 1e-8. Faults: none; bond (one coupling changed by a relative amount between 1e-12 and 1); scale (one operator type
multiplied by 2 or 1/2); skipped (one of the k lowest left out, the next one reported); duplicate (one pair reported
twice, one left out); swapped (vectors of two different levels exchanged); loose (vectors with an error between 1e-10 and
1e-2, Rayleigh quotients as values); start (ARPACK from the vector of ones, which misses levels of other symmetry).
The size of a fault decides whether it matters: 'effect' is the largest error of the reported eigenvalues and vectors
(eigenvalue difference and residual) against LAPACK on the intended model, and a fault with an effect below tol * scale is
counted apart, because no practice with this tolerance has to report it.
"""
import time
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla

warnings.filterwarnings("ignore")
from harness import Run

import certify_ed as ce  # noqa: E402
from certify_ed.basis import u1_state_set  # noqa: E402

TOL = 1e-8
FAULTS = ["none", "bond", "scale", "skipped", "duplicate", "swapped", "loose", "start"]


def models(rng):
    """(name, ModelSpec, conserved total, QuSpin basis); couplings drawn at random."""
    from quspin.basis import boson_basis_1d, spin_basis_1d, spinless_fermion_basis_1d
    u = rng.uniform
    return [
        ("spin-1/2 XXZ chain", ce.heisenberg_chain(12, Delta=float(u(0.2, 1.8))), 6, lambda: spin_basis_1d(12, Nup=6, pauli=0)),
        ("spin-1/2 J1-J2 chain", ce.heisenberg_chain(12, J2=float(u(0.1, 0.8))), 6, lambda: spin_basis_1d(12, Nup=6, pauli=0)),
        ("spin-1 chain", ce.spin1_heisenberg_chain(7, D=float(u(-0.5, 0.5))), 7, lambda: spin_basis_1d(7, Nup=7, S="1", pauli=0)),
        ("spinless fermion chain", ce.spinless_fermion_chain(12, V=float(u(0.5, 3)), boundary="periodic"), 5,
         lambda: spinless_fermion_basis_1d(12, Nf=5)),
        ("Bose-Hubbard chain", ce.bose_hubbard_chain(6, 3, U=float(u(1, 6)), boundary="periodic"), 6,
         lambda: boson_basis_1d(6, Nb=6, sps=4))]


def quspin_matrix(spec, basis):
    from quspin.operators import hamiltonian
    return hamiltonian(spec.to_quspin_static(), [], basis=basis, dtype=np.float64, check_herm=False, check_symm=False,
                       check_pcon=False).tocsr()


def altered(spec, rng, fault):
    """The intended model with one bond, or one type of operator, changed (Hermitian pairs change together)."""
    static = [[op, [list(c) for c in cs]] for op, cs in spec.to_quspin_static()]
    many = [i for i, (op, _) in enumerate(static) if len(op) == 2]
    i = int(rng.choice(many))
    group = [j for j in many if static[j][0] in ("+-", "-+")] if static[i][0] in ("+-", "-+") else [i]
    if fault == "scale":
        f = float(rng.choice([0.5, 2.0]))
        for j in group:
            for c in static[j][1]:
                c[0] *= f
        size = abs(f - 1)
    else:
        size = 10.0 ** rng.uniform(-12, 0)
        b = int(rng.integers(0, len(static[i][1])))
        for j in group:
            static[j][1][b][0] *= 1 + size
    return ce.ModelSpec.from_static(spec.n_sites, spec.local, static), size


def lowest_cut(w, kmin):
    k = kmin
    while k < len(w) - 1 and w[k] - w[k - 1] < 1e-6:
        k += 1
    return k


def produce(spec, st, w, V, rng, fault):
    """The producer's (operator, values, vectors, size of the fault)."""
    H = ce.build_bitwise(spec, st)
    k = lowest_cut(w, int(rng.integers(3, 7)))
    size = None
    if fault in ("bond", "scale"):
        bad, size = altered(spec, rng, fault)
        H = ce.build_bitwise(bad, st)
        w, V = la.eigh(H.toarray())
        k = lowest_cut(w, k)
        return H, w[:k], V[:, :k], size
    lam, X = w[:k].copy(), V[:, :k].copy()
    if fault == "skipped":
        sel = np.delete(np.arange(k + 1), int(rng.integers(0, k)))
        lam, X = w[sel], V[:, sel]
    elif fault == "duplicate":
        j = int(rng.integers(1, k))
        lam[j], X[:, j] = lam[j - 1], X[:, j - 1]
    elif fault == "swapped":
        top = next(j for j in range(1, len(w)) if w[j] - w[0] > 1e-6)
        k = lowest_cut(w, max(k, top + 1))
        lam, X = w[:k].copy(), V[:, :k].copy()
        X[:, [0, top]] = X[:, [top, 0]]
    elif fault == "loose":
        size = 10.0 ** rng.uniform(-10, -2)
        G = rng.standard_normal(X.shape)
        X = np.linalg.qr(X + size * G / np.linalg.norm(G, axis=0))[0]
        th, S = la.eigh(X.T @ (H @ X))
        lam, X = th, X @ S
    elif fault == "start":
        lam, X = spla.eigsh(H, k=k, which="SA", v0=np.ones(H.shape[0]), tol=1e-12)
        o = np.argsort(lam)
        lam, X = lam[o], X[:, o]
    return H, lam, X, size


def residual(H, lam, X):
    return float(np.max(np.linalg.norm(H @ X - X * lam, axis=0) / np.linalg.norm(X, axis=0)))


def case(name, spec, total, mk_basis, fault, rng):
    st = u1_state_set(spec, total)
    basis = mk_basis()
    Hq = quspin_matrix(spec, basis)
    w, V = la.eigh(ce.build_bitwise(spec, st).toarray())
    scale = max(1.0, float(np.max(np.abs(w))))
    tol = TOL * scale
    Hp, lam, X, size = produce(spec, st, w, V, rng, fault)
    k = len(lam)
    t = {}
    a = time.perf_counter()
    p1 = residual(Hp, lam, X) <= tol
    t["P1"] = time.perf_counter() - a
    a = time.perf_counter()
    wa = np.sort(spla.eigsh(Hq, k=k, which="SA", v0=np.ones(Hq.shape[0]), tol=1e-12, return_eigenvectors=False))
    p2 = bool(np.max(np.abs(wa - np.sort(lam))) <= tol)
    t["P2"] = time.perf_counter() - a
    a = time.perf_counter()
    wd = la.eigvalsh(Hq.toarray())[:k]
    dl = float(np.max(np.abs(wd - np.sort(lam))))
    res = residual(Hq, lam, X)
    orth = float(np.max(np.abs(X.T @ X - np.eye(k))))
    p2p = bool(dl <= tol and res <= tol and orth <= TOL and basis.Ns == X.shape[0])
    t["P2+"] = time.perf_counter() - a
    a = time.perf_counter()
    cert = ce.certify(ce.Claim(lam, X, operator=Hp, kind="lowest", states=st, accuracy_target=tol), spec)
    t["P3"] = time.perf_counter() - a
    bad = [s["id"] for s in cert.statements if s["status"] in ("FAILED", "INCONCLUSIVE")]
    rad = [s for s in cert.statements if s["id"] == "S2.eigenpairs"][0]["evidence"].get("max_radius")
    return {"model": name, "dim": int(basis.Ns), "k": k, "fault": fault, "size": size, "tolerance": tol,
            "effect": max(dl, res, orth), "matters": bool(max(dl, res) > tol or orth > TOL),
            "basis_order_difference": float(abs(Hq - ce.build_bitwise(spec, st)).max()),
            "pass": {"P1": bool(p1), "P2": p2, "P2+": p2p, "P3": not bad}, "P3_statements": bad, "P3_max_radius": rad,
            "seconds": t}


def main():
    import sys
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    with Run("e12_practices") as run:
        rng = np.random.default_rng(run.seed)
        rows = []
        for _rep in range(reps):
            for m in models(rng):
                for f in FAULTS:
                    rows.append(case(*m, f, rng))
        run.record("rows", rows)
        table = []
        for f in FAULTS:
            for matters in (True, False):
                sel = [r for r in rows if r["fault"] == f and r["matters"] == matters]
                if sel:
                    rec = {"fault": f, "matters": matters, "n": len(sel)}
                    rec.update({"reported_by_" + p: sum(not r["pass"][p] for r in sel) for p in ("P1", "P2", "P2+", "P3")})
                    table.append(rec)
                    run.log(f"{f:10s} {'effect > tol' if matters else 'effect <= tol'}: n={len(sel):3d}  reported by "
                            + "  ".join(f"{p} {rec['reported_by_' + p]}" for p in ("P1", "P2", "P2+", "P3")))
        run.record("table", table)
        run.record("summary", {
            "cases": len(rows), "models": sorted({r["model"] for r in rows}), "repetitions": reps, "tolerance": TOL,
            "with_effect": sum(r["matters"] for r in rows),
            "without_fault": sum(r["fault"] == "none" for r in rows),
            "false_alarms": {p: sum(not r["pass"][p] for r in rows if r["fault"] == "none") for p in ("P1", "P2", "P2+", "P3")},
            "median_seconds": {p: float(np.median([r["seconds"][p] for r in rows])) for p in ("P1", "P2", "P2+", "P3")},
            "max_basis_order_difference": max(r["basis_order_difference"] for r in rows)})
        for r in rows:
            if r["matters"] and r["pass"]["P3"] or r["fault"] == "none" and not r["pass"]["P3"]:
                run.log(f"look: {r['model']} {r['fault']} size {r['size']} effect {r['effect']:.2e} tol {r['tolerance']:.2e} "
                        f"P3 {r['P3_statements']} radius {r['P3_max_radius']} P2+ {r['pass']['P2+']}")


if __name__ == "__main__":
    main()
