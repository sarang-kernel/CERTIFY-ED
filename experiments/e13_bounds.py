"""E13: what the proved bounds add to checks made in floating point.

E12 shows that the checks of the certificate, made in floating point with the matrix of a second code (practice P2+ there), find the
same faults as the certificate. E13 asks the two questions that such checks answer with a number and no bound.

(a) How large is the error of an eigenvalue? Three error bars for the lowest eigenvalue of random models: the residual norm computed in
    floating point with the second code's matrix, the difference to the second code's eigenvalue, and the certified radius (S2). An
    error bar fails when the true error exceeds it. The true error comes from eigenvalues computed with 300 bits.
(b) Is a level degenerate? The rings of (b) have levels with momenta k and -k, which are equal by symmetry. In half of the cases one
    coupling is changed by 2^-m, 7 <= m <= 46, which splits the level by an amount that may be far below any tolerance. The practice in
    floating point calls the level degenerate when its two values from the second code differ by less than a tolerance; the
    certificate counts the eigenvalues of the declared model exactly (S8 with C-16). The couplings are dyadic numbers chosen so that every matrix
    element is a binary64 number: the stored matrix is the model, and QuSpin's matrix with 300-bit eigenvalues gives the truth.

certify_ed builds the stored matrix of (a) and contributes nothing else to the truth of (a) or (b).
"""
import functools
import sys
import time
import warnings

import flint
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla

warnings.filterwarnings("ignore")
from e12_practices import quspin_matrix  # noqa: E402
from harness import Run  # noqa: E402

import certify_ed as ce  # noqa: E402
from certify_ed.basis import u1_state_set  # noqa: E402

BITS = 300
SITES = {"spin-1/2 XXZ ring": 8, "spin-1/2 J1-J2 ring": 8, "spinless fermion ring": 8}
TOLS = (1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14, 1e-15)


def eigenvalues_300(A, near, tries=12):
    """The eigenvalues of a real symmetric matrix of binary64 numbers, in 300-bit arithmetic (FLINT's approximate QR).

    FLINT's QR can stop at a wrong value when eigenvalues coincide. The result is therefore compared with the LAPACK values `near`;
    when one differs by more than 1e-11, the rows are reordered and the computation is repeated."""
    A, near = np.asarray(A), np.sort(near)
    old = flint.ctx.prec
    flint.ctx.prec = BITS
    try:
        for t in range(tries):
            p = np.arange(len(A)) if t == 0 else np.random.default_rng(t).permutation(len(A))
            M = flint.acb_mat([[flint.acb(float(v)) for v in r] for r in A[np.ix_(p, p)]])
            try:
                w = [z.real.mid() for z in M.eig(algorithm="approx")]
            except ValueError:
                continue
            w = sorted(w, key=functools.cmp_to_key(lambda a, b: -1 if a < b else (1 if a > b else 0)))
            if max(abs(float(x) - y) for x, y in zip(w, near)) < 1e-11:
                return w
        raise RuntimeError("E13: no 300-bit eigenvalues")
    finally:
        flint.ctx.prec = old


def diff(a, b):
    old = flint.ctx.prec
    flint.ctx.prec = BITS
    try:
        return float(abs(a - (b if isinstance(b, flint.arb) else flint.arb(float(b)))).mid())
    finally:
        flint.ctx.prec = old


def small_models(rng):
    """The five families of E12 at dimensions where 300-bit eigenvalues take seconds."""
    from quspin.basis import boson_basis_1d, spin_basis_1d, spinless_fermion_basis_1d
    u = rng.uniform
    return [
        ("spin-1/2 XXZ chain", ce.heisenberg_chain(9, Delta=float(u(0.2, 1.8))), 4, lambda: spin_basis_1d(9, Nup=4, pauli=0)),
        ("spin-1/2 J1-J2 chain", ce.heisenberg_chain(9, J2=float(u(0.1, 0.8))), 4, lambda: spin_basis_1d(9, Nup=4, pauli=0)),
        ("spin-1 chain", ce.spin1_heisenberg_chain(5, D=float(u(-0.5, 0.5))), 5, lambda: spin_basis_1d(5, Nup=5, S="1", pauli=0)),
        ("spinless fermion chain", ce.spinless_fermion_chain(9, V=float(u(0.5, 3)), boundary="open"), 4,
         lambda: spinless_fermion_basis_1d(9, Nf=4)),
        ("Bose-Hubbard chain", ce.bose_hubbard_chain(4, 3, U=float(u(1, 6)), boundary="open"), 4,
         lambda: boson_basis_1d(4, Nb=4, sps=4))]


def error_bars(name, spec, total, mk, rng):
    st = u1_state_set(spec, total)
    H = ce.build_bitwise(spec, st)
    Hq = quspin_matrix(spec, mk())
    d = H.shape[0]
    truth = eigenvalues_300(H.toarray(), la.eigvalsh(H.toarray()))
    gap = diff(truth[1], truth[0])
    second = float(la.eigvalsh(Hq.toarray())[0])
    out = []
    for producer in ("LAPACK", "ARPACK, tol 0", "ARPACK, tol 1e-10", "ARPACK, tol 1e-6"):
        if producer == "LAPACK":
            w, V = la.eigh(H.toarray())
            lam, x = float(w[0]), V[:, 0]
        else:
            w, V = spla.eigsh(H, k=1, which="SA", tol=float(producer.split("tol ")[1]), v0=rng.standard_normal(d))
            lam, x = float(w[0]), V[:, 0]
        res = float(np.linalg.norm(Hq @ x - lam * x) / np.linalg.norm(x))
        cert = ce.certify(ce.Claim(np.array([lam]), x[:, None], operator=H, kind="lowest", states=st), spec)
        s2 = cert.statement("S2.eigenpairs")
        err = diff(truth[0], lam)
        out.append({"model": name, "dim": d, "producer": producer, "gap": gap, "true_error": err, "residual": res,
                    "difference": abs(second - lam), "radius": float(s2["evidence"]["max_radius"]), "S2": s2["status"]})
    return out


def ring(family, v, b0, m):
    """A ring with the dyadic coupling v; bond b0 changed by 2^-m (m None: not changed)."""
    n = SITES[family]
    e = 0.0 if m is None else 2.0 ** -m
    bonds = [(i, (i + 1) % n) for i in range(n)]
    if family == "spinless fermion ring":
        t = [1.0 + (e if i == b0 else 0.0) for i in range(n)]
        static = [["+-", [[-t[i], a, b] for i, (a, b) in enumerate(bonds)]], ["-+", [[t[i], a, b] for i, (a, b) in enumerate(bonds)]],
                  ["nn", [[v, a, b] for a, b in bonds]]]
        return ce.ModelSpec.from_static(n, ce.spinless_fermion_chain(4).local, static), 3, n
    static = [["+-", [[0.5, a, b] for a, b in bonds]], ["-+", [[0.5, a, b] for a, b in bonds]]]
    zz = [[(v if "XXZ" in family else 1.0) + (e if i == b0 else 0.0), a, b] for i, (a, b) in enumerate(bonds)]
    if "J1-J2" in family:
        nn = [(i, (i + 2) % n) for i in range(n)]
        w = v / 2
        static[0][1] += [[w / 2, a, b] for a, b in nn]
        static[1][1] += [[w / 2, a, b] for a, b in nn]
        zz += [[w, a, b] for a, b in nn]
    static.append(["zz", zz])
    return ce.ModelSpec.from_static(n, ce.heisenberg_chain(4).local, static), n // 2, n


def degenerate(family, m, rng):
    from quspin.basis import spin_basis_1d, spinless_fermion_basis_1d
    v, b0 = float(rng.integers(16, 112)) / 64.0, int(rng.integers(0, SITES[family]))
    spec, total, n = ring(family, v, b0, None)
    # the lowest doublet of the unchanged ring that is separated from its neighbours by more than 0.05
    w = la.eigvalsh(ce.build_bitwise(spec, u1_state_set(spec, total)).toarray())
    j = next((i for i in range(len(w) - 2) if w[i + 1] - w[i] < 1e-10 and w[i + 2] - w[i + 1] > 0.05
              and (i == 0 or w[i] - w[i - 1] > 0.05)), None)
    if j is None:
        return None
    spec, total, n = ring(family, v, b0, m)
    st = u1_state_set(spec, total)
    basis = spinless_fermion_basis_1d(n, Nf=total) if "fermion" in family else spin_basis_1d(n, Nup=total, pauli=0)
    H, Hq = ce.build_bitwise(spec, st), quspin_matrix(spec, basis)
    w, V = la.eigh(H.toarray())
    second = la.eigvalsh(Hq.toarray())
    truth = eigenvalues_300(Hq.toarray(), second)
    split = diff(truth[j + 1], truth[j])
    k = j + 2
    a = time.perf_counter()
    cert = ce.certify(ce.Claim(w[:k], V[:, :k], operator=H, kind="lowest", states=st), spec, ce.Options(cluster_tol=0.05, exact_recheck=True))
    sec = time.perf_counter() - a
    s8 = cert.statement("S8.degeneracy")
    # the record of this level: another pair of levels closer than cluster_tol may lie below it
    x = next((r.get("exact_bracket") for r in s8["evidence"].get("clusters", []) if sorted(r["members"]) == [j, j + 1]), None) or {}
    verdict = {True: "degenerate", False: "split"}.get(x.get("equal")) if x.get("status") == "CERTIFIED" else None
    return {"model": family, "dim": len(w), "coupling": v, "m": m, "level": j, "true_split": split, "truth": "degenerate" if split < 1e-60 else "split",
            "second_code_split": float(second[j + 1] - second[j]), "producer_split": float(w[j + 1] - w[j]),
            "certificate": verdict, "S8": s8["status"], "seconds": sec, "S8_exact": x or s8["evidence"].get("exact_bracket")}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with Run("e13_bounds") as run:
        rng = np.random.default_rng(run.seed)
        A = [r for _ in range(reps) for m in small_models(rng) for r in error_bars(*m, rng)]
        run.record("error_bars", A)
        table = []
        for p in dict.fromkeys(r["producer"] for r in A):
            sel = [r for r in A if r["producer"] == p]
            rec = {"producer": p, "n": len(sel), "median_true_error": float(np.median([r["true_error"] for r in sel]))}
            for bar in ("residual", "difference", "radius"):
                rec[bar + "_fails"] = sum(r["true_error"] > r[bar] for r in sel)
                rec[bar + "_median"] = float(np.median([r[bar] for r in sel]))
                rec[bar + "_worst_ratio"] = max(r["true_error"] / r[bar] if r[bar] else float("inf") for r in sel)
            table.append(rec)
            run.log(str(rec))
        run.record("error_bar_table", table)
        B = []
        fam = ("spin-1/2 XXZ ring", "spin-1/2 J1-J2 ring", "spinless fermion ring")
        while len(B) < 6 * reps:
            f = fam[len(B) % 3]
            m = None if (len(B) // 3) % 2 == 0 else int(rng.integers(7, 47))
            r = degenerate(f, m, rng)
            if r is not None:
                B.append(r)
                run.log(f"{len(B)} {f} m={m} true split {r['true_split']:.2e} certificate {r['certificate']} ({r['seconds']:.1f} s)")
        run.record("degeneracy", B)
        summ = {"n": len(B), "degenerate": sum(r["truth"] == "degenerate" for r in B), "split": sum(r["truth"] == "split" for r in B),
                "smallest_split": min(r["true_split"] for r in B if r["truth"] == "split"),
                "certificate_right": sum(r["certificate"] == r["truth"] for r in B),
                "certificate_wrong": sum(r["certificate"] not in (None, r["truth"]) for r in B),
                "certificate_undecided": sum(r["certificate"] is None for r in B),
                "median_seconds": float(np.median([r["seconds"] for r in B])), "tolerances": []}
        for t in TOLS:
            v = [("degenerate" if r["second_code_split"] < t else "split", r["truth"]) for r in B]
            summ["tolerances"].append({"tolerance": t, "right": sum(a == b for a, b in v),
                                       "split_called_degenerate": sum(a == "degenerate" and b == "split" for a, b in v),
                                       "degenerate_called_split": sum(a == "split" and b == "degenerate" for a, b in v)})
        run.record("degeneracy_summary", summ)
        run.log(str(summ))


if __name__ == "__main__":
    main()
