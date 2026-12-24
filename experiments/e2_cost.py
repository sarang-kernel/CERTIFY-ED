"""E2: cost of certification relative to the solve it certifies (time and peak memory).

Each child is memory-capped (MEM_CAP_BYTES): RLIMIT_AS on POSIX, a job object on Windows (experiments/portable.py);
the mechanism is recorded per data point as memory_cap.

Each data point runs two fresh processes:
  producer  : QuSpin builds the basis and H and computes the lowest eigenpairs (eigsh);
              the result is written to an .npz file
  certifier : loads the result and runs certify() (S1-S4); reports per-statement times
              and peak resident memory
Up to dimension FULL_DIAG_MAX a third process computes all eigenvalues of the same block with LAPACK (scipy.linalg.eigvalsh,
no vectors), the alternative that needs no certificate, under the same thread count and a memory cap of its own.
One more point, the chain N = 18 (dimension 48,620), is certified for S1 to S3 with a larger memory cap and no time limit
of note, to show where completeness ends when memory is available.
"""

import json
import os
import subprocess
import sys
import time

import portable
from harness import Run, ROOT

PRODUCER = r'''
import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp
from quspin.basis import spin_basis_1d, spin_basis_general
from quspin.operators import hamiltonian
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import portable
_CAP = (portable.cap_memory(int(os.environ["CERTIFY_ED_MEM_CAP"])) if os.environ.get("CERTIFY_ED_MEM_CAP")
        else "RLIMIT_AS (preexec_fn)")
import certify_ed as ce
cfg = json.loads(sys.argv[1])
t0 = time.time()
if cfg["model"] == "chain":
    spec = ce.heisenberg_chain(cfg["N"], J2=cfg.get("J2", 0.0))
    kw = dict(Nup=cfg["N"] // 2, pauli=0)
    if cfg["block"] == "k0":
        kw["kblock"] = 0
    basis = spin_basis_1d(cfg["N"], **kw)
else:
    spec = ce.heisenberg_square(cfg["Lx"], cfg["Ly"], J2=cfg.get("J2", 0.0))
    basis = spin_basis_general(cfg["Lx"] * cfg["Ly"], Nup=cfg["Lx"] * cfg["Ly"] // 2, pauli=0)
static = spec.to_quspin_static()
dtype = np.float64
H = hamiltonian(static, [], basis=basis, dtype=dtype, check_herm=False, check_symm=False, check_pcon=False)
t_build = time.time() - t0
t1 = time.time()
# SciPy draws the ARPACK start vector from OS entropy unless v0 is given; seed it for reproducibility
v0 = np.random.default_rng(cfg["seed"]).standard_normal(basis.Ns)
w, V = H.eigsh(k=cfg["k"], which="SA", tol=0, v0=v0)
t_solve = time.time() - t1
order = np.argsort(w); w, V = w[order], V[:, order]
Hc = H.tocsr()
out = {"t_build": t_build, "t_solve": t_solve, "dim": int(basis.Ns), "nnz": int(Hc.nnz),
       "maxrss_mb": portable.peak_rss_mb(), "memory_cap": _CAP}
d = dict(H_data=Hc.data, H_indices=Hc.indices, H_indptr=Hc.indptr, H_shape=np.array(Hc.shape), w=w, V=V,
         static=json.dumps(static), states=np.asarray(basis.states, dtype=np.int64))
if cfg["block"] == "k0":
    P = sp.csr_matrix(basis.get_proj(np.float64))
    d.update(P_data=P.data, P_indices=P.indices, P_indptr=P.indptr, P_shape=np.array(P.shape))
np.savez(cfg["npz"], **d)
print("RESULT" + json.dumps(out))
'''.replace("ROOT", repr(ROOT))

CERTIFIER = r'''
import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import portable
_CAP = (portable.cap_memory(int(os.environ["CERTIFY_ED_MEM_CAP"])) if os.environ.get("CERTIFY_ED_MEM_CAP")
        else "RLIMIT_AS (preexec_fn)")
import certify_ed as ce
from certify_ed.construct import StateSet
cfg = json.loads(sys.argv[1])
z = np.load(cfg["npz"])
H = sp.csr_matrix((z["H_data"], z["H_indices"], z["H_indptr"]), shape=tuple(z["H_shape"]))
w, V = z["w"], z["V"]
if cfg["model"] == "chain":
    spec = ce.heisenberg_chain(cfg["N"], J2=cfg.get("J2", 0.0))
else:
    spec = ce.heisenberg_square(cfg["Lx"], cfg["Ly"], J2=cfg.get("J2", 0.0))
k = 4
while k < len(w) and w[k] - w[k - 1] < 1e-6:
    k += 1
k = min(k, len(w) - 1)
kw = {}
if cfg["block"] == "k0":
    kw["sector_isometry"] = sp.csr_matrix((z["P_data"], z["P_indices"], z["P_indptr"]), shape=tuple(z["P_shape"]))
else:
    kw["states"] = StateSet(np.sort(z["states"]), "descending", "U(1)")
claim = ce.Claim(w[:k], V[:, :k], operator=H, kind="lowest", **kw)
only = {"only": tuple(cfg["only"]), "narrowing_reason": "E2: reach of S3"} if cfg.get("only") else {}
opts = ce.Options(inertia_max_dim=cfg.get("inertia_max_dim", 10**7), inertia_method="sparse", **only)
t0 = time.time()
cert = ce.certify(claim, spec, opts)
tot = time.time() - t0
st = {s["id"]: {"status": s["status"], "seconds": s["seconds"], "summary": s["summary"][:200]} for s in cert.statements}
s3 = [s for s in cert.statements if s["id"] == "S3.completeness"][0]["evidence"]
fill = [c.get("fill_nnz") for c in s3.get("counts", [])]
out = {"total": tot, "statements": st, "k_claimed": int(k), "fill_nnz": fill,
       "gap_lower_bound": s3.get("gap_lower_bound"), "true_gap_estimate": float(w[k] - w[k - 1]) if k < len(w) else None,
       "max_radius": float(cert.arrays["radius"].max()),
       "maxrss_mb": portable.peak_rss_mb(), "memory_cap": _CAP}
print("RESULT" + json.dumps(out))
'''.replace("ROOT", repr(ROOT))


FULL = r'''
import sys, json, time, os
import numpy as np, scipy.sparse as sp, scipy.linalg as la
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import portable
cfg = json.loads(sys.argv[1])
z = np.load(cfg["npz"])
H = sp.csr_matrix((z["H_data"], z["H_indices"], z["H_indptr"]), shape=tuple(z["H_shape"])).toarray(order="F")
t0 = time.time()
w = la.eigvalsh(H, overwrite_a=True, check_finite=False)
print("RESULT" + json.dumps({"seconds": time.time() - t0, "maxrss_mb": portable.peak_rss_mb(),
                             "max_difference_to_claim": float(np.max(np.abs(w[:len(z["w"])] - np.sort(z["w"]))))}))
'''.replace("ROOT", repr(ROOT))

FULL_DIAG_MAX = 13000
LARGE_CAP_BYTES = 64 * 2 ** 30
MEM_CAP_BYTES = int(4.5 * 2 ** 30)   # each child process is capped; exceeding it raises MemoryError
THREADS = "1"                         # single-threaded BLAS for producer and certifier alike


# the longest certificate of a point under the default cap takes 1000 to 1700 s on the evidence host, by its load (4x4, J2 = 0.5); before 3.5.0
# the limit was 900 s, and that point ended without S3
CERT_TIMEOUT = 7200


def run_child(code, cfg, timeout, cap=MEM_CAP_BYTES):
    t = time.time()
    env = dict(os.environ, OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
               NUMBA_NUM_THREADS=THREADS)
    pre = portable.posix_preexec(cap)     # POSIX: RLIMIT_AS before exec, as before
    if pre is None:                                  # Windows: the child caps itself (job object)
        env["CERTIFY_ED_MEM_CAP"] = str(cap)
    try:
        p = subprocess.run([sys.executable, "-c", code, json.dumps(cfg)], capture_output=True, text=True,
                           timeout=timeout, env=env, preexec_fn=pre)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout}s"}, time.time() - t
    for line in p.stdout.splitlines():
        if line.startswith("RESULT"):
            return json.loads(line[6:]), time.time() - t
    return {"error": (p.stderr or p.stdout)[-600:]}, time.time() - t


def main():
    points = [dict(model="chain", block="u1", N=N) for N in (12, 14, 16, 18)] + \
             [dict(model="chain", block="k0", N=N) for N in (16, 18, 20, 22, 24)] + \
             [dict(model="square", block="u1", Lx=4, Ly=4), dict(model="square", block="u1", Lx=4, Ly=4, J2=0.5)] + \
             ([dict(model="chain", block="u1", N=18, large=True)] if "--large" in sys.argv else [])
    with Run("e2_cost") as run:
        run.record("settings", {"threads": int(THREADS), "memory_cap_GiB": MEM_CAP_BYTES / 2 ** 30,
                                "producer_timeout_s": 1800, "certifier_timeout_s": CERT_TIMEOUT})
        rows = []
        for i, pt in enumerate(points):
            cfg = dict(pt, k=8, seed=run.seed + i, npz=os.path.join(run.dir, f"point{i}.npz"))
            label = (f"{pt['model']} N={pt.get('N', pt.get('Lx', 0) * pt.get('Ly', 0))} "
                     f"{pt['block']} J2={pt.get('J2', 0.0)}")
            prod, tp = run_child(PRODUCER, cfg, 1800)
            if "error" in prod:
                run.log(f"{label}: producer failed: {prod['error'][-200:]}")
                rows.append(dict(label=label, cfg=pt, producer=prod))
                continue
            if pt.get("large"):
                cert, tc = run_child(CERTIFIER, dict(cfg, only=["S1", "S2", "S3"]), 6 * 3600, cap=LARGE_CAP_BYTES)
                rows.append(dict(label=label + " (64 GiB)", cfg=pt, producer=prod, certifier=cert, memory_cap_GiB=64))
                run.record("rows", rows)
                run.log(f"{label} with a cap of 64 GiB: "
                        + (cert["error"][-200:] if "error" in cert else f"S3 {cert['statements']['S3.completeness']['status']} in "
                           f"{cert['statements']['S3.completeness']['seconds']:.0f}s, mem {cert['maxrss_mb']:.0f}MB"))
                continue
            cert, tc = run_child(CERTIFIER, cfg, CERT_TIMEOUT)
            rec = dict(label=label, cfg=pt, producer=prod, certifier=cert)
            s3_status = cert.get("statements", {}).get("S3.completeness", {}).get("status")
            if "error" in cert or s3_status == "NOT_CHECKED":
                # completeness (S3) did not fit in memory: measure S1+S2 alone (time and peak memory)
                cfg2 = dict(cfg, inertia_max_dim=0)
                cert2, _ = run_child(CERTIFIER, cfg2, CERT_TIMEOUT)
                rec["certifier_without_S3"] = cert2
                why = cert["error"][-120:] if "error" in cert else cert["statements"]["S3.completeness"]["summary"][:160]
                run.log(f"{label}: S3 not completed ({why}); without S3: "
                        f"{cert2.get('total', float('nan')):.1f}s, mem {cert2.get('maxrss_mb', float('nan')):.0f}MB")
            if prod["dim"] <= FULL_DIAG_MAX:
                rec["full_diagonalization"], _ = run_child(FULL, cfg, 3600)
                run.log(f"{label}: all eigenvalues with LAPACK: {rec['full_diagonalization']}")
            rows.append(rec)
            run.record("rows", rows)
            if "error" in cert:
                run.log(f"{label}: dim {prod['dim']} solve {prod['t_solve']:.1f}s; certifier failed: {cert['error'][-300:]}")
            else:
                s = cert["statements"]
                run.log(f"{label}: dim {prod['dim']:>7d} build {prod['t_build']:.1f}s solve {prod['t_solve']:.1f}s "
                        f"| certify {cert['total']:.1f}s (S1 {s['S1.model_fidelity']['seconds']:.1f}, "
                        f"S2 {s['S2.eigenpairs']['seconds']:.1f}, S3 {s['S3.completeness']['seconds']:.1f}) "
                        f"S3={s['S3.completeness']['status']} mem {cert['maxrss_mb']:.0f}MB vs {prod['maxrss_mb']:.0f}MB")
            try:
                os.remove(cfg["npz"])
            except OSError:
                pass
        run.record("rows", rows)


if __name__ == "__main__":
    main()
