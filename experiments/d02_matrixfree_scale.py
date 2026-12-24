"""D-02 scale run: S2 radii for a claim whose matrix is never stored, d = 2^20 .. 2^24.

Model: Heisenberg chain of N = 16, 20, 22, 24 sites (periodic, J = 1), full Hilbert space d = 2^N.

--vector eigsh (default): the claim is the output of another code. ARPACK (scipy
eigsh, k = 1, which = 'SA', tol = 1e-10, a random start vector) runs on QuSpin's matrix-free product
(spin_basis_general.inplace_Op, the operator list of the model applied term by term), and its eigenvalue and vector are certified as they
are; S1 compares QuSpin's product with the declared operator on three random vectors, S2 is formed with the declared one.
--producer own uses CERTIFY-ED's own matrix-free operator in ARPACK (no producer operator to compare).
--vector magnon: the k = pi
one-magnon state x_j = (-1)^j / sqrt(N) on the basis state with the spin at site j flipped from the fully polarised
state (an exact eigenvector with eigenvalue J (N/4 - 2)); mu is set to the exact value. The vector is written to a
float64 .npy file and passed to certify() as a memmap (A-06), so that neither the matrix nor a second copy of the
vector is held in memory. Options(matrix_free=True, only=("S1", "S2")). Each point runs in a fresh process; the
script records S1/S2 status and seconds, the certified radius, the adapter's rounding width W and norm bound,
one matvec's time, and the peak RSS.

Usage: python experiments/d02_matrixfree_scale.py [--max-N 24] [--vector eigsh|magnon] [--out rows.json]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

from harness import Run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import portable
import certify_ed as ce
from certify_ed.matrixfree import MatrixFreeOperator
from certify_ed.enclosure import OperatorAdapter
cfg = json.loads(sys.argv[1])
N = cfg["N"]
spec = ce.heisenberg_chain(N)
n = 2 ** N
t0 = time.time()
# site 0 is the most significant bit; state order descending: index = n - 1 - state. Fully polarised "up" = all
# digits q-1 = 1 -> state n - 1 (index 0); flipping site j clears bit N-1-j.
path = cfg["vec"]
op = MatrixFreeOperator(spec)
solver = None
if cfg["vector"] == "eigsh":
    import scipy.sparse.linalg as spla
    calls = [0]
    if cfg["producer"] == "quspin":
        from quspin.basis import spin_basis_general
        basis = spin_basis_general(N, pauli=0)
        ops = [(o, list(c[1:]), c[0]) for o, cs in spec.to_quspin_static() for c in cs]
        def apply(v):
            y = np.zeros(n)
            basis.inplace_Op(v, ops, np.float64, v_out=y)
            return y
    else:
        apply = op.matvec
    def mv(v):
        calls[0] += 1
        return apply(np.asarray(v, dtype=np.float64).ravel())
    A = spla.LinearOperator((n, n), matvec=mv, dtype=np.float64)
    v0 = np.random.default_rng(12345).standard_normal(n)
    w, U = spla.eigsh(A, k=1, which="SA", tol=1e-10, v0=v0, ncv=20)
    solver = {"name": "scipy.sparse.linalg.eigsh", "producer": cfg["producer"], "tol": 1e-10, "ncv": 20, "matvecs": calls[0], "seconds": time.time() - t0}
    mu = float(w[0])
x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(n, 1))
if solver:
    x[:] = U
    del U, v0
else:
    x[:] = 0.0
    up = n - 1
    for j in range(N):
        s = up & ~(1 << (N - 1 - j))
        idx = (n - 1 - s) if spec.state_order == "descending" else s
        x[idx, 0] = (-1.0) ** j / np.sqrt(N)
    mu = float(N) / 4.0 - 2.0
x.flush(); del x
t_vec = time.time() - t0
X = np.load(path, mmap_mode="r")
t1 = time.time()
y = op.matvec(np.asarray(X[:, 0]))
t_matvec = time.time() - t1
ad = OperatorAdapter(op)
t_adapter = time.time() - t1 - t_matvec
del y
claim = ce.Claim(np.array([mu]), X, kind="subset", operator=A if solver and cfg["producer"] == "quspin" else None)
opts = ce.Options(matrix_free=True, only=("S1", "S2"), narrowing_reason="D-02 scale run: S1-S2 only",
                  block_mb=256.0)
t2 = time.time()
cert = ce.certify(claim, spec, opts)
t_cert = time.time() - t2
st = {s["id"]: {"status": s["status"], "seconds": s["seconds"], "summary": s["summary"][:300],
                "reason_code": s.get("reason_code")} for s in cert.statements}
out = {"N": N, "dim": n, "vector": cfg["vector"], "S1_evidence": cert.statement("S1.model_fidelity")["evidence"].get("probe"), "solver": solver, "mu": mu, "t_vector": t_vec, "t_matvec": t_matvec, "t_adapter_norm": t_adapter,
       "t_certify": t_cert, "statements": st, "radius": float(cert.arrays["radius"][0]),
       "W": int(op.W), "terms_per_row": int(op.terms_per_row), "width_used": int(ad.width),
       "norm_bound_spec": float(op.norm_bound()), "norm_upper_adapter": float(ad.norm_upper()),
       "maxrss_mb": portable.peak_rss_mb()}
print("RESULT" + json.dumps(out))
'''.replace("ROOT", repr(ROOT.replace("\\", "/")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-N", type=int, default=24)
    ap.add_argument("--min-N", type=int, default=16)
    ap.add_argument("--vector", choices=("eigsh", "magnon"), default="eigsh")
    ap.add_argument("--producer", choices=("quspin", "own"), default="quspin")
    ap.add_argument("--out", help="also write the rows to this JSON file")
    args = ap.parse_args()
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with Run("e11_matrixfree_solver") as run:
        measure(args, run)


def measure(args, run):
    rows = []
    sizes = [N for N in (16, 20, 22, 24) if args.min_N <= N <= args.max_N]
    if not sizes:
        raise SystemExit("the sizes are 16, 20, 22 and 24; none lies between --min-N and --max-N")
    env = dict(os.environ)
    env.pop("PYTHONSAFEPATH", None)
    env["PYTHONPATH"] = ROOT
    for N in sizes:
        with tempfile.TemporaryDirectory() as d:
            cfg = {"N": N, "vector": args.vector, "producer": args.producer, "vec": os.path.join(d, f"magnon_{N}.npy").replace("\\", "/")}
            t = time.time()
            p = subprocess.run([sys.executable, "-c", CHILD, json.dumps(cfg)], capture_output=True, text=True, env=env)
            wall = time.time() - t
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
            if line:
                res = json.loads(line[0][6:])
                res["wall"] = wall
                run.log(f"N={N} d=2^{N} S2={res['statements']['S2.eigenpairs']['status']} radius {res['radius']:.3e} "
                      f"matvec {res['t_matvec']:.1f}s certify {res['t_certify']:.1f}s (S2 {res['statements']['S2.eigenpairs']['seconds']:.1f}s) "
                      f"W={res['W']} width={res['width_used']} norm {res['norm_upper_adapter']:.4g} mem {res['maxrss_mb']:.0f}MB")
            else:
                res = {"N": N, "error": (p.stderr or p.stdout)[-1200:], "wall": wall}
                run.log(f"N={N}: error {res['error'][-400:]}")
            rows.append(res)
            run.record("rows", rows)
            if args.out:
                with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
                    json.dump({"rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
