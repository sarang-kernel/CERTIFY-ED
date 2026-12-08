"""G-10: benchmark page. Tightness and cost of the certify-ed enclosures against Arb (python-flint) and mpmath on the
E3 points, generated per release (packaging/RELEASE_CHECKLIST.md, step 3).

    python experiments/g10_benchmarks.py [--md docs/results/BENCHMARKS.md] [--quick] [--arb-eig-max-dim 256]
                                         [--mp-eig-max-dim 70] [--out DIR]

The points are the models of E3 (experiments/e3_tightness.py, parts (b) and (c)) at N = 12: the Heisenberg chain with
J2 = 0.2 in the Sz = 0 block, the transverse-field Ising chain with h = 1 in the full space and the spinless fermion
t-V chain with V = 1.5 at half filling; and the same models at N = 8, where the dense eigenvalue routines of Arb and
mpmath finish in seconds. Each point claims its k = 6 lowest eigenpairs from scipy's dense eigh (k is raised to the
end of a degenerate level). For every point the script measures, in this process and single runs:

  certify-ed   the Theorem 1 radii of enclosure.enclose (`existence_radius`, binary64 with outward rounding; the
               standard model of floating-point arithmetic is a hypothesis, checked by the run-time probe), its
               reported radii (`radius`: the Theorem 1 radius of an isolated pair, the cluster radius of Theorems 2
               and 2' for a member of a degenerate cluster) and the wall time; then the full certify() call (S1 to S4
               and S8 of the default preset) with its statuses and time;
  Arb          the same radii ||A x - mu x|| / ||x|| in ball arithmetic at 128 bits (rigorous.arb_residual_radii: no
               floating-point hypothesis), upper and lower ends; and, up to --arb-eig-max-dim, rigorous enclosures of
               every eigenvalue of the dense matrix (rigorous.arb_eigenvalues, acb_mat.eig with clusters);
  mpmath       the radii at 50 decimal digits (not rigorous: the roundings at 50 digits are not bounded), and, up to
               --mp-eig-max-dim, the eigenvalues of the dense matrix at 50 digits (mp.eigsy, not rigorous), used with
               the Arb midpoints as the reference for the actual error of the claimed eigenvalues.

The tightness column is the ratio of the certify-ed Theorem 1 radius to Arb's ball for the same quantity (how much the
binary64 error terms add); the actual error shows how far the radius is from the true distance. VERSOFT (verifyeig)
and INTLAB need MATLAB, which is not available on the release machines, so they are not compared; the page says so.
"""
import argparse
import json
import os
import statistics
import sys
import time
import warnings

import numpy as np
import scipy.linalg as la

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import certify_ed as ce  # noqa: E402
from certify_ed.basis import magnetization_state_set  # noqa: E402
from certify_ed.enclosure import OperatorAdapter, enclose  # noqa: E402

K = 6
ABBR = {"CERTIFIED": "C", "FAILED": "F", "INCONCLUSIVE": "I", "NOT_CHECKED": "N", "CORROBORATED": "R"}
MATLAB_NOTE = ("VERSOFT (verifyeig) and INTLAB are MATLAB toolboxes; MATLAB is not available on the release "
               "machines, so they are not part of this comparison.")


def points(sizes=(8, 12)):
    """(label, spec, state set) of the benchmark points: the three E3 models at each size."""
    out = []
    for n in sizes:
        sp_h = ce.heisenberg_chain(n, J2=0.2)
        out.append((f"Heisenberg J2=0.2 N={n} Sz=0", sp_h, magnetization_state_set(sp_h, 0)))
        sp_t = ce.tfim_chain(n, h=1.0)
        out.append((f"TFIM h=1 N={n}", sp_t, ce.full_state_set(sp_t)))
        sp_f = ce.spinless_fermion_chain(n, V=1.5, boundary="periodic")
        out.append((f"t-V V=1.5 N={n} nf={n // 2}", sp_f, ce.u1_state_set(sp_f, n // 2)))
    return out


def _timed(f, *a, **kw):
    t = time.perf_counter()
    r = f(*a, **kw)
    return r, time.perf_counter() - t


def mp_residual_radii(H, mu, X, dps=50):
    """||H x - mu x|| / ||x|| per column at `dps` decimal digits (mpmath; not rigorous)."""
    import mpmath as mp
    import scipy.sparse as sp
    A = sp.csr_matrix(H)
    out = []
    with mp.workdps(dps):
        for j in range(X.shape[1]):
            x = [mp.mpf(float(v)) for v in X[:, j]]
            m = mp.mpf(float(mu[j]))
            s2 = mp.mpf(0)
            for i in range(A.shape[0]):
                lo, hi = A.indptr[i], A.indptr[i + 1]
                acc = mp.fsum(mp.mpf(float(a)) * x[c] for a, c in zip(A.data[lo:hi], A.indices[lo:hi])) - m * x[i]
                s2 += acc * acc
            out.append(float(mp.sqrt(s2) / mp.sqrt(mp.fsum(v * v for v in x))))
    return np.array(out)


def mp_eigenvalues(H, dps=50):
    """Eigenvalues of the dense matrix at `dps` digits (mpmath eigsy; not rigorous), as floats, ascending."""
    import mpmath as mp
    M = H.toarray() if hasattr(H, "toarray") else np.asarray(H)
    with mp.workdps(dps):
        E, _ = mp.eigsy(mp.matrix(M.tolist()))
        return np.array(sorted(float(e) for e in E))


def measure_point(label, spec, states, k=K, arb_eig_max_dim=70, mp_eig_max_dim=70, with_mp=True):
    from certify_ed.rigorous import arb_eigenvalues, arb_residual_radii
    H = ce.build_bitwise(spec, states)
    d = H.shape[0]
    w, V = la.eigh(H.toarray())
    while k < d and w[k] - w[k - 1] < 1e-8:
        k += 1
    mu, X = w[:k], V[:, :k]
    row = {"point": label, "dim": int(d), "nnz": int(H.nnz), "k": int(k)}
    E, t = _timed(enclose, OperatorAdapter(H), mu, X)
    row["ce_radius"] = [float(r) for r in E.radius]                       # reported: cluster radius for members
    row["ce_existence_radius"] = [float(r) for r in E.existence_radius]   # Theorem 1, what Arb's ball encloses
    gaps = np.diff(w)
    row["cluster_members"] = int(sum(1 for i in range(k) if (i > 0 and gaps[i - 1] < 1e-8)
                                     or (i + 1 < d and gaps[i] < 1e-8)))
    row["ce_seconds"] = t
    c, t = _timed(ce.certify, ce.Claim(mu, X, operator=H, kind="lowest", states=states), spec,
                  ce.Options(inertia_method="sparse"))
    row["certify_seconds"] = t
    row["statuses"] = {s["id"]: s["status"] for s in c.statements}
    up, t = _timed(arb_residual_radii, H, mu, X)
    row["arb_residual_upper"] = [float(r) for r in up]
    row["arb_residual_seconds"] = t
    row["arb_residual_lower"] = [float(r) for r in arb_residual_radii(H, mu, X, lower=True)]
    if with_mp:
        r, t = _timed(mp_residual_radii, H, mu, X)
        row["mp_residual"] = [float(x) for x in r]
        row["mp_residual_seconds"] = t
    row["largest_multiplicity"] = _largest_multiplicity(w)
    row["arb_eig_run"] = bool(d <= arb_eig_max_dim)
    row["mp_eig_run"] = bool(with_mp and d <= mp_eig_max_dim)
    ref, enc = None, None
    if row["arb_eig_run"]:
        t0 = time.perf_counter()
        try:
            enc = arb_eigenvalues(H)[:k]
        except ArithmeticError:
            enc = None                      # acb_mat.eig did not isolate the eigenvalues up to 1024 bits
        row["arb_eig_seconds"] = time.perf_counter() - t0
        row["arb_eig_isolated"] = enc is not None
        if enc is not None:
            row["arb_eig_halfwidth"] = [(hi - lo) / 2 for lo, hi in enc]
            row["arb_eig_contains_claim_within_ce_radius"] = all(
                lo - rr <= m <= hi + rr for (lo, hi), m, rr in zip(enc, mu, E.radius))
            ref = np.array([(lo + hi) / 2 for lo, hi in enc])
    if row["mp_eig_run"]:
        ev, t = _timed(mp_eigenvalues, H)
        row["mp_eig_seconds"] = t
        mref = ev[:k]
        row["mp_eig_minus_arb_mid"] = None if ref is None else float(np.max(np.abs(mref - ref)))
        ref = mref if ref is None else ref
    if ref is not None:
        row["actual_error"] = [float(abs(a - b)) for a, b in zip(mu, ref)]
        row["actual_error_reference"] = "arb" if enc is not None else "mpmath"
        if enc is not None:                 # the distance to the Arb ball's midpoint is known to its half-width
            row["actual_error_lower"] = [max(0.0, e - h) for e, h in zip(row["actual_error"], row["arb_eig_halfwidth"])]
            row["actual_error_upper"] = [e + h for e, h in zip(row["actual_error"], row["arb_eig_halfwidth"])]
    return row


def _largest_multiplicity(w, tol=1e-8):
    """Size of the largest cluster of the sorted spectrum w whose consecutive gaps are below tol."""
    best = run = 1
    for a, b in zip(w[:-1], w[1:]):
        run = run + 1 if b - a < tol else 1
        best = max(best, run)
    return int(best)


def summary(row):
    """The numbers of one table row: max radius, ratio to Arb, actual error, times."""
    ce_r, arb_r = np.array(row["ce_existence_radius"]), np.array(row["arb_residual_upper"])
    out = {"ce_max": float(ce_r.max()), "reported_max": float(max(row["ce_radius"])), "arb_max": float(arb_r.max()),
           "ratio_max": float(np.max(ce_r / arb_r)), "ratio_median": float(statistics.median(ce_r / arb_r)),
           "mp_max": float(max(row["mp_residual"])) if "mp_residual" in row else None,
           "arb_eig_max": float(max(row["arb_eig_halfwidth"])) if "arb_eig_halfwidth" in row else None,
           "err_max": float(max(row["actual_error"])) if "actual_error" in row else None,
           "err_lower": float(max(row["actual_error_lower"])) if "actual_error_lower" in row else None,
           "err_upper": float(max(row["actual_error_upper"])) if "actual_error_upper" in row else None}
    return out


def _arb_eig_cell(row, s):
    if row.get("arb_eig_run") is False:
        return "not run"
    if row.get("arb_eig_isolated") is False:
        return "not isolated"
    return _f(s["arb_eig_max"])


def _error_cell(row, s):
    if s["err_lower"] is not None:
        return f"[{_f(s['err_lower'])}, {_f(s['err_upper'])}]"
    if s["err_max"] is not None:
        return f"{_f(s['err_max'])} (mpmath)"
    return "no reference"


def _seconds_cell(row, key, ran):
    return "not run" if row.get(ran) is False else _f(row.get(key), ".2f")


def _f(x, fmt=".2e"):
    return "" if x is None else format(x, fmt)


def markdown(rows, meta):
    amax, mmax = meta.get("arb_eig_max_dim", 70), meta.get("mp_eig_max_dim", 70)
    pkg = (f"package hash, kind {meta['hash_kind']}: {meta['source_hash']}" if meta.get("hash_kind")
           and meta.get("source_hash") not in (None, "unknown") else "package hash not known")
    lines = ["# Benchmarks: certify-ed enclosures against Arb and mpmath (roadmap G-10)", "",
             f"Generated by `experiments/g10_benchmarks.py` for certify-ed {meta['certify_ed']} "
             f"({pkg}; environment capture {meta['capture_sha256'][:16]}) on "
             f"{meta['cpu']} with Python {meta['python']}, NumPy {meta['numpy']}, SciPy {meta['scipy']}, "
             f"python-flint {meta['python_flint']} (FLINT {meta['flint_c_library']}) and mpmath {meta['mpmath']}. "
             "Single runs in one process; the times depend on the machine and are given for orientation."
             + (f" The numbers of this page, with every radius, are in `{meta['record']}`." if meta.get("record")
                else ""), "",
             "Each point claims its k lowest eigenpairs from a dense eigh (k raised to the end of a degenerate level; "
             "the column \"cluster members\" counts the claimed pairs in a degenerate level). The radii compared are "
             "the Theorem 1 radii "
             "||A x - mu x|| / ||x||: certify-ed computes them in binary64 with outward rounding (enclosure.enclose; "
             "the standard model of floating-point arithmetic is a hypothesis, checked by the run-time probe), Arb in "
             "ball arithmetic at 128 bits (an enclosure with no floating-point hypothesis), mpmath at 50 digits "
             "(accurate, with no bound on its own rounding). "
             "certify-ed's Theorem 1 radius is enclose().existence_radius; the radius it reports (enclose().radius) "
             "is that radius for an isolated pair and the cluster radius of Theorems 2 and 2' for a member of a "
             "degenerate cluster, a different quantity, shown in its own column. The ratio is certify-ed's Theorem 1 "
             "radius over Arb's upper end (largest and median over the k pairs). The Arb "
             "eigenvalue column is the largest half-width of Arb's enclosures of the k lowest eigenvalues of the "
             "dense matrix (acb_mat.eig with multiple=True, at 128 bits, retried at 256, 512 and 1024 bits), rounded "
             "outward to binary64 by rigorous.arb_eigenvalues (so a half-width is at least about one unit in the last "
             "place of the eigenvalue, not the width of the 128-bit ball), run up "
             f"to dimension {amax}. \"not isolated\" means that acb_mat.eig gave no enclosure even at 1024 bits: "
             "it has to separate the clusters of equal eigenvalues of the whole dense spectrum, and the column "
             "\"largest multiplicity\" gives the size of the largest cluster (consecutive gaps below 1e-8). "
             "The actual error is the largest distance of a claimed eigenvalue from the reference: with Arb's "
             "enclosures it is given as the interval that the balls allow (midpoint distance minus and plus the "
             f"half-width), else as the distance to mpmath's eigenvalues at 50 digits (mp.eigsy, run up to dimension "
             f"{mmax}), and \"no reference\" where neither ran. In the last column C is "
             "CERTIFIED, I INCONCLUSIVE, N NOT_CHECKED, F FAILED.", "",
             "| point | dim | k | cluster members | largest multiplicity | certify-ed Theorem 1 radius (max) "
             "| Arb radius (max) | ratio max / median | mpmath radius (max) | certify-ed reported radius (max) "
             "| Arb eigenvalue half-width (max) | actual error (max) | statuses S1 S2 S3 S4 S8 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ("S1.model_fidelity", "S2.eigenpairs", "S3.completeness", "S4.eigenspaces", "S8.degeneracy")
    for r in rows:
        s = summary(r)
        st = " ".join(ABBR.get(r["statuses"].get(i), "-") for i in order)
        lines.append(f"| {r['point']} | {r['dim']} | {r['k']} | {r.get('cluster_members', '')} | "
                     f"{r.get('largest_multiplicity', '')} | {_f(s['ce_max'])} | {_f(s['arb_max'])} | "
                     f"{_f(s['ratio_max'], '.3g')} / {_f(s['ratio_median'], '.3g')} | {_f(s['mp_max'])} | "
                     f"{_f(s['reported_max'])} | "
                     f"{_arb_eig_cell(r, s)} | {_error_cell(r, s)} | {st} |")
    lines += ["", "Cost (seconds):", "",
              "| point | certify-ed radii | certify() | Arb radii | mpmath radii | Arb eigenvalues "
              "| mpmath eigenvalues |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['point']} | {_f(r['ce_seconds'], '.3f')} | {_f(r['certify_seconds'], '.2f')} | "
                     f"{_f(r['arb_residual_seconds'], '.2f')} | {_f(r.get('mp_residual_seconds'), '.2f')} | "
                     f"{_seconds_cell(r, 'arb_eig_seconds', 'arb_eig_run')} | "
                     f"{_seconds_cell(r, 'mp_eig_seconds', 'mp_eig_run')} |")
    bad = [r["point"] for r in rows
           if min(np.array(r["ce_existence_radius"]) - np.array(r["arb_residual_lower"])) < 0]
    checked = [r for r in rows if "arb_eig_contains_claim_within_ce_radius" in r]
    within = all(r["arb_eig_contains_claim_within_ce_radius"] for r in checked)
    iso = sorted({r["largest_multiplicity"] for r in rows if r.get("arb_eig_isolated") is True})
    noiso = sorted({r["largest_multiplicity"] for r in rows if r.get("arb_eig_isolated") is False})
    lines += ["", "Checks: every certify-ed Theorem 1 radius is at least the lower end of Arb's ball for the same "
              "quantity " + ("(all points)." if not bad else f"(FAILS at {', '.join(bad)})."),
              (f"At the {len(checked)} of {len(rows)} points where Arb enclosed the eigenvalues, every claimed "
               "eigenvalue lies within its certify-ed reported radius of its Arb enclosure: "
               + ("yes." if within else "NO.")) if checked else
              "Arb enclosed the eigenvalues at no point, so the claimed eigenvalues were not checked against them."]
    if iso or noiso:
        lines.append(f"acb_mat.eig isolated the spectra whose largest multiplicity is {iso or 'none'} and did not "
                     f"isolate those with {noiso or 'none'}.")
    lines += ["", MATLAB_NOTE, ""]
    return "\n".join(lines)


def meta_record():
    from certify_ed.envcapture import capture_environment
    cap = capture_environment()
    libs = cap["libraries"]
    return {"certify_ed": libs["certify_ed"], "source_hash": cap["package"]["hash"],
            "hash_kind": cap["package"]["hash_kind"],
            "capture_sha256": cap["capture_sha256"], "cpu": cap["cpu"]["model"] or cap["cpu"]["machine"],
            "python": cap["python"]["version"], "numpy": libs["numpy"], "scipy": libs["scipy"],
            "python_flint": libs["python_flint"], "flint_c_library": libs["flint_c_library"], "mpmath": libs["mpmath"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--md", help="write the benchmark page (Markdown) here")
    ap.add_argument("--quick", action="store_true", help="the N = 8 points only")
    ap.add_argument("--arb-eig-max-dim", type=int, default=70)
    ap.add_argument("--mp-eig-max-dim", type=int, default=70)
    ap.add_argument("--out", help="results folder (default: the harness default)")
    ap.add_argument("--record", help="also write the rows and the metadata as JSON here (cited on the page)")
    a = ap.parse_args(argv)
    from harness import Run
    rows = []
    with Run("g10_benchmarks", outdir=a.out) as run:
        for label, spec, states in points((8,) if a.quick else (8, 12)):
            row = measure_point(label, spec, states, arb_eig_max_dim=a.arb_eig_max_dim,
                                mp_eig_max_dim=a.mp_eig_max_dim)
            rows.append(row)
            s = summary(row)
            run.log(f"{label}: d={row['dim']} k={row['k']} ce thm1 {s['ce_max']:.2e} arb {s['arb_max']:.2e} "
                    f"ratio {s['ratio_max']:.3g} certify {row['certify_seconds']:.2f} s "
                    f"arb eig {row.get('arb_eig_seconds', float('nan')):.1f} s")
        meta = meta_record()
        meta["arb_eig_max_dim"] = a.arb_eig_max_dim
        meta["mp_eig_max_dim"] = a.mp_eig_max_dim
        if a.record:
            meta["record"] = a.record.replace(os.sep, "/")
            with open(a.record, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"meta": meta, "rows": rows}, f, indent=1, sort_keys=True)
                f.write("\n")
        run.record("meta", meta)
        run.record("rows", rows)
        run.record("matlab", MATLAB_NOTE)
        md = markdown(rows, meta)
        with open(os.path.join(run.dir, "BENCHMARKS.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(md)
        if a.md:
            with open(a.md, "w", encoding="utf-8", newline="\n") as f:
                f.write(md)
    print(md)
    return rows


if __name__ == "__main__":
    main()
