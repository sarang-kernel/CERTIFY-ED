"""Write the stored 2.1 certificates of this directory (run once at main 8a60887, schema certify-ed/certificate/2.1).

python tests/fixtures/certificates_2_1/make_fixtures.py OUTDIR   (with PYTHONPATH at a checkout of 8a60887)
The files are kept as written; tests/test_records_3_4.py loads them with the current reader. Four of them did
not load under the default validation of 3.3.1.dev0 (nonfinite_nan, nonfinite_inf, existence_only,
blackbox_estimate), which the script prints.
"""
import sys
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla

import certify_ed as ce


def main(out):
    spec = ce.heisenberg_chain(6)
    H = ce.build_bitwise(spec)
    w, V = la.eigh(H.toarray())
    cases = {}
    cases["lowest_spec"] = (ce.Claim(w[:4], V[:, :4], operator=H, kind="lowest"), spec, ce.Options())
    cases["store_vectors"] = (ce.Claim(w[:3], V[:, :3], operator=H, kind="lowest"), spec,
                              ce.Options(store_eigenvectors=True))
    cases["values_only"] = (ce.Claim(w[:4], None, operator=H, kind="subset"), spec, ce.Options())
    cases["window"] = (ce.Claim(w[2:6], V[:, 2:6], operator=H, kind="window",
                                window=(float(w[2]) - 1e-3, float(w[5]) + 1e-3)), spec, ce.Options())
    cases["whole_spectrum"] = (ce.Claim(w, V, operator=H, kind="all"), spec,
                               ce.Options.from_preset("whole-spectrum", temperatures=[0.5, 2.0]))
    mu = w[:4].copy()
    mu[1] = np.nan
    cases["nonfinite_nan"] = (ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec, ce.Options())
    mu = w[:4].copy()
    mu[3] = np.inf
    cases["nonfinite_inf"] = (ce.Claim(mu, V[:, :4], operator=H, kind="lowest"), spec, ce.Options())
    Xs = V[:, :4] * 1e-170
    cases["existence_only"] = (ce.Claim(w[:4], Xs, operator=H, kind="lowest"), spec, ce.Options())
    op = spla.LinearOperator(H.shape, matvec=lambda x: H @ x, dtype=float)
    cases["blackbox_estimate"] = (ce.Claim(w[:3], V[:, :3], operator=op, kind="subset"), None, ce.Options())
    cases["dropped_imaginary"] = (ce.Claim(w[:3] + 1e-14j, V[:, :3], operator=H, kind="lowest"), spec, ce.Options())
    for name, (claim, sp_, opts) in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cert = ce.certify(claim, sp_, opts)
        path = cert.save(f"{out}/{name}")
        meth = sorted({e.get("method") for e in cert.body.get("enclosures", [])})
        try:
            ce.Certificate.load(path)
            ok = "loads"
        except Exception as e:
            ok = "does not load: " + str(e)[:160]
        print(name, cert.body["schema"], [s["status"][:4] for s in cert.statements], meth, ok)


if __name__ == "__main__":
    main(sys.argv[1])
