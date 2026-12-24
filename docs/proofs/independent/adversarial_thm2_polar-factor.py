"""Adversarial search for docs/proofs/thm2_polar-factor.md (Theorem 2, the polar factor, the corollaries) and for the code
that evaluates the radius: enclosure._cluster_bound, fp.lifted_residual, certify._subspace_shift,
sectors.decomposition_shift, eigenspace.shifted_cluster_bound.

Written from the statement and the code, without the repository's verify scripts.
  M  exact inequality in 40-digit arithmetic: bottleneck distance <= ||R|| / sigma_min(X) <= ||R|| / sqrt(1 - eta), for
     random and structured data (real and complex, unsorted and equal claimed values, g = 1, g = n, eta near 1, R = 0);
  H  a hill climb in binary64 that maximizes distance * sigma_min(X) / ||R|| (must stay <= 1; it should approach 1);
  P  parts (a) to (c) of the polar factor;
  C  the code's eta and radius against the exact values, on the exact Gram path and on the BLAS Gram path;
  L  lifted_residual, _subspace_shift, decomposition_shift against rational arithmetic, at extreme arguments;
  S  shifted_cluster_bound on radii that lifted_residual returns.
Negative controls: each weakened bound must be violated at least once, else the script reports a violation.
Seed fixed. Run from the repository root: PYTHONPATH=. python FILE"""
import itertools, math
from fractions import Fraction as F
import mpmath as mp
import numpy as np
from certify_ed import enclosure as en
from certify_ed.certify import _subspace_shift
from certify_ed.eigenspace import shifted_cluster_bound
from certify_ed.enclosure import OperatorAdapter, _cluster_bound, residuals
from certify_ed.fp import lifted_residual, norm2_upper
from certify_ed.sectors import DecompositionAudit, SectorAudit, decomposition_shift

mp.mp.dps = 40
rng = np.random.default_rng(31001)
TOL = mp.mpf(10) ** -28
viol, count, ctrl = [], {}, {}


def check(part, ok, msg=""):
    count[part] = count.get(part, 0) + 1
    if not ok:
        viol.append((part, msg))


def control(name, detected):
    a, b = ctrl.get(name, (0, 0))
    ctrl[name] = (a + bool(detected), b + 1)


def M_(a):
    a = np.asarray(a)
    return mp.matrix([[mp.mpc(complex(x)) for x in r] for r in a.tolist()])


def fro(M):
    return mp.sqrt(mp.fsum(abs(x) ** 2 for x in M))


def eigs(M):
    return sorted(mp.re(x) for x in mp.eighe((M + M.H) / 2, eigvals_only=True))


def nrm(M):
    return mp.sqrt(max(eigs(M.H * M)[-1], mp.mpf(0)))


def bottleneck(lam, mu):
    mu = sorted(mu)
    return min(max(abs(lam[i] - m) for i, m in zip(c, mu)) for c in itertools.combinations(range(len(lam)), len(mu)))


def herm(n, cplx, spec=None):
    Z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Q = np.linalg.qr(Z)[0]
    d = rng.standard_normal(n) * 3 if spec is None else np.asarray(spec, float)
    A = (Q * d) @ Q.conj().T
    return (A + A.conj().T) / 2


def case(kind):
    cplx = bool(rng.random() < 0.5)
    n = int(rng.integers(1, 6))
    g = n if kind == "square" else (1 if kind == "one" else int(rng.integers(1, n + 1)))
    A = herm(n, cplx)
    w, V = np.linalg.eigh(A)
    pick = rng.permutation(n)[:g]
    X = V[:, pick].astype(complex if cplx else float)
    mu = w[pick].copy()
    if kind in ("random", "square", "one"):
        X = X @ (np.eye(g) + rng.choice([1e-9, 1e-2, 0.3]) * rng.standard_normal((g, g)))
        X = X + rng.choice([0, 1e-8, 0.1]) * rng.standard_normal((n, g))
        mu = mu + rng.choice([0, 1e-6, 1.0]) * rng.standard_normal(g)
    elif kind == "near1":                   # two nearly parallel columns, or a short column: eta close to 1
        X = X * rng.choice([1.0, 10.0 ** -rng.uniform(1, 7)], g)
        if g > 1:
            t = 10.0 ** -rng.uniform(1, 7)
            X[:, 1] = X[:, 0] * math.sqrt(1 - t * t) + t * X[:, 1]
            X = X / math.sqrt(2.0) * 1.2
    elif kind == "equal":
        mu[:] = mu[0]
    elif kind == "diag":                    # exact eigenvectors, zero residual, duplicate eigenvalues
        d = rng.integers(-2, 3, n).astype(float)
        A, X, mu = np.diag(d), np.eye(n)[:, pick], d[pick]
    elif kind == "attained":
        n, g = 2, 1
        s, d = rng.uniform(1e-3, 1), rng.uniform(1, 3)
        m = 0.45 * d
        A, X, mu = np.diag([0.0, d]), np.array([[s], [0.0]]), np.array([m])
    return A, X, np.asarray(mu, float)


kinds = ["random", "square", "one", "near1", "equal", "diag", "attained"]
for it in range(560):
    kind = kinds[it % len(kinds)]
    A, X, mu = case(kind)
    n, g = X.shape
    Am, Xm = M_(A), M_(X)
    R = Am * Xm - Xm * mp.diag([mp.mpf(float(m)) for m in mu])
    G = Xm.H * Xm
    ge = eigs(G)
    smin = mp.sqrt(max(ge[0], mp.mpf(0)))
    eta = max(abs(x - 1) for x in ge)
    nR, lam = nrm(R), eigs(Am)
    scale = 1 + abs(lam[0]) + abs(lam[-1])
    if smin > mp.mpf(10) ** -12:
        d = bottleneck(lam, [mp.mpf(float(m)) for m in mu])
        check("M", d <= nR / smin + TOL * scale / smin, f"{kind} d={d} bound={nR / smin}")
        if g == n:
            srt = max(abs(a - b) for a, b in zip(lam, sorted(mp.mpf(float(m)) for m in mu)))
            check("M sorted", srt <= nR / smin + TOL * scale / smin, kind)
        if kind == "attained":
            control("0.99 of the radius", d > mp.mpf("0.99") * nR / smin)
            control("no factor 1/sigma_min", d > nR + TOL)
    if eta < 1:
        check("M eta", smin >= mp.sqrt(1 - eta) - TOL)
        E, U = mp.eighe((G + G.H) / 2)
        Mi = U * mp.diag([1 / mp.sqrt(mp.re(e)) for e in E]) * U.H
        Qh, dl = Xm * Mi, 1 - mp.sqrt(1 - eta)
        tq = TOL / (1 - eta)
        check("P", nrm(Qh.H * Qh - mp.eye(g)) <= tq and nrm(Xm - Qh) <= dl + tq
              and nrm(Mi) <= 1 / mp.sqrt(1 - eta) + tq, f"{kind} {eta}")
        if kind == "near1" and eta > 0.1:
            control("||X - Qhat|| <= 0.9 delta", nrm(Xm - Qh) > mp.mpf("0.9") * dl)
    op = OperatorAdapter(A)
    res = residuals(op, mu, X)
    for budget in (en.EXACT_GRAM_BUDGET, 0):
        old, en.EXACT_GRAM_BUDGET = en.EXACT_GRAM_BUDGET, budget
        cb = _cluster_bound(X, res, list(range(g)))
        en.EXACT_GRAM_BUDGET = old
        if cb is not None:
            rho, et, _ = cb
            check("C", mp.mpf(et) >= eta - TOL and eta < 1 and mp.mpf(rho) >= fro(R) / mp.sqrt(1 - eta) - TOL * scale, f"{kind} {rho}")
            if kind == "attained":
                control("sqrt(1 + eta) in place of 1/sqrt(1 - eta)", mp.mpf(rho) * mp.sqrt(1 - eta) * mp.sqrt(1 + eta) < d)

# H: hill climb
best = 0.0


def ratio(p, n, g):
    A = p[0] + p[0].T
    s = np.linalg.svd(p[1], compute_uv=False)
    R = np.linalg.norm(A @ p[1] - p[1] * p[2], 2)
    if s[-1] < 1e-3 * s[0] or R < 1e-6:
        return 0.0
    lam, mu = np.linalg.eigvalsh(A), np.sort(p[2])
    return min(np.abs(lam[list(c)] - mu).max() for c in itertools.combinations(range(n), g)) * s[-1] / R


for n, g in [(3, 2), (4, 2), (4, 3), (5, 3), (3, 3), (4, 4)] * 5:
    p = [rng.standard_normal((n, n)), rng.standard_normal((n, g)), rng.standard_normal(g)]
    r, step = ratio(p, n, g), 0.5
    for _ in range(1500):
        q = [x + step * rng.standard_normal(x.shape) * (rng.random(x.shape) < 0.4) for x in p]
        t = ratio(q, n, g)
        if t > r:
            p, r = q, t
        else:
            step = max(step * 0.995, 1e-5)
    best = max(best, r)
    check("H", r <= 1 + 1e-9, f"ratio {r}")
control("hill climb exceeds 0.95", best > 0.95)

# L: the scalar evaluation. r / sqrt(1 - e) <= v  <=>  r^2 <= v^2 (1 - e), in rationals


def bounds(v, r, e):
    return math.isinf(v) or F(r) ** 2 <= F(v) ** 2 * (1 - F(e))


for _ in range(60000):
    e = float(rng.choice([0.0, 2.0 ** -1074, 1e-16, rng.random(), 1 - 2.0 ** -53, 1 - 2.0 ** -52, 1 - 10.0 ** -rng.uniform(0, 15)]))
    r = float(rng.choice([0.0, 2.0 ** -1074 * rng.integers(1, 50), 2.0 ** -1022 * rng.random(), rng.random(), 10.0 ** rng.uniform(-300, 308), 1.7e308]))
    if not 0 <= e < 1:
        continue
    v = lifted_residual(r, e)
    check("L", bounds(v, r, e) and _subspace_shift(e, r) == v, f"{r!r} {e!r} {v!r}")
    control("evaluation rounded to nearest", not bounds(r * (1.0 / math.sqrt(1.0 - e)), r, e))
    s = float(rng.choice([2.0 ** -1074 * rng.integers(1, 9), 10.0 ** rng.uniform(-320, 5)]))
    t = shifted_cluster_bound(v, e, s)          # t >= r/sqrt(1-e) + s sqrt((1+e)/(1-e))
    if math.isfinite(t):
        with mp.workdps(700 if min(x for x in (r, s, v) if x > 0) < 1e-200 else 60):
            q = 1 - mp.mpf(e)
            check("S", mp.mpf(t) >= mp.mpf(r) / mp.sqrt(q) + mp.mpf(s) * mp.sqrt((1 + mp.mpf(e)) / q), f"{r!r} {e!r} {s!r}") if _ % 10 == 0 else None
check("L edge", _subspace_shift(1.0, 1.0) is None and _subspace_shift(math.nan, 1.0) is None and lifted_residual(math.inf, 0.5) == math.inf)
for _ in range(2000):
    m = int(rng.integers(1, 6))
    iso, inv = rng.random(m) * 10.0 ** rng.integers(-16, 0), 10.0 ** rng.uniform(-170, 5, m)
    orth = float(rng.random() * 10.0 ** rng.integers(-16, 0))
    a = DecompositionAudit([SectorAudit("", 1, float(i), float(j), 0.0, True) for i, j in zip(iso, inv)], orth, m, m)
    v, e2 = decomposition_shift(a), sum(F(float(i)) ** 2 for i in iso) + m * (m - 1) * F(orth) ** 2
    if v is not None:                           # v sqrt(1 - e) >= D, e = sqrt(e2)
        with mp.workdps(60):
            ex = mp.sqrt(mp.mpf(e2.numerator) / e2.denominator)
            D = mp.sqrt(mp.fsum(mp.mpf(float(j)) ** 2 for j in inv))
            check("L decomposition", ex < 1 and mp.mpf(v) * mp.sqrt(1 - ex) >= D)

for k, (a, b) in ctrl.items():
    print(f"control {k}: detected {a} of {b}")
    if a == 0:
        viol.append(("control", k))
print("largest ratio of the hill climb:", best)
print("cases:", count)
for v in viol[:10]:
    print("VIOLATION", v)
print("violations:", len(viol))
