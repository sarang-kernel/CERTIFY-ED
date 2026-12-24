"""Adversarial search for docs/proofs/E-07_davis_kahan.md (Lemma 3, Propositions 2 and 3, Lemma 5) and for
davis_kahan.commutator_bound, approximate_symmetry_label, labels_hook and certified_fidelity.

Written from the statement and the code, without the repository's verify scripts.
  2a ||(I - P) S P|| <= c / sep in 40-digit arithmetic: random data and a construction in which every matrix element of S
     between the cluster and the rest joins neighbouring ends of the two sets (level of positive width included);
  3  Lemma 3: ||Qhat - Q U|| <= s + s^2;
  2b the sorted eigenvalues of X^H S X against those of Q^H S Q, and the distance of each to the spectrum of S;
  P3 Proposition 3 for X_i that are not orthonormal;
  5a commutator_bound >= ||[H, S]||_inf, exact in rational arithmetic, real and complex;
  D  approximate_symmetry_label and labels_hook on binary64 data: every eigenvalue of the computed X^H S X lies within the
     recorded bound of an eigenvalue of S; with a model shift the levels are those of a matrix H at distance sigma;
  F  certified_fidelity: the interval contains tr(P1 P2).
Negative controls: each weakened bound must be violated at least once, else the script reports a violation.
Seed fixed. Run from the repository root: PYTHONPATH=. python FILE"""
from fractions import Fraction as F
import mpmath as mp
import numpy as np
import scipy.sparse as sp
from certify_ed.davis_kahan import certified_fidelity, commutator_bound, labels_hook
from certify_ed.eigenspace import EigenspaceCertificate

mp.mp.dps = 40
rng = np.random.default_rng(31007)
TOL = mp.mpf(10) ** -25
viol, count, ctrl = [], {}, {}


def check(part, ok, msg=""):
    count[part] = count.get(part, 0) + 1
    if not ok:
        viol.append((part, msg))


def control(name, detected):
    a, b = ctrl.get(name, (0, 0))
    ctrl[name] = (a + bool(detected), b + 1)


def rnd(n, m, cplx):
    return mp.matrix([[mp.mpc(rng.standard_normal(), rng.standard_normal() if cplx else 0) for _ in range(m)] for _ in range(n)])


def eigh(M):
    E, U = mp.eighe((M + M.H) / 2)
    o = sorted(range(len(E)), key=lambda i: mp.re(E[i]))
    return [mp.re(E[i]) for i in o], mp.matrix([[U[r, i] for i in o] for r in range(M.rows)])


def nrm(M):
    return mp.sqrt(max(eigh(M.H * M)[0][-1], mp.mpf(0)))


def up(x):
    return float(np.nextafter(float(x), np.inf))


def dn(x):
    return float(np.nextafter(float(x), -np.inf))


def M_(a):
    return mp.matrix([[mp.mpc(complex(x)) for x in r] for r in np.asarray(a).tolist()])


def polar(X):
    e, u = eigh(X.H * X)
    return X * u * mp.diag([1 / mp.sqrt(x) for x in e]) * u.H, max(abs(x - 1) for x in e)


def dist_to(v, spec):
    return min(abs(v - x) for x in spec)


for it in range(360):
    cplx = it % 2 == 0
    n = int(rng.integers(2, 7))
    g = int(rng.integers(1, min(3, n - 1) + 1))
    w = mp.mpf(float(rng.choice([0, 1e-3, 1, 3])))
    sep = mp.mpf(float(rng.uniform(.2, 2)))
    lam = [w * mp.mpf(float(x)) for x in np.r_[0, 1, rng.random(5)][:g]]          # J = [0, w] when g > 1
    J = (min(lam), max(lam))
    side = rng.integers(0, 2, n - g)
    lam += [J[1] + sep * (1 + mp.mpf(float(rng.exponential()))) if s else J[0] - sep * (1 + mp.mpf(float(rng.exponential()))) for s in side]
    lam[g] = J[1] + sep
    S = mp.matrix(n, n)
    if it % 3 == 0:                                                               # one element between the nearest ends
        t = 1 if g > 1 else 0
        S[g, t] = S[t, g] = mp.mpf(float(rng.uniform(1e-3, .5)))
    else:
        S = rnd(n, n, cplx)
        S = S + S.H
        for i in range(g, n):
            for j in range(g):
                S[i, j] *= mp.mpf(10) ** float(-rng.uniform(0, 4))
                S[j, i] = mp.conj(S[i, j])
    A = mp.diag(lam)
    c = nrm(A * S - S * A)
    off = nrm(mp.matrix([[S[i, j] for j in range(g)] for i in range(g, n)]))
    check("2a", off <= c / sep + TOL, f"{off} {c / sep}")
    if it % 3 == 0:
        control("sep replaced by sep + w/2", off > c / (sep + (J[1] - J[0]) / 2) + TOL)
        control("c replaced by 0.99 c", off > mp.mpf("0.99") * c / sep)
    # vectors
    amp = mp.mpf(10) ** float(-rng.uniform(.2, 5))
    I = mp.eye(n)
    Q = mp.matrix([[I[i, j] for j in range(g)] for i in range(n)])
    X = (Q + amp * rnd(n, g, cplx)) * eigh(rnd(g, g, cplx) + rnd(g, g, cplx).H)[1] * mp.mpf(float(rng.choice([1, .8, 1.1])))
    if eigh(X.H * X)[0][0] < mp.mpf(10) ** -10:
        continue
    Qh, eta = polar(X)
    if eta >= 1:
        continue
    s = nrm(Qh - Q * (Q.H * Qh))
    C = Q.H * Qh
    if s < 1 - mp.mpf(10) ** -8:
        U = C * polar(C)[0] ** -1 if False else polar(C)[0]
        d3 = nrm(Qh - Q * U)
        check("3", d3 <= s + s * s + TOL)
        control("Lemma 3 with s in place of s + s^2", d3 > s + TOL)
    nS, mh, m, qS = nrm(S), eigh(X.H * S * X)[0], eigh(Q.H * S * Q)[0], eigh(S)[0]
    dv = max(abs(a - b) for a, b in zip(mh, m))
    check("2b", dv <= (2 * s + 2 * s * s + eta) * nS + TOL, f"{dv}")
    control("2b without the eta term", dv > (2 * s + 2 * s * s) * nS + TOL)
    check("2", all(dist_to(v, qS) <= (2 * s + 2 * s * s + eta) * nS + c / sep + TOL for v in mh))
    # Proposition 3 with a second subspace
    T = eigh(rnd(n, n, cplx) + rnd(n, n, cplx).H)[1]
    Q2 = mp.matrix([[T[i, j] for j in range(g)] for i in range(n)]) if it % 2 else Q
    X2 = (Q2 + amp * rnd(n, g, cplx)) * mp.mpf(float(rng.choice([1, .9, 1.1])))
    P1, P2, Z1, Z2 = Q * Q.H, Q2 * Q2.H, X * X.H, X2 * X2.H
    e1, e2, eta1 = nrm(Z1 - P1), nrm(Z2 - P2), eta
    tr = lambda M: mp.re(mp.fsum(M[i, i] for i in range(n)))
    dp = abs(tr(P1 * P2) - tr(Z1 * Z2))
    check("P3", dp <= g * e1 + g * (1 + eta1) * e2 + TOL)
    control("Proposition 3 with half the bound", dp > (g * e1 + g * (1 + eta1) * e2) / 2 + TOL)


def cf(z):
    z = complex(z)
    return F(z.real), F(z.imag)


for it in range(250):
    n, cplx = int(rng.integers(2, 8)), it % 2 == 1
    mats = []
    for _ in range(2):
        K = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
        K = (K + K.conj().T) * (rng.random((n, n)) < .5) * 10.0 ** rng.integers(-3, 4)
        mats.append(np.triu(K, 1) + np.triu(K, 1).conj().T + np.diag(np.diag(K).real))
    if it % 5 == 0:
        mats[1] = np.eye(n) * rng.random()                                       # commutes exactly, rounding decides
    b = commutator_bound(sp.csr_matrix(mats[0]), sp.csr_matrix(mats[1]))
    a, s = [[[cf(z) for z in r] for r in M] for M in mats]
    worst = mp.mpf(0)
    for i in range(n):
        row = mp.mpf(0)
        for j in range(n):
            re = sum(a[i][k][0] * s[k][j][0] - a[i][k][1] * s[k][j][1] - s[i][k][0] * a[k][j][0] + s[i][k][1] * a[k][j][1] for k in range(n))
            im = sum(a[i][k][0] * s[k][j][1] + a[i][k][1] * s[k][j][0] - s[i][k][0] * a[k][j][1] - s[i][k][1] * a[k][j][0] for k in range(n))
            row += mp.sqrt(mp.mpf(re.numerator) ** 2 / mp.mpf(re.denominator) ** 2 + mp.mpf(im.numerator) ** 2 / mp.mpf(im.denominator) ** 2)
        worst = max(worst, row)
    check("5a", mp.mpf(b["bound"]) >= worst, f"{b['bound']} {worst}")
    control("commutator from the computed entries only", mp.mpf(b["computed_inf_norm"]) / (1 + 40 * mp.mpf(2) ** -53) < worst)

for it in range(120):
    cplx, n = it % 2 == 1, int(rng.integers(3, 7))
    g = int(rng.integers(1, 3))
    Z = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    Y = np.linalg.qr(Z)[0]
    lv = np.r_[np.zeros(g), 1 + rng.random(n - g)]
    A = (Y * lv) @ Y.conj().T
    A = (A + A.conj().T) / 2
    lab = np.r_[rng.integers(-2, 3, g), rng.integers(-2, 3, n - g)].astype(float)
    Pq = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    S = (Y * lab) @ Y.conj().T + 10.0 ** -rng.uniform(1, 9) * (Pq + Pq.conj().T)
    S = (S + S.conj().T) / 2
    sg, Hm = 0.0, M_(A)
    if it % 3 == 0:                                                              # the levels are those of H, ||H - A|| <= sigma
        sg = 10.0 ** -rng.uniform(2, 8)
        K = M_(Pq + Pq.conj().T)
        Hm = Hm + K * (mp.mpf(sg) / nrm(K)) * mp.mpf("0.999999")
    e, u = eigh(Hm)
    Q = mp.matrix([[u[i, j] for j in range(g)] for i in range(n)])
    X = np.array([[complex(Q[i, j]) for j in range(g)] for i in range(n)]) * float(rng.choice([1, .9]))
    X = X + 10.0 ** -rng.uniform(1, 12) * rng.standard_normal((n, g))
    X = X if cplx else X.real
    Qh, eta = polar(M_(X))
    s = nrm(Qh - Q * (Q.H * Qh))
    ec = EigenspaceCertificate(list(range(g)), [0.0] * g, dn(e[g] - e[g - 1]), 0.0, up(eta), up(s), 0.0)
    labels_hook(ec, X, {"S": (S, None)}, A, model_shift=sg)
    r = ec.quantum_numbers["S"]
    qS = eigh(M_(S))[0]
    far = max(dist_to(mp.mpf(v), qS) for v in r["estimates"])
    check("D", r["status"] == "CERTIFIED-INTERVALS" and far <= mp.mpf(r["bound"]), f"{far} {r['bound']}")
    control("label bound divided by 50", far > mp.mpf(r["bound"]) / 50)
    Q2 = M_(np.linalg.qr(np.array(X) + .5 * rng.standard_normal((n, g)))[0])
    Q2, _ = polar(Q2)
    X2 = np.array([[complex(Q2[i, j]) for j in range(g)] for i in range(n)]) + 1e-3 * rng.standard_normal((n, g))
    Qb, eb = polar(M_(X2))
    sb = nrm(Qb - Q2 * (Q2.H * Qb))
    f = certified_fidelity(X, up(s), up(eta), X2, up(sb), up(eb))
    t = mp.fsum(abs(x) ** 2 for x in Q.H * Q2)
    check("F", mp.mpf(f["interval"][0]) <= t <= mp.mpf(f["interval"][1]) + mp.mpf(10) ** -35)
    control("fidelity bound divided by 10", abs(t - mp.mpf(f["value"])) > mp.mpf(f["bound"]) / 10)

for k, (a, b) in ctrl.items():
    print(f"control {k}: detected {a} of {b}")
    if a == 0:
        viol.append(("control", k))
print("checks:", count)
for v in viol[:10]:
    print("VIOLATION", v)
print("violations:", len(viol))
