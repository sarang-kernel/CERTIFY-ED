"""Adversarial search for docs/proofs/thm6_projector.md (Theorem 6, Proposition 7, Lemmas R and S) and for
eigenspace.certify_eigenspace, shifted_cluster_bound, trace_bound and certify_observable.

Written from the statement and the code, without the repository's verify scripts.
  T  the three bounds of Theorem 6 in 40-digit arithmetic, for clusters of any g eigenvalues (also not adjacent ones, and
     clusters whose own eigenvalues lie outside the interval of the claimed values), O random or the sign of the error;
  E  the equality family diag(0, d);
  Q  Proposition 7 with an S that commutes with A through degenerate levels;
  S  Lemma S for a shift of norm sigma, aligned with the cluster;
  C  certify_eigenspace: s, s + eta >= the exact quotients in rational arithmetic, with no certificate for s >= 1,
     eta >= 1, nan, a distance that is zero or negative; an infinite distance gives s near 0;
  R  certify_observable against the exact rational trace (real and complex data): |val - tr| <= the rounding part.
Negative controls: each weakened bound must be violated at least once, else the script reports a violation.
Seed fixed. Run from the repository root: PYTHONPATH=. python FILE"""
import math
from fractions import Fraction as F
import mpmath as mp
import numpy as np
from certify_ed.eigenspace import EigenspaceCertificate, certify_eigenspace, certify_observable, shifted_cluster_bound, trace_rounding
from certify_ed.fp import ULP_MIN

mp.mp.dps = 40
rng = np.random.default_rng(31006)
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
    W = mp.matrix(M.rows, M.rows)
    for k, i in enumerate(o):
        for r in range(M.rows):
            W[r, k] = U[r, i]
    return [mp.re(E[i]) for i in o], W


def nrm(M):
    return mp.sqrt(max(eigh(M.H * M)[0][-1], mp.mpf(0)))


def tr(M):
    return mp.fsum(M[i, i] for i in range(M.rows))


def cols(U, idx):
    return mp.matrix([[U[r, i] for i in idx] for r in range(U.rows)])


n_s = 0
for it in range(420):
    cplx = it % 2 == 0
    n = int(rng.integers(2, 7))
    g = int(rng.integers(1, min(n, 3) + 1))
    U = eigh(rnd(n, n, cplx) + rnd(n, n, cplx).H)[1]
    lam = [mp.mpf(float(x)) for x in rng.uniform(-5, 5, n)]
    if it % 3:                                                    # a planted cluster, the others on both sides
        lam = [mp.mpf(float(x)) for x in np.r_[rng.uniform(-.3, .3, g) * rng.choice([0, 1e-3, 1]), rng.choice([-1, 1], n - g) * rng.uniform(1, 4, n - g)]]
    A = U * mp.diag(lam) * U.H
    Uc = cols(U, range(g))
    P = Uc * Uc.H
    amp = mp.mpf(10) ** float(-rng.uniform(0.3, 6))
    W0 = eigh(rnd(g, g, cplx) + rnd(g, g, cplx).H)[1] if rng.random() < .3 else mp.eye(g)
    X = (Uc + amp * rnd(n, g, cplx)) * (W0 + mp.mpf(float(rng.choice([0, 1e-6, .1]))) * rnd(g, g, cplx)) * mp.mpf(float(rng.choice([1, 1, .6, 1.2])))
    mu = [l + mp.mpf(float(rng.choice([0, 1e-5, .1]) * rng.standard_normal())) for l in lam[:g]]
    G = X.H * X
    ge, gu = eigh(G)
    eta = max(abs(x - 1) for x in ge)
    if eta >= 1:
        continue
    R = A * X - X * mp.diag(mu)
    rho = nrm(R) / mp.sqrt(1 - eta)
    lo, hi = min(mu), max(mu)
    dist = min([max(lo - l, l - hi) for l in lam[g:]], default=mp.inf)
    if not dist > 0:
        continue
    s = rho / dist if dist != mp.inf else mp.mpf(0)
    if s >= 1:
        continue
    n_s += 1
    Q = X * gu * mp.diag([1 / mp.sqrt(x) for x in ge]) * gu.H
    e1, e2 = nrm(Q * Q.H - P), nrm(X * X.H - P)
    check("T projector", e1 <= s + TOL, f"{e1} {s}")
    check("T stored vectors", e2 <= s + eta + TOL, f"{e2} {s + eta}")
    Z = X * X.H - P
    ez, uz = eigh(Z)
    for O in (rnd(n, n, cplx), uz * mp.diag([mp.sign(x) if x else 1 for x in ez]) * uz.H):
        O = (O + O.H) / 2
        check("T trace", abs(mp.re(tr(X.H * O * X)) - mp.re(tr(P * O))) <= 2 * g * nrm(O) * (s + eta) + TOL)
    control("||XX^H - P|| <= s without eta", e2 > s + TOL)
    # S
    B = rnd(n, n, cplx)
    B = B + B.H + (20 * P if it % 2 else 0 * P)
    sg = mp.mpf(10) ** float(-rng.uniform(0, 8))
    H = A + B * (sg / nrm(B))
    rh = nrm(H * X - X * mp.diag(mu)) / mp.sqrt(1 - eta)
    eu, ru, su = [float(np.nextafter(float(v), np.inf)) for v in (eta, rho, sg)]
    if eu < 1:
        check("S", mp.mpf(shifted_cluster_bound(ru, eu, su)) >= rh, f"{rh}")
        control("shift omitted", mp.mpf(ru) < rh)
    # Q: S commutes with A' that has the degenerate levels lam_c on range P
    K, Kc = rnd(g, g, cplx), rnd(max(n - g, 1), max(n - g, 1), cplx)
    S = Uc * (K + K.H) * Uc.H
    if n > g:
        Ur = cols(U, range(g, n))
        S = S + Ur * (Kc + Kc.H) * Ur.H * mp.mpf(float(rng.choice([1, 10])))
    q, m, nS = eigh(K + K.H)[0], eigh(X.H * S * X)[0], nrm(S)
    dev = max(abs(a - b) for a, b in zip(q, m))
    sy = e1                                                       # the statement holds for every s >= ||(I - P) Qhat||
    # S commutes with P, which is all the proof uses of AS = SA
    check("Q", dev <= (2 * sy ** 2 + eta / (1 - eta) * (1 + eta)) * nS + TOL, f"{dev}")
    control("Proposition 7 without the eta term", dev > 2 * sy ** 2 * nS + TOL)

for _ in range(300):
    d, t, r = mp.mpf(float(rng.uniform(.1, 9))), mp.mpf(float(rng.uniform(0, 1.5))), mp.mpf(float(rng.uniform(.05, 1)))
    x = mp.matrix([r * mp.cos(t), r * mp.sin(t)])
    s = nrm(mp.diag([0, d]) * x) / r / d
    qv = x / r
    e = nrm(qv * qv.H - mp.diag([1, 0]))
    check("E", abs(e - s) <= TOL)
    control("0.999 s in the equality family", e > mp.mpf("0.999") * s + TOL)
    control("no factor 1/sqrt(1 - eta)", e > s * r + TOL)

ONE = np.eye(1)
for _ in range(30000):
    rho, dist = (float(10.0 ** rng.uniform(-320, 300)) if rng.random() < .3 else float(rng.random()) for _ in range(2))
    eta = float(rng.choice([0, 1e-16, rng.random(), 1 - 2.0 ** -53]))
    ec = certify_eigenspace(ONE, [0], np.zeros(1), rho, eta, 0.0, distance=dist)
    if ec is not None:
        check("C", dist > 0 and F(ec.sin_theta) >= F(rho) / F(dist) and F(ec.projector_error) >= F(rho) / F(dist) + F(eta) and ec.sin_theta < 1)
        control("quotient rounded to nearest", F(rho / dist) < F(rho) / F(dist))
    else:
        check("C none", dist == 0 or F(rho) / F(dist) > F(1) - F(1, 2 ** 48))
for bad in ((.1, 1.0, 1.0), (.1, math.nan, 1.0), (math.nan, .1, 1.0), (.1, .1, 0.0), (.1, .1, -1.0), (.1, .1, math.nan), (math.inf, .1, math.inf), (1.0, .1, 1.0)):
    check("C refused", certify_eigenspace(ONE, [0], np.zeros(1), bad[0], bad[1], 0.0, distance=bad[2]) is None, str(bad))
check("C infinite distance", certify_eigenspace(ONE, [0], np.zeros(1), 1.0, .1, 0.0, distance=math.inf).sin_theta == ULP_MIN)


def cf(z):
    z = complex(z)
    return F(z.real), F(z.imag)


for it in range(500):
    cplx = it % 2 == 1
    n, g = int(rng.integers(1, 9)), 1
    g = int(rng.integers(1, min(n, 4) + 1))
    X = rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0)
    X = X / np.linalg.norm(X, axis=0)
    O = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    O = (O + O.conj().T) * 2.0 ** float(rng.choice([0, 0, 30, -900, -1040, -1060]))
    if it % 5 == 0 and n > 1:                                     # a trace that cancels
        O = np.diag(np.where(np.arange(n) % 2, -1.0, 1.0)) * (1 + 2.0 ** -30)
    ec = EigenspaceCertificate(list(range(g)), [0.0] * g, 1.0, 0.0, 0.0, 0.0, 0.0)
    v = certify_observable(ec, X, O, "O")["value"]
    ex = F(0)
    Xf, Of = [[cf(z) for z in r] for r in X], [[cf(z) for z in r] for r in O]
    for j in range(g):
        for a in range(n):
            for b in range(n):
                (p, q), (c, d), (r, s) = Xf[a][j], Of[a][b], Xf[b][j]
                u1, u2 = c * r - d * s, c * s + d * r
                ex += p * u1 + q * u2
    b = trace_rounding(O, X, n, cplx)
    check("R", abs(F(v) - ex) <= F(b), f"{float(abs(F(v) - ex))} {b}")
    control("rounding part divided by 200", abs(F(v) - ex) > F(b) / 200)

for k, (a, b) in ctrl.items():
    print(f"control {k}: detected {a} of {b}")
    if a == 0:
        viol.append(("control", k))
print("cases with s < 1:", n_s, " checks:", count)
for v in viol[:10]:
    print("VIOLATION", v)
print("violations:", len(viol))
