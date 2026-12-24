"""Adversarial search for docs/proofs/thm8_rho.md (Theorem 8, Lemma L) and for compose.certify_low_energy and
sectors.audit_label.

Written from the statement and the code, without the repository's verify scripts.
  W  Step 3 in 40-digit arithmetic: H Hermitian, B a direct sum of Hermitian blocks, W square with eta < 1: the sorted
     eigenvalues of H and B differ by at most ||H W - W B|| / sqrt(1 - eta) (W short, nearly dependent, or near unitary);
  A  the assembly (Steps 1, 2, 4, 5) in rationals: spectra, claimed values, radii, beta_s, rho, shifts chosen at the limits
     the hypotheses (T2), (T3) allow, with ties; the conclusion for the K lowest and for the next eigenvalue;
  E  certify_low_energy on spin-1/2 chains in U(1) sectors, with perturbed and rotated sector bases, perturbed blocks,
     perturbed claimed values, a given matrix H that differs from the model, a sector without claimed values: a CERTIFIED
     result is compared with the spectrum of the declared model (dyadic matrix, eigenvalues in 40-digit arithmetic);
  L  Lemma L for diagonal U with n-th roots of unity, n = 1 to 7.
Negative controls: each weakened bound or omitted hypothesis must be violated at least once.
Seed fixed. Run from the repository root: PYTHONPATH=. python FILE"""
from fractions import Fraction as F
import mpmath as mp
import numpy as np
import scipy.sparse as sp
import certify_ed as ce
from certify_ed.compose import SectorResult, certify_low_energy
from certify_ed.construct import full_state_set

mp.mp.dps = 40
rng = np.random.default_rng(31008)
TOL = mp.mpf(10) ** -25
viol, count, ctrl = [], {}, {}


def check(part, ok, msg=""):
    count[part] = count.get(part, 0) + 1
    if not ok:
        viol.append((part, msg))


def control(name, detected):
    a, b = ctrl.get(name, (0, 0))
    ctrl[name] = (a + bool(detected), b + 1)


def eigs(M):
    return sorted(mp.re(x) for x in mp.eighe((M + M.H) / 2, eigvals_only=True))


def nrm(M):
    return mp.sqrt(max(eigs(M.H * M)[-1], mp.mpf(0)))


def rnd(n, m, cplx):
    return mp.matrix([[mp.mpc(rng.standard_normal(), rng.standard_normal() if cplx else 0) for _ in range(m)] for _ in range(n)])


for it in range(400):
    cplx, n = it % 2 == 0, int(rng.integers(1, 6))
    U = mp.eighe(rnd(n, n, cplx) + rnd(n, n, cplx).H)[1]
    B = mp.matrix(n, n)
    a = 0
    while a < n:
        d = int(rng.integers(1, n - a + 1))
        K = rnd(d, d, cplx)
        K = K + K.H
        for i in range(d):
            for j in range(d):
                B[a + i, a + j] = K[i, j]
        a += d
    kind = it % 4
    t = mp.mpf(float(rng.uniform(.05, 1)))
    if kind == 0:                                                # W = t U, H = U B U^H + shift: the bound is attained
        c = mp.mpf(float(rng.uniform(.1, 2)))
        W, H = t * U, U * B * U.H + c * mp.eye(n)
    elif kind == 1:
        W, H = U * (mp.eye(n) + mp.mpf(float(rng.uniform(0, .4))) * rnd(n, n, cplx) / n), rnd(n, n, cplx)
        H = H + H.H
    else:
        W = U * mp.diag([mp.mpf(float(rng.choice([1, .7, 1e-3, 1.2]))) for _ in range(n)]) * mp.eighe(rnd(n, n, cplx) + rnd(n, n, cplx).H)[1]
        E = rnd(n, n, cplx)
        H = W * B * (W ** -1)                                    # nearest Hermitian matrix to a similar one
        H = (H + H.H) / 2 + mp.mpf(10) ** float(-rng.uniform(0, 6)) * (E + E.H)
    eta = max(abs(x - 1) for x in eigs(W.H * W))
    if eta >= 1:
        continue
    D = nrm(H * W - W * B)
    dev = max(abs(x - y) for x, y in zip(eigs(H), eigs(B)))
    check("W", dev <= D / mp.sqrt(1 - eta) + TOL * (1 + nrm(H)), f"{kind} {dev}")
    if kind == 0:
        control("0.99 rho", dev > mp.mpf("0.99") * D / mp.sqrt(1 - eta))
        control("D without 1/sqrt(1 - eta)", dev > D + TOL)


def q(lo, hi, den=16):
    return F(int(rng.integers(int(lo * den), int(hi * den) + 1)), den)


# A: spectra of the blocks; claimed values within r of the k_s lowest; the others at or above E - beta_s
for it in range(60000):
    m, E, r, rho, sh = int(rng.integers(1, 4)), F(0), q(0, 1), q(0, 1), q(0, 1)
    beta = [q(0, 1) for _ in range(m)]
    bmax, claimed, spec = max(beta), [], []
    omit = it % 5 == 0                                           # control: (T3) omitted, only c + r < E - beta_s holds
    for b in beta:
        top = -(b if omit else bmax)
        for _ in range(int(rng.integers(0, 4))):
            c = top - r - q(0, 2) - F(1, 1000)                   # c + r < E - max beta, close to equality
            claimed.append(c)
            spec.append(c + r * int(rng.integers(-1, 2)))
        spec += [E - b + q(0, 1) * int(rng.integers(0, 2)) for _ in range(int(rng.integers(0, 4)))]
    claimed.sort()
    spec.sort()
    lam = sorted(x + (rho + sh) * int(rng.integers(-1, 2)) for x in spec)      # any |lambda_j - spec_j| <= eps
    eps, K = rho + sh, len(claimed)
    ok = all(abs(l - c) <= r + eps for l, c in zip(lam, claimed)) and (K >= len(lam) or lam[K] >= E - bmax - eps)
    if omit:
        control("(T3) omitted", not ok)
    else:
        check("A", ok)
        control("builder shift omitted in eps", any(abs(l - c) > r + rho for l, c in zip(lam, claimed)))


def sectors(spec, H, dV, dH, dmu, rot):
    full, out = full_state_set(spec), []
    for nup in range(spec.n_sites + 1):
        st = ce.u1_state_set(spec, nup)
        idx, _ = full.index_of(st.states_in_order())
        d = idx.size
        R = np.linalg.qr(rng.standard_normal((d, d)))[0] if rot else np.eye(d)
        V = np.zeros((H.shape[0], d))
        V[idx] = R + dV * rng.standard_normal((d, d))
        Hs = V.T @ H @ V
        P = rng.standard_normal((d, d))
        Hs = (Hs + Hs.T) / 2 + dH * (P + P.T)
        w, Y = np.linalg.eigh(Hs)
        out.append(SectorResult(str(nup), sp.csr_matrix(V), sp.csr_matrix(Hs), w + dmu * rng.uniform(-1, 1, d), Y))
    return out


status = {}
for N in (3, 4):
    spec = ce.heisenberg_chain(N)
    H = ce.build_bitwise(spec).toarray()
    assert np.all(H * 4 == np.round(H * 4))                      # dyadic: the stored matrix is the declared model
    lam = eigs(mp.matrix([[mp.mpf(float(x)) for x in row] for row in H]))
    lev = sorted({round(float(x), 9) for x in lam})
    for it in range(45):
        dV, dH, dmu = (float(rng.choice([0, a, b])) for a, b in ((1e-14, 2e-12), (1e-14, 2e-12), (1e-12, 1e-4)))
        secs = sectors(spec, H, dV, dH, dmu, bool(rng.random() < .5))
        j = int(rng.integers(0, len(lev) - 1))
        cut = (lev[j] + lev[j + 1]) / 2 + float(rng.choice([0, .4])) * (lev[j + 1] - lev[j])
        Hg = None
        if it % 3 == 0:                                          # a given matrix: the model plus a diagonal shift
            g = float(rng.choice([0, 1e-13, 1e-12]))
            Hg = sp.csr_matrix(H + g * np.eye(H.shape[0]))
            for s in secs:
                s.H = s.H + g * sp.identity(s.H.shape[0], format="csr")
                s.eigenvalues = s.eigenvalues + g
        out = certify_low_energy(spec, secs, cut, H_full=Hg)
        status[out["status"]] = status.get(out["status"], 0) + 1
        if out["status"] == "CERTIFIED":
            K, rad = out["K"], mp.mpf(out["radius"])
            ok = all(abs(l - mp.mpf(c)) <= rad for l, c in zip(lam, out["lowest"]))
            check("E", ok and (K >= len(lam) or lam[K] >= mp.mpf(out["next_lower_bound"])), out["summary"])
            if dmu == 1e-4:
                control("radius of the certificate divided by 50", any(abs(l - mp.mpf(c)) > rad / 50 for l, c in zip(lam, out["lowest"])))
    secs = sectors(spec, H, 0, 0, 0, False)
    cut = (lev[0] + lev[1]) / 2
    hit = [i for i, s in enumerate(secs) if s.eigenvalues[0] < cut][0]
    drop = secs[:hit] + secs[hit + 1:]
    check("E refused", certify_low_energy(spec, drop, cut)["status"] != "CERTIFIED", "missing sector")
    s = secs[hit]
    secs[hit] = SectorResult(s.label, s.V, s.H, s.eigenvalues[1:], s.eigenvectors[:, 1:])
    check("E refused", certify_low_energy(spec, secs, cut)["status"] != "CERTIFIED", "missing eigenvalue")

for it in range(1500):
    n = int(rng.integers(1, 8))
    N = int(rng.integers(1, 7))
    k = rng.integers(0, n, N)
    w = np.exp(2j * np.pi * k / n)
    d = int(rng.integers(1, N + 1))
    k0 = int(k[0])
    Pin = np.diag((k == k0).astype(float))
    V = Pin @ (rng.standard_normal((N, d)) + 1j * rng.standard_normal((N, d))) + 10.0 ** -rng.uniform(0, 5) * rng.standard_normal((N, d))
    V = np.linalg.qr(V)[0] @ (np.eye(d) + .3 * rng.random() * rng.standard_normal((d, d)))
    iota = np.linalg.norm(V.conj().T @ V - np.eye(d), 2)
    if iota >= 1:
        continue
    om = np.exp(2j * np.pi * k0 / n)
    Q = np.linalg.qr(V)[0]
    leak = np.linalg.norm((np.eye(N) - Pin) @ Q, 2)
    if n == 1:
        check("L", leak == 0)
        continue
    b = np.linalg.norm(w[:, None] * V - om * V, 2) / ((1 - iota) * 2 * np.sin(np.pi / n))
    check("L", leak <= b * (1 + 1e-10) + 1e-13, f"{leak} {b}")
    control("Lemma L with half the bound", leak > b / 2 * (1 + 1e-10) + 1e-13)

for k, (a, b) in ctrl.items():
    print(f"control {k}: detected {a} of {b}")
    if a == 0:
        viol.append(("control", k))
print("certify_low_energy:", status, " checks:", count)
for v in viol[:10]:
    print("VIOLATION", v)
print("violations:", len(viol))
