"""Adversarial search for docs/proofs/c12_labels.md (Lemmas L and D, Corollary C12) and for fp.lower_float,
davis_kahan.symmetry_label_bound and approximate_symmetry_label.

Written from the statement and the code, without the repository's verify scripts; every comparison is in exact rational
arithmetic (fractions).
  L  lower_float: the greatest binary64 number <= x, for floats, integers, Fractions, Decimals, NumPy scalars, the ends of
     the range, subnormal numbers, +-inf; the refused objects;
  D  symmetry_label_bound >= (2s + 2s^2 + eta) S + gamma S_r (1 + eta) g (1 + 4u) + 10 g^2 u S_r (1 + eta) + c / sep, with
     gamma the exact constant, over all magnitudes, eta = 0, eta = pred(1), c = 0, subnormal and huge sep, Fractions;
     the refusals (negative arguments, eta >= 1, sep <= 0, nan);
  C  Corollary C12 for g = 1 (no eigensolver enters): the computed label x^T S x of a diagonal S against the nearest
     eigenvalue of S, for exact symmetries, short vectors and small entries; the subnormal operator is INCONCLUSIVE;
  R  the refusals of approximate_symmetry_label.
Negative controls: each weakened evaluation must fail at least once, else the script reports a violation.
Seed fixed. Run from the repository root: PYTHONPATH=. python FILE"""
import math
from decimal import Decimal
from fractions import Fraction as F
import numpy as np
from certify_ed.davis_kahan import approximate_symmetry_label, symmetry_label_bound
from certify_ed.eigenspace import EigenspaceCertificate
from certify_ed.fp import lower_float

rng = np.random.default_rng(31012)
u = F(1, 2 ** 53)
OM = float(np.finfo(float).max)
viol, count, ctrl = [], {}, {}


def check(part, ok, msg=""):
    count[part] = count.get(part, 0) + 1
    if not ok:
        viol.append((part, msg))


def control(name, detected):
    a, b = ctrl.get(name, (0, 0))
    ctrl[name] = (a + bool(detected), b + 1)


def any_float():
    return float(np.ldexp(rng.uniform(-1, 1), int(rng.integers(-1080, 1025))))


for it in range(60000):
    f = any_float()
    if not math.isfinite(f):
        continue
    k = it % 7
    if k == 0:
        x, v = f, F(f)
    elif k == 1:
        x = v = F(f) + F(int(rng.integers(-9, 10)), 7) * F(2) ** int(rng.integers(-1100, 971))
    elif k == 2:
        x = Decimal(int(rng.integers(-10 ** 18, 10 ** 18))).scaleb(int(rng.integers(-345, 292)))
        v = F(x)
    elif k == 3:
        x = int(rng.integers(-2 ** 62, 2 ** 62)) * 2 ** int(rng.integers(0, 990)) + int(rng.integers(-3, 4))
        v = F(x)
    elif k == 4:
        x = np.int64(rng.integers(-2 ** 63, 2 ** 63 - 1, endpoint=True))
        v = F(int(x))
    elif k == 5:
        x = np.float32(rng.standard_normal())
        v = F(float(x))
    else:
        x = v = rng.choice([-1, 1]) * F(OM) + int(rng.integers(-2, 3)) * F(2) ** 969
        x = v = F(int(v))
    f, ok = lower_float(x)
    if f == -math.inf:
        good = v < -F(OM)
    else:
        nx = float(np.nextafter(f, np.inf))
        good = F(f) <= v and (nx == math.inf or F(nx) > v)
    check("L", ok and good, f"{x!r} {f!r}")
    if k in (1, 2, 3) and abs(v) < F(OM):
        control("float() in place of lower_float", F(float(v)) > v)
for x in (math.nan, True, np.bool_(False), "1", 1j, None, np.timedelta64(3, "s"), Decimal("NaN")):
    check("L refused", lower_float(x) == (-math.inf, False), repr(x))
check("L ends", lower_float(math.inf) == (math.inf, True) and lower_float(-math.inf) == (-math.inf, True)
      and lower_float(np.int64(-2 ** 63)) == (-2.0 ** 63, True) and math.copysign(1, lower_float(0)[0]) == 1)


def gam(m, cplx):
    m = m + 4 if cplx else m
    g = F(m) * u / (1 - F(m) * u)
    return 2 * g if cplx else g


def exact(s, e, S, Sr, c, sep, g, n, w, cplx):
    s, e, S, Sr, c, sep = map(F, (s, e, S, Sr, c, sep))
    return ((2 * s + 2 * s * s + e) * S + gam(w + n + 4, cplx) * Sr * (1 + e) * g * (1 + 4 * u)
            + 10 * g * g * u * Sr * (1 + e) + c / sep)


def pos(regime):
    if regime == 0:
        return float(rng.random())
    if regime == 1:
        return float(np.ldexp(rng.random(), int(rng.integers(-1074, -1000))))
    if regime == 2:
        return float(np.ldexp(rng.random(), int(rng.integers(900, 1024))))
    return float(np.ldexp(rng.random(), int(rng.integers(-1074, 1024))))


for it in range(60000):
    R = it % 6
    cplx, g, n = bool(rng.random() < .5), int(rng.integers(1, 65)), int(10 ** rng.uniform(0, 7.5))
    w = int(rng.integers(1, min(n, 200) + 1))
    r = R if R < 4 else 0
    s, S, c, sep = (pos(r) for _ in range(4))
    e = float(rng.choice([0.0, 2.0 ** -53, 1 - 2.0 ** -53, rng.random() * .999, 2.0 ** -1074]))
    if R == 4:
        s, c, e = 0.0, 0.0, 0.0
    Sr = S * float(rng.choice([1, 1, 2, 4]))
    if not math.isfinite(Sr) or sep == 0:
        continue
    a = [s, e, S, c, sep, Sr]
    if R == 5:                                                   # Fractions between binary64 numbers
        a = [F(x) * (1 + F(int(rng.integers(0, 7)), 7 * 2 ** 54)) for x in a]
        a[1] = min(a[1], 1 - u)
    t = symmetry_label_bound(a[0], a[1], a[2], a[3], a[4], g, n, w, cplx, S_round=a[5])
    D = exact(a[0], a[1], a[2], a[5], a[3], a[4], g, n, w, cplx)
    check("D", t["valid"] and F(t["separation"]) <= F(a[4]) and (t["bound"] == math.inf or F(t["bound"]) >= D), f"{a} {g} {n} {w}")
    if t["bound"] != math.inf:
        if R in (0, 4):
            check("D not much larger", F(t["bound"]) <= D * (1 + 40 * u), f"{a}")
            m = w + n + (8 if cplx else 4)
            gm = m * 2.0 ** -53 / (1 - m * 2.0 ** -53) * (2 if cplx else 1)
            near = ((2 * s + 2 * s * s + e) * S + gm * Sr * (1 + e) * g + 10.0 * g * g * 2.0 ** -53 * Sr * (1 + e)) + c / sep
            control("evaluation rounded to nearest", F(near) < D)
            control("rounding term with n in place of n + w + 4", F(t["bound"]) - (gam(w + n + 4, cplx) - gam(n, cplx)) * F(Sr) * g < D)
        if R in (1, 3) and c > 0:
            control("quotient c / sep rounded to nearest", math.isfinite(c / sep) and F(c / sep) < F(c) / F(sep))
for bad in ((-1e-300, 0, 1, 0, 1), (0, -1e-300, 1, 0, 1), (0, 0, -1, 0, 1), (0, 0, 1, -1, 1), (0, 1.0, 1, 0, 1),
            (0, 1 - F(1, 2 ** 60), 1, 0, 1), (math.nan, 0, 1, 0, 1), (0, 0, 1, 0, math.nan), (0, 0, 1, 0, "1")):
    t = symmetry_label_bound(*bad, 1, 1, 1, False)
    check("D refused", not t["valid"] and t["bound"] == math.inf, str(bad))
for sep in (0.0, -1.0, -math.inf, F(1, 10 ** 400), -F(1, 10 ** 400)):
    t = symmetry_label_bound(0, 0, 1, 0, sep, 1, 1, 1, False)
    check("D no separation", t["valid"] and t["bound"] == math.inf, str(sep))


def ecert(s, eta, sep=1.0):
    return EigenspaceCertificate([0], [0.0], sep, 0.0, eta, s, 0.0)


# C: S = diag(d) commutes with A = diag(a) (c = 0). x has its large part on the entries with the label d_0
for it in range(4000):
    n = int(rng.integers(1, 9))
    d = rng.choice([1.0, 1.0 + 2.0 ** -30, 1 / 3, -2.0, 1e-250], n) * 10.0 ** rng.integers(-3, 4)
    same = d == d[0]
    lk = 10.0 ** -rng.uniform(1, 17)
    x = np.where(same, rng.standard_normal(n), lk * rng.standard_normal(n))
    x = x / np.linalg.norm(x) * float(rng.choice([1, 1, .8, 1.1]))
    xf = [F(float(v)) for v in x]
    nn = sum(v * v for v in xf)
    if abs(nn - 1) >= F(9, 10):
        continue
    out = sum(v * v for v, k in zip(xf, same) if not k) / nn
    s = float(np.nextafter(math.sqrt(float(out)) * (1 + 1e-15), np.inf)) if out else 0.0
    eta = float(np.nextafter(float(abs(nn - 1)), np.inf))
    if s >= 1:
        continue
    r = approximate_symmetry_label(ecert(s, eta), x[:, None], np.diag(d), "S", 0.0)
    far = min(abs(F(r["estimates"][0]) - F(float(v))) for v in d)
    check("C", r["status"] == "CERTIFIED-INTERVALS" and far <= F(r["bound"]), f"{float(far)} {r['bound']}")
    control("label bound without the eta part", far > F(r["bound"]) - F(eta) * F(r["S_norm_bound"]))
x = np.full((256, 1), 1 / 16)
r = approximate_symmetry_label(ecert(0.0, 0.0), x, np.eye(256) * (5000 * 2.0 ** -1074), "S", 0.0)
check("C subnormal", r["status"] == "INCONCLUSIVE" and r["reason_code"] == "UNDERFLOW_RISK")
r = approximate_symmetry_label(ecert(0.0, 0.0), x, np.eye(256) * (5000 * 2.0 ** -1074), "S", 0.0, underflow_check=False)
control("scan omitted for a subnormal S", abs(F(r["estimates"][0]) - F(5000 * 2.0 ** -1074)) > F(r["bound"]))

I2, x2 = np.eye(2), np.eye(2)[:, :1]
for S, kw, c, ec in ((np.array([[0, 1.0], [2, 0]]), {}, 0.0, ecert(0, 0)), (np.array([[0, 2j], [-2j, 0]]), {"S_norm": 1.0}, 0.0, ecert(0, 0)),
                     (I2, {}, -1.0, ecert(0, 0)), (I2, {}, math.nan, ecert(0, 0)), (I2, {}, math.inf, ecert(0, 0)),
                     (I2, {}, 0.0, ecert(0, 0, 0.0)), (I2, {}, 0.0, ecert(0, 0, -1.0)), (I2, {}, 0.0, ecert(0, 1.0)),
                     (I2, {}, 0.0, ecert(math.nan, 0)), (I2, {"S_norm": math.inf}, 0.0, ecert(0, 0)), (I2 * np.inf, {}, 0.0, ecert(0, 0))):
    with np.errstate(all="ignore"):
        r = approximate_symmetry_label(ec, x2, S, "S", c, lattice=1.0, **kw)
    check("R", not r["status"].startswith("CERTIFIED") and r["bound"] == math.inf, r["status"])

for k, (a, b) in ctrl.items():
    print(f"control {k}: detected {a} of {b}")
    if a == 0:
        viol.append(("control", k))
print("checks:", count)
for v in viol[:10]:
    print("VIOLATION", v)
print("violations:", len(viol))
