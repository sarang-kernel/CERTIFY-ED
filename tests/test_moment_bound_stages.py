"""Stage-by-stage check of the M1 and M5 bounds in exact rationals (round 9 of the review; directed steps since
3.4.0.dev0, docs/proofs/moments_underflow.md).

For two members at K = 3 the test forms the floating-point stages as certified_moments (C-07 Lemma 3) and
certified_chebyshev_moments (C-07b Lemma 7) do since every bound is evaluated one step up per operation, with a replica
written with numpy.nextafter, requires the recorded bound to equal it bit for bit, so that a step changed to rounding to
nearest is seen, and checks every stage against its exact counterpart in Fractions: the error of fl(O x) and of each
application of H or A (exact vectors), the power of the norm bound, the recursion of the error bounds, the per-member
terms and their upward sum, and the moment interval against the exact moment of the binary64 inputs. The scales 1e-160
of H (M1) and 1e-160 and 1e-170 of O put intermediate quantities in or below the subnormal range, where the additive
terms of the products that underflow carry the bounds.
"""
import math
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.sparse as sp

from certify_ed import moments as mo
from certify_ed import spectral_bounds as sb
from certify_ed.fp import U, ULP_MIN, abs_up, exact_dot, exact_sum, max_nnz_per_row, modulus_up, norm2_upper, up


def _case(seed, n, g, cplx, hscale=1.0, oscale=0.5):
    rng = np.random.default_rng(seed)

    def herm(scale):
        A = rng.standard_normal((n, n)) * scale
        if cplx:
            A = A + 1j * rng.standard_normal((n, n)) * scale
        A = A + A.conj().T
        A[np.abs(A) < 0.3 * scale] = 0
        return sp.csr_matrix(A)

    X = rng.standard_normal((n, g)) + (1j * rng.standard_normal((n, g)) if cplx else 0)
    return herm(hscale), herm(oscale), np.linalg.qr(X)[0]


def nx(x):
    return float(np.nextafter(x, np.inf))


def nxd(x):
    return float(np.nextafter(x, -np.inf))


def g_up(m, cplx):
    """Replica of gamma_dot_up."""
    k = m + 4 if cplx else m
    v = nx(k * U / nxd(1.0 - k * U))
    return 2.0 * v if cplx else v


def err_bounds(absB, Z, w, cplx, scale=None, shift=0.0):
    """Replica of moments._apply_error_bounds."""
    n = Z.shape[0]
    kappa = 6.0 if cplx else 1.0
    w1 = w + 1 if scale is not None else w
    d = nxd(1.0 - g_up(w1, False))
    if scale is None:
        rel = g_up(w, cplx)
        a = nx(kappa * w * nx(1.0 + g_up(w, False)))
    else:
        rel = nx(scale * g_up(w + 2, cplx))
        a = nx(nx(nx(nx(scale * (1.0 + 4 * U)) * (kappa * w1)) * nx(1.0 + g_up(w, False))) + kappa)
    a = nx(nx(nx(rel * float(w1)) / d) + a)
    t_add = math.ldexp(nx(nx(math.sqrt(n)) * a), -1075) + ULP_MIN
    out = []
    for i in range(Z.shape[1]):
        m = modulus_up(Z[:, i])
        t = absB @ m
        if scale is not None:
            t = t + shift * m
        v = np.nextafter(np.nextafter(t * rel, np.inf) / d, np.inf)
        out.append(nx(float(norm2_upper(v)) + t_add))
    return out


def sum_up(xs):
    acc = float(xs[0])
    for x in xs[1:]:
        acc = nx(acc + float(x))
    return acc


def Fc(z):
    return (F(float(np.real(z))), F(float(np.imag(z))))


def _rows(A):
    return [[Fc(v) for v in row] for row in A.toarray()]


def _cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _mv(M, v):
    out = []
    for row in M:
        re = im = F(0)
        for a, b in zip(row, v):
            if a[0] or a[1]:
                p = _cmul(a, b)
                re, im = re + p[0], im + p[1]
        out.append((re, im))
    return out


def _vec(z):
    return [Fc(v) for v in z]


def _norm2_sq(u, v):
    """||u - v||^2 exactly (u, v lists of (re, im) Fractions)."""
    return sum((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in zip(u, v))


def _dot_re(u, v):
    """Re <u, v> = Re sum conj(u_k) v_k."""
    return sum(a[0] * b[0] + a[1] * b[1] for a, b in zip(u, v))


def _last_stages(Y, Z, t1, t2, g, proj):
    """The last stages of both bounds as the library forms them: members, their sum, the summation term, the value and
    the bound, each step upward; the bound is checked against the exact value of its argument."""
    vals, absv, members = [], [], []
    for i in range(g):
        v, e = exact_dot(Y[:, i], Z[:, i])
        vals.append(float(np.real(v)))
        absv.append(abs(float(np.real(v))))
        mem = nx(nx(t1[i] + t2[i]) + float(e))
        assert F(mem) >= F(t1[i]) + F(t2[i]) + F(float(e))          # the per-member sum is upward
        members.append(mem)
    fp_terms = sum_up(members)
    total = exact_sum(vals)
    sum_rnd = nx(nx(g_up(g + 1, False) * sum_up(absv)) + nx(U * abs(total)))
    value = total / g
    bound = nx(nx(nx(nx(nx(proj + fp_terms) + sum_rnd) / g) + nx(2 * U * abs(value))) + ULP_MIN)
    exact_arg = F(proj) + sum(F(m) for m in members) + F(g_up(g + 1, False)) * sum(F(a) for a in absv) \
        + F(U) * abs(F(total))
    assert F(bound) >= exact_arg / g + 2 * F(U) * abs(F(value)) + F(ULP_MIN)     # every last step is upward
    return value, bound


M1_CASES = ([(s, c, 1.0, 0.5) for s in range(4) for c in (False, True)]
            + [(0, False, 1e-160, 0.5), (1, True, 1e-160, 0.5), (2, False, 1.0, 5e-159), (3, True, 1.0, 0.5e-170)]
            + [(4, False, 1.0, 0.5, 1e-3, 1e-6), (5, True, 1.0, 0.5, 3e-4, 2e-7)])


@pytest.mark.parametrize("case", M1_CASES)
def test_m1_bound_stages_in_exact_rationals(case):
    """hscale 1e-160 puts the second power of the norm bound in the subnormal range and the third below it (the guard
    of 3.3.0 made M1 INCONCLUSIVE there; since 3.4.0.dev0 the bound holds in any range); oscale 5e-159 and 0.5e-170
    make the products of the bound with ||O|| subnormal or zero. Two cases have s > 0 and eta > 0, so that the
    projector term is pinned too. Every stage is compared with its exact value; the value, the bound, the projector
    term and the interval ends are compared bit for bit."""
    _m1_stages(case)


@pytest.mark.parametrize("cplx", [False, True])
def test_a_subnormal_m1_bound_is_pinned_bit_for_bit(cplx, monkeypatch):
    """An M1 bound is subnormal only without the term T_N of norm2_upper (about 1e-290 or more in every bound): with it
    and the term of exact_dot (fp.TINY_BOUND) set to 0 and ||O|| near 1e-170, where the intervals hold without them
    (tests/test_underflow_observations.py), every bound is subnormal, and the comparison with the replica sees its final
    + ULP_MIN (round 15, mutant M14). The stages are compared with the replica only: the exact errors of the
    intermediate stages need the terms set to 0 here."""
    from certify_ed import fp
    monkeypatch.setattr(fp, "TINY_BOUND", 0.0)
    monkeypatch.setattr(fp, "norm_underflow_term", lambda N: 0.0)
    rec = _m1_stages((0, cplx, 1.0, 0.5e-170), stage_checks=False)
    assert all(0.0 < m["bound"] < 2.0 ** -1022 for m in rec["moments"])


def _m1_stages(case, mats=None, stage_checks=True):
    seed, cplx, hscale, oscale, s_in, eta_in = (tuple(case) + (0.0, 0.0))[:6]
    H, O, X = mats if mats is not None else _case(seed, 7, 2, cplx, hscale, oscale)
    rec = mo.certified_moments(H, O, X, s_in, eta_in, K=3, sum_rules=False)
    st = {s["id"]: s for s in rec["statements"]}
    assert st["M1.moments"]["status"] == "CERTIFIED" and not rec["underflow_check"]["findings"]
    g = X.shape[1]
    wH, wO = max_nnz_per_row(H), max_nnz_per_row(O)
    Hn, On = rec["operator"]["H_norm_upper"], rec["operator"]["O_norm_upper"]
    absO, absH = abs_up(O), abs_up(H)
    Hf, Of = _rows(H), _rows(O)
    Y = O @ X
    yex = [_mv(Of, _vec(X[:, i])) for i in range(g)]                   # O x_i exactly
    e_y = err_bounds(absO, X, wO, cplx)
    for i in range(g * stage_checks):
        assert F(e_y[i]) ** 2 >= _norm2_sq(_vec(Y[:, i]), yex[i])       # Lemma V for fl(O x)
    yn = [float(norm2_upper(Y[:, i])) for i in range(g)]
    s_, eta_ = rec["state"]["sin_theta_bound"], rec["state"]["eta_used"]
    proj_norm1 = 0.0 if s_ == 0.0 and eta_ == 0.0 else nx(nx(2.0 * g * s_) + nx(float(g) * eta_))
    Z, D, Hk = Y.copy(), [0.0] * g, 1.0
    zex = [_vec(Y[:, i]) for i in range(g)]                             # H^k y_hat exactly
    for k in range(4):
        if k:
            eps = err_bounds(absH, Z, wH, cplx)
            hz = [_mv(Hf, _vec(Z[:, i])) for i in range(g)]
            Z = H @ Z
            for i in range(g * stage_checks):
                assert F(eps[i]) ** 2 >= _norm2_sq(_vec(Z[:, i]), hz[i])  # Lemma V for fl(H z)
            Dn = [nx(nx(Hn * D[i]) + eps[i]) for i in range(g)]
            for i in range(g):
                assert F(Dn[i]) >= F(Hn) * F(D[i]) + F(eps[i])           # the recursion of D, upward
            D = Dn
            zex = [_mv(Hf, z) for z in zex]
            Hk = float(up(Hk * Hn)) + ULP_MIN
        for i in range(g * stage_checks):
            assert F(D[i]) ** 2 >= _norm2_sq(_vec(Z[:, i]), zex[i])     # D_k >= ||z_k - H^k y_hat||
        assert F(Hk) >= F(Hn) ** k                                      # the power of the norm bound, upward
        t1 = [nx(nx(Hk * nx(2 * yn[i] + e_y[i])) * e_y[i]) for i in range(g)]
        t2 = [nx(yn[i] * D[i]) for i in range(g)]
        for i in range(g):
            assert F(t1[i]) >= F(Hn) ** k * (2 * F(yn[i]) + F(e_y[i])) * F(e_y[i])
            assert F(t2[i]) >= F(yn[i]) * F(D[i])
        proj = 0.0 if proj_norm1 == 0.0 else nx(nx(nx(proj_norm1 * On) * On) * Hk)
        value, bound = _last_stages(Y, Z, t1, t2, g, proj)
        m = rec["moments"][k]
        assert (m["value"], m["bound"]) == (value, bound), (k, m["value"], value, m["bound"], bound)
        assert m["interval"] == [nxd(value - bound), nx(value + bound)]           # the interval ends, outward
        assert m["terms"]["projector"] == (0.0 if proj == 0.0 else nx(proj / g))
        assert m["M_norm_upper"] == nx(nx(On * On) * Hk), (k, m["M_norm_upper"], Hk)    # pins the power itself
        exact = sum(_dot_re(y, z) for y, z in zip(yex, [_mv_pow(Hf, y, k) for y in yex])) / g
        assert F(m["interval"][0]) <= exact <= F(m["interval"][1]), (k, m["interval"], float(exact))
    return rec


def _mv_pow(M, v, k):
    for _ in range(k):
        v = _mv(M, v)
    return v


M5_CASES = ([(s, c, 0.5) for s in range(4) for c in (False, True)] + [(0, False, 5e-160), (1, True, 0.5e-170)]
            + [(4, False, 0.5, 1e-3, 1e-6), (5, True, 0.5, 3e-4, 2e-7)])


@pytest.mark.parametrize("case", M5_CASES)
def test_m5_bound_stages_in_exact_rationals(case):
    """As the M1 test for M5; two cases have s > 0 and eta > 0, which pins the projector term."""
    seed, cplx, oscale, s_in, eta_in = (tuple(case) + (0.0, 0.0))[:5]
    H, O, X = _case(100 + seed, 7, 2, cplx, 1.0, oscale)
    rec = sb.certified_chebyshev_moments(H, O, X, s_in, eta_in, K=3)
    g = X.shape[1]
    ch = rec["chebyshev"]
    c, sc = ch["center"], ch["scale"]
    wH, wO = max_nnz_per_row(H), max_nnz_per_row(O)
    absO, absH = abs_up(O), abs_up(H)
    On = rec["operator"]["O_norm_upper"]
    Hf, Of, cf, sf = _rows(H), _rows(O), F(c), F(sc)
    Y = O @ X
    yex = [_mv(Of, _vec(X[:, i])) for i in range(g)]
    e_y = err_bounds(absO, X, wO, cplx)
    yn = [float(norm2_upper(Y[:, i])) for i in range(g)]
    s_, eta_ = rec["state"]["sin_theta_bound"], rec["state"]["eta_used"]
    proj = 0.0 if s_ == 0.0 and eta_ == 0.0 else nx(nx(nx(nx(2.0 * g * s_) + nx(float(g) * eta_)) * On) * On)
    step1 = [nx(nx(2 * yn[i] + e_y[i]) * e_y[i]) for i in range(g)]
    for i in range(g):
        assert F(step1[i]) >= (2 * F(yn[i]) + F(e_y[i])) * F(e_y[i])

    def A_exact(v):
        return [((a[0] - cf * b[0]) * sf, (a[1] - cf * b[1]) * sf) for a, b in zip(_mv(Hf, v), v)]

    u_q = nx(U / nxd(1.0 - U))
    Zm, Z, S, E = None, Y.copy(), [0.0] * g, [0.0] * g
    tex_m, tex = None, [_vec(Y[:, i]) for i in range(g)]                # T_j(A) y_hat exactly
    for j in range(4):
        if j == 1:
            delta = err_bounds(absH, Z, wH, cplx, scale=sc, shift=abs(c))
            az = [A_exact(_vec(Z[:, i])) for i in range(g)]
            Zm, Z = Z, ((H @ Z) - c * Z) * sc
            for i in range(g):
                assert F(delta[i]) ** 2 >= _norm2_sq(_vec(Z[:, i]), az[i])   # Lemma W for fl(A z)
            tex_m, tex = tex, [A_exact(t) for t in tex]
        elif j >= 2:
            W = ((H @ Z) - c * Z) * sc
            eps = err_bounds(absH, Z, wH, cplx, scale=sc, shift=abs(c))
            az = [A_exact(_vec(Z[:, i])) for i in range(g)]
            for i in range(g):
                assert F(eps[i]) ** 2 >= _norm2_sq(_vec(W[:, i]), az[i])     # Lemma W for fl(A z)
            Zn = 2.0 * W - Zm
            zn = [float(norm2_upper(Zn[:, i])) for i in range(g)]
            delta = [nx(2.0 * eps[i] + nx(u_q * zn[i])) for i in range(g)]
            for i in range(g):                                            # the local error, upward
                assert F(delta[i]) >= 2 * F(eps[i]) + F(U) / (1 - F(U)) * F(zn[i])
            Zm, Z = Z, Zn
            tex_m, tex = tex, [[(2 * a[0] - b[0], 2 * a[1] - b[1]) for a, b in zip(A_exact(t), tm)]
                               for t, tm in zip(tex, tex_m)]
        if j >= 1:
            Sn = [nx(S[i] + delta[i]) for i in range(g)]
            En = [nx(E[i] + Sn[i]) for i in range(g)]
            for i in range(g):                                            # the two accumulations, upward
                assert F(Sn[i]) >= F(S[i]) + F(delta[i]) and F(En[i]) >= F(E[i]) + F(Sn[i])
            S, E = Sn, En
        for i in range(g):
            assert F(E[i]) ** 2 >= _norm2_sq(_vec(Z[:, i]), tex[i])        # E_j >= ||z_j - T_j(A) y_hat||
        t2 = [nx(yn[i] * E[i]) for i in range(g)]
        for i in range(g):
            assert F(t2[i]) >= F(yn[i]) * F(E[i])
        value, bound = _last_stages(Y, Z, step1, t2, g, proj)
        m = ch["moments"][j]
        assert (m["value"], m["bound"]) == (value, bound), (j, m["value"], value, m["bound"], bound)
        lo = nxd(value - bound)
        assert m["interval"] == [lo, nx(value + bound)]
        assert m["terms"]["projector"] == (0.0 if proj == 0.0 else nx(proj / g))
        exact = sum(_dot_re(y, t) for y, t in zip(yex, _cheb_exact(Hf, cf, sf, yex, j))) / g
        assert F(m["interval"][0]) <= exact <= F(m["interval"][1]), (j, m["interval"], float(exact))


def _cheb_exact(Hf, cf, sf, ys, j):
    """T_j(A) y exactly for each y (A = (H - c) s)."""
    def A(v):
        return [((a[0] - cf * b[0]) * sf, (a[1] - cf * b[1]) * sf) for a, b in zip(_mv(Hf, v), v)]
    out = []
    for y in ys:
        zm, z = None, y
        for k in range(1, j + 1):
            if k == 1:
                zm, z = z, A(z)
            else:
                zm, z = z, [(2 * a[0] - b[0], 2 * a[1] - b[1]) for a, b in zip(A(z), zm)]
        out.append(z)
    return out


def test_plain_operations_in_place_of_the_upward_ones_are_seen(monkeypatch):
    """Negative control: with np.add in place of add_up, or np.multiply in place of mul_up, in both modules the
    bit-for-bit comparison fails."""
    for name, plain in (("add_up", np.add), ("mul_up", np.multiply)):
        with monkeypatch.context() as mp:
            mp.setattr(mo, name, plain)
            mp.setattr(sb, name, plain)
            with pytest.raises(AssertionError):
                _m1_stages((0, False, 1.0, 0.5))
            with pytest.raises(AssertionError):
                test_m5_bound_stages_in_exact_rationals((0, False, 0.5))


@pytest.mark.parametrize("hscale,K", [(1e-100, 3), (1e-140, 2)])
def test_no_norm_power_scan_since_the_accounting_holds_in_any_range(hscale, K):
    """3.3.0 made M1 INCONCLUSIVE (UNDERFLOW_RISK) when a bound h_k on ||H||^k fell below 2^-900; since 3.4.0.dev0 the
    intermediate quantities need no such hypothesis (docs/proofs/moments_underflow.md), and M1 is CERTIFIED with the
    exact moments inside their intervals."""
    H, O, X = _case(0, 7, 2, False, hscale)
    rec = mo.certified_moments(H, O, X, 0.0, 0.0, K=K, sum_rules=False)
    assert not rec["underflow_check"]["findings"]
    assert {s["id"]: s["status"] for s in rec["statements"]}["M1.moments"] == "CERTIFIED"
    Hf, Of = _rows(H), _rows(O)
    yex = [_mv(Of, _vec(X[:, i])) for i in range(2)]
    for k, m in enumerate(rec["moments"]):
        exact = sum(_dot_re(y, _mv_pow(Hf, y, k)) for y in yex) / 2
        assert F(m["interval"][0]) <= exact <= F(m["interval"][1])


def test_an_infinite_modulus_meeting_a_zero_component_gives_inf_not_nan():
    """A complex entry b with |b| near the top of the range has the upper modulus inf; meeting z_j = 0 the computed
    |B| m has the term inf * 0 = nan, which is no bound (Lemma V of docs/proofs/moments_underflow.md: the result is inf
    or at least the error), while fl(B z) is finite."""
    big = float(np.finfo(float).max) / math.sqrt(2.0)
    B = sp.csr_matrix(np.array([[complex(big, big), 1.0], [1.0, 0.0]]))
    Z = np.array([[0.0], [1.0]])
    assert np.all(np.isfinite((B @ Z).ravel()))
    for kw in ({}, {"scale": 0.5, "shift_abs": 0.0}):
        assert mo._apply_error_bounds(abs_up(B), Z, 2, True, **kw)[0] == math.inf


def test_declared_spectral_bounds_are_converted_outward():
    """H = [[0, 1], [1, 2]] has the eigenvalues 1 -+ sqrt(2). The declared bounds L, U (Decimals of 40 digits, rounded
    outward) round to nearest across the eigenvalues, so float(L) and float(U) are no bounds; chebyshev_interval
    converts them outward (Lemma M5 of docs/proofs/moments_underflow.md), and its interval contains [L, U]."""
    import decimal
    H = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 2.0]]))
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        r = decimal.Decimal(2).sqrt()
        L = (1 - r).quantize(decimal.Decimal("1e-40"), rounding=decimal.ROUND_FLOOR)
        U = (1 + r).quantize(decimal.Decimal("1e-40"), rounding=decimal.ROUND_CEILING)
    assert F(float(L)) > F(L) and F(float(U)) < F(U)
    lo, hi = sb.chebyshev_interval(H, lower=L, upper=U)["interval"]
    assert F(lo) <= F(L) and F(hi) >= F(U)
    with pytest.raises(ValueError):
        sb.chebyshev_interval(H, lower=float("nan"))
    for bad in (float("nan"), complex(3.0, 1.0), decimal.Decimal("NaN")):      # an invalid declared upper bound
        with pytest.raises(ValueError):
            sb.chebyshev_interval(H, upper=bad)


def test_the_projector_term_is_exactly_zero_for_s_and_eta_zero():
    """With s = eta = 0 the projector term is 0 exactly (a product with an exact zero is exact); one step up per product
    would make it ULP_MIN ||O||^2 h_k, a multiple of 1e-24 for ||O|| near 1e150 (about 1e276 for 1e300)."""
    H = sp.csr_matrix(np.diag([1.0, 2.0, 3.0]))
    O = sp.csr_matrix(np.diag([1e150, 1.0, 1.0]))
    X = np.eye(3)[:, 1:2]
    rec = mo.certified_moments(H, O, X, 0.0, 0.0, K=2, sum_rules=False)
    assert all(m["terms"]["projector"] == 0.0 for m in rec["moments"])
    rec5 = sb.certified_chebyshev_moments(H, O, X, 0.0, 0.0, K=2)
    assert all(m["terms"]["projector"] == 0.0 for m in rec5["chebyshev"]["moments"])
    rec = mo.certified_moments(H, O, X, 2.0 ** -60, 0.0, K=2, sum_rules=False)
    assert all(m["terms"]["projector"] > 0.0 for m in rec["moments"])


def test_the_additive_term_covers_products_that_underflow_without_t_n(monkeypatch):
    """Lemma V with the term T_N of norm2_upper removed (it dominates the additive term in the library, finding R-7 of
    the first independent re-derivation): every product of B z underflows, and umin_term(sqrt(n) a) alone covers the
    exact error; with umin_term set to 0 as well, the bound falls below it in some cases."""
    from certify_ed import fp
    monkeypatch.setattr(fp, "norm_underflow_term", lambda *a, **k: 0.0)
    rng = np.random.default_rng(1)
    missed_without = 0
    for _ in range(60):
        n = int(rng.integers(3, 7))
        B = rng.standard_normal((n, n)) * 2.0 ** -float(rng.integers(520, 560))
        B[rng.random((n, n)) < 0.4] = 0
        Z = rng.standard_normal((n, 1)) * 2.0 ** -float(rng.integers(500, 530))
        Bs = sp.csr_matrix(B)
        w = max(int(np.diff(Bs.indptr).max()), 1)
        fz = (Bs @ Z).ravel()
        err2 = sum((F(float(fz[i])) - sum(F(float(B[i, j])) * F(float(Z[j, 0])) for j in range(n))) ** 2
                   for i in range(n))
        assert F(float(mo._apply_error_bounds(abs_up(Bs), Z, w, False)[0])) ** 2 >= err2
        with monkeypatch.context() as m:
            m.setattr(mo, "umin_term", lambda c: 0.0)
            missed_without += F(float(mo._apply_error_bounds(abs_up(Bs), Z, w, False)[0])) ** 2 < err2
    assert missed_without > 0


def test_dimensions_above_the_guard_range_are_inconclusive(monkeypatch):
    """Lemmas V, W, M1 and M5 hold for n and the row widths up to fp.GUARD_RANGE_MAX = 2^26. Above it M1 to M3 and
    M5 are INCONCLUSIVE with reason code FP_GUARD_RANGE and no bound is formed; the limit is read at call time, so it is
    lowered here instead of building a matrix of 2^26 + 1 rows."""
    from certify_ed import fp
    H, O, X = _case(0, 7, 2, False)
    monkeypatch.setattr(fp, "GUARD_RANGE_MAX", 6)
    rec = mo.certified_moments(H, O, X, 0.0, 0.0, K=2)
    st = {s["id"]: s for s in rec["statements"]}
    for sid in ("M1.moments", "M2.sum_rule_zeroth", "M3.sum_rule_first"):
        assert st[sid]["status"] == "INCONCLUSIVE" and "2^26" in st[sid]["summary"]
    assert rec["guard_range"]["findings"][0]["value"] == 7 and "moments" not in rec
    rec5 = sb.certified_chebyshev_moments(H, O, X, 0.0, 0.0, K=4)
    assert rec5["statements"][0]["status"] == "INCONCLUSIVE" and rec5["guard_range"]["findings"][0]["value"] == 7
