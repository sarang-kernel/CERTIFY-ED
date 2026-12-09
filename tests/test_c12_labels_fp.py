"""The C-12 label bound evaluated upward and the checks of approximate_symmetry_label (3.3.1.dev0;
docs/proofs/c12_labels.md, UNVERIFIED until Sarang's check, D-12).

Checked in exact rational arithmetic (fractions.Fraction): fp.lower_float (Lemma L), davis_kahan.symmetry_label_bound
(Lemma D: at least the exact D at the given arguments), and a replica written with numpy.nextafter that pins every
step bit for bit; the record of approximate_symmetry_label (the exact Hermitian test, the refusal of a given norm and
of a commutator bound, the infinity norm in the rounding term, the record fields).
"""
import decimal
import json
import math
from fractions import Fraction as F

import numpy as np
import pytest
import scipy.sparse as sp

from certify_ed.davis_kahan import approximate_symmetry_label, symmetry_label_bound
from certify_ed.eigenspace import EigenspaceCertificate
from certify_ed.fp import inf_norm_upper, lower_float

U = 2.0 ** -53
UF = F(1, 2 ** 53)
OMEGA = float(np.finfo(float).max)
TINY = 2.0 ** -1074


def _hi(v):
    return float(np.nextafter(v, np.inf))


def _lo(v):
    return float(np.nextafter(v, -np.inf))


def _replica(s, eta, S, Sr, c, JL, JU, sep, g, n, w, cplx):
    """The evaluation of Lemma D for binary64 arguments, one numpy.nextafter per operation; returns the terms as
    symmetry_label_bound names them (geometric, rounding, symmetry, gamma_0, width, bound)."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        w_hi = _hi(JU - JL)
        w_lo = max(_lo(JU - JL), 0.0)
        g0 = _lo(sep + _lo(w_lo * 0.5))
        out = {"geometric": math.inf, "rounding": math.inf, "symmetry": math.inf, "gamma_0": g0, "width": w_hi,
               "bound": math.inf}
        if not g0 > 0:
            return out
        one = _hi(1.0 + eta)
        geom = _hi(_hi(_hi(2.0 * s + _hi(2.0 * s * s)) + eta) * S)
        m = w + n + 4 + (4 if cplx else 0)
        gam = _hi(m * U / _lo(1.0 - m * U)) * (2.0 if cplx else 1.0)
        rnd = _hi(_hi(_hi(_hi(gam * Sr) * one) * float(g)) * (1.0 + 4 * U))
        rnd = _hi(rnd + _hi(_hi(10.0 * g * g * U * Sr) * one))
        sym = _hi(_hi(c + _hi(S * _hi(w_hi * 0.5))) / g0)
        D = _hi(_hi(geom + rnd) + sym)
    out.update(geometric=geom, rounding=rnd, symmetry=sym, bound=D if math.isfinite(D) else math.inf)
    return out


def _exact(s, eta, S, Sr, c, JL, JU, sep, g, n, w, cplx):
    """D at the given arguments in rationals, gamma_0 = sep + w/2 exact; None when gamma_0 <= 0."""
    s, eta, S, Sr, c, JL, JU, sep = (F(x) if not isinstance(x, decimal.Decimal) else F(x)
                                     for x in (s, eta, S, Sr, c, JL, JU, sep))
    width = JU - JL
    g0 = sep + width / 2
    if g0 <= 0:
        return None
    m = w + n + 4 + (4 if cplx else 0)
    gam = F(m) * UF / (1 - F(m) * UF) * (2 if cplx else 1)
    rnd = gam * Sr * (1 + eta) * g * (1 + 4 * UF) + 10 * g * g * UF * Sr * (1 + eta)
    return (2 * s + 2 * s * s + eta) * S + rnd + (c + S * width / 2) / g0


def _args(rng, regime):
    """One argument set in one of five regimes: ordinary, tiny (subnormal products), huge (near the top), mixed, and
    one in which the rounding term decides the bound (s = eta = c = 0, J of width 0, S_r above S)."""
    g = int(rng.integers(1, 9))
    n = int(rng.integers(g, 5000))
    w = int(rng.integers(1, n + 1))
    cplx = bool(rng.integers(0, 2))
    if regime == 0:
        s, eta = rng.uniform(0, 0.3), float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-60, -5))))
        S = rng.uniform(0.1, 10.0)
        c = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-60, -2))))
        JL = rng.uniform(-5, 5)
        JU = JL + float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-50, -3))))
        sep = rng.uniform(1e-3, 1.0)
    elif regime == 1:
        s, eta = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, -500)))), 0.0
        S = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, -900))))
        c = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, -1000))))
        JL = float(np.ldexp(rng.uniform(-1, 1), int(rng.integers(-1074, -1000))))
        JU = JL + float(np.ldexp(1.0, -1074)) * int(rng.integers(0, 50))
        sep = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, -1000))))
    elif regime == 2:
        s, eta = rng.uniform(0, 0.9), rng.uniform(0, 0.9)
        S = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(900, 1023))))
        c = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(0, 1023))))
        JL = -float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(0, 1022))))
        JU = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(0, 1022))))
        sep = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, 1022))))
    elif regime == 3:
        s = 0.0 if rng.integers(0, 2) else rng.uniform(0, 1)
        eta = float(np.nextafter(1.0, 0.0)) if rng.integers(0, 4) == 0 else rng.uniform(0, 1)
        S = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, 1023))))
        c = 0.0 if rng.integers(0, 2) else float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, 1023))))
        JL = rng.uniform(-1, 1)
        JU = JL if rng.integers(0, 3) == 0 else float(np.nextafter(JL, np.inf))
        sep = float(np.ldexp(rng.uniform(0.5, 1), int(rng.integers(-1074, 10))))
    else:                                                  # the rounding term decides the bound
        g = int(rng.integers(1, 65))
        n = int(rng.integers(g, 10 ** 6))
        w = int(rng.integers(1, n + 1))
        s = eta = c = 0.0
        S = rng.uniform(0.1, 10.0)
        JL = JU = rng.uniform(-5, 5)
        sep = rng.uniform(0.5, 1e3)
        return s, eta, S, _hi(S * rng.uniform(1.0, 4.0)), c, JL, JU, sep, g, n, w, cplx
    Sr = S if rng.integers(0, 2) else _hi(S * rng.uniform(1.0, 4.0)) if S < 2.0 ** 1020 else S
    return s, eta, S, Sr, c, JL, JU, sep, g, n, w, cplx


def test_the_bound_is_at_least_the_exact_expression_and_pinned_step_by_step():
    """Lemma D on 500 seeded argument sets in five regimes: every term of the library (geometric, rounding, symmetry,
    gamma_0, width and the bound) equals the replica's bit for bit, and the bound is +inf or at least the exact D
    (gamma_0 exact, not the computed one); its gamma_0 is at most the exact sep + w/2. In the fifth regime the rounding
    term is most of the bound, so a change to it reaches the sum."""
    rng = np.random.default_rng(12)
    infs = decided = 0
    for k in range(500):
        a = _args(rng, k % 5)
        s, eta, S, Sr, c, JL, JU, sep, g, n, w, cplx = a
        with np.errstate(over="ignore", invalid="ignore"):          # the huge regime overflows to +inf (M-RN)
            t = symmetry_label_bound(s, eta, S, c, JL, JU, sep, g, n, w, cplx, S_round=Sr)
        rep = _replica(*a)
        for key in ("geometric", "rounding", "symmetry", "gamma_0", "width", "bound"):
            assert t[key] == rep[key] or (math.isnan(t[key]) and math.isnan(rep[key])), (k, key, a, t, rep)
        if k % 5 == 4:
            decided += t["rounding"] > 0.5 * t["bound"]
        ex = _exact(*a)
        if ex is None:
            assert t["bound"] == math.inf
            continue
        if t["gamma_0"] > 0:
            assert F(t["gamma_0"]) <= F(sep) + (F(JU) - F(JL)) / 2
        infs += t["bound"] == math.inf
        assert t["bound"] == math.inf or F(t["bound"]) >= ex, (k, a)
    assert infs < 200 and decided == 100


def test_the_arguments_are_converted_outward():
    """Fractions and Decimals that float() rounds the wrong way: s, eta, S, c, the upper end of J upward; the lower end
    of J and sep downward; the bound is at least the exact D at the given values. A sep and a lower end of J just
    beside a binary64 number, where float() rounds the wrong way: gamma_0 <= sep + w/2 and the width >= JU - JL."""
    s, eta, S, Sr, c = F(1, 10), F(1, 10 ** 13), F(7, 5), F(10, 3), F(1, 10 ** 9)
    JL, JU, sep = F(-7, 5), decimal.Decimal("-1.3999999"), F(1, 3)
    t = symmetry_label_bound(s, eta, S, c, JL, JU, sep, 2, 40, 3, False, S_round=Sr)
    assert t["valid"] and F(t["bound"]) >= _exact(s, eta, S, Sr, c, JL, JU, sep, 2, 40, 3, False)
    assert F(t["gamma_0"]) <= sep + (F(JU) - JL) / 2 and F(t["width"]) >= F(JU) - JL
    y = 1 / 3                                                        # binary64, ulp 2^-54
    sep = F(y) + F(y) / 2 ** 80                                      # an upward conversion gives succ(y)
    JU = 5 * 2.0 ** -56                                              # w/2 = 0.625 ulp: succ(y) + w/2 rounds up
    t = symmetry_label_bound(0.0, 0.0, 1.0, 0.0, 0.0, JU, sep, 1, 1, 1, False)
    assert F(t["gamma_0"]) <= sep + F(JU) / 2 < F(float(np.nextafter(y, 1.0)))
    JL = F(y) - F(1, 2 ** 82)                                        # float() rounds it up to y
    JU = float(np.nextafter(y, 1.0))
    t = symmetry_label_bound(0.0, 0.0, 1.0, 0.0, JL, JU, 1.0, 1, 1, 1, False)
    assert float(JL) > JL and F(t["width"]) >= F(JU) - JL
    tiny_neg = F(-1, 10 ** 400)
    for k in range(5):                                               # s, eta, S, S_round, c negative (also tiny)
        for bad in (-1e-300, tiny_neg, math.nan, "1"):
            args = [0.0, 0.0, 1.0, 1.0, 0.0]
            args[k] = bad
            t = symmetry_label_bound(args[0], args[1], args[2], args[4], 0.0, 1.0, 1.0, 1, 1, 1, False,
                                     S_round=args[3])
            assert t["bound"] == math.inf and not t["valid"], (k, bad)
    for J in ((1.0, 0.0), (math.nan, 1.0), (0.0, "1")):                  # JL above JU, or not a number
        assert not symmetry_label_bound(0.0, 0.0, 1.0, 0.0, J[0], J[1], 1.0, 1, 1, 1, False)["valid"]
    assert not symmetry_label_bound(0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1, 1, 1, False)["valid"]    # eta = 1
    t = symmetry_label_bound(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1, 1, 1, False)           # sep + w/2 < 0
    assert t["valid"] and t["bound"] == math.inf and t["gamma_0"] < 0
    with np.errstate(invalid="ignore"):                                                    # 0 * inf: a nan sum
        t = symmetry_label_bound(0.0, 0.0, 0.0, 0.0, -math.inf, 1.0, 1.0, 1, 1, 1, False)
    assert t["valid"] and math.isnan(t["symmetry"]) and t["bound"] == math.inf


def test_lower_float_is_the_greatest_binary64_number_below():
    """Lemma L: f <= x, succ(f) > x, f = x for binary64 values, on the types of upper_float; the negation is exact for
    the least np.int64 and for a Decimal under a trapping context."""
    rng = np.random.default_rng(3)
    vals = [int(v) for v in rng.integers(-2 ** 62, 2 ** 62, 300, dtype=np.int64)]
    vals += [np.int64(v) for v in rng.integers(-2 ** 63, 2 ** 63 - 1, 300, dtype=np.int64)] + [np.int64(-2 ** 63)]
    vals += [np.uint64(v) for v in rng.integers(0, 2 ** 64 - 1, 300, dtype=np.uint64)]
    vals += [F(int(rng.integers(-2 ** 62, 2 ** 62)), int(rng.integers(1, 2 ** 62))) for _ in range(300)]
    vals += [decimal.Decimal(f"{int(rng.integers(-10 ** 15, 10 ** 15))}E{int(rng.integers(-340, 320))}")
             for _ in range(300)]
    vals += [float(np.ldexp(rng.uniform(-1, 1), int(rng.integers(-1074, 1024)))) for _ in range(300)]
    vals += [np.float32(rng.uniform(-1, 1)), np.float16(0.1), np.array(-0.1), -(10 ** 400), 10 ** 400,
             F(-1, 10 ** 400), F(1, 10 ** 400), decimal.Decimal("-1E+999999999999999999"),
             decimal.Decimal("1E-999999999999999999"), decimal.Decimal("-0"), -math.inf, math.inf]
    for x in vals:
        f, ok = lower_float(x)
        xv = x[()] if isinstance(x, np.ndarray) else x
        assert ok, x
        if isinstance(xv, decimal.Decimal) and abs(xv.adjusted()) > 400:
            exp_ = (-math.inf if xv < 0 else OMEGA) if xv.adjusted() > 0 else (-TINY if xv < 0 else 0.0)
            assert f == exp_, (x, f)
            continue
        if isinstance(xv, float) and math.isinf(xv):
            assert f == xv
            continue
        xf = F(int(xv)) if isinstance(xv, (int, np.integer)) else F(xv) if not isinstance(xv, np.floating) \
            else F(float(xv))
        assert f == -math.inf or F(f) <= xf, x
        with np.errstate(over="ignore"):
            nxt = float(np.nextafter(f, np.inf))
        assert nxt == math.inf or F(nxt) > xf, x
        if isinstance(xv, (float, np.float16, np.float32, np.float64)):
            assert f == float(xv)
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.FloatOperation] = True
        ctx.prec = 3
        f, ok = lower_float(decimal.Decimal("0.123456789"))
    assert ok and F(f) <= F("0.123456789") < F(float(np.nextafter(f, np.inf)))
    for bad in (True, "1", None, 1j, math.nan, decimal.Decimal("NaN"), np.timedelta64(5, "s")):
        assert lower_float(bad) == (-math.inf, False), bad


def _ec(sep=1.0, s=0.0, eta=0.0):
    return EigenspaceCertificate([0, 1], [0.0, 0.0], sep, 0.0, eta, s, 0.0)


def test_a_zero_of_any_type_gives_positive_zero():
    """lower_float of a zero is +0.0 whatever its type, so a recorded level enclosure does not depend on it."""
    for z in (0, F(0), decimal.Decimal(0), decimal.Decimal("-0"), np.int64(0), np.uint64(0), 0.0, -0.0,
              np.float32(0.0), np.float32(-0.0), np.array(0.0), np.array(-0.0)):
        f, ok = lower_float(z)
        assert ok and f == 0.0 and math.copysign(1.0, f) == 1.0, z
    X = np.eye(2)
    S = np.diag([1.0, -1.0])
    recs = [approximate_symmetry_label(_ec(), X, S, "Z", 1e-9, J, lattice=1.0)
            for J in ([0, 0], [0.0, 0.0], [F(0), decimal.Decimal(0)])]
    assert [json.dumps(r["level_enclosure"]) for r in recs] == ["[0.0, 0.0]"] * 3


def test_a_non_hermitian_s_is_refused_with_a_reason():
    X = np.eye(3)[:, :2]
    for bad in (np.array([[0.5, 1e-3, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 1.0]]),
                sp.csr_matrix(np.array([[0.5, 1e-3, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 1.0]]))):
        rec = approximate_symmetry_label(_ec(), X, bad, "Q", 1e-6, [0.0, 0.0], lattice=1.0)
        assert rec["status"] == "NOT-CERTIFIED (S not Hermitian)" and rec["bound"] == math.inf
        assert "hermitian_part" in rec["reason"] and rec["S_hermitian"] is False
    good = np.array([[0.5, 0.0, 0.25j], [0.0, -0.5, 0.0], [-0.25j, 0.0, 1.0]])
    rec = approximate_symmetry_label(_ec(), X, good, "Q", 1e-6, [0.0, 0.0])
    assert rec["S_hermitian"] and math.isfinite(rec["bound"]) and rec["status"] == "CERTIFIED-INTERVALS"


def test_a_given_norm_and_a_commutator_bound_are_checked():
    """2 sigma_y: S_norm = 1 lies below the imaginary entry 2 and is refused; S_norm = 2 is accepted, and the rounding
    term uses inf_norm_upper(S), not the given norm; a negative, nan or non-numeric c is refused."""
    X = np.eye(2)
    S = sp.csr_matrix(np.array([[0.0, -2j], [2j, 0.0]]))
    rec = approximate_symmetry_label(_ec(), X, S, "Y", 1e-6, [0.0, 0.0], S_norm=1.0, lattice=1.0)
    assert rec["status"] == "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)" and rec["bound"] == math.inf
    rec = approximate_symmetry_label(_ec(), X, S, "Y", 1e-6, [0.0, 0.0], S_norm=2.0)
    assert rec["S_norm_given"] and rec["S_norm_bound"] == 2.0 and rec["S_inf_norm_bound"] == inf_norm_upper(S)
    t = symmetry_label_bound(0.0, 0.0, 2.0, 1e-6, 0.0, 0.0, 1.0, 2, 2, 1, True, S_round=inf_norm_upper(S))
    assert rec["bound"] == t["bound"] and rec["terms"]["rounding"] == t["rounding"]       # one entry per row of S
    big = symmetry_label_bound(0.0, 0.0, 2.0, 1e-6, 0.0, 0.0, 1.0, 2, 2, 1, True, S_round=1e6)
    assert big["bound"] > rec["bound"]                                # the rounding term follows S_round
    for c in (-1e-12, math.nan, "1e-6", F(-1, 10 ** 400)):
        rec = approximate_symmetry_label(_ec(), X, S, "Y", c, [0.0, 0.0])
        assert rec["status"] == "NOT-CERTIFIED (the commutator bound is not a non-negative real number)", c


def test_invalid_arguments_and_a_zero_gap_are_inconclusive_with_their_reasons():
    X = np.eye(2)
    S = np.diag([0.5, -0.5])
    rec = approximate_symmetry_label(_ec(), X, S, "Z", 0.0, [1.0, 0.0], lattice=1.0)
    assert rec["status"] == "INCONCLUSIVE" and "not a valid argument" in rec["reason"]
    rec = approximate_symmetry_label(_ec(eta=1.0), X, S, "Z", 0.0, [0.0, 0.0], lattice=1.0)
    assert rec["status"] == "INCONCLUSIVE" and "not a valid argument" in rec["reason"]
    rec = approximate_symmetry_label(_ec(sep=0.0), X, S, "Z", 0.0, [0.0, 0.0], lattice=1.0)
    assert rec["status"] == "INCONCLUSIVE" and rec["reason"].startswith("no positive distance")


def test_a_complex_operator_with_real_vectors_uses_the_complex_constant():
    X = np.eye(2)
    S = np.array([[0.0, -1j], [1j, 0.0]])
    rec = approximate_symmetry_label(_ec(), X, S, "Y", 0.0, [0.0, 0.0])
    t = symmetry_label_bound(0.0, 0.0, inf_norm_upper(S), 0.0, 0.0, 0.0, 1.0, 2, 2, 2, True,
                             S_round=inf_norm_upper(S))
    assert rec["bound"] == t["bound"]


@pytest.mark.parametrize("J", [(F(-7, 5), F(-6, 5)), (decimal.Decimal("0.1"), decimal.Decimal("0.3")),
                               (np.float32(0.1), np.float32(0.3))])
def test_a_level_enclosure_that_is_not_binary64_is_widened(J):
    """J converted outward for the width and inward for gamma_0: gamma_0 <= sep + w/2 and the recorded enclosure
    contains J."""
    X = np.eye(2)
    S = np.diag([1.0, -1.0])
    rec = approximate_symmetry_label(_ec(sep=F(1, 3)), X, S, "Z", 1e-9, J, lattice=1.0)
    JL, JU = (F(x) for x in J) if not isinstance(J[0], np.floating) else (F(float(J[0])), F(float(J[1])))
    assert F(rec["gamma_0"]) <= F(1, 3) + (JU - JL) / 2
    assert F(rec["level_enclosure"][0]) <= JL and F(rec["level_enclosure"][1]) >= JU
    assert rec["status"] == "CERTIFIED"


def _subnormal_case():
    """S = 5000 2^-1074 I on 256 sites and the uniform unit vector: every product x_k S_kk x_k = 19.53 2^-1074 rounds
    to 20 2^-1074, so the computed label is 5120 2^-1074 while the eigenvalue of S is 5000 2^-1074 (the counterexample
    of the independent re-derivation to the corollary without the no-underflow hypothesis)."""
    n = 256
    S = sp.diags(np.full(n, 5000 * TINY)).tocsr()
    X = np.full((n, 1), 1.0 / 16)
    ec = EigenspaceCertificate([0], [1.0], 1.0, 0.0, 0.0, 0.0, 0.0)
    return ec, X, S


def test_a_subnormal_operator_is_inconclusive_under_the_no_underflow_check():
    ec, X, S = _subnormal_case()
    rec = approximate_symmetry_label(ec, X, S, "S", 0.0, [1.0, 1.0], allowed_values=[5000 * TINY, 5120 * TINY])
    assert rec["status"] == "INCONCLUSIVE" and rec["reason_code"] == "UNDERFLOW_RISK" and rec["bound"] == math.inf
    assert rec["underflow"]["findings"][0]["where"] == "S"
    ec, X, S = _subnormal_case()
    rec = approximate_symmetry_label(ec, X, S, "S", 0.0, [1.0, 1.0], allowed_values=[5000 * TINY, 5120 * TINY],
                                     underflow_check=False)                 # the hypothesis assumed: the gap shows
    assert rec["estimates"] == [5120 * TINY] and rec["bound"] < 120 * TINY
    assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [5120 * TINY]   # wrong: S has only 5000 2^-1074
    from certify_ed.eigenspace import certify_quantum_numbers
    ec, X, S = _subnormal_case()
    rec = certify_quantum_numbers(ec, X, S, "S", allowed_values=[5000 * TINY, 5120 * TINY], commutation_certified=True)
    assert rec["status"] == "INCONCLUSIVE" and rec["reason_code"] == "UNDERFLOW_RISK" and rec["bound"] == math.inf


def test_every_record_holds_the_hypothesis_the_enclosure_and_gamma_0():
    """Refused, inconclusive and certified records carry the commutator bound used (None when refused), the converted
    level enclosure and gamma_0; an infinite bound is INCONCLUSIVE, not CERTIFIED-INTERVALS."""
    X = np.eye(2)
    S = np.diag([1.0, -1.0])
    recs = [approximate_symmetry_label(_ec(), X, S, "Z", -1.0, [0.0, 0.0]),
            approximate_symmetry_label(_ec(sep=0.0), X, S, "Z", 0.0, [0.0, 0.0]),
            approximate_symmetry_label(_ec(), X, S, "Z", 0.0, [0.0, 0.0], S_norm=math.inf),
            approximate_symmetry_label(_ec(), X, S, "Z", 1e-9, [0.0, 0.0], lattice=1.0)]
    for rec in recs:
        assert {"hypothesis", "level_enclosure", "gamma_0", "S_norm_given", "S_inf_norm_bound"} <= set(rec), rec
    assert recs[0]["hypothesis"]["commutator_bound"] is None and recs[3]["hypothesis"]["commutator_bound"] == 1e-9
    assert recs[2]["status"] == "INCONCLUSIVE" and recs[2]["reason"] == "the bound is not finite"
    assert recs[3]["status"] == "CERTIFIED" and recs[3]["certified_values"] == [-1.0, 1.0]
    from certify_ed.eigenspace import certify_quantum_numbers
    rec = certify_quantum_numbers(_ec(), X, S, "Z", S_norm=math.inf, commutation_certified=True)
    assert rec["status"] == "INCONCLUSIVE" and rec["reason"] == "the bound is not finite"


def test_a_subnormal_cluster_vector_entry_is_covered_by_the_rounding_term_in_both_label_functions():
    """Since 3.4.0.dev0 the scan covers S only: with every nonzero component of S at least 2^-900, the rounding term
    covers the formation of X^H S X for vectors of any magnitude (docs/proofs/labels_underflow.md, Lemma F). An entry
    1e-310 of a vector, S of ordinary size: CERTIFIED with the right labels, no underflow finding."""
    from certify_ed.eigenspace import certify_quantum_numbers
    X = np.eye(2)
    X[1, 0] = 1e-310
    S = np.diag([0.5, -0.5])
    for rec in (approximate_symmetry_label(_ec(), X, S, "Z", 0.0, [0.0, 0.0], lattice=0.5),
                certify_quantum_numbers(_ec(), X, sp.diags([0.5, -0.5]), "Z", lattice=0.5, commutation_certified=True)):
        assert rec["status"] == "CERTIFIED" and rec["certified_values"] == [-0.5, 0.5], rec
        assert "reason_code" not in rec and "underflow" not in rec
