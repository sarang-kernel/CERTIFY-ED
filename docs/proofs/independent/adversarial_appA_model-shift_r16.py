#!/usr/bin/env python3
"""
Independent adversarial check of the correction of 2026-12-08 to Appendix A ("the model shift in any range")
of the certify_ed library, written from the published statement and the code under review only.

What is tested:
  (A) ||H_ref - H_spec||_2 <= _builder_shift(spec, states) and
      ||hermitian_part(H_ref) - H_spec||_2 <= _builder_shift(spec, states).
      H_spec is the exact declared model from checker.exact_matrix. The errors are computed entrywise in exact
      rational arithmetic, or with 2800-bit mpmath where a weight ratio is irrational. The 2-norm is decided by
      rigorous cheap bounds (sqrt(||E||_1 ||E||_inf) above; the largest row/column 2-norm below). A scaled
      numpy SVD is used next, and an mpmath SVD at 50 digits only when the first two do not decide.
      Specs are random Hermitian specs (spin 1/2, 1, 3/2, bosons; strings of length 1 to 4) at scales from
      2^0 down to 2^-1074, on the full space and on S^z sectors, with mixed scales, plus hand-made dense cases.
  (B) The 3.3.1 value is kept bit for bit where the statement says branch (a) applies. Also checked:
      Delta_builder >= B of Lemma A3' (exact), and X >= m e_hat, E >= (1+gamma_{m+1})X + 2 sqrt(2) m u_min.
  (C) Hypothesis H. Non-Hermitian specs must make S1 FAILED: exactly up to Options.exact_max_dim, and with
      exact_max_dim=1 whenever the exact departure exceeds what the necessary condition must see.
      Hermitian specs must never fail.
  (D) The leak. Terms leaving an S^z sector with couplings 1, 1e-170, 2^-1074, ... must give leak > 0 and
      S1 FAILED. Conserving specs must give leak 0.
  (E) Every row and every column receives at most m = n_terms * 2^Lmax monomials (Lemma A1').

Negative controls, each of which should be detected:
  - the 3.3.1 replica in the underflow range;
  - the new formula with E = 0;
  - the leak as the plain sqrt of the sum of squares of the nonzero computed amplitudes;
  - the Hermiticity test removed.

Usage: python this_script.py [--cases N] [--seed S] [--time-budget SECONDS]
The exit code is always 0.

Amendment (recorded with its run): the module certify_ed.certify is taken from sys.modules; the first run failed
every case at `from certify_ed import certify`, which yields the function certify, and no check ran.

Amendment 2 (recorded with its run): Lemma A3' gained branch (d) after this script was written (4af383a): a spec whose
couplings are all 0 has the shift 0, which equals both norms. Check B2 compared every shift with B > 0 and so failed
for such a spec (one case at 835f3e9, couplings drawn at scale 2^-1074 that round to 0); for it the check is now B2':
the shift is 0 and the exact matrix of the spec has no nonzero entry. Every other check is unchanged.
"""
import argparse
import dataclasses
import math
import os
import struct as _struct
import sys
import time
import traceback
import types
from fractions import Fraction

import numpy as np
import scipy.sparse as sp
import mpmath
from mpmath import mp, mpf, mpc

sys.path.insert(0, os.getcwd())
import certify_ed  # noqa: E402
CM = sys.modules["certify_ed.certify"]  # the module (amended: the package exports the function certify under that name)
from certify_ed import construct as CO  # noqa: E402
from certify_ed import checker as CH  # noqa: E402
from certify_ed import basis as BA  # noqa: E402

ModelSpec = certify_ed.ModelSpec
LocalSpace = certify_ed.LocalSpace

mp.dps = 50
U = 2.0 ** -53
TINY = 2.0 ** -1074
NORMAL_MIN = 2.0 ** -1022
F0 = Fraction(0)
SVD_MAX_N = 64

# --------------------------------------------------------------------------------------------------------------
# local spaces
SPACES = {
    "s1/2": ("spin", 2, 1),
    "s1": ("spin", 3, 2),
    "s3/2": ("spin", 4, 3),
    "b3": ("boson", 3, None),
    "b4": ("boson", 4, None),
    "b5": ("boson", 5, None),
    "b8": ("boson", 8, None),
}
LETTERS = {"spin": "+-zxy", "boson": "+-n"}
HERM_LETTERS = {"spin": "zxy", "boson": "n"}
FULL_N = {"s1/2": [2, 3, 4, 5, 6], "s1": [2, 3], "s3/2": [2, 3], "b3": [2, 3], "b4": [2, 3], "b5": [2], "b8": [2]}
SECTOR_N = {"s1/2": [4, 5, 6, 7, 8], "s1": [3, 4], "s3/2": [2, 3]}
ADJ = {"+": "-", "-": "+"}

BANDS = [
    [0, -1, -60, -200, -400, -480, -500],
    [-505, -510, -511, -512, -515, -520, -530, -537, -540, -545],
    [-560, -600, -700, -800, -900, -1000],
    [-1005, -1010, -1020, -1022, -1030, -1050, -1060, -1070, -1073, -1074],
]


def local_space(kind):
    if kind == "s1/2":
        return LocalSpace.spin_space("1/2", "spin")
    if kind == "s1":
        return LocalSpace.spin_space("1", "spin")
    if kind == "s3/2":
        return LocalSpace.spin_space("3/2", "spin")
    if kind.startswith("b"):
        return LocalSpace.boson_space(int(kind[1:]))
    raise ValueError(kind)


def adj(op):
    return "".join(ADJ.get(ch, ch) for ch in reversed(op))


def pyc(c):
    c = complex(c)
    return c.real if c.imag == 0 else c


def make_spec(kind, N, entries, name):
    static = [[op, [[pyc(c)] + [int(s) for s in sites]]] for op, sites, c in entries]
    return ModelSpec.from_static(int(N), local_space(kind), static, name=name)


def make_spec_static(kind, N, static, name):
    return ModelSpec.from_static(int(N), local_space(kind), static, name=name)


# --------------------------------------------------------------------------------------------------------------
# report
class Report:
    def __init__(self):
        self.checks = {}
        self.viol = []
        self.notes = {}
        self.note_examples = {}
        self.errors = []
        self.controls = {}

    def count(self, name, k=1):
        self.checks[name] = self.checks.get(name, 0) + k

    def violation(self, name, detail):
        self.viol.append((name, detail))

    def note(self, name, example=None):
        self.notes[name] = self.notes.get(name, 0) + 1
        if example is not None and len(self.note_examples.setdefault(name, [])) < 3:
            self.note_examples[name].append(example)

    def error(self, tag, exc):
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        self.errors.append(f"{tag}: {tb}")

    def control(self, name, detected, example=None):
        rec = self.controls.setdefault(name, {"opportunities": 0, "detected": 0, "examples": []})
        rec["opportunities"] += 1
        if detected:
            rec["detected"] += 1
            if example is not None and len(rec["examples"]) < 3:
                rec["examples"].append(example)


def fmt(v):
    try:
        if isinstance(v, (mpf, mpc)):
            return mpmath.nstr(v, 10)
        if isinstance(v, float):
            return f"{v!r} ({v.hex()})"
    except Exception:
        pass
    return str(v)


def same_bits(a, b):
    return _struct.pack("<d", float(a)) == _struct.pack("<d", float(b))


def status_of(res):
    st = res[0] if isinstance(res, tuple) else res
    if isinstance(st, dict):
        return st.get("status"), st.get("evidence", {}) or {}
    return getattr(st, "status", None), getattr(st, "evidence", {}) or {}


BASE_OPTS = {"kron_cross_check_max_dim": 0, "matrix_free": False}


def make_opts(**kw):
    allkw = dict(BASE_OPTS)
    allkw.update(kw)
    try:
        return CM.Options(**allkw)
    except TypeError:
        o = CM.Options()
        for k, v in allkw.items():
            if not hasattr(o, k):
                continue
            try:
                setattr(o, k, v)
            except Exception:
                o = dataclasses.replace(o, **{k: v})
        return o


def run_s1(spec, states, **kw):
    opts = make_opts(**kw)
    claim = types.SimpleNamespace(operator=None, sector_isometry=None, states=states, kind="lowest",
                                  eigenvalues=None, vectors=None, window=None)
    return status_of(CM.check_model_fidelity(claim, spec, opts))


# --------------------------------------------------------------------------------------------------------------
# exact ground truth
def fr_to_mpf(fr):
    return mpf(fr.numerator) / fr.denominator


def exact_data(spec, states):
    ex = CH.exact_matrix(spec, states)
    den = int(ex.den)
    w = [int(x) for x in np.asarray(ex.weights, dtype=object).ravel()]
    d = {}
    for r, c, a, b in zip(ex.rows, ex.cols, ex.re, ex.im):
        d[(int(r), int(c))] = (Fraction(int(a), den), Fraction(int(b), den))
    return d, w


def exact_hermiticity(exd, w):
    """(Hermitian?, max over entries of max(|Re|, |Im|) of (H_spec - H_spec^H)) exactly (mpmath for the size)."""
    dep = mpf(0)
    herm = True
    keys = set(exd) | {(c, r) for (r, c) in exd}
    for (r, c) in keys:
        qr, qi = exd.get((r, c), (F0, F0))
        pr, pi = exd.get((c, r), (F0, F0))
        nr = w[r] * qr - w[c] * pr
        ni = w[r] * qi + w[c] * pi
        if nr != 0 or ni != 0:
            herm = False
            with mp.workprec(400):
                v = max(abs(fr_to_mpf(nr)), abs(fr_to_mpf(ni))) / mp.sqrt(mpf(w[r] * w[c]))
            dep = max(dep, v)
    return herm, dep


def diff_matrix(H, exd, w):
    """E = H - H_spec as {(r, c): (mpf re, mpf im)} (nonzero entries), entries without cancellation error."""
    Hc = sp.coo_matrix(H)
    href = {}
    for r, c, v in zip(Hc.row.tolist(), Hc.col.tolist(), Hc.data.tolist()):
        v = complex(v)
        a, b = href.get((r, c), (F0, F0))
        href[(r, c)] = (a + Fraction(v.real), b + Fraction(v.imag))
    E = {}
    for key in set(href) | set(exd):
        hr, hi = href.get(key, (F0, F0))
        qr, qi = exd.get(key, (F0, F0))
        r, c = key
        wr, wc = w[r], w[c]
        rational = True
        if qr == 0 and qi == 0:
            fr, fi = hr, hi
        elif wr == wc:
            fr, fi = hr - qr, hi - qi
        else:
            p = wr * wc
            s = math.isqrt(p)
            if s * s == p:
                f = Fraction(s, wc)
                fr, fi = hr - qr * f, hi - qi * f
            else:
                rational = False
                with mp.workprec(2800):
                    t = mp.sqrt(mpf(wr) / wc)
                    er = fr_to_mpf(hr) - t * fr_to_mpf(qr)
                    ei = fr_to_mpf(hi) - t * fr_to_mpf(qi)
        if rational:
            if fr == 0 and fi == 0:
                continue
            with mp.workprec(400):
                er, ei = fr_to_mpf(fr), fr_to_mpf(fi)
        if er == 0 and ei == 0:
            continue
        E[key] = (er, ei)
    return E


class ErrNorm:
    """Exact 2-norm decisions for a sparse error matrix given entrywise in mpmath."""

    def __init__(self, E, n):
        self.E, self.n = E, n
        self._num = None
        self._mp = "unset"
        with mp.workdps(50):
            if E:
                ab = {k: mp.sqrt(a * a + b * b) for k, (a, b) in E.items()}
                rs, cs, rq, cq = {}, {}, {}, {}
                for (r, c), v in ab.items():
                    rs[r] = rs.get(r, 0) + v
                    cs[c] = cs.get(c, 0) + v
                    rq[r] = rq.get(r, 0) + v * v
                    cq[c] = cq.get(c, 0) + v * v
                self.UB = mp.sqrt(max(rs.values()) * max(cs.values()))
                self.LB = mp.sqrt(max(max(rq.values()), max(cq.values())))
                self.maxabs = max(ab.values())
                self.k = int(mp.floor(mp.log(self.maxabs, 2)))
            else:
                self.UB = self.LB = self.maxabs = mpf(0)
                self.k = 0

    def numeric(self):
        if self._num is None:
            M = np.zeros((self.n, self.n), dtype=complex)
            with mp.workdps(50):
                for (r, c), (a, b) in self.E.items():
                    M[r, c] = complex(float(mpmath.ldexp(a, -self.k)), float(mpmath.ldexp(b, -self.k)))
                self._num = mpf(float(np.linalg.norm(M, 2))) * mpf(2) ** self.k
        return self._num

    def exact(self):
        if self._mp == "unset":
            if self.n > SVD_MAX_N:
                self._mp = None
            else:
                with mp.workdps(50):
                    A = mp.matrix(self.n, self.n)
                    for (r, c), (a, b) in self.E.items():
                        A[r, c] = mpc(mpmath.ldexp(a, -self.k), mpmath.ldexp(b, -self.k))
                    if self.n == 1:
                        s = abs(A[0, 0])
                    else:
                        S = mp.svd_c(A, compute_uv=False)
                        s = max(abs(S[i]) for i in range(S.rows))
                    self._mp = s * mpf(2) ** self.k
        return self._mp

    def decide(self, bound):
        b = float(bound)
        if math.isnan(b):
            return "viol", "bound is nan"
        if not self.E:
            return ("ok" if b >= 0 else "viol"), mpf(0)
        if b == math.inf:
            return "ok", self.UB
        with mp.workdps(50):
            B = mpf(b)
            tol = mpf(10) ** -35
            if self.UB <= B * (1 - tol):
                return "ok", self.UB
            if self.LB >= B * (1 + tol):
                return "viol", self.LB
            s = self.numeric()
            if s * (1 + mpf("1e-9")) <= B:
                return "ok", s
            if s * (1 - mpf("1e-9")) > B:
                return "viol", s
            s2 = self.exact()
            if s2 is None:
                return "undecided", s
            return ("ok" if s2 <= B else "viol"), s2


# --------------------------------------------------------------------------------------------------------------
# replicas
def gamma_r(k):
    nu = k * U
    return nu / (1.0 - nu)


def up_r(x):
    return float(x) * (1.0 + 8 * U) + 0.0


def replica_331(row, col, W):
    g = gamma_r(W)
    return up_r(g * math.sqrt(row * col) / (1 - gamma_r(W)) * (1 + 4 * U))


def _md(a, b):
    return float(np.nextafter(np.multiply(a, b), -np.inf))


def normal_branch(row, col, X, E):
    """Branch (a) of Lemma A3' (or (c), non-finite r c): the 3.3.1 value must be returned bit for bit."""
    rc = row * col
    if not math.isfinite(rc):
        return True
    return (rc >= NORMAL_MIN and X <= _md(U, min(row, col))
            and E <= _md(U * U, float(np.nextafter(math.sqrt(_md(row, col)), 0.0))))


def shift_E0(spec, states):
    orig = CM._builder_underflow_terms

    def patched(spec_, m, L):
        X, _E = orig(spec_, m, L)
        return X, 0.0

    CM._builder_underflow_terms = patched
    try:
        return float(CM._builder_shift(spec, states))
    finally:
        CM._builder_underflow_terms = orig


def plain_leak(spec, states):
    st = states if states is not None else CO.full_state_set(spec)
    s0 = st.states_in_order()
    leak2 = 0.0
    for term in spec.terms:
        for c, sites in term.couplings:
            for s_fin, amp, ok in CO._apply_string(spec, term.op, sites, c, s0):
                m = ok & (amp != 0)
                if not np.any(m):
                    continue
                _, found = st.index_of(s_fin[m])
                leak2 += float(np.sum(np.abs(amp[m][~found]) ** 2))
    return float(np.sqrt(leak2))


def monomial_counts(spec, states):
    st = states if states is not None else CO.full_state_set(spec)
    s0 = st.states_in_order()
    n = st.size
    rowc = np.zeros(n, dtype=np.int64)
    colc = np.zeros(n, dtype=np.int64)
    col_idx = np.arange(n)
    for term in spec.terms:
        for c, sites in term.couplings:
            if c == 0:
                continue
            for s_fin, amp, ok in CO._apply_string(spec, term.op, sites, c, s0):
                if not np.any(ok):
                    continue
                idx, found = st.index_of(s_fin[ok])
                np.add.at(rowc, idx[found], 1)
                np.add.at(colc, col_idx[ok][found], 1)
    return int(max(rowc.max(initial=0), colc.max(initial=0)))


def exact_F(spec):
    F = mpf(0)
    letters = set()
    for t in spec.terms:
        letters |= set(t.op)
    for letter in sorted(letters):
        for _d, amp in spec.local.shift_components(letter):
            for z in np.asarray(amp).ravel():
                z = complex(z)
                F = max(F, mp.sqrt(mpf(z.real) ** 2 + mpf(z.imag) ** 2))
    return F


# --------------------------------------------------------------------------------------------------------------
# (A), (B), (E) and the first two controls on a Hermitian spec
def eval_A(R, tag, spec, states):
    n = int(states.size) if states is not None else int(spec.dim)
    if n == 0 or n > 64 or spec.n_terms == 0:
        R.note("A skipped (dimension 0, above 64, or no terms)", tag)
        return
    exd, w = exact_data(spec, states)
    herm, _ = exact_hermiticity(exd, w)
    if not herm:
        R.note("A skipped: generated spec is not Hermitian", tag)
        return
    Href, leak = CO.build_bitwise(spec, states, return_leak=True)
    R.count("D2 leak == 0 for a conserving spec (or the full space)")
    if leak != 0:
        R.violation("D2", f"{tag}: conserving spec reports leak {leak!r}")
    Hh = CO.hermitian_part(Href)
    shift = float(CM._builder_shift(spec, states))
    norms = [("H_ref", ErrNorm(diff_matrix(Href, exd, w), n)),
             ("hermitian_part(H_ref)", ErrNorm(diff_matrix(Hh, exd, w), n))]
    for nm, en in norms:
        st, val = en.decide(shift)
        R.count(f"A ||{nm} - H_spec||_2 <= _builder_shift")
        if st == "viol":
            R.violation("A", f"{tag}: ||{nm} - H_spec||_2 = {fmt(val)} > _builder_shift = {fmt(shift)}")
        elif st == "undecided":
            R.note("A undecided (2-norm within 1e-9 of the bound, n too large for mpmath SVD)", tag)

    # (B)
    op = CO.SpecOperator(spec, states)
    ones = np.ones(n)
    row = float(np.max(op.abs_matvec(ones)))
    col = float(np.max(op.abs_rmatvec(ones)))
    max_len = max((len(t.op) for t in spec.terms), default=1)
    m = spec.n_terms * (2 ** max_len)
    W = m + 2 * max_len + 2
    X, Eu = CM._builder_underflow_terms(spec, m, max_len)
    X, Eu = float(X), float(Eu)
    rep = replica_331(row, col, W)
    normal = normal_branch(row, col, X, Eu)
    if normal:
        R.count("B 3.3.1 value kept bit for bit (branch a/c)")
        if not same_bits(shift, rep):
            R.violation("B", f"{tag}: branch (a) applies but _builder_shift = {fmt(shift)} != 3.3.1 replica "
                             f"{fmt(rep)} (r={row!r}, c={col!r})")
        R.note("regime: branch (a) (3.3.1 formula)")
    else:
        R.note("regime: branch (b) (any-range formula)")
        if math.isfinite(row * col) and row * col >= NORMAL_MIN:
            R.note("normal r*c but branch (b) taken (X or E outside the slack)", tag)

    # (B2, B3) Lemma A1'/A3' constants, exactly
    with mp.workprec(600):
        F = exact_F(spec)
        u = mpf(2) ** -53
        umin = mpf(2) ** -1075
        s2 = mp.sqrt(2)
        ehat = s2 * umin * mp.fsum([(F * (1 + u)) ** k for k in range(max_len)])

        def g(k):
            return k * u / (1 - k * u)

        rel = 1 - mpf(2) ** -500
        R.count("B3 X >= m e_hat (Lemma A1')")
        if not mpf(X) >= m * ehat * rel:
            R.violation("B3", f"{tag}: X = {fmt(X)} < m e_hat = {mpmath.nstr(m * ehat, 12)}")
        R.count("B3 E >= (1+gamma_{m+1}) X + 2 sqrt(2) m u_min")
        needE = (1 + g(m + 1)) * mpf(X) + 2 * s2 * m * umin
        if not mpf(Eu) >= needE * rel:
            R.violation("B3", f"{tag}: E = {fmt(Eu)} < {mpmath.nstr(needE, 12)}")
        L2 = 2 * max_len
        Bx = g(m + L2) / (1 - g(m + L2 - 1)) * mp.sqrt(mpf(row) + mpf(X)) * mp.sqrt(mpf(col) + mpf(X)) + mpf(Eu)
        if all(c == 0 for t in spec.terms for c, _ in t.couplings):
            # amendment 2: branch (d) of Lemma A3' (4af383a), every coupling 0: the shift is 0 and so is H_spec
            R.count("B2' all couplings 0: _builder_shift = 0 and H_spec = 0 (Lemma A3' (d))")
            exz = CH.exact_matrix(spec, states)
            if shift != 0.0 or len(exz.rows) != 0:
                R.violation("B2'", f"{tag}: _builder_shift = {fmt(shift)}, {len(exz.rows)} nonzero exact entries")
        else:
            R.count("B2 _builder_shift >= B of Lemma A3'")
            if not (math.isnan(shift) or shift == math.inf) and not mpf(shift) >= Bx * rel:
                R.violation("B2", f"{tag}: _builder_shift = {fmt(shift)} < B = {mpmath.nstr(Bx, 15)}")

    # (E)
    pmax = monomial_counts(spec, states)
    R.count("E monomials per row/column <= m = n_terms 2^Lmax")
    if pmax > m:
        R.violation("E", f"{tag}: a row or column receives {pmax} monomials > m = {m} (n_terms = {spec.n_terms})")

    # controls 1 and 2
    if not normal:
        det = False
        for nm, en in norms:
            st, val = en.decide(rep)
            if st == "viol":
                det = True
        R.control("3.3.1 replica in the underflow range", det, f"{tag}: replica {fmt(rep)}")
    sE0 = shift_E0(spec, states)
    det = False
    for nm, en in norms:
        st, val = en.decide(sE0)
        if st == "viol":
            det = True
    R.control("new formula with E set to 0", det, f"{tag}: E=0 value {fmt(sE0)}")


# --------------------------------------------------------------------------------------------------------------
# (C) Hypothesis H and control 4
def eval_C(R, tag, spec, states):
    n = int(states.size) if states is not None else int(spec.dim)
    if n == 0 or spec.n_terms == 0:
        return
    exd, w = exact_data(spec, states)
    herm, dep = exact_hermiticity(exd, w)
    shift = float(CM._builder_shift(spec, states))
    hlabel = "Hermitian" if herm else "non-Hermitian"
    for kw in ({}, {"exact_max_dim": 1}):
        if kw and n <= 1:
            continue
        emax = make_opts(**kw).exact_max_dim
        exact_path = n <= emax
        st, ev = run_s1(spec, states, **kw)
        path = "exact" if exact_path else "necessary condition"
        R.count(f"C S1 Hypothesis H ({path}), {hlabel} spec")
        if herm:
            if st == "FAILED":
                R.violation("C", f"{tag} [{path}]: Hermitian spec made S1 FAILED (evidence keys {sorted(ev)[:8]})")
        else:
            if exact_path:
                if st != "FAILED":
                    R.violation("C", f"{tag} [exact, n={n}]: non-Hermitian spec (departure {mpmath.nstr(dep, 6)}) "
                                     f"not FAILED: {st}")
                elif "spec_not_hermitian" not in ev:
                    R.note("non-Hermitian spec FAILED without spec_not_hermitian evidence", tag)
            else:
                thr = 4 * mpf(shift) * (1 + mpf("1e-9")) + 8 * mpf(TINY) if math.isfinite(shift) else mpf("inf")
                if dep > thr:
                    R.count("C necessary condition: departure above the guaranteed threshold")
                    if st != "FAILED":
                        R.violation("C", f"{tag} [necessary, n={n}]: departure {mpmath.nstr(dep, 8)} > 4 Delta = "
                                         f"{mpmath.nstr(4 * mpf(shift), 8)} yet S1 = {st}")
                else:
                    R.note("C necessary condition: departure below threshold (detection not required)"
                           + (", detected" if st == "FAILED" else ", undetected"), tag)
    if not herm:
        orig = CM._spec_not_hermitian
        CM._spec_not_hermitian = lambda *a, **k: None
        try:
            st, _ev = run_s1(spec, states)
        finally:
            CM._spec_not_hermitian = orig
        R.control("Hermiticity test removed (non-Hermitian spec certified)", st == "CERTIFIED", tag)


# --------------------------------------------------------------------------------------------------------------
# random structures
def random_structure(rng, kind, N, conserving):
    family = SPACES[kind][0]
    letters = LETTERS[family]
    hl = HERM_LETTERS[family]
    items = []
    for k in range(int(rng.integers(1, 5))):
        L = int(rng.integers(1, 5))
        if conserving:
            npm = int(rng.integers(0, L // 2 + 1))
            ls = ["+"] * npm + ["-"] * npm + ["z"] * (L - 2 * npm)
            rng.shuffle(ls)
            op = "".join(ls)
        else:
            op = "".join(str(x) for x in rng.choice(list(letters), size=L))
        distinct = (N >= L) and rng.random() > 0.2
        if distinct:
            sites = tuple(int(x) for x in rng.choice(N, size=L, replace=False))
        else:
            sites = tuple(int(x) for x in rng.integers(0, N, size=L))
        re_ = float(rng.uniform(0.15, 1.9)) * (1.0 if rng.random() < 0.5 else -1.0)
        standalone_ok = distinct and all(ch in hl for ch in op)
        if k > 0 and standalone_ok and rng.random() < 0.4:
            items.append((op, sites, complex(re_, 0.0), False))
        else:
            im_ = float(rng.uniform(0.15, 1.9)) * (1.0 if rng.random() < 0.5 else -1.0) if rng.random() < 0.35 else 0.0
            items.append((op, sites, complex(re_, im_), True))
    return items


def realize(struct, exps, mod=None, j=0):
    entries = []
    for idx, (op, sites, c, pair) in enumerate(struct):
        e = int(exps[idx])
        cs = complex(math.ldexp(c.real, e), math.ldexp(c.imag, e))
        entries.append((op, sites, cs))
        if not pair:
            continue
        ca = cs.conjugate()
        if mod is not None and idx == j:
            if mod == "missing":
                continue
            if mod == "ulp":
                ca = complex(float(np.nextafter(ca.real, np.inf)), ca.imag)
            elif mod == "rel":
                ca = complex(ca.real * (1 + 1e-10), ca.imag * (1 + 1e-10))
            elif mod == "noconj":
                ca = cs
        entries.append((adj(op), tuple(reversed(sites)), ca))
    return entries


def choose_sector(spec, kind, N, rng):
    tS = SPACES[kind][2]
    cands = []
    for tz in range(-tS * N, tS * N + 1, 2):
        try:
            st = BA.magnetization_state_set(spec, tz)
        except Exception:
            continue
        if 2 <= st.size <= 64:
            cands.append((tz, st))
    if not cands:
        return None
    return cands[int(rng.integers(len(cands)))]


# --------------------------------------------------------------------------------------------------------------
# hand-made adversarial cases
def hand_cases():
    out = []

    def pairs(N):
        return [(i, j) for i in range(N) for j in range(i + 1, N)]

    for N in (8, 12, 16):
        for k in (1, 3, 5):
            st = [["zz", [[k * TINY, i, j] for i, j in pairs(N)]]]
            out.append((f"dense zz one term N={N} c={k}*2^-1074 all-up sector", "s1/2", N, st, N))
    for N in (8, 12):
        st = [["zz", [[TINY, i, j]]] for i, j in pairs(N)]
        out.append((f"dense zz separate terms N={N} c=2^-1074 all-up sector", "s1/2", N, st, N))
    for k in (1, 3):
        st = [["zz", [[k * TINY, i, j] for i, j in pairs(4)]], ["z", [[k * TINY, i] for i in range(4)]]]
        out.append((f"dense zz+z full N=4 c={k}*2^-1074", "s1/2", 4, st, None))
    for kind, N in (("s1/2", 4), ("s1", 3), ("s3/2", 3)):
        for e in (-1074, -1072, -1068, -1060, -1000, -540, -520, 0):
            c = math.ldexp(0.7310585786300049, e)
            d = math.ldexp(0.2436861929, e)
            st = [["+-", [[c, i, j] for i in range(N) for j in range(N) if i != j]],
                  ["zz", [[d, i, j] for i, j in pairs(N)]]]
            out.append((f"dense hopping {kind} N={N} scale 2^{e}", kind, N, st, None))
    for e in (-1074, -1073, -1071, -1068, -1060, -1000, -540, 0):
        for mant in (1.37, 3.0, 7.0):
            c = math.ldexp(mant, e)
            st = [["++--", [[c, 0, 0, 1, 1], [c, 1, 1, 0, 0]]], ["+-", [[c, 0, 1], [c, 1, 0]]],
                  ["n", [[c, 0], [c, 1]]]]
            out.append((f"boson cutoff 8 ++-- growth scale {mant}*2^{e}", "b8", 2, st, None))
    for tail in (-1074, -1050, -1000, -540):
        st = [["zz", [[1.0, 0, 1]]],
              ["zz", [[math.ldexp(3.0, tail), i, j] for i, j in pairs(6) if (i, j) != (0, 1)]],
              ["+-", [[math.ldexp(0.4142135623730951, tail), i, j] for i in range(6) for j in range(6) if i != j]]]
        out.append((f"mixed: zz 1.0 + dense tiny 2^{tail}", "s1/2", 6, st, None))
    return out


def run_hand(R):
    for tag, kind, N, static, sector in hand_cases():
        try:
            spec = make_spec_static(kind, N, static, "adv_hand")
        except Exception as exc:
            R.note("hand case skipped: from_static rejected it", f"{tag}: {exc}")
            continue
        try:
            states = None if sector is None else BA.magnetization_state_set(spec, sector)
            eval_A(R, "[hand] " + tag, spec, states)
            eval_C(R, "[hand] " + tag, spec, states)
        except Exception as exc:
            R.error("[hand] " + tag, exc)


# --------------------------------------------------------------------------------------------------------------
# (D) leak tests and control 3
def leak_tests(R):
    strings = [("+", (0,)), ("-", (1,)), ("x", (1,)), ("y", (0,)), ("+z", (0, 1)), ("z+", (1, 0)),
               ("++", (0, 1)), ("x+", (1, 0))]
    vals = [1.0, 1e-170, TINY, 3 * TINY, 2.0 ** -1060]
    for kind, N in (("s1/2", 4), ("s1", 3), ("s3/2", 2)):
        for op, sites in strings:
            for v in vals:
                tag = f"[leak] {kind} N={N} '{op}'{sites} coupling {v!r}"
                entries = [("+-", (0, 1), 1.0), ("+-", (1, 0), 1.0), ("zz", (0, 1), 0.7),
                           (op, sites, v), (adj(op), tuple(reversed(sites)), v)]
                try:
                    spec = make_spec(kind, N, entries, "adv_leak")
                    states = BA.magnetization_state_set(spec, 0)
                    _H, leak = CO.build_bitwise(spec, states, return_leak=True)
                    R.count("D leak > 0 for a term leaving an S^z sector")
                    if not leak > 0:
                        R.violation("D", f"{tag}: leak = {leak!r}")
                    st, ev = run_s1(spec, states)
                    R.count("D S1 FAILED for a term leaving an S^z sector")
                    if st != "FAILED":
                        R.violation("D", f"{tag}: S1 = {st} (leak {leak!r})")
                    pl = plain_leak(spec, states)
                    R.control("leak as plain sqrt(sum of squares of nonzero computed amplitudes)",
                              not pl > 0, f"{tag}: plain leak {pl!r}")
                except Exception as exc:
                    R.error(tag, exc)


# --------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=80)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--time-budget", type=float, default=1080.0, help="seconds (default 18 minutes)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    R = Report()
    t0 = time.time()
    deadline = t0 + args.time_budget

    print(f"certify_ed adversarial check of Appendix A (correction of 2026-12-08); seed {args.seed}, "
          f"cases {args.cases}", flush=True)
    try:
        print(f"Options().exact_max_dim = {make_opts().exact_max_dim}", flush=True)
    except Exception as exc:
        R.error("Options", exc)

    run_hand(R)
    print(f"hand cases done ({time.time() - t0:.0f} s)", flush=True)
    leak_tests(R)
    print(f"leak tests done ({time.time() - t0:.0f} s)", flush=True)

    kinds = list(SPACES)
    mods = ["missing", "ulp", "rel", "noconj"]
    done = 0
    for i in range(args.cases):
        if time.time() > deadline:
            R.note("time budget reached: random cases stopped early", f"after {done} cases")
            break
        kind = kinds[i % len(kinds)]
        family = SPACES[kind][0]
        N = int(rng.choice(FULL_N[kind]))
        struct = random_structure(rng, kind, N, conserving=False)
        nitem = len(struct)
        # (A) full space at one scale of each band
        for b, band in enumerate(BANDS):
            e = band[(i + args.seed + 3 * b) % len(band)]
            tag = f"case {i} {kind} N={N} full scale 2^{e}"
            try:
                spec = make_spec(kind, N, realize(struct, [e] * nitem), f"adv_{i}")
                eval_A(R, tag, spec, None)
            except Exception as exc:
                R.error(tag, exc)
        # mixed scales
        exps = [0] + [int(rng.integers(-1074, -899)) if rng.random() < 0.7 else int(rng.integers(-560, -499))
                      for _ in range(nitem - 1)]
        tag = f"case {i} {kind} N={N} full mixed scales {exps}"
        try:
            spec = make_spec(kind, N, realize(struct, exps), f"adv_{i}_mixed")
            eval_A(R, tag, spec, None)
        except Exception as exc:
            R.error(tag, exc)
        # sectors
        sstruct, sN, sector = None, None, None
        if family == "spin":
            sN = int(rng.choice(SECTOR_N[kind]))
            sstruct = random_structure(rng, kind, sN, conserving=True)
            for b in (0, 1, 2, 3):
                band = BANDS[b]
                e = band[(i + args.seed + 5 * b + 1) % len(band)]
                try:
                    spec = make_spec(kind, sN, realize(sstruct, [e] * len(sstruct)), f"adv_{i}_sec")
                    if sector is None:
                        sector = choose_sector(spec, kind, sN, rng)
                    if sector is None:
                        break
                    tz, _st = sector
                    states = BA.magnetization_state_set(spec, tz)
                    eval_A(R, f"case {i} {kind} N={sN} sector 2Sz={tz} scale 2^{e}", spec, states)
                except Exception as exc:
                    R.error(f"case {i} sector scale 2^{e}", exc)
            if sector is not None:
                ex2 = [0] + [int(rng.integers(-1074, -899)) for _ in range(len(sstruct) - 1)]
                try:
                    spec = make_spec(kind, sN, realize(sstruct, ex2), f"adv_{i}_secmix")
                    states = BA.magnetization_state_set(spec, sector[0])
                    eval_A(R, f"case {i} {kind} N={sN} sector 2Sz={sector[0]} mixed {ex2}", spec, states)
                except Exception as exc:
                    R.error(f"case {i} sector mixed", exc)
        # (C) Hypothesis H: one Hermitian and one perturbed spec
        use_sector = sector is not None and (i % 2 == 1)
        cs = list(sstruct if use_sector else struct)
        cN = sN if use_sector else N
        band = BANDS[int(rng.integers(0, 4))]
        e = band[int(rng.integers(len(band)))]
        mod = mods[i % len(mods)]
        pair_idx = [k for k, it in enumerate(cs) if it[3]]
        j = pair_idx[int(rng.integers(len(pair_idx)))] if pair_idx else 0
        if mod == "noconj" and pair_idx and cs[j][2].imag == 0:
            op_, si_, c_, p_ = cs[j]
            cs[j] = (op_, si_, complex(c_.real, 0.6180339887498949), p_)
        for m_ in (None, mod):
            tag = f"case {i} {kind} N={cN} {'sector' if use_sector else 'full'} scale 2^{e} C:{m_ or 'hermitian'}"
            try:
                spec = make_spec(kind, cN, realize(cs, [e] * len(cs), mod=m_, j=j), f"adv_{i}_C")
                states = BA.magnetization_state_set(spec, sector[0]) if use_sector else None
                eval_C(R, tag, spec, states)
            except Exception as exc:
                R.error(tag, exc)
        done += 1
        if (i + 1) % 10 == 0:
            print(f"  {i + 1} random cases ({time.time() - t0:.0f} s, {len(R.viol)} violations so far)", flush=True)

    # ---------------- summary
    print("\n==== checks ====")
    for k in sorted(R.checks):
        print(f"  {R.checks[k]:7d}  {k}")
    print("\n==== notes ====")
    for k in sorted(R.notes):
        print(f"  {R.notes[k]:7d}  {k}")
        for ex in R.note_examples.get(k, []):
            print(f"           e.g. {ex}")
    if R.errors:
        print(f"\n==== exceptions raised ({len(R.errors)}) ====")
        for e in R.errors[:40]:
            print("  " + e)
        if len(R.errors) > 40:
            print(f"  ... {len(R.errors) - 40} more")
    print(f"\n==== violations ({len(R.viol)}) ====")
    for name, detail in R.viol[:200]:
        print(f"  [{name}] {detail}")
    if len(R.viol) > 200:
        print(f"  ... {len(R.viol) - 200} more")
    print("\n==== negative controls ====")
    expected = ["3.3.1 replica in the underflow range", "new formula with E set to 0",
                "leak as plain sqrt(sum of squares of nonzero computed amplitudes)",
                "Hermiticity test removed (non-Hermitian spec certified)"]
    for name in expected:
        rec = R.controls.get(name)
        if rec is None or rec["opportunities"] == 0:
            print(f"  {name}: CANNOT FIRE (no opportunity)")
            continue
        if rec["detected"] > 0:
            print(f"  {name}: detected ({rec['detected']} of {rec['opportunities']})")
            for ex in rec["examples"]:
                print(f"      e.g. {ex}")
        else:
            print(f"  {name}: NOT DETECTED (0 of {rec['opportunities']})")
    print(f"\nrandom cases completed: {done}; time {time.time() - t0:.0f} s")
    print(f"violations: {len(R.viol)}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("violations: unknown (the script aborted)")
    sys.exit(0)
