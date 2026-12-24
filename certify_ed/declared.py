"""Exact tests of the two hypotheses that every statement about a declared model rests on (docs/proofs/appA_model-shift.md,
Hypothesis H and leak = 0), at any dimension and without a stored matrix.

`spec_hermitian(spec)`: whether the declared operator on the full space equals its adjoint, decided in exact rational
arithmetic from the terms alone (Lemma H1). `contributions_leave(spec, states)`: whether a nonzero contribution of a
term maps a state of `states` outside it (Lemma H2); when none does, the state set spans an invariant subspace.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, Optional, Tuple

import numpy as np

from .construct import StateSet, _apply_string
from .spec import ModelSpec

__all__ = ["spec_hermitian", "non_hermitian_part", "contributions_leave"]

_ZERO = (Fraction(0), Fraction(0))
#: largest number of products that _coefficients expands before the elimination decides instead
EXPANSION_MAX = 1 << 20


def _mul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _letter_matrix(local, letter: str) -> dict:
    """{(row, col): (re, im)} of D^-1 o D, exact (LocalSpace.exact_scaled_components)."""
    out = {}
    for delta, vals in local.exact_scaled_components(letter):
        for k, (re, im) in enumerate(vals):
            if (re or im) and 0 <= k + delta < local.q:
                a, b = out.get((k + delta, k), _ZERO)
                out[(k + delta, k)] = (a + re, b + im)
    return out


def _matmul(A: dict, B: dict) -> dict:
    out: Dict[Tuple[int, int], Tuple[Fraction, Fraction]] = {}
    for (r, k), a in A.items():
        for (k2, c), b in B.items():
            if k == k2:
                p, o = _mul(a, b), out.get((r, c), _ZERO)
                out[(r, c)] = (o[0] + p[0], o[1] + p[1])
    return out


def _expand(M: dict, q: int, parity: bool) -> dict:
    """M in a basis of the q x q matrices that contains the identity (key None) and is closed under the adjoint.

    q = 2 with `parity`: {I, P = diag(1, -1), E_10, E_01}; otherwise {I} and the matrix units E_rc, (r, c) != (0, 0)."""
    out = {}
    m00 = M.get((0, 0), _ZERO)
    if parity:
        m11 = M.get((1, 1), _ZERO)
        out[None] = ((m00[0] + m11[0]) / 2, (m00[1] + m11[1]) / 2)
        out["P"] = ((m00[0] - m11[0]) / 2, (m00[1] - m11[1]) / 2)
        units = [(1, 0), (0, 1)]
    else:                                                 # E_00 = I - sum_{k > 0} E_kk
        out[None] = m00
        for k in range(1, q):
            v = M.get((k, k), _ZERO)
            out[(k, k)] = (v[0] - m00[0], v[1] - m00[1])
        units = [rc for rc in M if rc[0] != rc[1]]
    for rc in units:
        out[rc] = M.get(rc, _ZERO)
    return {k: v for k, v in out.items() if v != _ZERO}


def _site_factors(spec: ModelSpec):
    """Per monomial with a nonzero coupling: (coupling, {site: word}), the word a tuple of factors left to right; and
    the function that gives the matrix of a word. The fermionic sign strings are factors "P" on the other sites."""
    local, N = spec.local, spec.n_sites
    fermionic = bool(local.is_fermionic)
    mats = {ch: _letter_matrix(local, ch) for t in spec.terms for ch in t.op}
    P = {(0, 0): (Fraction(1), Fraction(0)), (1, 1): (Fraction(-1), Fraction(0))}
    monomials = []
    for term in spec.terms:
        for c, sites in term.couplings:
            c = complex(c)
            coeff = (Fraction(c.real), Fraction(c.imag))
            if coeff == _ZERO:
                continue
            words: Dict[int, tuple] = {}
            for ch, s in zip(term.op, sites):
                if fermionic and local.jw_letter(ch):     # string factors P on the other sites, then the letter
                    for l in (range(s + 1, N) if local.jw_string == "higher" else range(s)):
                        words[l] = words.get(l, ()) + ("P",)
                words[s] = words.get(s, ()) + (("o", ch),)
            monomials.append((coeff, words))
    cache: dict = {}

    def matrix(w) -> dict:
        if w not in cache:
            M = None
            for f in w:
                F = P if f == "P" else mats[f[1]]
                M = F if M is None else _matmul(M, F)
            cache[w] = {k: v for k, v in M.items() if v != _ZERO}
        return cache[w]
    return monomials, matrix


def _formal_difference(spec: ModelSpec, monomials, matrix) -> dict:
    """K - K^# as a formal sum {((site, matrix), ...): coefficient}, K^#_cr = conj(K_rc) w_r / w_c the adjoint in the
    scaled basis. Each single-site matrix is divided by its first nonzero entry; multiples of the identity are left out.
    An empty result proves H = H^H (Lemma H1 (i)); the converse is not claimed."""
    w = [Fraction(int(x)) for x in spec.local.exact_weights()]
    q = spec.q
    norm: dict = {}

    def normal(word):
        """(scale, matrix or None for the identity) of the word and of its adjoint."""
        if word not in norm:
            M = matrix(word)
            A = {(c, r): (re * w[r] / w[c], -im * w[r] / w[c]) for (r, c), (re, im) in M.items()}
            pair = []
            for X in (M, A):
                if not X:
                    pair.append((_ZERO, None))
                    continue
                a = X[min(X)]
                n = a[0] * a[0] + a[1] * a[1]
                inv = (a[0] / n, -a[1] / n)
                Y = tuple(sorted((k, _mul(v, inv)) for k, v in X.items()))
                one = len(Y) == q and all(k[0] == k[1] and v == (1, 0) for k, v in Y)
                pair.append((a, None if one else Y))
            norm[word] = pair
        return norm[word]

    total: dict = {}
    for coeff, words in monomials:
        for side, x in ((0, coeff), (1, (-coeff[0], coeff[1]))):          # + K, - K^#
            key = []
            for s in sorted(words):
                a, M = normal(words[s])[side]
                x = _mul(x, a)
                if M is not None:
                    key.append((s, M))
            o = total.get(tuple(key), _ZERO)
            total[tuple(key)] = (o[0] + x[0], o[1] + x[1])
    return {k: v for k, v in total.items() if v != _ZERO}


def _formal_sum_is_zero(R: dict, q: int) -> bool:
    """Whether a formal sum of products of single-site matrices is the zero operator: an exact elimination, site by
    site, that keeps for each product its coordinates in a maximal set of independent columns (Lemma H1 (iii))."""
    terms = list(R)
    sites = sorted({s for k in terms for s, _ in k})
    entries = {s: {} for s in sites}
    for t, k in enumerate(terms):
        for s, M in k:
            entries[s][t] = dict(M)
    rows = [{0: v} for v in R.values()]                          # coordinates of the products of the sites done so far
    identity = {(k, k): (Fraction(1), Fraction(0)) for k in range(q)}
    for s in sites:
        new = []
        for t, row in enumerate(rows):
            M = entries[s].get(t, identity)
            new.append({(c, rc): _mul(x, v) for c, x in row.items() for rc, v in M.items()})
        rows = _column_basis(new)
    columns = {c for row in rows for c in row}
    return all(sum(row.get(c, _ZERO)[p] for row in rows) == 0 for c in columns for p in (0, 1))


def _column_basis(rows: list) -> list:
    """The rows restricted to a maximal set of linearly independent columns (exact elimination on the columns)."""
    cols: Dict[object, dict] = {}
    for t, row in enumerate(rows):
        for c, x in row.items():
            if x != _ZERO:
                cols.setdefault(c, {})[t] = x
    pivots: list = []
    keep = []
    for c in sorted(cols, key=repr):
        v = dict(cols[c])
        for p, u in pivots:
            f = v.get(p)
            if f is not None:
                for t, x in u.items():
                    o, m = v.get(t, _ZERO), _mul(f, x)
                    d = (o[0] - m[0], o[1] - m[1])
                    if d == _ZERO:
                        v.pop(t, None)
                    else:
                        v[t] = d
        if v:
            p = min(v)
            a = v[p]
            n = a[0] * a[0] + a[1] * a[1]
            pivots.append((p, {t: _mul(x, (a[0] / n, -a[1] / n)) for t, x in v.items()}))
            keep.append(c)
    return [{k: row[c] for k, c in enumerate(keep) if row.get(c, _ZERO) != _ZERO} for row in rows]


def _coefficients(spec: ModelSpec, monomials, matrix) -> dict:
    """K = D^-1 H D as {((site, label), ...): (re, im)} in the product basis of _expand, sites increasing, identity
    factors left out, zero coefficients dropped. The products are linearly independent, so the coefficients are
    unique."""
    fermionic = bool(spec.local.is_fermionic)
    cache: dict = {}
    total: dict = {}
    for coeff, words in monomials:
        parts = [((), coeff)]
        for s in sorted(words):
            w = words[s]
            if w not in cache:
                cache[w] = _expand(matrix(w), spec.q, fermionic)
            parts = [(key if lab is None else key + ((s, lab),), _mul(v, x))
                     for key, v in parts for lab, x in cache[w].items()]
        for key, v in parts:
            o = total.get(key, _ZERO)
            total[key] = (o[0] + v[0], o[1] + v[1])
    return {k: v for k, v in total.items() if v != _ZERO}


def non_hermitian_part(spec: ModelSpec) -> Optional[dict]:
    """None when H = H^H exactly; otherwise one product of local operators whose coefficient in H is not the complex
    conjugate of the coefficient of its adjoint: {'operator': [[site, label], ...], 'coefficient', 'adjoint_coefficient'}
    (labels 'P' or [r, c] for the matrix unit |r><c| of the digits; coefficients of D^-1 H D as binary64 numbers).

    The formal difference decides every spec whose terms come with their adjoints, in a time linear in the number of
    letters. Otherwise the expansion of _coefficients decides and names an operator; when an upper count of its products exceeds
    EXPANSION_MAX (a string of many letters), the elimination of _formal_sum_is_zero decides, and `operator`
    names the sites of a product that is left over (its coefficients are None)."""
    monomials, matrix = _site_factors(spec)
    R = _formal_difference(spec, monomials, matrix)
    if not R:
        return None
    size = {w: len(matrix(w)) + spec.q for _, words in monomials for w in words.values()}      # at least len(_expand(...))
    if sum(math.prod(size[w] for w in words.values()) for _, words in monomials) > EXPANSION_MAX:
        if _formal_sum_is_zero(R, spec.q):
            return None
        key, x = next(iter(R.items()))
        return {"operator": f"a product on the sites {[int(s) for s, _ in key]}", "coefficient": None, "adjoint_coefficient": None}
    K = _coefficients(spec, monomials, matrix)
    w = spec.local.exact_weights()
    for key, (re, im) in K.items():
        adj, ratio = [], Fraction(1)
        for s, lab in key:
            if lab == "P":
                adj.append((s, lab))
            else:
                adj.append((s, (lab[1], lab[0])))
                ratio *= Fraction(int(w[lab[0]]), int(w[lab[1]]))
        # H_rc = K_rc sqrt(w_r / w_c): H = H^H reads K_cr = conj(K_rc) w_r / w_c
        got = K.get(tuple(adj), _ZERO)
        if got != (re * ratio, -im * ratio):
            def fl(x):
                try:
                    return float(x)
                except OverflowError:
                    return float("inf") if x > 0 else float("-inf")
            return {"operator": [[int(s), lab if lab == "P" else [int(lab[0]), int(lab[1])]] for s, lab in key],
                    "coefficient": [fl(re), fl(im)], "adjoint_coefficient": [fl(got[0]), fl(got[1])]}
    return None


def spec_hermitian(spec: ModelSpec) -> bool:
    """Whether the declared operator on the full space is Hermitian (exact, from the terms; Lemma H1)."""
    return non_hermitian_part(spec) is None


def contributions_leave(spec: ModelSpec, states: Optional[StateSet], chunk: int = 1 << 20) -> bool:
    """Whether a contribution of the spec with a nonzero coupling and nonzero local amplitudes maps a state of `states`
    outside it. The test is on single contributions, as the leak of construct.build_bitwise, so neither rounding nor
    underflow nor cancellation hides one (Lemma H2). The full space is closed."""
    if states is None or states.size == spec.dim:
        return False
    s_order = states.states_in_order()
    for i in range(0, s_order.size, chunk):
        s0 = s_order[i:i + chunk]
        for term in spec.terms:
            for c, sites in term.couplings:
                if c == 0:
                    continue
                for s_fin, _amp, ok in _apply_string(spec, term.op, sites, c, s0):
                    if np.any(ok) and not bool(np.all(states.index_of(s_fin[ok])[1])):
                        return True
    return False
