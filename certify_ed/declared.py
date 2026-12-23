"""Exact tests of the two hypotheses that every statement about a declared model rests on (docs/proofs/appA_model-shift.md,
Hypothesis H and leak = 0), at any dimension and without a stored matrix.

`spec_hermitian(spec)`: whether the declared operator on the full space equals its adjoint, decided in exact rational
arithmetic from the terms alone (Lemma H1). `contributions_leave(spec, states)`: whether a nonzero contribution of a
term maps a state of `states` outside it (Lemma H2); when none does, the state set spans an invariant subspace.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, Optional, Tuple

import numpy as np

from .construct import StateSet, _apply_string
from .spec import ModelSpec

__all__ = ["spec_hermitian", "non_hermitian_part", "contributions_leave"]

_ZERO = (Fraction(0), Fraction(0))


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


def _coefficients(spec: ModelSpec) -> dict:
    """K = D^-1 H D as {((site, label), ...): (re, im)} in the product basis of _expand, sites increasing, identity
    factors left out, zero coefficients dropped. The products are linearly independent, so the coefficients are
    unique."""
    local, q, N = spec.local, spec.q, spec.n_sites
    fermionic = bool(local.is_fermionic)
    mats = {ch: _letter_matrix(local, ch) for t in spec.terms for ch in t.op}
    P = {(0, 0): (Fraction(1), Fraction(0)), (1, 1): (Fraction(-1), Fraction(0))}
    cache: dict = {}
    total: dict = {}
    for term in spec.terms:
        for c, sites in term.couplings:
            c = complex(c)
            coeff = (Fraction(c.real), Fraction(c.imag))
            if coeff == _ZERO:
                continue
            words: Dict[int, tuple] = {}                  # the factors on each site, left to right
            for ch, s in zip(term.op, sites):
                if fermionic and local.jw_letter(ch):     # string factors P on the other sites, then the letter
                    for l in (range(s + 1, N) if local.jw_string == "higher" else range(s)):
                        words[l] = words.get(l, ()) + ("P",)
                words[s] = words.get(s, ()) + (("o", ch),)
            parts = [((), coeff)]
            for s in sorted(words):
                w = words[s]
                if w not in cache:
                    M = None
                    for f in w:
                        F = P if f == "P" else mats[f[1]]
                        M = F if M is None else _matmul(M, F)
                    cache[w] = _expand(M, q, fermionic)
                parts = [(key if lab is None else key + ((s, lab),), _mul(v, x))
                         for key, v in parts for lab, x in cache[w].items()]
            for key, v in parts:
                o = total.get(key, _ZERO)
                total[key] = (o[0] + v[0], o[1] + v[1])
    return {k: v for k, v in total.items() if v != _ZERO}


def non_hermitian_part(spec: ModelSpec) -> Optional[dict]:
    """None when H = H^H exactly; otherwise one product of local operators whose coefficient in H is not the complex
    conjugate of the coefficient of its adjoint: {'operator': [[site, label], ...], 'coefficient', 'adjoint_coefficient'}
    (labels 'P' or [r, c] for the matrix unit |r><c| of the digits; coefficients of D^-1 H D as binary64 numbers)."""
    K = _coefficients(spec)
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
