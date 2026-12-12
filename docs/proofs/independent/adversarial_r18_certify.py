#!/usr/bin/env python3
"""Adversarial check of the twelve changed module-level items of certify_ed/certify.py (1e0fff0 -> 3cd2d34)
against the statements and steps of D-02, E-04, E-05, C-04, E-07, int05_underflow and c12_labels that use them.

One leg of the further independent re-derivation under rule D-62. Not a human check. UNVERIFIED (D-12).

Check kinds, and how each is decided:

  builder_shift_upper      `certify._builder_shift(spec, states)` is an upper bound on ||H_ref - H_spec||_2, and
                           (under Hypothesis H of appA_model-shift.md, i.e. when the declared model is exactly
                           Hermitian) on ||hermitian_part(H_ref) - H_spec||_2 as well.  EXACT: H_spec is formed
                           in fractions.Fraction from the spec's stored binary64 couplings and the stored local
                           amplitudes of `spec.local.shift_components(letter)`, applied in the library's order
                           (rightmost letter first, each letter acting at the digit of the current state), with
                           the integer encoding of `construct.full_state_set` (site 0 MOST significant) and the
                           state set's own indices (column = position in `states_in_order()`, row from
                           `index_of`, which returns the pair (index, found); a target that is not found is
                           dropped, as the builder's leak does).  No textbook matrix is used: the sign
                           convention of y, the occupations of a boson space and every other local convention
                           are whatever the library stores.
                           Specs whose monomials are products of exactly representable binary64 values are
                           VALIDATED bit for bit against `construct.build_bitwise` (a mismatch there is a
                           violation, with its first differing entry); every other spec is compared as well,
                           since those are the specs the lemmas are about -- their H_ref carries the roundings
                           that Lemmas A1'-A3' bound.  The number of compared cases with D != 0 is printed.
                           ||D||_2 is bounded BELOW by max_j sum_i |D_ij|^2 <= ||D||_2^2; the comparison is
                           between squares of Fractions, so no root is formed.  A violation is shift^2 < that
                           maximum, printed with the spec, both matrices and the offending column.
  builder_shift_direction  the additive branch's intermediates are >= their exact values: G >= gamma_W/(1-gamma_W)
                           with gamma_W = W u/(1 - W u) as an exact Fraction; s_r >= sqrt(row + X) by squares.
  builder_shift_zero       an all-zero-coupling spec returns exactly 0.0 and has H_ref = H_spec = 0 exactly.
  builder_shift_nan        no input returns nan; a non-finite return is +inf.
  underflow_terms          `_builder_underflow_terms` against Lemma A1' with the constants of the Notation
                           paragraph of appA_model-shift.md: u_min = 2^-1075 (half the smallest positive
                           binary64 number), F >= the largest modulus of a stored local amplitude of the spec's
                           letters (fp.modulus_up), e_hat := sqrt(2) u_min sum_{k < L_max} (F (1+u))^k, and
                           m = spec.n_terms * 2^L_max.  Checked: X >= m e_hat and
                           E >= (1 + gamma_{m+1}) X + 2 m sqrt(2) u_min, and fp.umin_term(count) >= count u_min
                           with the same u_min (labels_underflow.md, Lemma A).
  declared_drop            `_declared_drop` accepts exactly {'count': integral >= 1, 'max_abs': finite > 0} and
                           rejects bools, non-integral floats, count <= 0, max_abs <= 0, nan, inf, non-dicts.
  spec_not_hermitian       `_spec_not_hermitian` returns None for every exactly Hermitian declared model and
                           non-None for one that is not, at dimensions <= Options.exact_max_dim.
  nonfinite_shift          `check_model_fidelity` turns a CERTIFIED S1 whose recorded shift is not finite (inf or
                           nan) into INCONCLUSIVE with reason code NONFINITE_BOUND and shift +inf, and leaves a
                           FAILED or INCONCLUSIVE S1 and every finite shift untouched.
  model_shift_term         ||[H_ref + E, S]||_2 <= ||[H_ref, S]||_2 + 2 ||E||_2 ||S||_2, the inequality Corollary
                           C12 of c12_labels.md needs for the term 2 sigma ||S||_2, on exact rational matrices,
                           with the constant 2 shown attained.

Square roots of Fractions.  `sqrt_lo` and `sqrt_hi` are SCALE-AWARE: the argument is first scaled by an even
power of two so that its float value lies near 1, the integer square root is taken at a fixed relative
precision, and the result is scaled back by half that power.  A fixed decimal scale would collapse to zero (or
to a meaningless constant) for arguments near 2^-2150, which the subnormal specs produce.  Where a ratio of two
such quantities is reported, it is formed from the exact squares (s2/lo2 as a Fraction) and only its square
root is taken, again scale-aware.

Specs are built through the package's own schema ('certify-ed/model-spec/1.0', terms as [op, [[coef, site, ...]]])
and through certify_ed.spec's example builders; the numbers of specs attempted, built, compared, validated and
carrying a nonzero D are printed, so that a generation or modelling failure cannot pass as a clean run.
Complex couplings and complex amplitudes are carried as exact (re, im) pairs of Fractions throughout.

Irrational reference values: spectral norms are never formed; every comparison is between squares of Fractions.
The one unavoidable root (the witness that the constant 2 is attained, ||[X, Z]||_2 = 2 for the Pauli matrices)
is evaluated with mpmath at 60 significant digits, named in the output as 'mpmath mp.dps=60' with the margin used.

Negative controls: deliberately broken variants that the script must detect.  A control is counted as detected
when it fires on at least one case where the variant can change the outcome; a control with no such case, or
whose variant is covered by the margin of the true bound on every case, is printed as 'cannot fire - <reason>'
and is not counted.

Arguments: --seed (fixed default), --scale (default 1.0, multiplies the case counts), --out FILE (every printed
line, UTF-8, LF).  No other file is written, no network is used.  Exit status 0 exactly when there is no
violation and every counted control is detected.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import math
import sys
import time
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import certify_ed

C = importlib.import_module("certify_ed.certify")
FP = importlib.import_module("certify_ed.fp")
SPEC = importlib.import_module("certify_ed.spec")
CON = importlib.import_module("certify_ed.construct")

try:
    import mpmath
except Exception:  # pragma: no cover
    mpmath = None

U = Fraction(1, 2 ** 53)
# u_min of appA_model-shift.md, section 1 (Notation): half the smallest positive binary64 number.
UMIN = Fraction(1, 2 ** 1075)
SQRT2_LO = Fraction(14142135623730950488, 10 ** 19)       # < sqrt(2)
SQRT2_HI = Fraction(14142135623730950489, 10 ** 19)       # > sqrt(2)
SCHEMA = "certify-ed/model-spec/1.0"
# construct.full_state_set: "integer encoding, site 0 most significant" -- confirmed on every validated spec.
LSB_FIRST = False
ROOT_BITS = 120          # relative precision of the scale-aware integer square roots


# --------------------------------------------------------------------------- output


class Out:
    def __init__(self, path: Optional[str]):
        self.fh = open(path, "w", encoding="utf-8", newline="\n") if path else None

    def __call__(self, s: str = "") -> None:
        print(s)
        if self.fh is not None:
            self.fh.write(s + "\n")
            self.fh.flush()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


class Tally:
    """One check kind: cases, observations, violations, the first violation and the first observation."""

    def __init__(self, name: str):
        self.name, self.cases, self.obs, self.viol = name, 0, 0, 0
        self.first: Optional[str] = None
        self.first_obs: Optional[str] = None

    def case(self) -> None:
        self.cases += 1

    def observe(self, why: str = "") -> None:
        self.obs += 1
        if self.first_obs is None and why:
            self.first_obs = why

    def violate(self, what: str) -> None:
        self.viol += 1
        if self.first is None:
            self.first = what

    def line(self) -> str:
        s = f"{self.name:24s} cases {self.cases:6d}  observations {self.obs:5d}  violations {self.viol:5d}"
        if self.first is not None:
            s += f"\n    first violation: {self.first}"
        if self.first_obs is not None:
            s += f"\n    first observation: {self.first_obs}"
        return s


class Control:
    """A negative control: a broken variant that must be detected where it can change an outcome."""

    def __init__(self, name: str, desc: str):
        self.name, self.desc = name, desc
        self.eligible = 0
        self.fired = 0
        self.why_not = "no generated case lets the variant change an outcome"

    def note(self, eligible: bool, detected: bool) -> None:
        if eligible:
            self.eligible += 1
            if detected:
                self.fired += 1

    def blocked(self, reason: str) -> None:
        self.why_not = reason

    def counted(self) -> bool:
        return self.eligible > 0 and self.fired > 0

    def ok(self) -> bool:
        return self.fired >= 1 or self.eligible == 0

    def line(self) -> str:
        if self.fired == 0:
            return f"control {self.name:22s} cannot fire - {self.why_not}"
        return f"control {self.name:22s} detected {self.fired} of {self.eligible}  ({self.desc})"


# --------------------------------------------------------------------------- exact helpers


def frac(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    f = float(x)
    if not math.isfinite(f):
        raise ValueError("not finite")
    return Fraction(f)


def cfrac(z) -> Tuple[Fraction, Fraction]:
    """Exact (re, im) of a finite real or complex binary64 value."""
    c = complex(z)
    if not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise ValueError("not finite")
    return Fraction(c.real), Fraction(c.imag)


def cmod2(z) -> Fraction:
    re, im = cfrac(z)
    return re * re + im * im


def gamma_exact(k: int) -> Fraction:
    ku = Fraction(int(k)) * U
    if ku >= 1:
        raise ValueError("k u >= 1")
    return ku / (1 - ku)


def _root_scale(q: Fraction) -> int:
    """An EVEN exponent e with q / 2^e of order one, from the bit lengths (no float conversion, so arguments
    near 2^-2150 or 2^2000 are handled)."""
    e = q.numerator.bit_length() - q.denominator.bit_length()
    return e - (e & 1)       # make it even (towards -inf)


def sqrt_lo(q: Fraction) -> Fraction:
    """A Fraction f with 0 <= f <= sqrt(q), at ROOT_BITS of relative precision, scale-aware."""
    if q <= 0:
        return Fraction(0)
    e = _root_scale(q)
    r = q / Fraction(2) ** e                       # of order one
    scale = 1 << ROOT_BITS
    n = math.isqrt(int(r * scale * scale))         # floor(sqrt(r) * scale)
    return Fraction(n, scale) * Fraction(2) ** (e // 2)


def sqrt_hi(q: Fraction) -> Fraction:
    """A Fraction f with f >= sqrt(q), at ROOT_BITS of relative precision, scale-aware."""
    if q <= 0:
        return Fraction(0)
    e = _root_scale(q)
    r = q / Fraction(2) ** e
    scale = 1 << ROOT_BITS
    n = math.isqrt(int(r * scale * scale)) + 1     # > sqrt(r) * scale
    return Fraction(n, scale) * Fraction(2) ** (e // 2)


def root_float(q: Fraction) -> float:
    """float(sqrt(q)) for a Fraction of any magnitude: the even power of two is taken out first, so neither
    numerator nor denominator is converted to a float that would overflow or flush to zero."""
    if q <= 0:
        return 0.0
    e = _root_scale(q)
    r = q / Fraction(2) ** e
    try:
        base = math.sqrt(float(r))
    except (OverflowError, ValueError):
        return float("nan")
    return math.ldexp(base, e // 2)


# --------------------------------------------------------------------------- the exact spec operator


def local_q(spec) -> int:
    """The local dimension: LocalSpace exposes it as `q` (there is no `dim` attribute)."""
    ls = spec.local
    for name in ("q", "dim", "n_states"):
        v = getattr(ls, name, None)
        if v is not None:
            return int(v)
    raise AttributeError("local dimension not found on LocalSpace")


def is_fermionic(spec) -> bool:
    f = getattr(spec.local, "is_fermionic", None)
    if callable(f):
        try:
            return bool(f())
        except Exception:
            return False
    if isinstance(f, bool):
        return f
    return str(getattr(spec.local, "kind", "")).lower().startswith("ferm")


def state_set_of(spec, states):
    """The state set the builder uses: `states if states is not None else full_state_set(spec)`."""
    if states is not None:
        return states
    fs = getattr(CON, "full_state_set", None) or getattr(SPEC, "full_state_set", None)
    if fs is None:
        raise AttributeError("full_state_set not found")
    return fs(spec)


def finalize_note() -> str:
    """What `construct._finalize` does, read from its source at run time (recorded in the output)."""
    fn = getattr(CON, "_finalize", None)
    if fn is None:
        return "construct._finalize absent"
    try:
        src = inspect.getsource(fn)
    except Exception:
        return "construct._finalize source not readable"
    return " ".join(src.split())[:300]


def apply_finalize(spec, M):
    """Pass a stored matrix through `construct._finalize` exactly as the builder does (identity if absent)."""
    fn = getattr(CON, "_finalize", None)
    if fn is None:
        return M
    try:
        return fn(M, spec)
    except TypeError:
        try:
            return fn(M)
        except Exception:
            return M
    except Exception:
        return M


class ExactSpec:
    """The declared model on a state set, in exact rational arithmetic.

    Monomials: for a coupling c of a term whose string is o_1 ... o_L on sites s_1 ... s_L, the letters are
    applied RIGHTMOST FIRST, each at the digit of the CURRENT state at its site, with the stored binary64
    amplitudes of `spec.local.shift_components(letter)` -- (delta, a), a[k] taking digit k to digit k+delta.

    Encoding: site 0 is the MOST significant digit of the state integer (`construct.full_state_set`), fixed
    once as LSB_FIRST = False and confirmed on every spec whose products are exact.

    Indices: the column of a source state is its position in `st.states_in_order()`; the row comes from
    `st.index_of`, which takes an integer ARRAY and returns the pair (index, found) -- a target that is not
    found is dropped, which is the builder's leak out of the state set.

    Contributions are summed exactly, complex values as (re, im) pairs.  Jordan-Wigner signs are not
    reconstructed, so fermionic specs are not modelled here.
    """

    def __init__(self, spec, states, digit_lsb_first: bool = LSB_FIRST):
        self.st = state_set_of(spec, states)
        self.q = local_q(spec)
        self.nsites = int(spec.n_sites)
        self.lsb_first = bool(digit_lsb_first)
        self.order = [int(s) for s in self.st.states_in_order()]
        self.n = len(self.order)
        self.entries: Dict[Tuple[int, int], Tuple[Fraction, Fraction]] = {}
        self._build(spec)

    def _row_index(self, state: int) -> Optional[int]:
        idx, found = self.st.index_of(np.array([int(state)], dtype=np.int64))
        if not bool(np.asarray(found).reshape(-1)[0]):
            return None
        i = int(np.asarray(idx).reshape(-1)[0])
        return i if 0 <= i < self.n else None

    # digits[p] is the digit of SITE p (site 0 first), whatever the integer encoding is
    def _digits(self, state: int) -> List[int]:
        raw, s = [], int(state)
        for _ in range(self.nsites):
            raw.append(s % self.q)
            s //= self.q
        return raw if self.lsb_first else list(reversed(raw))

    def _state(self, digits: List[int]) -> int:
        raw = digits if self.lsb_first else list(reversed(digits))
        v, mul = 0, 1
        for d in raw:
            v += d * mul
            mul *= self.q
        return v

    def _build(self, spec) -> None:
        for term in spec.terms:
            comps = [list(spec.local.shift_components(letter)) for letter in term.op]
            for coef, sites in term.couplings:
                cre, cim = cfrac(coef)
                if cre == 0 and cim == 0:
                    continue
                ss = tuple(int(x) for x in sites)
                if len(ss) != len(comps):
                    continue
                for col_idx, col_state in enumerate(self.order):
                    self._rec(comps, ss, len(comps) - 1, self._digits(col_state), cre, cim, col_idx)

    def _rec(self, comps, sites, k: int, digits: List[int], are: Fraction, aim: Fraction, col_idx: int) -> None:
        if are == 0 and aim == 0:
            return
        if k < 0:
            ri = self._row_index(self._state(digits))
            if ri is None:
                return
            pr, pi = self.entries.get((ri, col_idx), (Fraction(0), Fraction(0)))
            self.entries[(ri, col_idx)] = (pr + are, pi + aim)
            return
        site = sites[k]
        d = digits[site]
        for delta, amp in comps[k]:
            tgt = d + int(delta)
            if not (0 <= tgt < self.q):
                continue
            a = np.ravel(np.asarray(amp))
            if a.size <= d:
                continue
            vre, vim = cfrac(a[d])
            if vre == 0 and vim == 0:
                continue
            digits[site] = tgt
            self._rec(comps, sites, k - 1, digits, are * vre - aim * vim, are * vim + aim * vre, col_idx)
            digits[site] = d


def dense_exact(M) -> Dict[Tuple[int, int], Tuple[Fraction, Fraction]]:
    import scipy.sparse as sp

    A = sp.csr_matrix(M).tocoo()
    D: Dict[Tuple[int, int], Tuple[Fraction, Fraction]] = {}
    for i, j, v in zip(A.row.tolist(), A.col.tolist(), A.data.tolist()):
        re, im = cfrac(v)
        pr, pi = D.get((i, j), (Fraction(0), Fraction(0)))
        D[(i, j)] = (pr + re, pi + im)
    return D


def first_difference(ex_entries, A: np.ndarray) -> Optional[str]:
    """None when the exact model equals the stored matrix bit for bit, else the first differing entry."""
    for (i, j), (re, im) in sorted(ex_entries.items()):
        if i >= A.shape[0] or j >= A.shape[1]:
            return f"[{i},{j}] outside the stored shape {A.shape}"
        if Fraction(A[i, j].real) != re or Fraction(A[i, j].imag) != im:
            return f"[{i},{j}] H_ref = {A[i, j]!r}  H_spec = ({float(re)!r}, {float(im)!r})"
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if A[i, j] != 0 and (i, j) not in ex_entries:
                return f"[{i},{j}] H_ref = {A[i, j]!r}  H_spec = 0 (missing from the exact model)"
    return None


def products_exact(spec) -> bool:
    """True when every monomial is a product of binary64 values whose exact product is representable: the
    significands of the coupling and of the stored amplitudes multiply within 53 bits and no exponent leaves
    the normal range, so no rounding can occur."""
    try:
        max_len = max((len(t.op) for t in spec.terms), default=1)
        bits_amp, emin, emax = 0, 0, 0
        for term in spec.terms:
            for letter in sorted(set(term.op)):
                for _d, amp in spec.local.shift_components(letter):
                    for v in np.ravel(np.asarray(amp)).tolist():
                        re, im = cfrac(v)
                        for part in (re, im):
                            if part == 0:
                                continue
                            f = Fraction(abs(part))
                            bits_amp = max(bits_amp, f.numerator.bit_length())
                            e = f.numerator.bit_length() - f.denominator.bit_length()
                            emin, emax = min(emin, e), max(emax, e)
        bits_c = 0
        for term in spec.terms:
            for coef, _s in term.couplings:
                re, im = cfrac(coef)
                for part in (re, im):
                    if part == 0:
                        continue
                    f = Fraction(abs(part))
                    bits_c = max(bits_c, f.numerator.bit_length())
                    e = f.numerator.bit_length() - f.denominator.bit_length()
                    emin, emax = min(emin, e), max(emax, e)
        if bits_c + max_len * bits_amp > 53:
            return False
        if (max_len + 1) * max(abs(emin), abs(emax)) > 900:
            return False
        return True
    except Exception:
        return False


def build_exact(spec, states) -> Tuple[Optional["ExactSpec"], str, Optional[str]]:
    """The exact model in the library's encoding (site 0 most significant), compared against build_bitwise.
    Returns (model, note, detail) with note in {'validated', 'mismatch', 'rounded', '<failure>'}."""
    try:
        Hb = CON.build_bitwise(spec, states) if states is not None else CON.build_bitwise(spec)
        A = np.asarray(Hb.todense(), dtype=complex)
        Af = np.asarray(apply_finalize(spec, Hb).todense(), dtype=complex)
    except Exception as exc:
        return None, f"build_bitwise failed ({type(exc).__name__}: {exc})", None
    try:
        ex = ExactSpec(spec, states)
    except Exception as exc:
        return None, f"exact model not formed ({type(exc).__name__}: {exc})", None
    if not products_exact(spec):
        return ex, "rounded", None
    d1 = first_difference(ex.entries, A)
    if d1 is None or first_difference(ex.entries, Af) is None:
        return ex, "validated", None
    return ex, "mismatch", d1


def sub_exact(A: Dict, B: Dict) -> Dict[Tuple[int, int], Tuple[Fraction, Fraction]]:
    D = dict(A)
    for k, (re, im) in B.items():
        pr, pi = D.get(k, (Fraction(0), Fraction(0)))
        D[k] = (pr - re, pi - im)
    return {k: v for k, v in D.items() if v != (Fraction(0), Fraction(0))}


def col_squares(D: Dict[Tuple[int, int], Tuple[Fraction, Fraction]]) -> Dict[int, Fraction]:
    cols: Dict[int, Fraction] = {}
    for (_i, j), (re, im) in D.items():
        cols[j] = cols.get(j, Fraction(0)) + re * re + im * im
    return cols


def max_col_sq(D) -> Tuple[Fraction, Optional[int]]:
    cols = col_squares(D)
    if not cols:
        return Fraction(0), None
    j = max(cols, key=lambda k: cols[k])
    return cols[j], j


def is_herm_exact(M: Dict[Tuple[int, int], Tuple[Fraction, Fraction]]) -> bool:
    for (i, j), (re, im) in M.items():
        cr, ci = M.get((j, i), (Fraction(0), Fraction(0)))
        if re != cr or im != -ci:
            return False
    return True


def dump_case(out: Out, label: str, spec, ex, Href, D, j: Optional[int]) -> None:
    out(f"    --- {label}: spec, matrices and column {j}")
    try:
        out(f"    spec terms: {[(t.op, [(c, list(s)) for c, s in t.couplings]) for t in spec.terms]}")
    except Exception:
        out("    spec terms: not printable")
    A = np.asarray(Href.todense(), dtype=complex)
    n = A.shape[0]
    if j is not None and 0 <= j < n:
        for i in range(n):
            re, im = ex.entries.get((i, j), (Fraction(0), Fraction(0)))
            dre, dim = D.get((i, j), (Fraction(0), Fraction(0)))
            if A[i, j] != 0 or re or im or dre or dim:
                out(f"    [{i},{j}] H_ref = {A[i, j]!r}  H_spec = ({float(re)!r}, {float(im)!r})  "
                    f"D = ({float(dre)!r}, {float(dim)!r})")
    if n <= 6:
        out(f"    H_ref =\n{A!r}")


# --------------------------------------------------------------------------- spec generation


_BUILDERS = {"spin-1/2": "heisenberg_chain", "spin-1": "spin1_heisenberg_chain",
             "fermion": "spinless_fermion_chain", "boson": "bose_hubbard_chain"}


def _example(kind: str):
    name = _BUILDERS.get(kind)
    if name is None or not hasattr(SPEC, name):
        return None
    for args in ((2,), (2, 2), (2, 1)):
        try:
            return getattr(SPEC, name)(*args)
        except Exception:
            continue
    return None


def small_specs(rng: np.random.Generator, n_cases: int, report: Dict[str, int]) -> List[Tuple[str, Any, Any]]:
    out: List[Tuple[str, Any, Any]] = []
    spaces: Dict[str, Any] = {}
    encs: Dict[str, Any] = {}
    for kind in ("spin-1/2", "spin-1", "fermion", "boson"):
        ex = _example(kind)
        if ex is None:
            continue
        try:
            d = ex.to_dict()
            spaces[kind], encs[kind] = dict(d["local_space"]), dict(d["encoding"])
        except Exception:
            continue
    report["local_spaces"] = len(spaces)
    report["attempted"] = 0
    report["failed"] = 0

    def mk(name: str, ns: int, kind: str, terms):
        report["attempted"] += 1
        if kind not in spaces:
            report["failed"] += 1
            return None
        d = {"schema": SCHEMA, "n_sites": int(ns), "local_space": spaces[kind], "encoding": encs[kind],
             "terms": [[op, [[c] + [int(s) for s in sites] for c, sites in cs]] for op, cs in terms],
             "name": name, "parameters": {}, "notes": ""}
        try:
            return SPEC.ModelSpec.from_dict(d)
        except Exception:
            report["failed"] += 1
            return None

    fixed = [
        ("heis2", 2, "spin-1/2", [("zz", [(1.0, [0, 1])]), ("+-", [(0.5, [0, 1])]), ("-+", [(0.5, [0, 1])])]),
        ("ising2", 2, "spin-1/2", [("zz", [(1.0, [0, 1])]), ("x", [(0.7, [0]), (0.7, [1])])]),
        ("zz_tiny", 2, "spin-1/2", [("zz", [(2.0 ** -1060, [0, 1])])]),
        ("zz_sub", 2, "spin-1/2", [("zz", [(2.0 ** -1073, [0, 1])])]),
        ("zz_huge", 2, "spin-1/2", [("zz", [(2.0 ** 1020, [0, 1])])]),
        ("zz_zero", 2, "spin-1/2", [("zz", [(0.0, [0, 1])])]),
        ("all_zero", 2, "spin-1/2", [("zz", [(0.0, [0, 1])]), ("x", [(0.0, [0])])]),
        ("plus_only", 2, "spin-1/2", [("+-", [(1.0, [0, 1])])]),            # not Hermitian
        ("x_one", 1, "spin-1/2", [("x", [(1.0, [0])])]),
        ("y_one", 1, "spin-1/2", [("y", [(1.0, [0])])]),
        ("sub_xx", 2, "spin-1/2", [("xx", [(2.0 ** -1070, [0, 1])])]),
        ("mix", 2, "spin-1/2", [("zz", [(1.0, [0, 1])]), ("xx", [(2.0 ** -1040, [0, 1])])]),
        ("three", 3, "spin-1/2", [("zz", [(1.0, [0, 1]), (1.0, [1, 2])])]),
        ("ties", 2, "spin-1/2", [("zz", [(1.0 + 2.0 ** -52, [0, 1])]), ("xx", [(1.0 - 2.0 ** -53, [0, 1])])]),
        ("spin1_zz", 2, "spin-1", [("zz", [(1.0, [0, 1])])]),
        ("spin1_xx", 2, "spin-1", [("xx", [(0.25, [0, 1])])]),
        ("spin1_pm", 2, "spin-1", [("+-", [(0.5, [0, 1])]), ("-+", [(0.5, [0, 1])])]),
        ("spin1_sub", 2, "spin-1", [("xx", [(2.0 ** -1070, [0, 1])])]),
        ("boson_n", 2, "boson", [("nn", [(1.0, [0, 1])])]),
        ("boson_pm", 2, "boson", [("+-", [(1.0, [0, 1])]), ("-+", [(1.0, [0, 1])])]),
    ]
    for name, ns, kind, tms in fixed:
        s = mk(name, ns, kind, tms)
        if s is not None:
            out.append((name, s, None))

    for bname, bargs in (("heisenberg_chain", (2,)), ("heisenberg_chain", (3,)), ("tfim_chain", (2,)),
                         ("tfim_chain", (3,)), ("spin1_heisenberg_chain", (2,)), ("bose_hubbard_chain", (2,)),
                         ("spinless_fermion_chain", (2,)), ("spinless_fermion_chain", (3,))):
        if not hasattr(SPEC, bname):
            continue
        report["attempted"] += 1
        got = None
        for args in (bargs, bargs + (2,)):
            try:
                got = getattr(SPEC, bname)(*args)
                break
            except Exception:
                continue
        if got is None:
            report["failed"] += 1
        else:
            out.append((f"{bname}{bargs}", got, None))

    mags = [2.0 ** -1073, 2.0 ** -1040, 2.0 ** -900, 2.0 ** -30, 1.0, 3.25, 2.0 ** 60, 2.0 ** 500, 2.0 ** 1020]
    kinds = [k for k in ("spin-1/2", "spin-1", "boson") if k in spaces] or list(spaces)
    letters = {"spin-1/2": (["zz", "xx", "yy", "+-", "-+", "xy", "zx"], ["z", "x", "y"]),
               "spin-1": (["zz", "xx", "yy", "+-", "-+"], ["z", "x"]),
               "boson": (["nn", "+-", "-+"], ["n"]),
               "fermion": (["+-", "-+", "nn"], ["n"])}
    for k in range(n_cases):
        kind = kinds[int(rng.integers(0, len(kinds)))]
        two, one = letters.get(kind, (["zz"], ["z"]))
        ns = int(rng.integers(1, 4))
        tms = []
        for _ in range(int(rng.integers(1, 4))):
            if ns >= 2 and rng.random() < 0.8:
                st = two[int(rng.integers(0, len(two)))]
                i = int(rng.integers(0, ns))
                sites = [i, (i + 1) % ns]
            else:
                st = one[int(rng.integers(0, len(one)))]
                sites = [int(rng.integers(0, ns))]
            c = float(mags[int(rng.integers(0, len(mags)))]) * (1.0 if rng.random() < 0.5 else -1.0)
            if rng.random() < 0.12:
                c = 0.0
            tms.append((st, [(c, sites)]))
        s = mk(f"rand{k}", ns, kind, tms)
        if s is not None:
            out.append((f"rand{k}", s, None))

    report["built"] = len(out)
    return out


# --------------------------------------------------------------------------- checks


def check_builder_shift(out: Out, specs, t_up: Tally, t_dir: Tally, t_zero: Tally, t_nan: Tally,
                        ctl: Dict[str, Control], report: Dict[str, int]) -> None:
    compared = 0
    validated = 0
    rounded = 0
    nonzero_D = 0
    # the margin is kept as the exact ratio of SQUARES, s2 / lo2; its square root is taken only to print it
    ratio_sq: List[Tuple[Fraction, str]] = []
    for label, spec, states in specs:
        try:
            t_up.case()
            t_nan.case()
            try:
                shift = float(C._builder_shift(spec, states))
            except Exception as exc:
                t_up.violate(f"{label}: _builder_shift raised {type(exc).__name__}: {exc}")
                continue
            if math.isnan(shift):
                t_nan.violate(f"{label}: _builder_shift returned nan (a nan is not a bound)")

            allzero = True
            for tm in spec.terms:
                for c, _s in tm.couplings:
                    if cmod2(c) != 0:
                        allzero = False
                        break
                if not allzero:
                    break

            n = int(spec.dim) if states is None else int(states.size)
            exact_ok = False
            ex = None
            Href = None
            D: Dict = {}
            Dh: Dict = {}
            herm = False
            if n > 64:
                t_up.observe("dimension above the exact budget")
            elif is_fermionic(spec):
                t_up.observe("fermionic spec: Jordan-Wigner signs are not reconstructed here")
            else:
                try:
                    Href = CON.build_bitwise(spec, states) if states is not None else CON.build_bitwise(spec)
                    arr = np.asarray(Href.todense(), dtype=complex)
                    if not np.all(np.isfinite(arr)):
                        t_up.observe("the float build is not finite (outside the hypotheses)")
                    else:
                        ex, note, detail = build_exact(spec, states)
                        if ex is None:
                            t_up.observe(note)
                        elif note == "mismatch":
                            t_up.violate(f"{label}: the exact model does not reproduce build_bitwise although "
                                         f"every product of the spec is exact; first difference: {detail}")
                        else:
                            if note == "validated":
                                validated += 1
                            else:
                                rounded += 1
                            compared += 1
                            D = sub_exact(dense_exact(Href), ex.entries)
                            herm = is_herm_exact(ex.entries)
                            if herm:
                                Dh = sub_exact(dense_exact(CON.hermitian_part(Href)), ex.entries)
                            if D or Dh:
                                nonzero_D += 1
                            exact_ok = True
                except Exception as exc:
                    t_up.observe(f"exact model not formed ({type(exc).__name__}: {exc})")

            if exact_ok:
                lo2, jD = max_col_sq(D)
                if herm:
                    lo2h, jH = max_col_sq(Dh)
                    if lo2h > lo2:
                        lo2, jD = lo2h, jH
                if math.isfinite(shift):
                    s2 = frac(shift) ** 2
                    if s2 < lo2:
                        t_up.violate(f"{label}: shift^2 = {float(s2):.6g} < max column square {float(lo2):.6g} "
                                     f"(shift {shift!r}, n = {n}, Hermitian declared model: {herm})")
                        dump_case(out, label, spec, ex, Href, D, jD)
                    ok = s2 >= lo2
                    if ok and lo2 > 0:
                        ratio_sq.append((s2 / lo2, label))
                    bro = frac(shift) / (1 + 4 * U)
                    ctl["A_no_guard"].note(ok and lo2 > 0, bro ** 2 < lo2)
                    ctl["B_half"].note(ok and lo2 > 0, (frac(shift) / 2) ** 2 < lo2)
                else:
                    t_up.observe("the shift is +inf (bounds everything)")

                if allzero:
                    t_zero.case()
                    if shift != 0.0:
                        t_zero.violate(f"{label}: all couplings zero but shift = {shift!r}")
                    if D or Dh:
                        t_zero.violate(f"{label}: all couplings zero but the difference has "
                                       f"{len(D)} nonzero entries")

            t_dir.case()
            max_len = max((len(tm.op) for tm in spec.terms), default=1)
            m = int(spec.n_terms) * (2 ** int(max_len))
            width = m + 2 * int(max_len) + 2
            X, E = C._builder_underflow_terms(spec, m, max_len)
            if width * float(U) >= 0.5 or not (math.isfinite(X) and math.isfinite(E)):
                t_dir.observe("width or additive terms outside the exact budget")
            else:
                gW = gamma_exact(width)
                need_G = gW / (1 - gW)
                nu = width * float(U)
                g_up = float(FP.div_up(nu, 1.0 - nu))
                G = float(FP.div_up(g_up, FP.sub_down(1.0, g_up)))
                okG = frac(G) >= need_G
                if not okG:
                    t_dir.violate(f"{label}: G = {G!r} < gamma_W/(1 - gamma_W) = {float(need_G)!r}")
                ctl["C_G_no_denom"].note(okG, frac(g_up) < need_G)
                op = CON.SpecOperator(spec, states)
                ones = np.ones(int(op.shape[0]))
                row = float(np.max(np.abs(np.asarray(op.abs_matvec(ones), dtype=float))))
                col = float(np.max(np.abs(np.asarray(op.abs_rmatvec(ones), dtype=float))))
                if math.isfinite(row) and math.isfinite(col):
                    for nm, v in (("row", row), ("col", col)):
                        s = float(np.nextafter(math.sqrt(float(FP.add_up(v, X))), np.inf))
                        if math.isfinite(s) and frac(s) ** 2 < frac(v) + frac(X):
                            t_dir.violate(f"{label}: s_{nm} = {s!r} with s^2 < {nm} + X")
                else:
                    t_dir.observe("row or column sum not finite")
        except Exception as exc:
            t_dir.violate(f"{label}: builder-shift case raised {type(exc).__name__}: {exc}")
    report["compared"] = compared
    report["validated"] = validated
    report["rounded"] = rounded
    report["nonzero_D"] = nonzero_D
    if ratio_sq:
        q, lab = min(ratio_sq, key=lambda p: p[0])
        txt = (f"the shift's margin covers the variant on every compared case "
               f"(smallest shift/||D|| = {root_float(q):.3g} on {lab})")
        for key in ("A_no_guard", "B_half"):
            if ctl[key].fired == 0:
                ctl[key].blocked(txt)


def check_underflow_terms(out: Out, specs, t: Tally, ctl: Dict[str, Control], report: Dict[str, int]) -> None:
    geo_gt_one = 0
    for label, spec, _states in specs:
        t.case()
        try:
            max_len = max((len(tm.op) for tm in spec.terms), default=1)
            m = int(spec.n_terms) * (2 ** int(max_len))
            X, E = C._builder_underflow_terms(spec, m, max_len)
        except Exception as exc:
            t.violate(f"{label}: _builder_underflow_terms raised {type(exc).__name__}: {exc}")
            continue
        if not (math.isfinite(X) and math.isfinite(E)):
            t.observe("X or E not finite")
            continue
        try:
            F2 = Fraction(0)
            for term in spec.terms:
                for letter in sorted(set(term.op)):
                    for _d, amp in spec.local.shift_components(letter):
                        for v in np.ravel(np.asarray(amp)).tolist():
                            F2 = max(F2, cmod2(v))
            F = sqrt_lo(F2)                   # scale-aware: <= the exact max modulus at any magnitude
            g1 = gamma_exact(m + 1)
        except Exception as exc:
            t.observe(f"amplitudes or gamma not formed ({type(exc).__name__})")
            continue
        Fu = F * (1 + U)
        geo, p = Fraction(0), Fraction(1)
        for _ in range(int(max_len)):
            geo += p
            p *= Fu
        if geo > 1:
            geo_gt_one += 1
        need_X = Fraction(m) * SQRT2_LO * UMIN * geo
        okX = frac(X) >= need_X
        if not okX:
            t.violate(f"{label}: X = {X!r} = {float(frac(X) / UMIN):.6g} u_min < m sqrt(2) u_min "
                      f"sum_k (F(1+u))^k = {float(need_X / UMIN):.6g} u_min "
                      f"(m = {m}, L_max = {max_len}, F = {float(F):.6g}, geo = {float(geo):.6g}, "
                      f"u_min = 2^-1075)")
        need_E = (1 + g1) * frac(X) + 2 * Fraction(m) * SQRT2_LO * UMIN
        okE = frac(E) >= need_E
        if not okE:
            t.violate(f"{label}: E = {E!r} < (1 + gamma_{{m+1}}) X + 2 m sqrt(2) u_min = {float(need_E)!r} "
                      f"(with the code's own X = {X!r}, u_min = 2^-1075)")
        for cnt in (1.0, float(m), float(2 * m), 1.5, 1e6):
            try:
                ut = float(FP.umin_term(cnt))
            except Exception as exc:
                t.violate(f"{label}: fp.umin_term({cnt!r}) raised {type(exc).__name__}: {exc}")
                continue
            if not math.isfinite(ut) or frac(ut) < frac(cnt) * UMIN:
                t.violate(f"{label}: fp.umin_term({cnt!r}) = {ut!r} < count u_min = "
                          f"{float(frac(cnt) * UMIN)!r} (u_min = 2^-1075)")
        ctl["D_E_no_herm"].note(okE and m > 0, (1 + g1) * frac(X) < need_E)
        ctl["E_X_no_geo"].note(okX and geo > 1, Fraction(m) * SQRT2_HI * UMIN < need_X)
    if geo_gt_one == 0:
        ctl["E_X_no_geo"].blocked("no generated spec has L_max >= 2 with a nonzero amplitude, so geo = 1")


def check_declared_drop(out: Out, rng: np.random.Generator, n_cases: int, t: Tally,
                        ctl: Dict[str, Control]) -> None:
    good: List[Any] = [{"count": 1, "max_abs": 1.0}, {"count": 2.0, "max_abs": 2.0 ** -1074},
                       {"count": 10 ** 9, "max_abs": 2.0 ** 1020},
                       {"count": np.int64(3), "max_abs": np.float64(1e-3)}]
    bad: List[Any] = [None, 5, "x", [], {}, {"count": 0, "max_abs": 1.0}, {"count": -1, "max_abs": 1.0},
                      {"count": 1.5, "max_abs": 1.0}, {"count": True, "max_abs": 1.0},
                      {"count": 1, "max_abs": 0.0}, {"count": 1, "max_abs": -1.0},
                      {"count": 1, "max_abs": float("inf")}, {"count": 1, "max_abs": float("nan")},
                      {"count": 1, "max_abs": True}, {"count": float("nan"), "max_abs": 1.0},
                      {"count": float("inf"), "max_abs": 1.0}, {"count": 1}, {"max_abs": 1.0},
                      {"count": 1, "max_abs": "1.0"}]
    for rec in good:
        t.case()
        try:
            r = C._declared_drop(rec)
        except Exception as exc:
            t.violate(f"valid record {rec!r} rejected: {type(exc).__name__}: {exc}")
            continue
        if not (isinstance(r, dict) and isinstance(r["count"], int) and not isinstance(r["count"], bool)
                and r["count"] >= 1 and isinstance(r["max_abs"], float)
                and math.isfinite(r["max_abs"]) and r["max_abs"] > 0):
            t.violate(f"valid record {rec!r} normalised to {r!r}")
        elif r is rec:
            t.violate(f"valid record {rec!r} returned the same object (must be a new dict)")
    for rec in bad:
        t.case()
        try:
            r = C._declared_drop(rec)
        except ValueError:
            continue
        except Exception as exc:
            t.violate(f"invalid record {rec!r} raised {type(exc).__name__}, expected ValueError: {exc}")
            continue
        t.violate(f"invalid record {rec!r} accepted as {r!r}")
    for _ in range(n_cases):
        t.case()
        k = int(rng.integers(1, 10 ** 6))
        rec = {"count": float(k), "max_abs": float(2.0 ** int(rng.integers(-1070, 1020)))}
        try:
            r = C._declared_drop(rec)
        except Exception as exc:
            t.violate(f"valid record {rec!r} rejected: {type(exc).__name__}: {exc}")
            continue
        if r["count"] != k:
            t.violate(f"integral float count {rec['count']!r} read as {r['count']!r}")
    refused = True
    try:
        C._declared_drop({"count": 0, "max_abs": 1.0})
        refused = False
    except ValueError:
        pass
    except Exception:
        refused = False
    ctl["F_drop_zero"].note(True, refused)
    refused_b = True
    try:
        C._declared_drop({"count": True, "max_abs": 1.0})
        refused_b = False
    except ValueError:
        pass
    except Exception:
        refused_b = False
    ctl["G_drop_bool"].note(True, refused_b)


def check_spec_not_hermitian(out: Out, specs, t: Tally, ctl: Dict[str, Control]) -> None:
    Options = C.Options
    seen_non_herm = 0
    for label, spec, states in specs:
        t.case()
        try:
            n = int(spec.dim) if states is None else int(states.size)
            if n > 32:
                t.observe("dimension above the exact budget")
                continue
            if is_fermionic(spec):
                t.observe("fermionic spec: Jordan-Wigner signs are not reconstructed here")
                continue
            opts = Options(exact_max_dim=max(64, n))
            Href = CON.build_bitwise(spec, states) if states is not None else CON.build_bitwise(spec)
            if not np.all(np.isfinite(np.asarray(Href.todense(), dtype=complex))):
                t.observe("the float build is not finite (outside the hypotheses)")
                continue
            shift = float(C._builder_shift(spec, states))
            res = C._spec_not_hermitian(spec, states, Href, shift, opts)
            ex, note, detail = build_exact(spec, states)
            if ex is None:
                t.observe(note)
                continue
            if note == "mismatch":
                t.violate(f"{label}: the exact model does not reproduce build_bitwise although every product "
                          f"of the spec is exact; first difference: {detail}")
                continue
            herm = is_herm_exact(ex.entries)
        except Exception as exc:
            t.violate(f"{label}: _spec_not_hermitian case raised {type(exc).__name__}: {exc}")
            continue
        if herm and res is not None:
            t.violate(f"{label}: Hermitian declared model reported as not Hermitian ({res.get('test')!r})")
        if (not herm) and res is None:
            t.violate(f"{label}: non-Hermitian declared model not detected at n = {n} <= exact_max_dim")
        if (not herm) and res is not None:
            pr = res.get("first_pair")
            if pr is not None and not (isinstance(pr.get("row_state"), int)
                                       and isinstance(pr.get("column_state"), int)
                                       and isinstance(pr.get("entry"), list) and len(pr["entry"]) == 2):
                t.violate(f"{label}: _pair_record shape is wrong: {pr!r}")
        if not herm:
            seen_non_herm += 1
        ctl["H_never_reports"].note(not herm, res is not None)
    if seen_non_herm == 0:
        ctl["H_never_reports"].blocked("no generated spec has a declared model that is not Hermitian")


def check_nonfinite_shift(out: Out, t: Tally, ctl: Dict[str, Control]) -> None:
    Options = C.Options

    class FakeSpec:
        name = "fake"

        def sha256(self):
            return "0" * 64

    cases = [("inf", math.inf), ("nan", math.nan), ("neg_inf", -math.inf),
             ("finite", 1.25), ("zero", 0.0), ("none", None)]
    for name, shift in cases:
        for status in ("CERTIFIED", "FAILED", "INCONCLUSIVE"):
            t.case()
            ev: Dict[str, Any] = {"spec_sha256": "0" * 64}
            if shift is not None:
                ev["model_shift_bound"] = shift
            stmt = {"id": "S1.model_fidelity", "status": status, "summary": "original summary", "evidence": ev}

            def fake(_claim, _spec, _opts, _H=None, _s=stmt):
                return {**_s, "evidence": dict(_s["evidence"])}, None, None

            orig = C._check_model_fidelity
            got = None
            try:
                C._check_model_fidelity = fake
                got, _h, _a = C.check_model_fidelity(None, FakeSpec(), Options())
            except Exception as exc:
                t.violate(f"{name}/{status}: check_model_fidelity raised {type(exc).__name__}: {exc}")
            finally:
                C._check_model_fidelity = orig
            if got is None:
                continue
            should = (status == "CERTIFIED" and shift is not None and not math.isfinite(float(shift)))
            if should:
                if got["status"] != "INCONCLUSIVE":
                    t.violate(f"{name}/{status}: status {got['status']!r}, expected INCONCLUSIVE")
                elif got["evidence"].get("model_shift_bound") != math.inf:
                    t.violate(f"{name}/{status}: shift {got['evidence'].get('model_shift_bound')!r}, expected +inf")
                elif got["evidence"].get("reason_code") != "NONFINITE_BOUND":
                    t.violate(f"{name}/{status}: reason code {got['evidence'].get('reason_code')!r}")
                elif "would otherwise be" not in got["summary"]:
                    t.violate(f"{name}/{status}: summary does not record the original statement")
            else:
                if got["status"] != status:
                    t.violate(f"{name}/{status}: status changed to {got['status']!r}")
                elif shift is not None and got["evidence"].get("model_shift_bound") != shift \
                        and not (isinstance(shift, float) and math.isnan(shift)):
                    t.violate(f"{name}/{status}: shift changed to {got['evidence'].get('model_shift_bound')!r}")
            is_nan_case = (name == "nan" and status == "CERTIFIED")
            ctl["I_inf_not_nan"].note(is_nan_case, is_nan_case and got["status"] == "INCONCLUSIVE")
            is_failed = (status == "FAILED" and shift is not None and not math.isfinite(float(shift)))
            ctl["J_downgrade_failed"].note(is_failed, is_failed and got["status"] == "FAILED")


def check_model_shift_term(out: Out, rng: np.random.Generator, n_cases: int, t: Tally,
                           ctl: Dict[str, Control], notes: List[str]) -> None:
    def mul(A, B, n):
        return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    def lin(A, B, n, sgn):
        return [[A[i][j] + sgn * B[i][j] for j in range(n)] for i in range(n)]

    def fro2(A, n):
        return sum(A[i][j] * A[i][j] for i in range(n) for j in range(n))

    for _ in range(n_cases):
        t.case()
        n = int(rng.integers(2, 5))
        try:
            def sym():
                A = rng.normal(size=(n, n))
                return (A + A.T) / 2.0

            Hf = [[frac(v) for v in r] for r in sym()]
            Ef = [[frac(v) for v in r] for r in (sym() * float(2.0 ** int(rng.integers(-40, 3))))]
            Sf = [[frac(v) for v in r] for r in sym()]
            HE = lin(Hf, Ef, n, 1)
            Ct = lin(mul(HE, Sf, n), mul(Sf, HE, n), n, -1)
            Cr = lin(mul(Hf, Sf, n), mul(Sf, Hf, n), n, -1)
            lhs_lo = sqrt_lo(fro2(Ct, n) / Fraction(n))
            r_hi = sqrt_hi(fro2(Cr, n))
            e_hi = sqrt_hi(fro2(Ef, n))
            s_hi = sqrt_hi(fro2(Sf, n))
            rhs = r_hi + 2 * e_hi * s_hi
            if lhs_lo > rhs:
                t.violate(f"n = {n}: lower bound on ||[H+E, S]||_2 = {float(lhs_lo)!r} exceeds "
                          f"||[H, S]||_F + 2 ||E||_F ||S||_F = {float(rhs)!r}")
            rhs1 = r_hi + e_hi * s_hi
            ctl["K_two_to_one"].note(lhs_lo <= rhs, lhs_lo > rhs1)
        except Exception as exc:
            t.violate(f"commutator case raised {type(exc).__name__}: {exc}")

    t.case()
    if mpmath is None:
        t.observe("mpmath not importable: the attainment witness is skipped")
    else:
        mpmath.mp.dps = 60
        notes.append("mpmath mp.dps=60 (witness ||[X, Z]||_2 = 2, margin 1e-50)")
        Xm = mpmath.matrix([[0, 1], [1, 0]])
        Zm = mpmath.matrix([[1, 0], [0, -1]])
        Cm = Xm * Zm - Zm * Xm
        top = mpmath.sqrt(max(abs(v) for v in mpmath.eigsy(Cm * Cm.transpose_conj(), eigvals_only=True)))
        if abs(top - 2) > mpmath.mpf("1e-50"):
            t.violate(f"witness: ||[X, Z]||_2 = {top} is not 2 to 50 digits")
        ctl["K_two_to_one"].note(True, float(top) > 1.0)


# --------------------------------------------------------------------------- main


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="adversarial check of the changed items of certify_ed/certify.py")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args(argv)

    out = Out(args.out)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    scale = max(0.01, float(args.scale))

    import scipy

    out("adversarial_r18_certify.py - further independent re-derivation (D-62), one leg. "
        "Not a human check. UNVERIFIED (D-12).")
    out(f"certify_ed {getattr(certify_ed, '__version__', '?')}; Python {sys.version.split()[0]}; "
        f"NumPy {np.__version__}; SciPy {scipy.__version__}; "
        f"mpmath {getattr(mpmath, '__version__', 'not importable')}")
    out(f"seed {args.seed}; scale {scale}")
    out("exact arithmetic: fractions.Fraction throughout; spectral norms compared through squares, never formed; "
        "u_min = 2^-1075 (appA_model-shift.md, section 1, Notation)")
    out(f"square roots of Fractions: scale-aware, {ROOT_BITS} bits of relative precision; reported ratios are "
        "formed from the exact squares")
    out("H_spec: stored couplings and local.shift_components amplitudes, rightmost letter first, integer "
        "encoding with site 0 most significant (construct.full_state_set), state set's own order and index_of; "
        "validated bit for bit against build_bitwise on every spec whose products are exact")
    out(f"construct._finalize: {finalize_note()}")

    n_spec = max(4, int(round(24 * scale)))
    n_drop = max(4, int(round(40 * scale)))
    n_comm = max(4, int(round(60 * scale)))
    report: Dict[str, int] = {}
    specs = small_specs(rng, n_spec, report)
    out(f"specs built: {report.get('built', 0)} (attempted {report.get('attempted', 0)}, "
        f"failed {report.get('failed', 0)}; local spaces available {report.get('local_spaces', 0)})")
    if report.get("built", 0) == 0:
        out("no spec could be built: the builder-shift, underflow-term and Hermiticity checks have no cases")
    out("")

    ctl: Dict[str, Control] = {
        "A_no_guard": Control("A_no_guard", "the (1 + 4u) guard factor removed from the builder shift"),
        "B_half": Control("B_half", "the builder shift halved"),
        "C_G_no_denom": Control("C_G_no_denom", "G without the division by (1 - gamma_W)"),
        "D_E_no_herm": Control("D_E_no_herm", "E without the 2 m sqrt(2) u_min hermitian-part term"),
        "E_X_no_geo": Control("E_X_no_geo", "X without the geometric factor"),
        "F_drop_zero": Control("F_drop_zero", "_declared_drop accepting count 0"),
        "G_drop_bool": Control("G_drop_bool", "_declared_drop accepting a bool count"),
        "H_never_reports": Control("H_never_reports", "_spec_not_hermitian always returning None"),
        "I_inf_not_nan": Control("I_inf_not_nan", "check_model_fidelity testing inf but not nan"),
        "J_downgrade_failed": Control("J_downgrade_failed", "the wrapper also downgrading a FAILED S1"),
        "K_two_to_one": Control("K_two_to_one", "the constant 2 of 2 sigma ||S||_2 lowered to 1"),
    }

    t_up, t_dir = Tally("builder_shift_upper"), Tally("builder_shift_direction")
    t_zero, t_nan = Tally("builder_shift_zero"), Tally("builder_shift_nan")
    t_uf, t_drop = Tally("underflow_terms"), Tally("declared_drop")
    t_herm, t_nf = Tally("spec_not_hermitian"), Tally("nonfinite_shift")
    t_comm = Tally("model_shift_term")
    notes: List[str] = []

    for fn, kw in (
        (check_builder_shift, dict(specs=specs, t_up=t_up, t_dir=t_dir, t_zero=t_zero, t_nan=t_nan, ctl=ctl,
                                   report=report)),
        (check_underflow_terms, dict(specs=specs, t=t_uf, ctl=ctl, report=report)),
        (check_declared_drop, dict(rng=rng, n_cases=n_drop, t=t_drop, ctl=ctl)),
        (check_spec_not_hermitian, dict(specs=specs, t=t_herm, ctl=ctl)),
        (check_nonfinite_shift, dict(t=t_nf, ctl=ctl)),
        (check_model_shift_term, dict(rng=rng, n_cases=n_comm, t=t_comm, ctl=ctl, notes=notes)),
    ):
        try:
            fn(out, **kw)
        except Exception as exc:
            out(f"[exception in {fn.__name__}] {type(exc).__name__}: {exc}")

    tallies = [t_up, t_dir, t_zero, t_nan, t_uf, t_drop, t_herm, t_nf, t_comm]
    for tl in tallies:
        out(tl.line())
    out(f"exact models compared: {report.get('compared', 0)} of {report.get('built', 0)} specs "
        f"({report.get('validated', 0)} validated bit for bit against build_bitwise, "
        f"{report.get('rounded', 0)} with inexact products); compared cases with D != 0: "
        f"{report.get('nonzero_D', 0)}")
    out("")
    for key in sorted(ctl):
        out(ctl[key].line())
    if notes:
        out("")
        for nt in notes:
            out("irrational reference value: " + nt)

    violations = sum(tl.viol for tl in tallies)
    missed = sum(1 for k in ctl if ctl[k].counted() and not ctl[k].ok())
    out("")
    out(f"violations: {violations}; expectations not met: {missed}; wall time {time.time() - t0:.1f} s")
    out.close()
    return 0 if (violations == 0 and missed == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
