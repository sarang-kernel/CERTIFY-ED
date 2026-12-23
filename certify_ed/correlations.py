"""S4 extensions: batches of certified observables, two-point functions and static structure factors.

Everything here is Theorem 6 (one certified tr(P O) per Hermitian operator O) plus Proposition 15 (a
linear combination of certified traces carries the sum of |coefficient| x bound). Site operators are built
from the declared model's local space with the same bitwise builder that S1 uses, so the operator the
statement refers to is defined by the spec, not by the producer. Derivation and machine check:
docs/proofs/P15_summed_bounds.md (docs/theory.md 9.2).
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .construct import StateSet, build_bitwise, full_state_set
from .eigenspace import EigenspaceCertificate, certify_observable
from .fp import U, ULP_MIN, abs_up, add_up, div_up, fro_upper, gamma, gamma_dot, inf_norm_upper, mul_up, sub_down, up
from .outward import text_interval
from .precision import binary64, summed
from .spec import ModelSpec, Term

__all__ = ["site_operator", "certify_observables_batch", "certify_correlations", "structure_factor",
           "combine_certified", "hermitian_parts", "certify_observable_general", "compress_operator",
           "certify_observable_lifted", "certify_correlations_lifted"]


def site_operator(spec: ModelSpec, letters: str, sites: Sequence[int], coeff: complex = 1.0,
                  states: Optional[StateSet] = None) -> sp.csr_matrix:
    """The operator string `letters` on `sites` (e.g. 'z' on (3,), '+-' on (1, 2)) in the claim space.

    Built from the spec's local space by the bitwise builder, restricted to `states` (the producer's U(1)
    block) when given. Operators that leave the state set are an error (the statement would refer to a
    truncated operator)."""
    if any(not 0 <= int(s) < spec.n_sites for s in sites):
        raise ValueError(f"the sites {tuple(sites)} are not site numbers 0 to {spec.n_sites - 1} of the model")
    sub = ModelSpec(spec.n_sites, spec.local, [Term(letters, [(complex(coeff), tuple(int(s) for s in sites))])],
                    state_order=spec.state_order)
    st = states if states is not None else full_state_set(spec)
    O, leak = build_bitwise(sub, st, return_leak=True)
    if leak > 0:
        raise ValueError(f"operator {letters!r} on {tuple(sites)} leaves the producer's state set (leak {leak:.2e})")
    return sp.csr_matrix(O)


def _hermitian_part_or_fail(O, name: str):
    O = sp.csr_matrix(O)
    dev = abs(O - O.conj().T).max() if O.nnz else 0.0
    if dev > 0:
        raise ValueError(f"{name}: operator is not Hermitian (max asymmetry {dev:.2e}); Theorem 6 needs Hermitian O")
    return O


def _two_sum_exact(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether every entry of fl(a + b) equals a + b exactly (Knuth's TwoSum: the error term is zero)."""
    s_ = a + b
    bb = s_ - a
    err = (a - (s_ - bb)) + (b - bb)
    return bool(np.all(err == 0)) and bool(np.all(np.isfinite(s_)))


def hermitian_parts(O, name: str = "O"):
    """Hermitian and anti-Hermitian parts of O: H = (O + O^H)/2 and K = (O - O^H)/(2i), both Hermitian, with
    O = H + iK. Classical decomposition; both parts are formed in floating point and the formation is checked
    to be exact entrywise (Knuth's TwoSum error term zero; halving and the multiplication by -i are exact).
    Returns (H, K, exact). When `exact` is False the parts are rounded and the record that uses them must not
    be CERTIFIED (no bound on the rounding is claimed). A matrix in a narrower format is converted exactly first, so
    that the sums and the TwoSum check are binary64 (precision.py)."""
    O = sp.csr_matrix(summed(binary64(O if sp.issparse(O) else np.asarray(O), name), name))
    Oh = sp.csr_matrix(O.conj().T)
    S = (O + Oh).tocsr()
    D = (O - Oh).tocsr()
    # the entrywise sums on the union of both patterns, checked for exactness with TwoSum
    Un = (abs(O) + abs(Oh)).tocoo()
    rows, cols = Un.row, Un.col
    a = np.asarray(O[rows, cols]).ravel() if rows.size else np.zeros(0)
    b = np.asarray(Oh[rows, cols]).ravel() if rows.size else np.zeros(0)
    exact = _two_sum_exact(a, b) and _two_sum_exact(a, -b)
    Hp = (S * 0.5).tocsr()                     # halving is exact (no underflow by hypothesis)
    Dd = D.data
    if np.iscomplexobj(Dd):
        K_data = (Dd.imag * 0.5) + 1j * (-(Dd.real) * 0.5)        # (x + iy)/(2i) = y/2 - i x/2, exact
    else:
        K_data = 1j * (-(Dd) * 0.5)
    Kp = sp.csr_matrix((K_data, D.indices, D.indptr), shape=D.shape)
    Kp.eliminate_zeros()
    Hp.eliminate_zeros()
    return Hp, Kp, bool(exact)


def _part(ec: EigenspaceCertificate, key: str, certify_part) -> dict:
    """The record of a part, without a trace among the observables of the cluster: a record that the caller requested
    under the name `key` stays."""
    kept = ec.observables.get(key)
    rec = certify_part(key)
    if kept is None:
        ec.observables.pop(key, None)
    else:
        ec.observables[key] = kept
    return rec


def certify_observable_general(ec: EigenspaceCertificate, X: np.ndarray, O, name: str) -> dict:
    """Theorem 6 for a Hermitian O; for a non-Hermitian O (C-05) the Hermitian decomposition O = H + iK:
    tr(P H) and tr(P K) are certified separately (Theorem 6 each) and recombined as tr(P O) = tr(P H) + i tr(P K)
    with bound b_H + b_K (Proposition 15 with coefficients 1 and i). The record names both parts and how to
    recombine them; `value` is then [re, im]. Records land in ec.observables[name]. An operator in a narrower format
    than binary64 is converted exactly first (precision.py)."""
    Oc = sp.csr_matrix(summed(binary64(O, name), name))
    dev = abs(Oc - Oc.conj().T).max() if Oc.nnz else 0.0
    if dev == 0:
        rec = certify_observable(ec, X, Oc, name)
        rec["hermitian"] = True
        return rec
    Hp, Kp, exact = hermitian_parts(Oc, name)
    rh = _part(ec, f"{name}.hermitian_part", lambda key: certify_observable(ec, X, Hp, key))
    rk = _part(ec, f"{name}.anti_hermitian_part", lambda key: certify_observable(ec, X, Kp, key))
    bound = float(add_up(rh["bound"], rk["bound"]))
    rec = {"hermitian": False, "hermitian_decomposition": True, "max_asymmetry": float(dev),
           "definition": "O = H + iK with H = (O + O^H)/2 and K = (O - O^H)/(2i), both Hermitian",
           "parts": {"hermitian": rh, "anti_hermitian": rk},
           "parts_formed_exactly": bool(exact),
           "recombine": "tr(P O) = tr(P H) + i tr(P K); |tr(P O) - (v_H + i v_K)| <= b_H + b_K (Proposition 15, a = 1, i)",
           "value": [float(rh["value"]), float(rk["value"])], "bound": bound,
           "statement": (f"tr(P {name}) = tr(P H) + i tr(P K) with tr(P H) in {_iv(rh['value'], rh['bound'])} and tr(P K) in {_iv(rk['value'], rk['bound'])}")}
    if not exact:
        rec["status"] = "INCONCLUSIVE"
        rec["reason"] = ("the Hermitian and anti-Hermitian parts could not be formed exactly in floating point; the "
                         "certified values refer to the rounded parts, not to O")
    ec.observables[name] = rec
    return rec


def certify_observables_batch(ec: EigenspaceCertificate, X: np.ndarray, operators: Dict[str, object]) -> Dict[str, dict]:
    """Theorem 6 for each named operator; non-Hermitian operators go through the Hermitian decomposition
    (certify_observable_general). Records land in ec.observables."""
    out = {}
    for name, O in operators.items():
        out[name] = certify_observable_general(ec, X, O, name)
    return out


def _iv(value: float, bound: float) -> str:
    """'[value - bound, value + bound]' as text, both ends rounded outward."""
    return text_interval(sub_down(value, bound), add_up(value, bound))


def modulus_upper(z: complex) -> float:
    """Upper bound on |z| from IEEE +, x and sqrt only (Proposition 15, Lemma A; no libm call): with s =
    fl(sqrt(fl(fl(x^2) + fl(y^2)))) >= |z| (1 - u)^2 when neither square underflows, up(s) >= |z| (1 - u)^3 (1 + 8u)
    >= |z|. When a component is below 2^-500 the bound up(|x| + |y|) >= |z| is used instead (looser by at most
    sqrt(2), never affected by underflow)."""
    x, y = float(np.real(z)), float(np.imag(z))
    if y == 0.0:
        return abs(x)
    if x == 0.0:
        return abs(y)
    if min(abs(x), abs(y)) < 2.0 ** -500:
        return float(up(abs(x) + abs(y)))
    return float(up(math.sqrt(x * x + y * y)))


def combine_certified(coefficients: Sequence[complex], values: Sequence[float], bounds: Sequence[float]) -> Tuple[complex, float]:
    """Proposition 15: (fl(sum a_k v_k), sum |a_k| b_k + rounding of the sum), the bound rounded outward.

    The moduli |a_k|, |v_k| enter only through `modulus_upper` (an upper bound from IEEE +, x, sqrt; no libm
    call), the products and sums of the bound are rounded up, and the rounding term is 2 gamma_{m+2} sum
    |a_k||v_k| (docs/proofs/P15_summed_bounds.md, Section 2, Lemma B: the actual rounding of fl(sum a_k v_k) is
    at most (sqrt(2) gamma_2 + gamma_{m-1}(1 + sqrt(2) gamma_2)) sum |a_k||v_k| <= gamma_{m+2} sum |a_k||v_k|)."""
    a = np.asarray(coefficients, dtype=complex)
    v = np.asarray(values, dtype=complex)      # certified values may be complex (Hermitian decomposition, C-05)
    b = np.asarray(bounds, dtype=float)
    m = a.size
    val = complex(np.sum(a * v))
    bound = 0.0
    sum_av = 0.0
    for ak, vk, bk in zip(a.tolist(), v.tolist(), b.tolist()):
        ma = modulus_upper(ak)
        bound = float(add_up(bound, up(ma * bk)))
        sum_av = float(add_up(sum_av, up(ma * modulus_upper(vk))))
    rnd = float(up(2 * gamma(m + 2) * sum_av)) if m else 0.0
    return val, float(add_up(bound, rnd))


_ADJOINT = {"+": "-", "-": "+"}          # every other single-site letter is Hermitian


def _pair_rule(letter: str, sites: Sequence[int], pairs):
    """(pairs, rule): the pairs to compute and how C_ji follows from C_ij.

    One Hermitian letter: O_i O_j = O_j O_i. Two letters a, b: (a_i b_j)^H = b_j^H a_i^H, which is a_j b_i exactly when
    b is the adjoint of a, and then C_ji = conj(C_ij); for any other b nothing relates C_ji to C_ij, and every ordered
    pair is computed (docs/proofs/P15_summed_bounds.md, Lemma C)."""
    if len(letter) not in (1, 2):
        raise ValueError(f"a correlation request names one or two single-site letters, got {letter!r}")
    if len(letter) == 1:
        rule = "C_ji = C_ij"
    elif letter[1] == _ADJOINT.get(letter[0], letter[0]):
        rule = "C_ji = conj(C_ij)"
    else:
        rule = "none: C_ij and C_ji are computed separately"
    if pairs is None:
        if rule.startswith("none"):
            pairs = [(i, j) for i in sites for j in sites]
        else:
            pairs = [(i, j) for a, i in enumerate(sites) for j in sites[a:]]
    return pairs, rule


def _pair_key(ec: EigenspaceCertificate, name: str, i: int, j: int) -> str:
    """The name of the record of a pair among the observables of the cluster: 'C[1,12]', with a prime added while the
    name is taken, so that no record of another operator (one requested by the caller included) is replaced."""
    key = f"{name}[{i},{j}]"
    while key in ec.observables:
        key += "'"
    return key


def _per_state(value: float, bound: float, g: int):
    """(value / g rounded, a bound that covers the rounding of the quotient)."""
    v = value / g
    b = float(up(bound / g)) if g == 1 else float(add_up(add_up(div_up(bound, g), mul_up(U, abs(v))), ULP_MIN))
    return v, b


def certify_correlations(ec: EigenspaceCertificate, X: np.ndarray, spec: ModelSpec, letter: str,
                         sites: Sequence[int], states: Optional[StateSet] = None, name: str = "C",
                         pairs: Optional[Sequence[Tuple[int, int]]] = None) -> dict:
    """Two-point functions C_ij = tr(P O_i O_j) for the given sites.

    `letter` is one Hermitian single-site letter ('z', 'x', 'y', 'n', ...): O_i O_j is Hermitian for commuting
    Hermitian site operators (different sites), O_i^2 for i = j; only i <= j is computed and C_ji = C_ij.
    Since 3.2 (C-05) `letter` may be two letters, e.g. '+-' for S+_i S-_j: the product is built as one
    two-site term from the spec; where it is not Hermitian (i != j) it is certified through the Hermitian
    decomposition O = H + iK (certify_observable_general), the pair record carries `value` = Re tr(P O),
    `imag_value` = Im tr(P O), the summed bound and the `hermitian_decomposition` record. When the second letter is the
    adjoint of the first, C_ji = conj(C_ij) (tr(P O^H) = conj tr(P O)) and i <= j is computed; otherwise every ordered
    pair is computed (_pair_rule). Per-state values are tr(P O)/g with bound b/g (g = cluster
    size)."""
    sites = [int(s) for s in sites]
    g = len(ec.members)
    two = len(letter) == 2
    if not two:
        ops = {i: site_operator(spec, letter, (i,), 1.0, states) for i in sites}
        for i, O in ops.items():
            _hermitian_part_or_fail(O, f"{letter}_{i}")
    pairs, rule = _pair_rule(letter, sites, pairs)
    rec = {"letter": letter, "sites": sites, "cluster_size": g, "pairs": [],
           "conjugate_symmetry": rule,
           "operator_hypothesis": ("the statement refers to the stored floating-point operator matrix of each pair "
                                   "(exact for dyadic local entries such as spin-1/2 letters; rounded for entries like "
                                   "1/sqrt(2)); docs/proofs/P15_summed_bounds.md (D2)")}
    for i, j in pairs:
        if two:
            O = site_operator(spec, letter, (i, j), 1.0, states)
            r = certify_observable_general(ec, X, O, _pair_key(ec, name, i, j))
            if r.get("hermitian_decomposition"):
                val, imag = r["value"]
                pr = {"i": i, "j": j, "value": float(val), "imag_value": float(imag), "bound": r["bound"],
                      "hermitian_decomposition": {k: r[k] for k in ("definition", "parts", "parts_formed_exactly", "recombine")}}
                if r.get("status") == "INCONCLUSIVE":
                    pr["status"] = "INCONCLUSIVE"
                    pr["reason"] = r["reason"]
            else:
                pr = {"i": i, "j": j, "value": r["value"], "imag_value": 0.0, "bound": r["bound"]}
        else:
            O = (ops[i] @ ops[j]).tocsr()
            O = ((O + O.conj().T) / 2).tocsr() if i != j else O            # exact for commuting Hermitian factors
            r = certify_observable(ec, X, O, _pair_key(ec, name, i, j))
            pr = {"i": i, "j": j, "value": r["value"], "bound": r["bound"]}
        pr["per_state_value"], pr["per_state_bound"] = _per_state(pr["value"], pr["bound"], g)
        rec["pairs"].append(pr)
    if two:
        rec["statement"] = (f"tr(P {letter[0]}_i {letter[1]}_j) certified for {len(rec['pairs'])} pairs; Theorem 6 per "
                            f"Hermitian part, Hermitian decomposition O = H + iK for i != j (Proposition 15 for the "
                            f"recombination) (docs/proofs/P15_summed_bounds.md)")
    else:
        rec["statement"] = (f"tr(P {letter}_i {letter}_j) certified for {len(rec['pairs'])} pairs; "
                            f"Theorem 6 per pair, Proposition 15 for combinations "
                            f"(docs/proofs/P15_summed_bounds.md)")
    return rec


_PHASE_BITS = 256


def _unit_phase(theta: Fraction) -> Tuple[int, int]:
    """(c, s) integers with |c 2^-256 - cos(theta)| and |s 2^-256 - sin(theta)| <= 2^-200, for rational |theta| <= 2^20.

    x = theta / 2^k with |x| <= 1/2 is rounded to a multiple of 2^-256, exp(i x) is summed as 48 terms of the Taylor
    series in integers, and the result is squared k times (docs/proofs/P15_summed_bounds.md, Lemma D)."""
    if abs(theta) > 1 << 20:
        raise ValueError("a phase q.(r_i - r_j) above 2^20 is outside the range of the phase enclosure")
    one = 1 << _PHASE_BITS
    k = 0
    while abs(theta) * 2 > 1 << k:
        k += 1
    x = (theta.numerator << _PHASE_BITS) // (theta.denominator << k)
    term, parts = one, [0, 0, 0, 0]                          # |x|^m / m! by the power of i
    ax = abs(x)
    for m in range(48):
        parts[m % 4] += term
        term = (term * ax >> _PHASE_BITS) // (m + 1)
    c, s = parts[0] - parts[2], parts[1] - parts[3]
    if x < 0:
        s = -s
    for _ in range(k):
        c, s = (c * c - s * s) >> _PHASE_BITS, (2 * c * s) >> _PHASE_BITS
    return c, s


def _phase_coefficient(q, d, N: int, cache: dict) -> Tuple[complex, float]:
    """(a, e): a binary64 complex number a and e >= |a - exp(i q.d) / N| for the exact inner product of the binary64
    vector q with the exact difference d (Fractions)."""
    theta = sum((Fraction(float(x)) * y for x, y in zip(q, d)), Fraction(0))
    if theta not in cache:
        c, s = _unit_phase(theta)
        den = N << _PHASE_BITS
        a = complex(c / den, s / den)                          # int / int: correctly rounded
        dev = abs(Fraction(a.real) - Fraction(c, den)) + abs(Fraction(a.imag) - Fraction(s, den)) + Fraction(2, N << 200)
        cache[theta] = (a, float(math.nextafter(float(dev), math.inf)))
    return cache[theta]


def structure_factor(corr: dict, positions: Sequence[Sequence[float]], q_list: Sequence[Sequence[float]],
                     n_sites: Optional[int] = None) -> List[dict]:
    """S(q) = (1/N) sum_{i,j} e^{i q.(r_i - r_j)} C_ij with the summed bound of Proposition 15.

    `corr` is the record of certify_correlations: its pairs, and the rule in `conjugate_symmetry` that gives C_ji from
    C_ij (when there is none, both orders must be among the pairs). ValueError when a pair of sites is missing, since
    the partial sum is not S(q). positions[i] is r_i for site i (any dimension) when there is one for every site
    number up to the largest of the sites; a shorter list of the length of `sites` is taken in their order. N is
    len(sites); another n_sites is refused, since the sum is over the sites given. q and r are taken exactly; the phases are enclosed (_phase_coefficient), so the bound covers them. Reports
    the real part of S(q) per state (tr(P .)/g) with the bound (1/N) sum |a| b / g; INCONCLUSIVE pairs make the entry
    INCONCLUSIVE."""
    sites = corr["sites"]
    N = len(sites)
    if n_sites is not None and int(n_sites) != N:
        raise ValueError(f"n_sites = {n_sites} is not the number of sites of the record ({N}): S(q) is defined by the sum "
                         "over all pairs of its sites")
    g = corr["cluster_size"]
    if len(positions) > max(int(i) for i in sites):
        at = {int(i): positions[int(i)] for i in sites}
    elif len(positions) == N:
        at = {int(i): positions[k] for k, i in enumerate(sites)}
    else:
        raise ValueError(f"{len(positions)} positions for the sites {list(sites)}")
    if not all(np.isfinite(np.asarray(r, dtype=float)).all() for r in at.values()):
        raise ValueError("a position is not finite")
    dims = {len(r) for r in at.values()} | {len(np.atleast_1d(q)) for q in q_list}
    if len(dims) > 1:
        raise ValueError(f"the positions and wave vectors have different dimensions: {sorted(dims)}")
    pos = {i: [Fraction(float(x)) for x in r] for i, r in at.items()}
    rule = corr.get("conjugate_symmetry", "C_ji = C_ij")
    table = {}
    for p in corr["pairs"]:
        v = complex(p["value"], p.get("imag_value", 0.0))
        table[(p["i"], p["j"])] = (v, p["bound"])
        if not rule.startswith("none"):
            table.setdefault((p["j"], p["i"]), (v.conjugate() if rule.startswith("C_ji = conj") else v, p["bound"]))
    missing = [(i, j) for i in sites for j in sites if (i, j) not in table]
    if missing:
        raise ValueError(f"the structure factor needs every pair of the sites; {len(missing)} missing, e.g. {missing[0]}")
    undecided = any(p.get("status") == "INCONCLUSIVE" for p in corr["pairs"])
    out = []
    cache: dict = {}
    for q in q_list:
        q = np.asarray(q, dtype=float)
        coeffs, vals, bnds = [], [], []
        phase_err = 0.0
        for i in sites:
            for j in sites:
                a, e = _phase_coefficient(q, [x - y for x, y in zip(pos[i], pos[j])], N, cache)
                v, b = table[(i, j)]
                coeffs.append(a)
                vals.append(v)
                bnds.append(b)
                phase_err = float(add_up(phase_err, mul_up(e, add_up(modulus_upper(v), b))))      # |a - a_exact| |C_ij|
        val, bound = combine_certified(coeffs, vals, bnds)
        bound = float(add_up(bound, phase_err))
        ps_value, ps_bound = _per_state(val.real, bound, g)
        row = {"q": q.tolist(), "value": val.real, "imag_part": val.imag, "bound": bound,
               "per_state_value": ps_value, "per_state_bound": ps_bound, "n_terms": len(coeffs),
               "phases": "exp(i q.(r_i - r_j))/N enclosed for the stored q and r (docs/proofs/P15_summed_bounds.md, Lemma D)"}
        if undecided:
            row["status"] = "INCONCLUSIVE"
        out.append(row)
    return out


def positions_chain(N: int) -> List[List[float]]:
    return [[float(i)] for i in range(N)]


def q_chain(N: int) -> List[List[float]]:
    return [[2 * math.pi * k / N] for k in range(N)]


# -------------------------------------------------------------------------------------------- C-04: sector lift
# A symmetry-adapted claim certifies eigenpairs of the producer's block H_s = V^H H V (S1 audits V: isometry
# defect iota >= ||V^H V - I||, invariance defect >= ||H V - V H_s||). Theorem 6 in the block gives P_s, the spectral
# projector of H_s on the cluster, with ||X X^H - P_s|| <= s + eta. For a full-space operator O the lifted quantity is
#   tr(P_s V^H O V) = tr(Pi_V O),  Pi_V := V P_s V^H          (cyclicity of the trace; exact),
# and with Q the polar factor of V (an exact isometry with the same range) and Pi_Q := Q P_s Q^H (an orthogonal
# projector of rank g onto a subspace of range V):
#   |tr(Pi_V O) - tr(Pi_Q O)| <= 2 g ||O||_2 delta (1 + sqrt(1 + iota)),  delta = 1 - sqrt(1 - iota).
# The compression V^H O V is formed in floating point; its rounding error enters as g ||E||_2 (||P_s||_1 = g).
# Derivation and proof: docs/proofs/C-04_correlation_lift.md.

def compress_operator(V, O):
    """Hermitian part of fl(V^H (O V)) with a bound rnd on ||Otilde_h - V^H O V||_2 for Hermitian O.

    Standard-model analysis (docs/proofs/C-04_correlation_lift.md, Lemma 1): entrywise
    |fl(V^H fl(O V)) - V^H O V| <= gamma_{w_O + w_V} (|V|^T |O| |V|), w_O the row width of O and w_V the column width
    of V; the Hermitian part of an approximation to the Hermitian V^H O V is at least as close; forming it in
    floating point adds at most u |Otilde_fl| entrywise; a term covers products that underflow. ||.||_2 <= ||.||_F closes the bound.
    Returns (Otilde_h (csr, exactly Hermitian), rnd, norm_upper) with norm_upper >= ||Otilde_h||_2. Data in a narrower
    format than binary64 are converted exactly first (precision.py)."""
    V = sp.csr_matrix(summed(binary64(V, "sector isometry"), "sector isometry"))   # widened before the conversion,
    O = sp.csr_matrix(summed(binary64(O, "operator"), "operator"))   # repeated entries summed (precision.py)
    cplx = np.iscomplexobj(V.data) or np.iscomplexobj(O.data)
    OV = (O @ V).tocsr()
    Ot = (V.conj().T @ OV).tocsr()
    w_O = int(np.diff(O.indptr).max()) if O.shape[0] else 1
    w_V = int(np.diff(sp.csc_matrix(V).indptr).max()) if V.shape[1] else 1
    aV = abs_up(V)                                           # upper moduli of complex data (fp.abs_up)
    absprod = (aV.T @ (abs_up(O) @ aV)).tocsr()
    # the computed |V|^T |O| |V| underestimates the exact one by at most a relative gamma_{w_O + w_V} entrywise
    g_abs = gamma_dot(w_O + w_V, cplx)
    rnd = g_abs * fro_upper(absprod) * up(1.0 / (1.0 - g_abs))
    Oh = ((Ot + Ot.conj().T) * 0.5).tocsr()
    Oh.eliminate_zeros()
    rnd = up(rnd + U * fro_upper(Ot) * (1 + 4 * U))
    # products that underflow (Lemma 1, term T): entrywise below w_V 2^-1072 (1 + w_O max|V|), over s^2 entries
    vmax = float(aV.max()) if aV.nnz else 0.0
    rnd = up(rnd + 8.0 * V.shape[1] * w_V * (1.0 + w_O * vmax) * ULP_MIN)
    return Oh, float(rnd), float(inf_norm_upper(Oh))


def _isometry_term(g: int, O_norm: float, iota: float) -> float:
    """2 g ||O|| delta (1 + sqrt(1 + iota)), delta = 1 - sqrt(1 - iota) (rounded up); inf when iota >= 1."""
    if not iota < 1:
        return float("inf")
    delta = up(1.0 - math.sqrt(1.0 - iota)) + 4 * U
    return float(up(2 * g * O_norm * delta * (1.0 + math.sqrt(1.0 + iota)) * (1 + 4 * U)))


def certify_observable_lifted(ec: EigenspaceCertificate, X: np.ndarray, V, O, name: str, isometry_defect: float,
                              invariance_defect: Optional[float] = None) -> dict:
    """Certified tr(Pi_Q O) for a full-space operator O through the sector isometry V (C-04).

    Hermitian O: Theorem 6 for the compressed Hermitian Otilde_h = (V^H O V)_h in the block (certify_observable),
    plus g * rnd for the compression rounding (bound for tr(Pi_V O), `bound_V`), plus the isometry term for
    tr(Pi_Q O) (`bound`). Non-Hermitian O: the exact Hermitian decomposition O = H + iK (C-05) in the full space,
    each part lifted, recombined with bound b_H + b_K (Proposition 15); `value` is then [re, im]. Data in a narrower
    format than binary64 are converted exactly first (precision.py)."""
    Oc = sp.csr_matrix(summed(binary64(O, name), name))   # repeated entries summed on a copy (precision.summed)
    if not np.isfinite(Oc.data).all():
        raise ValueError(f"observable {name}: an entry is not finite")
    g = len(ec.members)
    iota = float(isometry_defect)
    dev = abs(Oc - Oc.conj().T).max() if Oc.nnz else 0.0
    if dev == 0:
        Oh, rnd, Oh_norm = compress_operator(V, Oc)
        r6 = _part(ec, f"{name}.compressed", lambda key: certify_observable(ec, X, Oh, key, O_norm=Oh_norm))
        O_norm = float(inf_norm_upper(Oc))
        bound_V = float(add_up(r6["bound"], up(g * rnd)))
        iso_term = _isometry_term(g, O_norm, iota)
        bound = float(add_up(bound_V, iso_term))
        rec = {"hermitian": True, "lifted": True, "value": float(r6["value"]), "bound": bound, "bound_V": bound_V,
               "isometry_term": iso_term, "compression_rounding": float(rnd), "O_norm_bound": O_norm,
               "compressed_norm_bound": float(Oh_norm), "theorem6_bound_in_block": float(r6["bound"]),
               "isometry_defect": iota, "invariance_defect": None if invariance_defect is None else float(invariance_defect),
               "statement": (f"tr(Pi_Q {name}) in {_iv(r6['value'], bound)}; "
                             f"tr(Pi_V {name}) in {_iv(r6['value'], bound_V)}")}
    else:
        Hp, Kp, exact = hermitian_parts(Oc, name)
        rh = _part(ec, f"{name}.hermitian_part", lambda key: certify_observable_lifted(ec, X, V, Hp, key, iota, invariance_defect))
        rk = _part(ec, f"{name}.anti_hermitian_part", lambda key: certify_observable_lifted(ec, X, V, Kp, key, iota, invariance_defect))
        rec = {"hermitian": False, "lifted": True, "hermitian_decomposition": True, "max_asymmetry": float(dev),
               "definition": "O = H + iK with H = (O + O^H)/2 and K = (O - O^H)/(2i), both Hermitian",
               "parts": {"hermitian": rh, "anti_hermitian": rk}, "parts_formed_exactly": bool(exact),
               "recombine": "tr(Pi O) = tr(Pi H) + i tr(Pi K); bound b_H + b_K (Proposition 15, a = 1, i)",
               "value": [float(rh["value"]), float(rk["value"])],
               "bound": float(add_up(rh["bound"], rk["bound"])), "bound_V": float(add_up(rh["bound_V"], rk["bound_V"])),
               "isometry_defect": iota, "invariance_defect": None if invariance_defect is None else float(invariance_defect),
               "statement": (f"tr(Pi_Q {name}) = tr(Pi_Q H) + i tr(Pi_Q K) with tr(Pi_Q H) in {_iv(rh['value'], rh['bound'])} and tr(Pi_Q K) in {_iv(rk['value'], rk['bound'])}")}
        if not exact:
            rec["status"] = "INCONCLUSIVE"
            rec["reason"] = ("the Hermitian and anti-Hermitian parts could not be formed exactly in floating point; the "
                             "certified values refer to the rounded parts, not to O")
    rec["refers_to"] = ("Pi_Q = Q P_s Q^H, the orthogonal projector onto the lift by the polar factor Q of V of the "
                        "certified H_s-eigenspace (rank g); Pi_V = V P_s V^H for the stored V (exact identity "
                        "tr(P_s V^H O V) = tr(Pi_V O)). Whether range(Pi_Q) is an H-eigenspace rests on S1's invariance "
                        "audit; the lift does not certify that another sector has no eigenvalue in the same level")
    ec.observables[name] = rec
    return rec


def certify_correlations_lifted(ec: EigenspaceCertificate, X: np.ndarray, spec: ModelSpec, V, letter: str,
                                sites: Sequence[int], isometry_defect: float, invariance_defect: Optional[float] = None,
                                name: str = "C", pairs: Optional[Sequence[Tuple[int, int]]] = None) -> dict:
    """Two-point functions C_ij = tr(Pi_Q O_i O_j) for a symmetry-adapted claim (C-04): the site operators are built
    in the full space from the spec and lifted through V (certify_observable_lifted). Record shape as in
    certify_correlations (pairs with value, imag_value, bound, per-state value and bound), plus `bound_V` per pair and
    the isometry and invariance defects."""
    sites = [int(s) for s in sites]
    g = len(ec.members)
    two = len(letter) == 2
    if not two:
        ops = {i: site_operator(spec, letter, (i,), 1.0, None) for i in sites}
        for i, O in ops.items():
            _hermitian_part_or_fail(O, f"{letter}_{i}")
    pairs, rule = _pair_rule(letter, sites, pairs)
    rec = {"letter": letter, "sites": sites, "cluster_size": g, "pairs": [], "lifted": True,
           "isometry_defect": float(isometry_defect),
           "invariance_defect": None if invariance_defect is None else float(invariance_defect),
           "conjugate_symmetry": rule}
    for i, j in pairs:
        if two:
            O = site_operator(spec, letter, (i, j), 1.0, None)
        else:
            O = (ops[i] @ ops[j]).tocsr()
            O = ((O + O.conj().T) / 2).tocsr() if i != j else O            # exact for commuting Hermitian factors
        r = certify_observable_lifted(ec, X, V, O, _pair_key(ec, name, i, j), isometry_defect, invariance_defect)
        if r.get("hermitian_decomposition"):
            val, imag = r["value"]
            pr = {"i": i, "j": j, "value": float(val), "imag_value": float(imag), "bound": r["bound"], "bound_V": r["bound_V"],
                  "hermitian_decomposition": {k: r[k] for k in ("definition", "parts", "parts_formed_exactly", "recombine")}}
            if r.get("status") == "INCONCLUSIVE":
                pr["status"] = "INCONCLUSIVE"
                pr["reason"] = r["reason"]
        else:
            pr = {"i": i, "j": j, "value": r["value"], "imag_value": 0.0, "bound": r["bound"], "bound_V": r["bound_V"]}
        pr["per_state_value"], pr["per_state_bound"] = _per_state(pr["value"], pr["bound"], g)
        rec["pairs"].append(pr)
    rec["statement"] = (f"tr(Pi_Q {letter[0]}_i {letter[-1]}_j) certified for {len(rec['pairs'])} pairs through the sector "
                        f"isometry (Theorem 6 in the block on V^H O V, compression rounding, isometry term "
                        f"2 g ||O|| delta (1 + sqrt(1 + iota)); docs/proofs/C-04_correlation_lift.md)")
    rec["refers_to"] = ("Pi_Q = Q P_s Q^H with Q the polar factor of V: the lift of the certified H_s-eigenspace; its "
                        "identification with an H-eigenspace rests on S1's invariance audit, and other sectors may hold "
                        "eigenvalues of the same level")
    return rec
