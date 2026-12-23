"""Basis-independent certification of (quasi-)degenerate eigenspaces.

Inside a degenerate or nearly degenerate cluster, individual eigenvectors are
not well defined: any orthonormal rotation of a valid basis is equally valid,
so per-vector observables differ between solvers without either being wrong.
The well-defined objects are the spectral projector P onto the cluster and the
spectrum of conserved quantities restricted to it. Given

  * a group of claimed pairs certified as distinct (enclosure.Theorem 2),
  * a certified separation delta_sep > 0 between the group's claimed values and
    every other eigenvalue of A (from disjoint enclosures plus inertia-certified
    completeness of a window around the group),

we certify:

 (a) Davis-Kahan sin(Theta) theorem (Davis & Kahan 1970):
         || Qhat Qhat^* - P ||_2 <= rho / delta_sep =: s,
     where Qhat is the orthonormal polar factor of the claimed vectors X.
     Since X X^* = Qhat (X^*X) Qhat^*, || X X^* - P ||_2 <= s + eta.
 (b) For Hermitian O: | tr(P O) - tr(X^* O X) | <= 2 g ||O||_2 (s + eta).
 (c) For S with [A, S] = 0 EXACTLY (checked structurally), the multiset of
     S-eigenvalues on range(P) (quantum numbers of the multiplet) satisfies
         | q_i - eig_i(X^* S X) | <= 2 s^2 ||S|| + (2 kappa + kappa^2)(1+eta)||S|| + rounding,
     kappa = 1/sqrt(1-eta) - 1 (Ostrowski's theorem + Weyl; derivation in the
     paper's appendix). The bound is evaluated upward, 2 kappa + kappa^2 as
     eta/(1-eta) (quantum_number_bound; docs/proofs/s4_quantum-numbers.md). Quantum numbers known to lie on a lattice (e.g.
     half-integers) are certified exactly when the bound is below half the
     lattice spacing.
"""

from __future__ import annotations

import decimal
import math
import numbers
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp

from .fp import (U, ULP_MIN, abs_up, add_up, div_up, gamma, gamma_dot, gamma_dot_up, inf_norm_upper, modulus_up,
                 mul_up, sub_down, guard_range_findings, underflow_scan, up, upper_float)
from .outward import text_interval, text_up
from .precision import binary64, is_narrow_float, needs_summing, summed


# ---------------------------------------------------------------------------
# exact commutation checks
# ---------------------------------------------------------------------------

def commutes_diagonal(A: sp.spmatrix, s_diag: np.ndarray) -> bool:
    """[A, diag(s)] = 0 exactly iff A_ij = 0 whenever s_i != s_j (structural, exact). Repeated entries are summed
    first (precision.summed), so that parts that cancel do not count as a nonzero entry."""
    if needs_summing(A):
        A = summed(binary64(A, "operator") if is_narrow_float(A.dtype) else A, "operator")
    A = sp.coo_matrix(A)
    nz = A.data != 0
    return bool(np.all(s_diag[A.row[nz]] == s_diag[A.col[nz]]))


def commutes_signed_permutation(A: sp.spmatrix, perm: np.ndarray, sign: np.ndarray) -> bool:
    """[A, P] = 0 for P|j> = sign_j |perm_j> with sign in {+1,-1}: checked exactly
    as A[perm_i, perm_j] * sign_i * sign_j == A[i, j] entrywise. A matrix in a narrower format is converted exactly
    first, so that repeated entries are summed in binary64 (precision.py)."""
    A = sp.csr_matrix(summed(binary64(A if sp.issparse(A) else np.asarray(A), "operator"), "operator"))
    n = A.shape[0]
    P = sp.csr_matrix((sign.astype(A.dtype), (perm, np.arange(n))), shape=(n, n))
    B = (P.T @ A @ P).tocsr()
    D = (A - B).tocsr()
    D.eliminate_zeros()
    return D.nnz == 0


# ---------------------------------------------------------------------------
# eigenspace certificate
# ---------------------------------------------------------------------------

@dataclass
class EigenspaceCertificate:
    members: List[int]
    claimed: List[float]
    separation: float
    rho: float
    eta: float
    sin_theta: float                    # s
    projector_error: float              # || X X^* - P ||_2 bound
    observables: Dict[str, dict] = field(default_factory=dict)
    quantum_numbers: Dict[str, dict] = field(default_factory=dict)
    sin_theta_bounds: Dict[str, object] = field(default_factory=dict)   # E-07: 'theorem6', 'davis_kahan', 'used'

    def to_dict(self):
        return {"members": self.members, "claimed": self.claimed,
                "separation_lower_bound": self.separation, "rho": self.rho, "eta": self.eta,
                "sin_theta_bound": self.sin_theta, "projector_error_bound": self.projector_error,
                "sin_theta_bounds": self.sin_theta_bounds,
                "observables": self.observables, "quantum_numbers": self.quantum_numbers}


def shifted_cluster_bounds(rho: float, eps: float, eta: float, sigma: float):
    """(rho', eps') for every Hermitian H with ||H - A||_2 <= sigma, from rho and eps = min(rho, eps*) of Theorems 2 and
    2' for A and eta < 1: rho' = rho + 2.5 sigma, eps' = eps + l sigma with
    l = max(3.5, sqrt((1 + eta)/(1 - eta)) + (1 + eta)/(1 - eta)), rounded up (docs/proofs/thm6_projector.md, Lemma S)."""
    q = (1 + eta) / (1 - eta)
    return up(rho + 2.5 * sigma), up(eps + max(3.5, math.sqrt(q) + q) * sigma)


def certify_eigenspace(X: np.ndarray, members: List[int], claimed: np.ndarray,
                       rho: float, eta: float, separation: float,
                       sin_theta_alt: Optional[dict] = None) -> Optional[EigenspaceCertificate]:
    """s = rho / separation (Theorem 6: Davis-Kahan with the Theorem 2 residual bound rho) or, when `sin_theta_alt`
    carries a second proven bound (E-07, davis_kahan.sin_theta_davis_kahan: {'bound': s_dk, ...}), the smaller of
    the two; both are recorded in `sin_theta_bounds`. None when neither bound is below 1 or eta >= 1."""
    if not eta < 1:
        return None
    s6 = up(rho / separation) + ULP_MIN if separation > 0 else float("inf")
    s_dk = float("inf")
    if sin_theta_alt is not None and sin_theta_alt.get("bound") is not None:
        s_dk = float(sin_theta_alt["bound"])
    s = min(s6, s_dk)
    if not s < 1:
        return None
    used = "theorem6" if s6 <= s_dk else "davis_kahan"
    rec = {"theorem6": float(s6) if math.isfinite(s6) else None, "davis_kahan": float(s_dk) if math.isfinite(s_dk) else None,
           "used": used}
    if sin_theta_alt is not None:
        rec["davis_kahan_record"] = {k: v for k, v in sin_theta_alt.items() if k != "bound"}
    return EigenspaceCertificate(list(map(int, members)), [float(claimed[i]) for i in members],
                                 float(separation), float(rho), float(eta), float(s),
                                 float(up(s + eta)), sin_theta_bounds=rec)


def trace_rounding(O, Xg: np.ndarray, width: int, cplx: bool) -> float:
    """An upper bound on |val - tr(X^H O X)| for val = fl(Re tr(X^H fl(O X))) (docs/proofs/thm6_projector.md, Lemma R).

    With S = sum_ij |X|_ij (|O||X|)_ij, w = `width` the largest number of stored entries in a row of O, n rows and g
    columns: the relative part is gamma_dot(w + n + g + 2) S, S bounded from its computed value of non-negative terms,
    S <= fl(S) / (1 - gamma_{w + 1 + n g}) for every order of summation; the additive part covers products that
    underflow and is far below one ulp of any result of ordinary size."""
    n, g = Xg.shape
    aXg = modulus_up(Xg)                                     # upper moduli of complex data (fp.modulus_up)
    total = float(np.sum(aXg * (abs_up(O) @ aXg)))
    total = float(up(total / (1.0 - gamma(width + 1 + n * g))))
    return float(up(gamma_dot(width + n + g + 2, cplx) * total + 16.0 * (width + 1) * n * g * ULP_MIN))


def trace_bound(projector_error: float, O_norm: float, rounding: float, g: int) -> float:
    """2 g ||O|| (s + eta) + rounding, rounded up (Theorem 6)."""
    return float(up(2 * g * O_norm * projector_error + rounding))


def certify_observable(ec: EigenspaceCertificate, X: np.ndarray, O, name: str,
                       O_norm: Optional[float] = None) -> dict:
    """Certified tr(P O) for Hermitian O (dense or sparse; ValueError for an O that differs from its adjoint, since the
    row-sum norm bounds ||O||_2 only for a Hermitian O; correlations.certify_observable_general decomposes such an O).
    `O_norm`, when given, is a bound on ||O||_2 (ValueError when it is not a number or lies below the largest component
    of an entry). Data in a narrower format than binary64 are converted exactly first (precision.py)."""
    X = binary64(X, "eigenvectors", stream=True)
    O = summed(binary64(_row_format(O) if sp.issparse(O) else np.asarray(O), name), name)   # repeated entries summed first
    finite_O = bool(np.all(np.isfinite(O.data if sp.issparse(O) else O)))     # inf or nan: no finite bound below
    if finite_O and not _is_hermitian(O):
        raise ValueError(f"{name}: operator is not Hermitian; Theorem 6 needs a Hermitian O "
                         "(correlations.certify_observable_general treats O = H + iK)")
    Xg = X[:, ec.members]
    OX = O @ Xg
    val = np.trace(Xg.conj().T @ OX).real
    g = len(ec.members)
    if O_norm is None:
        O_norm = inf_norm_upper(O)
    else:
        given = O_norm
        O_norm, ok = upper_float(O_norm, nonnegative=True)
        if finite_O and not (ok and O_norm >= _entry_bound_below(O)):
            raise ValueError(f"{name}: the given O_norm {given!r} is not a bound on ||O||_2")
    cplx = np.iscomplexobj(Xg) or np.iscomplexobj(O.data if sp.issparse(O) else O)
    n = Xg.shape[0]
    width = n if not sp.issparse(O) else int(np.diff(sp.csr_matrix(O).indptr).max())
    bound = trace_bound(ec.projector_error, O_norm, trace_rounding(O, Xg, width, cplx), g)
    if not math.isfinite(bound):
        bound = math.inf       # a product or a sum overflowed (inf, or inf * 0 = nan): no finite interval
    rec = {"value": float(val), "bound": float(bound), "O_norm_bound": float(O_norm),
           "statement": f"tr(P {name}) in {text_interval(sub_down(val, bound), add_up(val, bound))}"}
    ec.observables[name] = rec
    return rec


def quantum_number_bound(s: float, eta: float, S_norm: float, g: int, n: int, width: int, cplx: bool,
                         S_round: Optional[float] = None, S_error: float = 0.0) -> float:
    """The bound of certify_quantum_numbers, 2 s^2 ||S|| + (2 kappa + kappa^2)(1 + eta)||S|| + rnd with
    kappa = 1/sqrt(1 - eta) - 1 and rnd = gamma ||S||_r (1 + eta) g + 10 g^2 u ||S||_r (1 + eta) (the rounding of
    M = X^* S X, and the eigensolver allowance of the small matrix M), gamma = gamma_{w+n+4} for real arithmetic and
    2 gamma_{w+n+8} for complex arithmetic. S_norm bounds ||S||_2 and S_round (default: S_norm) bounds ||S||_inf, the
    norm of the rounding term (E-07). Evaluated upward (docs/proofs/s4_quantum-numbers.md, Lemma E): 2 kappa + kappa^2 = (1 + kappa)^2 - 1 = eta / (1 - eta) is formed as a quotient, without the
    cancellation of 1/sqrt(1 - eta) - 1 (which rounds to 0 for eta below 2^-54), and every product, sum, quotient and
    constant is bounded by one step (fp.mul_up, add_up, div_up, sub_down, gamma_dot_up), so that the result is at least
    the exact value of the expression at the given bounds; the arguments are converted to binary64 upward first
    (fp.upper_float). S_error, a bound on the distance of S from the operator the statement is about, enters as
    ||S|| + S_error and as the term (1 + eta) S_error. The final up() is a guard that the account does not use. inf when s, S_norm or S_round is
    negative or not a number, when eta is not in [0, 1), or when a term is not finite."""
    s, ok_s = upper_float(s, nonnegative=True)
    eta, ok_e = upper_float(eta, nonnegative=True)
    S_norm, ok_n = upper_float(S_norm, nonnegative=True)
    S_round, ok_r = (S_norm, True) if S_round is None else upper_float(S_round, nonnegative=True)
    if not (ok_s and ok_e and ok_n and ok_r and s >= 0.0 and S_norm >= 0.0 and S_round >= 0.0 and 0.0 <= eta < 1.0):
        return math.inf
    S_error, ok_x = upper_float(S_error, nonnegative=True)
    if not (ok_x and S_error >= 0.0):
        return math.inf
    if S_error > 0.0:
        S_norm = float(add_up(S_norm, S_error))
    q = div_up(eta, sub_down(1.0, eta))                                     # 2 kappa + kappa^2 = eta / (1 - eta)
    one_eta = float(add_up(1.0, eta))
    t_s = mul_up(2.0 * float(mul_up(s, s)), S_norm)                         # 2 s^2 ||S||
    t_k = mul_up(mul_up(q, one_eta), S_norm)                                # (2 kappa + kappa^2)(1 + eta) ||S||
    rnd = mul_up(mul_up(mul_up(gamma_dot_up(width + n + 4, cplx), S_round), one_eta), float(g))
    # eigvalsh of the small matrix M: backward stable, error <= p(g) u ||M||; use generous 10 g^2 u (10 g g u is exact)
    rnd = add_up(rnd, mul_up(mul_up(10.0 * g * g * U, S_round), one_eta))
    if S_error > 0.0:
        rnd = add_up(rnd, mul_up(one_eta, S_error))                         # X^H (S - S_exact) X
    bound = float(up(float(add_up(add_up(t_s, t_k), rnd))))
    return bound if math.isfinite(bound) else math.inf


def _row_format(S):
    """CSR for the formats of Python objects (LIL, DOK), whose arrays the bounds cannot read; else S."""
    return S.tocsr() if S.format in ("lil", "dok") else S


def _is_hermitian(S) -> bool:
    """S == S^H entry by entry (exact: a difference of two binary64 numbers is 0 only when they are equal)."""
    if sp.issparse(S):
        return int(sp.csr_matrix(S - S.conj().T).count_nonzero()) == 0
    S = np.asarray(S)
    return S.ndim == 2 and S.shape[0] == S.shape[1] and bool(np.array_equal(S, S.conj().T))


def _entry_bound_below(S) -> float:
    """max_ij max(|Re S_ij|, |Im S_ij|) (exact), a lower bound on ||S||_2."""
    d = S.data if sp.issparse(S) else np.asarray(S)
    if d.size == 0:
        return 0.0
    return float(max(np.max(np.abs(d.real)), np.max(np.abs(d.imag)) if np.iscomplexobj(d) else 0.0))


def _exact_real(x) -> Optional[Fraction]:
    """The exact value of a finite real number given as a Python int, float, Fraction or Decimal, a NumPy integer or
    floating scalar or a 0-d array, as a Fraction; None for a value that is not finite, for a Decimal whose adjusted
    exponent lies outside [-2000, 2000] (its Fraction would grow with the exponent) and for any other object (a bool, a
    string, a complex value)."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, (bool, np.bool_)):
        return None
    if isinstance(x, np.integer):
        return Fraction(int(x))
    if isinstance(x, np.floating):
        if not np.isfinite(x):
            return None
        if x.dtype.itemsize <= 8:
            return Fraction(float(x))                  # exact for binary16, binary32 and binary64 values
        return Fraction(*x.as_integer_ratio())
    if isinstance(x, decimal.Decimal):
        return Fraction(x) if x.is_finite() and (x.is_zero() or -2000 <= x.adjusted() <= 2000) else None
    if isinstance(x, float):
        return Fraction(x) if math.isfinite(x) else None
    if isinstance(x, numbers.Rational):
        return Fraction(x.numerator, x.denominator)
    return None


def _label_decision(est, bound, lattice=None, allowed_values=None) -> dict:
    """The label decision of certify_quantum_numbers (S4) and davis_kahan.approximate_symmetry_label (C-12), made in
    exact rational arithmetic (docs/proofs/labels_underflow.md, Lemma X).

    est (the computed eigenvalues) is converted to binary64 first (np.asarray(est, dtype=float); eigenvalues computed in
    binary64 are unchanged, a value of another type is rounded to nearest); then est, the bound B and the declared
    lattice spacing L or allowed values are read as the exact real numbers they are: a binary64 number as itself, a
    Fraction or a Decimal as its value (so a lattice of Fraction(1, 10) is 1/10, and the float 0.1 is the binary64
    number nearest to 1/10). With a lattice (L > 0) the label
    of est_i is k_i L with k_i the integer nearest to est_i / L (ties to even); with allowed values it is an allowed
    value nearest to est_i. The decision holds when B < L/2 (or B < half the least difference of two allowed values in
    sorted order; any B when there is one value) and |label_i - est_i| <= B for every i, every comparison exact.
    Returns {'ok', 'values' (the labels, each the binary64 number nearest to it), 'exact' (the labels as Fractions, or
    None), 'reason' (why no decision was possible, naming the condition or conditions that failed, or None)}."""
    out = {"ok": False, "values": None, "exact": None, "reason": None}
    B = _exact_real(bound)
    e = [_exact_real(v) for v in np.asarray(est, dtype=float).ravel()]
    if B is None or any(v is None for v in e):
        out["reason"] = "the bound or a computed eigenvalue is not a finite real number"
        return out
    if B < 0:
        out["reason"] = "the bound is negative"
        return out
    if allowed_values is not None:
        av = [_exact_real(v) for v in np.asarray(allowed_values, dtype=object).ravel()]
        if not av or any(v is None for v in av):
            out["reason"] = "the allowed values must be finite real numbers, at least one"
            return out
        av.sort()
        half = min(b - a for a, b in zip(av, av[1:])) / 2 if len(av) > 1 else None
        labels = [min(av, key=lambda a, x=x: abs(a - x)) for x in e]
    else:
        L = _exact_real(lattice)
        if L is None or L <= 0:
            out["reason"] = "the lattice spacing must be a positive finite real number"
            return out
        half = L / 2
        labels = [round(x / L) * L for x in e]
    out["exact"] = labels
    failed = []                                            # the conditions of the decision that do not hold
    if half is not None and not B < half:
        failed.append(f"the bound {_sci(B)} is not below half the spacing of the declared "
                      f"{'values' if allowed_values is not None else 'lattice'} ({_sci(half)})")
    far = [i for i, (v, x) in enumerate(zip(labels, e)) if not abs(v - x) <= B]
    if far:
        failed.append(f"computed value {far[0]} lies farther than the bound {_sci(B)} from its label"
                      + (f" ({len(far)} values)" if len(far) > 1 else ""))
    if failed:
        out["reason"] = "; ".join(failed)
        return out
    try:
        out.update(ok=True, values=[float(v) for v in labels])
    except OverflowError:                                  # a label beyond the binary64 range has no record value
        out.update(ok=False, values=None, reason="a label lies beyond the binary64 range")
    return out


def _sci(x: Fraction) -> str:
    """x in the form 1.234e-05 (the binary64 number nearest to it), or a note when it lies beyond that range."""
    try:
        return f"{float(x):.3e}"                           # a number compared, not a bound that is stated
    except OverflowError:
        return "beyond the binary64 range"


def _record_labels(rec: dict, decision: dict) -> None:
    """certified_values (and, when a label is not a binary64 number, certified_values_exact as 'p/q' strings)."""
    rec["certified_values"] = decision["values"]
    if any(Fraction(v) != x for v, x in zip(decision["values"], decision["exact"])):
        rec["certified_values_exact"] = [str(x) for x in decision["exact"]]


def certify_quantum_numbers(ec: EigenspaceCertificate, X: np.ndarray, S, name: str,
                            lattice: Optional[float] = None, S_norm: Optional[float] = None,
                            commutation_certified: bool = False, allowed_values=None,
                            underflow_check: bool = True, S_error: float = 0.0) -> dict:
    """Certified multiset of S-eigenvalues on the cluster (requires exact [A,S]=0 and S Hermitian). Data in a narrower
    format than binary64 are converted exactly first (precision.py). S must equal its conjugate transpose exactly
    (checked; otherwise NOT-CERTIFIED). `S_norm`, when given, is taken as a bound on ||S||_2 (recorded, and refused
    when below the largest component of an entry of S); the rounding term always uses inf_norm_upper(S) >= ||S||_inf
    (docs/proofs/s4_quantum-numbers.md, Corollary S4). The rounding term covers the formation of M = X^H S X for vectors
    of any magnitude when every real and imaginary part of an entry of S is 0 or at least 2^-900 in modulus
    (docs/proofs/labels_underflow.md, Lemma F): with underflow_check (default) a nonzero part below 2^-900
    (fp.underflow_scan, which scans the components) makes the record INCONCLUSIVE with reason code UNDERFLOW_RISK;
    False assumes it. The decision on a lattice or on allowed values is
    exact (_label_decision). `S_error` >= ||S - S_exact||_2 makes the record one about the Hermitian S_exact, of which S
    is a rounded build (Corollary S4)."""
    X = binary64(X, "eigenvectors", stream=True)
    S = summed(binary64(_row_format(S) if sp.issparse(S) else np.asarray(S), name), name)   # repeated entries summed first
    Xg = X[:, ec.members]
    with np.errstate(over="ignore", invalid="ignore"):
        M = Xg.conj().T @ (S @ Xg)
        M = (M + M.conj().T) / 2
    finite_M = bool(np.all(np.isfinite(M)))               # Lemma F needs M_hat finite (no operation overflowed)
    est = np.sort(np.linalg.eigvalsh(M)) if finite_M else np.full(len(ec.members), np.nan)
    S_inf = float(inf_norm_upper(S))
    given = S_norm is not None
    S_2, ok = upper_float(S_norm, nonnegative=True) if given else (S_inf, True)
    hermitian = _is_hermitian(S)
    n = Xg.shape[0]
    width = n if not sp.issparse(S) else int(np.diff(sp.csr_matrix(S).indptr).max())
    cplx = bool(np.iscomplexobj(Xg) or np.iscomplexobj(S.data if sp.issparse(S) else S))
    refused = None
    if not hermitian:
        refused = "NOT-CERTIFIED (S not Hermitian)"
    elif given and not (ok and S_2 >= _entry_bound_below(S)):
        refused = "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"
    gr = [] if refused else guard_range_findings(n=n, where="certify_quantum_numbers")    # Lemma F: n <= 2^26
    uf = underflow_scan([(name, S)]) if underflow_check and not (refused or gr) else []     # Lemma F needs S only
    bound = math.inf if refused or gr or uf else quantum_number_bound(ec.sin_theta, ec.eta, S_2, len(ec.members), n,
                                                                      width, cplx, S_round=S_inf, S_error=S_error)
    rec = {"estimates": est.tolist() if finite_M else None, "bound": float(bound),
           "commutation_certified": bool(commutation_certified),
           "S_norm_bound": float(S_2) if math.isfinite(S_2) else math.inf, "S_norm_given": bool(given),
           "S_inf_norm_bound": S_inf if math.isfinite(S_inf) else math.inf, "S_hermitian": bool(hermitian)}
    if refused:
        rec["status"] = refused
        if not hermitian:
            rec["reason"] = ("S differs from S^H in some entry; an operator built with irrational amplitudes can "
                             "differ from its adjoint in the last bit. construct.hermitian_part gives an exactly "
                             "Hermitian matrix, (S + S^H)/2 with one rounding per entry, and a certificate is then "
                             "about that matrix, which differs from S by half of S^H - S in each entry plus that "
                             "rounding")
    elif gr:
        rec.update(status="INCONCLUSIVE", reason_code="FP_GUARD_RANGE", guard_range={"findings": gr},
                   reason=(f"n = {n} exceeds 2^26, the range of the constants of Lemma F of "
                           "docs/proofs/labels_underflow.md"))
    elif uf:
        rec.update(status="INCONCLUSIVE", reason_code="UNDERFLOW_RISK", underflow={"findings": uf},
                   reason=("a nonzero real or imaginary part of an entry of S lies below 2^-900; the rounding "
                           "term covers the formation of X^H S X only when every such part is 0 or at least "
                           "2^-900 (Lemma F of docs/proofs/labels_underflow.md)"))
    elif not finite_M:
        rec.update(status="INCONCLUSIVE", reason="the computed X^H S X is not finite (an operation overflowed)")
    elif commutation_certified and not math.isfinite(bound):
        rec.update(status="INCONCLUSIVE", reason="the bound is not finite")
    elif commutation_certified and (allowed_values is not None or lattice):
        # the decision in exact rational arithmetic (_label_decision; docs/proofs/labels_underflow.md, Lemma X)
        dec = _label_decision(est, bound, lattice=lattice, allowed_values=allowed_values)
        if dec["ok"]:
            _record_labels(rec, dec)
            rec["status"] = "CERTIFIED"
        else:
            rec["status"] = "INCONCLUSIVE"
            rec["reason"] = dec["reason"]                  # which condition of the decision failed (Lemma X)
    else:
        rec["status"] = "CERTIFIED-INTERVALS" if commutation_certified else "NOT-CERTIFIED (commutation unverified)"
    ec.quantum_numbers[name] = rec
    return rec


def rotation_spread(X: np.ndarray, members: List[int], O, trials: int = 64, seed: int = 0) -> dict:
    """How much per-vector expectation values vary under random rotations inside the
    cluster (all equally valid eigenbases). Diagnostic, not a certified quantity."""
    rng = np.random.default_rng(seed)
    O = summed(binary64(O if sp.issparse(O) else np.asarray(O), "observable"), "observable")   # as the bounds see O
    Xg = X[:, members]
    g = Xg.shape[1]
    vals = []
    for _ in range(trials):
        Z = rng.standard_normal((g, g)) + 1j * rng.standard_normal((g, g))
        Qr, _ = np.linalg.qr(Z)
        Y = Xg @ Qr
        vals.append(np.real(np.einsum("ij,ij->j", Y.conj(), O @ Y)))
    vals = np.array(vals)
    return {"min": float(vals.min()), "max": float(vals.max()),
            "spread": float(vals.max() - vals.min())}
