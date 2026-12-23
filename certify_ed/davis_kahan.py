"""Davis-Kahan sin(Theta) statements (roadmap C-12, C-13, E-07): a residual-based alternative to the Theorem 6
eigenspace bound, approximate-symmetry labels, and overlaps (fidelities) between certified eigenspaces.

Derivations: docs/proofs/E-07_davis_kahan.md (the three statements share the sin(Theta) machinery). Notation as
in docs/theory.md: A Hermitian, X (n x g) the claimed vectors of a cluster, eta = ||X^H X - I||_2 < 1, X = Qhat M the
polar decomposition, Lambda = diag(mu), R = A X - X Lambda, P the spectral projector of A onto the g cluster
eigenvalues (certified distinct and separated by S2-S4), dist the distance from the claimed values [a, b] to
every other eigenvalue of A.

E-07 (sin(Theta) with the residual, Frobenius form).  H' = Qhat^H A Qhat is Hermitian with
    ||A Qhat - Qhat H'||_F <= ||R||_F / sqrt(1 - eta),
    ||H' - Lambda||_2 <= w' := ||X^H R||_2 / (1 - eta) + delta spread(mu) / sqrt(1 - eta),  delta = 1 - sqrt(1 - eta),
so the eigenvalues of H' lie within w' of [a, b] and the eigenvalues of A outside range P are at distance >= dist - w'
from them; the Davis-Kahan sin(Theta) theorem (Frobenius version, proved in the document) then gives
    ||Qhat Qhat^H - P||_2 = ||(I - P) Qhat||_2 <= ||(I - P) Qhat||_F <= ||R||_F / (sqrt(1 - eta) (dist - w')) =: s_DK.
With a model shift sigma > 0 (S1) the bound is (||R||_F + sqrt(1 + eta) sigma) / (sqrt(1 - eta) (dist - w')), w' with
(1 + eta) sigma added to ||X^H R||; it rests on the spectral-norm Lemma 1' of the document (the Frobenius route of
Lemma 1 would need sqrt(g (1 + eta)) sigma), and the record's statement says so.
Theorem 6's bound s_6 = rho / (dist - eps) with rho = ||R|| + (||A|| + ||Lambda||) delta is kept; S4 uses min(s_6, s_DK)
with both recorded (both are proven: Theorem 6 in the manuscript appendix, s_DK in the document).

C-12 (approximate symmetry).  For Hermitian S with ||[A, S]||_2 <= c and the cluster's level enclosure J = [J_L, J_U]
(width w, midpoint distance gamma_0 >= sep + w/2 to the other eigenvalues), every eigenvalue m of Q^H S Q (Q an
orthonormal basis of range P) has an eigenvalue of S within (c + ||S|| w/2) / gamma_0, and the sorted eigenvalues of
the computed X^H S X are within (2 s + 2 s^2 + eta) ||S|| + rounding of those of Q^H S Q. The label record states the
total deviation D and the hypothesis c (computed from the stored matrices with its rounding bound).

C-13 (fidelity).  For two certified clusters (P_1, X_1, s_1, eta_1) and (P_2, X_2, s_2, eta_2) of the same dimension g
(two couplings, two sizes of a model, two sectors):
    |tr(P_1 P_2) - tr(X_1 X_1^H X_2 X_2^H)| <= g (s_1 + eta_1) + g (1 + eta_1)(s_2 + eta_2),
and tr(X_1 X_1^H X_2 X_2^H) = ||X_1^H X_2||_F^2 carries its rounding bound; for g = 1 tr(P_1 P_2) = |<psi_1|psi_2>|^2.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from .construct import hermitian_part
from .eigenspace import EigenspaceCertificate, _entry_bound_below, _is_hermitian, _label_decision, _record_labels
from .fp import (U, abs_up, add_down, add_up, div_up, fro_upper, gamma, gamma_dot, gamma_dot_up, guard_range_findings,
                 inf_norm_upper, lower_float, mul_down, mul_up, sub_down, sub_up, umin_term, underflow_scan, up,
                 upper_float)
from .outward import div_down, text_interval, text_up
from .precision import binary64, summed

__all__ = ["sin_theta_davis_kahan", "commutator_bound", "symmetry_label_bound", "approximate_symmetry_label",
           "certified_fidelity", "fidelity_from_certificates"]


# ------------------------------------------------------------------------------------------------ E-07

def sin_theta_davis_kahan(R_fro: float, XR: float, eta: float, delta: float, spread: float, dist: float,
                          model_shift: float = 0.0) -> Dict[str, object]:
    """s_DK = (||R||_F / sqrt(1 - eta)) / (dist - w') with w' = XR/(1 - eta) + delta spread / sqrt(1 - eta)
    (docs/proofs/E-07_davis_kahan.md, Proposition 1). All inputs are upper bounds (R_fro >= ||R||_F,
    XR >= ||X^H R||_2, delta >= 1 - sqrt(1 - eta), spread >= max mu - min mu) except dist, a lower bound on the
    distance from [min mu, max mu] to the other eigenvalues of A. A model shift sigma (S1) enlarges ||R|| by
    sqrt(1 + eta) sigma and ||X^H R|| by (1 + eta) sigma. Returns {'bound': s_DK or None, 'w_prime', 'gap', ...}."""
    if not (0 <= eta < 1) or not dist > 0:
        return {"bound": None, "reason": "eta >= 1 or no positive separation"}
    if model_shift > 0:
        R_fro = float(add_up(R_fro, mul_up(up(math.sqrt(1 + eta)), model_shift)))
        XR = float(add_up(XR, mul_up(up(1 + eta), model_shift)))
    inv_sqrt = up(1.0 / math.sqrt(1.0 - eta))
    inv = up(1.0 / (1.0 - eta))
    w_prime = float(up(add_up(mul_up(XR, inv), mul_up(mul_up(delta, spread), inv_sqrt))))
    gap = float(sub_down(dist, w_prime))
    if not gap > 0:
        return {"bound": None, "w_prime": w_prime, "gap": gap, "reason": "Ritz values not separated from the rest (dist <= w')"}
    s = float(up(div_up(mul_up(R_fro, inv_sqrt), gap)))
    if model_shift > 0:
        stmt = ("||Qhat Qhat^H - P||_2 <= (||R||_F + sqrt(1 + eta) sigma) / (sqrt(1 - eta) (dist - w')) with the model "
                "shift sigma (Davis-Kahan sin Theta, spectral-norm form, Lemma 1' of docs/proofs/E-07_davis_kahan.md)")
    else:
        stmt = "||Qhat Qhat^H - P||_2 <= ||R||_F / (sqrt(1 - eta) (dist - w')) (Davis-Kahan sin Theta, Frobenius form)"
    return {"bound": s, "w_prime": w_prime, "gap": gap, "residual_term": float(up(mul_up(R_fro, inv_sqrt))),
            "statement": stmt}


# ------------------------------------------------------------------------------------------------ C-12

def commutator_bound(H, S) -> Dict[str, float]:
    """Upper bound c on ||[H, S]||_2 for stored Hermitian H and S (sparse or dense), for entries of any magnitude
    (docs/proofs/labels_underflow.md, Lemma K). [H, S] is anti-Hermitian, so
    ||[H, S]||_2 <= ||[H, S]||_inf, which is at most the infinity norm of |fl(HS) - fl(SH)| + E plus an additive term:
    E = k_H fl(|H||S|) + k_S fl(|S||H|) entrywise with k_H >= gamma_dot(w_H + 1) / (1 - gamma_{w_H}) (the rounding of
    the two products and of the subtraction, and the computed absolute products, which fall short of the exact ones by
    at most a relative gamma_{w_H}), each product, sum and constant taken one step up (fp.mul_up, div_up, sub_down and
    a step up of each summed entry); the additive term umin_term(2 w_H w_S (kappa + 2)), kappa = 1 for real and 6 for
    complex arithmetic (INT-05, Lemma U1), covers the products that underflow, at most 2^-1075 each, of which a row
    of fl(HS) and of fl(SH) has at most w_H w_S. The bound is inf when H or S is not exactly Hermitian (the step from
    the infinity norm to the 2-norm needs an anti-Hermitian commutator), a product is not finite or the dimension
    exceeds fp.GUARD_RANGE_MAX = 2^26 (the range of the constants; the record then holds 'guard_range' with the
    finding).
    Returns {'bound', 'computed_inf_norm', 'rounding_entrywise_inf_norm', 'underflow_term', 'hermitian'}."""
    H = sp.csr_matrix(summed(binary64(H, "operator"), "operator"))   # exact, widened before the conversion; repeated
    S = sp.csr_matrix(summed(binary64(S, "symmetry"), "symmetry"))   # entries summed on a copy (precision.py)
    cplx = bool(np.iscomplexobj(H.data) or np.iscomplexobj(S.data))
    C = (H @ S - S @ H).tocsr()
    wH = max(int(np.diff(H.indptr).max()) if H.shape[0] else 1, 1)
    wS = max(int(np.diff(S.indptr).max()) if S.shape[0] else 1, 1)
    aH, aS = abs_up(H), abs_up(S)                            # upper moduli of complex data (fp.abs_up)
    # |fl(HS) - HS| <= gamma_dot(w_H) |H||S| + additive, the subtraction adds one relative rounding (index + 1); the
    # computed |H||S| (non-negative terms) falls short of the exact one by at most a relative gamma_{w_H} plus an
    # additive part per product, so k_H >= gamma_dot(w_H + 1) / (1 - gamma_{w_H}) and E is formed one step up
    kH = float(div_up(gamma_dot_up(wH + 1, cplx), sub_down(1.0, gamma_dot_up(wH, False))))
    kS = float(div_up(gamma_dot_up(wS + 1, cplx), sub_down(1.0, gamma_dot_up(wS, False))))
    E1, E2 = (aH @ aS).tocsr(), (aS @ aH).tocsr()
    herm = _is_hermitian(H) and _is_hermitian(S)
    gr = guard_range_findings(n=H.shape[0], where="commutator_bound")     # n <= fp.GUARD_RANGE_MAX, read at call time
    if not (herm and not gr and np.all(np.isfinite(C.data)) and np.all(np.isfinite(E1.data))
            and np.all(np.isfinite(E2.data))):
        # a product overflowed (Lemma K needs finite results), ||C||_2 <= ||C||_inf is not available (H or S not
        # exactly Hermitian), or the dimension exceeds the 2^26 of the constants: no bound
        out = {"bound": math.inf, "computed_inf_norm": math.inf, "rounding_entrywise_inf_norm": math.inf,
               "underflow_term": math.inf, "hermitian": bool(herm)}
        if gr:
            out["guard_range"] = gr
        return out
    E1.data, E2.data = mul_up(E1.data, kH), mul_up(E2.data, kS)
    E = (E1 + E2).tocsr()
    E.data = np.nextafter(E.data, np.inf)                    # a sum of two entries rounded: one step up bounds it
    W = (abs_up(C) + E).tocsr()
    W.data = np.nextafter(W.data, np.inf)
    # [H, S] is anti-Hermitian, so ||C||_2 <= (||C||_1 ||C||_inf)^(1/2) = ||C||_inf; inf_norm_upper bounds the row sums
    # of the non-negative W in any range, and the additive term covers the products that underflow
    t_u = umin_term(2 * wH * wS * (8 if cplx else 3))      # (kappa + 2), kappa = 6 or 1
    comp = float(inf_norm_upper(C))
    total = float(add_up(float(inf_norm_upper(W)), t_u))
    return {"bound": total if math.isfinite(total) else math.inf, "computed_inf_norm": comp,
            "rounding_entrywise_inf_norm": float(inf_norm_upper(E)), "underflow_term": float(t_u), "hermitian": True}


def symmetry_label_bound(s, eta, S_norm, c, JL, JU, sep, g: int, n: int, width: int, cplx: bool,
                         S_round=None) -> Dict[str, float]:
    """The bound D of approximate_symmetry_label (C-12; docs/proofs/E-07_davis_kahan.md, Proposition 2 and Lemma 5 (b)),
    D = (2 s + 2 s^2 + eta) ||S|| + rnd + (c + ||S|| w/2) / gamma_0 with w = JU - JL, gamma_0 = sep + w/2 and
    rnd = gamma ||S||_r (1 + eta) g (1 + 4u) + 10 g^2 u ||S||_r (1 + eta), gamma = gamma_{w_S+n+4} for real arithmetic
    and 2 gamma_{w_S+n+8} for complex arithmetic. S_norm bounds ||S||_2, S_round (default: S_norm) bounds ||S||_inf.
    Evaluated upward (docs/proofs/c12_labels.md, Lemma D): the arguments are
    converted to binary64 upward (s, eta, S_norm, S_round, c; fp.upper_float) or downward (sep; fp.lower_float), JL and
    JU both ways, so that w is bounded above in the numerator and below in gamma_0 (JL <= JU is a hypothesis), and every
    product, sum and quotient takes one step outward (fp.mul_up, add_up, div_up, sub_up, add_down, mul_down, sub_down;
    gamma_dot_up). Returns {'bound', 'geometric', 'rounding', 'symmetry', 'gamma_0', 'width', 'valid'}; bound inf when
    an argument is refused or negative where it must not be, when eta is not in [0, 1) or the converted JL exceeds the
    converted JU (then valid is False), when gamma_0 is not positive, and when a term is not finite."""
    s, ok_s = upper_float(s, nonnegative=True)
    eta, ok_e = upper_float(eta, nonnegative=True)
    S_norm, ok_n = upper_float(S_norm, nonnegative=True)
    S_round, ok_r = (S_norm, True) if S_round is None else upper_float(S_round, nonnegative=True)
    c, ok_c = upper_float(c, nonnegative=True)
    JL_dn, ok_l = lower_float(JL)
    JL_up, _ = upper_float(JL)
    JU_dn, _ = lower_float(JU)
    JU_up, ok_u = upper_float(JU)
    sep, ok_p = lower_float(sep)
    out = {"bound": math.inf, "geometric": math.inf, "rounding": math.inf, "symmetry": math.inf, "gamma_0": -math.inf,
           "width": math.inf, "valid": False}
    if not (ok_s and ok_e and ok_n and ok_r and ok_c and ok_l and ok_u and ok_p and 0.0 <= eta < 1.0
            and JL_dn <= JU_up):
        return out
    out["valid"] = True
    w_hi = float(sub_up(JU_up, JL_dn))                               # >= JU - JL, the width w of the given J
    w_lo = max(float(sub_down(JU_dn, JL_up)), 0.0)                    # <= w (JL <= JU is a hypothesis)
    gamma_0 = float(add_down(sep, mul_down(w_lo, 0.5)))              # <= sep + w/2
    out["gamma_0"], out["width"] = gamma_0, w_hi
    if not gamma_0 > 0.0:
        return out
    one_eta = float(add_up(1.0, eta))
    geom = mul_up(add_up(add_up(2.0 * s, mul_up(2.0 * s, s)), eta), S_norm)          # (2 s + 2 s^2 + eta) ||S||
    rnd = mul_up(mul_up(mul_up(mul_up(gamma_dot_up(width + n + 4, cplx), S_round), one_eta), float(g)), 1.0 + 4 * U)
    rnd = add_up(rnd, mul_up(mul_up(10.0 * g * g * U, S_round), one_eta))            # eigvalsh, assumed 10 g^2 u ||M||
    sym = div_up(add_up(c, mul_up(S_norm, mul_up(w_hi, 0.5))), gamma_0)             # (c + ||S|| w/2) / gamma_0
    bound = float(add_up(add_up(geom, rnd), sym))
    out.update(geometric=float(geom), rounding=float(rnd), symmetry=float(sym),
               bound=bound if math.isfinite(bound) else math.inf)
    return out


def _infinite_commutator_reason(c_record) -> str:
    """The reason of a C-12 record whose commutator bound is +inf, with the cause that the commutator record names."""
    if not isinstance(c_record, dict):
        return "the commutator bound c is +inf"
    if c_record.get("hermitian") is False:
        cause = "H or S is not exactly Hermitian"
    elif c_record.get("guard_range"):
        cause = "the dimension exceeds 2^26, the range of the constants of Lemma K"
    elif isinstance(c_record.get("model_shift"), dict) and math.isfinite(c_record.get("bound", math.inf)):
        cause = ("the model-shift term 2 sigma ||S||_2 is +inf" if not math.isfinite(c_record["model_shift"]["term"])
                 else "the sum of the bound and the model-shift term overflows")
    else:
        cause = "a product or the sum is not finite"
    return f"the commutator bound is +inf ({cause})"


def approximate_symmetry_label(ec: EigenspaceCertificate, X: np.ndarray, S, name: str, c: float,
                               J: Sequence[Real], S_norm: Optional[float] = None, lattice: Optional[float] = None,
                               allowed_values: Optional[Sequence[float]] = None, c_record: Optional[dict] = None,
                               underflow_check: bool = True) -> dict:
    """Labels of an approximately conserved Hermitian S on a certified cluster (C-12).

    Hypothesis recorded: ||[A, S]||_2 <= c. With J = [J_L, J_U] an interval that contains the g cluster eigenvalues and
    from which sep = ec.separation is measured (its ends may be exact, as Fractions, which is how certify passes them;
    symmetry_label_bound converts them outward), w = J_U - J_L, gamma_0 = sep + w/2, s = ec.sin_theta, eta = ec.eta:
    every sorted eigenvalue of fl(X^H S X) is within
        D = (2 s + 2 s^2 + eta) ||S|| + rnd + (c + ||S|| w/2) / gamma_0
    of an eigenvalue of S (docs/proofs/E-07_davis_kahan.md, Proposition 2), evaluated upward by symmetry_label_bound
    (docs/proofs/c12_labels.md). S must equal its conjugate transpose exactly (checked; otherwise NOT-CERTIFIED with a
    reason). `S_norm`, when given, is taken as a bound on ||S||_2 (recorded, and refused when it is not a non-negative
    real number or lies below the largest component of an entry of S); the rounding term always uses
    inf_norm_upper(S) >= ||S||_inf. A commutator bound c that is not a non-negative real number is refused. The
    rounding term covers the formation of X^H S X for vectors of any magnitude when every real and imaginary part of
    an entry of S is 0 or at least 2^-900 in modulus (docs/proofs/labels_underflow.md, Lemma F): with underflow_check
    (default) a nonzero part below 2^-900 (fp.underflow_scan, which scans the components) makes the record
    INCONCLUSIVE with reason code UNDERFLOW_RISK. When D <
    half the spacing of the declared lattice (or of the allowed values) and every computed value lies within D of its
    label, decided exactly (eigenspace._label_decision), the labels snap and the record is CERTIFIED (under the
    recorded hypothesis), else INCONCLUSIVE; without a lattice or allowed values CERTIFIED-INTERVALS (each computed
    value has an S-eigenvalue within D); INCONCLUSIVE when D is not finite."""
    Xg = binary64(np.asarray(X)[:, ec.members], "eigenvectors")    # exact for narrower formats (precision.py)
    S = summed(binary64(S if sp.issparse(S) else np.asarray(S), name), name)
    g = len(ec.members)
    n = Xg.shape[0]
    cplx = bool(np.iscomplexobj(Xg) or (np.iscomplexobj(S.data) if sp.issparse(S) else np.iscomplexobj(S)))
    with np.errstate(over="ignore", invalid="ignore"):
        M = Xg.conj().T @ (S @ Xg)
        M = (M + M.conj().T) / 2
    finite_M = bool(np.all(np.isfinite(M)))               # Lemma F needs M_hat finite (no operation overflowed)
    est = np.sort(np.linalg.eigvalsh(M)) if finite_M else np.full(g, np.nan)
    S_inf = float(inf_norm_upper(S))
    given = S_norm is not None
    S_2, ok_n = upper_float(S_norm, nonnegative=True) if given else (S_inf, True)
    c_up, ok_c = upper_float(c, nonnegative=True)
    hermitian = _is_hermitian(S)
    width_S = n if not sp.issparse(S) else int(np.diff(sp.csr_matrix(S).indptr).max())
    t = symmetry_label_bound(ec.sin_theta, ec.eta, S_2, c_up, J[0], J[1], ec.separation, g, n, width_S, cplx,
                             S_round=S_inf)
    JL, JU = lower_float(J[0])[0], upper_float(J[1])[0]
    rec = {"estimates": est.tolist() if finite_M else None, "bound": math.inf,
           "S_norm_bound": float(S_2) if math.isfinite(S_2) else math.inf, "S_norm_given": bool(given),
           "S_inf_norm_bound": S_inf if math.isfinite(S_inf) else math.inf, "S_hermitian": bool(hermitian),
           "hypothesis": {"commutator_bound": float(c_up) if ok_c else None, "statement": "||[H, S]||_2 <= c",
                          "record": c_record},
           "level_enclosure": [JL, JU], "gamma_0": t["gamma_0"]}
    refused = None
    if not hermitian:
        refused = "NOT-CERTIFIED (S not Hermitian)"
    elif given and not (ok_n and S_2 >= _entry_bound_below(S)):
        refused = "NOT-CERTIFIED (the given S_norm is not a bound on ||S||_2)"
    elif not ok_c:
        refused = "NOT-CERTIFIED (the commutator bound is not a non-negative real number)"
    gr = [] if refused else guard_range_findings(n=n, where="approximate_symmetry_label")    # Lemma F: n <= 2^26
    uf = underflow_scan([(name, S)]) if underflow_check and not (refused or gr) else []     # Lemma F needs S only
    if refused:
        rec["status"] = refused
        if not hermitian:
            rec["reason"] = ("S differs from S^H in some entry; Proposition 2 of E-07 needs a Hermitian S, and "
                             "construct.hermitian_part gives one, (S + S^H)/2 with one rounding per entry, which "
                             "differs from S by half of S^H - S in each entry plus that rounding")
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
    elif not math.isfinite(c_up):
        rec.update(status="INCONCLUSIVE", reason=_infinite_commutator_reason(c_record))
        if isinstance(c_record, dict) and c_record.get("guard_range"):
            rec["reason_code"] = "FP_GUARD_RANGE"
    elif not t["valid"] or not t["gamma_0"] > 0:
        rec.update(status="INCONCLUSIVE",
                   reason=("no positive distance from the level to the rest of the spectrum" if t["valid"] else
                           "sin_theta, eta, the level enclosure J or the separation is not a valid argument of the "
                           "bound"))
    elif not math.isfinite(t["bound"]):
        rec.update(status="INCONCLUSIVE", reason="the bound is not finite")
    if "status" in rec:
        ec.quantum_numbers[name] = rec
        return rec
    D = t["bound"]
    rec.update(bound=D, terms={"geometric": t["geometric"], "rounding": t["rounding"], "symmetry": t["symmetry"]},
               basis=("eigenvalues of X^H S X vs Q^H S Q: Ostrowski + alignment ||Qhat - Q U|| <= s + s^2; Q^H S Q "
                      "eigenvalues vs eigenvalues of S: Theorem 1 for S with residual (c + ||S|| w/2)/gamma_0 "
                      "(docs/proofs/E-07_davis_kahan.md, Proposition 2)"))
    # the decision in exact rational arithmetic (eigenspace._label_decision; docs/proofs/labels_underflow.md, Lemma X)
    dec = None if allowed_values is None and not lattice else _label_decision(est, D, lattice=lattice,
                                                                              allowed_values=allowed_values)
    if dec is not None and dec["ok"]:
        _record_labels(rec, dec)
        rec["status"] = "CERTIFIED"
        rec["statement"] = (f"under ||[H, S]|| <= {text_up(c_up, 3, 'e')}, the eigenvalues of S closest to the computed labels are "
                            f"{dec['values']} (each computed label within {text_up(D, 3, 'e')} of an eigenvalue of S, below half "
                            f"the spacing)")
    elif dec is not None:
        rec["status"] = "INCONCLUSIVE"
        rec["statement"] = dec["reason"]                    # which condition of the decision failed (Lemma X)
    else:
        rec["status"] = "CERTIFIED-INTERVALS"
        rec["statement"] = f"under ||[H, S]|| <= {text_up(c_up, 3, 'e')}, each computed label has an eigenvalue of S within {text_up(D, 3, 'e')}"
    ec.quantum_numbers[name] = rec
    return rec


# ------------------------------------------------------------------------------------------------ C-13

def certified_fidelity(X1: np.ndarray, s1: float, eta1: float, X2: np.ndarray, s2: float, eta2: float) -> dict:
    """tr(P_1 P_2) from the stored vectors of two certified clusters of equal dimension g (C-13).

    F_hat = ||X_1^H X_2||_F^2 = tr(X_1 X_1^H X_2 X_2^H); |tr(P_1 P_2) - F_hat| <= g (s_1 + eta_1) + g (1 + eta_1)(s_2 + eta_2)
    + rounding (docs/proofs/E-07_davis_kahan.md, Proposition 3). For g = 1 this is the fidelity |<psi_1|psi_2>|^2; for
    g > 1 tr(P_1 P_2)/g is the mean overlap of the subspaces (in [0, 1]). The interval is clipped to [0, g]."""
    X1 = binary64(np.asarray(X1), "X1")             # exact for narrower formats (precision.py)
    X2 = binary64(np.asarray(X2), "X2")
    if X1.ndim == 1:
        X1 = X1[:, None]
    if X2.ndim == 1:
        X2 = X2[:, None]
    if X1.shape != X2.shape:
        raise ValueError(f"the two clusters must have the same dimension and live in the same space (shapes {X1.shape}, {X2.shape})")
    n, g = X1.shape
    cplx = np.iscomplexobj(X1) or np.iscomplexobj(X2)
    C = X1.conj().T @ X2
    # |C_ij|^2 from the components (two squares and a sum, inside the gamma_{g^2 + 2} below; no modulus is formed)
    F_hat = float(np.sum(C.real ** 2 + C.imag ** 2))
    # rounding: |fl(C) - C|_F <= gamma_n ||X1||_F ||X2||_F; | ||C_hat||^2 - ||C||^2 | <= (2 ||C_hat||_F + e) e; the sum of
    # squares of g^2 terms adds gamma_{g^2 + 2} ||C_hat||_F^2
    e = gamma_dot(n, cplx) * fro_upper(X1) * fro_upper(X2)
    cf = fro_upper(C)
    rnd = up((2 * cf + e) * e * (1 + 4 * U) + gamma(g * g + 2) * cf * cf * (1 + 4 * U))
    proj = up(g * (s1 + eta1) + g * (1 + eta1) * (s2 + eta2))
    bound = float(add_up(proj, rnd))
    lo = max(0.0, float(sub_down(F_hat, bound)))
    hi = min(float(g), float(add_up(F_hat, bound)))
    plo, phi = (lo, hi) if g == 1 else (max(0.0, float(div_down(lo, g))), min(1.0, float(div_up(hi, g))))    # outward
    return {"value": F_hat, "bound": bound, "interval": [lo, hi], "cluster_size": int(g),
            "per_state_value": F_hat / g, "per_state_interval": [plo, phi],
            "terms": {"projector": float(proj), "rounding": float(rnd)},
            "inputs": {"sin_theta_1": float(s1), "eta_1": float(eta1), "sin_theta_2": float(s2), "eta_2": float(eta2)},
            "statement": (f"tr(P_1 P_2) in {text_interval(lo, hi)}" + (" (fidelity |<psi_1|psi_2>|^2)" if g == 1 else
                                                                      f" (subspace overlap; per state {text_interval(plo, phi)})")),
            "basis": "||X X^H - P||_2 <= s + eta (Theorem 6) for both clusters, Hoelder with ||P||_1 = g; docs/proofs/E-07_davis_kahan.md"}


def _cluster_record(cert, members: Sequence[int]) -> dict:
    s4 = cert.statement("S4.eigenspaces") or {}
    for cl in (s4.get("evidence") or {}).get("clusters", []):
        if list(cl.get("members", [])) == list(members) and cl.get("status") == "CERTIFIED":
            return cl
    raise ValueError(f"no CERTIFIED S4 cluster with members {list(members)} in the certificate (S4 is {cert.status_of('S4.eigenspaces')})")


def fidelity_from_certificates(cert_a, cert_b, members_a: Sequence[int] = (0,), members_b: Optional[Sequence[int]] = None) -> dict:
    """C-13 from two saved certificates with stored eigenvectors (Options(store_eigenvectors=True)) and CERTIFIED S4
    clusters (Options(eigenspaces='all') for isolated levels). members_* are the cluster member indices (default the
    lowest pair)."""
    members_b = members_a if members_b is None else members_b
    Xa = cert_a.arrays.get("eigenvectors")
    Xb = cert_b.arrays.get("eigenvectors")
    if Xa is None or Xb is None:
        raise ValueError("both certificates need stored eigenvectors (Options(store_eigenvectors=True))")
    ca, cb = _cluster_record(cert_a, members_a), _cluster_record(cert_b, members_b)
    rec = certified_fidelity(np.asarray(Xa)[:, list(members_a)], ca["sin_theta_bound"], ca["eta"],
                             np.asarray(Xb)[:, list(members_b)], cb["sin_theta_bound"], cb["eta"])
    from .crossings import certificate_hash
    rec.update(a={"hash": certificate_hash(cert_a), "members": list(members_a), "claimed": ca.get("claimed")},
               b={"hash": certificate_hash(cert_b), "members": list(members_b), "claimed": cb.get("claimed")},
               caveat=("the two certificates must describe operators on the same basis (same spec encoding and state set); "
                       "the record does not check that"))
    return rec


def _entry_parts(name, ent):
    """(S, lattice, allowed_values) of an Options.approximate_symmetries entry, read by index (S = ent[0], then ent[1]
    and ent[2] as its length allows). An entry that cannot be read so (empty, a string, a bare sparse matrix, None, a
    number, a mapping without the keys its length asks for) is refused with one message where it is read; certify
    passes such an entry on as given, so a run whose statements do not read it is not affected. A dense 2-D array is
    read by its rows (S = its first row), as in 3.x."""
    try:
        if isinstance(ent, (str, bytes)) or sp.issparse(ent):
            raise TypeError
        n = len(ent)
        S = ent[0]
        return S, (ent[1] if n > 1 else None), (ent[2] if n > 2 else None)
    except (TypeError, IndexError, KeyError):
        raise ValueError(f"options.approximate_symmetries[{name}] must be (S, lattice[, allowed_values])") from None


def labels_hook(ec: EigenspaceCertificate, X, requests: Dict[str, object], H_ref, J: Sequence[Real],
                underflow_check: bool = True, model_shift: float = 0.0) -> List[str]:
    """S4 hook for Options.approximate_symmetries = {name: (S, lattice_or_None) | (S, lattice, allowed_values)}:
    computes the commutator bound against the Hermitian part of the reference operator H_ref (construct.hermitian_part:
    H_ref itself when it equals its adjoint exactly) and writes ec.quantum_numbers[name]. J is the
    interval of approximate_symmetry_label (certify passes [a - eps, b + eps] with exact ends, as Fractions). Returns
    the names processed. Without a stored reference matrix the records are NOT-CHECKED.

    model_shift = sigma > 0 states that the clusters are those of a declared model H with ||H - A||_2 <= sigma, where A
    is the Hermitian part of H_ref (certify passes the model shift of S1 when S3 and S4 concern the declared model).
    Then ||[H, S]||_2 <= ||[A, S]||_2 + 2 sigma ||S||_2 and ||S||_2 <= max(||S||_1, ||S||_inf), so the bound passed is
    c + 2 sigma max(||S||_1, ||S||_inf), each operation one step up, with the term recorded on its own as
    hypothesis.record.model_shift (docs/proofs/labels_underflow.md, Corollary C12'). With sigma = 0 the record is as
    before, without that field."""
    done = []
    for name, spec_ in requests.items():
        S, lattice, allowed = _entry_parts(name, spec_)
        if H_ref is None or not (sp.issparse(H_ref) or isinstance(H_ref, np.ndarray)):
            ec.quantum_numbers[name] = {"status": "NOT-CHECKED", "reason_code": "NEEDS_MATRIX",
                                        "reason": "the commutator bound ||[H, S]|| needs a stored reference matrix"}
            continue
        S = summed(binary64(S if sp.issparse(S) else np.asarray(S), name), name)   # exact; summed (precision.py)
        Sm = sp.diags(S) if np.ndim(S) == 1 else sp.csr_matrix(S)
        # the reference matrix as certify certifies it: construct.hermitian_part is H_ref itself when H_ref equals
        # its adjoint exactly, else (H_ref + H_ref^H)/2 (labels_underflow.md, Corollary C12')
        cb = commutator_bound(hermitian_part(H_ref), Sm)
        c = cb["bound"]
        sigma = upper_float(model_shift, nonnegative=True)[0]     # +inf when it is not a non-negative real number
        if sigma > 0:
            # the clusters are those of the declared model: ||[H, S]||_2 <= c + 2 sigma ||S||_2 (Corollary C12')
            s_up = max(float(inf_norm_upper(Sm)), float(inf_norm_upper(Sm.conj().T.tocsr())))
            term = 0.0 if s_up == 0 else float(mul_up(2.0 * sigma, s_up))          # 2 sigma exact or +inf
            c = float(add_up(c, term))
            cb = dict(cb, model_shift={"sigma": float(sigma), "S_norm_bound": s_up, "term": term,
                                       "statement": "||[H, S]||_2 <= bound + term, ||H - A||_2 <= sigma"})
        approximate_symmetry_label(ec, X, Sm, name, c, J, lattice=lattice, allowed_values=allowed,
                                   c_record=cb, underflow_check=underflow_check)
        ec.quantum_numbers[name]["approximate_symmetry"] = True
        done.append(name)
    return done
