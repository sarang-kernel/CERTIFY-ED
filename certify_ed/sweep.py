"""Certified parameter intervals (roadmap E-04): eigenvalue tubes over a coupling interval from certificates at
grid couplings and a bound on the derivative of the Hamiltonian.

Setting (docs/proofs/E-04_parameter_intervals.md). The declared model is affine in one coupling c on each grid
segment: F_k(c) = H(c_k) + (c - c_k) H1, where H(c_k) is the spec at the grid coupling c_k (certified by S1) and
H1 is the derivative spec (declared, or inferred from the coefficients at two grid couplings and checked at all
of them). With B >= ||H1||_2 (a row-sum bound of the built H1, or the triangle-inequality bound over its terms,
both rounded up), Weyl's inequality gives, for every sorted index j,

    |lambda_j(F_k(c)) - lambda_j(H(c_k))| <= B |c - c_k|,

so an S2 enclosure [mu - r, mu + r] of lambda_j(H(c_k)) widens to the tube [mu - r - B|c - c_k|, mu + r + B|c - c_k|]
over the whole segment; when S3 at c_k certifies the rank j (Corollary 5), the tube is about lambda_j(F_k(c)) with
its rank preserved (Weyl is an inequality per sorted index; equivalently the count below a shifting threshold is
preserved); otherwise it contains an eigenvalue of F_k(c) of a fixed but unidentified index. The neighbouring
certificate at c_{k+1} concerns H(c_{k+1}) = F_k(c_{k+1}) + E_k with ||E_k||_2 <= d_k (the affinity defect, zero
when the coefficients are exactly affine in binary64), so its tube, shifted by d_k, is also a tube for F_k(c) on
the segment, and the two are intersected. S3's lower bound on lambda_{k+1} widens the same way.

`certified_crossing_interval` locates where two tubes (from one scan or two scans, e.g. two symmetry sectors)
are certified apart ('<' or '>'), and brackets any crossing: an interval of c on whose left the relation is
certified one way and on whose right the other way contains a crossing of the two eigenvalue branches (sorted
eigenvalues are continuous in c). Certification between sample points uses the 2B-Lipschitz bound on the
margin, so no point of the interval is missed.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .certificate_v2 import Certificate, _jsonable, canonical_json
from .construct import build_bitwise
from .fp import (U, abs_up, add_up, inf_norm_upper, max_nnz_per_row, modulus_up, mul_up, probe_float_environment,
                 sub_down, umin_term, up, upper_float)
from .outward import text_interval
from .precision import binary64, carries_imaginary_parts, check_values, claimed_reals, summed
from .spec import ModelSpec, Term

__all__ = ["derivative_spec", "affinity_defect", "matrix_affinity_defect", "term_norm_bound", "h1_norm_bound", "certified_sweep",
           "tube_at", "certified_crossing_interval", "format_sweep", "format_crossing_interval"]

SWEEP_SCHEMA = "certify-ed/sweep/1.0"


# ------------------------------------------------------------------------------------------------ the family

def _check_same_structure(a: ModelSpec, b: ModelSpec) -> None:
    if a.n_sites != b.n_sites or a.local.to_dict() != b.local.to_dict() or a.state_order != b.state_order:
        raise ValueError("the spec's sites, local space or encoding change with the coupling: not one family")
    if len(a.terms) != len(b.terms) or any(ta.op != tb.op or [s for _, s in ta.couplings] != [s for _, s in tb.couplings]
                                           for ta, tb in zip(a.terms, b.terms)):
        raise ValueError("the spec's operator strings or bonds change with the coupling: the family is not affine in "
                         "one parameter with a fixed term structure")


def derivative_spec(spec_fn: Callable[[float], ModelSpec], c0: float, c1: float) -> ModelSpec:
    """H1 inferred from the coefficients at two couplings: b_t = (coef_t(c1) - coef_t(c0)) / (c1 - c0) (binary64).
    The result is a declaration; `affinity_defect` measures how far the family deviates from H(c0) + (c - c0) H1
    at every other grid coupling."""
    if not c1 != c0:
        raise ValueError("two distinct couplings are needed to infer the derivative spec")
    a, b = spec_fn(c0), spec_fn(c1)
    _check_same_structure(a, b)
    terms = []
    for ta, tb in zip(a.terms, b.terms):
        cps = [((complex(cb) - complex(ca)) / (c1 - c0), s) for (ca, s), (cb, _) in zip(ta.couplings, tb.couplings)]
        terms.append(Term(ta.op, cps))
    h1 = ModelSpec(a.n_sites, a.local, terms, site_order=a.site_order, state_order=a.state_order,
                   name=(a.name + "_derivative") if a.name else "derivative",
                   parameters={"derived_from": [float(c0), float(c1)]})
    h1.validate()
    return h1


def term_norm_bound(spec: ModelSpec, op: str) -> float:
    """Upper bound on ||o_1 ... o_m||_2 for an operator string on distinct sites: the product over the local letters
    of max(||M||_1, ||M||_inf) >= ||M||_2 (tensor product; Jordan-Wigner signs are unitary), rounded up; no hypothesis
    on the letters (Lemma 4 of docs/proofs/E-04_parameter_intervals.md). The float local matrices differ from the exact
    letters by a relative u per entry; that u and each product's rounding are covered by inf_norm_upper's slack."""
    bnd = 1.0
    for letter in op:
        M = modulus_up(spec.local.matrix(letter))
        bnd *= max(inf_norm_upper(M), inf_norm_upper(M.T))
    return float(up(bnd * (1 + 4 * U)))


def h1_norm_bound(h1: ModelSpec, H1_matrix=None, builder_shift: float = 0.0) -> Tuple[float, str]:
    """B >= ||H1||_2 for the exact spec operator H1: min of the norm bound of the built matrix plus the builder's
    rounding shift (||.||_2 <= max(||.||_1, ||.||_inf), which needs no symmetry of the build; `certify._builder_shift`
    bounds ||H1_built - H1||_2) and the triangle bound sum_t |b_t| ||O_t||_2 over the terms; both are proven upper
    bounds (docs/proofs/E-04_parameter_intervals.md, Bounds (i) and (ii)). Returns (B, which)."""
    tri = 0.0
    for t in h1.terms:
        nb = term_norm_bound(h1, t.op)
        for c, _ in t.couplings:
            tri = float(add_up(tri, up(modulus_up(complex(c)) * nb)))
    if H1_matrix is None:
        return tri, "triangle inequality over the terms"
    row = float(add_up(max(inf_norm_upper(H1_matrix), inf_norm_upper(H1_matrix.T)), builder_shift))
    return (row, "row- and column-sum bound of the built H1 (+ builder shift)") if row <= tri else \
        (tri, "triangle inequality over the terms")


def matrix_affinity_defect(Ha, Hb, dc, H1) -> float:
    """Upper bound on ||H_b - H_a - dc H1||_2 for stored Hermitian matrices (a sector block family): the row-sum
    bound of the computed difference plus the rounding of its three operations per entry, gamma_3 (|H_b| + |H_a| +
    |dc||H1|) entrywise, plus 3 u_min per stored entry of a row for the products that underflow (model (M-U) of
    docs/proofs/int05_underflow.md: the products dc H1 and |dc| |H1| and the scaling by gamma_3 each lose at most u_min
    per real component, sums lose nothing; since review round 17b). dc is the exact spacing c_b - c_a (a Fraction, or
    a float when the spacing is one): the difference is formed with fl(dc) and |dc - fl(dc)| times the row-sum bound
    of |H1| (>= ||H1||_2 for Hermitian H1) is added upward (since review round 17c). The three matrices must be exactly
    Hermitian (ValueError otherwise). Data in a narrower format than binary64 are converted exactly first, before the
    conversion to CSR (precision.py)."""
    from fractions import Fraction
    Ha, Hb, H1 = (sp.csr_matrix(summed(binary64(M if sp.issparse(M) else np.asarray(M), name), name))
                  for M, name in ((Ha, "Ha"), (Hb, "Hb"), (H1, "H1")))
    for M, name in ((Ha, "Ha"), (Hb, "Hb"), (H1, "H1")):
        D = (M - M.conj().T).tocsr()
        D.eliminate_zeros()
        if D.nnz:
            raise ValueError(f"{name} is not exactly Hermitian; pass its Hermitian part (construct.hermitian_part)")
    dcx = Fraction(dc)
    dcf = float(dcx)                                   # fl(dc); the remainder dc - fl(dc) is exact as a Fraction
    err = abs(dcx - Fraction(dcf))
    dc = dcf
    g3 = 3 * U / (1 - 3 * U)
    diff = (Hb - Ha - dc * H1).tocsr()
    rnd = (abs_up(Hb) + abs_up(Ha) + abs(dc) * abs_up(H1)).tocsr() * (g3 * (1 + 4 * U))   # upper moduli (fp.abs_up)
    tot = (abs_up(diff) + rnd).tocsr()
    # the stored entries of a row of H_a, H_b, H1 together (the products that underflow leave no entry in tot): at
    # most w; each carries at most (sqrt 2 (1 + u) + 1 + g3) u_min < 3 u_min of underflow
    pattern = (Ha.astype(bool) + Hb.astype(bool) + H1.astype(bool)).tocsr()
    if pattern.nnz == 0:
        return 0.0
    bound = add_up(up(inf_norm_upper(tot)), umin_term(3 * max_nnz_per_row(pattern)))
    if err:
        bound = add_up(bound, mul_up(upper_float(err)[0], inf_norm_upper(H1)))
    return float(bound)


def affinity_defect(spec_a: ModelSpec, spec_b: ModelSpec, dc, h1: ModelSpec) -> float:
    """Upper bound on ||H(c_b) - H(c_a) - dc H1||_2 from the coefficients: sum_t |e_t| ||O_t||_2 with
    e_t = coef_t(c_b) - coef_t(c_a) - dc b_t computed exactly in rationals (binary64 coefficients are dyadic; dc is the
    exact spacing c_b - c_a, a Fraction, or a float when the spacing is one; since review round 17c),
    |e_t| bounded from above without a square in binary64 (since review round 17b; the square of an |e_t| below about
    2^-537 underflowed and |e_t| came out as 0): |e_t| itself when e_t is real or imaginary, otherwise the rational
    (isqrt(a b 4^t) + 1) / (b 2^t) >= sqrt(a / b) = |e_t| with a / b = |e_t|^2 exactly; that rational is converted
    upward (fp.upper_float), and each product with the term bound and each sum is taken one step up (fp.mul_up,
    fp.add_up). Exactly zero when the coefficients are affine with the exact spacing (coef_t(c_b) - coef_t(c_a) =
    dc b_t exactly, e.g. a field that enters one coefficient linearly on a grid of exact binary64 spacings)."""
    from fractions import Fraction
    _check_same_structure(spec_a, spec_b)
    _check_same_structure(spec_a, h1)
    tot = 0.0
    dcf = Fraction(dc)                                    # the exact spacing
    for ta, tb, th in zip(spec_a.terms, spec_b.terms, h1.terms):
        nb = term_norm_bound(spec_a, ta.op)
        for (ca, _), (cb, _), (bt, _) in zip(ta.couplings, tb.couplings, th.couplings):
            ca, cb, bt = complex(ca), complex(cb), complex(bt)
            # exact: binary64 coefficients and dc are dyadic rationals
            er = Fraction(cb.real) - Fraction(ca.real) - dcf * Fraction(bt.real)
            ei = Fraction(cb.imag) - Fraction(ca.imag) - dcf * Fraction(bt.imag)
            if er == 0 and ei == 0:
                continue
            if er == 0 or ei == 0:
                e_mod = abs(er + ei)                              # |e_t| exactly
            else:
                q = er * er + ei * ei                             # |e_t|^2 exactly, a / b in lowest terms
                a, b = q.numerator, q.denominator
                t = max(0, 64 - (a * b).bit_length() // 2)        # at least 63 bits in the integer square root
                e_mod = Fraction(math.isqrt(a * b * 4 ** t) + 1, b * 2 ** t)
            e_up = upper_float(e_mod)[0]                          # a binary64 number >= |e_t| (inf above the range)
            tot = float(add_up(tot, mul_up(e_up, nb)))
    return float(tot)


# ------------------------------------------------------------------------------------------------ the scan

def _default_solver(H, k: int):
    n = H.shape[0]
    if n <= 3000:
        from ._linalg import eigh            # the 1 x 1 case from its entry (scipy 1.8 to 1.10 refuse it)
        w, Y = eigh(H.toarray() if sp.issparse(H) else np.asarray(H))
        return w[:k], Y[:, :k]
    import scipy.sparse.linalg as spla
    w, Y = spla.eigsh(H, k=k, which="SA", tol=1e-13)
    o = np.argsort(w)
    return w[o], Y[:, o]


def _intervals(cert: Certificate, block: bool = False):
    """Sorted (mu, radius incl. the model shift) of a certificate with S2 CERTIFIED, or None. For a sector claim
    (block=True) the block radii of body["enclosures"] are used (the tube concerns the stored block family), not
    the lifted radii of the arrays."""
    from .crossings import _radii
    if cert.status_of("S2.eigenpairs") != "CERTIFIED":
        return None
    if block:
        encs = cert.body.get("enclosures") or []
        if not encs:
            return None
        mu = np.array([float(e["claimed"]) for e in encs], dtype=float)
        rad = np.array([float(e["radius"]) for e in encs], dtype=float)
    else:
        got = _radii(cert)
        if got is None:
            return None
        mu, rad = got
    o = np.argsort(mu, kind="stable")
    return mu[o], rad[o]


def certified_sweep(spec_fn: Callable[[float], ModelSpec], couplings: Sequence[float], k: int = 1,
                    solver: Optional[Callable] = None, options=None, h1_spec: Optional[ModelSpec] = None,
                    kind: str = "lowest", states_fn: Optional[Callable[[ModelSpec], Any]] = None,
                    sector_fn: Optional[Callable] = None, accuracy_target: Optional[float] = None,
                    save_dir: Optional[str] = None, parameter_name: str = "c") -> Dict[str, Any]:
    """Certify the k lowest eigenpairs at every coupling and assemble the certified tubes between them.

    spec_fn(c) -> ModelSpec (the declared family), couplings an increasing sequence, solver(H, k) -> (w, Y) the
    producer (default: dense eigh below n = 3000, else ARPACK), options the certify.Options for every point,
    h1_spec the derivative spec (inferred from the first two couplings when None), states_fn(spec) -> StateSet to
    work in a U(1) block (H1 must conserve it: zero leak), sector_fn(spec, states) -> V0 a symmetry-sector isometry
    within the block (e.g. `cyclic_isometry(states, translation(spec), j)`): the scan then concerns the stored
    block family H_s(c_k) + (c - c_k) H1_s (the Hermitian parts of V0^H H V0 and V0^H H1 V0 in floating point), with
    ranks in the block, S1 auditing V0 at every grid point and the lift to the full operator certified at the grid
    points only (recorded per point). Returns the scan record (JSON-able; certificates in `record["_certificates"]`, not
    serialised)."""
    from .certify import Claim, Options, certify, _builder_shift
    from .basis import sector_matrix
    from .construct import full_state_set, hermitian_part
    probe = probe_float_environment()
    if not probe["standard_model_hypotheses_hold"]:
        raise RuntimeError("the floating-point environment of this process violates the standard model (failed probes: "
                           + ", ".join(probe["failed"]) + "): no tube is formed")
    cs = [float(c) for c in couplings]
    if len(cs) < 2 or any(b <= a for a, b in zip(cs, cs[1:])):
        raise ValueError("couplings must be an increasing sequence of at least two values")
    opts = options or Options()
    solver = solver or _default_solver
    specs = [spec_fn(c) for c in cs]
    for s_ in specs[1:]:
        _check_same_structure(specs[0], s_)
    h1 = h1_spec if h1_spec is not None else derivative_spec(spec_fn, cs[0], cs[1])
    _check_same_structure(specs[0], h1)
    from .declared import spec_hermitian
    if not spec_hermitian(h1):
        raise ValueError("the derivative operator H1 is not Hermitian (exact test of its terms): H(c) would not be a "
                         "family of Hermitian operators")
    states = states_fn(specs[0]) if states_fn is not None else None
    H1, leak1 = build_bitwise(h1, states, return_leak=True)
    if leak1 > 0:
        raise ValueError("the derivative operator H1 does not conserve the block defined by states_fn (leak "
                         f"{leak1:.2e}); the tube would refer to a truncated operator")
    V0 = sector_fn(specs[0], states) if sector_fn is not None else None
    V_full = None
    if V0 is not None:
        V0 = sp.csr_matrix(summed(binary64(V0, "sector isometry"), "sector isometry"))   # exact; summed
        if states is not None:
            full_idx, _ = full_state_set(specs[0]).index_of(states.states_in_order())
            P = sp.csr_matrix((np.ones(states.size), (full_idx, np.arange(states.size))), shape=(specs[0].dim, states.size))
            V_full = (P @ V0).tocsr()
        else:
            V_full = V0
        # certify() certifies the Hermitian part of a stored block that is Hermitian only up to rounding; the family
        # is built from the Hermitian parts, for which the row-sum bound bounds the spectral norm (E-04, Bound (i))
        H1_s = hermitian_part(sector_matrix(H1, V0))
        B, B_source = float(inf_norm_upper(H1_s)), "row-sum bound of the Hermitian part of the block H1_s = V0^H H1 V0"
    else:
        B, B_source = h1_norm_bound(h1, H1, _builder_shift(h1, states))
    if V0 is None:
        # the exact spacing c_{k+1} - c_k (a dyadic rational), not fl(c_{k+1} - c_k): F_k uses the exact one
        defects = [affinity_defect(specs[i], specs[i + 1], Fraction(cs[i + 1]) - Fraction(cs[i]), h1)
                   for i in range(len(cs) - 1)]
    points: List[Dict[str, Any]] = []
    certs: List[Certificate] = []
    blocks: List[Any] = []
    for i, (c, spec) in enumerate(zip(cs, specs)):
        H, leak = build_bitwise(spec, states, return_leak=True)
        if leak > 0:
            raise ValueError(f"H({c}) does not conserve the block defined by states_fn (leak {leak:.2e})")
        if V0 is not None:
            H = sector_matrix(H, V0)
            blocks.append(hermitian_part(H))
        w, Y = solver(H, k)
        check_values(w, "solver eigenvalues")          # before the conversion (precision.py)
        w_given = np.asarray(w)                        # complex values as given: certify records what it drops
        w = claimed_reals(w)
        Y = np.asarray(Y)
        claim = Claim((w_given if carries_imaginary_parts(w_given) else w)[:k], Y[:, :k], operator=H, kind=kind,
                      states=states if V0 is None else None,
                      sector_isometry=V_full, accuracy_target=accuracy_target,
                      description=f"{spec.name or 'model'} at {parameter_name} = {c!r}")
        cert = certify(claim, spec, opts)
        if save_dir is not None:
            import os
            os.makedirs(save_dir, exist_ok=True)
            cert.save(os.path.join(save_dir, f"point_{i:03d}"))
        certs.append(cert)
        from .crossings import certificate_hash, _hash_source
        # E-04 needs S1 at every grid point: without it the radii refer to the stored operator and not to H(c)
        s1_ok = cert.status_of("S1.model_fidelity") == "CERTIFIED"
        iv = _intervals(cert, block=V0 is not None) if s1_ok else None
        s3 = cert.status_of("S3.completeness")
        s3_ev = (cert.statement("S3.completeness") or {}).get("evidence") or {}
        nlb = s3_ev.get("next_eigenvalue_lower_bound")
        rank_certified = bool(iv is not None and s3 == "CERTIFIED" and kind in ("lowest", "all"))
        pt = {"index": i, parameter_name: c, "hash": certificate_hash(cert), "hash_source": _hash_source(cert),
              "spec_sha256": spec.sha256(), "S1": cert.status_of("S1.model_fidelity"),
              "S2": cert.status_of("S2.eigenpairs"), "S3": s3, "rank_certified": rank_certified,
              "claimed": None if iv is None else [float(x) for x in iv[0]],
              "radius": None if iv is None else [float(x) for x in iv[1]],
              "lower": None if iv is None else [float(x) for x in sub_down(iv[0], iv[1])],
              "upper": None if iv is None else [float(x) for x in add_up(iv[0], iv[1])],
              "next_eigenvalue_lower_bound": None if (nlb is None or not rank_certified) else float(nlb)}
        if V0 is not None:
            s2_ev = (cert.statement("S2.eigenpairs") or {}).get("evidence") or {}
            pt["sector_lift_shift"] = s2_ev.get("sector_lift_shift")
            pt["rank_scope"] = "sector block"
        else:
            pt["rank_scope"] = "full operator" if states is None else f"U(1) block {getattr(states, 'label', '')}"
        points.append(pt)
    if V0 is not None:
        defects = [matrix_affinity_defect(blocks[i], blocks[i + 1], Fraction(cs[i + 1]) - Fraction(cs[i]), H1_s)
                   for i in range(len(cs) - 1)]
    rec = {"schema": SWEEP_SCHEMA, "parameter": parameter_name, "couplings": cs, "k": int(k), "kind": kind,
           "family": (("F_k(c) = H(c_k) + (c - c_k) H1 on each segment [c_k, c_{k+1}]; H1 "
                       + ("declared by the user" if h1_spec is not None else "inferred from the coefficients at the first two couplings"))
                      if V0 is None else
                      ("stored block family F_k(c) = H_s(c_k) + (c - c_k) H1_s on each segment, H_s and H1_s the "
                       "Hermitian parts of V0^H H V0 and V0^H H1 V0 in floating point (construct.hermitian_part; the "
                       "blocks the certificates concern); ranks and tubes refer to the block; the lift to the full "
                       "operator is certified at the grid points only (sector_lift_shift per point)")),
           "h1_spec": h1.to_dict(), "h1_spec_sha256": h1.sha256(), "B": float(B), "B_source": B_source,
           "affinity_defects": [float(d) for d in defects], "exactly_affine": bool(all(d == 0.0 for d in defects)),
           "block": None if states is None else {"label": getattr(states, "label", ""), "dimension": int(states.size)},
           "sector": None if V0 is None else {"dimension": int(V0.shape[1])},
           "points": points,
           "basis": ("Weyl's inequality |lambda_j(A + E) - lambda_j(A)| <= ||E||_2 per sorted index with E = (c - c_k) H1 "
                     "(+ the affinity defect for the neighbouring certificate); ranks from S3 (Corollary 5) where certified; "
                     "docs/proofs/E-04_parameter_intervals.md"),
           "caveats": ["the tubes are about the affine interpolant F_k(c) of the certified grid Hamiltonians; a spec "
                       "built at an intermediate coupling may round its coefficients and then differs from F_k(c) by at "
                       "most the rounding of each coefficient times the term norm (not computed here)",
                       "a point whose S2 is not CERTIFIED contributes no tube; a point whose S3 is not CERTIFIED "
                       "contributes tubes that contain an eigenvalue of unidentified rank"]}
    rec["record_sha256"] = _record_hash(rec)
    rec["_certificates"] = certs
    return rec


def _record_hash(rec: dict) -> str:
    import hashlib
    body = {k: v for k, v in rec.items() if not k.startswith("_") and k != "record_sha256"}
    return hashlib.sha256(canonical_json(_jsonable(body)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ tubes

def _segment(rec: dict, c: float) -> int:
    cs = rec["couplings"]
    if c < cs[0] or c > cs[-1]:
        raise ValueError(f"coupling {c!r} outside the scanned range [{cs[0]!r}, {cs[-1]!r}]")
    k = int(np.searchsorted(cs, c, side="right")) - 1
    return min(max(k, 0), len(cs) - 2)


def tube_at(rec: dict, level: int, c: float) -> Dict[str, Any]:
    """Certified interval for the eigenvalue of sorted index `level` (0 = lowest) of F_k(c) at coupling c
    (intersection of the tubes of the two grid points of the segment when both ranks are certified; the right point's
    tube includes the segment's affinity defect). Without S3 at both points an enclosure holds an eigenvalue of some
    index that may differ between the points, so only one point's tube is used (the left one when it has one) and
    `rank_certified` is False. Raises ValueError when neither grid point has a certified interval."""
    k = _segment(rec, c)
    B = rec["B"]
    d = rec["affinity_defects"][k]
    lo, hi = -math.inf, math.inf
    ranked = True
    used = []
    sides = [(side, pt) for side, pt in (("left", rec["points"][k]), ("right", rec["points"][k + 1]))
             if pt["lower"] is not None and level < len(pt["lower"])]
    if len(sides) == 2 and not (sides[0][1]["rank_certified"] and sides[1][1]["rank_certified"]):
        sides = sides[:1]                      # E-04, Proposition 1: unranked enclosures may concern different indices
    for side, pt in sides:
        dist = abs(c - pt[rec["parameter"]])
        widen = up(B * dist)
        if side == "right":
            widen = float(add_up(widen, d))
        lo_s = float(sub_down(pt["lower"][level], widen))
        hi_s = float(add_up(pt["upper"][level], widen))
        lo, hi = max(lo, lo_s), min(hi, hi_s)
        ranked = ranked and pt["rank_certified"]
        used.append(side)
    if not used:
        raise ValueError(f"no certified interval for level {level} on segment {k}")
    if lo > hi:
        raise ValueError(f"empty intersection of tubes at c = {c!r} for level {level}: the inputs are inconsistent "
                         "(an affinity defect or a certificate is wrong)")
    return {"interval": [lo, hi], "level": int(level), rec["parameter"]: float(c), "segment": k, "from": used,
            "rank_certified": bool(ranked)}


def next_level_lower_bound_at(rec: dict, c: float) -> Optional[float]:
    """Lower bound on lambda_{k+1}(F_k(c)) from S3's bounds at the segment's grid points (None if neither has one)."""
    k = _segment(rec, c)
    best = None
    for side, pt in (("left", rec["points"][k]), ("right", rec["points"][k + 1])):
        L = pt.get("next_eigenvalue_lower_bound")
        if L is None:
            continue
        widen = up(rec["B"] * abs(c - pt[rec["parameter"]]))
        if side == "right":
            widen = float(add_up(widen, rec["affinity_defects"][k]))
        v = float(sub_down(L, widen))
        best = v if best is None else max(best, v)
    return best


# ------------------------------------------------------------------------------------------------ crossings

def _end_defect(rec: dict, c_end: float) -> float:
    """The affinity defect d_k of the segment of rec that ends at c_end when c_end is an interior grid point, else 0."""
    cps = rec["couplings"]
    for k in range(1, len(cps) - 1):
        if cps[k] == c_end:
            return float(rec["affinity_defects"][k - 1])
    return 0.0


def _end_unranked(rec: dict, c_end: float) -> bool:
    """True when c_end is an interior grid point of rec without S3 at both neighbouring points: the tube there may hold
    an eigenvalue of another index than the tube of the segment that ends there (tube_at), so Lemma 3' does not apply
    to a sample interval that ends there."""
    cps, pts = rec["couplings"], rec["points"]
    return any(cps[k] == c_end and not (pts[k - 1]["rank_certified"] and pts[k]["rank_certified"])
               for k in range(1, len(cps) - 1))


def _unranked_points(rec: dict, x0: float, x1: float) -> List[float]:
    """Grid points of the segments of rec that meet [x0, x1] whose ranks S3 does not certify."""
    cps, pts = rec["couplings"], rec["points"]
    out = set()
    for k in range(len(cps) - 1):
        if cps[k] <= x1 and cps[k + 1] >= x0:
            out.update(float(cps[q]) for q in (k, k + 1) if not pts[q]["rank_certified"])
    return sorted(out)


def certified_crossing_interval(rec_a: dict, level_a: int, rec_b: Optional[dict] = None, level_b: Optional[int] = None,
                                samples_per_segment: int = 200) -> Dict[str, Any]:
    """Where the tube of level_a (scan rec_a) and the tube of level_b (scan rec_b, default rec_a) are certified apart.

    The margin m_<(c) = upper_a(c) - lower_b(c) is 2B-Lipschitz (B = max of the two scans' B); on a sample interval
    [c_i, c_{i+1}] of width D the relation a < b holds throughout when max(m_<(c_i), m_<(c_{i+1})) + B D + d_a + d_b < 0
    (docs/proofs/E-04_parameter_intervals.md, Lemma 3'; d_a, d_b the affinity defects of the segments of the two scans
    that end at c_{i+1}, added only when one of them is positive, i.e. when c_{i+1} is an interior grid point of a
    scan with a defect there), and likewise for '>'. An interval that ends at an interior grid point of a scan without
    certified ranks at both neighbouring points is 'not separated'. Returns the maximal runs where '<' or '>' is
    certified (each with the rank flags of the two tubes: a relation from a tube without certified ranks concerns the
    eigenvalue of uncertified index that the tube holds, Proposition 1), the remaining 'not separated' runs, and
    `crossing_intervals`: not-separated runs with '<' certified on one side and '>' on the other, given only when S3
    certifies the ranks at every grid point of both scans that the run and its two flanking runs use. Each contains a
    crossing of the branches of one segment family, or one of its `defect_points` (grid points with a positive
    affinity defect in either scan), where the two levels lie within the recorded defect sum. Such runs whose ranks
    are not certified are listed in `crossings_withheld` with the reason, and the statement says so.
    """
    rec_b = rec_a if rec_b is None else rec_b
    level_b = level_a if level_b is None else level_b
    pa, pb = rec_a["parameter"], rec_b["parameter"]
    lo_c = max(rec_a["couplings"][0], rec_b["couplings"][0])
    hi_c = min(rec_a["couplings"][-1], rec_b["couplings"][-1])
    if not lo_c < hi_c:
        raise ValueError("the two scans do not overlap in coupling")
    grid = sorted({float(x) for x in rec_a["couplings"] + rec_b["couplings"] if lo_c <= x <= hi_c} | {lo_c, hi_c})
    cs: List[float] = []
    for a, b in zip(grid, grid[1:]):
        cs += [float(x) for x in np.linspace(a, b, samples_per_segment + 1)[:-1]]
    cs.append(float(grid[-1]))
    B = max(float(rec_a["B"]), float(rec_b["B"]))
    m_lt, m_gt, rk_a, rk_b = [], [], [], []
    for c in cs:
        ta = tube_at(rec_a, level_a, c)
        tb = tube_at(rec_b, level_b, c)
        m_lt.append(float(np.nextafter(ta["interval"][1] - tb["interval"][0], np.inf)))   # upper_a - lower_b, up
        m_gt.append(float(np.nextafter(tb["interval"][1] - ta["interval"][0], np.inf)))   # upper_b - lower_a, up
        rk_a.append(bool(ta["rank_certified"]))
        rk_b.append(bool(tb["rank_certified"]))
    # At an interior grid point c_{k+1} of a scan, tube_at switches from the segment-k family F_k to F_{k+1}, whose
    # value at c_{k+1} is H(c_{k+1}); the margin of the segment-k branches at that end is therefore only known up to
    # the segment's affinity defect d_k (|lambda_j(F_k(c_{k+1})) - lambda_j(H(c_{k+1}))| <= d_k, Weyl). The sample
    # interval ending there gets d_k of every scan with a grid point there added to its slack (independent
    # re-derivation 2026-10-30, docs/proofs/VERDICTS.md, E-04: without it a crossing of the segment-k branches
    # inside the last sample interval before a grid point with d_k > 0 was certified away).
    labels, flags = [], []
    for i in range(len(cs) - 1):
        flags.append((rk_a[i] and rk_a[i + 1], rk_b[i] and rk_b[i + 1]))
        if _end_unranked(rec_a, cs[i + 1]) or _end_unranked(rec_b, cs[i + 1]):
            labels.append("not separated")
            continue
        D = float(np.nextafter(cs[i + 1] - cs[i], np.inf))
        slack = float(up(B * D))
        da, db = _end_defect(rec_a, cs[i + 1]), _end_defect(rec_b, cs[i + 1])
        if da > 0 or db > 0:
            slack = float(add_up(slack, add_up(da, db)))
        if max(m_lt[i], m_lt[i + 1]) + slack < 0:
            labels.append("<")
        elif max(m_gt[i], m_gt[i + 1]) + slack < 0:
            labels.append(">")
        else:
            labels.append("not separated")
    runs, keys = [], []
    for i, lab in enumerate(labels):
        key = (lab, None if lab == "not separated" else flags[i])
        if runs and keys[-1] == key:
            runs[-1]["interval"][1] = cs[i + 1]
        else:
            runs.append({"relation": lab, "interval": [cs[i], cs[i + 1]]})
            if lab != "not separated":
                runs[-1]["rank_certified"] = {"a": bool(flags[i][0]), "b": bool(flags[i][1])}
            keys.append(key)
    crossings, withheld = [], []
    for j, r in enumerate(runs):
        if r["relation"] == "not separated" and 0 < j < len(runs) - 1:
            left, right = runs[j - 1]["relation"], runs[j + 1]["relation"]
            if {left, right} == {"<", ">"}:
                a_, b_ = r["interval"]
                x0, x1 = runs[j - 1]["interval"][0], runs[j + 1]["interval"][1]
                ua, ub = _unranked_points(rec_a, x0, x1), _unranked_points(rec_b, x0, x1)
                if ua or ub:
                    # Proposition 1: without S3 a tube may hold an eigenvalue of another index at each grid point, so
                    # a change of the relation need not be a crossing of level_a and level_b
                    withheld.append({"interval": list(r["interval"]), "from": left, "to": right,
                                     "reason": "ranks not certified at the grid points " + "; ".join(
                                         f"{pa if s == 'A' else pb} = {g!r} of scan {s}"
                                         for s, gs in (("A", ua), ("B", ub)) for g in gs) +
                                     ", which the run and its two flanking runs use"})
                    continue
                # at a grid point with a positive affinity defect the branches jump (to the next segment family), and
                # the relation may change there without a crossing; the two levels of H(c_g) then lie within the
                # defect sum (E-04, Lemma 3' and the crossing remark), recorded with the interval
                jumps = []
                for g in grid:
                    if a_ <= g <= b_:
                        da, db = _end_defect(rec_a, g), _end_defect(rec_b, g)
                        if da > 0 or db > 0:
                            jumps.append({"coupling": g, "defect_sum": float(add_up(da, db))})
                crossings.append({"interval": list(r["interval"]), "from": left, "to": right, "defect_points": jumps})
    ranked = all(p["rank_certified"] for p in rec_a["points"] if p["lower"] is not None) and \
        all(p["rank_certified"] for p in rec_b["points"] if p["lower"] is not None)
    out = {"schema": "certify-ed/sweep-crossing/1.0", "level_a": int(level_a), "level_b": int(level_b),
           "scan_a": rec_a.get("record_sha256"), "scan_b": rec_b.get("record_sha256"), "same_scan": rec_b is rec_a,
           "range": [lo_c, hi_c], "samples_per_segment": int(samples_per_segment), "B": B,
           "runs": runs, "crossing_intervals": crossings, "crossings_withheld": withheld,
           "ranks_certified": bool(ranked),
           "statement": _crossing_statement(runs, crossings, withheld, level_a, level_b,
                                            pa if pa == pb else f"{pa}/{pb}"),
           "basis": ("interval comparison of the certified tubes; between sample points the 2B-Lipschitz bound on the "
                     "margin and the affinity defects at grid points certify the relation on the whole sample interval "
                     "(Lemma 3' of docs/proofs/E-04_parameter_intervals.md); a relation from a tube without certified "
                     "ranks concerns the eigenvalue of uncertified index that the tube holds (Proposition 1); a "
                     "not-separated run flanked by opposite certified relations, with ranks certified by S3 at every "
                     "grid point of both scans that the run and its flanking runs use, contains a crossing of the "
                     "branches of one segment family (continuity of the sorted eigenvalues in c) or one of its "
                     "defect_points, where the two levels of H(c_g) lie within the recorded defect sum; without those "
                     "ranks no crossing interval is given (crossings_withheld)")}
    return out


def _crossing_statement(runs, crossings, withheld, la, lb, pname) -> str:
    parts = []
    for r in runs:
        a, b = r["interval"]
        if r["relation"] == "not separated":
            parts.append(f"not separated for {pname} in [{a!r}, {b!r}]")
            continue
        rk = r.get("rank_certified", {"a": True, "b": True})
        sa = f"lambda_{la}(A)" if rk["a"] else f"the eigenvalue of A in the tube of position {la} (rank not certified)"
        sb = f"lambda_{lb}(B)" if rk["b"] else f"the eigenvalue of B in the tube of position {lb} (rank not certified)"
        parts.append(f"{sa} {r['relation']} {sb} for {pname} in [{a!r}, {b!r}]")
    if crossings:
        parts.append("crossing interval(s): " + ", ".join(
            f"[{c['interval'][0]!r}, {c['interval'][1]!r}]" + "".join(
                f" (or the two levels within {d['defect_sum']!r} at the grid point {pname} = {d['coupling']!r})"
                for d in c.get("defect_points", [])) for c in crossings))
    for w in withheld:
        parts.append(f"no crossing interval for [{w['interval'][0]!r}, {w['interval'][1]!r}]: {w['reason']}")
    if not crossings and not withheld:
        parts.append("no certified crossing")
    return "; ".join(parts)


# ------------------------------------------------------------------------------------------------ text

def format_sweep(rec: dict, n_eval: int = 5) -> str:
    p = rec["parameter"]
    lines = [f"certified sweep over {p} in [{rec['couplings'][0]!r}, {rec['couplings'][-1]!r}] ({len(rec['couplings'])} points, "
             f"k = {rec['k']}, kind {rec['kind']}); B = {rec['B']:.6g} ({rec['B_source']}); "
             f"affinity defects max {max(rec['affinity_defects']):.3g}" + (" (exactly affine)" if rec["exactly_affine"] else "")]
    for pt in rec["points"]:
        if pt["lower"] is None:
            lines.append(f"  {p} = {pt[p]!r}: S2 {pt['S2']} (no certified intervals); hash {pt['hash'][:16]}")
            continue
        ivs = ", ".join(f"{text_interval(lo, hi, 12)}" for lo, hi in zip(pt["lower"], pt["upper"]))
        lines.append(f"  {p} = {pt[p]!r}: {ivs}; S3 {pt['S3']}" + (" (ranks certified)" if pt["rank_certified"] else "")
                     + f"; hash {pt['hash'][:16]}")
    cs = rec["couplings"]
    for c in np.linspace(cs[0], cs[-1], n_eval):
        try:
            tubes = [tube_at(rec, j, float(c))["interval"] for j in range(rec["k"])]
            lines.append(f"  tube at {p} = {float(c):.6g}: " + ", ".join(f"{text_interval(a, b, 10)}" for a, b in tubes))
        except ValueError as e:
            lines.append(f"  tube at {p} = {float(c):.6g}: {e}")
    return "\n".join(lines)


def format_crossing_interval(rec: dict) -> str:
    return rec["statement"]
