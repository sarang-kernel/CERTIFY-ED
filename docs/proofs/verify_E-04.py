"""Computational verification of docs/proofs/E-04_parameter_intervals.md (certify_ed.sweep).

Parts:
  A  Weyl per sorted index: |lambda_j(H0 + c H1) - lambda_j(H0)| <= |c| B with B the exact ||H1||_2 and with the
     row-sum bound of a rational H1 (exact rationals), eigenvalues at 50 mpmath digits
  B  counts below a shifting threshold: #{lambda(c) < s - B|c|} <= #{lambda(0) < s} <= #{lambda(c) <= s + B|c|}
  C  Lemma 3 (sampling criterion): on exact two-grid-point tubes (intersections with a kink inside the segment),
     max(m_i, m_{i+1}) + B D < 0 implies m(c) < 0 on the whole sample interval (m evaluated at 1001 points including
     both ends); adversarial: the kink at the midpoint with the criterion holding by a relative 1e-9, and failing
  D  term norm bound: ||o_1 ... o_m||_2 (exact, mpmath) <= product of the local infinity norms, all local spaces
  E  end to end: TFIM N = 4 and XXZ N = 6 (S^z = 0 block) scans; the tubes contain the dense eigenvalues at 100
     random intermediate couplings each (binary64 LAPACK eigenvalues with a 1e-12 allowance)
  F  negative controls: a wrong B (B/20) produces violations or inconsistent tubes; a wrong declared H1 is
     reported through the affinity defect (exactly_affine False)
  G  (2026-12-08, rank flags per grid point since review round 17) Lemma 3', the crossing remark and Proposition 1 on
     scans of diagonal families with exact eigenvalues, affinity defects at the grid points and ranks at all, some or
     no points; negative controls: the criterion without the defects, without the rule for unranked grid points, with
     that rule at the grid point only or at the point before only, crossings without the rank condition, tubes
     intersected without ranks
  H  (2026-12-08) Bound (i) for a built H1 that is not exactly Hermitian; negative control: the row sums alone
  I  (2026-12-08; since review round 17 without the hypothesis on the letters) Lemma 4: the term bound against the
     exact norm of every letter of six local spaces, of [[1, 0], [1, 0]] and of random letters
  J  (since review round 17b) the affinity defects of tiny coefficient residues and of subnormal stored blocks against
     the exact norms; negative controls: the evaluation before round 17b, which squared e_t in binary64 and had no
     additive term for the blocks
  K  (since review round 17c) the spacing at the call site of certified_sweep: the defects of the exact spacing and
     the tubes against the exact eigenvalues of F_k(c) on grids whose spacings are not binary64 numbers; negative
     control: the defect of fl(c_(k+1) - c_k)

Run:  python docs/proofs/verify_E-04.py [seed]
"""
from __future__ import annotations

import os
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np
import scipy.linalg as la

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import certify_ed as ce  # noqa: E402
from certify_ed import sweep  # noqa: E402
from certify_ed.localops import LocalSpace  # noqa: E402

mp.mp.dps = 50
MARGIN = mp.mpf(10) ** -40
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261030
rng = np.random.default_rng(SEED)


def to_mp(F):
    F = np.asarray(F)
    M = mp.matrix(F.shape[0], F.shape[1])
    for i in range(F.shape[0]):
        for j in range(F.shape[1]):
            v = F[i, j]
            M[i, j] = mp.mpc(float(np.real(v)), float(np.imag(v))) if np.iscomplexobj(F) else mp.mpf(float(v))
    return M


def eigs(M):
    cplx = any(isinstance(M[i, j], mp.mpc) and M[i, j].imag != 0 for i in range(M.rows) for j in range(M.cols))
    if cplx:
        return sorted(mp.eigh(M, eigvals_only=True))
    R = mp.matrix(M.rows, M.cols)
    for i in range(M.rows):
        for j in range(M.cols):
            R[i, j] = mp.re(M[i, j])
    return sorted(mp.eigsy(R, eigvals_only=True))


def herm(n, cplx, scale=1.0):
    A = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    A = (A + A.conj().T) / 2 * scale
    return A


# ---------------------------------------------------------------------------------------------- A, B: Weyl and counts
def part_AB(n_random=80):
    cases = viol = 0
    ccases = cviol = 0
    adversarial = 0

    def check(H0, H1, c, label=None):
        nonlocal cases, viol, ccases, cviol
        H0m, H1m = to_mp(H0), to_mp(H1)
        e0, ec = eigs(H0m), eigs(H0m + c * H1m)
        B_exact = max(abs(x) for x in eigs(H1m))
        # row-sum bound in exact rationals (H1 entries are binary64)
        rows = [sum(abs(Fraction(float(np.real(H1[i, j])))) + abs(Fraction(float(np.imag(H1[i, j])))) for j in range(H1.shape[1]))
                for i in range(H1.shape[0])]
        B_row = mp.mpf(max(rows).numerator) / max(rows).denominator          # >= ||H1||_1 >= ||H1||_2 (Hermitian: ||.||_inf)
        cases += 1
        dev = max(abs(a - b) for a, b in zip(e0, ec))
        if dev > abs(c) * B_exact + MARGIN or dev > abs(c) * B_row + MARGIN:
            viol += 1
            print("  VIOLATION A", label, mp.nstr(dev, 12), mp.nstr(abs(c) * B_exact, 12))
        # counts below a shifting threshold
        for _ in range(3):
            s = mp.mpf(float(rng.uniform(float(min(e0)) - 1, float(max(e0)) + 1)))
            n_mid = sum(1 for x in e0 if x < s)
            n_lo = sum(1 for x in ec if x < s - abs(c) * B_exact)
            n_hi = sum(1 for x in ec if x <= s + abs(c) * B_exact)
            ccases += 1
            if not (n_lo <= n_mid <= n_hi):
                cviol += 1
                print("  VIOLATION B", label, n_lo, n_mid, n_hi)

    for _ in range(n_random):
        n = int(rng.integers(2, 9))
        cplx = bool(rng.integers(0, 2))
        check(herm(n, cplx), herm(n, cplx, 10.0 ** rng.uniform(-3, 3)), float(rng.uniform(-5, 5)))
    # adversarial: H1 = I (equality in Weyl), rank-one H1, degenerate H0, a coupling where eigenvalues of H0 + c H1
    # cross (sorted labels swap), huge c
    n = 5
    check(herm(n, False), np.eye(n), 2.5, "H1 = I")
    v = rng.standard_normal((n, 1))
    check(herm(n, False), v @ v.T, -1.3, "rank one")
    check(np.diag([1.0, 1.0, 1.0, 2.0, 2.0]), herm(n, True), 0.7, "degenerate H0")
    H0 = np.diag([0.0, 1.0])
    H1 = np.array([[1.0, 0.0], [0.0, -1.0]])
    for c in (0.4, 0.5, 0.6, 50.0):
        check(H0, H1, c, f"crossing c={c}")
    adversarial += 7
    print(f"A  Weyl per sorted index: {cases} cases ({cases - adversarial} random + {adversarial} adversarial), {viol} violations")
    print(f"B  counts below a shifting threshold: {ccases} cases, {cviol} violations")
    return cases + ccases, viol + cviol


# ---------------------------------------------------------------------------------------------- C: sampling criterion
def part_C(n_random=300):
    """Tubes from two grid points cL < cR (as tube_at forms them: intersection of the two one-sided tubes, so the
    ends have a kink inside the segment); the criterion is evaluated on sample intervals [c_i, c_{i+1}] and, where it
    holds, m(c) < 0 is checked at 1001 points of the sample interval (both ends included)."""
    cases = viol = 0
    adversarial = 0
    checked = 0

    def tube(lo, hi, B, cL, cR, c):
        """Intersection of the tubes of the two grid points: lo = (lo_L, lo_R), hi = (hi_L, hi_R)."""
        return (max(lo[0] - B * abs(c - cL), lo[1] - B * abs(c - cR)), min(hi[0] + B * abs(c - cL), hi[1] + B * abs(c - cR)))

    def check(ta, tb, B, cL, cR, c_i, c_ip1, label=None):
        nonlocal cases, viol, checked

        def m(c):
            return tube(*ta, B, cL, cR, c)[1] - tube(*tb, B, cL, cR, c)[0]

        D = c_ip1 - c_i
        crit = max(m(c_i), m(c_ip1)) + B * D < 0
        cases += 1
        if crit:
            checked += 1
            for t in np.linspace(c_i, c_ip1, 1001):
                if m(float(t)) >= 0:
                    viol += 1
                    print("  VIOLATION C", label)
                    break
        return crit

    for _ in range(n_random):
        B = 10.0 ** rng.uniform(-2, 1)
        cL, cR = 0.0, 10.0 ** rng.uniform(-2, 0.5)
        # grid-point enclosures of a and b (a below b at both grid points in most draws)
        loA = rng.uniform(-3, 3, size=2)
        hiA = loA + rng.uniform(0, 0.3, size=2)
        loB = hiA + rng.uniform(-0.5, 2.0, size=2)
        hiB = loB + rng.uniform(0, 0.3, size=2)
        # a sample interval inside the segment (random width, may contain the kink of the intersected tubes)
        c_i = rng.uniform(cL, cR)
        c_ip1 = min(cR, c_i + rng.uniform(0, cR - cL))
        if c_ip1 <= c_i:
            continue
        check(((loA[0], loA[1]), (hiA[0], hiA[1])), ((loB[0], loB[1]), (hiB[0], hiB[1])), B, cL, cR, c_i, c_ip1)
    # adversarial: (i) the sample interval is the whole segment, so the kink of both tubes (at the midpoint for equal
    # enclosures) lies inside; the margin at the ends is m0 = -(gap) and the criterion holds iff gap > B (cR - cL):
    # take gap = B D (1 + 1e-9), the criterion holds by a relative 1e-9 and m at the kink equals -gap + B D < 0 by 1e-9 B D;
    # (ii) the same with gap = B D (1 - 1e-9): the criterion must then fail (no check runs; counted separately)
    held = failed = 0
    for _ in range(50):
        B = 10.0 ** rng.uniform(-1, 1)
        D = 10.0 ** rng.uniform(-2, 0)
        gap = B * D * (1 + 1e-9)
        ta = ((0.0, 0.0), (0.0, 0.0))
        tb = ((gap, gap), (gap, gap))
        held += int(check(ta, tb, B, 0.0, D, 0.0, D, "kink, near-equality"))
        adversarial += 1
        gap2 = B * D * (1 - 1e-9)
        failed += int(not check(ta, ((gap2, gap2), (gap2, gap2)), B, 0.0, D, 0.0, D, "kink, criterion fails"))
        adversarial += 1
    print(f"C  Lemma 3 (sampling criterion): {cases} cases ({cases - adversarial} random + {adversarial} adversarial), criterion held in "
          f"{checked} of them (each checked at 1001 points), {viol} violations; near-equality kink cases: criterion held {held}/50 "
          f"(expected 50), failed as expected {failed}/50 (expected 50)")
    return cases, viol + (50 - held) + (50 - failed)


# ---------------------------------------------------------------------------------------------- D: term norm bound
def part_D():
    cases = viol = 0
    spaces = [LocalSpace.spin_space("1/2", "spin"), LocalSpace.spin_space("1/2", "pauli"), LocalSpace.spin_space("1", "spin"),
              LocalSpace.spin_space("3/2", "spin"), LocalSpace.fermion_space(), LocalSpace.boson_space(3)]
    for loc in spaces:
        letters = [x for x in loc.letters if x != "I"]
        for m_ in (1, 2, 3):
            for _ in range(6):
                op = "".join(rng.choice(letters, size=m_))
                spec = ce.ModelSpec(m_, loc, [ce.spec.Term(op, [(1.0, tuple(range(m_)))])])
                M = np.eye(1, dtype=complex)
                for letter in op:
                    M = np.kron(M, loc.matrix(letter))
                exact = max(mp.svd_c(to_mp(M), compute_uv=False))
                bound = sweep.term_norm_bound(spec, op)
                cases += 1
                if exact > bound + MARGIN:
                    viol += 1
                    print("  VIOLATION D", loc.kind, op, mp.nstr(exact, 12), bound)
    print(f"D  term norm bound (all local spaces, strings of 1-3 letters): {cases} cases, {viol} violations")
    return cases, viol


# ---------------------------------------------------------------------------------------------- E, F: end to end
def part_EF():
    FAST = ce.Options(eigenspaces="none", degeneracy=False)
    cases = viol = 0
    spec_fn = lambda h: ce.tfim_chain(4, J=1.0, h=h)  # noqa: E731
    rec = sweep.certified_sweep(spec_fn, [0.3, 0.8, 1.3], k=2, options=FAST, parameter_name="h")
    for c in rng.uniform(0.3, 1.3, 100):
        w = la.eigvalsh(ce.build_bitwise(spec_fn(float(c))).toarray())
        for j in range(2):
            lo, hi = sweep.tube_at(rec, j, float(c))["interval"]
            cases += 1
            if not (lo - 1e-12 <= w[j] <= hi + 1e-12):
                viol += 1
    xxz = lambda D: ce.heisenberg_chain(6, Delta=D)  # noqa: E731
    stf = lambda spec: ce.magnetization_state_set(spec, 0)  # noqa: E731
    rec2 = sweep.certified_sweep(xxz, [0.5, 1.0, 2.0], k=1, options=FAST, states_fn=stf, parameter_name="Delta")
    for c in rng.uniform(0.5, 2.0, 100):
        w = la.eigvalsh(ce.build_bitwise(xxz(float(c)), stf(xxz(float(c)))).toarray())
        lo, hi = sweep.tube_at(rec2, 0, float(c))["interval"]
        cases += 1
        if not (lo - 1e-12 <= w[0] <= hi + 1e-12):
            viol += 1
    print(f"E  end to end (TFIM N=4 k=2, XXZ N=6 S^z=0 k=1; exactly affine: {rec['exactly_affine']}, {rec2['exactly_affine']}): "
          f"{cases} tube evaluations at random couplings, {viol} violations")
    # F: wrong B
    bad = dict(rec)
    bad["B"] = rec["B"] / 20
    detected = 0
    for c in rng.uniform(0.35, 0.75, 50):
        w = la.eigvalsh(ce.build_bitwise(spec_fn(float(c))).toarray())
        try:
            lo, hi = sweep.tube_at(bad, 0, float(c))["interval"]
        except ValueError:
            detected += 1
            continue
        detected += int(not (lo <= w[0] <= hi))
    base = spec_fn(0.3)
    h1_zero = ce.ModelSpec(base.n_sites, base.local, [ce.spec.Term(t.op, [(0.0, s) for _, s in t.couplings]) for t in base.terms])
    rec3 = sweep.certified_sweep(spec_fn, [0.3, 0.8], k=1, options=FAST, h1_spec=h1_zero, parameter_name="h")
    print(f"F  negative controls: wrong B (B/20): {detected} of 50 random couplings violated or inconsistent (expected > 0); "
          f"wrong declared H1 = 0: exactly_affine = {rec3['exactly_affine']}, affinity defect = {rec3['affinity_defects'][0]:.4g} "
          f"(||H(0.8) - H(0.3)||_2 = 2)")
    return cases, viol, detected, rec3["exactly_affine"]


# ------------------------------------------------------------------------- G, H, I: the completion of 2026-12-08
def _variant(func, old, new):
    """func with one source line replaced (a negative control), compiled in the module's namespace."""
    import inspect
    src_ = inspect.getsource(func)
    assert src_.count(old) == 1, old
    ns_ = dict(vars(sweep))
    exec(compile(src_.replace(old, new), "<variant>", "exec"), ns_)
    return ns_[func.__name__]


def _scan_from(cs, h0, S, E, drop, ranked):
    """A scan of diagonal families with exact eigenvalues: H(c_0) = diag(h0), F_k(c) = H(c_k) + (c - c_k) diag(S[k]),
    H(c_{k+1}) = F_k(c_{k+1}) + diag(E[k]) (affinity defect max |E[k]|). `ranked` is one flag for every point or one
    flag per point; a point without ranks may omit its lowest eigenvalues (a 'subset' claim), so its enclosure at
    position p holds the eigenvalue of index p + drop[k]."""
    m, n = len(cs), len(h0)
    flags = list(ranked) if isinstance(ranked, (list, tuple)) else [ranked] * m
    S = [[Fraction(x) for x in s] for s in S]
    E = [[Fraction(x) for x in e] for e in E]
    h = [[Fraction(x) for x in h0]]
    for k in range(m - 1):
        dc = Fraction(cs[k + 1]) - Fraction(cs[k])
        h.append([h[k][j] + dc * S[k][j] + E[k][j] for j in range(n)])
    Bx = max(abs(x) for s in S for x in s)
    B = float(Bx)
    B = B if Fraction(B) >= Bx else float(np.nextafter(B, np.inf))
    defects = []
    for e in E:
        dx = max(abs(x) for x in e)
        d = float(dx)
        defects.append(d if Fraction(d) >= dx else float(np.nextafter(d, np.inf)))
    pts = []
    for k in range(m):
        vals = sorted(h[k])[drop[k]:]
        lo = [float(np.nextafter(float(v - Fraction(1, 2 ** 30)), -np.inf)) for v in vals]
        hi = [float(np.nextafter(float(v + Fraction(1, 2 ** 30)), np.inf)) for v in vals]
        pts.append({"index": k, "c": float(cs[k]), "lower": lo, "upper": hi, "rank_certified": bool(flags[k]),
                    "next_eigenvalue_lower_bound": None})
    rec = {"parameter": "c", "couplings": [float(c) for c in cs], "B": B, "affinity_defects": defects, "points": pts,
           "record_sha256": None}

    def branch(seg, i, c):                     # lambda_i(F_seg(c)), exact
        cf = Fraction(c)
        return sorted(h[seg][j] + (cf - Fraction(cs[seg])) * S[seg][j] for j in range(n))[i]
    return rec, branch, list(drop)


def _diag_scan(cs, n, flags, jump):
    m = len(cs)
    S = [[float(x) for x in rng.uniform(-1, 1, n)] for _ in range(m - 1)]
    E = [[float(x) for x in (rng.uniform(-jump, jump, n) if jump else np.zeros(n))] for _ in range(m - 1)]
    h0 = [float(x) for x in rng.uniform(-1, 1, n)]
    drop = [0 if flags[k] else int(rng.integers(0, 2)) for k in range(m)]
    return _scan_from(cs, h0, S, E, drop, list(flags))


def _families(rec, c):
    """Segments whose family is defined at c (two at an interior grid point: the one ending there and the next)."""
    cs = rec["couplings"]
    k = sweep._segment(rec, c)
    out = [k]
    if c == cs[k] and 0 < k:
        out = [k - 1, k]
    return out


def _crossing_with(**replaced):
    """certified_crossing_interval compiled in a namespace where the named module-level helpers are replaced."""
    import inspect
    ns_ = dict(vars(sweep))
    ns_.update(replaced)
    exec(compile(inspect.getsource(sweep.certified_crossing_interval), "<variant>", "exec"), ns_)
    return ns_["certified_crossing_interval"]


def part_G(n_cases=150):
    """Lemma 3', the crossing remark and Proposition 1 on scans of diagonal families with exact eigenvalues, affinity
    defects at the grid points and rank flags drawn per grid point (all, none or some points ranked). A relation is
    checked against the eigenvalue that the tube holds; a crossing interval must be given only when every grid point of
    both scans that the run and its flanks use is ranked, and must then contain a sign change of one segment family or
    a recorded defect point; a not-separated run between opposite relations is either a crossing or withheld. Negative
    controls: the criterion without the defects, without the rule for unranked grid points, with that rule testing only
    the grid point itself or only the point before it (edits of sweep._end_unranked), crossings given without the rank
    condition, and tubes intersected without ranks."""
    no_defect = _variant(sweep.certified_crossing_interval,
                         "slack = float(add_up(slack, add_up(da, db)))", "slack = slack")
    no_rule = _variant(sweep.certified_crossing_interval,
                       "if _end_unranked(rec_a, cs[i + 1]) or _end_unranked(rec_b, cs[i + 1]):", "if False:")
    rule_here = _crossing_with(_end_unranked=_variant(
        sweep._end_unranked, 'not (pts[k - 1]["rank_certified"] and pts[k]["rank_certified"])',
        'not pts[k]["rank_certified"]'))
    rule_before = _crossing_with(_end_unranked=_variant(
        sweep._end_unranked, 'not (pts[k - 1]["rank_certified"] and pts[k]["rank_certified"])',
        'not pts[k - 1]["rank_certified"]'))
    no_rank_rule = _variant(sweep.certified_crossing_interval, "if ua or ub:", "if False:")
    any_tube = _variant(sweep.tube_at, "sides = sides[:1]", "pass")
    cases = viol = 0
    nc = {"defect slack omitted": 0, "unranked rule omitted": 0, "unranked rule at the grid point only": 0,
          "unranked rule at the point before only": 0, "crossings without the rank condition": 0,
          "unranked tubes intersected": 0}
    explained_by_jump = withheld = 0

    def idx(rec, drop, seg, level):
        pt = rec["points"][seg]
        return level + drop[seg] if pt["lower"] is not None else None

    def check_runs(x, ra, la, rb, lb):
        bad = 0
        for r in x["runs"]:
            if r["relation"] == "not separated":
                continue
            a_, b_ = r["interval"]
            grid = [g for g in sorted(set(ra[0]["couplings"]) | set(rb[0]["couplings"])) if a_ <= g <= b_]
            for c in sorted(set([float(v) for v in np.linspace(a_, b_, 41)]) | set(grid)):
                # a run certifies the family that starts at its left end and the one that ends at its right end
                fa, fb = _families(ra[0], c), _families(rb[0], c)
                if c == a_:
                    fa, fb = fa[-1:], fb[-1:]
                elif c == b_:
                    fa, fb = fa[:1], fb[:1]
                for sa in fa:
                    for sb in fb:
                        ia, ib = idx(ra[0], ra[2], sa, la), idx(rb[0], rb[2], sb, lb)
                        mu = ra[1](sa, ia, c) - rb[1](sb, ib, c)
                        if (r["relation"] == "<" and not mu < 0) or (r["relation"] == ">" and not mu > 0):
                            bad += 1
        return bad

    def check_crossings(x, ra, la, rb, lb, quiet=False):
        """Each crossing interval: every grid point used by it and its flanks ranked, and a sign change of one segment
        family or a recorded defect point inside; each not-separated run between opposite relations is a crossing or
        withheld. Returns (violations, explained by a defect point, withheld)."""
        bad = jumps = 0
        ca, cb = ra[0]["couplings"], rb[0]["couplings"]
        runs = x["runs"]
        cands = [(j, r) for j, r in enumerate(runs) if r["relation"] == "not separated" and 0 < j < len(runs) - 1
                 and {runs[j - 1]["relation"], runs[j + 1]["relation"]} == {"<", ">"}]
        given = {tuple(cr["interval"]) for cr in x["crossing_intervals"]}
        held = {tuple(w["interval"]) for w in x.get("crossings_withheld", [])}
        bad += int(len(cands) != len(given) + len(held) or not given.isdisjoint(held))
        for j, r in cands:
            x0, x1 = runs[j - 1]["interval"][0], runs[j + 1]["interval"][1]
            used_ranked = all(rec["points"][q]["rank_certified"] for rec in (ra[0], rb[0])
                              for k in range(len(rec["couplings"]) - 1)
                              if rec["couplings"][k] <= x1 and rec["couplings"][k + 1] >= x0 for q in (k, k + 1))
            if tuple(r["interval"]) in given and not used_ranked:
                bad += 1
                if not quiet:
                    print("   crossing given without certified ranks", r["interval"])
        for cr in x["crossing_intervals"]:
            a_, b_ = cr["interval"]
            P = [a_] + [g for g in sorted(set(ca) | set(cb)) if a_ < g < b_] + [b_]

            def mu_side(c, side):
                fa, fb = _families(ra[0], c), _families(rb[0], c)
                sa, sb = (fa[0], fb[0]) if side == "-" else (fa[-1], fb[-1])
                return ra[1](sa, la, c) - rb[1](sb, lb, c)
            ok = False
            for j in range(len(P) - 1):
                if mu_side(P[j], "+") * mu_side(P[j + 1], "-") <= 0:
                    ok = True
            for p in P:
                m1, m2 = mu_side(p, "-"), mu_side(p, "+")
                if m1 * m2 <= 0 and m1 != m2:
                    rec_d = [d for d in cr["defect_points"] if d["coupling"] == p]
                    if rec_d and abs(m2) <= Fraction(rec_d[0]["defect_sum"]):
                        ok = True
                        jumps += 1
            bad += int(not ok)
            if not ok and not quiet:
                print("   crossing not explained", cr, "grids", ca, cb)
        return bad, jumps, len(held)

    def detect(variant, ra, la, rb, lb):
        try:
            y = variant(ra[0], la, rb[0], lb, samples_per_segment=12 if len(ra[0]["couplings"]) > 3 else 1)
        except ValueError:
            return 0
        return int(check_runs(y, ra, la, rb, lb) + check_crossings(y, ra, la, rb, lb, quiet=True)[0] > 0)

    for case in range(n_cases):
        n = int(rng.integers(2, 5))
        jump = float(rng.choice([0.0, 0.05, 0.3]))
        ca = [0.0] + sorted(float(x) for x in rng.uniform(0.2, 3.8, int(rng.integers(1, 4)))) + [4.0]
        cb = [0.0] + sorted(float(x) for x in rng.uniform(0.2, 3.8, int(rng.integers(0, 3)))) + [4.0]
        flags = []
        for m in (len(ca), len(cb)):
            mode = rng.choice(["all", "none", "some"], p=[0.5, 0.2, 0.3])
            flags.append([mode == "all" or (mode == "some" and bool(rng.random() < 0.6)) for _ in range(m)])
        ra, rb = _diag_scan(ca, n, flags[0], jump), _diag_scan(cb, n, flags[1], jump)
        la, lb = int(rng.integers(0, n - 1)), int(rng.integers(0, n - 1))
        cases += 1
        try:
            x = sweep.certified_crossing_interval(ra[0], la, rb[0], lb, samples_per_segment=12)
        except ValueError as ex:
            viol += 1
            print("  VIOLATION G (exception)", case, ex)
            continue
        v_runs = check_runs(x, ra, la, rb, lb)
        v_cross, jmp, held = check_crossings(x, ra, la, rb, lb)
        explained_by_jump += jmp
        withheld += held
        v = v_runs + v_cross
        # tubes: every tube contains the branch of the point it was taken from
        for c in rng.uniform(0.0, 4.0, 10):
            for (rec, br, drop), lev in ((ra, la), (rb, lb)):
                t = sweep.tube_at(rec, lev, float(c))
                seg = t["segment"] + (0 if t["from"][0] == "left" else 1)
                val = br(t["segment"], lev + drop[seg], float(c))
                v += int(not (Fraction(t["interval"][0]) <= val <= Fraction(t["interval"][1])))
                try:
                    t2 = any_tube(rec, lev, float(c))
                    inside = Fraction(t2["interval"][0]) <= val <= Fraction(t2["interval"][1])
                    nc["unranked tubes intersected"] += int(not inside)
                except ValueError:
                    nc["unranked tubes intersected"] += 1
        viol += int(v > 0)
        if v:
            print("  VIOLATION G", case, v, "runs:", v_runs, "crossings:", v_cross, "ranks:", flags, "jump:", jump,
                  "levels:", la, lb)
        # negative controls
        for key, variant in (("defect slack omitted", no_defect), ("unranked rule omitted", no_rule),
                             ("unranked rule at the grid point only", rule_here),
                             ("unranked rule at the point before only", rule_before),
                             ("crossings without the rank condition", no_rank_rule)):
            nc[key] += detect(variant, ra, la, rb, lb)
    # adversarial: (1) a branch that rises to the end of its segment while the next grid Hamiltonian jumps down by the
    # defect (the criterion without the defect certifies '<' wrongly); (2) a point without ranks whose enclosure holds
    # a lower eigenvalue than the branch of the segment ending there (the criterion without the rule certifies '<');
    # (3) ranks at c = t and 2t only: the tube of [0, t] holds lambda_1, which rises through lambda_0(B) at 0.75 t, and
    # a rule that tests only the grid point itself certifies '<' on [0, t] from the margin of lambda_0 at t (input x1 of
    # review round 17 adapted to relations about the eigenvalue in the tube); (4) input x2 of review round 17 (a rule
    # that tests only the point before the grid point certifies a wrong relation on [0, t]); (5) the input of review
    # round 17 (C F33-1): diag(0, 0.3) without ranks, its enclosures holding 0 at c = 0 and 0.3 later, against 0.15,
    # where no eigenvalue crosses (crossings given without the rank condition are detected there)
    for t in (1.0, 0.5, 2.0, 0.375, 3.0, 0.125, 8.0, 0.75, 1.5, 6.0):
        for kind in ("defect", "unranked", "x1", "x2", "c33"):
            if kind == "defect":
                ra = _scan_from([0.0, t, 2 * t], [0.0], [[1.0], [0.0]], [[-2.0 * t], [0.0]], [0, 0, 0], True)
                rb = _scan_from([0.0, 2 * t], [1.5 * t], [[-1.0]], [[0.0]], [0, 0], True)
                checks = [("defect slack omitted", no_defect)]
            elif kind == "unranked":
                ra = _scan_from([0.0, t, 2 * t], [-1.1 * t, 0.0], [[0.1, 0.1], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]],
                                [1, 0, 0], False)
                rb = _scan_from([0.0, 2 * t], [0.15 * t], [[-0.1]], [[0.0]], [0, 0], True)
                checks = [("unranked rule omitted", no_rule)]
            elif kind == "x1":
                ra = _scan_from([0.0, t, 2 * t], [-10.0 * t, -1.5 * t], [[0.0, 1.0], [0.0, 0.0]],
                                [[0.0, 0.0], [0.0, 0.0]], [1, 0, 0], [False, True, True])
                rb = _scan_from([0.0, 2 * t], [0.0], [[-1.0]], [[0.0]], [0, 0], True)
                checks = [("unranked rule at the grid point only", rule_here)]
            elif kind == "x2":
                ra = _scan_from([0.0, t, 2 * t], [0.6 * t, 100.0 * t], [[-1.0, 0.0], [-1.0, 0.0]],
                                [[0.0, 0.0], [0.0, 0.0]], [0, 1, 1], [True, False, False])
                rb = _scan_from([0.0, t, 2 * t], [-1.0 * t], [[1.0], [1.0]], [[0.0], [0.0]], [0, 0, 0], True)
                checks = [("unranked rule at the point before only", rule_before)]
            else:
                ra = _scan_from([0.0, t, 2 * t], [0.0, 0.3 * t], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]],
                                [0, 1, 1], False)
                ra[0]["B"] = 1e-9 * t
                rb = _scan_from([0.0, 2 * t], [0.15 * t], [[0.0]], [[0.0]], [0, 0], True)
                checks = [("crossings without the rank condition", no_rank_rule)]
            cases += 1
            x = sweep.certified_crossing_interval(ra[0], 0, rb[0], 0, samples_per_segment=1 if kind != "c33" else 20)
            v_cross, _, held = check_crossings(x, ra, 0, rb, 0)
            withheld += held
            v = check_runs(x, ra, 0, rb, 0) + v_cross
            if kind in ("x1", "x2"):
                v += int(not (x["runs"][0]["relation"] == "not separated" and x["runs"][0]["interval"] == [0.0, t]))
            if kind == "c33":
                v += int(x["crossing_intervals"] != [] or len(x["crossings_withheld"]) != 1)
            viol += int(v > 0)
            if v:
                print("  VIOLATION G (adversarial)", kind, t, v)
            for key, variant in checks:
                y = variant(ra[0], 0, rb[0], 0, samples_per_segment=1 if kind != "c33" else 20)
                nc[key] += int(check_runs(y, ra, 0, rb, 0) + check_crossings(y, ra, 0, rb, 0, quiet=True)[0] > 0)
        # (6) the order changes only through the jump at the grid point t (defect 0.35 t >= the jump 0.3 t): the
        # crossing interval must name that grid point; (7) exactly affine ranked scans crossing at the grid point t:
        # one crossing interval without defect points
        ra = _scan_from([0.0, t, 2 * t], [0.0], [[0.0], [0.0]], [[0.3 * t], [0.0]], [0, 0, 0], True)
        ra[0]["affinity_defects"][0] = 0.35 * t
        rb = _scan_from([0.0, 2 * t], [0.15 * t], [[0.0]], [[0.0]], [0, 0], True)
        x = sweep.certified_crossing_interval(ra[0], 0, rb[0], 0, samples_per_segment=4)
        cases += 1
        named = [d["coupling"] for cr in x["crossing_intervals"] for d in cr["defect_points"]]
        ok = len(x["crossing_intervals"]) == 1 and named == [t] and check_runs(x, ra, 0, rb, 0) == 0
        explained_by_jump += int(ok)
        if not ok:
            viol += 1
            print("  VIOLATION G (jump crossing)", t, x["crossing_intervals"])
        ra = _scan_from([0.0, t, 2 * t], [0.0], [[0.15], [0.15]], [[0.0], [0.0]], [0, 0, 0], True)
        rb = _scan_from([0.0, 2 * t], [0.15 * t], [[0.0]], [[0.0]], [0, 0], True)
        x = sweep.certified_crossing_interval(ra[0], 0, rb[0], 0, samples_per_segment=20)
        cases += 1
        v_cross = check_crossings(x, ra, 0, rb, 0)[0]
        ok = (len(x["crossing_intervals"]) == 1 and x["crossing_intervals"][0]["defect_points"] == [] and v_cross == 0
              and check_runs(x, ra, 0, rb, 0) == 0)
        if not ok:
            viol += 1
            print("  VIOLATION G (affine crossing at a grid point)", t, x["crossing_intervals"])
    print(f"G  Lemma 3', crossings across grid points with defects, tubes and crossings with ranks at some points: "
          f"{cases} cases, {viol} violations ({explained_by_jump} sign changes explained by a recorded defect point; "
          f"{withheld} crossings withheld for want of ranks); negative controls: "
          + ", ".join(f"{k} detected in {v} cases" for k, v in nc.items()) + " (each expected > 0)")
    if not all(nc.values()):
        viol += 1
        print("  NEGATIVE CONTROL NOT DETECTED")
    return cases, viol


def part_H(n_cases=60):
    """Bound (i) for a built H1 that is not exactly Hermitian: B >= ||A||_2 (50 digits) for random and column-heavy A;
    negative control: the row sums alone."""
    from certify_ed.fp import inf_norm_upper
    big = ce.heisenberg_chain(4, J=1e6)                       # a triangle bound that loses to the matrix route
    cases = viol = det = 0
    for case in range(n_cases):
        n = int(rng.integers(2, 13))
        A = herm(n, bool(case % 2))
        if case % 3 == 0:                                      # column-heavy: ||A||_1 > ||A||_inf
            A = np.zeros((n, n), dtype=complex if case % 2 else float)
            A[1:, 0] = rng.uniform(0.5, 1.0, n - 1)
        else:                                                  # rounding-level asymmetry
            A = A + 1e-13 * rng.standard_normal((n, n))
        Bv, which = sweep.h1_norm_bound(big, A, 0.0)
        exact = max(mp.svd_c(to_mp(A), compute_uv=False))
        cases += 1
        if exact > Bv + MARGIN:
            viol += 1
            print("  VIOLATION H", case, mp.nstr(exact, 12), Bv)
        det += int(exact > inf_norm_upper(A) + MARGIN)
    print(f"H  Bound (i) for a build that is not Hermitian: {cases} cases, {viol} violations; negative control "
          f"(row sums alone) below ||A||_2 in {det} cases (expected > 0)")
    if not det:
        viol += 1
    return cases, viol


def part_I():
    """Lemma 4 without a hypothesis on the letters (since review round 17, A F33-4): for every letter of six local
    spaces, for [[1, 0], [1, 0]] and for random complex letters of size 2 to 4, term_norm_bound of the one-letter
    string is at least the exact ||o||_2 (singular values at 50 mpmath digits). Negative control: the row sums alone,
    the bound before review round 17, fall below ||o||_2 on [[1, 0], [1, 0]]."""
    from types import SimpleNamespace
    spaces = [LocalSpace.spin_space("1/2", "spin"), LocalSpace.spin_space("1/2", "pauli"),
              LocalSpace.spin_space("1", "spin"), LocalSpace.spin_space("3/2", "spin"), LocalSpace.fermion_space(),
              LocalSpace.boson_space(3)]
    mats = [np.asarray(loc.matrix(letter)) for loc in spaces for letter in loc.letters]
    o = np.array([[1.0, 0.0], [1.0, 0.0]])
    mats.append(o)
    for _ in range(20):
        m = int(rng.integers(2, 5))
        mats.append(rng.uniform(-1, 1, (m, m)) + 1j * rng.uniform(-1, 1, (m, m)) * float(rng.random() < 0.5))
    cases = viol = 0
    for M in mats:
        spec = SimpleNamespace(local=SimpleNamespace(matrix=lambda letter, M=M: M))
        bnd = sweep.term_norm_bound(spec, "x")
        exact = max(mp.svd_c(mp.matrix(M.tolist()), compute_uv=False)) if np.iscomplexobj(M) else \
            max(mp.svd_r(mp.matrix(M.tolist()), compute_uv=False))
        cases += 1
        if not mp.mpf(bnd) >= exact:
            viol += 1
            print("  VIOLATION I", M.tolist(), bnd, exact)
    nc = float(np.linalg.norm(o, 2)) > float(np.abs(o).sum(axis=1).max())
    print(f"I  Lemma 4 without a hypothesis on the letters: {cases} letters (33 of six local spaces, [[1, 0], [1, 0]], "
          f"20 random), {viol} violations; negative control: the row sums alone fall below ||o||_2 on "
          f"[[1, 0], [1, 0]]: {nc} (expected True)")
    return cases, viol + int(not nc)


def part_J(n_cases=200):
    """(since review round 17b, reviewers A F17b-A-5 and C F38-C-7) the affinity defects for coefficient residues and
    stored blocks of any magnitude. Spec route: one-site letters x and z of the spin-1/2 space, random coefficients
    with exponents between -1070 and 0 (real and complex), d >= |e_t| ||O_t||_2 exactly (||O_t||_2 is exact for
    these letters). Matrix route: random Hermitian 2 x 2 to 4 x 4 blocks with entries between 2^-1074 and 2^-1000,
    d >= ||H_b - H_a - dc H1||_2 (the difference formed exactly, 50 digits). Negative controls: the evaluation before
    round 17b (the square of e_t converted to binary64; the block bound without its additive term) falls below."""
    from fractions import Fraction
    import scipy.sparse as sp
    from certify_ed.fp import U, abs_up, inf_norm_upper, up
    base = ce.tfim_chain(3, J=1.0, h=1.0)
    loc = base.local

    def one(c, op):
        return ce.ModelSpec(1, loc, [ce.spec.Term(op, [(c, (0,))])])

    def rnd_coef(cplx):
        mag = lambda: float(rng.uniform(0.5, 1.0)) * 2.0 ** int(rng.integers(-1070, 1))  # noqa: E731
        re = mag() * (1 if rng.random() < 0.5 else -1)
        return complex(re, mag()) if cplx else re

    cases = viol = det = elig = 0
    for case in range(n_cases):
        op = "x" if case % 2 else "z"
        M = np.asarray(loc.matrix(op), dtype=complex)
        onorm = float(np.abs(M).max())                          # these letters are signed permutations times a scalar
        assert abs(np.linalg.norm(M, 2) - onorm) == 0.0
        cplx = case % 4 == 3
        ca, cb, bt = rnd_coef(cplx), rnd_coef(cplx), rnd_coef(cplx)
        dc = float(rng.choice([1.0, 0.5, 0.3, float(rng.uniform(0.1, 2.0))]))
        d = sweep.affinity_defect(one(ca, op), one(cb, op), dc, one(bt, op))
        ca, cb, bt = complex(ca), complex(cb), complex(bt)
        er = Fraction(cb.real) - Fraction(ca.real) - Fraction(dc) * Fraction(bt.real)
        ei = Fraction(cb.imag) - Fraction(ca.imag) - Fraction(dc) * Fraction(bt.imag)
        need = (er * er + ei * ei) * Fraction(onorm) ** 2
        cases += 1
        if Fraction(d) ** 2 < need:
            viol += 1
            print("  VIOLATION J (spec)", case, op, ca, cb, bt, dc, d)
        if need > 0 and need < Fraction(2) ** -1074:              # |e_t| ||O|| below about 2^-537
            elig += 1
            old = up(np.sqrt(float(er * er + ei * ei)) * (1 + 4 * U))
            nb = sweep.term_norm_bound(one(1.0, op), op)
            det += int(Fraction(float(up(old * nb))) ** 2 < need)
    mcases = mviol = mdet = 0
    for case in range(n_cases // 4):
        n = int(rng.integers(2, 5))
        blocks = []
        for _ in range(3):
            A = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    if rng.random() < 0.7:
                        A[i, j] = A[j, i] = float(rng.uniform(-1, 1)) * 2.0 ** int(rng.integers(-1074, -1000))
            blocks.append(A)
        Ha, Hb, H1 = blocks
        dc = float(rng.uniform(0.1, 2.0))
        if case % 2 == 0:                     # adversarial: H_b = H_a and dc H1 below half the least subnormal
            Hb = Ha.copy()
            H1 = np.where(H1 != 0, np.sign(H1) * 2.0 ** -1074, 0.0)
            dc = float(rng.choice([0.25, 0.3, 0.45]))
        d = sweep.matrix_affinity_defect(sp.csr_matrix(Ha), sp.csr_matrix(Hb), dc, sp.csr_matrix(H1))
        D = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                D[i, j] = mp.mpf(Fraction(Hb[i, j]) - Fraction(Ha[i, j]) - Fraction(dc) * Fraction(H1[i, j]))
        exact = max(abs(x) for x in mp.eig(D)[0])
        mcases += 1
        if not mp.mpf(d) >= exact:
            mviol += 1
            print("  VIOLATION J (matrix)", case, d, mp.nstr(exact, 12))
        diff = sp.csr_matrix(Hb) - sp.csr_matrix(Ha) - dc * sp.csr_matrix(H1)
        g3 = 3 * U / (1 - 3 * U)
        rnd_ = ((abs_up(sp.csr_matrix(Hb)) + abs_up(sp.csr_matrix(Ha)) + abs(dc) * abs_up(sp.csr_matrix(H1)))
                * (g3 * (1 + 4 * U)))
        old_m = float(up(inf_norm_upper((abs_up(diff.tocsr()) + rnd_).tocsr())))
        mdet += int(mp.mpf(old_m) < exact)
    print(f"J  affinity defects of any magnitude: {cases} spec cases, {viol} violations; {mcases} block cases, {mviol} "
          f"violations; negative controls: the square converted to binary64 (before round 17b) below |e_t| ||O_t|| in "
          f"{det} of {elig} cases with |e_t| ||O_t|| < 2^-537, the block bound without its additive term below the "
          f"exact norm in {mdet} of {mcases} block cases (each expected > 0)")
    return cases + mcases, viol + mviol + int(det == 0) + int(mdet == 0)


def part_K():
    """Since review round 17c (reviewer A): the call site in certified_sweep. On families H(c) = (c - 1) S^z_0 + 1e-3
    S^z_1 whose grid spacings are not binary64 numbers, the defect is that of the exact spacing and the tubes contain
    the eigenvalues of F_k(c) = H(c_k) + (c - c_k) H1 (exact rationals) at the grid points and at their binary64
    neighbours; negative control: the defect of fl(c_{k+1} - c_k), which the code used before, is 0 there."""
    import math
    from certify_ed.localops import LocalSpace
    from certify_ed.spec import ModelSpec
    loc = LocalSpace.spin_space("1/2")

    def fam(c):
        return ModelSpec.from_static(2, loc, [["z", [[c - 1.0, 0], [1e-3, 1]]]])
    cases = viol = det = elig = 0
    for cs in ([-0.1, 1.0], [0.3, 0.8, 1.3], [-0.7, 0.1, 0.9], [0.1, 0.2, 0.3, 0.4]):
        rec = sweep.certified_sweep(fam, cs, k=2)
        h1 = ModelSpec.from_dict(rec["h1_spec"])
        b = [Fraction(complex(cp[0]).real) for cp in h1.terms[0].couplings]
        for i in range(len(cs) - 1):
            dcx = Fraction(cs[i + 1]) - Fraction(cs[i])
            a0 = [Fraction(complex(cp[0]).real) for cp in fam(cs[i]).terms[0].couplings]
            a1 = [Fraction(complex(cp[0]).real) for cp in fam(cs[i + 1]).terms[0].couplings]
            e = [a1[t] - a0[t] - dcx * b[t] for t in range(2)]
            need = sum(abs(x) for x in e) / 2                     # ||S^z||_2 = 1/2, distinct sites
            cases += 1
            if not Fraction(rec["affinity_defects"][i]) >= need:
                viol += 1
                print("  VIOLATION K (defect)", cs, i, rec["affinity_defects"][i], float(need))
            if need > 0 and float(cs[i + 1] - cs[i]) == float(dcx) and Fraction(cs[i + 1] - cs[i]) != dcx:
                elig += 1
                old = sweep.affinity_defect(fam(cs[i]), fam(cs[i + 1]), cs[i + 1] - cs[i], h1)
                det += int(Fraction(old) < need)
            for c in (cs[i], cs[i + 1], float(np.nextafter(cs[i + 1], -np.inf)), float(np.nextafter(cs[i], np.inf))):
                coef = [a0[t] + (Fraction(c) - Fraction(cs[i])) * b[t] for t in range(2)]
                lam = sorted((s0 * coef[0] + s1 * coef[1]) / 2 for s0 in (1, -1) for s1 in (1, -1))
                for level in range(2):
                    try:
                        lo, hi = sweep.tube_at(rec, level, c)["interval"]
                    except ValueError as exc:
                        if "empty intersection" not in str(exc):
                            continue
                        lo, hi = math.inf, -math.inf
                    cases += 1
                    if not Fraction(lo) <= lam[level] <= Fraction(hi):
                        viol += 1
                        print("  VIOLATION K (tube)", cs, i, c, level, lo, hi, float(lam[level]))
    print(f"K  the spacing at the call site of certified_sweep: {cases} checks (defects and tubes), {viol} violations; "
          f"negative control: the defect of fl(c_(k+1) - c_k) below the exact defect in {det} of {elig} segments whose "
          f"spacing is not a binary64 number (expected > 0)")
    return cases, viol + int(det == 0)


if __name__ == "__main__":
    print(f"verify_E-04: seed {SEED}, mpmath dps {mp.mp.dps}")
    tot_c = tot_v = 0
    for part in (part_AB, part_C, part_D, part_G, part_H, part_I, part_J, part_K):
        c, v = part()
        tot_c += c
        tot_v += v
    c, v, det, aff = part_EF()
    tot_c += c
    tot_v += v
    print(f"TOTAL: {tot_c} cases, {tot_v} violations; negative controls: wrong B detected at {det}/50 points, wrong H1 flagged: {not aff}")
