# Independent re-derivation: E-04 (certified parameter intervals / eigenvalue tubes)

Not a human check. Written from sections 1 and 3 of `docs/proofs/E-04_parameter_intervals.md` only (section 2 read
afterwards; the comparison is at the end). Notation as there: grid c₀ < … < c_m, F_k(c) = H(c_k) + (c − c_k)H1 on [c_k,
c_{k+1}], d_k ≥ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂, B ≥ ‖H1‖₂, λ_j(·) the j-th smallest eigenvalue. Classical facts: Weyl's
inequality |λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for Hermitian A, E (Horn & Johnson, Cor. 4.3.15); the singular values of a
Kronecker product are the products of the singular values; ρ(A) ≤ ‖A‖ for every induced norm.

## Proofs

**Proposition 1.** F_k(c) − H(c_k) = (c − c_k)H1 is Hermitian with ‖·‖₂ ≤ |c − c_k|‖H1‖₂ ≤ B|c − c_k|; Weyl gives the
first inequality. F_k(c) − H(c_{k+1}) = (c − c_{k+1})H1 + (F_k(c_{k+1}) − H(c_{k+1})) has norm ≤ B|c − c_{k+1}| + d_k;
Weyl gives the second. If λ_j(H(c_k)) ∈ [l_j, u_j] and λ_j(H(c_{k+1})) ∈ [l′_j, u′_j], both inequalities hold for the
same index j, so λ_j(F_k(c)) lies in each of the two widened intervals, hence in their intersection. Without S3
the enclosure contains λ_i(H(c_k)) for some i (Theorem 1); the first inequality with that i gives the tube
containment for λ_i(F_k(c)); the right-hand tube can only be intersected with it when it refers to the same i,
which is what rank certification at both points supplies (the code intersects whenever both points have an
interval; with uncertified ranks the intersection is a statement about "an eigenvalue" only if the two
enclosures refer to the same index — see the remark on `rank_certified` below). ∎

**Proposition 2.** Let A, C be Hermitian with ‖A − C‖₂ ≤ ε, so λ_j(C) ≤ λ_j(A) + ε and λ_j(A) ≤ λ_j(C) + ε for all j
(Weyl). If λ_j(A) < σ − ε then λ_j(C) < σ: #{λ(A) < σ − ε} ≤ #{λ(C) < σ}. If λ_j(C) < σ then λ_j(A) < σ + ε:
#{λ(C) < σ} ≤ #{λ(A) ≤ σ + ε}. Apply with C = H(c_k), A = F_k(c), ε = B|c − c_k|. The gap line: λ_{k+1}(H(c_k)) ≥ L
and Weyl give λ_{k+1}(F_k(c)) ≥ L − B|c − c_k| (and via the right point ≥ L′ − B|c − c_{k+1}| − d_k). ∎

**Lemma 3.** The ends of a tube on a fixed segment are max/min of finitely many functions const ± B|c − c_k|, each
B-Lipschitz, and max/min preserve the Lipschitz constant; so α⁺, β⁻ are B-Lipschitz on the segment and m = α⁺ − β⁻ is
2B-Lipschitz there. For c ∈ [c_i, c_{i+1}] the nearer sample point c* is at distance ≤ D/2, so
m(c) ≤ m(c*) + 2B·D/2 ≤ max(m(c_i), m(c_{i+1})) + BD < 0. ∎
*The hypothesis matters.* The tube function implemented by `tube_at` is B-Lipschitz on each open segment but
jumps at interior grid points: at c = c_{k+1} it evaluates the tube of segment k + 1 (whose value there is the
certificate interval of H(c_{k+1}), intersected with the widened next one), not the limit of the segment-k tube
(which refers to F_k(c_{k+1}) and carries d_k). For the eigenvalue branches themselves: g(c) := λ_a(F^a_k(c)) −
λ_b(F^b_{k′}(c)) is (B_a + B_b) ≤ 2B-Lipschitz on the closed segment, g(c_i) ≤ m(c_i) (the sample c_i lies in the
segment, including its left grid point, where `_segment` picks this segment), and at a right end that is an
interior grid point of scan a, λ_a(F^a_k(c_{k+1})) ≤ λ_a(H^a(c_{k+1})) + d^a_k ≤ α⁺(c_{k+1}) + d^a_k (Weyl with
‖F_k(c_{k+1}) − H(c_{k+1})‖₂ ≤ d_k; the right-segment tube at its left grid point contains λ_a(H^a(c_{k+1})) by
Proposition 1 with c = c_{k+1}); likewise λ_b ≥ β⁻ − d^b. Hence the sufficient criterion for "a < b on the whole
sample interval" is

    max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0,

with d^a (d^b) the affinity defect of the segment of scan a (b) ending at c_{i+1} when c_{i+1} is an interior grid
point of that scan, and 0 otherwise. Without the defect terms the criterion is wrong whenever d > 0: counterexample
with scalar families (B = 1, D = 1/200): scan a with F₀(c) = −1.9951 + c on [0, 1] and H_a(1) = −1.0951 (d₀ = 0.1),
scan b with H_b(c) = −c (d = 0). The segment-0 branches cross at c* = 0.99755 ∈ (0.995, 1), yet m(0.995) = −0.0051
and the grid-point margin from the right tube is −0.0951, so max + BD = −0.0001 < 0 and the relation "<" was
certified on [0.995, 1] (the current code certified "<" on [0, 1.045]). The defect terms are only zero for exactly
affine families (the common case), so the error is of size ≤ d^a + d^b, typically 0 or ~10⁻¹⁶·‖H‖ — but a
certified relation is a certified relation. **Fixed (looser):** `certified_crossing_interval` now adds d^a + d^b to
the slack of a sample interval ending at an interior grid point; negative-control test
`test_crossing_criterion_accounts_for_the_affinity_defect_at_interior_grid_points` in
`tests/test_independent_check.py` (fails on the previous code: the run '<' [0, 1.045]; passes now: '<' [0, 0.995],
not separated [0.995, 1]).
*Remark on crossings across a grid point.* "A crossing lies in every not-separated run flanked by opposite
relations" uses continuity of the branches; the piecewise family F_k is continuous within segments and jumps by at
most d_k in norm at grid points, so a run that contains a grid point with d_k > 0 may hold a jump of the model
rather than a crossing of the continuous family H(c) (about which E-04 makes no statement between grid points).

**Lemma 4.** For o₁ ⊗ … ⊗ o_m (on distinct sites; the embedding and any Jordan–Wigner sign string are unitary
factors or diagonal ±1 matrices, which do not increase ‖·‖₂), ‖O‖₂ = Π‖o_i‖₂. The second inequality
‖o‖₂ ≤ ‖|o|‖_∞ is **not** true for arbitrary matrices (o = [[1, 0], [1, 0]]: ‖o‖₂ = √2 > 1 = ‖o‖_∞); it holds for
every letter of the three local spaces because each letter matrix is either Hermitian (I, x, y, z; fermion n, z;
boson n: ‖o‖₂ = ρ(o) ≤ ‖o‖_∞) or monomial — at most one nonzero per row and per column (spin ±, fermion ±, boson
±): then oᴴo is diagonal with the squared entries, so ‖o‖₂ = max|o_ij| = ‖|o|‖_∞. Checked for all letters of
spin S = 1/2 … 7/2 (three conventions), fermions (both JW strings) and bosons n_max ≤ 10. The code's factor (1 + 4u)
covers the rounding of the float letter matrices (the √ amplitudes) relative to the exact letters. ∎

**Bounds used for B.** (i) ‖H1‖₂ ≤ ‖H1‖_∞ for the exact (Hermitian) H1, and ‖H1‖_∞ ≤ ‖H1_built‖_∞ + ‖H1 − H1_built‖_∞;
the builder-shift analysis gives |H1_built − H1| ≤ γ_W |H1|_abs entrywise, and for a Hermitian spec the multiset of
terms is closed under Hermitian conjugation (the letter strings are linearly independent, and the adjoint of a
string is a string), so |H1|_abs is symmetric and ‖γ_W|H1|_abs‖_∞ = γ_W √(‖|H1|_abs‖₁‖|H1|_abs‖_∞) ≤ the builder shift.
So row-sum + shift is an upper bound even when H1_built is not exactly Hermitian (which `h1_norm_bound` does not
check; the alternative route ‖H1_built‖₂ ≤ ‖H1_built‖_∞ would need Hermiticity of the built matrix). (ii) The
triangle bound Σ|b_t|‖O_t‖₂ with Lemma 4 is immediate. The minimum of two upper bounds is an upper bound. ∎

## Code (current `certify_ed/sweep.py`)

* `term_norm_bound` 75–83 (product of `inf_norm_upper(|o|)`, (1 + 4u), `up`); `h1_norm_bound` 86–98 (`add_up`/`up`
  in the triangle sum; row-sum + builder shift with `add_up`; min). `affinity_defect` 112–133: e_t exact in
  Fractions, |e_t| with two roundings covered by (1 + 4u) and `up`, Σ with `add_up`; `matrix_affinity_defect`
  101–109 for the stored block family (γ₃ entrywise rounding of the three operations, (1 + 4u), `up`).
* `certified_sweep` 172–289: B at 217 (sector: row-sum of the stored H1_s) / 219 (row-sum of the built H1 + builder
  shift, or the triangle bound); defects at 221 / 266; per point the S2 enclosures with the model shift
  (`_intervals`, 150–169, block radii for sector claims), `lower`/`upper` outward (255–256); `rank_certified`
  requires S2 CERTIFIED, S3 CERTIFIED and kind lowest/all (249); `next_eigenvalue_lower_bound` only when ranked.
* Proposition 1: `tube_at` 308–336: `widen = up(B·dist)` (322), `add_up(widen, d)` for the right point (324),
  `sub_down`/`add_up` of the outward ends (325–326), intersection by max/min, ValueError on an empty intersection.
  Proposition 2: `next_level_lower_bound_at` 339–352, the same widening, `sub_down`.
* Lemma 3: `certified_crossing_interval` 357–430 (after the fix): sample grid = union of both scans' grid points
  with `samples_per_segment` subdivisions (so no sample interval straddles a grid point of either scan), margins
  rounded up (`nextafter`), D rounded up, `slack = up(B·D)` plus — new — the end defects; the sign test
  `max(...) + slack < 0` is safe under round-to-nearest (the sum of two binary64 numbers rounds to a value of the
  same sign). B = max of the two scans' B (the margin is (B_a + B_b)-Lipschitz ≤ 2B).
* *Sector branch remark.* For `sector_fn` the family is "the stored block family" with H1_s = V₀ᴴH1V₀ and
  H_s(c_k) = V₀ᴴHV₀ in floating point, which are Hermitian only up to rounding, while the certificate at c_k refers
  to the Hermitian part of the stored block (certify.py line 413). Weyl needs a Hermitian family, so F_k should be
  read with the Hermitian parts; then B = `inf_norm_upper(H1_s)` ≥ ‖H1_s‖_∞ bounds ‖(H1_s)_h‖₂ only up to the
  asymmetry of H1_s (‖(H1_s)_h‖₂ ≤ ‖H1_s‖₂ ≤ √(‖H1_s‖₁‖H1_s‖_∞)), a relative deficit of the order of the rounding of
  the product V₀ᴴH1V₀ (~n·u); the same for `matrix_affinity_defect`. Symmetrising H1_s and the blocks before use
  would remove the remark (not implemented: a definitional change of the recorded family).

### Comparison with section 2 (read after the above)

Propositions 1 and 2, the affinity defects and the triangle bound agree with my derivation. Lemma 3's proof
(minimum of two affine functions of slopes ±2B) is correct and equivalent to my nearer-sample-point argument.

**ERROR (code mapping of Lemma 3 at interior grid points; fixed).** Section 1 asserts that every tube end is
B-Lipschitz and section 3 that `certified_crossing_interval` applies the criterion to them. The tube function
actually evaluated jumps at every interior grid point of a scan (`_segment` switches to the next segment, whose
tube at the grid point refers to H(c_{k+1}), not to F_k(c_{k+1})), so on the last sample interval before such a
point Lemma 3's hypothesis fails and its conclusion can be false by up to the segment's affinity defect: the
scalar counterexample above was certified "<" on [0, 1.045] although the segment-0 branches cross at 0.99755. The
correct criterion adds d^a + d^b (defects of the segments ending at the sample interval's right end, one per scan
with a grid point there), which is 0 for exactly affine families — so no run of the shipped tests or of
`verify_E-04.py` could see it (its part C checks Lemma 3 on tubes that are Lipschitz by construction). Implemented
(looser) in `sweep.certified_crossing_interval`, with the negative-control test
`test_crossing_criterion_accounts_for_the_affinity_defect_at_interior_grid_points` (fails on the previous code,
passes now); `tests/test_sweep.py` (7) still passes (the J1–J2 crossing interval is unchanged: that family is
exactly affine).

**Remarks.** (1) Section 2's bound (i) applies "‖A‖₂ ≤ ‖A‖_∞ for Hermitian A" to the *built* H1, whose exact
Hermiticity is not checked; the bound is nevertheless valid through the entrywise builder-shift estimate and the
symmetry of |H1|_abs for a Hermitian spec (my proof of Bound (i)). (2) Section 1's Lemma 4 states ‖o‖₂ ≤ ‖o‖_∞ for
general letters, which is false for non-normal matrices (o = [[1, 0], [1, 0]]); section 2 says the code bounds
both ‖o‖₁ and ‖o‖_∞ — it computes only `inf_norm_upper(|o|)` = ‖o‖_∞. The bound is right for every letter of the
three local spaces (Hermitian or monomial, checked exhaustively); the lemma should be stated for those letters.
(3) The "continuity and crossings" paragraph holds within a segment; across a grid point with d_k > 0 the piecewise
family jumps by ≤ d_k in norm, so a not-separated run containing such a grid point may hold a jump of the model
rather than a crossing. (4) Sector branch: H1_s and the stored blocks are Hermitian only up to rounding; B and the
matrix defect use ∞-norms of these (deficit of the order of the rounding of V₀ᴴH1V₀ relative to the Hermitian
parts the certificates refer to); symmetrising them would close it. (5) Intersecting the two grid points' tubes
when `rank_certified` is False (Theorem 1 indices possibly different at the two points) is not justified by
Proposition 1; the record flags it but the caveat text claims the tube "contains an eigenvalue of unidentified
rank". (6) Section 3 line numbers are those of `track/new-statements`.

**Verdict: ERROR** (crossing criterion applied outside Lemma 3's hypothesis at interior grid points; certified
relation wrong by ≤ d^a + d^b when a defect is non-zero; fixed, looser, negative control added). Tubes
(Propositions 1, 2) and B are unaffected.

### Runs

* `python docs/proofs/verify_E-04.py 7` (positional seed; fixed sizes): A 87, B 261, C 400 (criterion held in 327,
  each checked at 1001 points), D 108, E 300 tube evaluations, F negative controls detected; TOTAL 1156 cases,
  0 violations (67 s). Part C cannot see the grid-point defect (its tubes are Lipschitz by construction).
* `python docs/proofs/independent/adversarial_E-04_parameter_intervals.py --cases 120 --seed 71` (after the fix):
  Proposition 1 960 tube checks with d_k ∈ {0, 1e-12, 1e-3, 0.5} and c at/next to both grid points, Proposition 2
  2880 threshold counts, Lemma 3 / `certified_crossing_interval` 120 synthetic scans (60 random piecewise affine
  with defects and two grids, 60 targeted at the last sample interval before a defect — on the pre-fix code all 60
  targeted cases violate; the shipped run reports the fixed code), Lemma 4 145 (all letters, strings ≤ 81 dims),
  end to end TFIM N = 3 (grid 0.3/0.8/1.3, defects > 0) and N = 4 80 tube/gap-line checks, negative control B/20
  detected; 0 violations (the run time is dominated by mp eigensolves, ~15 min).

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Proposition 1 (Weyl tube), without certified ranks.** Hypotheses: H(c_k), H(c_{k+1}), H1 Hermitian;
F_k(c) = H(c_k) + (c − c_k)H1; B ≥ ‖H1‖₂; d_k ≥ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂. Weyl: for Hermitian A, E,
|λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every sorted index j. With E = (c − c_k)H1 the first inequality follows,
‖E‖₂ ≤ B|c − c_k|. For the second, F_k(c) = F_k(c_{k+1}) + (c − c_{k+1})H1 and
‖F_k(c_{k+1}) − H(c_{k+1})‖₂ ≤ d_k, so two Weyl steps give |λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}| + d_k.
**Verified.** The ranked case follows by substituting the certified enclosure of λ_j(H(c_k)). The *unranked* case:
by Theorem 1 the enclosure [l_j, u_j] contains λ_i(H(c_k)) for **some** index i (not necessarily j), and Weyl
applies to that same i, so the tube contains λ_i(F_k(c)) for that i. Two unranked enclosures at the two grid points
may concern different i and i′, so their intersection need not contain any single branch — the statement's "one
grid point's tube is used alone (the left one when it has one)" is exactly the needed restriction. **Verified.**

**Lemma 3 (branch form).** Hypotheses: α(c) = λ_a(A(c)), β(c) = λ_b(A′(c)) with A, A′ Hermitian families,
‖A(c) − A(c′)‖₂ ≤ B|c − c′| and likewise for A′ on [c_i, c_{i+1}], D = c_{i+1} − c_i, ᾱ ≥ α and β̲ ≤ β at the two
ends, m = ᾱ − β̲ there. By Weyl, α is B-Lipschitz and β is B-Lipschitz, so α − β is 2B-Lipschitz. For
c ∈ [c_i, c_{i+1}] let t = min(c − c_i, c_{i+1} − c) ≤ D/2. Then
(α − β)(c) ≤ (α − β)(c_e) + 2Bt ≤ m(c_e) + 2B(D/2) = m(c_e) + BD for the nearer end c_e. Hence
max(m(c_i), m(c_{i+1})) + BD < 0 ⟹ (α − β)(c) < 0 on the whole interval. **Verified; the constant BD (not 2BD)
is right because the nearer end is at distance ≤ D/2.** The restatement to *branches* (rather than tube ends that
are B-Lipschitz) is what the earlier ERROR demanded: the quantity that must be Lipschitz is α − β, and α, β are
branches of the segment families, which are B-Lipschitz by Weyl; the *code's tubes* are not, across a grid point.

**Lemma 3′ (sampling up to a grid point).** Hypotheses: as Lemma 3, plus: [c_i, c_{i+1}] ⊆ segment k of scan a and
segment k′ of scan b; ranks certified at c_k and c_{k+1} (S3), so the tube at c_{k+1} and the tube of F^a_k
concern the same sorted index a. At c_i the tube end ᾱ(c_i) is that of F^a_k, so ᾱ(c_i) ≥ λ_a(F^a_k(c_i)) = α(c_i).
At c_{i+1} = c_{k+1} the code's upper end is that of the *next* family, i.e. an upper bound on
λ_a(H^a(c_{k+1})) = λ_a(F^a_{k+1}(c_{k+1})); by Proposition 1's second inequality with c = c_{k+1},
|λ_a(F^a_k(c_{k+1})) − λ_a(H^a(c_{k+1}))| ≤ d_k. Hence ᾱ(c_{i+1}) + d^a ≥ λ_a(F^a_k(c_{i+1})) = α(c_{i+1}).
Symmetrically β̲(c_{i+1}) − d^b ≤ β(c_{i+1}). So the end margin of the *branches* at c_{i+1} is at most
m(c_{i+1}) + d^a + d^b, and Lemma 3 applied to α, β with these corrected end values gives
max(m(c_i) , m(c_{i+1}) + d^a + d^b) + BD < 0 ⟹ α < β on [c_i, c_{i+1}]. The statement's
max(m(c_i), m(c_{i+1})) + BD + d^a + d^b < 0 is **stronger** (it adds the defects to both ends), hence sufficient.
**Verified; the statement is sound and slightly conservative.** The rank hypothesis is needed exactly to identify
the index across the grid point; without it the two tubes may concern different indices and the identification
α(c_{i+1}) ≤ ᾱ(c_{i+1}) + d^a fails. **This is the repair of the earlier ERROR, and it is correct.**

**Crossings.** Hypotheses: a 'not separated' run [a, b] flanked by '<' and '>', ranks certified on both scans.
On the '<' side λ_a(F^a_k) < λ_b(F^b_{k′}) at the sample point; on the '>' side the reverse. Within one segment
pair the two branches are continuous in c, so by the intermediate value theorem they are equal somewhere, *unless*
the sign change happens across a grid point where the branch jumps from F_k to F_{k+1}. At such a c_g the jump of
each branch is ≤ d^a(c_g), resp. d^b(c_g) (Proposition 1), so the two levels of the families to the right of c_g
differ by at most d^a(c_g) + d^b(c_g) when the relation flips there. If every grid point in [a, b] has
d^a + d^b = 0, no jump is possible and the run contains a genuine crossing. **Verified.** Remark: the conclusion
"contains a crossing" is about the *branches of one segment family*, not about λ of the true H(c) off the grid —
the statement says so.

**Bound (i).** ‖H1‖₂ ≤ ‖H1_built‖₂ + ‖H1 − H1_built‖₂ and for any square M, ‖M‖₂ ≤ √(‖M‖₁‖M‖_∞) ≤
max(‖M‖₁, ‖M‖_∞) — this needs **no** symmetry of M (Schur's test / Hölder interpolation). The old
‖H1_built‖_∞-only bound presumes ‖M‖₁ = ‖M‖_∞, i.e. symmetry of the modulus pattern; for a non-Hermitian build it
can fail. Exact counterexample to the old bound: M = [[0, 2],[0, 0]], ‖M‖_∞ = 2, ‖M‖₁ = 2 — equal here; take
M = [[0, 0],[2, 0]] rows (0, 2): ‖M‖_∞ = 2 = ‖M‖₂. A real failure needs ‖M‖₂ > ‖M‖_∞: M = [[1, 1],[0, 0]] has
‖M‖_∞ = 2, ‖M‖₂ = √2 — still fine. In fact ‖M‖₂ ≤ √(‖M‖₁‖M‖_∞) always, so ‖M‖_∞ alone fails only when
‖M‖₁ > ‖M‖_∞: M = [[1, 0],[1, 0]] has ‖M‖_∞ = 1, ‖M‖₁ = 2, ‖M‖₂ = √2 > 1. **The old bound was genuinely false;
the new max(‖·‖₁, ‖·‖_∞) is correct.** For the sector branch H1_s = hermitian_part(V₀ᴴH1V₀) is Hermitian by
construction, so ‖H1_s‖₂ ≤ ‖H1_s‖_∞ holds. **Verified.**

**Lemma 4 (term norm).** Hypotheses: O = o₁ ⊗ … ⊗ o_m on distinct sites, each letter Hermitian or a monomial
matrix (at most one nonzero per row and per column). ‖O‖₂ = Π‖o_i‖₂ for a tensor product (exact, no hypothesis).
For the second inequality: if o is Hermitian, ‖o‖₂ ≤ ‖o‖_∞ by the Schur bound above with ‖o‖₁ = ‖o‖_∞; if o has at
most one nonzero per row and column, ‖o‖₂ = max|entry| ≤ ‖o‖_∞. Both classes give it. Every listed letter
(I, x, y, z, n Hermitian; +, − monomial) is of one kind. **Verified.** The named counterexample
o = [[1, 0],[1, 0]] (‖o‖_∞ = 1, ‖o‖₂ = √2) shows the hypothesis is not removable. **The earlier remark "stated too
generally" is resolved by naming the hypothesis.**

### Code

`term_norm_bound` (76–84): `bnd *= inf_norm_upper(modulus_up(M))` per letter, then `up(bnd·(1+4u))` — the product
of the letters' ∞-norms of the *moduli* (an upper bound on ‖o‖_∞), with (1+4u) for the float letters' relative u
per entry. Lemma 4's hypothesis is **not checked by the code**: `spec.local.matrix(letter)` is taken as given, and
for a letter outside the listed set the bound can fail (Findings 1).
`h1_norm_bound` (87–101): line 96 accumulates the triangle bound with `add_up`/`up` (up). Line 99:
`row = add_up(max(inf_norm_upper(H1_matrix), inf_norm_upper(H1_matrix.T)), builder_shift)` — this is
max(‖·‖_∞, ‖·‖₁) + shift, i.e. **Bound (i) as now stated**, no symmetry presumed. Line 100 returns the smaller of
the two bounds; both are upper bounds, so the min is one.
`matrix_affinity_defect` (104–114): line 112 forms the computed difference; line 113 the entrywise γ₃ term on the
upper moduli with the (1+4u) guard; line 114 `up(inf_norm_upper(|diff| + rnd))` — a row-sum bound on a matrix that
is Hermitian up to rounding, so ‖·‖₂ ≤ ‖·‖_∞ needs the Hermiticity of the *difference*; see Findings 2.
`tube_at` (319–351): line 327 `d = affinity_defects[k]`; lines 331–334 drop the right point unless **both** ranks
are certified (Proposition 1's unranked restriction); lines 337–341 `widen = up(B·dist)`, plus `add_up(widen, d)`
on the right side only, then `sub_down` on the lower and `add_up` on the upper — outward on both ends.
Line 347 raises on an empty intersection (inconsistent inputs).
`certified_crossing_interval` (372–469): lines 402–403 compute m_lt, m_gt with `nextafter(·, ∞)` (rounded up —
the margin must not be too small). Lines 410–415 `_end_defect` returns `affinity_defects[k−1]` when c_end is an
*interior* grid point c_k (the defect of the segment that **ends** there), 0 otherwise — this is the d^a of
Lemma 3′. Lines 417–422 `_end_unranked` labels the interval 'not separated' when the ranks around that interior
grid point are not both certified — Lemma 3′'s rank hypothesis. Lines 429–431:
`D = nextafter(c_{i+1} − c_i, ∞)`, `slack = up(B·D)` then `add_up(slack, add_up(d^a, d^b))` — all up.
Lines 432–435 apply `max(m[i], m[i+1]) + slack < 0`, the criterion of Lemma 3′. **The defects are added to the
slack, which is the fix of the earlier ERROR; it matches the statement.** Lines 444–455 collect the crossing runs
and their `defect_points` with the recorded defect sums.
`certified_sweep` (206–290): lines 221–224 the sector branch takes `B = inf_norm_upper(hermitian_part(...))`,
valid because the Hermitian part is Hermitian (Bound (i), sector case). Line 226 the non-sector branch calls
`h1_norm_bound` with the builder shift. Line 228 vs 276: defects from `affinity_defect` (specs) or
`matrix_affinity_defect` (blocks). Lines 259, 267: `rank_certified` requires S3 CERTIFIED **and** a 'lowest'/'all'
kind; `next_eigenvalue_lower_bound` is None unless ranked.

### Comparison with section 2 (read after the above)

**Proposition 1.** Agreement, including the unranked case. The author's phrasing — Theorem 1 at c_k gives an index
i, the enclosure at c_{k+1} an index i′ that need not equal i, so the two tubes are intersected only when S3 fixes
i = i′ = j — is my argument in the same order. Section 2 adds Proposition 2 (counting and the gap statement),
which my re-derivation did not cover; its two Weyl substitutions are routine and I find no objection.

**Lemma 3 — same constant, different route.** The author bounds μ = α − β by the minimum of two affine functions
with slopes ±2B and observes that the minimum is largest where the lines cross, where both equal
(m(c_i) + m(c_{i+1}))/2 + BD ≤ max(m(c_i), m(c_{i+1})) + BD. My nearer-end argument (t = min(c − c_i, c_{i+1} − c)
≤ D/2, so μ(c) ≤ m(c_e) + 2B·D/2) gives BD by the same geometry seen from the other side. Both are correct; the
author's crossing-point form also yields the sharper average-of-ends bound, which mine does not expose. The
restatement to branches is identical in both, and the author names the same failure of the earlier proof: tube
ends are B-Lipschitz within one segment family and not across a grid point.

**Lemma 3′.** Agreement on the mathematics and on the necessity of the rank hypothesis. One difference worth
recording: the author derives the criterion with the defects added at the *right* end only (m at c_{i+1} grows by
d^a + d^b), and then notes the code evaluates max(m̂_i, m̂_{i+1}) + ŝ with ŝ ≥ BD + d^a + d^b — i.e. the code adds
the defects to the slack, hence to both ends. My re-derivation called the stated criterion "stronger than needed,
hence sufficient"; section 2 confirms that reading and justifies the floating-point step I had not: rounding to
nearest is monotone and maps 0 to 0, so fl(max + ŝ) < 0 implies the exact sum is negative. That closes the one
gap in my code mapping of lines 432–435.

**Crossings.** The author's account is finer than mine. I argued that a sign change either occurs inside a piece
(intermediate value theorem) or at a grid point where the jump is ≤ d^a + d^b. Section 2 makes the dichotomy
exact: at a grid point with μ⁻ < 0 < μ⁺ (or the reverse), |μ⁺| ≤ |μ⁺ − μ⁻| ≤ d^a(c_g) + d^b(c_g), which is then
*positive*, so c_g is necessarily in `defect_points`. Hence when no grid point of [a, b] has a defect the sign
change cannot hide at a grid point and a genuine crossing lies in the run. My version asserted the same
conclusion; the author's supplies the step that makes `defect_points` provably exhaustive. The added remark on two
levels of one scan with certified ranks (λ_a ≤ λ_b for a < b, no crossing returned) is not in my re-derivation and
is correct.

**Bound (i).** Full agreement, same inequality ‖A‖₂ ≤ (‖A‖₁‖A‖_∞)^{1/2} ≤ max(‖A‖₁, ‖A‖_∞), same reason for not
using ‖A‖₁ = ‖A‖_∞ (the builder forms (i, j) and (j, i) from different monomials, so H1_built need not be exactly
Hermitian), same sector-case exception. My counterexample M = [[1, 0],[1, 0]] with ‖M‖_∞ = 1 < √2 = ‖M‖₂ is the
instance that kills the old ∞-only bound; section 2 agrees it was false.

**Lemma 4.** Agreement, and the author states plainly that `inf_norm_upper` of the letter's upper moduli "bounds
‖o‖₂ under the hypothesis of Lemma 4 and not in general". So my Findings 1 is not a disagreement but a shared
reading of the input contract. The author adds the Jordan–Wigner point (diagonal ±1 strings are unitary, so they
do not change the spectral norm), which my re-derivation had not checked, and the (1 + 4u) for the one rounding of
a square root per float letter entry.

**Affinity defect.** Section 2 confirms my Findings 2 from the other direction: for the sector block family the
defect bounds ‖·‖₂ by ‖·‖_∞ of the *exact difference, a Hermitian matrix*, and the author records that before
2026-12-08 the stored blocks themselves were used, which are Hermitian only up to rounding, and that the family is
now built from the Hermitian parts precisely so that the step is sound. My non-Hermitian construction
(Hb = [[1, 0],[1, 0]], Ha = H1 = 0, dc = 0, returning ≈ 1 against ‖Hb‖₂ = √2) is therefore an observation about a
contract the code now guarantees at the call site, as I had classified it. The exact-rational computation of e_t
for the spec family (so d_k = 0 whenever the coefficients are affine) is stated in section 2 and matches the code.

### Runs

Scale 1, seed 20261208. E-04 section: **checked 1219, observations 0, violations 0, script errors 0**. No input
produced a tube that failed to contain the exact eigenvalue branch, a separation verdict that failed to hold on
the whole interval, or an h1_norm_bound below the exact ‖H1‖₂ in rational arithmetic.

Negative controls:
- **e04_no_defect_slack** (d^a + d^b dropped from the slack at line 431): **detected 30 of 70**. The defect term
  is load-bearing: on 30 of the 70 cases with a nonzero defect at an interior grid point the edited criterion
  certifies a separation that does not hold. On the other 40 the inequality has slack (margins large against the
  defects), so non-detection is informational.
- **e04_inf_only** (max(‖·‖₁, ‖·‖_∞) reduced to ‖·‖_∞ at line 99): **detected 4 of 5**. The fifth case has
  ‖·‖₁ ≤ ‖·‖_∞ for the built H1, where the two bounds coincide and the edit is not an edit — slack, informational.
- **e04_unranked_right**: **detected 0 of 1016**. The script itself reports this as informational and the report
  is right, but the control is **ill-posed** as written: `tube_at` drops the right grid point unless both ranks
  are certified (lines 331–334), so the broken variant — keeping the right tube when ranks are not certified —
  cannot be reached without editing the function under test, which the script does not do. The 1016 is a count of
  cases *containing* an unranked grid point, not of cases where the control was exercised. The hypothesis the
  control was meant to probe (Lemma 3′'s rank condition) is instead covered by `_end_unranked` at lines 417–422,
  which forces 'not separated'; a well-posed control would edit that predicate, not `tube_at`.

The run's two unmet expectations are in the E-05 section; E-04's three controls behave as analysed above.

### Findings

1. **Lemma 4's hypothesis is not enforced in code.** Unchanged, and shared with section 2, which states the bound
holds "under the hypothesis of Lemma 4 and not in general". `term_norm_bound` multiplies ∞-norms of arbitrary
letters. Exact counterexample outside the shipped local spaces but inside what a `ModelSpec` can carry: a custom
local matrix o = [[1, 0],[1, 0]], for which `term_norm_bound` returns ≈ 1·(1+4u) while ‖o‖₂ = √2 ≈ 1.414; B is
then not a valid Lipschitz constant. Inside the stated hypotheses (letters from the spin, fermion and boson
spaces, all Hermitian or with at most one nonzero per row and column) no violation. **Observation on the input
contract**, not a violation of the statement.
2. **`matrix_affinity_defect` bounds ‖·‖₂ by ‖·‖_∞ of the difference.** Unchanged, and confirmed by section 2 as
a step that is sound exactly because the call site supplies Hermitian parts. Exact counterexample to the step as
written, outside the stated hypotheses: Ha = 0, H1 = 0, dc = 0, Hb = [[1, 0],[1, 0]] stored as a non-Hermitian
csr — the function returns ≈ 1 while ‖Hb‖₂ = √2. Line 276 supplies `hermitian_part(...)`, so no certified bound
is affected. **Observation.**
3. **`_end_defect` uses `cps[k] == c_end` with floats.** Grid values are compared bitwise and do match (lines
394–396). No case found where a defect is missed, and the run's 1219 E-04 cases produced none. **none.**
4. **`tube_at` line 333 drops the right side when ranks differ, keeping the left.** Matches Proposition 1 and
`_end_unranked` then forces 'not separated'. Consistent; and this is why control e04_unranked_right is ill-posed
rather than merely unexercised. **none.**
5. **Lemma 3's constant.** BD, not 2BD. My nearer-end argument and the author's crossing-point argument agree;
the author's also gives the sharper (m(c_i) + m(c_{i+1}))/2 + BD. **none** (slack remark only).
6. **No check that `B` ≥ 0 and finite, and no check that `affinity_defects` are ≥ 0, in `tube_at`.** A negative
defect would shrink the right tube. Outside the hypotheses; observation.

### Verdict

- Proposition 1 without ranks — **AGREES**: the unranked enclosure holds some index i and the tube follows for
  that i; the intersection of two unranked tubes is correctly forbidden (lines 333–334).
- Lemma 3 (branch form) — **AGREES**: constant BD correct; the author's crossing-point route and my nearer-end
  route give the same constant, and the restatement to branches is the right repair.
- Lemma 3′ — **AGREES-WITH-REMARKS**: the stated criterion is sufficient (defects added at both ends, stronger
  than the right-end-only form of section 2); the rank hypothesis is necessary and is enforced at lines 417–428;
  section 2 supplies the monotone-rounding step for lines 432–435 that my code mapping had left open.
- Crossing statement — **AGREES**: section 2's dichotomy makes `defect_points` provably exhaustive, which my
  version asserted without the positivity step.
- Bound (i) (max(‖·‖₁, ‖·‖_∞) + builder shift; sector: ‖·‖_∞ of the Hermitian part) — **AGREES**; the old
  ∞-only bound was false (M = [[1, 0],[1, 0]]), and the fix is right (lines 99–101, 221–224); control
  e04_inf_only detects it in 4 of 5 cases.
- Lemma 4 with the named hypothesis — **AGREES**; the hypothesis is not enforced by `term_norm_bound` (Findings 1),
  as section 2 also records.
- Sector family of Hermitian parts — **AGREES-WITH-REMARKS**: Findings 2, confirmed by section 2's account of the
  2026-12-08 change to building the family from Hermitian parts.
- Earlier ERROR (Lemma 3 across the tube jump) — **RESOLVED**: the defects are in the slack (line 431), the rank
  hypothesis is enforced (lines 417–428), the lemma is restated about branches, and control e04_no_defect_slack
  detects the defect term as load-bearing (30 of 70).

**Verdict: the completion is sound; the earlier ERROR is RESOLVED; remaining items are input-contract observations
(Findings 1, 2, 6) and no certified bound is affected.**
UNVERIFIED (D-12)
